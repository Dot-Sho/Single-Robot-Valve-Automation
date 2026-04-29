import atexit
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
from dora import Node

try:
    import cv2
except Exception:
    cv2 = None


REPO_ROOT = Path(__file__).resolve().parents[4]
ORBBEC_INSTALL_LIB = REPO_ROOT / "pyorbbecsdk" / "install" / "lib"
if ORBBEC_INSTALL_LIB.exists() and str(ORBBEC_INSTALL_LIB) not in sys.path:
    # Prefer the compiled extension over the repo-root namespace directory.
    sys.path.insert(0, str(ORBBEC_INSTALL_LIB))
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

ORBBEC_IMPORT_ERROR = None
try:
    from pyorbbecsdk import AlignFilter
    from pyorbbecsdk import Config
    from pyorbbecsdk import OBAlignMode
    from pyorbbecsdk import OBError
    from pyorbbecsdk import OBFormat
    from pyorbbecsdk import OBSensorType
    from pyorbbecsdk import OBStreamType
    from pyorbbecsdk import Pipeline

    ORBBEC_AVAILABLE = True
except Exception as exc:
    ORBBEC_AVAILABLE = False
    ORBBEC_IMPORT_ERROR = exc


def parse_bool(name, default=False):
    text = str(os.getenv(name, "1" if default else "0")).strip().lower()
    return text in ["1", "true", "yes", "y", "on"]


def decode_trigger_metadata(event):
    try:
        value = event["value"][0].as_py()
        if isinstance(value, bytes):
            value = value.decode("utf-8")
        trigger = json.loads(value) if isinstance(value, str) else value
    except Exception:
        return {}
    if not isinstance(trigger, dict):
        return {}

    meta = {}
    if trigger.get("task_id") is not None:
        meta["task_id"] = str(trigger.get("task_id"))
    if trigger.get("valve_id") is not None:
        try:
            meta["valve_id"] = int(trigger.get("valve_id"))
        except Exception:
            meta["valve_id"] = str(trigger.get("valve_id"))
    if trigger.get("stage") is not None:
        meta["vision_stage"] = str(trigger.get("stage"))
    if trigger.get("mode") is not None:
        meta["vision_mode"] = str(trigger.get("mode"))
    if trigger.get("direction") is not None:
        meta["direction"] = str(trigger.get("direction")).lower()
    return meta


def frame_to_bgr_image(frame):
    if cv2 is None:
        return None

    width = int(frame.get_width())
    height = int(frame.get_height())
    color_format = frame.get_format()
    data = np.asanyarray(frame.get_data())

    if color_format == OBFormat.RGB:
        image = np.resize(data, (height, width, 3))
        return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    if color_format == OBFormat.BGR:
        return np.resize(data, (height, width, 3))
    if color_format == OBFormat.YUYV:
        image = np.resize(data, (height, width, 2))
        return cv2.cvtColor(image, cv2.COLOR_YUV2BGR_YUY2)
    if color_format == OBFormat.UYVY:
        image = np.resize(data, (height, width, 2))
        return cv2.cvtColor(image, cv2.COLOR_YUV2BGR_UYVY)
    if color_format == OBFormat.MJPG:
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    if color_format == OBFormat.NV12:
        image = np.resize(data, (height + height // 2, width))
        return cv2.cvtColor(image, cv2.COLOR_YUV2BGR_NV12)
    if color_format == OBFormat.NV21:
        image = np.resize(data, (height + height // 2, width))
        return cv2.cvtColor(image, cv2.COLOR_YUV2BGR_NV21)
    if color_format == OBFormat.I420:
        image = np.resize(data, (height + height // 2, width))
        return cv2.cvtColor(image, cv2.COLOR_YUV2BGR_I420)
    return None


def depth_frame_to_uint16_image(depth_frame):
    width = int(depth_frame.get_width())
    height = int(depth_frame.get_height())
    data = np.asanyarray(depth_frame.get_data())
    if data.dtype == np.uint16 and data.size == width * height:
        return np.ascontiguousarray(data.reshape((height, width)))

    data = np.ascontiguousarray(data)
    raw = np.frombuffer(data.tobytes(), dtype=np.uint16)
    if raw.size != width * height:
        raise RuntimeError(
            f"unexpected depth buffer size: got {raw.size}, expected {width * height}"
        )
    return raw.reshape((height, width))


def choose_orbbec_profile(pipeline, sensor_type, width, height, fps, format_name, label):
    profile_list = pipeline.get_stream_profile_list(sensor_type)
    if profile_list is None:
        raise RuntimeError(f"{label} profile list is unavailable")

    format_map = {
        "BGR": OBFormat.BGR,
        "RGB": OBFormat.RGB,
        "MJPG": OBFormat.MJPG,
        "YUYV": OBFormat.YUYV,
        "UYVY": OBFormat.UYVY,
        "NV12": OBFormat.NV12,
        "NV21": OBFormat.NV21,
        "I420": OBFormat.I420,
        "Y16": OBFormat.Y16,
    }
    requested_format = format_map.get(str(format_name).upper(), None)

    try:
        if requested_format is not None and width > 0 and height > 0 and fps > 0:
            profile = profile_list.get_video_stream_profile(width, height, requested_format, fps)
            print(f"[camera] using requested {label} profile {width}x{height}@{fps}_{format_name}")
            return profile
    except OBError as exc:
        print(f"[camera] requested {label} profile unavailable, fallback to default: {exc}")

    profile = profile_list.get_default_video_stream_profile()
    print(
        f"[camera] using default {label} profile "
        f"{profile.get_width()}x{profile.get_height()}@{profile.get_fps()}_{profile.get_format()}"
    )
    return profile

class OrbbecCamera:
    def __init__(self):
        self.color_width = int(os.getenv("CAMERA_COLOR_WIDTH", "1280"))
        self.color_height = int(os.getenv("CAMERA_COLOR_HEIGHT", "720"))
        self.depth_width = int(os.getenv("CAMERA_DEPTH_WIDTH", "640"))
        self.depth_height = int(os.getenv("CAMERA_DEPTH_HEIGHT", "480"))
        self.fps = int(os.getenv("CAMERA_FPS", "30"))
        self.color_format = os.getenv("CAMERA_COLOR_FORMAT", "MJPG")
        self.depth_format = os.getenv("CAMERA_DEPTH_FORMAT", "Y16")
        self.enable_sync = parse_bool("CAMERA_ENABLE_SYNC", default=True)
        self.align_mode = str(os.getenv("CAMERA_ALIGN_MODE", "filter")).strip().lower()
        self.depth_ema_alpha = float(os.getenv("CAMERA_DEPTH_EMA_ALPHA", "0.0"))
        self.frame_timeout_ms = int(os.getenv("CAMERA_FRAME_TIMEOUT_MS", "100"))
        self.warmup_frames = int(os.getenv("CAMERA_WARMUP_FRAMES", "15"))
        self.read_retries = int(os.getenv("CAMERA_READ_RETRIES", "3"))
        self.capture_error_log_every = int(os.getenv("CAMERA_CAPTURE_ERROR_LOG_EVERY", "20"))
        self.snapshot_on_trigger = parse_bool("CAMERA_SNAPSHOT_ON_TRIGGER", default=False)
        self.debug_save_image_once = parse_bool("CAMERA_DEBUG_SAVE_IMAGE_ONCE", default=False)
        self.debug_save_image_path = str(
            os.getenv(
                "CAMERA_DEBUG_SAVE_IMAGE_PATH",
                "Det_Single_Robot/out/camera_debug/raw_image_once.png",
            )
        ).strip()
        self.debug_saved_image = False

        self.pipeline = Pipeline()
        self.config = Config()
        self.align_filter = None
        self.depth_ema = None
        self.base_fx = 0.0
        self.base_fy = 0.0
        self.base_cx = 0.0
        self.base_cy = 0.0
        self.depth_scale_reported = 0.0
        self.depth_scale_used = 0.0
        self.backend_label = "orbbec"
        self.capture_error_count = 0
        self.color_profile_size = (0, 0)
        self.depth_profile_size = (0, 0)
        self.frame_seq = 0

        self._configure()
        atexit.register(self.stop)

    def maybe_save_debug_image_once(self, image, metadata):
        if not self.debug_save_image_once or self.debug_saved_image:
            return
        if image is None or cv2 is None:
            return

        output_path = Path(self.debug_save_image_path)
        if not output_path.is_absolute():
            output_path = REPO_ROOT / output_path
        output_path.parent.mkdir(parents=True, exist_ok=True)

        ok = cv2.imwrite(str(output_path), image)
        if not ok:
            print(f"[camera] failed to save debug raw image to {output_path}")
            return

        sidecar = output_path.with_suffix(output_path.suffix + ".json")
        sidecar.write_text(
            json.dumps(
                {
                    "width": int(metadata.get("width", image.shape[1])),
                    "height": int(metadata.get("height", image.shape[0])),
                    "camera_backend": str(metadata.get("camera_backend", "unknown")),
                    "camera_name": str(metadata.get("camera_name", "")),
                    "camera_frame_id": str(metadata.get("camera_frame_id", "")),
                    "camera_frame_seq": int(metadata.get("camera_frame_seq", -1)),
                    "capture_unix_ns": int(metadata.get("capture_unix_ns", 0)),
                    "capture_monotonic_ns": int(metadata.get("capture_monotonic_ns", 0)),
                    "encoding": "bgr8",
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        self.debug_saved_image = True
        print(f"[camera] saved one debug raw image to {output_path}")

    def _configure(self):
        color_profile = choose_orbbec_profile(
            self.pipeline,
            OBSensorType.COLOR_SENSOR,
            self.color_width,
            self.color_height,
            self.fps,
            self.color_format,
            "color",
        )
        depth_profile = choose_orbbec_profile(
            self.pipeline,
            OBSensorType.DEPTH_SENSOR,
            self.depth_width,
            self.depth_height,
            self.fps,
            self.depth_format,
            "depth",
        )
        self.color_profile_size = (int(color_profile.get_width()), int(color_profile.get_height()))
        self.depth_profile_size = (int(depth_profile.get_width()), int(depth_profile.get_height()))
        self.config.enable_stream(color_profile)
        self.config.enable_stream(depth_profile)

        if self.align_mode == "filter":
            self.align_filter = AlignFilter(align_to_stream=OBStreamType.COLOR_STREAM)
        elif self.align_mode == "hw":
            self.config.set_align_mode(OBAlignMode.HW_MODE)
        elif self.align_mode == "sw":
            self.config.set_align_mode(OBAlignMode.SW_MODE)
        else:
            self.config.set_align_mode(OBAlignMode.DISABLE)

        if self.enable_sync:
            try:
                self.pipeline.enable_frame_sync()
            except Exception as exc:
                print(f"[camera] frame sync unavailable: {exc}")

        self.pipeline.start(self.config)
        for _ in range(max(0, self.warmup_frames)):
            try:
                self.pipeline.wait_for_frames(self.frame_timeout_ms)
            except Exception:
                break

        device = self.pipeline.get_device()
        info = device.get_device_info()
        self.backend_label = str(info.get_name())
        color_aspect = float(self.color_profile_size[0]) / max(float(self.color_profile_size[1]), 1.0)
        depth_aspect = float(self.depth_profile_size[0]) / max(float(self.depth_profile_size[1]), 1.0)
        if abs(color_aspect - depth_aspect) > 0.03:
            print(
                "[camera] warning: color/depth aspect mismatch "
                f"color={self.color_profile_size[0]}x{self.color_profile_size[1]} "
                f"depth={self.depth_profile_size[0]}x{self.depth_profile_size[1]}"
            )
        print(
            f"[camera] started Orbbec device: {self.backend_label}, align_mode={self.align_mode}, "
            f"color={self.color_profile_size[0]}x{self.color_profile_size[1]}, "
            f"depth={self.depth_profile_size[0]}x{self.depth_profile_size[1]}"
        )

        params = self.pipeline.get_camera_param()
        intrinsic = params.rgb_intrinsic if self.align_mode in ["filter", "hw", "sw"] else params.depth_intrinsic
        self.base_fx = float(intrinsic.fx)
        self.base_fy = float(intrinsic.fy)
        self.base_cx = float(intrinsic.cx)
        self.base_cy = float(intrinsic.cy)

    def stop(self):
        try:
            self.pipeline.stop()
        except Exception:
            pass

    def _note_capture_issue(self, reason):
        self.capture_error_count += 1
        if self.capture_error_count == 1 or self.capture_error_count % self.capture_error_log_every == 0:
            print(f"[camera] transient capture issue #{self.capture_error_count}: {reason}")

    def _reset_capture_issue_counter(self):
        if self.capture_error_count >= self.capture_error_log_every:
            print(f"[camera] capture recovered after {self.capture_error_count} transient issues")
        self.capture_error_count = 0

    def _apply_depth_scale(self, depth_frame):
        raw = depth_frame_to_uint16_image(depth_frame)
        reported_scale = float(depth_frame.get_depth_scale())
        nonzero_raw = raw[raw > 0]
        used_scale = reported_scale
        if nonzero_raw.size > 0:
            median_raw = float(np.median(nonzero_raw))
            median_m = median_raw * reported_scale
            if median_m < 0.001 or median_m > 10.0:
                used_scale = 0.001
        depth_m = raw.astype(np.float32) * float(used_scale)
        if self.depth_ema_alpha > 0.0 and cv2 is not None:
            if self.depth_ema is None:
                self.depth_ema = depth_m
            else:
                self.depth_ema = cv2.addWeighted(
                    depth_m,
                    float(self.depth_ema_alpha),
                    self.depth_ema,
                    1.0 - float(self.depth_ema_alpha),
                    0.0,
                )
            depth_m = self.depth_ema
        self.depth_scale_reported = float(reported_scale)
        self.depth_scale_used = float(used_scale)
        return np.ascontiguousarray(depth_m, dtype=np.float32)

    def _resize_depth_if_needed(self, depth_m, target_width, target_height):
        fx = float(self.base_fx)
        fy = float(self.base_fy)
        cx = float(self.base_cx)
        cy = float(self.base_cy)
        if depth_m.shape[1] == target_width and depth_m.shape[0] == target_height:
            return depth_m, fx, fy, cx, cy
        if cv2 is None:
            raise RuntimeError(
                f"aligned depth size mismatch {depth_m.shape[1]}x{depth_m.shape[0]} -> {target_width}x{target_height}, cv2 unavailable"
            )
        sx = float(target_width) / max(float(depth_m.shape[1]), 1.0)
        sy = float(target_height) / max(float(depth_m.shape[0]), 1.0)
        fx *= sx
        fy *= sy
        cx *= sx
        cy *= sy
        resized = cv2.resize(depth_m, (target_width, target_height), interpolation=cv2.INTER_NEAREST)
        return np.ascontiguousarray(resized, dtype=np.float32), fx, fy, cx, cy

    def read(self):
        last_reason = "unknown"

        for _ in range(max(1, self.read_retries)):
            try:
                frames = self.pipeline.wait_for_frames(self.frame_timeout_ms)
            except Exception as exc:
                last_reason = f"wait_for_frames failed: {exc}"
                self._note_capture_issue(last_reason)
                continue

            if frames is None:
                last_reason = "pipeline.wait_for_frames returned no frames"
                self._note_capture_issue(last_reason)
                continue

            if self.align_filter is not None:
                try:
                    frames = self.align_filter.process(frames)
                except Exception as exc:
                    last_reason = f"AlignFilter failed: {exc}"
                    self._note_capture_issue(last_reason)
                    continue
                if frames is None:
                    last_reason = "AlignFilter returned no frames"
                    self._note_capture_issue(last_reason)
                    continue

            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()
            if color_frame is None or depth_frame is None:
                last_reason = "missing color or depth frame after capture"
                self._note_capture_issue(last_reason)
                continue

            color_image = frame_to_bgr_image(color_frame)
            if color_image is None:
                last_reason = f"failed to convert Orbbec color frame format={color_frame.get_format()} to bgr"
                self._note_capture_issue(last_reason)
                continue

            try:
                depth_m = self._apply_depth_scale(depth_frame)
                depth_m, fx, fy, cx, cy = self._resize_depth_if_needed(
                    depth_m,
                    color_frame.get_width(),
                    color_frame.get_height(),
                )
            except Exception as exc:
                last_reason = f"depth conversion failed: {exc}"
                self._note_capture_issue(last_reason)
                continue

            metadata = {
                "width": int(color_frame.get_width()),
                "height": int(color_frame.get_height()),
                "focal": [float(fx), float(fy)],
                "resolution": [float(cx), float(cy)],
                "depth_scale_reported": float(self.depth_scale_reported),
                "depth_scale_used": float(self.depth_scale_used),
                "depth_aligned_to": "color",
                "camera_backend": "orbbec",
                "camera_name": str(self.backend_label),
                "color_format": str(color_frame.get_format()),
                "depth_format": str(depth_frame.get_format()),
                "align_mode": str(self.align_mode),
                "color_profile_width": int(self.color_profile_size[0]),
                "color_profile_height": int(self.color_profile_size[1]),
                "depth_profile_width": int(self.depth_profile_size[0]),
                "depth_profile_height": int(self.depth_profile_size[1]),
            }
            capture_unix_ns = int(time.time_ns())
            capture_monotonic_ns = int(time.monotonic_ns())
            self.frame_seq += 1
            metadata.update(
                {
                    "camera_frame_seq": int(self.frame_seq),
                    "capture_unix_ns": capture_unix_ns,
                    "capture_monotonic_ns": capture_monotonic_ns,
                    "camera_frame_id": f"{capture_unix_ns}-{self.frame_seq:06d}",
                }
            )
            self._reset_capture_issue_counter()
            return color_image, depth_m, metadata

        raise RuntimeError(
            f"failed to capture aligned color/depth frame after {max(1, self.read_retries)} attempts: {last_reason}"
        )


def build_camera():
    backend = str(os.getenv("CAMERA_BACKEND", "orbbec")).strip().lower()

    if backend != "orbbec":
        raise RuntimeError(f"unsupported CAMERA_BACKEND={backend}; only 'orbbec' is allowed")

    if not ORBBEC_AVAILABLE:
        raise RuntimeError(f"Orbbec SDK unavailable: {ORBBEC_IMPORT_ERROR}")

    return OrbbecCamera()


def main():
    node = Node()
    camera = build_camera()

    for event in node:
        if event["type"] != "INPUT":
            continue

        should_capture = False
        capture_reason = ""
        trigger_meta = {}
        if camera.snapshot_on_trigger:
            if event["id"] == "vision_trigger":
                should_capture = True
                capture_reason = "vision_trigger"
                trigger_meta = decode_trigger_metadata(event)
            else:
                continue
        else:
            if event["id"] != "tick":
                continue
            should_capture = True
            capture_reason = "tick"

        if not should_capture:
            continue

        try:
            image, depth, meta = camera.read()
        except Exception as exc:
            camera._note_capture_issue(f"read loop dropped current tick: {exc}")
            continue
        if trigger_meta:
            meta.update(trigger_meta)

        if camera.snapshot_on_trigger:
            print(
                "[camera] snapshot capture "
                f"reason={capture_reason} frame_id={meta.get('camera_frame_id', '')} "
                f"task_id={meta.get('task_id', '')} valve_id={meta.get('valve_id', '')}"
            )

        camera.maybe_save_debug_image_once(image, meta)

        node.send_output(
            "image_depth",
            pa.array(np.ascontiguousarray(image).ravel()),
            metadata=dict(meta, encoding="bgr8"),
        )
        node.send_output(
            "depth",
            pa.array(np.ascontiguousarray(depth, dtype=np.float32).ravel()),
            metadata=meta,
        )


if __name__ == "__main__":
    main()
