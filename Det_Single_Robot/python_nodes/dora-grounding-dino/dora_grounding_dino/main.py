import json
import os

import numpy as np
import pyarrow as pa
from dora import Node


def _truthy(value):
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def configure_proxy_env_for_hf():
    """
    默认不继承系统代理，避免 httpx 在 socks:// URL 上报错导致模型无法启动。
    如需显式继承系统代理，设置 GROUNDING_DINO_USE_ENV_PROXY=1。
    """
    if _truthy(os.getenv("GROUNDING_DINO_USE_ENV_PROXY", "0")):
        return

    proxy_keys = [
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ]
    removed = []
    for key in proxy_keys:
        if os.getenv(key):
            removed.append(key)
            os.environ.pop(key, None)
    if removed:
        print(f"[grounding-dino] ignore proxy env: {','.join(removed)}")


def hf_hub_cache_dir():
    hub_cache = str(os.getenv("HUGGINGFACE_HUB_CACHE", "")).strip()
    if hub_cache:
        return os.path.abspath(os.path.expanduser(hub_cache))
    hf_home = str(os.getenv("HF_HOME", "")).strip()
    if hf_home:
        return os.path.join(os.path.abspath(os.path.expanduser(hf_home)), "hub")
    return os.path.abspath(os.path.expanduser("~/.cache/huggingface/hub"))


def resolve_cached_snapshot_dir(model_id):
    repo_dir = os.path.join(hf_hub_cache_dir(), f"models--{model_id.replace('/', '--')}")
    refs_main = os.path.join(repo_dir, "refs", "main")
    if os.path.isfile(refs_main):
        try:
            with open(refs_main, "r", encoding="utf-8") as f:
                snapshot_name = f.read().strip()
        except OSError:
            snapshot_name = ""
        snapshot_dir = os.path.join(repo_dir, "snapshots", snapshot_name)
        if snapshot_name and os.path.isdir(snapshot_dir):
            return snapshot_dir

    snapshots_dir = os.path.join(repo_dir, "snapshots")
    if not os.path.isdir(snapshots_dir):
        return None

    try:
        snapshot_names = sorted(os.listdir(snapshots_dir), reverse=True)
    except OSError:
        return None

    for name in snapshot_names:
        snapshot_dir = os.path.join(snapshots_dir, name)
        if os.path.isdir(snapshot_dir):
            return snapshot_dir
    return None


def resolve_model_source(model_id, explicit_local_path):
    local_path = str(explicit_local_path or "").strip()
    if local_path:
        resolved = os.path.abspath(os.path.expanduser(local_path))
        if not os.path.isdir(resolved):
            raise RuntimeError(
                f"GROUNDING_DINO_LOCAL_PATH does not exist or is not a directory: {resolved}"
            )
        return resolved, "local_dir", True

    cached_snapshot = resolve_cached_snapshot_dir(model_id)
    if cached_snapshot:
        return cached_snapshot, "hf_cache_snapshot", True

    return model_id, "huggingface_repo", False


def clamp01(value):
    return max(0.0, min(1.0, float(value)))


def decode_bgr_image(event):
    meta = event.get("metadata", {})
    width = int(meta.get("width", 0))
    height = int(meta.get("height", 0))
    if width <= 0 or height <= 0:
        return None, None

    raw = event["value"].to_numpy(zero_copy_only=False)
    arr = np.array(raw, dtype=np.uint8).ravel()
    if arr.size != width * height * 3:
        return None, None

    image = arr.reshape((height, width, 3))
    encoding = str(meta.get("encoding", "bgr8")).lower()
    if encoding == "rgb8":
        image = image[:, :, ::-1]
    return image, meta


def clamp_bbox_xyxy(box, width, height):
    if box is None or len(box) < 4:
        return None
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    x1 = max(0.0, min(x1, float(width - 1)))
    y1 = max(0.0, min(y1, float(height - 1)))
    x2 = max(0.0, min(x2, float(width - 1)))
    y2 = max(0.0, min(y2, float(height - 1)))
    if x2 <= x1 or y2 <= y1:
        return None
    return [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))]


def score_detection_heuristic(det, image_shape):
    h, w = image_shape[:2]
    x1, y1, x2, y2 = [float(v) for v in det["box"]]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    area_ratio = (bw * bh) / max(float(w * h), 1.0)
    center_x = 0.5 * (x1 + x2)
    center_y = 0.5 * (y1 + y2)
    dx = (center_x - (w / 2.0)) / max(w / 2.0, 1.0)
    dy = (center_y - (h / 2.0)) / max(h / 2.0, 1.0)
    center_dist = float(np.hypot(dx, dy))
    center_score = clamp01(1.0 - center_dist / 0.85)
    aspect = bw / bh
    aspect_score = clamp01(1.0 - abs(aspect - 1.0) / 0.9)
    area_score = clamp01((area_ratio - 0.015) / 0.12)

    label = str(det.get("label", "")).lower()
    label_score = 0.0
    if "handwheel" in label:
        label_score += 0.70
    if "circular" in label or "circle" in label:
        label_score += 0.20
    if "valve" in label:
        label_score += 0.10
    label_score = clamp01(label_score)

    raw_score = float(det.get("score", 0.0))
    heuristic = (
        0.38 * raw_score
        + 0.27 * label_score
        + 0.20 * area_score
        + 0.10 * center_score
        + 0.05 * aspect_score
    )
    return float(heuristic)


class GroundingDINODetector:
    def __init__(self):
        self.model_id = str(os.getenv("GROUNDING_DINO_MODEL_ID", "IDEA-Research/grounding-dino-base")).strip()
        self.local_path = str(os.getenv("GROUNDING_DINO_LOCAL_PATH", "")).strip()
        self.force_local_files_only = _truthy(os.getenv("GROUNDING_DINO_LOCAL_FILES_ONLY", "0"))
        self.text_prompt = str(
            os.getenv(
                "GROUNDING_DINO_TEXT_PROMPT",
                "valve handwheel . circular handwheel . metal handwheel . valve wheel .",
            )
        ).strip()
        self.box_threshold = float(os.getenv("GROUNDING_DINO_BOX_THRESHOLD", "0.20"))
        self.text_threshold = float(os.getenv("GROUNDING_DINO_TEXT_THRESHOLD", "0.20"))
        self.min_score = float(os.getenv("GROUNDING_DINO_MIN_SCORE", "0.20"))
        requested_device = str(os.getenv("GROUNDING_DINO_DEVICE", "cuda")).strip().lower()

        try:
            import torch
            from PIL import Image
            from transformers import AutoModelForZeroShotObjectDetection
            from transformers import AutoProcessor
        except Exception as exc:
            raise RuntimeError(
                "Grounding DINO dependencies are unavailable. Please install: torch torchvision transformers pillow"
            ) from exc

        self.torch = torch
        self.Image = Image
        self.AutoProcessor = AutoProcessor
        self.AutoModelForZeroShotObjectDetection = AutoModelForZeroShotObjectDetection

        configure_proxy_env_for_hf()

        self.device = requested_device
        if self.device.startswith("cuda") and not self.torch.cuda.is_available():
            print("[grounding-dino] cuda unavailable, fallback to cpu")
            self.device = "cpu"

        load_source, load_mode, auto_local_only = resolve_model_source(self.model_id, self.local_path)
        local_files_only = bool(self.force_local_files_only or auto_local_only)
        print(
            f"[grounding-dino] loading source={load_source} mode={load_mode} "
            f"local_only={int(local_files_only)} device={self.device}"
        )
        try:
            self.processor = self.AutoProcessor.from_pretrained(
                load_source,
                local_files_only=local_files_only,
            )
            self.model = self.AutoModelForZeroShotObjectDetection.from_pretrained(
                load_source,
                local_files_only=local_files_only,
            ).to(self.device)
        except Exception as exc:
            raise RuntimeError(
                "Grounding DINO model load failed. "
                f"source={load_source} mode={load_mode} local_only={int(local_files_only)}. "
                "If you want offline startup, either keep the Hugging Face cache complete "
                "or set GROUNDING_DINO_LOCAL_PATH to a local snapshot directory."
            ) from exc
        print("[grounding-dino] model ready")

    def detect_best_bbox(self, image_bgr):
        pil_image = self.Image.fromarray(image_bgr[:, :, ::-1])

        inputs = self.processor(images=pil_image, text=self.text_prompt, return_tensors="pt")
        inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}

        with self.torch.no_grad():
            outputs = self.model(**inputs)

        results = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            threshold=self.box_threshold,
            text_threshold=self.text_threshold,
            target_sizes=[pil_image.size[::-1]],
        )[0]

        detections = []
        boxes = results.get("boxes", [])
        scores = results.get("scores", [])
        labels = results.get("labels", [])
        for box, score, label in zip(boxes, scores, labels):
            det = {
                "box": [float(v) for v in box.tolist()],
                "score": float(score),
                "label": str(label),
            }
            det["heuristic_score"] = score_detection_heuristic(det, image_bgr.shape)
            detections.append(det)

        if not detections:
            return None, 0.0, "not_found", 0.0, 0

        top_index = max(range(len(detections)), key=lambda i: detections[i]["heuristic_score"])
        best = detections[top_index]
        return best["box"], float(best["score"]), str(best["label"]), float(best["heuristic_score"]), len(detections)


def main():
    node = Node()
    detector = GroundingDINODetector()
    latest_image = None
    latest_image_meta = None
    pending_trigger = None
    pending_trigger_min_frame_seq = -1
    require_fresh_image = _truthy(os.getenv("GROUNDING_DINO_REQUIRE_FRESH_IMAGE_ON_TRIGGER", "0"))

    for event in node:
        if event["type"] != "INPUT":
            continue

        if event["id"] == "image_depth":
            latest_image, latest_image_meta = decode_bgr_image(event)
            if pending_trigger is None or latest_image is None or latest_image_meta is None:
                continue
            if require_fresh_image:
                latest_seq = int(latest_image_meta.get("camera_frame_seq", -1))
                if latest_seq <= int(pending_trigger_min_frame_seq):
                    continue
            trigger = pending_trigger
        elif event["id"] == "vision_trigger":
            try:
                trigger = json.loads(event["value"][0].as_py())
            except Exception:
                trigger = {"task_id": "unknown", "valve_id": -1, "direction": "ccw", "stage": "align"}
            pending_trigger = trigger
            pending_trigger_min_frame_seq = int(latest_image_meta.get("camera_frame_seq", -1)) if latest_image_meta else -1
            if require_fresh_image:
                print(
                    "[grounding-dino] waiting for fresh image after trigger "
                    f"last_frame_seq={pending_trigger_min_frame_seq}"
                )
                continue
            if latest_image is None or latest_image_meta is None:
                print("[grounding-dino] trigger received before image, waiting for next frame")
                continue
        else:
            continue

        width = int(latest_image_meta.get("width", latest_image.shape[1]))
        height = int(latest_image_meta.get("height", latest_image.shape[0]))

        box, raw_score, best_label, heuristic_score, total_count = detector.detect_best_bbox(latest_image)
        if box is None:
            print("[grounding-dino] no bbox found")
            continue

        bbox = clamp_bbox_xyxy(box, width, height)
        if bbox is None:
            print(f"[grounding-dino] invalid bbox after clamp: {box}")
            continue
        if raw_score < detector.min_score:
            print(
                f"[grounding-dino] bbox score too low: raw={raw_score:.3f} < min={detector.min_score:.3f}; bbox={bbox}"
            )
            continue

        pending_trigger = None
        pending_trigger_min_frame_seq = -1
        camera_frame_id = str(latest_image_meta.get("camera_frame_id", ""))
        camera_frame_seq = int(latest_image_meta.get("camera_frame_seq", -1))
        node.send_output(
            "bbox",
            pa.array(bbox),
            metadata={
                "encoding": "xyxy",
                "image_id": "image_depth",
                "task_id": str(trigger.get("task_id", "unknown")),
                "valve_id": int(trigger.get("valve_id", -1)),
                "vision_stage": str(trigger.get("stage", "align")),
                "direction": str(trigger.get("direction", "ccw")).lower(),
                "detector_source": "grounding_dino",
                "detector_reason": f"label={best_label}; candidates={total_count}",
                "detector_score": float(raw_score),
                "detector_heuristic_score": float(heuristic_score),
                "detector_model": str(detector.model_id),
                "camera_frame_id": camera_frame_id,
                "camera_frame_seq": int(camera_frame_seq),
                "capture_unix_ns": int(latest_image_meta.get("capture_unix_ns", 0)),
                "capture_monotonic_ns": int(latest_image_meta.get("capture_monotonic_ns", 0)),
            },
        )
        print(
            f"[grounding-dino] bbox -> {bbox}, raw={raw_score:.3f}, heuristic={heuristic_score:.3f}, "
            f"label={best_label}, candidates={total_count}, frame_id={camera_frame_id}, trigger={trigger}"
        )


if __name__ == "__main__":
    main()
