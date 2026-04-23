import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

try:
    import cv2
except Exception:
    cv2 = None


def load_module(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load module spec: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def depth_to_vis(depth_m: np.ndarray) -> np.ndarray:
    valid = np.isfinite(depth_m) & (depth_m > 0.0)
    vis = np.zeros(depth_m.shape + (3,), dtype=np.uint8)
    if not np.any(valid) or cv2 is None:
        return vis
    lo = float(np.percentile(depth_m[valid], 2.0))
    hi = float(np.percentile(depth_m[valid], 98.0))
    norm = np.clip((depth_m - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    vis = cv2.applyColorMap((norm * 255.0).astype(np.uint8), cv2.COLORMAP_JET)
    vis[~valid] = 0
    return vis


def build_preview(color_bgr: np.ndarray, depth_m: np.ndarray, sample_idx: int, session_name: str) -> np.ndarray:
    if cv2 is None:
        return color_bgr
    depth_vis = depth_to_vis(depth_m)
    color = np.ascontiguousarray(color_bgr)
    if color.shape[:2] != depth_vis.shape[:2]:
        depth_vis = cv2.resize(depth_vis, (color.shape[1], color.shape[0]), interpolation=cv2.INTER_NEAREST)
    preview = np.hstack([color, depth_vis])
    text_lines = [
        f"session: {session_name}",
        f"saved: {sample_idx}",
        "SPACE: save current frame",
        "Q: quit",
    ]
    y = 28
    for line in text_lines:
        cv2.putText(preview, line, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2, cv2.LINE_AA)
        y += 30
    return preview


def save_sample(sample_dir: Path, color_bgr: np.ndarray, depth_m: np.ndarray, meta: dict):
    sample_dir.mkdir(parents=True, exist_ok=True)
    if cv2 is None:
        raise RuntimeError("opencv is required to save preview images")
    color_path = sample_dir / "color.png"
    depth_npy_path = sample_dir / "depth_m.npy"
    depth_vis_path = sample_dir / "depth_vis.png"
    meta_path = sample_dir / "meta.json"
    ok = cv2.imwrite(str(color_path), color_bgr)
    if not ok:
        raise RuntimeError(f"failed to save color image: {color_path}")
    np.save(str(depth_npy_path), np.ascontiguousarray(depth_m, dtype=np.float32))
    ok = cv2.imwrite(str(depth_vis_path), depth_to_vis(depth_m))
    if not ok:
        raise RuntimeError(f"failed to save depth preview: {depth_vis_path}")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def apply_default_camera_env():
    defaults = {
        "CAMERA_BACKEND": "orbbec",
        "CAMERA_ENABLE_SYNC": "1",
        "CAMERA_ALIGN_MODE": "filter",
        "CAMERA_COLOR_WIDTH": "848",
        "CAMERA_COLOR_HEIGHT": "480",
        "CAMERA_DEPTH_WIDTH": "848",
        "CAMERA_DEPTH_HEIGHT": "480",
        "CAMERA_FPS": "30",
        "CAMERA_FRAME_TIMEOUT_MS": "150",
        "CAMERA_READ_RETRIES": "4",
        "CAMERA_CAPTURE_ERROR_LOG_EVERY": "20",
        "CAMERA_DEBUG_SAVE_IMAGE_ONCE": "0",
    }
    for key, value in defaults.items():
        os.environ.setdefault(key, value)


def main():
    parser = argparse.ArgumentParser(description="Capture aligned real RGBD samples from the current Orbbec setup.")
    parser.add_argument("--output-dir", default="Det_Single_Robot/real_capture", help="Directory to store captured sessions.")
    parser.add_argument("--session-name", default="", help="Optional session folder name. Defaults to timestamp.")
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="Optional limit. 0 means unlimited until you press Q.",
    )
    parser.add_argument(
        "--warmup-frames",
        type=int,
        default=12,
        help="Discard this many initial frames before interactive capture.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    apply_default_camera_env()
    camera_module = load_module(
        "dora_camera_capture_module",
        repo_root / "Det_Single_Robot/python_nodes/dora-camera/dora_camera/main.py",
    )
    if cv2 is None:
        raise RuntimeError("opencv-python is required for interactive capture preview")

    camera = camera_module.build_camera()
    session_name = args.session_name.strip() or time.strftime("session_%Y%m%d_%H%M%S")
    output_dir = repo_root / args.output_dir / session_name
    output_dir.mkdir(parents=True, exist_ok=True)

    session_meta = {
        "session_name": session_name,
        "created_at_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "camera_backend": "orbbec",
        "notes": "Aligned RGBD capture for offline valve geometry evaluation.",
        "samples": [],
    }

    print(f"[capture-real-rgbd] output session: {output_dir}")
    print("[capture-real-rgbd] warmup frames...")
    for _ in range(max(0, int(args.warmup_frames))):
        camera.read()

    sample_idx = 0
    window_name = "Real RGBD Capture"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    while True:
        color_bgr, depth_m, meta = camera.read()
        preview = build_preview(color_bgr, depth_m, sample_idx, session_name)
        cv2.imshow(window_name, preview)
        key = cv2.waitKey(1) & 0xFF

        if key in [ord("q"), ord("Q"), 27]:
            break
        if key != ord(" "):
            continue

        sample_name = f"frame_{sample_idx:03d}"
        sample_dir = output_dir / sample_name
        sample_meta = {
            "sample_name": sample_name,
            "captured_at_local": time.strftime("%Y-%m-%d %H:%M:%S"),
            "width": int(meta["width"]),
            "height": int(meta["height"]),
            "focal": [float(meta["focal"][0]), float(meta["focal"][1])],
            "resolution": [float(meta["resolution"][0]), float(meta["resolution"][1])],
            "camera_backend": str(meta.get("camera_backend", "unknown")),
            "camera_name": str(meta.get("camera_name", "")),
            "encoding": "bgr8+depth_m",
            "depth_scale_reported": float(meta.get("depth_scale_reported", 0.0)),
            "depth_scale_used": float(meta.get("depth_scale_used", 0.0)),
        }
        save_sample(sample_dir, color_bgr, depth_m, sample_meta)
        session_meta["samples"].append(sample_meta)
        (output_dir / "session_meta.json").write_text(json.dumps(session_meta, ensure_ascii=False, indent=2), encoding="utf-8")
        sample_idx += 1
        print(f"[capture-real-rgbd] saved {sample_name}")

        if int(args.max_samples) > 0 and sample_idx >= int(args.max_samples):
            break

    cv2.destroyAllWindows()
    camera.stop()
    print(f"[capture-real-rgbd] done, saved {sample_idx} samples -> {output_dir}")


if __name__ == "__main__":
    main()
