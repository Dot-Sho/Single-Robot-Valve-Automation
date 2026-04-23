import argparse
import importlib.util
import json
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


def draw_bbox(image_bgr: np.ndarray, bbox_xyxy, label: str):
    overlay = image_bgr.copy()
    x1, y1, x2, y2 = [int(round(float(v))) for v in bbox_xyxy]
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 255), 2)
    cv2.putText(overlay, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
    return overlay


def draw_mask_overlay(image_bgr: np.ndarray, mask_u8: np.ndarray):
    overlay = image_bgr.copy()
    green = np.zeros_like(overlay)
    green[:, :] = np.array([0, 255, 0], dtype=np.uint8)
    alpha = np.where(mask_u8[..., None] > 0, 0.35, 0.0).astype(np.float32)
    overlay = np.clip(overlay.astype(np.float32) * (1.0 - alpha) + green.astype(np.float32) * alpha, 0.0, 255.0).astype(
        np.uint8
    )
    if cv2 is not None:
        contours, _ = cv2.findContours(np.array(mask_u8 > 0, dtype=np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(overlay, contours, -1, (255, 255, 255), 2)
    return overlay


def project_cam_point(point_xyz, fx, fy, cx, cy):
    if point_xyz is None or len(point_xyz) < 3:
        return None
    x, y, z = [float(v) for v in point_xyz[:3]]
    if z <= 1e-9:
        return None
    return [float(fx) * x / z + float(cx), float(fy) * y / z + float(cy)]


def draw_geometry_overlay(image_bgr: np.ndarray, geometry_vec, geometry_meta: dict):
    overlay = image_bgr.copy()
    fx = float(geometry_meta.get("focal", [0.0, 0.0])[0]) if geometry_meta.get("focal", None) is not None else 0.0
    fy = float(geometry_meta.get("focal", [0.0, 0.0])[1]) if geometry_meta.get("focal", None) is not None else 0.0
    cx = float(geometry_meta.get("resolution", [0.0, 0.0])[0]) if geometry_meta.get("resolution", None) is not None else 0.0
    cy = float(geometry_meta.get("resolution", [0.0, 0.0])[1]) if geometry_meta.get("resolution", None) is not None else 0.0
    center = project_cam_point(geometry_vec[:3], fx, fy, cx, cy) if geometry_vec is not None else None
    junction = project_cam_point(geometry_vec[3:6], fx, fy, cx, cy) if geometry_vec is not None else None
    slot = project_cam_point(geometry_vec[10:13], fx, fy, cx, cy) if geometry_vec is not None else None
    if center is None and None not in [geometry_meta.get("center_image_u"), geometry_meta.get("center_image_v")]:
        center = [geometry_meta.get("center_image_u"), geometry_meta.get("center_image_v")]
    if junction is None and None not in [geometry_meta.get("junction_image_u"), geometry_meta.get("junction_image_v")]:
        junction = [geometry_meta.get("junction_image_u"), geometry_meta.get("junction_image_v")]
    if slot is None and None not in [geometry_meta.get("slot_image_u"), geometry_meta.get("slot_image_v")]:
        slot = [geometry_meta.get("slot_image_u"), geometry_meta.get("slot_image_v")]
    outer_r = geometry_meta.get("outer_radius_image_px")

    if center is not None and outer_r is not None:
        cv2.circle(
            overlay,
            (int(round(float(center[0]))), int(round(float(center[1])))),
            int(round(float(outer_r))),
            (90, 200, 255),
            2,
        )
    if junction is not None:
        cv2.drawMarker(
            overlay,
            (int(round(float(junction[0]))), int(round(float(junction[1])))),
            (255, 255, 255),
            markerType=cv2.MARKER_TILTED_CROSS,
            markerSize=12,
            thickness=2,
        )
    if slot is not None:
        cv2.circle(
            overlay,
            (int(round(float(slot[0]))), int(round(float(slot[1])))),
            5,
            (0, 255, 120),
            -1,
        )
    if junction is not None and slot is not None:
        cv2.line(
            overlay,
            (int(round(float(junction[0]))), int(round(float(junction[1])))),
            (int(round(float(slot[0]))), int(round(float(slot[1])))),
            (0, 255, 120),
            2,
        )
    text = (
        f"valid={int(geometry_meta.get('geometry_valid', 0))} "
        f"conf={float(geometry_meta.get('confidence', 0.0)):.2f} "
        f"side={geometry_meta.get('selected_side', '')} "
        f"reason={geometry_meta.get('gate_reason', 'ok')}"
    )
    cv2.putText(overlay, text, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
    return overlay


def main():
    parser = argparse.ArgumentParser(description="Replay captured real RGBD frames through DINO + SAM2 + explicit geometry.")
    parser.add_argument("session_dir", help="Captured session directory produced by capture_real_rgbd_dataset.py")
    parser.add_argument(
        "--output-dir",
        default="",
        help="Optional output directory. Defaults to <session_dir>/evaluation_current_pipeline",
    )
    parser.add_argument(
        "--direction",
        default="ccw",
        choices=["cw", "ccw"],
        help="Valve rotation direction used during candidate filtering.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="Optional sample limit. 0 means evaluate all captured frames.",
    )
    parser.add_argument(
        "--only-sample",
        default="",
        help="Optional sample folder name, e.g. frame_000.",
    )
    parser.add_argument(
        "--no-bbox-cache",
        action="store_true",
        help="Disable bbox cache reuse and force running Grounding DINO again.",
    )
    args = parser.parse_args()

    if cv2 is None:
        raise RuntimeError("opencv-python is required for dataset evaluation")

    repo_root = Path(__file__).resolve().parents[2]
    session_dir = Path(args.session_dir).expanduser()
    if not session_dir.is_absolute():
        session_dir = repo_root / session_dir
    if not session_dir.exists():
        capture_root = repo_root / "Det_Single_Robot/real_capture"
        known_sessions = []
        if capture_root.exists():
            known_sessions = sorted([path.name for path in capture_root.iterdir() if path.is_dir()])
        known_text = ", ".join(known_sessions) if known_sessions else "<none>"
        raise RuntimeError(
            "session_dir not found: "
            f"{session_dir}\n"
            f"known sessions under {capture_root}: {known_text}\n"
            "please capture real RGBD frames first, e.g.:\n"
            "python Det_Single_Robot/scripts/capture_real_rgbd_dataset.py --session-name valve_real_01"
        )

    output_dir = Path(args.output_dir).expanduser() if args.output_dir else session_dir / "evaluation_current_pipeline"
    if not output_dir.is_absolute():
        output_dir = repo_root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    dino_module = load_module(
        "grounding_dino_eval_module",
        repo_root / "Det_Single_Robot/python_nodes/dora-grounding-dino/dora_grounding_dino/main.py",
    )
    sam2_module = load_module(
        "sam2_eval_module",
        repo_root / "Det_Single_Robot/python_nodes/dora-sam2-mask/dora_sam2_mask/main.py",
    )
    geometry_module = load_module(
        "box_to_pose_eval_module",
        repo_root / "Det_Single_Robot/python_nodes/dora-box-to-pose/dora_box_to_pose/main.py",
    )

    detector = None
    detector_unavailable = False
    segmenter = sam2_module.SAM2Segmenter()

    sample_dirs = sorted([path for path in session_dir.iterdir() if path.is_dir() and path.name.startswith("frame_")])
    if args.only_sample.strip():
        sample_dirs = [path for path in sample_dirs if path.name == args.only_sample.strip()]
    if int(args.max_samples) > 0:
        sample_dirs = sample_dirs[: int(args.max_samples)]
    if not sample_dirs:
        raise RuntimeError(f"no captured frame_* folders found in {session_dir}")

    summary = []
    total = len(sample_dirs)
    for idx, sample_dir in enumerate(sample_dirs, start=1):
        print(f"[evaluate-real-rgbd] [{idx}/{total}] {sample_dir.name}")
        color_path = sample_dir / "color.png"
        depth_path = sample_dir / "depth_m.npy"
        meta_path = sample_dir / "meta.json"
        if not color_path.exists() or not depth_path.exists() or not meta_path.exists():
            print(f"[evaluate-real-rgbd] skip incomplete sample: {sample_dir.name}")
            continue

        image_bgr = cv2.imread(str(color_path), cv2.IMREAD_COLOR)
        depth_m = np.load(str(depth_path)).astype(np.float32)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        width = int(meta.get("width", image_bgr.shape[1]))
        height = int(meta.get("height", image_bgr.shape[0]))
        sample_out_dir = output_dir / sample_dir.name
        sample_out_dir.mkdir(parents=True, exist_ok=True)

        bbox_cache_path = sample_out_dir / "bbox.json"
        bbox = None
        raw_score = 0.0
        heuristic_score = 0.0
        total_count = 0
        best_label = ""
        if (not args.no_bbox_cache) and bbox_cache_path.exists():
            try:
                bbox_cache = json.loads(bbox_cache_path.read_text(encoding="utf-8"))
                bbox = bbox_cache.get("bbox_xyxy")
                raw_score = float(bbox_cache.get("detector_score", 0.0))
                heuristic_score = float(bbox_cache.get("detector_heuristic_score", 0.0))
                best_label = str(bbox_cache.get("detector_label", bbox_cache.get("detector_reason", "cached")))
                total_count = int(bbox_cache.get("detector_candidate_count", 0))
                print(f"[evaluate-real-rgbd] using cached bbox for {sample_dir.name}: {bbox}")
            except Exception as exc:
                print(f"[evaluate-real-rgbd] invalid bbox cache for {sample_dir.name}, rerun dino: {exc}")
                bbox = None

        if bbox is None:
            if detector is None and not detector_unavailable:
                try:
                    detector = dino_module.GroundingDINODetector()
                except Exception as exc:
                    detector_unavailable = True
                    print(f"[evaluate-real-rgbd] Grounding DINO unavailable: {exc}")
            if detector is not None:
                print(f"[evaluate-real-rgbd] running Grounding DINO on {sample_dir.name} ...")
                dino_t0 = time.perf_counter()
                bbox, raw_score, best_label, heuristic_score, total_count = detector.detect_best_bbox(image_bgr)
                print(
                    f"[evaluate-real-rgbd] DINO finished in {time.perf_counter() - dino_t0:.2f}s "
                    f"for {sample_dir.name}"
                )
        if bbox is None:
            result = {
                "sample": sample_dir.name,
                "bbox_found": False,
                "sam_mask_found": False,
                "geometry_valid": False,
                "reason": "bbox_not_found",
            }
            summary.append(result)
            continue

        bbox = dino_module.clamp_bbox_xyxy(bbox, width, height)
        bbox_meta = {
            "encoding": "xyxy",
            "image_id": "image_depth",
            "task_id": sample_dir.name,
            "valve_id": -1,
            "vision_stage": "offline_eval",
            "direction": str(args.direction),
            "detector_source": "grounding_dino",
            "detector_reason": f"label={best_label}; candidates={total_count}",
            "detector_score": float(raw_score),
            "detector_heuristic_score": float(heuristic_score),
            "detector_label": str(best_label),
            "detector_candidate_count": int(total_count),
        }
        bbox_vis = draw_bbox(image_bgr, bbox, f"{best_label} raw={raw_score:.3f} heur={heuristic_score:.3f}")

        print(f"[evaluate-real-rgbd] running SAM2 on {sample_dir.name} ...")
        sam_t0 = time.perf_counter()
        sam_probe_meta = dict(meta)
        sam_probe_meta.update(bbox_meta)
        mask_u8, mask_score, crop_box, sam_debug = segmenter.predict_mask(
            image_bgr,
            bbox,
            depth_m=depth_m,
            meta=sam_probe_meta,
        )
        print(
            f"[evaluate-real-rgbd] SAM2 finished in {time.perf_counter() - sam_t0:.2f}s "
            f"for {sample_dir.name}"
        )
        if mask_u8 is None:
            result = {
                "sample": sample_dir.name,
                "bbox_found": True,
                "sam_mask_found": False,
                "geometry_valid": False,
                "reason": "sam_mask_not_found",
                "bbox_xyxy": bbox,
                "detector_score": float(raw_score),
                "detector_heuristic_score": float(heuristic_score),
            }
            cv2.imwrite(str(output_dir / f"{sample_dir.name}_bbox.png"), bbox_vis)
            summary.append(result)
            continue

        mask_meta = dict(meta)
        mask_meta.update(bbox_meta)
        mask_meta.update(
            {
                "encoding": "mask_u8",
                "width": width,
                "height": height,
                "sam_model": "sam2.1_hiera_tiny",
                "sam_score": float(mask_score),
                "mask_area_px": int(np.count_nonzero(mask_u8)),
                "bbox_xyxy": ",".join(str(int(v)) for v in bbox),
                "crop_xyxy": ",".join(str(int(v)) for v in crop_box),
            }
        )
        mask_meta.update({str(k): v for k, v in sam_debug.items()})

        print(f"[evaluate-real-rgbd] running geometry on {sample_dir.name} ...")
        geom_t0 = time.perf_counter()
        try:
            vec, geometry_meta = geometry_module.build_geometry(mask_u8, depth_m, mask_meta)
        except Exception as exc:
            geometry_meta = geometry_module.build_invalid_geometry_meta(mask_meta, f"build_failed:{exc}")
            vec = [0.0] * 13
        print(
            f"[evaluate-real-rgbd] geometry finished in {time.perf_counter() - geom_t0:.2f}s "
            f"for {sample_dir.name}; valid={int(geometry_meta.get('geometry_valid', 0))} "
            f"conf={float(geometry_meta.get('confidence', 0.0)):.2f} "
            f"reason={geometry_meta.get('gate_reason', 'unknown')}"
        )

        result = {
            "sample": sample_dir.name,
            "bbox_found": True,
            "sam_mask_found": True,
            "bbox_xyxy": [int(v) for v in bbox],
            "detector_score": float(raw_score),
            "detector_heuristic_score": float(heuristic_score),
            "sam_score": float(mask_score),
            "sam_strategy": str(sam_debug.get("sam_strategy", "")),
            "sam_topology_score": float(sam_debug.get("sam_topology_score", 0.0)),
            "sam_ring_score": float(sam_debug.get("sam_ring_score", 0.0)),
            "sam_spoke_count": int(sam_debug.get("sam_spoke_count", 0)),
            "geometry_valid": bool(int(geometry_meta.get("geometry_valid", 0))),
            "geometry_confidence": float(geometry_meta.get("confidence", 0.0)),
            "geometry_gate_reason": str(geometry_meta.get("gate_reason", "unknown")),
            "target_definition": str(geometry_meta.get("target_definition", "")),
            "slot_center_definition": str(geometry_meta.get("slot_center_definition", "")),
            "method": str(geometry_meta.get("method", "")),
            "slot_model": str(geometry_meta.get("slot_model", "")),
            "selected_side": str(geometry_meta.get("selected_side", "")),
        }
        summary.append(result)

        cv2.imwrite(str(sample_out_dir / "bbox_overlay.png"), bbox_vis)
        cv2.imwrite(str(sample_out_dir / "mask_overlay.png"), draw_mask_overlay(image_bgr, mask_u8))
        cv2.imwrite(str(sample_out_dir / "geometry_overlay.png"), draw_geometry_overlay(image_bgr, vec, geometry_meta))
        cv2.imwrite(str(sample_out_dir / "mask.png"), (mask_u8 > 0).astype(np.uint8) * 255)
        (sample_out_dir / "bbox.json").write_text(json.dumps({"bbox_xyxy": bbox, **bbox_meta}, ensure_ascii=False, indent=2), encoding="utf-8")
        (sample_out_dir / "sam2.json").write_text(json.dumps({"mask_score": mask_score, "crop_xyxy": crop_box, **sam_debug}, ensure_ascii=False, indent=2), encoding="utf-8")
        (sample_out_dir / "geometry.json").write_text(
            json.dumps({"vector": [float(v) for v in vec], "metadata": geometry_meta}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[evaluate-real-rgbd] wrote summary -> {summary_path}")


if __name__ == "__main__":
    main()
