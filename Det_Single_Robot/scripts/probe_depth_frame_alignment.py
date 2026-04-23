#!/usr/bin/env python3
import argparse
import importlib.util
import json
import sys
from collections import Counter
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


def load_mask(mask_path: Path):
    if cv2 is None:
        raise RuntimeError("opencv-python is required for alignment probing")
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise RuntimeError(f"failed to read mask: {mask_path}")
    return np.where(mask > 0, 255, 0).astype(np.uint8)


def load_reference_meta(session_dir: Path, eval_dir: Path, frame_name: str, direction: str):
    meta = json.loads((session_dir / frame_name / "meta.json").read_text(encoding="utf-8"))
    bbox_json = eval_dir / frame_name / "bbox.json"
    sam_json = eval_dir / frame_name / "sam2.json"
    if bbox_json.exists():
        meta.update(json.loads(bbox_json.read_text(encoding="utf-8")))
    if sam_json.exists():
        meta.update(json.loads(sam_json.read_text(encoding="utf-8")))
    meta["task_id"] = frame_name
    meta["direction"] = str(direction)
    return meta


def run_case(geometry_module, session_dir: Path, eval_dir: Path, mask_frame: str, depth_frame: str, direction: str):
    mask_path = eval_dir / mask_frame / "mask.png"
    depth_path = session_dir / depth_frame / "depth_m.npy"
    if not mask_path.exists() or not depth_path.exists():
        raise RuntimeError(f"incomplete probe pair: mask={mask_path} depth={depth_path}")
    mask_u8 = load_mask(mask_path)
    depth_m = np.load(str(depth_path)).astype(np.float32)
    meta = load_reference_meta(session_dir, eval_dir, mask_frame, direction)
    meta.update(
        {
            "probe_mask_frame": str(mask_frame),
            "probe_depth_frame": str(depth_frame),
            "probe_depth_seq_delta": int(int(depth_frame.split("_")[-1]) - int(mask_frame.split("_")[-1])),
        }
    )
    try:
        _, out_meta = geometry_module.build_geometry(mask_u8, depth_m, meta)
        return {
            "mask_frame": str(mask_frame),
            "depth_frame": str(depth_frame),
            "depth_seq_delta": int(meta["probe_depth_seq_delta"]),
            "build_ok": True,
            "geometry_valid": bool(int(out_meta.get("geometry_valid", 0))),
            "reason": str(out_meta.get("gate_reason", "ok")),
            "confidence": float(out_meta.get("confidence", 0.0)),
            "slot_image_u": float(out_meta.get("slot_image_u", 0.0)),
            "slot_image_v": float(out_meta.get("slot_image_v", 0.0)),
            "candidate_evidence": float(out_meta.get("candidate_evidence", 0.0)),
            "sweep_hits": int(out_meta.get("sweep_hits", 0)),
            "overlap_ratio": float(out_meta.get("overlap_ratio", 0.0)),
            "gap_span_deg": float(out_meta.get("gap_span_deg", 0.0)),
        }
    except Exception as exc:
        return {
            "mask_frame": str(mask_frame),
            "depth_frame": str(depth_frame),
            "depth_seq_delta": int(meta["probe_depth_seq_delta"]),
            "build_ok": False,
            "geometry_valid": False,
            "reason": f"build_failed:{exc}",
            "confidence": 0.0,
        }


def summarize(results):
    groups = {}
    for item in results:
        groups.setdefault(int(item["depth_seq_delta"]), []).append(item)
    summary = {}
    for delta, items in sorted(groups.items()):
        valid_count = sum(1 for item in items if bool(item.get("geometry_valid", False)))
        build_ok_count = sum(1 for item in items if bool(item.get("build_ok", False)))
        reasons = Counter(str(item.get("reason", "unknown")) for item in items)
        summary[str(delta)] = {
            "cases": len(items),
            "build_ok": int(build_ok_count),
            "geometry_valid": int(valid_count),
            "top_reasons": reasons.most_common(6),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description="Probe whether depth/frame misalignment can break slot geometry.")
    parser.add_argument(
        "session_dir",
        help="Captured session directory, e.g. Det_Single_Robot/real_capture/valve_real_01",
    )
    parser.add_argument(
        "--eval-dir",
        default="",
        help="Evaluation directory containing mask.png per frame. Defaults to <session_dir>/evaluation_current_pipeline",
    )
    parser.add_argument("--direction", default="ccw", choices=["cw", "ccw"])
    parser.add_argument(
        "--offsets",
        default="-1,0,1",
        help="Comma separated depth frame offsets to probe, e.g. -1,0,1",
    )
    parser.add_argument(
        "--output",
        default="Det_Single_Robot/out/frame_sync_probe_summary.json",
        help="Where to write the summary JSON",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    session_dir = Path(args.session_dir).expanduser()
    if not session_dir.is_absolute():
        session_dir = repo_root / session_dir
    eval_dir = Path(args.eval_dir).expanduser() if args.eval_dir else session_dir / "evaluation_current_pipeline"
    if not eval_dir.is_absolute():
        eval_dir = repo_root / eval_dir
    output_path = Path(args.output).expanduser()
    if not output_path.is_absolute():
        output_path = repo_root / output_path

    geometry_module = load_module(
        "box_to_pose_alignment_probe",
        repo_root / "Det_Single_Robot/python_nodes/dora-box-to-pose/dora_box_to_pose/main.py",
    )

    offsets = []
    for item in str(args.offsets).split(","):
        item = item.strip()
        if item:
            offsets.append(int(item))
    frame_dirs = sorted([path for path in session_dir.iterdir() if path.is_dir() and path.name.startswith("frame_")])
    frame_names = [path.name for path in frame_dirs if (eval_dir / path.name / "mask.png").exists()]
    results = []
    for frame_name in frame_names:
        frame_index = int(frame_name.split("_")[-1])
        for delta in offsets:
            depth_index = frame_index + int(delta)
            depth_name = f"frame_{depth_index:03d}"
            if not (session_dir / depth_name / "depth_m.npy").exists():
                continue
            result = run_case(geometry_module, session_dir, eval_dir, frame_name, depth_name, args.direction)
            results.append(result)
            print(
                f"[probe-depth-alignment] mask={frame_name} depth={depth_name} "
                f"delta={delta:+d} build_ok={int(result['build_ok'])} "
                f"valid={int(result['geometry_valid'])} reason={result['reason']}"
            )

    summary = {
        "session_dir": str(session_dir),
        "eval_dir": str(eval_dir),
        "offsets": offsets,
        "summary_by_delta": summarize(results),
        "results": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[probe-depth-alignment] wrote summary to {output_path}")


if __name__ == "__main__":
    main()
