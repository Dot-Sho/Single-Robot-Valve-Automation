import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
from dora import Node

try:
    import cv2
except Exception:
    cv2 = None


REPO_ROOT = Path(__file__).resolve().parents[4]
PROJECT_ROOT = REPO_ROOT / "Det_Single_Robot"
DEFAULT_SAM2_REPO = REPO_ROOT / "external" / "sam2"
DEFAULT_SAM2_CONFIG = "configs/sam2.1/sam2.1_hiera_t.yaml"
DEFAULT_SAM2_CKPT = DEFAULT_SAM2_REPO / "checkpoints" / "sam2.1_hiera_tiny.pt"
def resolve_existing_path(raw_value, search_roots=()):
    path = Path(str(raw_value)).expanduser()
    candidates = []
    if path.is_absolute():
        candidates.append(path)
    else:
        candidates.append(Path.cwd() / path)
        for root in search_roots:
            if root is None:
                continue
            candidates.append(Path(root) / path)

    seen = set()
    ordered = []
    for candidate in candidates:
        try:
            key = str(candidate.resolve(strict=False))
        except Exception:
            key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        ordered.append(candidate)

    for candidate in ordered:
        if candidate.exists():
            return candidate, ordered
    return (ordered[0] if ordered else path), ordered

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


def decode_depth_image(event):
    meta = event.get("metadata", {})
    width = int(meta.get("width", 0))
    height = int(meta.get("height", 0))
    if width <= 0 or height <= 0:
        return None, None
    raw = event["value"].to_numpy(zero_copy_only=False)
    arr = np.array(raw, dtype=np.float32).ravel()
    if arr.size != width * height:
        return None, None
    return arr.reshape((height, width)), meta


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


def expand_bbox(box, width, height, margin_ratio):
    x1, y1, x2, y2 = [int(v) for v in box[:4]]
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    margin = int(round(max(bw, bh) * float(margin_ratio)))
    return [
        max(0, x1 - margin),
        max(0, y1 - margin),
        min(width - 1, x2 + margin),
        min(height - 1, y2 + margin),
    ]


def build_crop_strategies(box_xyxy, width, height, base_margin_ratio):
    margin_candidates = [
        max(0.04, float(base_margin_ratio) - 0.04),
        max(0.04, float(base_margin_ratio)),
        max(0.04, float(base_margin_ratio) + 0.05),
    ]
    seen = set()
    strategies = []
    for idx, margin_ratio in enumerate(margin_candidates):
        crop_box = expand_bbox(box_xyxy, width, height, margin_ratio)
        key = tuple(int(v) for v in crop_box)
        if key in seen:
            continue
        seen.add(key)
        strategies.append(
            {
                "name": f"margin_{idx}",
                "margin_ratio": float(margin_ratio),
                "crop_box": [int(v) for v in crop_box],
            }
        )
    return strategies


def _truthy(value):
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _safe_name(text):
    raw = str(text).strip()
    if not raw:
        return "unknown"
    keep = []
    for ch in raw:
        if ch.isalnum() or ch in {"-", "_", "."}:
            keep.append(ch)
        else:
            keep.append("_")
    return "".join(keep).strip("._") or "unknown"


def _frame_id(meta):
    return str(meta.get("camera_frame_id", "")).strip()


def _frame_seq(meta):
    try:
        return int(meta.get("camera_frame_seq", -1))
    except Exception:
        return -1


def _seq_delta(lhs, rhs):
    if lhs < 0 or rhs < 0:
        return 0
    return int(lhs - rhs)


def _capture_root():
    raw = str(os.getenv("VISION_DEBUG_CAPTURE_DIR", "")).strip()
    if not raw:
        return None
    root = Path(raw)
    if not root.is_absolute():
        root = REPO_ROOT / root
    return root


def _capture_limit():
    try:
        return max(0, int(os.getenv("VISION_DEBUG_CAPTURE_LIMIT", "32")))
    except Exception:
        return 32


def _capture_dir_for_meta(meta):
    root = _capture_root()
    if root is None:
        return None
    task_name = _safe_name(meta.get("task_id", "task"))
    frame_name = _safe_name(meta.get("camera_frame_id", f"seq_{_frame_seq(meta):06d}"))
    return root / task_name / frame_name


def _write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _append_trace(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _draw_bbox_overlay(image_bgr, bbox_xyxy, label_text):
    overlay = image_bgr.copy()
    x1, y1, x2, y2 = [int(round(float(v))) for v in bbox_xyxy]
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 255), 2)
    cv2.putText(
        overlay,
        str(label_text),
        (x1, max(20, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return overlay


def _draw_mask_overlay(image_bgr, mask_u8):
    overlay = image_bgr.copy()
    green = np.zeros_like(overlay)
    green[:, :] = np.array([0, 255, 0], dtype=np.uint8)
    alpha = np.where(mask_u8[..., None] > 0, 0.35, 0.0).astype(np.float32)
    overlay = np.clip(overlay.astype(np.float32) * (1.0 - alpha) + green.astype(np.float32) * alpha, 0.0, 255.0).astype(
        np.uint8
    )
    contours, _ = cv2.findContours(np.array(mask_u8 > 0, dtype=np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(overlay, contours, -1, (255, 255, 255), 2)
    return overlay


def _save_depth_visualization(path: Path, depth_m):
    valid = np.array(depth_m, dtype=np.float32)
    depth_vis = np.zeros((valid.shape[0], valid.shape[1], 3), dtype=np.uint8)
    good = np.isfinite(valid) & (valid > 0.0)
    if np.any(good):
        lo = float(np.percentile(valid[good], 5))
        hi = float(np.percentile(valid[good], 95))
        if hi <= lo:
            hi = lo + 1e-3
        scaled = np.clip((valid - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        gray = (scaled * 255.0).astype(np.uint8)
        depth_vis = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
        depth_vis[~good] = 0
    cv2.imwrite(str(path), depth_vis)


def maybe_save_sam_capture(image_bgr, depth_m, bbox_xyxy, mask_u8, metadata, debug_payload, saved_keys):
    if cv2 is None:
        return
    root = _capture_root()
    if root is None:
        return
    capture_dir = _capture_dir_for_meta(metadata)
    if capture_dir is None:
        return
    capture_key = str(capture_dir)
    if capture_key in saved_keys:
        return
    if len(saved_keys) >= _capture_limit():
        return
    capture_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(capture_dir / "rgb.png"), image_bgr)
    np.save(str(capture_dir / "depth_m.npy"), np.array(depth_m, dtype=np.float32))
    _save_depth_visualization(capture_dir / "depth_vis.png", depth_m)
    _write_json(
        capture_dir / "bbox.json",
        {
            "bbox_xyxy": [int(round(float(v))) for v in bbox_xyxy],
            "camera_frame_id": str(metadata.get("camera_frame_id", "")),
            "bbox_source_frame_id": str(metadata.get("bbox_source_frame_id", "")),
            "depth_frame_id": str(metadata.get("depth_frame_id", "")),
            "bbox_image_match": int(metadata.get("bbox_image_match", 0)),
            "depth_image_match": int(metadata.get("depth_image_match", 0)),
            "detector_reason": str(metadata.get("detector_reason", "")),
            "task_id": str(metadata.get("task_id", "")),
        },
    )
    cv2.imwrite(
        str(capture_dir / "bbox_overlay.png"),
        _draw_bbox_overlay(image_bgr, bbox_xyxy, f"bbox frame={metadata.get('bbox_source_frame_id', '')}"),
    )
    cv2.imwrite(str(capture_dir / "mask.png"), np.array(mask_u8, dtype=np.uint8))
    cv2.imwrite(str(capture_dir / "mask_overlay.png"), _draw_mask_overlay(image_bgr, mask_u8))
    _write_json(capture_dir / "sam_debug.json", dict(debug_payload))
    _append_trace(
        capture_dir / "trace.jsonl",
        {
            "node": "dora-sam2-mask",
            "task_id": str(metadata.get("task_id", "")),
            "camera_frame_id": str(metadata.get("camera_frame_id", "")),
            "bbox_source_frame_id": str(metadata.get("bbox_source_frame_id", "")),
            "depth_frame_id": str(metadata.get("depth_frame_id", "")),
            "bbox_image_match": int(metadata.get("bbox_image_match", 0)),
            "depth_image_match": int(metadata.get("depth_image_match", 0)),
            "bbox_image_seq_delta": int(metadata.get("bbox_image_seq_delta", 0)),
            "depth_image_seq_delta": int(metadata.get("depth_image_seq_delta", 0)),
            "sam_score": float(metadata.get("sam_score", 0.0)),
            "mask_area_px": int(metadata.get("mask_area_px", 0)),
        },
    )
    saved_keys.add(capture_key)


def largest_component(binary_mask, min_area_px=0):
    mask = np.array(binary_mask, dtype=np.uint8)
    if mask.size == 0 or int(np.count_nonzero(mask)) == 0:
        return mask

    if cv2 is None:
        return mask

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return mask

    best_label = 0
    best_area = 0
    for label in range(1, num_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < int(min_area_px):
            continue
        if area > best_area:
            best_area = area
            best_label = label

    if best_label <= 0:
        return np.zeros_like(mask)
    return np.where(labels == best_label, 1, 0).astype(np.uint8)


def select_prompt_component(binary_mask, point_coords=None, point_labels=None, min_area_px=0):
    mask = np.array(binary_mask > 0, dtype=np.uint8)
    if int(np.count_nonzero(mask)) == 0:
        return mask
    if cv2 is None:
        return mask

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return mask

    positives = []
    if point_coords is not None and point_labels is not None:
        for coord, label in zip(np.array(point_coords).tolist(), np.array(point_labels).tolist()):
            if int(label) > 0:
                positives.append((float(coord[0]), float(coord[1])))

    best_label = 0
    best_key = (-1, -1)
    fallback_label = 0
    fallback_area = 0
    h, w = mask.shape[:2]

    for label in range(1, num_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < int(min_area_px):
            continue
        if area > fallback_area:
            fallback_area = area
            fallback_label = label

        positive_hits = 0
        for u, v in positives:
            uu = max(0, min(int(round(u)), w - 1))
            vv = max(0, min(int(round(v)), h - 1))
            if int(labels[vv, uu]) == int(label):
                positive_hits += 1
        key = (int(positive_hits), int(area))
        if key > best_key:
            best_key = key
            best_label = label

    chosen_label = best_label if best_key[0] > 0 else fallback_label
    if chosen_label <= 0:
        return np.zeros_like(mask)
    return np.where(labels == chosen_label, 1, 0).astype(np.uint8)


def collect_outer_contour_points(mask_u8):
    if cv2 is None:
        return None
    contours, _ = cv2.findContours(np.array(mask_u8 > 0, dtype=np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    points = [contour[:, 0, :].astype(np.float64) for contour in contours if contour.shape[0] >= 3]
    if not points:
        return None
    return np.concatenate(points, axis=0)


def sample_mask_ray(mask_u8, center_u, center_v, theta_rad, r_min, r_max, num_steps):
    radii = np.linspace(float(r_min), float(r_max), num=max(2, int(num_steps)))
    values = []
    h, w = mask_u8.shape[:2]
    for radius in radii:
        uu = float(center_u) + float(radius) * math.cos(float(theta_rad))
        vv = float(center_v) + float(radius) * math.sin(float(theta_rad))
        u = max(0, min(int(round(uu)), w - 1))
        v = max(0, min(int(round(vv)), h - 1))
        values.append(int(mask_u8[v, u] > 0))
    return radii, np.array(values, dtype=np.uint8)


def circular_smooth(signal, kernel_size=9):
    arr = np.array(signal, dtype=np.float64).ravel()
    if arr.size == 0:
        return arr
    kernel_size = max(1, int(kernel_size))
    if kernel_size <= 1:
        return arr
    if kernel_size % 2 == 0:
        kernel_size += 1
    pad = kernel_size // 2
    kernel = np.ones((kernel_size,), dtype=np.float64) / float(kernel_size)
    wrapped = np.concatenate([arr[-pad:], arr, arr[:pad]])
    return np.convolve(wrapped, kernel, mode="valid")


def circular_segments(binary_mask):
    mask = np.array(binary_mask, dtype=bool).ravel()
    if mask.size == 0 or not np.any(mask):
        return []
    start_offset = int(np.argmin(mask.astype(np.int32)))
    rotated = np.roll(mask, -start_offset)
    segments = []
    active = False
    start = 0
    for idx, val in enumerate(rotated):
        if val and not active:
            start = idx
            active = True
        elif not val and active:
            segments.append(((start + start_offset) % mask.size, (idx + start_offset) % mask.size))
            active = False
    if active:
        segments.append(((start + start_offset) % mask.size, start_offset % mask.size))
    return segments


def circular_span(start_idx, end_idx, size):
    if int(end_idx) >= int(start_idx):
        return int(end_idx) - int(start_idx)
    return int(size) - int(start_idx) + int(end_idx)


def circular_mid_idx(start_idx, end_idx, size):
    return int((int(start_idx) + circular_span(start_idx, end_idx, size) // 2) % int(size))


def circular_distance_idx(idx_a, idx_b, size):
    diff = abs(int(idx_a) - int(idx_b))
    return min(diff, int(size) - diff)


def point_in_mask(mask_u8, u, v, radius_px=0):
    h, w = mask_u8.shape[:2]
    u0 = max(0, min(int(round(float(u))), w - 1))
    v0 = max(0, min(int(round(float(v))), h - 1))
    radius_px = max(0, int(round(float(radius_px))))
    if radius_px <= 0:
        return bool(mask_u8[v0, u0] > 0)
    y1 = max(0, v0 - radius_px)
    y2 = min(h - 1, v0 + radius_px)
    x1 = max(0, u0 - radius_px)
    x2 = min(w - 1, u0 + radius_px)
    return bool(np.any(mask_u8[y1 : y2 + 1, x1 : x2 + 1] > 0))


def restrict_to_prompt_disk(mask_u8, prompt_box, radius_scale=0.60):
    mask = np.array(mask_u8 > 0, dtype=np.uint8)
    if int(np.count_nonzero(mask)) == 0:
        return mask
    x1, y1, x2, y2 = [float(v) for v in prompt_box[:4]]
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    radius = max(8.0, float(radius_scale) * min(max(1.0, x2 - x1), max(1.0, y2 - y1)))
    h, w = mask.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    disk = ((xx - cx) ** 2 + (yy - cy) ** 2) <= radius ** 2
    return np.where(disk, mask, 0).astype(np.uint8)


def mask_component_stats(mask_u8):
    mask = np.array(mask_u8 > 0, dtype=np.uint8)
    total_area = int(np.count_nonzero(mask))
    if total_area <= 0 or cv2 is None:
        return {
            "component_count": int(total_area > 0),
            "largest_component_ratio": 1.0 if total_area > 0 else 0.0,
        }
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return {
            "component_count": int(total_area > 0),
            "largest_component_ratio": 1.0 if total_area > 0 else 0.0,
        }
    areas = [int(stats[label, cv2.CC_STAT_AREA]) for label in range(1, num_labels)]
    largest_area = max(areas) if areas else 0
    return {
        "component_count": int(len(areas)),
        "largest_component_ratio": float(largest_area) / max(float(total_area), 1.0),
    }


def mask_iou(mask_a_u8, mask_b_u8):
    mask_a = np.array(mask_a_u8 > 0, dtype=np.uint8)
    mask_b = np.array(mask_b_u8 > 0, dtype=np.uint8)
    inter = int(np.count_nonzero((mask_a > 0) & (mask_b > 0)))
    if inter <= 0:
        return 0.0
    union = int(np.count_nonzero((mask_a > 0) | (mask_b > 0)))
    if union <= 0:
        return 0.0
    return float(inter) / float(union)


def candidate_mask_quality(topology, component_stats, positive_score, negative_score, pred_iou):
    topology_score = float(topology.get("topology_score", 0.0))
    ring_score = float(topology.get("ring_score", 0.0))
    spoke_score = float(topology.get("spoke_score", 0.0))
    largest_ratio = float(component_stats.get("largest_component_ratio", 0.0))
    component_count = int(component_stats.get("component_count", 0))
    component_score = float(np.clip(1.0 - 0.16 * max(0, component_count - 1), 0.0, 1.0))
    return float(
        np.clip(
            0.34 * topology_score
            + 0.18 * ring_score
            + 0.12 * spoke_score
            + 0.12 * largest_ratio
            + 0.10 * component_score
            + 0.08 * float(positive_score)
            + 0.03 * float(negative_score)
            + 0.03 * float(np.clip(pred_iou, 0.0, 1.0)),
            0.0,
            1.0,
        )
    )


def fit_mask_outer_circle(mask_u8):
    if cv2 is None:
        return None
    contour_xy = collect_outer_contour_points(mask_u8)
    if contour_xy is None or contour_xy.shape[0] < 12:
        return None
    contour = contour_xy.astype(np.float32).reshape((-1, 1, 2))
    (center_u, center_v), radius_px = cv2.minEnclosingCircle(contour)
    if not np.isfinite(radius_px) or radius_px <= 8.0:
        return None
    return float(center_u), float(center_v), float(radius_px)


def refine_mask_with_depth(mask_u8, depth_m, prompt_box):
    mask = np.array(mask_u8 > 0, dtype=np.uint8)
    debug = {
        "sam_depth_refined": 0,
        "sam_depth_keep_ratio": 1.0,
        "sam_depth_band_m": 0.0,
        "sam_depth_reason": "depth_unavailable",
    }
    if cv2 is None or depth_m is None or mask.shape != depth_m.shape:
        return mask, debug

    base = np.array(mask > 0, dtype=np.uint8)
    if int(np.count_nonzero(base)) == 0:
        debug["sam_depth_reason"] = "empty_mask"
        return base, debug

    circle = fit_mask_outer_circle(base)
    if circle is None:
        debug["sam_depth_reason"] = "circle_unavailable"
        return base, debug
    center_u, center_v, outer_radius_px = circle

    yy, xx = np.mgrid[0 : base.shape[0], 0 : base.shape[1]]
    rr = np.hypot(xx - float(center_u), yy - float(center_v))
    radial_clip = rr <= float(outer_radius_px) * 1.08
    annulus = (
        (base > 0)
        & (depth_m > 0.0)
        & np.isfinite(depth_m)
        & (rr >= float(outer_radius_px) * 0.68)
        & (rr <= float(outer_radius_px) * 0.98)
    )
    if int(np.count_nonzero(annulus)) < 96:
        annulus = (
            (base > 0)
            & (depth_m > 0.0)
            & np.isfinite(depth_m)
            & (rr >= float(outer_radius_px) * 0.45)
            & (rr <= float(outer_radius_px) * 0.98)
        )
    depth_vals = depth_m[annulus]
    if depth_vals.size < 64:
        clipped = np.where(radial_clip, base, 0).astype(np.uint8)
        debug["sam_depth_reason"] = "insufficient_depth_samples"
        debug["sam_depth_keep_ratio"] = float(np.count_nonzero(clipped)) / max(float(np.count_nonzero(base)), 1.0)
        return clipped, debug

    depth_median = float(np.median(depth_vals))
    depth_mad = float(np.median(np.abs(depth_vals - depth_median)))
    depth_band_m = max(0.008, min(0.030, 3.5 * depth_mad if depth_mad > 1e-6 else 0.014))
    consistent = (depth_m > 0.0) & np.isfinite(depth_m) & (np.abs(depth_m - depth_median) <= depth_band_m)
    clipped = np.where(radial_clip, base, 0).astype(np.uint8)
    filtered = np.where((base > 0) & radial_clip & consistent, 1, 0).astype(np.uint8)
    filtered = cv2.morphologyEx(filtered, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    filtered = cv2.morphologyEx(filtered, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    candidate_masks = [
        ("radial_clip", clipped),
        ("depth_filtered", filtered),
    ]
    ranked_candidates = []
    for candidate_name, candidate_mask in candidate_masks:
        area = int(np.count_nonzero(candidate_mask))
        if area < 96:
            continue
        topo = evaluate_wheel_topology(candidate_mask, prompt_box)
        comp = mask_component_stats(candidate_mask)
        keep_ratio = float(area) / max(float(np.count_nonzero(base)), 1.0)
        quality = candidate_mask_quality(
            topo,
            comp,
            positive_score=float(topo.get("center_hit", 0.0)),
            negative_score=1.0,
            pred_iou=1.0,
        )
        ranked_candidates.append(
            {
                "name": str(candidate_name),
                "mask": candidate_mask,
                "topology": topo,
                "components": comp,
                "keep_ratio": float(keep_ratio),
                "quality": float(quality),
            }
        )

    if not ranked_candidates:
        debug.update(
            {
                "sam_depth_refined": 0,
                "sam_depth_keep_ratio": float(np.count_nonzero(clipped)) / max(float(np.count_nonzero(base)), 1.0),
                "sam_depth_band_m": float(depth_band_m),
                "sam_depth_reason": "depth_cleanup_rejected_fallback_radial_clip",
            }
        )
        return clipped, debug

    ranked_candidates.sort(
        key=lambda item: (
            -float(item["quality"]),
            -float(item["topology"].get("topology_score", 0.0)),
            -float(item["topology"].get("ring_score", 0.0)),
            -float(item["topology"].get("spoke_score", 0.0)),
            -float(item["components"].get("largest_component_ratio", 0.0)),
            float(abs(item["keep_ratio"] - 1.0)),
        )
    )
    chosen = ranked_candidates[0]

    debug.update(
        {
            "sam_depth_refined": int(chosen["name"] != "radial_clip"),
            "sam_depth_keep_ratio": float(chosen["keep_ratio"]),
            "sam_depth_band_m": float(depth_band_m),
            "sam_depth_reason": str(chosen["name"]),
        }
    )
    return np.array(chosen["mask"], dtype=np.uint8), debug


def build_prompt_strategies(prompt_box):
    x1, y1, x2, y2 = [float(v) for v in prompt_box[:4]]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    base_r = min(bw, bh)
    angles8 = np.linspace(0.0, 2.0 * math.pi, num=8, endpoint=False, dtype=np.float32)
    angles12 = np.linspace(0.0, 2.0 * math.pi, num=12, endpoint=False, dtype=np.float32)
    cross_angles = np.array([0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi], dtype=np.float32)

    def ring_points(radius, angles):
        points = []
        for theta in np.array(angles, dtype=np.float32).tolist():
            points.append([cx + float(radius) * math.cos(float(theta)), cy + float(radius) * math.sin(float(theta))])
        return points

    strategies = [
        {
            "name": "center_pos8_outer_neg8",
            "positives": [[cx, cy]] + ring_points(0.34 * base_r, angles8),
            "negatives": ring_points(0.56 * base_r, angles8),
        },
        {
            "name": "center_pos12_outer_neg12",
            "positives": [[cx, cy]] + ring_points(0.37 * base_r, angles12),
            "negatives": ring_points(0.60 * base_r, angles12),
        },
        {
            "name": "cross_pos4_outer_neg8",
            "positives": [[cx, cy]] + ring_points(0.40 * base_r, cross_angles),
            "negatives": ring_points(0.58 * base_r, angles8),
        },
        {
            "name": "center_pos8_far_neg8",
            "positives": [[cx, cy]] + ring_points(0.32 * base_r, angles8),
            "negatives": ring_points(0.64 * base_r, angles8),
        },
    ]
    out = []
    for strategy in strategies:
        positives = list(strategy["positives"])
        negatives = list(strategy["negatives"])
        out.append(
            {
                "name": str(strategy["name"]),
                "point_coords": np.array(positives + negatives, dtype=np.float32),
                "point_labels": np.array([1] * len(positives) + [0] * len(negatives), dtype=np.int32),
            }
        )
    return out


def evaluate_wheel_topology(mask_u8, prompt_box):
    mask = np.array(mask_u8 > 0, dtype=np.uint8)
    if int(np.count_nonzero(mask)) == 0:
        return {
            "center_hit": 0.0,
            "ring_score": 0.0,
            "spoke_count": 0,
            "spoke_score": 0.0,
            "area_ratio": 0.0,
            "topology_score": 0.0,
        }

    x1, y1, x2, y2 = [float(v) for v in prompt_box[:4]]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    outer_radius = max(8.0, 0.5 * min(bw, bh))
    area_ratio = float(np.count_nonzero(mask)) / max(float(bw * bh), 1.0)
    center_hit = 1.0 if point_in_mask(mask, cx, cy, radius_px=max(1, 0.04 * min(bw, bh))) else 0.0

    ring_hits = []
    for theta in np.linspace(0.0, 2.0 * math.pi, num=96, endpoint=False):
        uu = cx + 0.78 * outer_radius * math.cos(theta)
        vv = cy + 0.78 * outer_radius * math.sin(theta)
        ring_hits.append(1.0 if point_in_mask(mask, uu, vv, radius_px=max(1, 0.02 * min(bw, bh))) else 0.0)
    ring_score = float(np.mean(ring_hits))

    theta_bins = 360
    theta_vals = np.linspace(0.0, 2.0 * math.pi, num=theta_bins, endpoint=False)
    radial_start = 0.18 * outer_radius
    radial_end = 0.68 * outer_radius
    spoke_signal = np.zeros((theta_bins,), dtype=np.float64)
    for idx, theta in enumerate(theta_vals):
        _, occ = sample_mask_ray(mask, cx, cy, theta, radial_start, radial_end, max(18, int(round(0.30 * outer_radius))))
        spoke_signal[idx] = float(np.mean(occ))
    spoke_signal = circular_smooth(spoke_signal, kernel_size=11)
    threshold = max(0.10, float(np.mean(spoke_signal) + 0.18 * np.std(spoke_signal)))
    raw_segments = []
    min_bins = max(8, int(round(theta_bins * 0.04)))
    max_bins = max(min_bins + 1, int(round(theta_bins * 0.23)))
    for start_idx, end_idx in circular_segments(spoke_signal >= threshold):
        width = circular_span(start_idx, end_idx, theta_bins)
        if width < min_bins or width > max_bins:
            continue
        peak_idx = circular_mid_idx(start_idx, end_idx, theta_bins)
        raw_segments.append({"peak_idx": int(peak_idx), "width": int(width)})

    picked = []
    min_sep = int(round(theta_bins * 0.18))
    for item in raw_segments:
        if all(circular_distance_idx(item["peak_idx"], prev["peak_idx"], theta_bins) >= min_sep for prev in picked):
            picked.append(item)
    spoke_count = int(len(picked))
    spoke_score = float(max(0.0, 1.0 - abs(spoke_count - 3) / 3.0))

    area_score = float(np.clip(1.0 - abs(area_ratio - 0.24) / 0.24, 0.0, 1.0))
    topology_score = float(
        np.clip(
            0.34 * center_hit + 0.30 * ring_score + 0.22 * spoke_score + 0.14 * area_score,
            0.0,
            1.0,
        )
    )
    return {
        "center_hit": float(center_hit),
        "ring_score": float(ring_score),
        "spoke_count": int(spoke_count),
        "spoke_score": float(spoke_score),
        "area_ratio": float(area_ratio),
        "topology_score": float(topology_score),
    }


class SAM2Segmenter:
    def __init__(self):
        raw_repo_dir = str(os.getenv("SAM2_REPO_DIR", str(DEFAULT_SAM2_REPO))).strip()
        self.repo_dir, repo_candidates = resolve_existing_path(
            raw_repo_dir,
            search_roots=(REPO_ROOT, PROJECT_ROOT),
        )
        self.config_name = str(os.getenv("SAM2_CONFIG", DEFAULT_SAM2_CONFIG)).strip()
        raw_checkpoint = str(os.getenv("SAM2_CHECKPOINT", str(DEFAULT_SAM2_CKPT))).strip()
        self.checkpoint_path, checkpoint_candidates = resolve_existing_path(
            raw_checkpoint,
            search_roots=(self.repo_dir, REPO_ROOT, PROJECT_ROOT),
        )
        self.device = str(os.getenv("SAM2_DEVICE", "cpu")).strip().lower()
        self.margin_ratio = float(os.getenv("SAM2_BBOX_MARGIN_RATIO", "0.12"))
        self.multimask_output = str(os.getenv("SAM2_MULTIMASK", "1")).strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        self.min_mask_area_ratio = float(os.getenv("SAM2_MASK_MIN_AREA_RATIO", "0.01"))
        self.min_topology_score = float(os.getenv("SAM2_MASK_MIN_TOPOLOGY_SCORE", "0.45"))
        self.min_ring_score = float(os.getenv("SAM2_MASK_MIN_RING_SCORE", "0.75"))
        self.min_positive_score = float(os.getenv("SAM2_MASK_MIN_POSITIVE_SCORE", "0.40"))
        self.min_negative_score = float(os.getenv("SAM2_MASK_MIN_NEGATIVE_SCORE", "0.85"))

        if not self.repo_dir.exists():
            tried = ", ".join(str(p) for p in repo_candidates)
            raise RuntimeError(
                f"SAM2 repo directory not found: raw={raw_repo_dir} tried=[{tried}]"
            )
        if not self.checkpoint_path.exists():
            tried = ", ".join(str(p) for p in checkpoint_candidates)
            raise RuntimeError(
                f"SAM2 checkpoint not found: raw={raw_checkpoint} tried=[{tried}]"
            )

        repo_str = str(self.repo_dir)
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)

        import torch
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        self.torch = torch
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            print("[sam2-mask] cuda unavailable, fallback to cpu")
            self.device = "cpu"

        print(
            f"[sam2-mask] loading cwd={Path.cwd()} repo={self.repo_dir} "
            f"config={self.config_name} ckpt={self.checkpoint_path} device={self.device}"
        )
        model = build_sam2(
            config_file=self.config_name,
            ckpt_path=str(self.checkpoint_path),
            device=self.device,
            mode="eval",
        )
        self.predictor = SAM2ImagePredictor(model)
        print("[sam2-mask] model ready")

    def _build_binary_candidate(self, mask, pred_iou, crop_shape, prompt_box, strategy_name, point_coords, point_labels):
        crop_h, crop_w = crop_shape[:2]
        min_area_px = max(32, int(round(float(crop_h * crop_w) * self.min_mask_area_ratio)))
        mask = np.array(mask > 0, dtype=np.uint8)
        mask = restrict_to_prompt_disk(mask, prompt_box, radius_scale=0.60)
        prompt_cx = 0.5 * (float(prompt_box[0]) + float(prompt_box[2]))
        prompt_cy = 0.5 * (float(prompt_box[1]) + float(prompt_box[3]))

        positive_total = 0
        positive_hits = 0
        negative_total = 0
        negative_clear = 0
        for coord, label in zip(point_coords.tolist(), point_labels.tolist()):
            hit = point_in_mask(mask, coord[0], coord[1], radius_px=max(1, 0.01 * max(crop_h, crop_w)))
            if int(label) > 0:
                positive_total += 1
                positive_hits += int(hit)
            else:
                negative_total += 1
                negative_clear += int(not hit)

        pos_score = float(positive_hits) / max(float(positive_total), 1.0)
        neg_score = float(negative_clear) / max(float(negative_total), 1.0)
        mask_variants = [("raw", mask)]
        prompt_component = select_prompt_component(mask, point_coords=point_coords, point_labels=point_labels, min_area_px=min_area_px)
        if int(np.count_nonzero(prompt_component)) >= min_area_px:
            mask_variants.append(("prompt_component", prompt_component))
        main_component = largest_component(mask, min_area_px=min_area_px)
        if int(np.count_nonzero(main_component)) >= min_area_px:
            mask_variants.append(("largest_component", main_component))

        candidates = []
        seen_masks = set()
        for variant_name, variant_mask in mask_variants:
            variant_mask = np.array(variant_mask > 0, dtype=np.uint8)
            area = int(np.count_nonzero(variant_mask))
            if area < min_area_px:
                continue
            ys, xs = np.nonzero(variant_mask)
            if xs.size == 0 or ys.size == 0:
                continue
            mask_key = np.packbits(variant_mask, axis=None).tobytes()
            if mask_key in seen_masks:
                continue
            seen_masks.add(mask_key)
            x1 = float(np.min(xs))
            y1 = float(np.min(ys))
            x2 = float(np.max(xs))
            y2 = float(np.max(ys))
            center_dist = float(np.hypot(float(np.mean(xs)) - prompt_cx, float(np.mean(ys)) - prompt_cy))
            bbox_iou = _bbox_iou([x1, y1, x2, y2], prompt_box)
            topo = evaluate_wheel_topology(variant_mask, prompt_box)
            components = mask_component_stats(variant_mask)
            evidence_score = float(min(float(topo["topology_score"]), float(neg_score)))
            quality = candidate_mask_quality(topo, components, pos_score, neg_score, pred_iou)
            candidates.append(
                {
                    "mask": variant_mask,
                    "pred_iou": float(pred_iou),
                    "bbox_iou": float(bbox_iou),
                    "center_dist": float(center_dist),
                    "positive_score": float(pos_score),
                    "negative_score": float(neg_score),
                    "topology": topo,
                    "components": components,
                    "evidence_score": float(evidence_score),
                    "quality": float(quality),
                    "strategy": str(strategy_name),
                    "mask_variant": str(variant_name),
                    "area_px": int(area),
                }
            )

        if not candidates:
            return None
        candidates.sort(
            key=lambda item: (
                -float(item["quality"]),
                -float(item["topology"].get("topology_score", 0.0)),
                -float(item["topology"].get("ring_score", 0.0)),
                -float(item["topology"].get("spoke_score", 0.0)),
                -float(item["components"].get("largest_component_ratio", 0.0)),
                -float(item["bbox_iou"]),
                float(item["center_dist"]),
            )
        )
        return candidates[0]

    def _build_candidate(self, mask_logits, pred_iou, crop_shape, prompt_box, strategy_name, point_coords, point_labels):
        mask = np.array(mask_logits > 0.0, dtype=np.uint8)
        return self._build_binary_candidate(
            mask,
            pred_iou,
            crop_shape,
            prompt_box,
            strategy_name,
            point_coords,
            point_labels,
        )

    def predict_mask(self, image_bgr, box_xyxy, depth_m=None, meta=None):
        if image_bgr is None:
            return None, 0.0, None, {}

        height, width = image_bgr.shape[:2]
        base_crop_box = expand_bbox(box_xyxy, width, height, self.margin_ratio)
        crop_strategies = build_crop_strategies(box_xyxy, width, height, self.margin_ratio)
        candidates = []
        with self.torch.inference_mode():
            for crop_strategy in crop_strategies:
                crop_box = [int(v) for v in crop_strategy["crop_box"]]
                x1, y1, x2, y2 = crop_box
                crop = np.ascontiguousarray(image_bgr[y1 : y2 + 1, x1 : x2 + 1])
                if crop.size == 0:
                    continue
                rgb_crop = np.ascontiguousarray(crop[:, :, ::-1])
                prompt_box = np.array(
                    [box_xyxy[0] - x1, box_xyxy[1] - y1, box_xyxy[2] - x1, box_xyxy[3] - y1],
                    dtype=np.float32,
                )
                self.predictor.set_image(rgb_crop)
                for strategy in build_prompt_strategies(prompt_box):
                    point_coords = np.array(strategy["point_coords"], dtype=np.float32)
                    point_labels = np.array(strategy["point_labels"], dtype=np.int32)
                    masks, ious, _ = self.predictor.predict(
                        point_coords=point_coords,
                        point_labels=point_labels,
                        box=prompt_box,
                        multimask_output=self.multimask_output,
                        normalize_coords=False,
                    )
                    if masks is None:
                        continue
                    for idx, mask_logits in enumerate(masks):
                        pred_iou = float(ious[idx]) if idx < len(ious) else 0.0
                        candidate = self._build_candidate(
                            mask_logits,
                            pred_iou,
                            crop.shape,
                            prompt_box,
                            strategy["name"],
                            point_coords,
                            point_labels,
                        )
                        if candidate is None:
                            continue
                        full_mask = np.zeros((height, width), dtype=np.uint8)
                        full_mask[y1 : y2 + 1, x1 : x2 + 1] = np.array(candidate["mask"], dtype=np.uint8)
                        full_mask, depth_debug = refine_mask_with_depth(full_mask, depth_m, box_xyxy)
                        final_topology = evaluate_wheel_topology(full_mask, box_xyxy)
                        final_components = mask_component_stats(full_mask)
                        final_quality = candidate_mask_quality(
                            final_topology,
                            final_components,
                            candidate.get("positive_score", 0.0),
                            candidate.get("negative_score", 0.0),
                            candidate.get("pred_iou", 0.0),
                        )
                        candidates.append(
                            {
                                **candidate,
                                "mask_full": np.array(full_mask, dtype=np.uint8),
                                "topology_final": final_topology,
                                "components_final": final_components,
                                "final_quality": float(final_quality),
                                "crop_box": list(crop_box),
                                "crop_name": str(crop_strategy["name"]),
                                "crop_margin_ratio": float(crop_strategy["margin_ratio"]),
                                "depth_debug": dict(depth_debug),
                                "candidate_index": int(idx),
                            }
                        )

        if not candidates:
            return None, 0.0, base_crop_box, {}

        for idx, candidate in enumerate(candidates):
            support_score = 0.0
            support_count = 0
            for jdx, other in enumerate(candidates):
                if jdx == idx:
                    continue
                iou = mask_iou(candidate["mask_full"], other["mask_full"])
                support_score += float(iou)
                support_count += int(iou >= 0.72)
            denom = max(len(candidates) - 1, 1)
            candidate["support_score"] = float(support_score) / float(denom)
            candidate["support_count"] = int(support_count)

        candidates.sort(
            key=lambda item: (
                -float(item.get("support_score", 0.0)),
                -float(item.get("support_count", 0)),
                -float(item.get("final_quality", 0.0)),
                -float(item["topology_final"].get("topology_score", 0.0)),
                -float(item["topology_final"].get("ring_score", 0.0)),
                -float(item["topology_final"].get("spoke_score", 0.0)),
                -float(item["components_final"].get("largest_component_ratio", 0.0)),
                -float(item.get("negative_score", 0.0)),
                -float(item.get("positive_score", 0.0)),
                -float(item["pred_iou"]),
                float(item["center_dist"]),
            )
        )
        best = candidates[0]
        best_mask = best["mask_full"]
        best_topology = best["topology_final"]
        candidate_brief = []
        for item in candidates[:5]:
            candidate_brief.append(
                f"{item['crop_name']}:{item['strategy']}:{item['mask_variant']}:"
                f"q={float(item['final_quality']):.3f}:"
                f"s={float(item.get('support_score', 0.0)):.3f}:"
                f"r={float(item['topology_final'].get('ring_score', 0.0)):.3f}:"
                f"sp={int(item['topology_final'].get('spoke_count', 0))}"
            )
        debug = {
            "sam_strategy": str(best["strategy"]),
            "sam_crop_strategy": str(best.get("crop_name", "")),
            "sam_mask_variant": str(best.get("mask_variant", "")),
            "sam_candidate_count": int(len(candidates)),
            "sam_consensus_score": float(best.get("support_score", 0.0)),
            "sam_consensus_count": int(best.get("support_count", 0)),
            "sam_evidence_score": float(best.get("final_quality", best["evidence_score"])),
            "sam_pred_iou": float(best.get("pred_iou", 0.0)),
            "sam_topology_score": float(best_topology.get("topology_score", 0.0)),
            "sam_ring_score": float(best_topology.get("ring_score", 0.0)),
            "sam_spoke_count": int(best_topology.get("spoke_count", 0)),
            "sam_center_hit": float(best_topology.get("center_hit", 0.0)),
            "sam_area_ratio": float(best_topology.get("area_ratio", 0.0)),
            "sam_positive_score": float(best.get("positive_score", 0.0)),
            "sam_negative_score": float(best.get("negative_score", 0.0)),
            "sam_component_count": int(best["components_final"].get("component_count", 0)),
            "sam_largest_component_ratio": float(best["components_final"].get("largest_component_ratio", 0.0)),
            "sam_candidate_brief": ";".join(candidate_brief),
        }
        if float(debug["sam_topology_score"]) < self.min_topology_score:
            print(
                "[sam2-mask] weak topology "
                f"crop={debug['sam_crop_strategy']} strategy={debug['sam_strategy']} "
                f"score={debug['sam_topology_score']:.3f} "
                f"ring={debug['sam_ring_score']:.3f} spokes={debug['sam_spoke_count']} "
                f"area_ratio={debug['sam_area_ratio']:.3f}"
            )

        debug.update({str(k): v for k, v in best.get("depth_debug", {}).items()})
        return np.array(best_mask, dtype=np.uint8), float(debug["sam_evidence_score"]), list(best["crop_box"]), debug


def _bbox_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = [float(v) for v in box_a[:4]]
    bx1, by1, bx2, by2 = [float(v) for v in box_b[:4]]
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
    return float(inter / max(area_a + area_b - inter, 1.0))


def main():
    node = Node()
    segmenter = SAM2Segmenter()
    latest_image = None
    latest_image_meta = None
    latest_depth = None
    latest_depth_meta = None
    pending_box = None
    saved_capture_keys = set()

    print("[sam2-mask] started")

    for event in node:
        if event["type"] != "INPUT":
            continue

        if event["id"] == "image_depth":
            latest_image, latest_image_meta = decode_bgr_image(event)
            if pending_box is None or latest_image is None or latest_image_meta is None:
                continue
            bbox_event = pending_box
        elif event["id"] == "depth":
            latest_depth, latest_depth_meta = decode_depth_image(event)
            continue
        elif event["id"] == "bbox":
            pending_box = event
            if latest_image is None or latest_image_meta is None:
                continue
            bbox_event = event
        else:
            continue

        box_arr = bbox_event["value"].to_numpy(zero_copy_only=False).astype(np.float32).ravel()
        if box_arr.size < 4:
            continue

        width = int(latest_image_meta.get("width", latest_image.shape[1]))
        height = int(latest_image_meta.get("height", latest_image.shape[0]))
        bbox = clamp_bbox_xyxy(box_arr[:4].tolist(), width, height)
        if bbox is None:
            continue

        depth_for_mask = None
        depth_frame_id = ""
        depth_frame_seq = -1
        if latest_depth is not None and latest_depth_meta is not None:
            if latest_depth.shape[0] == height and latest_depth.shape[1] == width:
                depth_for_mask = latest_depth
                depth_frame_id = _frame_id(latest_depth_meta)
                depth_frame_seq = _frame_seq(latest_depth_meta)

        probe_meta = dict(latest_image_meta)
        probe_meta.update(dict(bbox_event.get("metadata", {})))
        mask, mask_score, crop_box, debug = segmenter.predict_mask(
            latest_image,
            bbox,
            depth_m=depth_for_mask,
            meta=probe_meta,
        )
        if mask is None:
            print("[sam2-mask] segmentation failed: empty mask")
            continue

        area_px = int(np.count_nonzero(mask))
        bbox_meta = dict(bbox_event.get("metadata", {}))
        image_frame_id = _frame_id(latest_image_meta)
        image_frame_seq = _frame_seq(latest_image_meta)
        bbox_frame_id = _frame_id(bbox_meta)
        bbox_frame_seq = _frame_seq(bbox_meta)
        bbox_image_match = int(bool(bbox_frame_id) and bbox_frame_id == image_frame_id)
        depth_image_match = int(bool(depth_frame_id) and depth_frame_id == image_frame_id)
        if bbox_frame_id and image_frame_id and bbox_frame_id != image_frame_id:
            print(
                "[sam2-mask] warning: bbox/image frame mismatch "
                f"bbox={bbox_frame_id} image={image_frame_id} delta={_seq_delta(image_frame_seq, bbox_frame_seq)}"
            )
        if depth_frame_id and image_frame_id and depth_frame_id != image_frame_id:
            print(
                "[sam2-mask] warning: depth/image frame mismatch "
                f"depth={depth_frame_id} image={image_frame_id} delta={_seq_delta(image_frame_seq, depth_frame_seq)}"
            )
        metadata = dict(bbox_meta)
        metadata.update(
            {
                "encoding": "mask_u8",
                "width": int(width),
                "height": int(height),
                "sam_model": "sam2.1_hiera_tiny",
                "sam_score": float(mask_score),
                "mask_area_px": int(area_px),
                "bbox_xyxy": ",".join(str(int(v)) for v in bbox),
                "crop_xyxy": ",".join(str(int(v)) for v in crop_box),
                "camera_frame_id": image_frame_id,
                "camera_frame_seq": int(image_frame_seq),
                "capture_unix_ns": int(latest_image_meta.get("capture_unix_ns", 0)),
                "capture_monotonic_ns": int(latest_image_meta.get("capture_monotonic_ns", 0)),
                "bbox_source_frame_id": bbox_frame_id,
                "bbox_source_frame_seq": int(bbox_frame_seq),
                "depth_frame_id": depth_frame_id,
                "depth_frame_seq": int(depth_frame_seq),
                "bbox_image_match": int(bbox_image_match),
                "depth_image_match": int(depth_image_match),
                "bbox_image_seq_delta": int(_seq_delta(image_frame_seq, bbox_frame_seq)),
                "depth_image_seq_delta": int(_seq_delta(image_frame_seq, depth_frame_seq)),
            }
        )
        metadata.update({str(k): v for k, v in debug.items()})
        maybe_save_sam_capture(
            latest_image,
            depth_for_mask if depth_for_mask is not None else np.zeros((height, width), dtype=np.float32),
            bbox,
            mask,
            metadata,
            debug,
            saved_capture_keys,
        )
        node.send_output(
            "wheel_mask",
            pa.array(np.ascontiguousarray(mask, dtype=np.uint8).ravel()),
            metadata=metadata,
        )
        pending_box = None
        print(
            f"[sam2-mask] wheel_mask score={mask_score:.3f} "
            f"bbox={bbox} area={area_px}px "
            f"strategy={debug.get('sam_strategy', '')} topo={float(debug.get('sam_topology_score', 0.0)):.3f} "
            f"ring={float(debug.get('sam_ring_score', 0.0)):.3f} spokes={int(debug.get('sam_spoke_count', 0))} "
            f"image_frame={image_frame_id or 'none'} bbox_frame={bbox_frame_id or 'none'} depth_frame={depth_frame_id or 'none'}"
        )


if __name__ == "__main__":
    main()
