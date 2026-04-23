import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
from dora import Node

try:
    import cv2
except Exception:
    cv2 = None


REPO_ROOT = Path(__file__).resolve().parents[4]


@dataclass
class RectifiedPlane:
    mask_u8: np.ndarray
    scale_px_per_m: float
    origin_x_m: float
    origin_y_m: float
    basis_x_cam: np.ndarray
    basis_y_cam: np.ndarray
    plane_point_cam: np.ndarray
    plane_normal_cam: np.ndarray
    depth_point_count: int = 0
    plane_inlier_count: int = 0
    extent_x_m: float = 0.0
    extent_y_m: float = 0.0


def decode_mask(event):
    meta = event.get("metadata", {})
    width = int(meta.get("width", 0))
    height = int(meta.get("height", 0))
    if width <= 0 or height <= 0:
        return None, None
    raw = event["value"].to_numpy(zero_copy_only=False)
    arr = np.array(raw, dtype=np.uint8).ravel()
    if arr.size != width * height:
        return None, None
    return arr.reshape((height, width)), meta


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


def _frame_id(meta, key="camera_frame_id"):
    return str(meta.get(key, "")).strip()


def _frame_seq(meta, key="camera_frame_seq"):
    try:
        return int(meta.get(key, -1))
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


def _project_cam_point(point_xyz, fx, fy, cx, cy):
    if point_xyz is None or len(point_xyz) < 3:
        return None
    x, y, z = [float(v) for v in point_xyz[:3]]
    if z <= 1e-9:
        return None
    return [float(fx) * x / max(float(z), 1e-9) + float(cx), float(fy) * y / max(float(z), 1e-9) + float(cy)]


def _draw_geometry_overlay(image_bgr, geometry_vec, geometry_meta):
    overlay = image_bgr.copy()
    fx = float(geometry_meta.get("focal", [0.0, 0.0])[0]) if geometry_meta.get("focal", None) is not None else 0.0
    fy = float(geometry_meta.get("focal", [0.0, 0.0])[1]) if geometry_meta.get("focal", None) is not None else 0.0
    cx = float(geometry_meta.get("resolution", [0.0, 0.0])[0]) if geometry_meta.get("resolution", None) is not None else 0.0
    cy = float(geometry_meta.get("resolution", [0.0, 0.0])[1]) if geometry_meta.get("resolution", None) is not None else 0.0
    center = _project_cam_point(geometry_vec[:3], fx, fy, cx, cy) if geometry_vec is not None else None
    junction = _project_cam_point(geometry_vec[3:6], fx, fy, cx, cy) if geometry_vec is not None else None
    slot = _project_cam_point(geometry_vec[10:13], fx, fy, cx, cy) if geometry_vec is not None else None
    if center is None and geometry_meta.get("center_image_u", None) is not None and geometry_meta.get("center_image_v", None) is not None:
        center = [geometry_meta.get("center_image_u"), geometry_meta.get("center_image_v")]
    if junction is None and geometry_meta.get("junction_image_u", None) is not None and geometry_meta.get("junction_image_v", None) is not None:
        junction = [geometry_meta.get("junction_image_u"), geometry_meta.get("junction_image_v")]
    if slot is None and geometry_meta.get("slot_image_u", None) is not None and geometry_meta.get("slot_image_v", None) is not None:
        slot = [geometry_meta.get("slot_image_u"), geometry_meta.get("slot_image_v")]
    outer_r = geometry_meta.get("outer_radius_image_px", None)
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
        f"reason={geometry_meta.get('gate_reason', 'ok')}"
    )
    cv2.putText(overlay, text, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
    return overlay


def maybe_save_geometry_capture(vec, out_meta):
    if cv2 is None:
        return
    capture_dir = _capture_dir_for_meta(out_meta)
    if capture_dir is None:
        return
    capture_dir.mkdir(parents=True, exist_ok=True)
    _write_json(
        capture_dir / "geometry.json",
        {
            "vector": [float(v) for v in vec[:13]],
            "metadata": dict(out_meta),
        },
    )
    rgb_path = capture_dir / "rgb.png"
    if rgb_path.exists():
        image_bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
        if image_bgr is not None:
            cv2.imwrite(str(capture_dir / "geometry_overlay.png"), _draw_geometry_overlay(image_bgr, vec, out_meta))
    _append_trace(
        capture_dir / "trace.jsonl",
        {
            "node": "dora-box-to-pose",
            "camera_frame_id": str(out_meta.get("camera_frame_id", "")),
            "geometry_depth_frame_id": str(out_meta.get("geometry_depth_frame_id", "")),
            "sam_depth_frame_id": str(out_meta.get("depth_frame_id", "")),
            "geometry_mask_depth_match": int(out_meta.get("geometry_mask_depth_match", 0)),
            "geometry_sam_depth_match": int(out_meta.get("geometry_sam_depth_match", 0)),
            "geometry_valid": int(out_meta.get("geometry_valid", 0)),
            "confidence": float(out_meta.get("confidence", 0.0)),
            "gate_reason": str(out_meta.get("gate_reason", "")),
        },
    )


def sample_depth(depth_frame, u, v, window=2):
    h, w = depth_frame.shape
    u = max(0, min(int(round(u)), w - 1))
    v = max(0, min(int(round(v)), h - 1))
    x1 = max(0, u - window)
    x2 = min(w - 1, u + window)
    y1 = max(0, v - window)
    y2 = min(h - 1, v + window)
    roi = depth_frame[y1 : y2 + 1, x1 : x2 + 1]
    valid = roi[np.isfinite(roi) & (roi > 0.0)]
    if valid.size == 0:
        return 0.0
    return float(np.median(valid))


def pixel_to_cam(u, v, z, fx, fy, cx, cy):
    return np.array(
        [
            (float(u) - float(cx)) * float(z) / max(float(fx), 1e-9),
            (float(v) - float(cy)) * float(z) / max(float(fy), 1e-9),
            float(z),
        ],
        dtype=np.float64,
    )


def pixels_to_cam(xs, ys, depth_values, fx, fy, cx, cy):
    z = np.array(depth_values, dtype=np.float64).reshape((-1,))
    xs = np.array(xs, dtype=np.float64).reshape((-1,))
    ys = np.array(ys, dtype=np.float64).reshape((-1,))
    x = (xs - float(cx)) * z / max(float(fx), 1e-9)
    y = (ys - float(cy)) * z / max(float(fy), 1e-9)
    return np.stack([x, y, z], axis=1)


def cam_to_pixel(point_xyz, fx, fy, cx, cy):
    x, y, z = [float(v) for v in point_xyz[:3]]
    if z <= 1e-9:
        return None
    u = x * float(fx) / float(z) + float(cx)
    v = y * float(fy) / float(z) + float(cy)
    return [float(u), float(v)]


def normalize(vec):
    arr = np.array(vec, dtype=np.float64).reshape((-1,))
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-9:
        return None
    return arr / norm


def project_to_plane(vec, normal):
    arr = np.array(vec, dtype=np.float64).reshape((-1,))
    n = np.array(normal, dtype=np.float64).reshape((-1,))
    return arr - float(np.dot(arr, n)) * n


def robust_fit_plane(points_xyz):
    pts = np.array(points_xyz, dtype=np.float64).reshape((-1, 3))
    if pts.shape[0] < 6:
        raise RuntimeError("insufficient plane points")

    mask = np.ones((pts.shape[0],), dtype=bool)
    for _ in range(4):
        inlier_pts = pts[mask]
        if inlier_pts.shape[0] < 6:
            break
        centroid = np.mean(inlier_pts, axis=0)
        centered = inlier_pts - centroid
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        normal = normalize(vh[-1])
        residual = np.abs(np.dot(pts - centroid, normal))
        mad = np.median(residual[mask]) if np.any(mask) else 0.0
        threshold = max(0.002, float(mad) * 2.8)
        new_mask = residual <= threshold
        if np.array_equal(new_mask, mask):
            mask = new_mask
            break
        mask = new_mask

    inlier_pts = pts[mask]
    centroid = np.mean(inlier_pts, axis=0)
    centered = inlier_pts - centroid
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    normal = normalize(vh[-1])
    if float(normal[2]) < 0.0:
        normal = -normal
    return normal.astype(np.float64), centroid.astype(np.float64), int(inlier_pts.shape[0])


def collect_depth_supported_mask_points(depth_frame, mask_u8, fx, fy, cx, cy, max_points=24000):
    ys, xs = np.nonzero(mask_u8 > 0)
    if xs.size <= 0:
        raise RuntimeError("no mask pixels for depth support")

    if xs.size > int(max_points):
        pick = np.linspace(0, xs.size - 1, num=int(max_points), dtype=np.int32)
        xs = xs[pick]
        ys = ys[pick]

    depth_values = np.array(depth_frame[ys, xs], dtype=np.float64).reshape((-1,))
    valid = np.isfinite(depth_values) & (depth_values > 0.0)
    if int(np.count_nonzero(valid)) < 24:
        recovered_x = []
        recovered_y = []
        recovered_z = []
        for u, v in zip(xs.tolist(), ys.tolist()):
            z = sample_depth(depth_frame, u, v, window=2)
            if z > 0.0:
                recovered_x.append(int(u))
                recovered_y.append(int(v))
                recovered_z.append(float(z))
        xs = np.array(recovered_x, dtype=np.int32)
        ys = np.array(recovered_y, dtype=np.int32)
        depth_values = np.array(recovered_z, dtype=np.float64)
    else:
        xs = xs[valid].astype(np.int32)
        ys = ys[valid].astype(np.int32)
        depth_values = depth_values[valid]

    if depth_values.size < 24:
        raise RuntimeError(f"insufficient depth-supported mask points: {int(depth_values.size)}")

    points_cam = pixels_to_cam(xs, ys, depth_values, fx, fy, cx, cy)
    return xs, ys, points_cam.astype(np.float64)


def filter_dominant_depth_band_points(points_cam, min_keep=24):
    pts = np.array(points_cam, dtype=np.float64).reshape((-1, 3))
    if pts.shape[0] < int(min_keep):
        return pts
    z = pts[:, 2]
    valid = np.isfinite(z) & (z > 0.0)
    pts = pts[valid]
    if pts.shape[0] < int(min_keep):
        return pts
    z = pts[:, 2]
    median_z = float(np.median(z))
    mad_z = float(np.median(np.abs(z - median_z)))
    band_half_width = max(0.006, 4.0 * max(mad_z, 0.0))
    keep_mask = np.abs(z - median_z) <= band_half_width
    keep_count = int(np.count_nonzero(keep_mask))
    if keep_count < max(int(min_keep), int(round(0.60 * pts.shape[0]))):
        lo = float(np.percentile(z, 1.0))
        hi = float(np.percentile(z, 99.0))
        keep_mask = (z >= lo) & (z <= hi)
        keep_count = int(np.count_nonzero(keep_mask))
    if keep_count < int(min_keep):
        return pts
    return pts[keep_mask]


def robust_plane_inlier_mask(points_cam, plane_point, normal):
    pts = np.array(points_cam, dtype=np.float64).reshape((-1, 3))
    rel = pts - np.array(plane_point, dtype=np.float64).reshape((1, 3))
    residual = np.abs(rel @ np.array(normal, dtype=np.float64).reshape((3,)))
    mad = float(np.median(residual)) if residual.size > 0 else 0.0
    threshold = max(0.0025, mad * 3.2)
    mask = residual <= threshold
    min_keep = max(24, int(round(0.35 * pts.shape[0])))
    if int(np.count_nonzero(mask)) < min_keep and residual.size > 0:
        relaxed = float(np.percentile(residual, 70.0))
        threshold = max(threshold, relaxed)
        mask = residual <= threshold
    if int(np.count_nonzero(mask)) < 24:
        mask = np.ones((pts.shape[0],), dtype=bool)
    return mask, residual, float(threshold)


def ray_plane_intersection(u, v, plane_point, normal, fx, fy, cx, cy):
    ray = np.array(
        [
            (float(u) - float(cx)) / max(float(fx), 1e-9),
            (float(v) - float(cy)) / max(float(fy), 1e-9),
            1.0,
        ],
        dtype=np.float64,
    )
    denom = float(np.dot(normal, ray))
    if abs(denom) < 1e-8:
        return None
    scale = float(np.dot(normal, plane_point) / denom)
    if scale <= 0.0:
        return None
    return (ray * scale).astype(np.float64)


def ray_plane_intersections(xs, ys, plane_point, normal, fx, fy, cx, cy):
    xs = np.array(xs, dtype=np.float64).reshape((-1,))
    ys = np.array(ys, dtype=np.float64).reshape((-1,))
    rays = np.stack(
        [
            (xs - float(cx)) / max(float(fx), 1e-9),
            (ys - float(cy)) / max(float(fy), 1e-9),
            np.ones_like(xs, dtype=np.float64),
        ],
        axis=1,
    )
    denom = rays @ np.array(normal, dtype=np.float64)
    valid = np.abs(denom) > 1e-8
    scales = np.zeros_like(denom, dtype=np.float64)
    scales[valid] = float(np.dot(normal, plane_point)) / denom[valid]
    valid &= scales > 0.0
    return rays * scales[:, None], valid


def largest_component(mask_u8):
    mask = np.array(mask_u8 > 0, dtype=np.uint8)
    if int(np.count_nonzero(mask)) == 0:
        return mask
    if cv2 is None:
        return mask
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return mask
    best_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(labels == best_label, 1, 0).astype(np.uint8)


def collect_outer_contour_points(mask_u8):
    contours, _ = cv2.findContours(np.array(mask_u8 > 0, dtype=np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None, 0.0
    outline_xy = np.concatenate([contour[:, 0, :].astype(np.float64) for contour in contours if contour.shape[0] >= 3], axis=0)
    if outline_xy.size == 0:
        return None, 0.0
    max_area = max(float(cv2.contourArea(contour)) for contour in contours)
    return outline_xy, max_area


def refine_wheel_mask(mask_u8):
    mask = np.array(mask_u8 > 0, dtype=np.uint8)
    if cv2 is None or int(np.count_nonzero(mask)) == 0:
        return mask
    kernel_size = max(3, int(os.getenv("VALVE_MASK_MORPH_KERNEL", "3")))
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    return np.array(mask > 0, dtype=np.uint8)


def clip_mask_to_outer_circle(mask_u8, center_u, center_v, outer_radius_px, pad_scale=1.04):
    yy, xx = np.mgrid[0 : mask_u8.shape[0], 0 : mask_u8.shape[1]]
    rr = np.hypot(xx - float(center_u), yy - float(center_v))
    clipped = np.where((mask_u8 > 0) & (rr <= float(outer_radius_px) * float(pad_scale)), 1, 0).astype(np.uint8)
    return clipped


def fit_circle_least_squares(points_xy):
    pts = np.array(points_xy, dtype=np.float64).reshape((-1, 2))
    if pts.shape[0] < 3:
        return None
    a = np.column_stack([2.0 * pts[:, 0], 2.0 * pts[:, 1], np.ones((pts.shape[0],), dtype=np.float64)])
    b = pts[:, 0] ** 2 + pts[:, 1] ** 2
    try:
        solution, _, _, _ = np.linalg.lstsq(a, b, rcond=None)
    except Exception:
        return None
    cx, cy, c0 = [float(v) for v in solution]
    radius_sq = cx * cx + cy * cy + c0
    if radius_sq <= 1e-9:
        return None
    return float(cx), float(cy), float(math.sqrt(radius_sq))


def fit_circle_from_three_points(p0_xy, p1_xy, p2_xy):
    p0 = np.array(p0_xy, dtype=np.float64).reshape((2,))
    p1 = np.array(p1_xy, dtype=np.float64).reshape((2,))
    p2 = np.array(p2_xy, dtype=np.float64).reshape((2,))
    mat = np.array(
        [
            [2.0 * (p1[0] - p0[0]), 2.0 * (p1[1] - p0[1])],
            [2.0 * (p2[0] - p0[0]), 2.0 * (p2[1] - p0[1])],
        ],
        dtype=np.float64,
    )
    rhs = np.array(
        [
            p1[0] ** 2 + p1[1] ** 2 - p0[0] ** 2 - p0[1] ** 2,
            p2[0] ** 2 + p2[1] ** 2 - p0[0] ** 2 - p0[1] ** 2,
        ],
        dtype=np.float64,
    )
    if abs(float(np.linalg.det(mat))) < 1e-8:
        return None
    try:
        center = np.linalg.solve(mat, rhs)
    except Exception:
        return None
    radius = float(np.linalg.norm(p0 - center))
    if not np.isfinite(radius) or radius <= 1e-6:
        return None
    return float(center[0]), float(center[1]), float(radius)


def robust_fit_outer_circle(contour_xy, radius_hint_px):
    pts = np.array(contour_xy, dtype=np.float64).reshape((-1, 2))
    if pts.shape[0] < 12:
        return None
    if pts.shape[0] > 720:
        sample_pts = pts[np.linspace(0, pts.shape[0] - 1, num=720, dtype=np.int32)]
    else:
        sample_pts = pts

    radius_hint_px = max(8.0, float(radius_hint_px))
    residual_threshold_px = max(2.5, 0.025 * radius_hint_px)
    min_radius_px = 0.55 * radius_hint_px
    max_radius_px = 1.45 * radius_hint_px
    min_inliers = max(48, int(round(0.22 * pts.shape[0])))
    rng = np.random.default_rng(0)
    best = None
    iterations = max(120, min(480, sample_pts.shape[0] * 2))
    for _ in range(iterations):
        ids = rng.choice(sample_pts.shape[0], size=3, replace=False)
        circle = fit_circle_from_three_points(sample_pts[ids[0]], sample_pts[ids[1]], sample_pts[ids[2]])
        if circle is None:
            continue
        cx, cy, radius = circle
        if radius < min_radius_px or radius > max_radius_px:
            continue
        residuals = np.abs(np.linalg.norm(pts - np.array([cx, cy], dtype=np.float64), axis=1) - radius)
        inliers = residuals <= residual_threshold_px
        count = int(np.count_nonzero(inliers))
        if count < min_inliers:
            continue
        score = (count, -float(np.median(residuals[inliers])))
        if best is None or score > best["score"]:
            best = {"circle": (float(cx), float(cy), float(radius)), "inliers": inliers, "score": score}
    if best is None:
        return None
    refined = fit_circle_least_squares(pts[best["inliers"]])
    if refined is None:
        refined = best["circle"]
    cx, cy, radius = refined
    residuals = np.abs(np.linalg.norm(pts - np.array([cx, cy], dtype=np.float64), axis=1) - radius)
    inliers = residuals <= residual_threshold_px
    if int(np.count_nonzero(inliers)) >= min_inliers:
        second = fit_circle_least_squares(pts[inliers])
        if second is not None:
            cx, cy, radius = second
            residuals = np.abs(np.linalg.norm(pts - np.array([cx, cy], dtype=np.float64), axis=1) - radius)
            inliers = residuals <= residual_threshold_px
    return {
        "center_u": float(cx),
        "center_v": float(cy),
        "radius_px": float(radius),
        "inlier_ratio": float(np.mean(inliers)),
        "median_residual_px": float(np.median(residuals[inliers])) if np.any(inliers) else float(np.median(residuals)),
    }


def fit_outer_circle(mask_u8):
    if cv2 is None:
        raise RuntimeError("opencv is required for box-to-pose geometry")
    outline_xy, max_area = collect_outer_contour_points(mask_u8)
    if outline_xy is None or outline_xy.shape[0] < 12:
        raise RuntimeError("no outer contour in wheel mask")
    contour_pts = outline_xy.astype(np.float32).reshape((-1, 1, 2))
    _, radius_hint = cv2.minEnclosingCircle(contour_pts)
    robust = robust_fit_outer_circle(outline_xy, radius_hint)
    if robust is None:
        raise RuntimeError("outer_circle_ransac_fit_failed")
    fit_meta = {
        "circle_method": "ransac_lsq_outer_contours",
        "circle_inlier_ratio": float(robust["inlier_ratio"]),
        "circle_residual_px": float(robust["median_residual_px"]),
        "outer_contour_max_area_px": float(max_area),
    }
    return float(robust["center_u"]), float(robust["center_v"]), float(robust["radius_px"]), fit_meta


def fit_plane_from_mask_depth(depth_frame, mask_u8, center_u, center_v, outer_radius_px, fx, fy, cx, cy):
    yy, xx = np.nonzero(mask_u8 > 0)
    if xx.size < 64:
        raise RuntimeError("insufficient mask pixels for plane fit")

    rr = np.hypot(xx.astype(np.float64) - float(center_u), yy.astype(np.float64) - float(center_v))
    annulus_points = None
    for inner_scale, outer_scale in [(0.55, 0.95), (0.45, 1.00), (0.30, 1.02)]:
        annulus = (
            (rr >= float(outer_radius_px) * float(inner_scale))
            & (rr <= float(outer_radius_px) * float(outer_scale))
        )
        if int(np.count_nonzero(annulus)) < 32:
            continue
        annulus_mask = np.zeros_like(mask_u8, dtype=np.uint8)
        annulus_mask[yy[annulus], xx[annulus]] = 1
        try:
            _, _, annulus_points = collect_depth_supported_mask_points(
                depth_frame, annulus_mask, fx, fy, cx, cy, max_points=16000
            )
            annulus_points = filter_dominant_depth_band_points(annulus_points, min_keep=24)
        except Exception:
            annulus_points = None
            continue
        if annulus_points is not None and annulus_points.shape[0] >= 24:
            break

    if annulus_points is None or annulus_points.shape[0] < 24:
        _, _, annulus_points = collect_depth_supported_mask_points(
            depth_frame, mask_u8, fx, fy, cx, cy, max_points=16000
        )
        annulus_points = filter_dominant_depth_band_points(annulus_points, min_keep=24)
    normal, plane_point, inlier_count = robust_fit_plane(annulus_points)
    plane_point = np.array(plane_point, dtype=np.float64)
    normal = np.array(normal, dtype=np.float64)
    # Fix the plane-handedness so polar angles match the visible image rotation.
    # In camera coordinates the camera is at the origin, so a front-facing valve
    # should have its plane normal pointing back toward the camera.
    if float(normal @ plane_point) > 0.0:
        normal = -normal
    return normal, plane_point, inlier_count


def build_rectified_mask(mask_u8, depth_frame, plane_point, normal, fx, fy, cx, cy, scale_px_per_m=2400.0):
    xs, ys, points_cam = collect_depth_supported_mask_points(
        depth_frame, mask_u8, fx, fy, cx, cy, max_points=32000
    )
    inlier_mask, _, _ = robust_plane_inlier_mask(points_cam, plane_point, normal)
    points_cam = points_cam[inlier_mask]
    xs = xs[inlier_mask]
    ys = ys[inlier_mask]
    if points_cam.shape[0] < 128:
        raise RuntimeError("insufficient depth-supported rectified points")

    axis_seed = project_to_plane(np.array([1.0, 0.0, 0.0], dtype=np.float64), normal)
    basis_x = normalize(axis_seed)
    if basis_x is None:
        basis_x = normalize(project_to_plane(np.array([0.0, 1.0, 0.0], dtype=np.float64), normal))
    basis_y = normalize(np.cross(normal, basis_x))
    rel = points_cam - np.array(plane_point, dtype=np.float64)[None, :]
    local_x = rel @ basis_x
    local_y = rel @ basis_y
    if local_x.size < 128:
        min_x = float(np.min(local_x))
        max_x = float(np.max(local_x))
        min_y = float(np.min(local_y))
        max_y = float(np.max(local_y))
    else:
        min_x = float(np.percentile(local_x, 0.5))
        max_x = float(np.percentile(local_x, 99.5))
        min_y = float(np.percentile(local_y, 0.5))
        max_y = float(np.percentile(local_y, 99.5))
    margin = 0.012
    min_x -= margin
    max_x += margin
    min_y -= margin
    max_y += margin
    extent_x_m = float(max_x - min_x)
    extent_y_m = float(max_y - min_y)
    if not np.isfinite(extent_x_m) or not np.isfinite(extent_y_m) or extent_x_m <= 0.0 or extent_y_m <= 0.0:
        raise RuntimeError("invalid rectified extent")
    if extent_x_m > 1.2 or extent_y_m > 1.2:
        raise RuntimeError(f"rect_extent_too_large_{extent_x_m:.3f}x{extent_y_m:.3f}m")
    width = int(math.ceil((max_x - min_x) * float(scale_px_per_m))) + 1
    height = int(math.ceil((max_y - min_y) * float(scale_px_per_m))) + 1
    max_dim_px = max(1024, int(os.getenv("VALVE_RECT_MAX_DIM_PX", "4096")))
    if width > max_dim_px or height > max_dim_px:
        raise RuntimeError(f"rect_dim_too_large_{width}x{height}")
    rect_mask = np.zeros((height, width), dtype=np.uint8)
    uu = np.rint((local_x - min_x) * float(scale_px_per_m)).astype(np.int32)
    vv = np.rint((max_y - local_y) * float(scale_px_per_m)).astype(np.int32)
    inside = (uu >= 0) & (uu < width) & (vv >= 0) & (vv < height)
    rect_mask[vv[inside], uu[inside]] = 255
    rect_mask = cv2.morphologyEx(rect_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    rect_mask = cv2.morphologyEx(rect_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return RectifiedPlane(
        mask_u8=rect_mask,
        scale_px_per_m=float(scale_px_per_m),
        origin_x_m=float(min_x),
        origin_y_m=float(max_y),
        basis_x_cam=np.array(basis_x, dtype=np.float64),
        basis_y_cam=np.array(basis_y, dtype=np.float64),
        plane_point_cam=np.array(plane_point, dtype=np.float64),
        plane_normal_cam=np.array(normal, dtype=np.float64),
        depth_point_count=int(inlier_mask.shape[0]),
        plane_inlier_count=int(points_cam.shape[0]),
        extent_x_m=float(extent_x_m),
        extent_y_m=float(extent_y_m),
    )


def rect_metric_to_pixel(rect, xy_m):
    x = float(xy_m[0])
    y = float(xy_m[1])
    u = (x - float(rect.origin_x_m)) * float(rect.scale_px_per_m)
    v = (float(rect.origin_y_m) - y) * float(rect.scale_px_per_m)
    return np.array([u, v], dtype=np.float64)


def rect_pixel_to_metric(rect, uv_px):
    u = float(uv_px[0])
    v = float(uv_px[1])
    x = float(rect.origin_x_m) + u / float(rect.scale_px_per_m)
    y = float(rect.origin_y_m) - v / float(rect.scale_px_per_m)
    return np.array([x, y], dtype=np.float64)


def first_occupied_radius(mask_u8, center_u, center_v, theta_rad, r_min_px, r_max_px):
    radii = np.linspace(float(r_min_px), float(r_max_px), num=max(48, int(r_max_px - r_min_px) + 8), dtype=np.float64)
    uu = np.rint(float(center_u) + radii * math.cos(float(theta_rad))).astype(np.int32)
    vv = np.rint(float(center_v) - radii * math.sin(float(theta_rad))).astype(np.int32)
    uu = np.clip(uu, 0, mask_u8.shape[1] - 1)
    vv = np.clip(vv, 0, mask_u8.shape[0] - 1)
    occ = mask_u8[vv, uu] > 0
    if not np.any(occ):
        return None
    return float(radii[int(np.argmax(occ))])


def circular_smooth(signal, kernel_size=11):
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


def sample_circle_coverage(mask_u8, center_u, center_v, radius_px, theta_bins=720):
    theta = np.linspace(0.0, 2.0 * math.pi, num=max(180, int(theta_bins)), endpoint=False, dtype=np.float64)
    uu = np.rint(float(center_u) + float(radius_px) * np.cos(theta)).astype(np.int32)
    vv = np.rint(float(center_v) - float(radius_px) * np.sin(theta)).astype(np.int32)
    uu = np.clip(uu, 0, mask_u8.shape[1] - 1)
    vv = np.clip(vv, 0, mask_u8.shape[0] - 1)
    return float(np.mean(mask_u8[vv, uu] > 0))


def pick_profile_transition(radii_px, coverage, derivative, start_ratio, end_ratio, mode):
    outer_radius_px = float(np.max(radii_px))
    lo = float(start_ratio) * outer_radius_px
    hi = float(end_ratio) * outer_radius_px
    best = None
    for idx in range(3, len(radii_px) - 3):
        radius_px = float(radii_px[idx])
        if radius_px < lo or radius_px > hi:
            continue
        before = float(np.mean(coverage[idx - 3 : idx]))
        after = float(np.mean(coverage[idx + 1 : idx + 4]))
        slope = float(derivative[idx])
        if mode == "rise":
            delta = after - before
            if slope <= 0.0 or delta < 0.12 or after < 0.58:
                continue
            score = 1.3 * delta + 0.7 * slope + 0.2 * after
        else:
            delta = before - after
            if slope >= 0.0 or delta < 0.08 or before < 0.34:
                continue
            score = 1.3 * delta + 0.7 * abs(slope) + 0.15 * before
        if best is None or score > best["score"]:
            best = {
                "radius_px": float(radius_px),
                "before": float(before),
                "after": float(after),
                "delta": float(delta),
                "score": float(score),
            }
    return best


def pick_profile_extremum(radii_px, coverage, derivative, start_ratio, end_ratio, mode):
    outer_radius_px = float(np.max(radii_px))
    lo = float(start_ratio) * outer_radius_px
    hi = float(end_ratio) * outer_radius_px
    best = None
    for idx in range(3, len(radii_px) - 3):
        radius_px = float(radii_px[idx])
        if radius_px < lo or radius_px > hi:
            continue
        before = float(np.mean(coverage[idx - 3 : idx]))
        after = float(np.mean(coverage[idx + 1 : idx + 4]))
        slope = float(derivative[idx])
        if mode == "rise":
            delta = after - before
            if slope <= 0.0 or delta < 0.06:
                continue
            score = 1.10 * delta + 0.90 * slope + 0.10 * after
        else:
            delta = before - after
            if slope >= 0.0 or delta < 0.05:
                continue
            score = 1.10 * delta + 0.90 * abs(slope) + 0.10 * before
        if best is None or score > best["score"]:
            best = {
                "radius_px": float(radius_px),
                "before": float(before),
                "after": float(after),
                "delta": float(delta),
                "score": float(score),
            }
    return best


def estimate_hub_and_rim_radii(mask_u8, center_u, center_v, outer_radius_px):
    radii_px = np.linspace(
        max(6.0, float(outer_radius_px) * 0.04),
        float(outer_radius_px) * 0.95,
        num=max(140, int(round(float(outer_radius_px) * 0.95))),
        dtype=np.float64,
    )
    coverage_raw = np.array(
        [sample_circle_coverage(mask_u8, center_u, center_v, radius_px) for radius_px in radii_px],
        dtype=np.float64,
    )
    coverage = circular_smooth(coverage_raw, kernel_size=9)
    derivative = np.gradient(coverage, radii_px)

    rim_pick = pick_profile_transition(radii_px, coverage, derivative, 0.52, 0.90, "rise")
    if rim_pick is None:
        rim_pick = pick_profile_transition(radii_px, coverage, derivative, 0.48, 0.94, "rise")
    if rim_pick is None:
        rim_pick = pick_profile_extremum(radii_px, coverage, derivative, 0.48, 0.94, "rise")
    if rim_pick is None:
        raise RuntimeError("failed rim-inner radius profile fit")

    rim_limit_px = float(rim_pick["radius_px"])
    max_radius_px = float(np.max(radii_px))
    inner_mask = (radii_px >= 0.08 * max_radius_px) & (radii_px <= min(0.34 * max_radius_px, 0.45 * rim_limit_px))
    mid_mask = (radii_px >= 0.18 * max_radius_px) & (radii_px <= min(0.76 * max_radius_px, 0.76 * rim_limit_px))
    if not np.any(inner_mask) or not np.any(mid_mask):
        raise RuntimeError("failed hub profile support window")
    center_level = float(np.percentile(coverage[inner_mask], 90.0))
    trough_level = float(np.percentile(coverage[mid_mask], 15.0))
    hub_threshold = float(trough_level + 0.58 * max(center_level - trough_level, 0.0))

    hub_pick = None
    hub_hi_px = min(0.48 * max_radius_px, float(rim_limit_px) - 14.0)
    for idx in range(3, len(radii_px) - 4):
        radius_px = float(radii_px[idx])
        if radius_px < 0.10 * max_radius_px or radius_px > hub_hi_px:
            continue
        before = float(np.mean(coverage[max(0, idx - 3) : idx]))
        after = float(np.mean(coverage[idx : idx + 4]))
        if before > hub_threshold and after <= hub_threshold:
            hub_pick = {
                "radius_px": float(radius_px),
                "before": float(before),
                "after": float(after),
                "delta": float(before - after),
                "score": float(before - after),
            }
            break
    if hub_pick is None:
        hub_pick = pick_profile_transition(
            radii_px,
            coverage,
            derivative,
            0.10,
            min(0.48, float(rim_limit_px) / max(float(outer_radius_px), 1e-6) - 0.08),
            "fall",
        )
    if hub_pick is None:
        raise RuntimeError("failed hub radius profile fit")

    hub_radius_px = float(np.clip(hub_pick["radius_px"], 0.14 * float(outer_radius_px), 0.46 * float(outer_radius_px)))
    rim_radius_px = float(np.clip(rim_pick["radius_px"], 0.62 * float(outer_radius_px), 0.92 * float(outer_radius_px)))
    if hub_radius_px >= rim_radius_px - 10.0:
        raise RuntimeError(
            f"invalid profile radii hub={hub_radius_px:.1f}px rim={rim_radius_px:.1f}px outer={float(outer_radius_px):.1f}px"
        )
    return {
        "hub_radius_px": float(hub_radius_px),
        "rim_inner_radius_px": float(rim_radius_px),
        "hub_raw_radius_px": float(hub_pick["radius_px"]),
        "rim_raw_radius_px": float(rim_pick["radius_px"]),
        "hub_drop": float(hub_pick["delta"]),
        "rim_rise": float(rim_pick["delta"]),
        "hub_threshold": float(hub_threshold),
    }


def wrap_angle_rad(theta_rad):
    return float(theta_rad) % (2.0 * math.pi)


def unwrap_segment_indices(start_idx, length, total_size):
    total_size = max(1, int(total_size))
    length = max(0, int(length))
    start_idx = int(start_idx) % total_size
    if length <= 0:
        return np.zeros((0,), dtype=np.int32)
    return (start_idx + np.arange(length, dtype=np.int32)) % total_size


def circular_segments(mask_bool):
    arr = np.array(mask_bool, dtype=bool).reshape((-1,))
    total_size = int(arr.size)
    if total_size <= 0 or not np.any(arr):
        return []
    if np.all(arr):
        return [{"start": 0, "end": total_size - 1, "length": total_size}]
    starts = np.where(arr & (~np.roll(arr, 1)))[0]
    segments = []
    for start in starts:
        length = 0
        idx = int(start)
        while arr[idx]:
            length += 1
            idx = (idx + 1) % total_size
            if idx == int(start):
                break
        end = (int(start) + length - 1) % total_size
        segments.append({"start": int(start), "end": int(end), "length": int(length)})
    segments.sort(key=lambda item: item["start"])
    return segments


def circular_gap_bins(end_idx, next_start_idx, total_size):
    total_size = max(1, int(total_size))
    return int((int(next_start_idx) - int(end_idx) - 1) % total_size)


def otsu_threshold_signal(signal):
    arr = np.clip(np.array(signal, dtype=np.float64).reshape((-1,)), 0.0, 1.0)
    if arr.size <= 0:
        return 0.5
    spread = float(np.max(arr) - np.min(arr))
    if spread <= 1e-6:
        return float(arr[0])
    if cv2 is None:
        return float(0.5 * (np.percentile(arr, 25.0) + np.percentile(arr, 75.0)))
    signal_u8 = np.rint(arr * 255.0).astype(np.uint8).reshape((-1, 1))
    threshold_u8, _ = cv2.threshold(signal_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(threshold_u8) / 255.0


def sample_polar_mask(mask_u8, center_u, center_v, r_start_px, r_end_px, angle_bins=720):
    angle_bins = max(180, int(angle_bins))
    r_start_px = max(0.0, float(r_start_px))
    r_end_px = max(r_start_px + 1.0, float(r_end_px))
    radial_bins = max(32, int(round(r_end_px - r_start_px)) + 1)
    radii = np.linspace(r_start_px, r_end_px, num=radial_bins, dtype=np.float64)
    theta = np.linspace(0.0, 2.0 * math.pi, num=angle_bins, endpoint=False, dtype=np.float64)
    uu = np.rint(float(center_u) + radii[:, None] * np.cos(theta)[None, :]).astype(np.int32)
    vv = np.rint(float(center_v) - radii[:, None] * np.sin(theta)[None, :]).astype(np.int32)
    uu = np.clip(uu, 0, mask_u8.shape[1] - 1)
    vv = np.clip(vv, 0, mask_u8.shape[0] - 1)
    polar = np.array(mask_u8[vv, uu] > 0, dtype=np.float32)
    return polar, radii, theta


def measure_boundary_support(polar_mask, outer_row_mask, boundary_idx, inside_sign):
    polar = np.array(polar_mask, dtype=np.float64)
    if polar.ndim != 2 or polar.shape[1] <= 0:
        return 0.0, 0.0, 1.0
    if np.any(outer_row_mask):
        polar = polar[np.array(outer_row_mask, dtype=bool)]
    if polar.size <= 0:
        return 0.0, 0.0, 1.0
    angle_bins = int(polar.shape[1])
    window = max(2, int(round(angle_bins * 4.0 / 360.0)))
    inside_offsets = int(inside_sign) * np.arange(1, window + 1, dtype=np.int32)
    outside_offsets = -int(inside_sign) * np.arange(1, window + 1, dtype=np.int32)
    inside_idx = (int(boundary_idx) + inside_offsets) % angle_bins
    outside_idx = (int(boundary_idx) + outside_offsets) % angle_bins
    inside_occ = float(np.mean(polar[:, inside_idx]))
    outside_occ = float(np.mean(polar[:, outside_idx]))
    row_inside = np.mean(polar[:, inside_idx], axis=1)
    row_outside = np.mean(polar[:, outside_idx], axis=1)
    row_support = float(np.mean((row_inside >= 0.45) & (row_outside <= 0.35)))
    support = float(np.clip(0.40 * inside_occ + 0.35 * (1.0 - outside_occ) + 0.25 * row_support, 0.0, 1.0))
    return support, inside_occ, outside_occ


def extract_spoke_sectors_polar(mask_u8, center_u, center_v, hub_radius_px, rim_inner_radius_px):
    polar_mask, radii_px, theta_rad = sample_polar_mask(
        mask_u8,
        center_u,
        center_v,
        float(hub_radius_px) + 2.0,
        float(rim_inner_radius_px) - 2.0,
        angle_bins=720,
    )
    if polar_mask.shape[0] < 12:
        raise RuntimeError("insufficient_polar_radial_support")

    outer_band_px = max(10.0, 0.12 * max(float(rim_inner_radius_px) - float(hub_radius_px), 1.0))
    outer_row_mask = radii_px >= max(float(hub_radius_px) + 4.0, float(rim_inner_radius_px) - outer_band_px)
    signal_all = np.mean(polar_mask, axis=0)
    signal_outer = np.mean(polar_mask[outer_row_mask], axis=0) if np.any(outer_row_mask) else signal_all
    smooth_kernel = max(9, int(round(theta_rad.size * 3.0 / 360.0)))
    if smooth_kernel % 2 == 0:
        smooth_kernel += 1
    signal = circular_smooth(0.40 * signal_all + 0.60 * signal_outer, kernel_size=smooth_kernel)
    signal_spread = float(np.percentile(signal, 90.0) - np.percentile(signal, 10.0))
    if signal_spread < 0.08:
        raise RuntimeError(f"polar_spoke_signal_too_flat:{signal_spread:.2f}")

    threshold = otsu_threshold_signal(signal)
    binary = signal >= float(threshold)
    if not np.any(binary) or np.all(binary):
        midpoint = float(0.5 * (np.percentile(signal, 25.0) + np.percentile(signal, 75.0)))
        binary = signal >= midpoint
        threshold = midpoint
    segments = circular_segments(binary)
    if len(segments) <= 0:
        raise RuntimeError("no_polar_spoke_sectors")

    filtered = []
    for seg in segments:
        width_deg = 360.0 * float(seg["length"]) / float(theta_rad.size)
        idxs = unwrap_segment_indices(seg["start"], seg["length"], theta_rad.size)
        fill = float(np.mean(signal[idxs]))
        outer_fill = float(np.mean(signal_outer[idxs]))
        if width_deg < 4.0:
            continue
        if fill < max(float(threshold), 0.18) or outer_fill < 0.12:
            continue
        sin_mean = float(np.mean(np.sin(theta_rad[idxs])))
        cos_mean = float(np.mean(np.cos(theta_rad[idxs])))
        filtered.append(
            {
                "start": int(seg["start"]),
                "end": int(seg["end"]),
                "length": int(seg["length"]),
                "width_deg": float(width_deg),
                "sector_fill": float(fill),
                "outer_fill": float(outer_fill),
                "angle_rad": wrap_angle_rad(math.atan2(sin_mean, cos_mean)),
            }
        )
    if len(filtered) <= 0:
        raise RuntimeError("no_supported_polar_spoke_sectors")

    filtered.sort(key=lambda item: item["start"])
    total_size = int(theta_rad.size)
    for idx, sector in enumerate(filtered):
        prev_sector = filtered[(idx - 1) % len(filtered)]
        next_sector = filtered[(idx + 1) % len(filtered)]
        cw_gap_bins = circular_gap_bins(prev_sector["end"], sector["start"], total_size)
        ccw_gap_bins = circular_gap_bins(sector["end"], next_sector["start"], total_size)
        cw_support, cw_inside_occ, cw_outside_occ = measure_boundary_support(
            polar_mask, outer_row_mask, sector["start"], inside_sign=1
        )
        ccw_support, ccw_inside_occ, ccw_outside_occ = measure_boundary_support(
            polar_mask, outer_row_mask, sector["end"], inside_sign=-1
        )
        sector.update(
            {
                "cw_gap_bins": int(cw_gap_bins),
                "ccw_gap_bins": int(ccw_gap_bins),
                "cw_gap_deg": 360.0 * float(cw_gap_bins) / float(total_size),
                "ccw_gap_deg": 360.0 * float(ccw_gap_bins) / float(total_size),
                "cw_boundary_theta_rad": wrap_angle_rad(theta_rad[sector["start"]]),
                "ccw_boundary_theta_rad": wrap_angle_rad(theta_rad[sector["end"]]),
                "cw_boundary_support": float(cw_support),
                "ccw_boundary_support": float(ccw_support),
                "cw_inside_occ": float(cw_inside_occ),
                "cw_outside_occ": float(cw_outside_occ),
                "ccw_inside_occ": float(ccw_inside_occ),
                "ccw_outside_occ": float(ccw_outside_occ),
            }
        )
    return {
        "sectors": filtered,
        "signal_threshold": float(threshold),
        "signal_spread": float(signal_spread),
        "signal_mean": float(np.mean(signal)),
    }


def build_spoke_region_mask(mask_u8, center_u, center_v, hub_radius_px, rim_inner_radius_px):
    yy, xx = np.mgrid[0 : mask_u8.shape[0], 0 : mask_u8.shape[1]]
    rr = np.hypot(xx - float(center_u), yy - float(center_v))
    upper = max(float(hub_radius_px) + 12.0, float(rim_inner_radius_px) - 10.0)
    region = (
        (mask_u8 > 0)
        & (rr >= float(hub_radius_px) * 0.98)
        & (rr <= upper)
    )
    region = np.where(region, 255, 0).astype(np.uint8)
    region = cv2.morphologyEx(region, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return region


def angle_distance_rad(lhs, rhs):
    return abs(math.atan2(math.sin(float(lhs) - float(rhs)), math.cos(float(lhs) - float(rhs))))


def motion_distance_rad(theta_from, theta_to, direction):
    if str(direction).lower() == "cw":
        return wrap_angle_rad(float(theta_from) - float(theta_to))
    return wrap_angle_rad(float(theta_to) - float(theta_from))


def motion_distance_deg(theta_from, theta_to, direction):
    return float(math.degrees(motion_distance_rad(theta_from, theta_to, direction)))


def build_region_boundary_samples(region_u8, rect, center_xy_m):
    boundary = (
        (region_u8 > 0).astype(np.uint8)
        - cv2.erode((region_u8 > 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
    ) > 0
    ys, xs = np.nonzero(boundary)
    if xs.size <= 0:
        return {
            "rel_xy": np.zeros((0, 2), dtype=np.float64),
            "radius_m": np.zeros((0,), dtype=np.float64),
            "theta_rad": np.zeros((0,), dtype=np.float64),
        }
    pts_uv = np.column_stack([xs.astype(np.float64), ys.astype(np.float64)])
    pts_xy = np.array([rect_pixel_to_metric(rect, uv) for uv in pts_uv], dtype=np.float64)
    pts_rel = pts_xy - np.array(center_xy_m, dtype=np.float64)[None, :]
    pts_r = np.linalg.norm(pts_rel, axis=1)
    pts_theta = np.array([wrap_angle_rad(math.atan2(float(item[1]), float(item[0]))) for item in pts_rel], dtype=np.float64)
    return {
        "rel_xy": np.array(pts_rel, dtype=np.float64),
        "radius_m": np.array(pts_r, dtype=np.float64),
        "theta_rad": np.array(pts_theta, dtype=np.float64),
    }


def fit_sector_side_line(boundary_samples, sector_angle_rad, sector_width_deg, boundary_theta_rad, rim_inner_radius_m):
    pts_rel = np.array(boundary_samples.get("rel_xy", []), dtype=np.float64)
    pts_r = np.array(boundary_samples.get("radius_m", []), dtype=np.float64)
    pts_theta = np.array(boundary_samples.get("theta_rad", []), dtype=np.float64)
    if pts_rel.shape[0] < 8 or pts_r.size != pts_rel.shape[0] or pts_theta.size != pts_rel.shape[0]:
        return None

    e_r = np.array([math.cos(float(sector_angle_rad)), math.sin(float(sector_angle_rad))], dtype=np.float64)
    e_t = np.array([-e_r[1], e_r[0]], dtype=np.float64)
    boundary_side_sign = (
        1.0
        if float(np.dot(np.array([math.cos(float(boundary_theta_rad)), math.sin(float(boundary_theta_rad))], dtype=np.float64), e_t))
        >= 0.0
        else -1.0
    )
    s = pts_rel @ e_r
    t = pts_rel @ e_t
    boundary_angle_dist = np.array([angle_distance_rad(val, float(boundary_theta_rad)) for val in pts_theta], dtype=np.float64)
    side_window_deg = float(np.clip(0.72 * max(float(sector_width_deg), 14.0), 14.0, 38.0))
    base_mask = (
        (pts_r >= 0.22 * float(rim_inner_radius_m))
        & (pts_r <= 1.04 * float(rim_inner_radius_m))
        & (boundary_angle_dist <= math.radians(side_window_deg))
    )
    if int(np.count_nonzero(base_mask)) < 8:
        return None

    s_sel = s[base_mask]
    t_sel = t[base_mask]
    design = np.column_stack([s_sel, np.ones_like(s_sel)])
    line_a, line_b = np.linalg.lstsq(design, t_sel, rcond=None)[0]
    residual_m = float(np.sqrt(np.mean((design @ np.array([line_a, line_b], dtype=np.float64) - t_sel) ** 2)))
    return {
        "e_r": np.array(e_r, dtype=np.float64),
        "e_t": np.array(e_t, dtype=np.float64),
        "line_a": float(line_a),
        "line_b": float(line_b),
        "line_residual_m": float(residual_m),
        "side_sign": float(boundary_side_sign),
        "fit_count": int(s_sel.size),
    }

def solve_circle_line_point(line_a, line_b, radius_m, e_r, e_t, theta_hint_rad):
    line_quad_a = 1.0 + float(line_a) * float(line_a)
    line_quad_b = 2.0 * float(line_a) * float(line_b)
    line_quad_c = float(line_b) * float(line_b) - float(radius_m) ** 2
    line_disc = line_quad_b * line_quad_b - 4.0 * line_quad_a * line_quad_c
    if line_disc < 0.0:
        return None
    roots = [
        (-line_quad_b + math.sqrt(line_disc)) / (2.0 * line_quad_a),
        (-line_quad_b - math.sqrt(line_disc)) / (2.0 * line_quad_a),
    ]
    candidates = []
    for s_coord in roots:
        t_coord = float(line_a) * float(s_coord) + float(line_b)
        rel_xy = float(s_coord) * np.array(e_r, dtype=np.float64) + float(t_coord) * np.array(e_t, dtype=np.float64)
        theta_rad = wrap_angle_rad(math.atan2(float(rel_xy[1]), float(rel_xy[0])))
        candidates.append(
            {
                "s_coord": float(s_coord),
                "rel_xy": np.array(rel_xy, dtype=np.float64),
                "theta_rad": float(theta_rad),
                "theta_error_rad": float(angle_distance_rad(theta_rad, float(theta_hint_rad))),
            }
        )
    if not candidates:
        return None
    candidates.sort(key=lambda item: (float(item["theta_error_rad"]), -float(item["s_coord"])))
    return candidates[0]


def build_contact_retreat_direction(slot_rel_xy, e_r, e_t, line_a, side_sign):
    radial_outward = normalize(np.array(slot_rel_xy, dtype=np.float64))
    if radial_outward is None:
        return None
    line_norm = math.sqrt(1.0 + float(line_a) * float(line_a))
    line_positive_normal = ((-float(line_a)) * np.array(e_r, dtype=np.float64) + np.array(e_t, dtype=np.float64)) / max(line_norm, 1e-9)
    spoke_clear_dir = float(side_sign) * np.array(line_positive_normal, dtype=np.float64)
    retreat_dir = normalize(spoke_clear_dir - radial_outward)
    if retreat_dir is None:
        return None
    return np.array(retreat_dir, dtype=np.float64)


def candidate_selection_key(item):
    return (
        -float(item.get("candidate_evidence", 0.0)),
        float(item.get("retreat_distance_m", 1e9)),
        float(item.get("side_contact_error_m", 1e9)),
        float(item.get("contact_balance_m", 1e9)),
        float(item.get("approach_delta_deg", 1e9)),
        -float(item.get("boundary_support", 0.0)),
        -float(item.get("junction_support", 0.0)),
        float(item.get("slot_center_cam", [0.0, 0.0, 1e9])[2]),
    )


def sample_junction_support(mask_u8, center_u, center_v, target_radius_px, junction_rel_xy_m, e_t, side_sign):
    theta = math.atan2(float(junction_rel_xy_m[1]), float(junction_rel_xy_m[0]))
    e_theta = np.array([-math.sin(theta), math.cos(theta)], dtype=np.float64)
    tangent_sign = 1.0 if float(np.dot(float(side_sign) * np.array(e_t, dtype=np.float64), e_theta)) >= 0.0 else -1.0
    hits = []
    for dtheta_deg in np.linspace(1.0, 6.0, num=6):
        radius = first_occupied_radius(
            mask_u8,
            center_u,
            center_v,
            theta + tangent_sign * math.radians(float(dtheta_deg)),
            max(0.0, float(target_radius_px) - 10.0),
            float(target_radius_px) + 16.0,
        )
        if radius is None:
            hits.append(0.0)
        else:
            hits.append(1.0 if abs(radius - float(target_radius_px)) <= 6.0 else 0.0)
    return float(np.mean(hits)) if hits else 0.0


def plane_xy_to_cam(plane_point_cam, basis_x_cam, basis_y_cam, xy_m):
    return (
        np.array(plane_point_cam, dtype=np.float64)
        + float(xy_m[0]) * np.array(basis_x_cam, dtype=np.float64)
        + float(xy_m[1]) * np.array(basis_y_cam, dtype=np.float64)
    )


def project_pixel_to_plane_xy(u, v, plane_point_cam, plane_normal_cam, basis_x_cam, basis_y_cam, fx, fy, cx, cy):
    point_cam = ray_plane_intersection(u, v, plane_point_cam, plane_normal_cam, fx, fy, cx, cy)
    if point_cam is None:
        return None, None
    rel = np.array(point_cam, dtype=np.float64) - np.array(plane_point_cam, dtype=np.float64)
    xy_m = np.array(
        [
            float(rel @ np.array(basis_x_cam, dtype=np.float64)),
            float(rel @ np.array(basis_y_cam, dtype=np.float64)),
        ],
        dtype=np.float64,
    )
    return xy_m, np.array(point_cam, dtype=np.float64)


def build_image_region_boundary_samples(
    region_u8,
    plane_point_cam,
    plane_normal_cam,
    basis_x_cam,
    basis_y_cam,
    center_xy_m,
    fx,
    fy,
    cx,
    cy,
):
    boundary = (
        (region_u8 > 0).astype(np.uint8)
        - cv2.erode((region_u8 > 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
    ) > 0
    ys, xs = np.nonzero(boundary)
    pts_rel = []
    pts_r = []
    pts_theta = []
    for u, v in zip(xs.tolist(), ys.tolist()):
        xy_m, _ = project_pixel_to_plane_xy(
            u,
            v,
            plane_point_cam,
            plane_normal_cam,
            basis_x_cam,
            basis_y_cam,
            fx,
            fy,
            cx,
            cy,
        )
        if xy_m is None:
            continue
        rel_xy = np.array(xy_m, dtype=np.float64) - np.array(center_xy_m, dtype=np.float64)
        pts_rel.append(rel_xy)
        pts_r.append(float(np.linalg.norm(rel_xy)))
        pts_theta.append(wrap_angle_rad(math.atan2(float(rel_xy[1]), float(rel_xy[0]))))
    if len(pts_rel) <= 0:
        return {
            "rel_xy": np.zeros((0, 2), dtype=np.float64),
            "radius_m": np.zeros((0,), dtype=np.float64),
            "theta_rad": np.zeros((0,), dtype=np.float64),
        }
    return {
        "rel_xy": np.array(pts_rel, dtype=np.float64),
        "radius_m": np.array(pts_r, dtype=np.float64),
        "theta_rad": np.array(pts_theta, dtype=np.float64),
    }


def estimate_image_circle_metric_radius(
    center_u,
    center_v,
    radius_px,
    plane_point_cam,
    plane_normal_cam,
    basis_x_cam,
    basis_y_cam,
    center_xy_m,
    fx,
    fy,
    cx,
    cy,
    samples=72,
):
    radii_m = []
    for theta in np.linspace(0.0, 2.0 * math.pi, num=max(24, int(samples)), endpoint=False, dtype=np.float64):
        u = float(center_u) + float(radius_px) * math.cos(float(theta))
        v = float(center_v) - float(radius_px) * math.sin(float(theta))
        xy_m, _ = project_pixel_to_plane_xy(
            u,
            v,
            plane_point_cam,
            plane_normal_cam,
            basis_x_cam,
            basis_y_cam,
            fx,
            fy,
            cx,
            cy,
        )
        if xy_m is None:
            continue
        radii_m.append(float(np.linalg.norm(np.array(xy_m, dtype=np.float64) - np.array(center_xy_m, dtype=np.float64))))
    if len(radii_m) <= 0:
        raise RuntimeError("failed metric radius projection")
    return float(np.median(np.array(radii_m, dtype=np.float64)))


def sample_projected_line_support(
    mask_u8,
    plane_point_cam,
    basis_x_cam,
    basis_y_cam,
    center_xy_m,
    e_r,
    e_t,
    line_a,
    line_b,
    s_start_m,
    s_end_m,
    fx,
    fy,
    cx,
    cy,
):
    values = []
    for s in np.linspace(float(s_start_m), float(s_end_m), num=48, dtype=np.float64):
        t = float(line_a) * float(s) + float(line_b)
        xy_m = np.array(center_xy_m, dtype=np.float64) + float(s) * np.array(e_r, dtype=np.float64) + float(t) * np.array(e_t, dtype=np.float64)
        point_cam = plane_xy_to_cam(plane_point_cam, basis_x_cam, basis_y_cam, xy_m)
        uv = cam_to_pixel(point_cam, fx, fy, cx, cy)
        if uv is None:
            values.append(0.0)
            continue
        u = int(round(float(uv[0])))
        v = int(round(float(uv[1])))
        x1 = max(0, u - 1)
        x2 = min(mask_u8.shape[1] - 1, u + 1)
        y1 = max(0, v - 1)
        y2 = min(mask_u8.shape[0] - 1, v + 1)
        if x2 < x1 or y2 < y1:
            values.append(0.0)
            continue
        values.append(float(np.max(mask_u8[y1 : y2 + 1, x1 : x2 + 1] > 0)))
    return float(np.mean(values)) if values else 0.0

def build_direct_contact_candidate(
    mask_u8,
    boundary_samples,
    sector,
    side,
    direction,
    center_xy_m,
    rim_inner_radius_m,
    rim_inner_radius_px,
    center_u,
    center_v,
    plane_point_cam,
    basis_x_cam,
    basis_y_cam,
    fx,
    fy,
    cx,
    cy,
    tool_radius_m,
    slot_clearance_m,
):
    if str(side) == "cw_side":
        boundary_theta_rad = float(sector.get("cw_boundary_theta_rad", 0.0))
        boundary_support = float(sector.get("cw_boundary_support", 0.0))
        inside_occ = float(sector.get("cw_inside_occ", 0.0))
        outside_occ = float(sector.get("cw_outside_occ", 1.0))
        gap_span_deg = float(sector.get("cw_gap_deg", 0.0))
    else:
        boundary_theta_rad = float(sector.get("ccw_boundary_theta_rad", 0.0))
        boundary_support = float(sector.get("ccw_boundary_support", 0.0))
        inside_occ = float(sector.get("ccw_inside_occ", 0.0))
        outside_occ = float(sector.get("ccw_outside_occ", 1.0))
        gap_span_deg = float(sector.get("ccw_gap_deg", 0.0))

    fit = fit_sector_side_line(
        boundary_samples,
        float(sector.get("angle_rad", 0.0)),
        float(sector.get("width_deg", 0.0)),
        boundary_theta_rad,
        rim_inner_radius_m,
    )
    if fit is None:
        return None

    px_per_m = float(rim_inner_radius_px) / max(float(rim_inner_radius_m), 1e-9)
    e_r = np.array(fit["e_r"], dtype=np.float64)
    e_t = np.array(fit["e_t"], dtype=np.float64)
    line_a = float(fit["line_a"])
    line_b = float(fit["line_b"])
    line_norm = float(math.sqrt(1.0 + line_a * line_a))
    effective_radius_m = float(tool_radius_m) + float(slot_clearance_m)
    effective_radius_px = float(effective_radius_m) * float(px_per_m)
    target_radius_m = float(rim_inner_radius_m) - float(effective_radius_m)
    if target_radius_m <= 1e-6:
        return None

    delta_theta_rad = math.asin(min(0.98, float(effective_radius_m) / max(float(target_radius_m), 1e-9)))
    required_gap_deg = 2.0 * math.degrees(delta_theta_rad)
    slot_theta_hint_rad = (
        wrap_angle_rad(boundary_theta_rad - 0.5 * delta_theta_rad)
        if str(side) == "cw_side"
        else wrap_angle_rad(boundary_theta_rad + 0.5 * delta_theta_rad)
    )

    slot_hint_rel_xy = float(target_radius_m) * np.array(
        [math.cos(slot_theta_hint_rad), math.sin(slot_theta_hint_rad)],
        dtype=np.float64,
    )
    hint_s = float(slot_hint_rel_xy @ e_r)
    hint_t = float(slot_hint_rel_xy @ e_t)
    hint_signed_distance = float(hint_t - (line_a * hint_s + line_b))
    side_sign = 1.0 if hint_signed_distance >= 0.0 else -1.0

    junction_point = solve_circle_line_point(line_a, line_b, rim_inner_radius_m, e_r, e_t, boundary_theta_rad)
    if junction_point is None:
        return None
    junction_rel_xy = np.array(junction_point["rel_xy"], dtype=np.float64)
    junction_xy = np.array(center_xy_m, dtype=np.float64) + junction_rel_xy
    junction_cam = plane_xy_to_cam(plane_point_cam, basis_x_cam, basis_y_cam, junction_xy)
    junction_image_uv = cam_to_pixel(junction_cam, fx, fy, cx, cy)
    if junction_image_uv is None:
        return None

    slot_point = solve_circle_line_point(
        line_a,
        line_b + side_sign * float(effective_radius_m) * float(line_norm),
        target_radius_m,
        e_r,
        e_t,
        slot_theta_hint_rad,
    )
    if slot_point is None:
        approach_delta_deg = motion_distance_deg(slot_theta_hint_rad, boundary_theta_rad, direction)
        return {
            "side": str(side),
            "direction": str(direction),
            "candidate_evidence": 0.0,
            "spoke_angle_deg": float(math.degrees(float(sector.get("angle_rad", 0.0)))),
            "junction_rect_u": 0.0,
            "junction_rect_v": 0.0,
            "slot_rect_u": 0.0,
            "slot_rect_v": 0.0,
            "junction_image_u": float(junction_image_uv[0]),
            "junction_image_v": float(junction_image_uv[1]),
            "slot_image_u": float(junction_image_uv[0]),
            "slot_image_v": float(junction_image_uv[1]),
            "junction_cam": [float(v) for v in junction_cam[:3]],
            "slot_center_cam": [float(v) for v in junction_cam[:3]],
            "boundary_theta_deg": float(math.degrees(boundary_theta_rad)),
            "slot_theta_deg": float(math.degrees(slot_theta_hint_rad)),
            "slot_theta_theoretical_deg": float(math.degrees(slot_theta_hint_rad)),
            "slot_theta_adjust_deg": 0.0,
            "approach_delta_deg": float(approach_delta_deg),
            "approach_within_gap": int(approach_delta_deg <= float(gap_span_deg) + 1e-6),
            "slot_radius_adjust_m": 0.0,
            "radial_slack_m": 0.0,
            "side_contact_error_m": 0.0,
            "orbit_radius_m": float(target_radius_m),
            "junction_radius_m": float(np.linalg.norm(junction_rel_xy)),
            "boundary_support": float(boundary_support),
            "gap_span_deg": float(gap_span_deg),
            "gap_required_deg": float(required_gap_deg),
            "gap_support": 0.0,
            "sector_fill": float(sector.get("sector_fill", 0.0)),
            "outer_fill": float(sector.get("outer_fill", 0.0)),
            "inside_occ": float(inside_occ),
            "outside_occ": float(outside_occ),
            "line_support": 0.0,
            "junction_support": 0.0,
            "clearance_px": 0.0,
            "clearance_required_px": float(effective_radius_px),
            "clearance_margin_px": -float(effective_radius_px),
            "clearance_margin_m": -float(effective_radius_m),
            "selection_clearance_margin_px": -float(effective_radius_px),
            "selection_clearance_margin_m": -float(effective_radius_m),
            "slot_guard_clearance_px": float(effective_radius_px),
            "slot_guard_clearance_m": float(effective_radius_m),
            "overlap_ratio": 1.0,
            "sweep_hits": 999999,
            "retreat_distance_m": 0.0,
            "contact_balance_m": 999.0,
            "spoke_clearance_m": -999.0,
            "rim_clearance_m": -999.0,
            "slot_model": "motion_aligned_contact_min_retreat",
            "slot_search_remaining_gap_deg": 0.0,
            "slot_search_trial_index": 0,
            "spoke_sector_index": int(sector.get("sector_index", 0)),
            "valid": False,
            "reasons": ["slot_contact_unresolved"],
        }

    slot_contact_rel_xy = np.array(slot_point["rel_xy"], dtype=np.float64)
    retreat_dir = build_contact_retreat_direction(slot_contact_rel_xy, e_r, e_t, line_a, side_sign)
    if retreat_dir is None:
        return None

    line_support = sample_projected_line_support(
        mask_u8,
        plane_point_cam,
        basis_x_cam,
        basis_y_cam,
        center_xy_m,
        e_r,
        e_t,
        line_a,
        line_b,
        max(0.0, float(rim_inner_radius_m) - 0.080),
        max(0.0, float(rim_inner_radius_m) - 0.004),
        fx,
        fy,
        cx,
        cy,
    )
    junction_support = sample_junction_support(
        mask_u8,
        center_u,
        center_v,
        rim_inner_radius_px,
        junction_rel_xy,
        e_t,
        side_sign,
    )
    gap_support = float(np.clip(float(gap_span_deg) / max(float(required_gap_deg), 1e-6), 0.0, 1.0))
    retreat_step_m = max(1.5 / max(float(px_per_m), 1e-9), 0.25 * float(slot_clearance_m))
    max_retreat_m = max(2.0 * float(retreat_step_m), 0.35 * float(tool_radius_m))
    retreat_steps = max(1, int(math.floor(float(max_retreat_m) / max(float(retreat_step_m), 1e-9))) + 1)
    best_invalid = None
    for retreat_index in range(retreat_steps):
        retreat_distance_m = min(float(retreat_index) * float(retreat_step_m), float(max_retreat_m))
        slot_rel_xy = np.array(slot_contact_rel_xy, dtype=np.float64) + float(retreat_distance_m) * np.array(retreat_dir, dtype=np.float64)
        slot_xy = np.array(center_xy_m, dtype=np.float64) + np.array(slot_rel_xy, dtype=np.float64)
        slot_center_cam = plane_xy_to_cam(plane_point_cam, basis_x_cam, basis_y_cam, slot_xy)
        slot_uv = cam_to_pixel(slot_center_cam, fx, fy, cx, cy)
        if slot_uv is None:
            continue

        slot_u = float(slot_uv[0])
        slot_v = float(slot_uv[1])
        pixel_u = int(round(float(slot_u)))
        pixel_v = int(round(float(slot_v)))
        if pixel_u < 0 or pixel_u >= mask_u8.shape[1] or pixel_v < 0 or pixel_v >= mask_u8.shape[0]:
            continue

        orbit_radius_m = float(np.linalg.norm(slot_rel_xy))
        radial_slack_m = max(float(target_radius_m) - float(orbit_radius_m), 0.0)
        slot_theta_rad = wrap_angle_rad(math.atan2(float(slot_rel_xy[1]), float(slot_rel_xy[0])))
        approach_delta_deg = motion_distance_deg(slot_theta_rad, boundary_theta_rad, direction)
        approach_support = float(np.clip(1.0 - float(approach_delta_deg) / max(float(gap_span_deg), 1e-6), 0.0, 1.0))
        slot_s = float(slot_rel_xy @ e_r)
        slot_t = float(slot_rel_xy @ e_t)
        signed_line_distance_m = float((slot_t - (line_a * slot_s + line_b)) / max(line_norm, 1e-9))
        spoke_clearance_m = float(side_sign) * float(signed_line_distance_m) - float(tool_radius_m)
        rim_clearance_m = float(rim_inner_radius_m) - float(orbit_radius_m) - float(tool_radius_m)
        contact_balance_m = abs(float(spoke_clearance_m) - float(rim_clearance_m))
        side_contact_error_m = abs(float(spoke_clearance_m) - float(slot_clearance_m))
        projection_support = float(
            np.clip(1.0 - float(retreat_distance_m) / max(float(max_retreat_m), 1e-9), 0.0, 1.0)
        )
        # Rank by how well the local wheel geometry supports a true tangential slot,
        # not by how much empty image-space surrounds the candidate.
        boundary_model_support = float(
            min(
                max(float(boundary_support), float(line_support)),
                float(gap_support),
                float(approach_support),
                float(projection_support),
            )
        )
        shape_support = float(
            np.clip(
                0.65 * float(junction_support)
                + 0.35 * max(float(sector.get("sector_fill", 0.0)), float(sector.get("outer_fill", 0.0))),
                0.0,
                1.0,
            )
        )
        contact_support = float(
            np.clip(
                1.0
                / (
                    1.0
                    + max(float(side_contact_error_m), float(contact_balance_m))
                    / max(float(slot_clearance_m), 1e-9)
                ),
                0.0,
                1.0,
            )
        )
        candidate_evidence = float(
            np.clip(float(boundary_model_support) * float(shape_support) * float(contact_support), 0.0, 1.0)
        )

        reasons = []
        if float(gap_span_deg) + 1e-6 < float(required_gap_deg):
            reasons.append(f"gap_span_deg_{float(gap_span_deg):.1f}")
        if float(approach_delta_deg) > float(gap_span_deg) + 1e-6:
            reasons.append(f"boundary_not_ahead_{float(approach_delta_deg):.1f}")
        if min(float(spoke_clearance_m), float(rim_clearance_m)) < -1e-6:
            reasons.append("contact_outside_gap")

        candidate = {
            "side": str(side),
            "direction": str(direction),
            "candidate_evidence": float(candidate_evidence),
            "spoke_angle_deg": float(math.degrees(float(sector.get("angle_rad", 0.0)))),
            "junction_rect_u": 0.0,
            "junction_rect_v": 0.0,
            "slot_rect_u": 0.0,
            "slot_rect_v": 0.0,
            "junction_image_u": float(junction_image_uv[0]),
            "junction_image_v": float(junction_image_uv[1]),
            "slot_image_u": float(slot_u),
            "slot_image_v": float(slot_v),
            "junction_cam": [float(v) for v in junction_cam[:3]],
            "slot_center_cam": [float(v) for v in slot_center_cam[:3]],
            "boundary_theta_deg": float(math.degrees(boundary_theta_rad)),
            "slot_theta_deg": float(math.degrees(slot_theta_rad)),
            "slot_theta_theoretical_deg": float(math.degrees(slot_theta_hint_rad)),
            "slot_theta_adjust_deg": float(math.degrees(angle_distance_rad(slot_theta_rad, slot_theta_hint_rad))),
            "approach_delta_deg": float(approach_delta_deg),
            "approach_within_gap": int(float(approach_delta_deg) <= float(gap_span_deg) + 1e-6),
            "slot_radius_adjust_m": float(radial_slack_m),
            "radial_slack_m": float(radial_slack_m),
            "side_contact_error_m": float(side_contact_error_m),
            "orbit_radius_m": float(orbit_radius_m),
            "junction_radius_m": float(np.linalg.norm(junction_rel_xy)),
            "boundary_support": float(max(boundary_support, line_support)),
            "gap_span_deg": float(gap_span_deg),
            "gap_required_deg": float(required_gap_deg),
            "gap_support": float(gap_support),
            "sector_fill": float(sector.get("sector_fill", 0.0)),
            "outer_fill": float(sector.get("outer_fill", 0.0)),
            "inside_occ": float(inside_occ),
            "outside_occ": float(outside_occ),
            "line_support": float(line_support),
            "junction_support": float(junction_support),
            "clearance_px": float(effective_radius_px),
            "clearance_required_px": float(effective_radius_px),
            "clearance_margin_px": 0.0,
            "clearance_margin_m": 0.0,
            "selection_clearance_margin_px": 0.0,
            "selection_clearance_margin_m": 0.0,
            "slot_guard_clearance_px": float(effective_radius_px),
            "slot_guard_clearance_m": float(effective_radius_m),
            "overlap_ratio": 0.0,
            "sweep_hits": 0,
            "retreat_distance_m": float(retreat_distance_m),
            "contact_balance_m": float(contact_balance_m),
            "spoke_clearance_m": float(spoke_clearance_m),
            "rim_clearance_m": float(rim_clearance_m),
            "slot_model": "motion_aligned_contact_min_retreat",
            "slot_search_remaining_gap_deg": float(max(float(gap_span_deg) - float(required_gap_deg), 0.0)),
            "slot_search_trial_index": int(retreat_index + 1),
            "spoke_sector_index": int(sector.get("sector_index", 0)),
            "valid": bool(not reasons),
            "reasons": list(reasons),
        }
        if candidate["valid"]:
            return candidate
        if best_invalid is None or candidate_selection_key(candidate) < candidate_selection_key(best_invalid):
            best_invalid = candidate

    return best_invalid

def build_geometry(mask_u8, depth_frame, meta, _skip_stability=False, _skip_confidence_gate=False):
    if cv2 is None:
        raise RuntimeError("opencv is required for box-to-pose geometry")

    width = int(meta.get("width", depth_frame.shape[1]))
    height = int(meta.get("height", depth_frame.shape[0]))
    fx = float(meta.get("focal", [600.0, 600.0])[0])
    fy = float(meta.get("focal", [600.0, 600.0])[1])
    cx = float(meta.get("resolution", [width / 2.0, height / 2.0])[0])
    cy = float(meta.get("resolution", [width / 2.0, height / 2.0])[1])
    direction = str(meta.get("direction", "ccw")).lower()
    tool_radius_m = float(os.getenv("TOOL_ROD_RADIUS_M", "0.01"))
    # This clearance is the execution envelope budget, not just the ideal
    # geometric gap. It must absorb hand-eye, tool mounting, compliance, and
    # valve wobble error so the selected slot remains insertable online.
    slot_clearance_m = float(os.getenv("TOOL_SLOT_CLEARANCE_M", "0.0035"))

    mask_clean = refine_wheel_mask(mask_u8)
    center_u, center_v, outer_radius_px, circle_meta = fit_outer_circle(mask_clean)
    mask_geom = clip_mask_to_outer_circle(mask_clean, center_u, center_v, outer_radius_px, pad_scale=1.04)

    normal_cam, plane_point, plane_points = fit_plane_from_mask_depth(
        depth_frame,
        mask_geom,
        center_u,
        center_v,
        outer_radius_px,
        fx,
        fy,
        cx,
        cy,
    )
    center_cam = ray_plane_intersection(center_u, center_v, plane_point, normal_cam, fx, fy, cx, cy)
    if center_cam is None:
        raise RuntimeError("failed center ray-plane intersection")
    center_image_uv = cam_to_pixel(center_cam, fx, fy, cx, cy)
    if center_image_uv is None:
        raise RuntimeError("failed center projection")

    axis_seed = project_to_plane(np.array([1.0, 0.0, 0.0], dtype=np.float64), normal_cam)
    basis_x_cam = normalize(axis_seed)
    if basis_x_cam is None:
        basis_x_cam = normalize(project_to_plane(np.array([0.0, 1.0, 0.0], dtype=np.float64), normal_cam))
    basis_y_cam = normalize(np.cross(normal_cam, basis_x_cam))
    center_xy_m = np.array(
        [
            float((np.array(center_cam, dtype=np.float64) - np.array(plane_point, dtype=np.float64)) @ np.array(basis_x_cam, dtype=np.float64)),
            float((np.array(center_cam, dtype=np.float64) - np.array(plane_point, dtype=np.float64)) @ np.array(basis_y_cam, dtype=np.float64)),
        ],
        dtype=np.float64,
    )

    radial_profile = estimate_hub_and_rim_radii(mask_clean, center_u, center_v, outer_radius_px)
    hub_radius_px_raw = float(radial_profile["hub_raw_radius_px"])
    rim_inner_radius_px_raw = float(radial_profile["rim_raw_radius_px"])
    hub_radius_px = float(radial_profile["hub_radius_px"])
    rim_inner_radius_px = float(radial_profile["rim_inner_radius_px"])
    rim_inner_radius_m = estimate_image_circle_metric_radius(
        center_u,
        center_v,
        rim_inner_radius_px,
        plane_point,
        normal_cam,
        basis_x_cam,
        basis_y_cam,
        center_xy_m,
        fx,
        fy,
        cx,
        cy,
    )
    polar_model = extract_spoke_sectors_polar(mask_clean, center_u, center_v, hub_radius_px, rim_inner_radius_px)
    spoke_sectors = list(polar_model.get("sectors", []))
    if len(spoke_sectors) <= 0:
        raise RuntimeError("no_spoke_sectors_found")

    effective_radius_m = float(tool_radius_m + slot_clearance_m)
    if float(rim_inner_radius_m) <= float(effective_radius_m) + 1e-6:
        raise RuntimeError("tool radius exceeds rim slot radius")
    spoke_region = build_spoke_region_mask(mask_clean, center_u, center_v, hub_radius_px, rim_inner_radius_px)
    boundary_samples = build_image_region_boundary_samples(
        spoke_region,
        plane_point,
        normal_cam,
        basis_x_cam,
        basis_y_cam,
        center_xy_m,
        fx,
        fy,
        cx,
        cy,
    )

    candidates = []
    for sector_idx, sector in enumerate(spoke_sectors, start=1):
        sector = dict(sector)
        sector["sector_index"] = int(sector_idx)
        for side in ["cw_side", "ccw_side"]:
            local_candidate = build_direct_contact_candidate(
                mask_clean,
                boundary_samples,
                sector,
                side,
                direction,
                center_xy_m,
                rim_inner_radius_m,
                rim_inner_radius_px,
                center_u,
                center_v,
                plane_point,
                basis_x_cam,
                basis_y_cam,
                fx,
                fy,
                cx,
                cy,
                tool_radius_m,
                slot_clearance_m,
            )
            if local_candidate is not None:
                candidates.append(local_candidate)

    if len(candidates) <= 0:
        raise RuntimeError("no_motion_slot_candidates")

    valid_candidates = [item for item in candidates if bool(item.get("valid", False))]
    if valid_candidates:
        valid_candidates.sort(key=candidate_selection_key)
        selected = valid_candidates[0]
    else:
        candidates.sort(key=candidate_selection_key)
        best_invalid = candidates[0]
        best_reasons = ",".join(str(item) for item in best_invalid.get("reasons", [])) or "no_valid_candidate"
        raise RuntimeError(f"no_valid_motion_aligned_slot_candidate:{best_reasons}")

    outer_conf = float(circle_meta.get("circle_inlier_ratio", 0.0))
    outer_conf *= float(
        np.clip(
            1.0 - float(circle_meta.get("circle_residual_px", 999.0)) / max(0.03 * float(outer_radius_px), 1.0),
            0.0,
            1.0,
        )
    )
    hub_ratio = float(hub_radius_px) / max(float(outer_radius_px), 1e-6)
    rim_ratio = float(rim_inner_radius_px) / max(float(outer_radius_px), 1e-6)
    hub_conf = float(np.clip(1.0 - abs(hub_ratio - 0.30) / 0.15, 0.0, 1.0))
    rim_conf = float(np.clip(1.0 - abs(rim_ratio - 0.82) / 0.18, 0.0, 1.0))
    plane_conf = float(np.clip(float(plane_points) / 128.0, 0.0, 1.0))
    sector_fill_values = [float(item.get("sector_fill", 0.0)) for item in spoke_sectors]
    boundary_values = [
        0.5 * (float(item.get("cw_boundary_support", 0.0)) + float(item.get("ccw_boundary_support", 0.0)))
        for item in spoke_sectors
    ]
    polar_conf = float(
        np.clip(
            0.40 * float(np.mean(sector_fill_values))
            + 0.40 * float(np.mean(boundary_values))
            + 0.20 * float(np.clip(float(polar_model.get("signal_spread", 0.0)) / 0.40, 0.0, 1.0)),
            0.0,
            1.0,
        )
    )
    base_confidence = float(
        np.clip(
            0.30 * plane_conf + 0.24 * outer_conf + 0.16 * hub_conf + 0.16 * rim_conf + 0.14 * polar_conf,
            0.0,
            1.0,
        )
    )
    confidence = float(
        np.clip(
            base_confidence * (0.55 + 0.45 * float(selected.get("candidate_evidence", 0.0))),
            0.0,
            1.0,
        )
    )

    valid = True
    issues = []
    if plane_points < 24:
        valid = False
        issues.append(f"plane_points_{plane_points}")
    if len(spoke_sectors) <= 0:
        valid = False
        issues.append(f"spoke_count_{len(spoke_sectors)}")
    if not (0.18 <= hub_ratio <= 0.45):
        valid = False
        issues.append(f"hub_ratio_{hub_ratio:.2f}")
    if not (0.65 <= rim_ratio <= 0.92):
        valid = False
        issues.append(f"rim_ratio_{rim_ratio:.2f}")
    if not bool(selected.get("valid", False)):
        valid = False
        issues.extend([str(item) for item in selected.get("reasons", [])])

    gate_reason = "ok" if not issues else ",".join(issues)
    vec = [
        float(center_cam[0]),
        float(center_cam[1]),
        float(center_cam[2]),
        float(selected["junction_cam"][0]),
        float(selected["junction_cam"][1]),
        float(selected["junction_cam"][2]),
        float(normal_cam[0]),
        float(normal_cam[1]),
        float(normal_cam[2]),
        float(selected["orbit_radius_m"]),
        float(selected["slot_center_cam"][0]),
        float(selected["slot_center_cam"][1]),
        float(selected["slot_center_cam"][2]),
    ]

    out_meta = dict(meta)
    out_meta.update(
        {
            "encoding": "valve_geometry_v7",
            "geometry_valid": int(valid),
            "confidence": float(confidence),
            "gate_reason": gate_reason,
            "method": "image_polar_plane_contact_fit",
            "target_definition": "rim_inner_edge_x_spoke_side_plane_contact",
            "slot_center_definition": "motion_aligned_contact_min_retreat",
            "selected_side": str(selected.get("side", "")),
            "motion_direction": str(direction),
            "motion_side_policy": "boundary_ahead_in_requested_rotation",
            "motion_candidate_count": int(len(candidates)),
            "motion_valid_candidate_count": int(len(valid_candidates)),
            "center_image_u": float(center_u),
            "center_image_v": float(center_v),
            "outer_radius_image_px": float(outer_radius_px),
            "hub_radius_image_px": float(hub_radius_px),
            "hub_radius_image_raw_px": float(hub_radius_px_raw),
            "rim_inner_radius_image_px": float(rim_inner_radius_px),
            "rim_inner_radius_image_raw_px": float(rim_inner_radius_px_raw),
            "center_rect_u": 0.0,
            "center_rect_v": 0.0,
            "outer_radius_rect_px": 0.0,
            "hub_radius_rect_px": 0.0,
            "hub_radius_rect_raw_px": 0.0,
            "rim_inner_radius_rect_px": 0.0,
            "rim_inner_radius_rect_raw_px": 0.0,
            "hub_profile_drop": float(radial_profile.get("hub_drop", 0.0)),
            "hub_profile_threshold": float(radial_profile.get("hub_threshold", 0.0)),
            "rim_profile_rise": float(radial_profile.get("rim_rise", 0.0)),
            "junction_image_u": float(selected["junction_image_u"]),
            "junction_image_v": float(selected["junction_image_v"]),
            "slot_image_u": float(selected["slot_image_u"]),
            "slot_image_v": float(selected["slot_image_v"]),
            "junction_rect_u": float(selected["junction_rect_u"]),
            "junction_rect_v": float(selected["junction_rect_v"]),
            "slot_rect_u": float(selected["slot_rect_u"]),
            "slot_rect_v": float(selected["slot_rect_v"]),
            "orbit_radius_m": float(selected["orbit_radius_m"]),
            "junction_radius_m": float(selected["junction_radius_m"]),
            "rim_inner_radius_m": float(rim_inner_radius_m),
            "plane_scale_px_per_m": float(rim_inner_radius_px / max(float(rim_inner_radius_m), 1e-9)),
            "outer_circle_method": str(circle_meta.get("circle_method", "")),
            "outer_circle_inlier_ratio": float(circle_meta.get("circle_inlier_ratio", 0.0)),
            "outer_circle_residual_px": float(circle_meta.get("circle_residual_px", 0.0)),
            "rect_depth_point_count": 0,
            "rect_plane_inlier_count": 0,
            "rect_extent_x_m": 0.0,
            "rect_extent_y_m": 0.0,
            "slot_model": str(selected.get("slot_model", "")),
            "plane_points": int(plane_points),
            "spoke_count": int(len(spoke_sectors)),
            "polar_signal_threshold": float(polar_model.get("signal_threshold", 0.0)),
            "polar_signal_spread": float(polar_model.get("signal_spread", 0.0)),
            "polar_signal_mean": float(polar_model.get("signal_mean", 0.0)),
            "polar_conf": float(polar_conf),
            "selected_spoke_angle_deg": float(selected.get("spoke_angle_deg", 0.0)),
            "boundary_theta_deg": float(selected.get("boundary_theta_deg", 0.0)),
            "slot_theta_deg": float(selected.get("slot_theta_deg", 0.0)),
            "slot_theta_theoretical_deg": float(selected.get("slot_theta_theoretical_deg", 0.0)),
            "slot_theta_adjust_deg": float(selected.get("slot_theta_adjust_deg", 0.0)),
            "approach_delta_deg": float(selected.get("approach_delta_deg", 0.0)),
            "approach_within_gap": int(selected.get("approach_within_gap", 0)),
            "slot_radius_adjust_m": float(selected.get("slot_radius_adjust_m", 0.0)),
            "boundary_support": float(selected.get("boundary_support", 0.0)),
            "gap_span_deg": float(selected.get("gap_span_deg", 0.0)),
            "gap_required_deg": float(selected.get("gap_required_deg", 0.0)),
            "gap_support": float(selected.get("gap_support", 0.0)),
            "sector_fill": float(selected.get("sector_fill", 0.0)),
            "outer_fill": float(selected.get("outer_fill", 0.0)),
            "line_support": float(selected.get("line_support", 0.0)),
            "junction_support": float(selected.get("junction_support", 0.0)),
            "clearance_px": float(selected.get("clearance_px", 0.0)),
            "clearance_required_px": float(selected.get("clearance_required_px", 0.0)),
            "clearance_margin_px": float(selected.get("clearance_margin_px", 0.0)),
            "clearance_margin_m": float(selected.get("clearance_margin_m", 0.0)),
            "selection_clearance_margin_px": float(selected.get("selection_clearance_margin_px", 0.0)),
            "selection_clearance_margin_m": float(selected.get("selection_clearance_margin_m", 0.0)),
            "slot_guard_clearance_px": float(selected.get("slot_guard_clearance_px", 0.0)),
            "slot_guard_clearance_m": float(selected.get("slot_guard_clearance_m", 0.0)),
            "overlap_ratio": float(selected.get("overlap_ratio", 0.0)),
            "sweep_hits": int(selected.get("sweep_hits", 0)),
            "slot_retreat_distance_m": float(selected.get("retreat_distance_m", 0.0)),
            "slot_contact_balance_m": float(selected.get("contact_balance_m", 0.0)),
            "slot_spoke_clearance_m": float(selected.get("spoke_clearance_m", 0.0)),
            "slot_rim_clearance_m": float(selected.get("rim_clearance_m", 0.0)),
            "slot_search_remaining_gap_deg": float(selected.get("slot_search_remaining_gap_deg", 0.0)),
            "slot_search_trial_index": int(selected.get("slot_search_trial_index", 0)),
            "candidate_evidence": float(selected.get("candidate_evidence", 0.0)),
            "sam_score": float(meta.get("sam_score", 0.0)),
        }
    )
    return vec, out_meta


def build_invalid_geometry_meta(meta, reason):
    out_meta = dict(meta)
    out_meta.update(
        {
            "encoding": "valve_geometry_v7",
            "geometry_valid": 0,
            "confidence": 0.0,
            "gate_reason": str(reason),
            "method": "image_polar_plane_contact_fit",
            "target_definition": "rim_inner_edge_x_spoke_side_plane_contact",
            "slot_center_definition": "direct_circle_line_contact_on_plane",
        }
    )
    return out_meta


def main():
    node = Node()
    depth_frame = None
    depth_meta = {}
    require_matched_frame = str(os.getenv("VALVE_GEOMETRY_REQUIRE_MATCHED_FRAME", "1")).strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }

    print("[box-to-pose] started")

    for event in node:
        if event["type"] != "INPUT":
            continue

        if event["id"] == "depth":
            meta = event.get("metadata", {})
            width = int(meta.get("width", 640))
            height = int(meta.get("height", 480))
            arr = event["value"].to_numpy(zero_copy_only=False).astype(np.float32).ravel()
            if arr.size == width * height:
                depth_frame = arr.reshape((height, width))
                depth_meta = meta
            continue

        if event["id"] != "wheel_mask":
            continue

        latest_mask, latest_mask_meta = decode_mask(event)
        if latest_mask is None or depth_frame is None:
            continue

        mask_frame_id = _frame_id(latest_mask_meta)
        mask_frame_seq = _frame_seq(latest_mask_meta)
        sam_depth_frame_id = _frame_id(latest_mask_meta, key="depth_frame_id")
        sam_depth_frame_seq = _frame_seq(latest_mask_meta, key="depth_frame_seq")
        geom_depth_frame_id = _frame_id(depth_meta)
        geom_depth_frame_seq = _frame_seq(depth_meta)
        if mask_frame_id and geom_depth_frame_id and mask_frame_id != geom_depth_frame_id:
            print(
                "[box-to-pose] warning: mask/depth frame mismatch "
                f"mask={mask_frame_id} depth={geom_depth_frame_id} delta={_seq_delta(mask_frame_seq, geom_depth_frame_seq)}"
            )
        if sam_depth_frame_id and geom_depth_frame_id and sam_depth_frame_id != geom_depth_frame_id:
            print(
                "[box-to-pose] warning: sam-depth/geometry-depth mismatch "
                f"sam_depth={sam_depth_frame_id} geom_depth={geom_depth_frame_id} "
                f"delta={_seq_delta(sam_depth_frame_seq, geom_depth_frame_seq)}"
            )
        mismatch_mask_depth = bool(mask_frame_id) and bool(geom_depth_frame_id) and mask_frame_id != geom_depth_frame_id
        mismatch_sam_depth = bool(sam_depth_frame_id) and bool(geom_depth_frame_id) and sam_depth_frame_id != geom_depth_frame_id

        meta = dict(latest_mask_meta)
        for key, value in depth_meta.items():
            if key in {"camera_frame_id", "camera_frame_seq", "capture_unix_ns", "capture_monotonic_ns"}:
                continue
            meta[str(key)] = value
        meta.update(
            {
                "geometry_depth_frame_id": geom_depth_frame_id,
                "geometry_depth_frame_seq": int(geom_depth_frame_seq),
                "geometry_mask_depth_match": int(bool(mask_frame_id) and mask_frame_id == geom_depth_frame_id),
                "geometry_sam_depth_match": int(bool(sam_depth_frame_id) and sam_depth_frame_id == geom_depth_frame_id),
                "geometry_mask_depth_seq_delta": int(_seq_delta(mask_frame_seq, geom_depth_frame_seq)),
                "geometry_sam_depth_seq_delta": int(_seq_delta(sam_depth_frame_seq, geom_depth_frame_seq)),
            }
        )
        if require_matched_frame and (mismatch_mask_depth or mismatch_sam_depth):
            mismatch_reason = (
                "frame_mismatch:"
                f"mask_depth={int(mismatch_mask_depth)};"
                f"sam_depth={int(mismatch_sam_depth)};"
                f"mask_frame={mask_frame_id or 'none'};"
                f"sam_depth_frame={sam_depth_frame_id or 'none'};"
                f"geom_depth_frame={geom_depth_frame_id or 'none'}"
            )
            print(f"[box-to-pose] geometry rejected: {mismatch_reason}")
            invalid_meta = build_invalid_geometry_meta(meta, mismatch_reason)
            maybe_save_geometry_capture([0.0] * 13, invalid_meta)
            node.send_output(
                "valve_geometry",
                pa.array([0.0] * 13, type=pa.float32()),
                metadata=invalid_meta,
            )
            continue
        try:
            vec, out_meta = build_geometry(latest_mask, depth_frame, meta)
        except Exception as exc:
            print(f"[box-to-pose] geometry failed: {exc}")
            invalid_meta = build_invalid_geometry_meta(meta, f"build_failed:{exc}")
            maybe_save_geometry_capture([0.0] * 13, invalid_meta)
            node.send_output(
                "valve_geometry",
                pa.array([0.0] * 13, type=pa.float32()),
                metadata=invalid_meta,
            )
            continue

        maybe_save_geometry_capture(vec, out_meta)
        node.send_output("valve_geometry", pa.array(vec, type=pa.float32()), metadata=out_meta)
        log_label = "valve_geometry" if int(out_meta.get("geometry_valid", 0)) == 1 else "geometry_candidate_rejected"
        print(
            f"[box-to-pose] {log_label} "
            f"center=({vec[0]:.3f},{vec[1]:.3f},{vec[2]:.3f}) "
            f"junction=({vec[3]:.3f},{vec[4]:.3f},{vec[5]:.3f}) "
            f"slot=({vec[10]:.3f},{vec[11]:.3f},{vec[12]:.3f}) "
            f"outer_circle={out_meta.get('outer_circle_method', '')} "
            f"outer_img_r={out_meta.get('outer_radius_image_px', 0):.0f}px "
            f"rim_rect_r={out_meta.get('rim_inner_radius_rect_px', 0):.0f}px "
            f"side={out_meta.get('selected_side', '')} "
            f"orbit_r={out_meta.get('orbit_radius_m', 0.0):.4f}m "
            f"valid={int(out_meta.get('geometry_valid', 0))} "
            f"conf={float(out_meta.get('confidence', 0.0)):.2f} "
            f"reason={out_meta.get('gate_reason', 'ok')} "
            f"mask_frame={mask_frame_id or 'none'} geom_depth={geom_depth_frame_id or 'none'}"
        )


if __name__ == "__main__":
    main()
