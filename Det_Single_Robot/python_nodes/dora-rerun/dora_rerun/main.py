import math
import time

import numpy as np
import rerun as rr
from dora import Node

try:
    import cv2
except Exception:
    cv2 = None


VISION_OVERLAY_PATHS = (
    "vision/bbox",
    "vision/mask",
    "vision/geometry",
    "vision/keypoints",
)


def metadata_task_id(meta):
    return str(meta.get("task_id", "")).strip()


def should_skip_overlay(meta, active_task_id):
    event_task_id = metadata_task_id(meta)
    if not active_task_id or not event_task_id:
        return False
    return event_task_id != active_task_id


def clear_vision_overlays():
    for path in VISION_OVERLAY_PATHS:
        rr.log(path, rr.Clear(recursive=True))


def decode_image_rgb(event):
    meta = event.get("metadata", {})
    width = int(meta.get("width", 0))
    height = int(meta.get("height", 0))
    if width <= 0 or height <= 0:
        return None
    raw = event["value"].to_numpy(zero_copy_only=False)
    arr = np.array(raw, dtype=np.uint8).ravel()
    if arr.size != width * height * 3:
        return None
    img = arr.reshape((height, width, 3))
    encoding = str(meta.get("encoding", "bgr8")).lower()
    if encoding == "bgr8":
        return np.ascontiguousarray(img[:, :, ::-1])
    if encoding == "rgb8":
        return np.ascontiguousarray(img)
    return None


def decode_mask(event):
    meta = event.get("metadata", {})
    width = int(meta.get("width", 0))
    height = int(meta.get("height", 0))
    if width <= 0 or height <= 0:
        return None
    raw = event["value"].to_numpy(zero_copy_only=False)
    arr = np.array(raw, dtype=np.uint8).ravel()
    if arr.size != width * height:
        return None
    return arr.reshape((height, width))


def decode_boxes(event):
    vals = event["value"].to_numpy(zero_copy_only=False)
    arr = np.array(vals, dtype=np.float32).ravel()
    if arr.size < 4:
        return None
    n = arr.size // 4
    return arr[: n * 4].reshape((n, 4))


def decode_geometry_vec(event):
    vals = event["value"].to_numpy(zero_copy_only=False)
    arr = np.array(vals, dtype=np.float32).ravel()
    if arr.size < 13:
        return None
    return arr[:13].astype(np.float64)


def project_cam_point(point_xyz, fx, fy, cx, cy):
    if point_xyz is None or len(point_xyz) < 3:
        return None
    x, y, z = [float(v) for v in point_xyz[:3]]
    if z <= 1e-9:
        return None
    return [float(fx) * x / z + float(cx), float(fy) * y / z + float(cy)]

def circle_points(center_xy, radius_px, num_points=96):
    if center_xy is None or radius_px is None or float(radius_px) <= 0.0:
        return None
    cx, cy = float(center_xy[0]), float(center_xy[1])
    pts = []
    steps = max(16, int(num_points))
    for idx in range(steps + 1):
        theta = 2.0 * math.pi * float(idx) / float(steps)
        pts.append([cx + float(radius_px) * math.cos(theta), cy - float(radius_px) * math.sin(theta)])
    return pts


def bbox_to_strip_xyxy(box):
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2], [x1, y1]]


def mask_contours(mask_u8):
    if cv2 is None or mask_u8 is None:
        return []
    contours, _ = cv2.findContours(np.array(mask_u8 > 0, dtype=np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    strips = []
    for contour in contours:
        if contour.shape[0] < 12:
            continue
        strips.append(contour[:, 0, :].astype(np.float64).tolist())
    return strips


def build_geometry_overlay(meta, vec=None):
    fx = float(meta.get("focal", [0.0, 0.0])[0]) if meta.get("focal", None) is not None else 0.0
    fy = float(meta.get("focal", [0.0, 0.0])[1]) if meta.get("focal", None) is not None else 0.0
    cx = float(meta.get("resolution", [0.0, 0.0])[0]) if meta.get("resolution", None) is not None else 0.0
    cy = float(meta.get("resolution", [0.0, 0.0])[1]) if meta.get("resolution", None) is not None else 0.0

    center = None
    junction = None
    slot = None
    if vec is not None:
        center = project_cam_point(vec[0:3], fx, fy, cx, cy)
        junction = project_cam_point(vec[3:6], fx, fy, cx, cy)
        slot = project_cam_point(vec[10:13], fx, fy, cx, cy)
    if center is None and None not in [meta.get("center_image_u", None), meta.get("center_image_v", None)]:
        center = [float(meta["center_image_u"]), float(meta["center_image_v"])]
    if junction is None and None not in [meta.get("junction_image_u", None), meta.get("junction_image_v", None)]:
        junction = [float(meta["junction_image_u"]), float(meta["junction_image_v"])]
    if slot is None and None not in [meta.get("slot_image_u", None), meta.get("slot_image_v", None)]:
        slot = [float(meta["slot_image_u"]), float(meta["slot_image_v"])]

    outer_radius_px = meta.get("outer_radius_image_px", None)
    geometry_valid = str(meta.get("geometry_valid", "0")).strip() in {"1", "true", "True"}
    confidence = float(meta.get("confidence", 0.0))
    if center is None:
        return None

    outer_ring = circle_points(center, float(outer_radius_px)) if outer_radius_px is not None else None

    return {
        "center": center,
        "junction": junction,
        "slot": slot,
        "outer_ring": outer_ring,
        "confidence": confidence,
        "geometry_valid": geometry_valid,
    }


def log_boxes_overlay(boxes):
    if boxes is None or len(boxes) == 0:
        return
    strips = [bbox_to_strip_xyxy(box) for box in boxes.tolist()]
    rr.log(
        "vision/bbox",
        rr.LineStrips2D(
            strips=strips,
            colors=[[0, 255, 0]] * len(strips),
        ),
    )


def log_mask_overlay(mask_u8):
    strips = mask_contours(mask_u8)
    if not strips:
        return
    rr.log(
        "vision/mask",
        rr.LineStrips2D(
            strips=strips,
            colors=[[255, 255, 255]] * len(strips),
        ),
    )


def log_geometry_overlay(geometry):
    if geometry is None:
        return

    strips = []
    strip_colors = []
    if geometry["outer_ring"] is not None:
        strips.append(geometry["outer_ring"])
        strip_colors.append([90, 200, 255])
    if geometry["junction"] is not None and geometry["slot"] is not None:
        strips.append([geometry["junction"], geometry["slot"]])
        strip_colors.append([0, 255, 120])
    if strips:
        rr.log(
            "vision/geometry",
            rr.LineStrips2D(
                strips=strips,
                colors=strip_colors,
            ),
        )

    point_positions = [geometry["center"]]
    point_colors = [[255, 255, 0]]
    point_radii = [5.0]
    labels = ["center"]
    if geometry["junction"] is not None:
        point_positions.append(geometry["junction"])
        point_colors.append([[255, 90, 90]][0])
        point_radii.append(5.0)
        labels.append("junction")
    if geometry["slot"] is not None:
        point_positions.append(geometry["slot"])
        point_colors.append([[0, 255, 120]][0])
        point_radii.append(6.5)
        labels.append("slot")
    rr.log(
        "vision/keypoints",
        rr.Points2D(
            positions=point_positions,
            colors=point_colors,
            radii=point_radii,
            labels=labels,
        ),
    )


def main():
    node = Node()
    rr.init("det-single-robot-rerun", spawn=True)

    active_task_id = ""

    print("[dora-rerun] started")

    for event in node:
        if event["type"] != "INPUT":
            continue

        if event["id"] == "camera_image":
            meta = dict(event.get("metadata", {}))
            image = decode_image_rgb(event)
            if image is not None:
                rr.set_time("time", timestamp=time.time())
                rr.log("vision/camera", rr.Image(image, color_model="RGB"))
                image_task_id = metadata_task_id(meta)
                if image_task_id and image_task_id != active_task_id:
                    clear_vision_overlays()
                    active_task_id = image_task_id
                    print(
                        "[dora-rerun] cleared stale overlays for new camera task "
                        f"task_id={active_task_id} valve_id={meta.get('valve_id', '')}"
                    )
            continue

        if event["id"] == "boxes2d":
            meta = dict(event.get("metadata", {}))
            boxes = decode_boxes(event)
            if boxes is not None:
                if should_skip_overlay(meta, active_task_id):
                    print(f"[dora-rerun] skip stale boxes2d: task_id={metadata_task_id(meta)} active={active_task_id}")
                    continue
                rr.set_time("time", timestamp=time.time())
                log_boxes_overlay(boxes)
            continue

        if event["id"] == "wheel_mask":
            meta = dict(event.get("metadata", {}))
            mask = decode_mask(event)
            if mask is not None:
                if should_skip_overlay(meta, active_task_id):
                    print(f"[dora-rerun] skip stale wheel_mask: task_id={metadata_task_id(meta)} active={active_task_id}")
                    continue
                rr.set_time("time", timestamp=time.time())
                log_mask_overlay(mask)
            continue

        if event["id"] == "valve_geometry":
            geometry_meta = dict(event.get("metadata", {}))
            geometry_vec = decode_geometry_vec(event)
            if should_skip_overlay(geometry_meta, active_task_id):
                print(f"[dora-rerun] skip stale valve_geometry: task_id={metadata_task_id(geometry_meta)} active={active_task_id}")
                continue
            rr.set_time("time", timestamp=time.time())
            log_geometry_overlay(build_geometry_overlay(geometry_meta, geometry_vec))


if __name__ == "__main__":
    main()
