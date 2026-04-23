#!/usr/bin/env python3
"""Offline validation for explicit valve-slot geometry on synthetic RGBD scenes.

This script does not touch the online Dora pipeline. It builds a controllable
synthetic handwheel RGBD scene, runs an explicit-geometry solver on a rectified
valve plane, and checks whether the recovered insertion point is both precise
and collision-safe.

The goal is to validate the proposed geometry chain before refactoring the
production nodes.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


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


def rotation_matrix_xyz(rx_rad, ry_rad, rz_rad):
    sx, cx = math.sin(rx_rad), math.cos(rx_rad)
    sy, cy = math.sin(ry_rad), math.cos(ry_rad)
    sz, cz = math.sin(rz_rad), math.cos(rz_rad)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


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


def robust_fit_circle(points_xy, radius_hint=None):
    pts = np.array(points_xy, dtype=np.float64).reshape((-1, 2))
    if pts.shape[0] < 12:
        return None
    if pts.shape[0] > 900:
        sample_idx = np.linspace(0, pts.shape[0] - 1, num=900, dtype=np.int32)
        pts = pts[sample_idx]
    if radius_hint is None:
        center = np.mean(pts, axis=0)
        radius_hint = float(np.median(np.linalg.norm(pts - center, axis=1)))
    radius_hint = max(8.0, float(radius_hint))
    residual_threshold = max(2.5, radius_hint * 0.02)
    min_radius = radius_hint * 0.45
    max_radius = radius_hint * 1.55
    min_inliers = max(48, int(round(pts.shape[0] * 0.25)))
    rng = np.random.default_rng(0)
    best = None
    for _ in range(360):
        ids = rng.choice(pts.shape[0], size=3, replace=False)
        circle = fit_circle_from_three_points(pts[ids[0]], pts[ids[1]], pts[ids[2]])
        if circle is None:
            continue
        cx, cy, radius = circle
        if radius < min_radius or radius > max_radius:
            continue
        residuals = np.abs(np.linalg.norm(pts - np.array([cx, cy]), axis=1) - radius)
        inliers = residuals <= residual_threshold
        count = int(np.count_nonzero(inliers))
        if count < min_inliers:
            continue
        score = (count, -float(np.median(residuals[inliers])))
        if best is None or score > best["score"]:
            best = {"circle": (cx, cy, radius), "inliers": inliers, "score": score}
    if best is None:
        return fit_circle_least_squares(pts)
    refined = fit_circle_least_squares(pts[best["inliers"]])
    if refined is not None:
        return refined
    return best["circle"]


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
        threshold = max(0.0015, float(mad) * 2.8)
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


def ray_plane_intersections(xs, ys, plane_point, normal, camera):
    rays = np.stack(
        [
            (xs.astype(np.float64) - float(camera.cx)) / float(camera.fx),
            (ys.astype(np.float64) - float(camera.cy)) / float(camera.fy),
            np.ones_like(xs, dtype=np.float64),
        ],
        axis=1,
    )
    denom = rays @ normal
    valid = np.abs(denom) > 1e-8
    scale = np.zeros_like(denom, dtype=np.float64)
    scale[valid] = float(np.dot(normal, plane_point)) / denom[valid]
    valid &= scale > 0.0
    points = rays * scale[:, None]
    return points, valid


def pixels_to_cam(xs, ys, depth_values, camera):
    z = depth_values.astype(np.float64)
    x = (xs.astype(np.float64) - float(camera.cx)) * z / float(camera.fx)
    y = (ys.astype(np.float64) - float(camera.cy)) * z / float(camera.fy)
    return np.stack([x, y, z], axis=1)


def cam_to_pixel(points_xyz, camera):
    pts = np.array(points_xyz, dtype=np.float64).reshape((-1, 3))
    z = pts[:, 2]
    valid = z > 1e-9
    uv = np.zeros((pts.shape[0], 2), dtype=np.float64)
    uv[:, 0] = pts[:, 0] * float(camera.fx) / np.maximum(z, 1e-9) + float(camera.cx)
    uv[:, 1] = pts[:, 1] * float(camera.fy) / np.maximum(z, 1e-9) + float(camera.cy)
    return uv, valid


def sample_mask_disk_occupancy(mask_u8, center_u, center_v, radius_px):
    h, w = mask_u8.shape[:2]
    radius_px = max(1.0, float(radius_px))
    x1 = max(0, int(math.floor(float(center_u) - radius_px)))
    x2 = min(w - 1, int(math.ceil(float(center_u) + radius_px)))
    y1 = max(0, int(math.floor(float(center_v) - radius_px)))
    y2 = min(h - 1, int(math.ceil(float(center_v) + radius_px)))
    if x2 < x1 or y2 < y1:
        return 1.0
    yy, xx = np.mgrid[y1 : y2 + 1, x1 : x2 + 1]
    disk = ((xx - float(center_u)) ** 2 + (yy - float(center_v)) ** 2) <= (radius_px ** 2)
    if not np.any(disk):
        return 1.0
    roi = np.array(mask_u8[y1 : y2 + 1, x1 : x2 + 1] > 0, dtype=np.uint8)
    return float(np.mean(roi[disk]))


def circular_smooth(signal, kernel_size=9):
    arr = np.array(signal, dtype=np.float64).ravel()
    if arr.size == 0:
        return arr
    kernel_size = max(3, int(kernel_size))
    if kernel_size % 2 == 0:
        kernel_size += 1
    pad = kernel_size // 2
    kernel = np.ones((kernel_size,), dtype=np.float64) / float(kernel_size)
    padded = np.concatenate([arr[-pad:], arr, arr[:pad]])
    return np.convolve(padded, kernel, mode="valid")


@dataclass
class CameraModel:
    width: int = 1280
    height: int = 720
    fx: float = 980.0
    fy: float = 980.0
    cx: float = 640.0
    cy: float = 360.0


@dataclass
class WheelModel:
    outer_radius_m: float = 0.175
    rim_inner_radius_m: float = 0.142
    inner_radius_m: float = 0.052
    spoke_half_width_m: float = 0.018
    tool_radius_m: float = 0.010
    slot_clearance_m: float = 0.001
    spoke_angles_deg: tuple[float, float, float] = (90.0, 210.0, 330.0)
    plane_extent_margin_m: float = 0.050
    plane_ppm: int = 2200
    thickness_m: float = 0.008


@dataclass
class SyntheticCase:
    name: str
    direction: str = "ccw"
    rx_deg: float = -22.0
    ry_deg: float = 12.0
    rz_deg: float = 14.0
    center_cam_xyz: tuple[float, float, float] = (0.02, 0.04, 0.86)
    depth_noise_std_m: float = 0.0008
    depth_dropout_legal_slots: bool = False
    mask_dropout_legal_edges: bool = False
    front_occluder_legal_slots: bool = False
    expected: str = "success"
    notes: str = ""


@dataclass
class GroundTruthCandidate:
    label: str
    side: str
    spoke_angle_deg: float
    junction_plane_xy: np.ndarray
    slot_plane_xy: np.ndarray


@dataclass
class RenderedCase:
    color_bgr: np.ndarray
    depth_m: np.ndarray
    prior_mask_u8: np.ndarray
    plane_point_cam: np.ndarray
    plane_normal_cam: np.ndarray
    plane_basis_x_cam: np.ndarray
    plane_basis_y_cam: np.ndarray
    gt_candidates: list[GroundTruthCandidate]
    gt_legal_candidates: list[GroundTruthCandidate]


def plane_to_image_indices(xy, extent_m, ppm):
    x = np.array(xy[..., 0], dtype=np.float64)
    y = np.array(xy[..., 1], dtype=np.float64)
    u = np.rint((x + float(extent_m)) * float(ppm)).astype(np.int32)
    v = np.rint((float(extent_m) - y) * float(ppm)).astype(np.int32)
    return u, v


def build_plane_template(model: WheelModel):
    extent_m = float(model.outer_radius_m + model.plane_extent_margin_m)
    size = int(round(2.0 * extent_m * float(model.plane_ppm))) + 1
    xs = np.linspace(-extent_m, extent_m, num=size, dtype=np.float64)
    ys = np.linspace(extent_m, -extent_m, num=size, dtype=np.float64)
    xx, yy = np.meshgrid(xs, ys)
    rr = np.hypot(xx, yy)
    metal = (rr >= float(model.rim_inner_radius_m)) & (rr <= float(model.outer_radius_m))
    for angle_deg in model.spoke_angles_deg:
        theta = math.radians(float(angle_deg))
        e_r = np.array([math.cos(theta), math.sin(theta)], dtype=np.float64)
        e_t = np.array([-math.sin(theta), math.cos(theta)], dtype=np.float64)
        s = xx * e_r[0] + yy * e_r[1]
        t = xx * e_t[0] + yy * e_t[1]
        spoke = (
            (s >= 0.0)
            & (np.abs(t) <= float(model.spoke_half_width_m))
            & (rr >= float(model.inner_radius_m))
            & (rr <= float(model.rim_inner_radius_m))
        )
        metal |= spoke
    plane_mask = np.where(metal, 255, 0).astype(np.uint8)
    plane_color = np.full((size, size, 3), 242, dtype=np.uint8)
    plane_color[plane_mask > 0] = np.array([210, 110, 40], dtype=np.uint8)
    hole = rr < float(model.inner_radius_m)
    plane_color[hole] = np.array([235, 235, 235], dtype=np.uint8)
    gt_candidates = []
    clearance = float(model.tool_radius_m + model.slot_clearance_m)
    for spoke_idx, angle_deg in enumerate(model.spoke_angles_deg, start=1):
        theta = math.radians(float(angle_deg))
        e_r = np.array([math.cos(theta), math.sin(theta)], dtype=np.float64)
        e_t = np.array([-math.sin(theta), math.cos(theta)], dtype=np.float64)
        for side, t_side, side_sign in [
            ("cw_side", -float(model.spoke_half_width_m), -1.0),
            ("ccw_side", float(model.spoke_half_width_m), 1.0),
        ]:
            target_boundary_m = float(model.rim_inner_radius_m)
            s_j = math.sqrt(max(target_boundary_m ** 2 - t_side ** 2, 0.0))
            junction = s_j * e_r + t_side * e_t
            t_center = t_side + side_sign * clearance
            target_radius = target_boundary_m - clearance
            s_center = math.sqrt(max(target_radius ** 2 - t_center ** 2, 0.0))
            slot_center = s_center * e_r + t_center * e_t
            gt_candidates.append(
                GroundTruthCandidate(
                    label=f"spoke{spoke_idx}_{'cw' if side == 'cw_side' else 'ccw'}",
                    side=side,
                    spoke_angle_deg=float(angle_deg),
                    junction_plane_xy=junction.astype(np.float64),
                    slot_plane_xy=slot_center.astype(np.float64),
                )
            )
    return plane_color, plane_mask, extent_m, gt_candidates


def legal_side_for_direction(direction: str):
    return "cw_side" if str(direction).lower() == "ccw" else "ccw_side"


def apply_depth_holes(depth_m, mask_u8, plane_xy_m, gt_candidates, case: SyntheticCase):
    if not case.depth_dropout_legal_slots:
        return
    target_side = legal_side_for_direction(case.direction)
    rr = np.full(depth_m.shape, np.inf, dtype=np.float64)
    for item in gt_candidates:
        if item.side != target_side:
            continue
        dx = plane_xy_m[..., 0] - float(item.slot_plane_xy[0])
        dy = plane_xy_m[..., 1] - float(item.slot_plane_xy[1])
        rr = np.minimum(rr, np.hypot(dx, dy))
    hole_mask = (rr <= 0.022) & (mask_u8 > 0)
    depth_m[hole_mask] = 0.0


def apply_mask_dropout(prior_mask_u8, plane_xy_m, gt_candidates, case: SyntheticCase, model: WheelModel):
    if not case.mask_dropout_legal_edges:
        return
    target_side = legal_side_for_direction(case.direction)
    for item in gt_candidates:
        if item.side != target_side:
            continue
        theta = math.radians(float(item.spoke_angle_deg))
        e_r = np.array([math.cos(theta), math.sin(theta)], dtype=np.float64)
        e_t = np.array([-math.sin(theta), math.cos(theta)], dtype=np.float64)
        t_side = -float(model.spoke_half_width_m) if item.side == "cw_side" else float(model.spoke_half_width_m)
        s = plane_xy_m[..., 0] * e_r[0] + plane_xy_m[..., 1] * e_r[1]
        t = plane_xy_m[..., 0] * e_t[0] + plane_xy_m[..., 1] * e_t[1]
        strip = (
            (s >= max(0.0, float(model.rim_inner_radius_m) - 0.072))
            & (s <= float(model.rim_inner_radius_m) + 0.004)
            & (np.abs(t - t_side) <= 0.010)
        )
        prior_mask_u8[strip] = 0


def render_occluders(
    color_bgr,
    depth_m,
    plane_xy_m,
    plane_valid_mask,
    plane_point_cam,
    plane_basis_x_cam,
    plane_basis_y_cam,
    plane_normal_cam,
    gt_candidates,
    case: SyntheticCase,
):
    if not case.front_occluder_legal_slots:
        return
    target_side = legal_side_for_direction(case.direction)
    rr = np.full(depth_m.shape, np.inf, dtype=np.float64)
    for item in gt_candidates:
        if item.side != target_side:
            continue
        dx = plane_xy_m[..., 0] - float(item.slot_plane_xy[0])
        dy = plane_xy_m[..., 1] - float(item.slot_plane_xy[1])
        rr = np.minimum(rr, np.hypot(dx, dy))
    occ_mask = (rr <= 0.015) & plane_valid_mask
    if not np.any(occ_mask):
        return
    occ_xy = plane_xy_m[occ_mask].astype(np.float64)
    occ_points = (
        np.array(plane_point_cam, dtype=np.float64)[None, :]
        + occ_xy[:, 0:1] * np.array(plane_basis_x_cam, dtype=np.float64)[None, :]
        + occ_xy[:, 1:2] * np.array(plane_basis_y_cam, dtype=np.float64)[None, :]
        - 0.028 * np.array(plane_normal_cam, dtype=np.float64)[None, :]
    )
    depth_m[occ_mask] = occ_points[:, 2].astype(np.float32)
    color_bgr[occ_mask] = np.array([40, 40, 210], dtype=np.uint8)


def render_synthetic_case(case: SyntheticCase, camera: CameraModel, model: WheelModel):
    plane_color, plane_mask, extent_m, gt_candidates = build_plane_template(model)
    target_side = legal_side_for_direction(case.direction)
    gt_legal = [item for item in gt_candidates if item.side == target_side]

    rx_rad = math.radians(float(case.rx_deg))
    ry_rad = math.radians(float(case.ry_deg))
    rz_rad = math.radians(float(case.rz_deg))
    rot = rotation_matrix_xyz(rx_rad, ry_rad, rz_rad)
    basis_x = normalize(rot[:, 0])
    basis_y = normalize(rot[:, 1])
    normal = normalize(np.cross(basis_x, basis_y))
    plane_point = np.array(case.center_cam_xyz, dtype=np.float64)

    color_bgr = np.full((camera.height, camera.width, 3), 238, dtype=np.uint8)
    depth_m = np.zeros((camera.height, camera.width), dtype=np.float32)
    prior_mask_u8 = np.zeros((camera.height, camera.width), dtype=np.uint8)
    plane_xy = np.zeros((camera.height, camera.width, 2), dtype=np.float32)
    plane_valid = np.zeros((camera.height, camera.width), dtype=bool)

    corners_xy = np.array(
        [
            [-extent_m, -extent_m],
            [extent_m, -extent_m],
            [extent_m, extent_m],
            [-extent_m, extent_m],
        ],
        dtype=np.float64,
    )
    corners_cam = plane_point[None, :] + corners_xy[:, :1] * basis_x[None, :] + corners_xy[:, 1:] * basis_y[None, :]
    corners_uv, _ = cam_to_pixel(corners_cam, camera)
    x1 = max(0, int(math.floor(np.min(corners_uv[:, 0])) - 2))
    x2 = min(camera.width - 1, int(math.ceil(np.max(corners_uv[:, 0])) + 2))
    y1 = max(0, int(math.floor(np.min(corners_uv[:, 1])) - 2))
    y2 = min(camera.height - 1, int(math.ceil(np.max(corners_uv[:, 1])) + 2))

    yy, xx = np.mgrid[y1 : y2 + 1, x1 : x2 + 1]
    points_cam, valid = ray_plane_intersections(xx.reshape((-1,)), yy.reshape((-1,)), plane_point, normal, camera)
    rel = points_cam - plane_point[None, :]
    local_x = rel @ basis_x
    local_y = rel @ basis_y
    inside = (
        valid
        & (local_x >= -extent_m)
        & (local_x <= extent_m)
        & (local_y >= -extent_m)
        & (local_y <= extent_m)
    )
    plane_u, plane_v = plane_to_image_indices(np.stack([local_x, local_y], axis=1), extent_m, model.plane_ppm)
    inside &= (
        (plane_u >= 0)
        & (plane_u < plane_mask.shape[1])
        & (plane_v >= 0)
        & (plane_v < plane_mask.shape[0])
    )
    color_roi = color_bgr[y1 : y2 + 1, x1 : x2 + 1]
    depth_roi = depth_m[y1 : y2 + 1, x1 : x2 + 1]
    mask_roi = prior_mask_u8[y1 : y2 + 1, x1 : x2 + 1]
    plane_xy_roi = plane_xy[y1 : y2 + 1, x1 : x2 + 1]
    occupied = inside.copy()
    occupied[inside] &= plane_mask[plane_v[inside], plane_u[inside]] > 0
    occupied_2d = occupied.reshape(yy.shape)
    inside_2d = inside.reshape(yy.shape)
    occ_rows, occ_cols = np.nonzero(occupied_2d)
    in_rows, in_cols = np.nonzero(inside_2d)
    if occ_rows.size > 0:
        occ_flat = np.flatnonzero(occupied)
        color_roi[occ_rows, occ_cols] = plane_color[plane_v[occ_flat], plane_u[occ_flat]]
        depth_roi[occ_rows, occ_cols] = points_cam[occ_flat, 2].astype(np.float32)
        mask_roi[occ_rows, occ_cols] = 255
    if in_rows.size > 0:
        in_flat = np.flatnonzero(inside)
        plane_xy_roi[in_rows, in_cols, 0] = local_x[in_flat].astype(np.float32)
        plane_xy_roi[in_rows, in_cols, 1] = local_y[in_flat].astype(np.float32)
        plane_valid[y1 : y2 + 1, x1 : x2 + 1][in_rows, in_cols] = True

    apply_depth_holes(depth_m, prior_mask_u8, plane_xy, gt_candidates, case)
    render_occluders(
        color_bgr,
        depth_m,
        plane_xy,
        plane_valid,
        plane_point,
        basis_x,
        basis_y,
        normal,
        gt_candidates,
        case,
    )
    apply_mask_dropout(prior_mask_u8, plane_xy, gt_candidates, case, model)

    rng = np.random.default_rng(abs(hash(case.name)) % (2 ** 32))
    if float(case.depth_noise_std_m) > 0.0:
        valid_depth = depth_m > 0.0
        depth_m[valid_depth] += rng.normal(0.0, float(case.depth_noise_std_m), int(np.count_nonzero(valid_depth))).astype(
            np.float32
        )
        depth_m[depth_m < 0.0] = 0.0

    return RenderedCase(
        color_bgr=color_bgr,
        depth_m=depth_m,
        prior_mask_u8=prior_mask_u8,
        plane_point_cam=plane_point,
        plane_normal_cam=normal,
        plane_basis_x_cam=basis_x,
        plane_basis_y_cam=basis_y,
        gt_candidates=gt_candidates,
        gt_legal_candidates=gt_legal,
    )


def fit_plane_from_mask_depth(depth_m, mask_u8, camera: CameraModel):
    ys, xs = np.nonzero((mask_u8 > 0) & (depth_m > 0.0))
    if xs.size < 128:
        raise RuntimeError(f"insufficient plane samples: {xs.size}")
    stride = max(1, xs.size // 6000)
    xs = xs[::stride]
    ys = ys[::stride]
    depth_vals = depth_m[ys, xs].astype(np.float64)
    points = pixels_to_cam(xs, ys, depth_vals, camera)
    return robust_fit_plane(points)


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


def build_rectified_mask(mask_u8, plane_point, normal, camera: CameraModel, scale_px_per_m=2400.0):
    ys, xs = np.nonzero(mask_u8 > 0)
    if xs.size < 128:
        raise RuntimeError("insufficient prior-mask pixels")
    points_cam, valid = ray_plane_intersections(xs, ys, plane_point, normal, camera)
    xs = xs[valid]
    ys = ys[valid]
    points_cam = points_cam[valid]
    axis_seed = project_to_plane(np.array([1.0, 0.0, 0.0], dtype=np.float64), normal)
    basis_x = normalize(axis_seed)
    if basis_x is None:
        basis_x = normalize(project_to_plane(np.array([0.0, 1.0, 0.0], dtype=np.float64), normal))
    basis_y = normalize(np.cross(normal, basis_x))
    rel = points_cam - plane_point[None, :]
    local_x = rel @ basis_x
    local_y = rel @ basis_y
    margin = 0.018
    min_x = float(np.min(local_x)) - margin
    max_x = float(np.max(local_x)) + margin
    min_y = float(np.min(local_y)) - margin
    max_y = float(np.max(local_y)) + margin
    width = int(math.ceil((max_x - min_x) * scale_px_per_m)) + 1
    height = int(math.ceil((max_y - min_y) * scale_px_per_m)) + 1
    rect_mask = np.zeros((height, width), dtype=np.uint8)
    uu = np.rint((local_x - min_x) * scale_px_per_m).astype(np.int32)
    vv = np.rint((max_y - local_y) * scale_px_per_m).astype(np.int32)
    inside = (uu >= 0) & (uu < width) & (vv >= 0) & (vv < height)
    rect_mask[vv[inside], uu[inside]] = 255
    rect_mask = cv2.morphologyEx(rect_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    rect_mask = cv2.morphologyEx(rect_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return RectifiedPlane(
        mask_u8=rect_mask,
        scale_px_per_m=float(scale_px_per_m),
        origin_x_m=float(min_x),
        origin_y_m=float(max_y),
        basis_x_cam=basis_x.astype(np.float64),
        basis_y_cam=basis_y.astype(np.float64),
        plane_point_cam=np.array(plane_point, dtype=np.float64),
        plane_normal_cam=np.array(normal, dtype=np.float64),
    )


def rect_metric_to_pixel(rect: RectifiedPlane, xy_m):
    x = float(xy_m[0])
    y = float(xy_m[1])
    u = (x - float(rect.origin_x_m)) * float(rect.scale_px_per_m)
    v = (float(rect.origin_y_m) - y) * float(rect.scale_px_per_m)
    return np.array([u, v], dtype=np.float64)


def rect_pixel_to_metric(rect: RectifiedPlane, uv_px):
    u = float(uv_px[0])
    v = float(uv_px[1])
    x = float(rect.origin_x_m) + u / float(rect.scale_px_per_m)
    y = float(rect.origin_y_m) - v / float(rect.scale_px_per_m)
    return np.array([x, y], dtype=np.float64)


def fit_outer_circle_from_mask(mask_u8):
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise RuntimeError("no outer contour")
    contour = max(contours, key=cv2.contourArea)
    pts = contour[:, 0, :].astype(np.float64)
    circle = robust_fit_circle(pts)
    if circle is None:
        raise RuntimeError("failed outer-circle fit")
    return circle


def find_nearest_zero_seed(mask_u8, center_u, center_v):
    h, w = mask_u8.shape[:2]
    cu = int(round(float(center_u)))
    cv = int(round(float(center_v)))
    for radius in range(0, 16):
        for dv in range(-radius, radius + 1):
            for du in range(-radius, radius + 1):
                u = cu + du
                v = cv + dv
                if u < 0 or u >= w or v < 0 or v >= h:
                    continue
                if mask_u8[v, u] == 0:
                    return (u, v)
    return None


def fit_inner_circle_from_hole(mask_u8, center_u, center_v):
    inv = np.where(mask_u8 > 0, 0, 255).astype(np.uint8)
    seed = find_nearest_zero_seed(mask_u8, center_u, center_v)
    if seed is None:
        raise RuntimeError("failed to locate inner-hole seed")
    flood = inv.copy()
    ff_mask = np.zeros((inv.shape[0] + 2, inv.shape[1] + 2), dtype=np.uint8)
    cv2.floodFill(flood, ff_mask, seed, 128)
    hole = np.where(flood == 128, 255, 0).astype(np.uint8)
    contours, _ = cv2.findContours(hole, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise RuntimeError("failed to extract inner-hole contour")
    contour = max(contours, key=cv2.contourArea)
    pts = contour[:, 0, :].astype(np.float64)
    circle = robust_fit_circle(pts)
    if circle is None:
        raise RuntimeError("failed inner-circle fit")
    return circle


def fit_inner_circle_from_radial_hits(mask_u8, center_u, center_v, outer_radius_px):
    theta_vals = np.linspace(0.0, 2.0 * math.pi, num=1440, endpoint=False, dtype=np.float64)
    hit_radii = []
    hit_points = []
    for theta in theta_vals:
        radius = first_occupied_radius(mask_u8, center_u, center_v, theta, 0.0, float(outer_radius_px) * 0.92)
        if radius is None:
            continue
        uu = float(center_u) + float(radius) * math.cos(float(theta))
        vv = float(center_v) - float(radius) * math.sin(float(theta))
        hit_radii.append(float(radius))
        hit_points.append([float(uu), float(vv)])
    if len(hit_radii) < 120:
        raise RuntimeError("insufficient radial hits for inner-circle fit")

    radii = np.array(hit_radii, dtype=np.float64)
    centers = np.array([float(np.min(radii)), float(np.max(radii))], dtype=np.float64)
    for _ in range(16):
        dist0 = np.abs(radii - float(centers[0]))
        dist1 = np.abs(radii - float(centers[1]))
        labels = np.where(dist0 <= dist1, 0, 1)
        if not np.any(labels == 0) or not np.any(labels == 1):
            break
        new_centers = np.array(
            [
                float(np.mean(radii[labels == 0])),
                float(np.mean(radii[labels == 1])),
            ],
            dtype=np.float64,
        )
        if np.allclose(new_centers, centers, atol=1e-3):
            centers = new_centers
            break
        centers = new_centers
    inner_label = int(np.argmin(centers))
    inner_points = np.array(hit_points, dtype=np.float64)[labels == inner_label]
    circle = robust_fit_circle(inner_points, radius_hint=float(np.min(centers)))
    if circle is None:
        raise RuntimeError("failed radial inner-circle fit")
    return circle


def fit_rim_inner_circle_from_radial_hits(mask_u8, center_u, center_v, outer_radius_px):
    theta_vals = np.linspace(0.0, 2.0 * math.pi, num=1440, endpoint=False, dtype=np.float64)
    hit_radii = []
    hit_points = []
    for theta in theta_vals:
        radius = first_occupied_radius(mask_u8, center_u, center_v, theta, 0.0, float(outer_radius_px) * 0.92)
        if radius is None:
            continue
        uu = float(center_u) + float(radius) * math.cos(float(theta))
        vv = float(center_v) - float(radius) * math.sin(float(theta))
        hit_radii.append(float(radius))
        hit_points.append([float(uu), float(vv)])
    if len(hit_radii) < 120:
        raise RuntimeError("insufficient radial hits for rim-inner fit")

    radii = np.array(hit_radii, dtype=np.float64)
    centers = np.array([float(np.min(radii)), float(np.max(radii))], dtype=np.float64)
    for _ in range(16):
        dist0 = np.abs(radii - float(centers[0]))
        dist1 = np.abs(radii - float(centers[1]))
        labels = np.where(dist0 <= dist1, 0, 1)
        if not np.any(labels == 0) or not np.any(labels == 1):
            break
        new_centers = np.array(
            [
                float(np.mean(radii[labels == 0])),
                float(np.mean(radii[labels == 1])),
            ],
            dtype=np.float64,
        )
        if np.allclose(new_centers, centers, atol=1e-3):
            centers = new_centers
            break
        centers = new_centers
    rim_label = int(np.argmax(centers))
    rim_points = np.array(hit_points, dtype=np.float64)[labels == rim_label]
    circle = robust_fit_circle(rim_points, radius_hint=float(np.max(centers)))
    if circle is None:
        raise RuntimeError("failed radial rim-inner fit")
    return circle


def sample_circle_coverage(mask_u8, center_u, center_v, radius_px, theta_bins=720):
    theta = np.linspace(0.0, 2.0 * math.pi, num=int(theta_bins), endpoint=False, dtype=np.float64)
    uu = np.rint(float(center_u) + float(radius_px) * np.cos(theta)).astype(np.int32)
    vv = np.rint(float(center_v) - float(radius_px) * np.sin(theta)).astype(np.int32)
    uu = np.clip(uu, 0, mask_u8.shape[1] - 1)
    vv = np.clip(vv, 0, mask_u8.shape[0] - 1)
    return float(np.mean(mask_u8[vv, uu] > 0))


def estimate_rim_inner_radius(mask_u8, center_u, center_v, inner_radius_px, outer_radius_px):
    radii = np.linspace(inner_radius_px + 6.0, outer_radius_px - 6.0, num=160, dtype=np.float64)
    coverage = np.array(
        [sample_circle_coverage(mask_u8, center_u, center_v, radius_px) for radius_px in radii],
        dtype=np.float64,
    )
    coverage = circular_smooth(coverage, kernel_size=9)
    high = coverage >= 0.88
    for idx in range(max(0, len(radii) // 5), len(radii) - 4):
        if np.all(high[idx : idx + 4]):
            return float(radii[idx]), coverage, radii
    fallback = float(inner_radius_px + 0.72 * (outer_radius_px - inner_radius_px))
    return fallback, coverage, radii


def build_spoke_region_mask(mask_u8, center_u, center_v, inner_radius_px, rim_inner_radius_px):
    h, w = mask_u8.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    rr = np.hypot(xx - float(center_u), yy - float(center_v))
    upper = max(float(inner_radius_px) + 12.0, float(rim_inner_radius_px) - 10.0)
    region = (
        (mask_u8 > 0)
        & (rr >= float(inner_radius_px) * 0.98)
        & (rr <= upper)
    )
    region = np.where(region, 255, 0).astype(np.uint8)
    region = cv2.morphologyEx(region, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return region


def extract_spoke_components(region_u8):
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats((region_u8 > 0).astype(np.uint8), connectivity=8)
    comps = []
    for label in range(1, num_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < 180:
            continue
        comp = np.where(labels == label, 255, 0).astype(np.uint8)
        comps.append((area, comp))
    comps.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in comps[:3]]


def first_occupied_radius(mask_u8, center_u, center_v, theta_rad, r_min_px, r_max_px):
    radii = np.linspace(float(r_min_px), float(r_max_px), num=max(48, int(r_max_px - r_min_px) + 8), dtype=np.float64)
    uu = np.rint(float(center_u) + radii * math.cos(float(theta_rad))).astype(np.int32)
    vv = np.rint(float(center_v) - radii * math.sin(float(theta_rad))).astype(np.int32)
    uu = np.clip(uu, 0, mask_u8.shape[1] - 1)
    vv = np.clip(vv, 0, mask_u8.shape[0] - 1)
    occ = mask_u8[vv, uu] > 0
    idx = np.argmax(occ)
    if not np.any(occ):
        return None
    return float(radii[idx])


def sample_line_support(mask_u8, rect: RectifiedPlane, center_xy_m, e_r, e_t, t_probe_m, s_start_m, s_end_m):
    values = []
    for s in np.linspace(float(s_start_m), float(s_end_m), num=48):
        xy = np.array(center_xy_m, dtype=np.float64) + s * e_r + float(t_probe_m) * e_t
        uv = rect_metric_to_pixel(rect, xy)
        u = int(round(float(uv[0])))
        v = int(round(float(uv[1])))
        x1 = max(0, u - 1)
        x2 = min(mask_u8.shape[1] - 1, u + 1)
        y1 = max(0, v - 1)
        y2 = min(mask_u8.shape[0] - 1, v + 1)
        values.append(float(np.max(mask_u8[y1 : y2 + 1, x1 : x2 + 1] > 0)))
    return float(np.mean(values)) if values else 0.0


def sample_junction_support(mask_u8, center_u, center_v, target_radius_px, junction_rel_xy_m, e_t, side_sign):
    theta = math.atan2(float(junction_rel_xy_m[1]), float(junction_rel_xy_m[0]))
    e_theta = np.array([-math.sin(theta), math.cos(theta)], dtype=np.float64)
    tangent_sign = 1.0 if float(np.dot(side_sign * np.array(e_t, dtype=np.float64), e_theta)) >= 0.0 else -1.0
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
            hits.append(1.0 if abs(radius - float(target_radius_px)) <= 4.0 else 0.0)
    return float(np.mean(hits)) if hits else 0.0


@dataclass
class CandidateResult:
    label: str
    side: str
    spoke_angle_deg: float
    junction_xy_m: np.ndarray
    slot_xy_m: np.ndarray
    junction_radius_m: float
    slot_radius_m: float
    line_support: float
    junction_support: float
    clearance_px: float
    overlap_ratio: float
    sweep_clear: bool
    valid: bool
    reasons: list[str] = field(default_factory=list)


def candidate_to_cam(rect: RectifiedPlane, xy_m):
    return (
        np.array(rect.plane_point_cam, dtype=np.float64)
        + float(xy_m[0]) * np.array(rect.basis_x_cam, dtype=np.float64)
        + float(xy_m[1]) * np.array(rect.basis_y_cam, dtype=np.float64)
    )


def sweep_collision_check(depth_m, camera: CameraModel, candidate_cam_xyz, plane_point, normal, tool_radius_m):
    ys, xs = np.nonzero(depth_m > 0.0)
    if xs.size == 0:
        return True, 0
    stride = max(1, xs.size // 120000)
    xs = xs[::stride]
    ys = ys[::stride]
    points = pixels_to_cam(xs, ys, depth_m[ys, xs].astype(np.float64), camera)
    rel = points - np.array(candidate_cam_xyz, dtype=np.float64)[None, :]
    height = rel @ np.array(normal, dtype=np.float64)
    radial_vec = rel - height[:, None] * np.array(normal, dtype=np.float64)[None, :]
    radial = np.linalg.norm(radial_vec, axis=1)
    colliding = (radial <= float(tool_radius_m) * 1.02) & (height >= -0.030) & (height <= 0.006)
    count = int(np.count_nonzero(colliding))
    return count <= 4, count


def solve_explicit_geometry(rect: RectifiedPlane, rendered: RenderedCase, camera: CameraModel, model: WheelModel, direction: str):
    rect_mask = rect.mask_u8
    outer_cx, outer_cy, outer_radius_px = fit_outer_circle_from_mask(rect_mask)
    inner_cx, inner_cy, inner_radius_px = fit_inner_circle_from_radial_hits(rect_mask, outer_cx, outer_cy, outer_radius_px)
    center_xy_m = rect_pixel_to_metric(rect, [outer_cx, outer_cy])
    rim_cx, rim_cy, rim_inner_radius_px = fit_rim_inner_circle_from_radial_hits(rect_mask, outer_cx, outer_cy, outer_radius_px)
    radial_coverage = np.array([], dtype=np.float64)
    radial_radii = np.array([], dtype=np.float64)
    rim_inner_radius_m = float(rim_inner_radius_px) / float(rect.scale_px_per_m)
    spoke_region = build_spoke_region_mask(rect_mask, outer_cx, outer_cy, inner_radius_px, rim_inner_radius_px)
    spokes = extract_spoke_components(spoke_region)
    if len(spokes) != 3:
        raise RuntimeError(f"expected 3 spoke components, got {len(spokes)}")

    free_space = np.where(rect_mask > 0, 0, 255).astype(np.uint8)
    distance_px = cv2.distanceTransform(free_space, cv2.DIST_L2, 5)
    effective_radius_m = float(model.tool_radius_m + model.slot_clearance_m)
    effective_radius_px = effective_radius_m * float(rect.scale_px_per_m)

    candidates = []
    for spoke_idx, comp in enumerate(spokes, start=1):
        ys, xs = np.nonzero(comp > 0)
        pts_uv = np.column_stack([xs.astype(np.float64), ys.astype(np.float64)])
        pts_xy = np.array([rect_pixel_to_metric(rect, uv) for uv in pts_uv], dtype=np.float64)
        pts_rel = pts_xy - center_xy_m[None, :]
        centroid_rel_xy = np.mean(pts_rel, axis=0)
        e_r = normalize(centroid_rel_xy)
        e_t = np.array([-e_r[1], e_r[0]], dtype=np.float64)
        s = pts_rel @ e_r
        t = pts_rel @ e_t
        t_lo = float(np.percentile(t, 2.0))
        t_hi = float(np.percentile(t, 98.0))
        spoke_angle_deg = float(math.degrees(math.atan2(float(e_r[1]), float(e_r[0]))))
        for side, t_side_m, side_sign in [("cw_side", t_lo, -1.0), ("ccw_side", t_hi, 1.0)]:
            if abs(float(t_side_m)) >= float(rim_inner_radius_m) + 0.004:
                continue
            s_j = math.sqrt(max(float(rim_inner_radius_m) ** 2 - float(t_side_m) ** 2, 0.0))
            junction_rel_xy = s_j * e_r + float(t_side_m) * e_t
            junction_xy = center_xy_m + junction_rel_xy
            t_center = float(t_side_m) + side_sign * effective_radius_m
            if abs(t_center) >= float(rim_inner_radius_m - effective_radius_m):
                continue
            target_radius_m = float(rim_inner_radius_m) - effective_radius_m
            if target_radius_m <= 1e-6:
                continue
            s_center = math.sqrt(
                max(target_radius_m ** 2 - t_center ** 2, 0.0)
            )
            slot_rel_xy = s_center * e_r + t_center * e_t
            slot_xy = center_xy_m + slot_rel_xy
            slot_uv = rect_metric_to_pixel(rect, slot_xy)
            slot_u = max(0, min(int(round(float(slot_uv[0]))), rect_mask.shape[1] - 1))
            slot_v = max(0, min(int(round(float(slot_uv[1]))), rect_mask.shape[0] - 1))
            clearance_px = float(distance_px[slot_v, slot_u])
            probe_offset_m = max(0.0015, 2.5 / float(rect.scale_px_per_m))
            t_probe_m = float(t_side_m) - side_sign * probe_offset_m
            line_support = sample_line_support(
                spoke_region,
                rect,
                center_xy_m,
                e_r,
                e_t,
                t_probe_m,
                max(0.0, float(rim_inner_radius_m) - 0.080),
                float(rim_inner_radius_m) - 0.004,
            )
            junction_support = sample_junction_support(
                rect_mask,
                outer_cx,
                outer_cy,
                rim_inner_radius_px,
                junction_rel_xy,
                e_t,
                side_sign,
            )
            overlap_ratio = sample_mask_disk_occupancy(
                rect_mask,
                slot_uv[0],
                slot_uv[1],
                max(1.5, effective_radius_px),
            )
            slot_cam = candidate_to_cam(rect, slot_xy)
            sweep_clear, sweep_hits = sweep_collision_check(
                rendered.depth_m,
                camera,
                slot_cam,
                rect.plane_point_cam,
                rect.plane_normal_cam,
                float(model.tool_radius_m),
            )
            reasons = []
            if clearance_px < effective_radius_px - 2.5:
                reasons.append(f"clearance_px_{clearance_px:.1f}")
            if overlap_ratio > 0.06:
                reasons.append(f"overlap_{overlap_ratio:.2f}")
            if line_support < 0.86:
                reasons.append(f"line_support_{line_support:.2f}")
            if junction_support < 0.45:
                reasons.append(f"junction_support_{junction_support:.2f}")
            if not sweep_clear:
                reasons.append(f"sweep_collision_{sweep_hits}")
            candidates.append(
                CandidateResult(
                    label=f"spoke{spoke_idx}_{'cw' if side == 'cw_side' else 'ccw'}",
                    side=side,
                    spoke_angle_deg=spoke_angle_deg,
                    junction_xy_m=junction_xy.astype(np.float64),
                    slot_xy_m=slot_xy.astype(np.float64),
                    junction_radius_m=float(np.linalg.norm(junction_rel_xy)),
                    slot_radius_m=float(np.linalg.norm(slot_rel_xy)),
                    line_support=float(line_support),
                    junction_support=float(junction_support),
                    clearance_px=float(clearance_px),
                    overlap_ratio=float(overlap_ratio),
                    sweep_clear=bool(sweep_clear),
                    valid=not reasons,
                    reasons=reasons,
                )
            )

    expected_side = legal_side_for_direction(direction)
    legal_candidates = [item for item in candidates if item.side == expected_side]
    legal_candidates.sort(
        key=lambda item: (
            0 if item.valid else 1,
            -item.line_support,
            -item.junction_support,
            -item.clearance_px,
            item.overlap_ratio,
        )
    )
    selected = legal_candidates[0] if legal_candidates else None
    overlay = draw_rectified_overlay(
        rect,
        rect_mask,
        outer_circle=(outer_cx, outer_cy, outer_radius_px),
        inner_circle=(inner_cx, inner_cy, inner_radius_px),
        rim_circle=(rim_cx, rim_cy, rim_inner_radius_px),
        candidates=candidates,
        selected=selected,
    )
    return {
        "candidates": candidates,
        "selected": selected,
        "outer_circle": [float(outer_cx), float(outer_cy), float(outer_radius_px)],
        "inner_circle": [float(inner_cx), float(inner_cy), float(inner_radius_px)],
        "rim_circle": [float(rim_cx), float(rim_cy), float(rim_inner_radius_px)],
        "rim_inner_radius_px": float(rim_inner_radius_px),
        "rim_inner_radius_m": float(rim_inner_radius_m),
        "spoke_region_u8": spoke_region,
        "radial_coverage": radial_coverage,
        "radial_radii": radial_radii,
        "overlay_bgr": overlay,
    }


def draw_rectified_overlay(rect: RectifiedPlane, rect_mask, outer_circle, inner_circle, rim_circle, candidates, selected):
    overlay = cv2.cvtColor(rect_mask, cv2.COLOR_GRAY2BGR)
    overlay[rect_mask > 0] = np.array([40, 120, 220], dtype=np.uint8)
    ocx, ocy, orad = outer_circle
    icx, icy, irad = inner_circle
    rcx, rcy, rrad = rim_circle
    cv2.circle(overlay, (int(round(ocx)), int(round(ocy))), int(round(orad)), (0, 255, 255), 2)
    cv2.circle(overlay, (int(round(icx)), int(round(icy))), int(round(irad)), (0, 180, 0), 2)
    cv2.circle(overlay, (int(round(rcx)), int(round(rcy))), int(round(rrad)), (255, 255, 0), 3)
    for item in candidates:
        juv = rect_metric_to_pixel(rect, item.junction_xy_m)
        suv = rect_metric_to_pixel(rect, item.slot_xy_m)
        color = (0, 255, 0) if item.valid else (0, 0, 255)
        cv2.line(
            overlay,
            (int(round(juv[0])), int(round(juv[1]))),
            (int(round(suv[0])), int(round(suv[1]))),
            color,
            1,
        )
        cv2.drawMarker(
            overlay,
            (int(round(juv[0])), int(round(juv[1]))),
            (255, 255, 255),
            markerType=cv2.MARKER_TILTED_CROSS,
            markerSize=10,
            thickness=2,
        )
        cv2.circle(overlay, (int(round(suv[0])), int(round(suv[1]))), 5, color, -1)
    if selected is not None:
        suv = rect_metric_to_pixel(rect, selected.slot_xy_m)
        juv = rect_metric_to_pixel(rect, selected.junction_xy_m)
        cv2.circle(overlay, (int(round(suv[0])), int(round(suv[1]))), 9, (255, 255, 255), 2)
        cv2.circle(overlay, (int(round(juv[0])), int(round(juv[1]))), 8, (255, 0, 255), 2)
    return overlay


def draw_camera_overlay(rendered: RenderedCase, camera: CameraModel, rect: RectifiedPlane, candidates, selected: CandidateResult | None):
    overlay = rendered.color_bgr.copy()
    ys, xs = np.nonzero(rendered.prior_mask_u8 > 0)
    if xs.size > 0:
        x1 = int(np.min(xs))
        x2 = int(np.max(xs))
        y1 = int(np.min(ys))
        y2 = int(np.max(ys))
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 255), 2)
    for item in candidates:
        junction_cam = candidate_to_cam(rect, item.junction_xy_m)
        slot_cam = candidate_to_cam(rect, item.slot_xy_m)
        juv, jvalid = cam_to_pixel(junction_cam[None, :], camera)
        suv, svalid = cam_to_pixel(slot_cam[None, :], camera)
        color = (0, 255, 0) if item.valid else (0, 0, 255)
        if jvalid[0]:
            cv2.drawMarker(
                overlay,
                (int(round(float(juv[0, 0]))), int(round(float(juv[0, 1])))),
                (255, 255, 255),
                markerType=cv2.MARKER_TILTED_CROSS,
                markerSize=12,
                thickness=2,
            )
        if svalid[0]:
            cv2.circle(
                overlay,
                (int(round(float(suv[0, 0]))), int(round(float(suv[0, 1])))),
                5,
                color,
                -1,
            )
    if selected is not None:
        slot_cam = candidate_to_cam(rect, selected.slot_xy_m)
        junction_cam = candidate_to_cam(rect, selected.junction_xy_m)
        uv, valid = cam_to_pixel(slot_cam[None, :], camera)
        juv, jvalid = cam_to_pixel(junction_cam[None, :], camera)
        if valid[0]:
            u = int(round(float(uv[0, 0])))
            v = int(round(float(uv[0, 1])))
            cv2.circle(overlay, (u, v), 10, (255, 255, 255), 2)
            cv2.circle(overlay, (u, v), 5, (0, 255, 0), -1)
        if jvalid[0]:
            u = int(round(float(juv[0, 0])))
            v = int(round(float(juv[0, 1])))
            cv2.circle(overlay, (u, v), 10, (255, 0, 255), 2)
    return overlay


def plane_xy_to_rect_xy(rendered: RenderedCase, rect: RectifiedPlane, plane_xy):
    cam_point = (
        np.array(rendered.plane_point_cam, dtype=np.float64)
        + float(plane_xy[0]) * np.array(rendered.plane_basis_x_cam, dtype=np.float64)
        + float(plane_xy[1]) * np.array(rendered.plane_basis_y_cam, dtype=np.float64)
    )
    rel = cam_point - np.array(rect.plane_point_cam, dtype=np.float64)
    return np.array(
        [
            float(np.dot(rel, np.array(rect.basis_x_cam, dtype=np.float64))),
            float(np.dot(rel, np.array(rect.basis_y_cam, dtype=np.float64))),
        ],
        dtype=np.float64,
    )


def nearest_ground_truth_error_mm(
    selected: CandidateResult | None,
    gt_candidates: list[GroundTruthCandidate],
    direction: str,
    rendered: RenderedCase,
    rect: RectifiedPlane,
):
    if selected is None:
        return None
    target_side = legal_side_for_direction(direction)
    legal_gt = [item for item in gt_candidates if item.side == target_side]
    if not legal_gt:
        return None
    pred = np.array(selected.slot_xy_m, dtype=np.float64)
    distances_mm = [
        1000.0 * float(np.linalg.norm(pred - plane_xy_to_rect_xy(rendered, rect, item.slot_plane_xy))) for item in legal_gt
    ]
    return float(min(distances_mm))


def save_depth_visualization(depth_m, output_path: Path):
    valid = depth_m > 0.0
    vis = np.zeros(depth_m.shape + (3,), dtype=np.uint8)
    if np.any(valid):
        clipped = depth_m.copy()
        lo = float(np.percentile(clipped[valid], 2.0))
        hi = float(np.percentile(clipped[valid], 98.0))
        norm = np.clip((clipped - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        vis = cv2.applyColorMap((norm * 255.0).astype(np.uint8), cv2.COLORMAP_JET)
        vis[~valid] = 0
    cv2.imwrite(str(output_path), vis)


def run_case(case: SyntheticCase, camera: CameraModel, model: WheelModel, output_dir: Path):
    rendered = render_synthetic_case(case, camera, model)
    plane_normal, plane_point, plane_inliers = fit_plane_from_mask_depth(rendered.depth_m, rendered.prior_mask_u8, camera)
    rect = build_rectified_mask(rendered.prior_mask_u8, plane_point, plane_normal, camera)
    solved = solve_explicit_geometry(rect, rendered, camera, model, case.direction)
    selected = solved["selected"]
    error_mm = nearest_ground_truth_error_mm(selected, rendered.gt_candidates, case.direction, rendered, rect)
    accepted = bool(selected is not None and selected.valid)
    status = "accept" if accepted else "reject"
    outcome_ok = (case.expected == "success" and accepted) or (case.expected == "reject" and not accepted)
    camera_overlay = draw_camera_overlay(rendered, camera, rect, solved["candidates"], selected)

    case_dir = output_dir / case.name
    case_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(case_dir / "color.png"), rendered.color_bgr)
    cv2.imwrite(str(case_dir / "mask.png"), rendered.prior_mask_u8)
    save_depth_visualization(rendered.depth_m, case_dir / "depth.png")
    cv2.imwrite(str(case_dir / "rectified_mask.png"), rect.mask_u8)
    cv2.imwrite(str(case_dir / "rectified_overlay.png"), solved["overlay_bgr"])
    cv2.imwrite(str(case_dir / "camera_overlay.png"), camera_overlay)

    result = {
        "case": case.name,
        "target_definition": "rim_inner_edge_x_spoke_side",
        "expected": case.expected,
        "status": status,
        "outcome_ok": bool(outcome_ok),
        "direction": case.direction,
        "plane_inliers": int(plane_inliers),
        "estimated_rim_inner_radius_m": float(solved["rim_inner_radius_m"]),
        "nominal_rim_inner_radius_m": float(model.rim_inner_radius_m),
        "error_mm": error_mm,
        "selected_label": None if selected is None else selected.label,
        "selected_side": None if selected is None else selected.side,
        "selected_valid": None if selected is None else bool(selected.valid),
        "selected_reasons": [] if selected is None else list(selected.reasons),
        "selected_junction_radius_m": None if selected is None else float(selected.junction_radius_m),
        "selected_slot_radius_m": None if selected is None else float(selected.slot_radius_m),
        "selected_line_support": None if selected is None else float(selected.line_support),
        "selected_junction_support": None if selected is None else float(selected.junction_support),
        "selected_clearance_px": None if selected is None else float(selected.clearance_px),
        "selected_overlap_ratio": None if selected is None else float(selected.overlap_ratio),
        "notes": case.notes,
        "candidates": [
            {
                "label": item.label,
                "side": item.side,
                "valid": bool(item.valid),
                "junction_radius_m": float(item.junction_radius_m),
                "slot_radius_m": float(item.slot_radius_m),
                "line_support": float(item.line_support),
                "junction_support": float(item.junction_support),
                "clearance_px": float(item.clearance_px),
                "overlap_ratio": float(item.overlap_ratio),
                "reasons": list(item.reasons),
            }
            for item in solved["candidates"]
        ],
    }
    (case_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def default_cases():
    return [
        SyntheticCase(
            name="clean_ccw",
            direction="ccw",
            expected="success",
            notes="干净场景，验证显式几何能否恢复合法插入点。",
        ),
        SyntheticCase(
            name="depth_holes_on_legal_slots",
            direction="ccw",
            depth_dropout_legal_slots=True,
            expected="success",
            notes="合法插槽局部深度缺失，但 mask 仍完整，验证 plane + ray-plane 几何是否足够。",
        ),
        SyntheticCase(
            name="depth_holes_tilted_cw",
            direction="cw",
            rx_deg=-18.0,
            ry_deg=-15.0,
            rz_deg=21.0,
            center_cam_xyz=(-0.03, 0.06, 0.92),
            depth_dropout_legal_slots=True,
            expected="success",
            notes="更偏斜的视角和另一旋向，合法插槽仍局部缺深度。",
        ),
        SyntheticCase(
            name="mask_dropout_all_legal_edges",
            direction="ccw",
            mask_dropout_legal_edges=True,
            expected="reject",
            notes="合法方向的条幅边被 prior mask 吃掉，应该硬拒绝而不是凭空插入。",
        ),
        SyntheticCase(
            name="front_occluder_all_legal_slots",
            direction="ccw",
            front_occluder_legal_slots=True,
            expected="reject",
            notes="插入通道前方存在遮挡物，应该被 sweep collision 否决。",
        ),
        SyntheticCase(
            name="combined_occluder_and_dropout",
            direction="cw",
            rx_deg=-25.0,
            ry_deg=10.0,
            rz_deg=-17.0,
            center_cam_xyz=(0.04, -0.03, 0.88),
            front_occluder_legal_slots=True,
            mask_dropout_legal_edges=True,
            expected="reject",
            notes="合法方向候选同时缺证据且有前方遮挡，必须拒绝。",
        ),
    ]


def write_summary(results, output_dir: Path):
    total = len(results)
    matched = sum(1 for item in results if item["outcome_ok"])
    success_accept = [item for item in results if item["expected"] == "success" and item["status"] == "accept"]
    error_values = [float(item["error_mm"]) for item in success_accept if item["error_mm"] is not None]
    summary = {
        "total_cases": total,
        "matched_expected": matched,
        "mean_error_mm_on_accept": None if not error_values else float(np.mean(error_values)),
        "max_error_mm_on_accept": None if not error_values else float(np.max(error_values)),
        "results": results,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# Offline Slot Geometry Validation",
        "",
        f"- Total cases: {total}",
        f"- Expected-outcome matches: {matched}/{total}",
        f"- Mean accepted error (mm): {'n/a' if not error_values else f'{np.mean(error_values):.3f}'}",
        f"- Max accepted error (mm): {'n/a' if not error_values else f'{np.max(error_values):.3f}'}",
        "",
    ]
    for item in results:
        lines.append(
            f"- `{item['case']}`: expected `{item['expected']}`, got `{item['status']}`, "
            f"selected `{item['selected_label']}`, error_mm={item['error_mm']}"
        )
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args():
    parser = argparse.ArgumentParser(description="Offline validation for explicit valve-slot geometry.")
    parser.add_argument(
        "--output-dir",
        default="Det_Single_Robot/offline_validation",
        help="Directory to store generated cases and reports.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    camera = CameraModel()
    model = WheelModel()
    results = []
    for case in default_cases():
        result = run_case(case, camera, model, output_dir)
        results.append(result)
        print(
            f"[{case.name}] expected={case.expected} status={result['status']} "
            f"selected={result['selected_label']} error_mm={result['error_mm']}"
        )
    write_summary(results, output_dir)


if __name__ == "__main__":
    main()
