import math

import numpy as np


class OrbitGeometryMixin:
    def _resolve_direction(self, direction):
        d = str(direction).lower()
        if d in ["cw", "ccw"]:
            return d
        return None

    def _build_orbit_geometry(self, center_xyz, radius_m, normal_xyz, direction):
        if self.last_insert_pose is None:
            return None, "missing last_insert_pose"

        resolved_direction = self._resolve_direction(direction)
        if resolved_direction is None:
            return None, f"invalid direction: {direction}, expected 'cw' or 'ccw'"

        base_sign = 1.0 if resolved_direction == "ccw" else -1.0
        sign = base_sign * self.direction_polarity

        cx, cy, cz = [float(v) for v in center_xyz[:3]]
        px, py, pz = [float(v) for v in self.last_insert_pose[:3]]
        n = self._vec_normalize(normal_xyz)
        if n is None:
            return None, f"invalid normal: {normal_xyz}"

        p0_rel = [px - cx, py - cy, pz - cz]
        axis_offset = self._vec_dot(p0_rel, n)
        radial = [
            p0_rel[0] - axis_offset * n[0],
            p0_rel[1] - axis_offset * n[1],
            p0_rel[2] - axis_offset * n[2],
        ]
        start_radius = self._vec_norm(radial)
        u = self._vec_normalize(radial)
        if u is None:
            helper = [1.0, 0.0, 0.0] if abs(n[0]) < 0.9 else [0.0, 1.0, 0.0]
            u = self._vec_normalize(self._vec_cross(n, helper))
            if u is None:
                return None, "failed to build orbit basis from normal"
        v = self._vec_normalize(self._vec_cross(n, u))
        if v is None:
            return None, "failed to build secondary orbit basis"

        requested_radius = float(radius_m)
        radius = start_radius if start_radius > 1e-6 else requested_radius
        radius = max(0.005, float(radius))
        if radius < 1e-4:
            return None, f"invalid orbit radius: {radius_m}"

        geometry = {
            "center": [cx, cy, cz],
            "n": n,
            "u": u,
            "v": v,
            "radius": radius,
            "start_radius": float(start_radius),
            "requested_radius": float(requested_radius),
            "axis_offset": float(axis_offset),
            "plane_center": [
                cx + axis_offset * n[0],
                cy + axis_offset * n[1],
                cz + axis_offset * n[2],
            ],
            "sign": sign,
            "resolved_direction": resolved_direction,
        }
        return geometry, "ok"

    def _build_pose_at_theta(self, geometry, theta):
        plane_center = geometry["plane_center"]
        radial = self._rotate_vector_about_axis(geometry["lock_radial"], geometry["n"], theta)
        if radial is None:
            radial = [
                math.cos(theta) * geometry["u"][0] + math.sin(theta) * geometry["v"][0],
                math.cos(theta) * geometry["u"][1] + math.sin(theta) * geometry["v"][1],
                math.cos(theta) * geometry["u"][2] + math.sin(theta) * geometry["v"][2],
            ]
        rx, ry, rz = [float(value) for value in geometry["follow_rpy"][:3]]
        radius = float(geometry["radius"])
        return [
            float(plane_center[0] + radius * radial[0]),
            float(plane_center[1] + radius * radial[1]),
            float(plane_center[2] + radius * radial[2]),
            float(rx),
            float(ry),
            float(rz),
        ]

    def _unwrap_theta_near_reference(self, theta_raw, theta_reference):
        theta_unwrapped = float(theta_raw)
        theta_reference = float(theta_reference)
        while theta_unwrapped - theta_reference > math.pi:
            theta_unwrapped -= 2.0 * math.pi
        while theta_unwrapped - theta_reference < -math.pi:
            theta_unwrapped += 2.0 * math.pi
        return float(theta_unwrapped)

    def _rotation_about_axis(self, axis_xyz, angle_rad):
        axis = self._vec_normalize(axis_xyz)
        if axis is None:
            return np.eye(3, dtype=np.float64)
        ax = np.array([float(value) for value in axis[:3]], dtype=np.float64)
        x, y, z = ax
        s = math.sin(float(angle_rad))
        c = math.cos(float(angle_rad))
        one_c = 1.0 - c
        return np.array(
            [
                [c + x * x * one_c, x * y * one_c - z * s, x * z * one_c + y * s],
                [y * x * one_c + z * s, c + y * y * one_c, y * z * one_c - x * s],
                [z * x * one_c - y * s, z * y * one_c + x * s, c + z * z * one_c],
            ],
            dtype=np.float64,
        )

    def _rotate_vector_about_axis(self, vec_xyz, axis_xyz, angle_rad):
        rot = self._rotation_about_axis(axis_xyz, angle_rad)
        vec = np.array([float(value) for value in vec_xyz[:3]], dtype=np.float64)
        out = rot @ vec
        return [float(value) for value in out.tolist()]

    def _rotation_distance_deg(self, rpy_a, rpy_b):
        rot_a = self._fallback_euler_to_rot(rpy_a)
        rot_b = self._fallback_euler_to_rot(rpy_b)
        rot_err = rot_a.T @ rot_b
        trace_value = max(-1.0, min(3.0, float(np.trace(rot_err))))
        angle_rad = math.acos(max(-1.0, min(1.0, 0.5 * (trace_value - 1.0))))
        return float(math.degrees(angle_rad))

    def _estimate_orbit_theta_from_pose(self, geometry, pose):
        if not self._valid_pose6(pose):
            return None, None
        plane_center = np.array(geometry["plane_center"], dtype=np.float64)
        n = np.array(geometry["n"], dtype=np.float64)
        u = np.array(geometry["u"], dtype=np.float64)
        v = np.array(geometry["v"], dtype=np.float64)
        point = np.array([float(value) for value in pose[:3]], dtype=np.float64)
        rel = point - plane_center
        axial = float(np.dot(rel, n))
        radial = rel - axial * n
        radius_est = float(np.linalg.norm(radial))
        if radius_est <= 1e-9:
            return None, None
        theta_raw = math.atan2(float(np.dot(radial, v)), float(np.dot(radial, u)))
        return float(theta_raw), float(radius_est)
