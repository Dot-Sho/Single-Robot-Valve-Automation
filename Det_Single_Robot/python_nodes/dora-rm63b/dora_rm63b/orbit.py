import json
import math
import os
import time

import numpy as np


class OrbitMixin:
    def _exit_release_done_tolerance_deg(self, target_deg):
        target_deg = max(0.0, float(target_deg))
        return max(0.02, min(0.15, 0.0025 * target_deg))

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

    def _joint_step_peak_deg(self, q_seed_deg, q_target_deg):
        if q_seed_deg is None or q_target_deg is None:
            return 0.0
        dof = min(len(q_seed_deg), len(q_target_deg))
        if dof <= 0:
            return 0.0
        return float(max(abs(float(q_target_deg[i]) - float(q_seed_deg[i])) for i in range(dof)))

    def _enumerate_ik_solutions(self, logical_pose, q_seed_deg):
        if self.arm is None or self.rm_inverse_kinematics_params_t_cls is None:
            return None, None, None, "sdk unavailable"
        if q_seed_deg is None:
            return None, None, None, "missing joint seed"
        sdk_pose, cmd_frame, resolve_msg = self._logical_tcp_to_sdk_pose(logical_pose)
        if sdk_pose is None:
            return None, None, None, f"pose resolve failed: {resolve_msg}"
        dof = int(self.arm_dof or len(q_seed_deg))
        if dof <= 0:
            return None, None, None, "invalid arm dof"
        q_in = [float(value) for value in q_seed_deg[:dof]]
        if len(q_in) < 7:
            q_in = q_in + [0.0] * (7 - len(q_in))
        try:
            params = self.rm_inverse_kinematics_params_t_cls(q_in=q_in[:7], q_pose=sdk_pose[:6], flag=1)
        except Exception as exc:
            return None, None, None, f"ik params exception: {exc}"

        candidates = []
        seen = set()
        try:
            ik_all = self.arm.rm_algo_inverse_kinematics_all(params)
            if int(getattr(ik_all, "result", 1)) == 0:
                num = max(0, min(8, int(getattr(ik_all, "num", 0))))
                for idx in range(num):
                    q_candidate = [float(ik_all.q_solve[idx][joint_idx]) for joint_idx in range(dof)]
                    try:
                        limit_ret = self.arm.rm_algo_ikine_check_joint_position_limit(q_candidate)
                    except Exception:
                        limit_ret = 0
                    if limit_ret not in [0, None]:
                        continue
                    key = tuple(round(float(value), 4) for value in q_candidate)
                    if key in seen:
                        continue
                    seen.add(key)
                    candidates.append(q_candidate)
        except Exception as exc:
            all_msg = f"ik_all exception: {exc}"
        else:
            all_msg = "ok"

        if not candidates:
            try:
                ret, q_out = self.arm.rm_algo_inverse_kinematics(params)
            except Exception as exc:
                return None, None, None, f"{all_msg}; ik exception: {exc}"
            if ret != 0 or not isinstance(q_out, list):
                return None, None, None, f"{all_msg}; ik failed: {ret}"
            q_out = [float(value) for value in q_out[:dof]]
            try:
                limit_ret = self.arm.rm_algo_ikine_check_joint_position_limit(q_out)
            except Exception:
                limit_ret = 0
            if limit_ret not in [0, None]:
                return None, None, None, f"{all_msg}; joint_limit_exceeded:{limit_ret}"
            candidates = [q_out]

        return candidates, [float(value) for value in sdk_pose[:6]], str(cmd_frame), "ok"

    def _ik_branch_cost(self, q_candidate_deg, q_prev_deg, q_anchor_deg):
        dof = min(len(q_candidate_deg), len(q_prev_deg))
        if dof <= 0:
            return 0.0
        delta = [abs(float(q_candidate_deg[i]) - float(q_prev_deg[i])) for i in range(dof)]
        weights = [1.0, 1.0, 1.2, 4.0, 1.6, 6.0]
        cost = 0.0
        for idx in range(dof):
            weight = weights[idx] if idx < len(weights) else 1.0
            cost += weight * float(delta[idx])
        cost += 0.15 * float(max(delta) if delta else 0.0)

        if q_anchor_deg is not None:
            anchor_dof = min(dof, len(q_anchor_deg))
            if anchor_dof > 3:
                cost += 0.08 * 4.0 * abs(float(q_candidate_deg[3]) - float(q_anchor_deg[3]))
            if anchor_dof > 5:
                cost += 0.08 * 6.0 * abs(float(q_candidate_deg[5]) - float(q_anchor_deg[5]))

        margin_deg = float(self._joint_limit_margin_deg(q_candidate_deg))
        soft_guard_deg = max(float(self.orbit_joint_guard_deg), 6.0)
        if margin_deg < soft_guard_deg:
            deficit = float(soft_guard_deg) - float(margin_deg)
            cost += 2.5 * deficit * deficit
        return float(cost)

    def _plan_locked_orbit_step(self, geometry, q_seed_deg, q_anchor_deg, theta_est, step_deg_nominal, dt_s):
        if q_seed_deg is None:
            return None, "missing joint seed"
        step_sign = 1.0 if float(step_deg_nominal) >= 0.0 else -1.0
        attempt_step_deg = abs(float(step_deg_nominal))
        min_step_deg = min(max(0.05, 0.1 * attempt_step_deg), 0.25)
        best_reason = "no orbit step attempt"

        while attempt_step_deg >= min_step_deg - 1e-9:
            theta_target = float(theta_est) + float(step_sign) * math.radians(float(attempt_step_deg))
            logical_pose = self._build_pose_at_theta(geometry, theta_target)
            q_candidates, sdk_pose, cmd_frame, ik_msg = self._enumerate_ik_solutions(logical_pose, q_seed_deg)
            if not q_candidates:
                best_reason = f"ik:{ik_msg}"
                attempt_step_deg *= 0.5
                continue

            feasible = []
            rejected_velocity = False
            rejected_step = False
            rejected_guard = False
            for q_candidate_deg in q_candidates:
                joint_step_peak_deg = self._joint_step_peak_deg(q_seed_deg, q_candidate_deg)
                if joint_step_peak_deg > float(self.orbit_max_joint_step_deg) + 1e-9:
                    rejected_step = True
                    continue
                joint_margin_deg = float(self._joint_limit_margin_deg(q_candidate_deg))
                if joint_margin_deg < float(self.orbit_joint_guard_deg):
                    rejected_guard = True
                    continue
                try:
                    vel_ret = self.arm.rm_algo_ikine_check_joint_velocity_limit(
                        max(float(dt_s), 1e-3),
                        [float(value) for value in q_seed_deg],
                        [float(value) for value in q_candidate_deg],
                    )
                except Exception:
                    vel_ret = 0
                if vel_ret not in [0, None]:
                    rejected_velocity = True
                    continue
                feasible.append(
                    (
                        self._ik_branch_cost(q_candidate_deg, q_seed_deg, q_anchor_deg),
                        q_candidate_deg,
                        float(joint_margin_deg),
                        float(joint_step_peak_deg),
                    )
                )

            if not feasible:
                if rejected_velocity:
                    best_reason = "velocity_limit"
                elif rejected_step:
                    best_reason = "joint_step_peak"
                elif rejected_guard:
                    best_reason = "joint_guard"
                else:
                    best_reason = "no_feasible_ik_candidate"
                attempt_step_deg *= 0.5
                continue

            feasible.sort(key=lambda item: float(item[0]))
            _, q_target_deg, joint_margin_deg, joint_step_peak_deg = feasible[0]
            return {
                "theta_target": float(theta_target),
                "accepted_step_deg": float(attempt_step_deg),
                "logical_pose": [float(value) for value in logical_pose[:6]],
                "sdk_pose": [float(value) for value in sdk_pose[:6]],
                "cmd_frame": str(cmd_frame),
                "q_target_deg": [float(value) for value in q_target_deg],
                "joint_margin_deg": float(joint_margin_deg),
                "joint_step_peak_deg": float(joint_step_peak_deg),
                "ik_candidate_count": int(len(q_candidates)),
            }, "ok"

        return None, str(best_reason)

    def _send_joint_follow_target(self, q_target_deg):
        if self.arm is None:
            return 0, "mock"
        try:
            if hasattr(self.arm, "rm_movej_follow"):
                ret_follow = self.arm.rm_movej_follow([float(v) for v in q_target_deg])
                if ret_follow == 0:
                    return 0, "movej_follow"
            else:
                ret_follow = 1
        except Exception as exc:
            ret_follow = -1
            follow_msg = f"movej_follow exception: {exc}"
        else:
            follow_msg = f"movej_follow failed: {ret_follow}"

        try:
            ret_canfd = self.arm.rm_movej_canfd([float(v) for v in q_target_deg], False, trajectory_mode=0, radio=0)
        except Exception as exc:
            return -1, f"{follow_msg}; movej_canfd exception: {exc}"
        if ret_canfd == 0:
            return 0, "movej_canfd_low_follow"
        return int(ret_canfd), f"{follow_msg}; movej_canfd failed: {ret_canfd}"

    def _sample_orbit_state(self, geometry, theta_hint):
        signals = self._read_monitor_signals()
        pose_curr, _, _ = self._read_current_tcp_pose()
        theta_est = float(theta_hint)
        radius_est = None
        radial_error_m = None
        axial_error_m = None
        orientation_error_deg = None
        if pose_curr is not None:
            theta_raw, radius_est = self._estimate_orbit_theta_from_pose(geometry, pose_curr)
            if theta_raw is not None:
                theta_est = self._unwrap_theta_near_reference(theta_raw, theta_hint)
            point = np.array([float(value) for value in pose_curr[:3]], dtype=np.float64)
            plane_center = np.array(geometry["plane_center"], dtype=np.float64)
            plane_normal = np.array(geometry["n"], dtype=np.float64)
            rel = point - plane_center
            axial_error_m = float(np.dot(rel, plane_normal))
            if radius_est is not None:
                radial_error_m = float(radius_est - float(geometry["radius"]))
            pose_target = self._build_pose_at_theta(geometry, theta_est)
            orientation_error_deg = self._rotation_distance_deg(pose_curr[3:6], pose_target[3:6])
        return {
            "signals": signals,
            "pose_curr": ([float(value) for value in pose_curr[:6]] if pose_curr is not None else None),
            "theta_est": float(theta_est),
            "radius_est": (None if radius_est is None else float(radius_est)),
            "radial_error_m": (None if radial_error_m is None else float(radial_error_m)),
            "axial_error_m": (None if axial_error_m is None else float(axial_error_m)),
            "orientation_error_deg": (
                None if orientation_error_deg is None else float(orientation_error_deg)
            ),
        }

    def _orbit_progress_deg(self, geometry, theta_value, theta_origin):
        motion_sign = 1.0 if float(geometry["sign"]) >= 0.0 else -1.0
        return max(0.0, float(motion_sign) * math.degrees(float(theta_value) - float(theta_origin)))

    def _load_path_ok(self, sample):
        if not isinstance(sample, dict) or sample.get("pose_curr") is None:
            return False
        radial_error_m = sample.get("radial_error_m")
        axial_error_m = sample.get("axial_error_m")
        orientation_error_deg = sample.get("orientation_error_deg")
        if radial_error_m is not None and abs(float(radial_error_m)) > float(self.load_path_radial_tol_m):
            return False
        if axial_error_m is not None and abs(float(axial_error_m)) > float(self.load_path_axial_tol_m):
            return False
        if (
            orientation_error_deg is not None
            and abs(float(orientation_error_deg)) > float(self.load_path_orientation_tol_deg)
        ):
            return False
        return True

    def _new_load_observer_state(self, signals=None):
        if signals is None:
            signals = self._read_monitor_signals()
        current_sum_ma = max(1.0, float(signals.get("current_sum", 0.0)))
        current_max_ma = max(1.0, float(signals.get("current_max", 0.0)))
        return {
            "insert_sum_ref_ma": float(current_sum_ma),
            "insert_max_ref_ma": float(current_max_ma),
            "running_sum_ref_ma": float(current_sum_ma),
            "running_max_ref_ma": float(current_max_ma),
            "window": [],
            "motion_primed": False,
            "candidate_start_t": None,
            "candidate_start_cmd_deg": 0.0,
            "candidate_start_actual_deg": 0.0,
            "candidate_peak_sum_ma": float(current_sum_ma),
            "candidate_peak_max_ma": float(current_max_ma),
        }

    def _update_load_observer(
        self,
        observer,
        signals,
        command_progress_deg,
        actual_progress_deg,
        now,
        sample,
    ):
        current_sum_ma = max(0.0, float(signals.get("current_sum", 0.0)))
        current_max_ma = max(0.0, float(signals.get("current_max", 0.0)))
        insert_sum_ref_ma = max(1.0, float(observer.get("insert_sum_ref_ma", current_sum_ma or 1.0)))
        insert_max_ref_ma = max(1.0, float(observer.get("insert_max_ref_ma", current_max_ma or 1.0)))
        running_sum_ref_ma = max(1.0, float(observer.get("running_sum_ref_ma", current_sum_ma or 1.0)))
        running_max_ref_ma = max(1.0, float(observer.get("running_max_ref_ma", current_max_ma or 1.0)))
        path_ok = self._load_path_ok(sample)
        protected_recovery = (
            self._signals_have_arm_error(signals, "4109")
            or self._signals_have_arm_error(signals, "4116")
        )

        history = observer.get("window")
        if not isinstance(history, list):
            history = []
        history.append(
            {
                "t": float(now),
                "cmd": float(command_progress_deg),
                "actual": float(actual_progress_deg),
                "sum": float(current_sum_ma),
                "max": float(current_max_ma),
            }
        )
        cutoff_t = float(now) - max(float(self.load_window_s), float(self.load_confirm_window_s), 0.35)
        history = [entry for entry in history if float(entry["t"]) >= cutoff_t]
        if not history:
            history = [
                {
                    "t": float(now),
                    "cmd": float(command_progress_deg),
                    "actual": float(actual_progress_deg),
                    "sum": float(current_sum_ma),
                    "max": float(current_max_ma),
                }
            ]
        observer["window"] = history
        anchor = history[0]
        window_elapsed_s = max(0.0, float(now) - float(anchor["t"]))
        window_command_deg = max(0.0, float(command_progress_deg) - float(anchor["cmd"]))
        window_actual_deg = max(0.0, float(actual_progress_deg) - float(anchor["actual"]))
        window_speed_ratio = (
            1.0
            if window_command_deg <= 1e-6
            else max(0.0, float(window_actual_deg) / max(float(window_command_deg), 1e-6))
        )
        command_actual_lag_deg = max(0.0, float(command_progress_deg) - float(actual_progress_deg))
        total_tracking_ratio = (
            1.0
            if float(command_progress_deg) <= 1e-6
            else max(0.0, float(actual_progress_deg) / max(float(command_progress_deg), 1e-6))
        )

        lag_limit_deg = max(1.0, 1.6 * float(self.load_min_command_window_deg))
        startup_lag_limit_deg = max(0.9, 0.85 * float(lag_limit_deg))
        tracking_good = (
            bool(path_ok)
            and not bool(protected_recovery)
            and window_command_deg >= 0.40
            and window_speed_ratio >= 0.55
            and command_actual_lag_deg <= max(1.5, 0.35 * max(float(command_progress_deg), 1.0))
        )

        if bool(tracking_good):
            observer["motion_primed"] = True
            alpha = float(self.load_baseline_alpha)
            running_sum_ref_ma = alpha * float(current_sum_ma) + (1.0 - alpha) * float(running_sum_ref_ma)
            running_max_ref_ma = alpha * float(current_max_ma) + (1.0 - alpha) * float(running_max_ref_ma)
            observer["running_sum_ref_ma"] = float(max(1.0, running_sum_ref_ma))
            observer["running_max_ref_ma"] = float(max(1.0, running_max_ref_ma))

        motion_primed = bool(observer.get("motion_primed", False))
        load_ratio_sum = float(current_sum_ma) / max(float(running_sum_ref_ma), 1.0)
        load_ratio_max = float(current_max_ma) / max(float(running_max_ref_ma), 1.0)
        insert_load_ratio_sum = float(current_sum_ma) / max(float(insert_sum_ref_ma), 1.0)
        insert_load_ratio_max = float(current_max_ma) / max(float(insert_max_ref_ma), 1.0)

        guard_max_threshold_ma = max(
            float(insert_max_ref_ma) * 1.55,
            float(running_max_ref_ma) * float(self.load_guard_max_ratio),
            float(self.load_guard_max_abs_ma),
        )
        high_load_max = float(current_max_ma) >= float(guard_max_threshold_ma)
        high_load_sum = float(current_sum_ma) >= max(
            float(insert_sum_ref_ma) * 1.35,
            float(running_sum_ref_ma) * max(1.45, float(self.load_guard_sum_ratio)),
            1.25 * float(self.load_guard_max_abs_ma),
        )
        high_load_ratio = (
            float(load_ratio_sum) >= float(self.load_guard_sum_ratio)
            or float(load_ratio_max) >= float(self.load_guard_max_ratio)
            or float(insert_load_ratio_sum) >= float(self.load_guard_sum_ratio)
            or float(insert_load_ratio_max) >= float(self.load_guard_max_ratio)
        )
        high_load = bool(high_load_max or high_load_sum or high_load_ratio)
        progress_collapsed = (
            window_command_deg >= float(self.load_min_command_window_deg)
            and window_actual_deg <= float(self.load_stall_progress_deg)
            and window_speed_ratio <= float(self.load_stall_speed_ratio)
        )
        progress_slowed = (
            window_command_deg >= float(self.load_min_command_window_deg)
            and (
                window_actual_deg <= max(float(self.load_stall_progress_deg) * 2.0, 0.25 * window_command_deg)
                or window_speed_ratio <= float(self.load_guard_speed_ratio)
            )
        )
        startup_motion_collapsed = (
            command_progress_deg >= max(2.0, float(self.load_min_command_window_deg))
            and (
                total_tracking_ratio <= 0.35
                or (
                    window_command_deg >= float(self.load_min_command_window_deg)
                    and window_speed_ratio <= max(float(self.load_stall_speed_ratio), 0.22)
                    and window_actual_deg <= max(
                        float(self.load_confirm_progress_deg),
                        0.30 * float(window_command_deg),
                    )
                )
            )
        )
        tracking_collapsed = bool(
            total_tracking_ratio <= 0.78
            or (
                window_command_deg >= float(self.load_min_command_window_deg)
                and window_actual_deg <= max(float(self.load_confirm_progress_deg), 0.45 * float(window_command_deg))
                and window_speed_ratio <= 0.60
            )
        )
        startup_stall = (
            not bool(motion_primed)
            and bool(high_load)
            and bool(startup_motion_collapsed)
            and command_actual_lag_deg >= float(startup_lag_limit_deg)
        )
        running_stall = (
            bool(motion_primed)
            and bool(high_load)
            and bool(progress_collapsed)
            and (
                command_actual_lag_deg >= max(1.2, 0.55 * float(lag_limit_deg))
                or bool(tracking_collapsed)
            )
        )
        running_wall = (
            bool(motion_primed)
            and bool(high_load)
            and command_actual_lag_deg >= max(2.2, float(lag_limit_deg))
            and (
                window_speed_ratio <= max(float(self.load_guard_speed_ratio), 0.55)
                or bool(tracking_collapsed)
                or bool(progress_collapsed)
            )
            and (
                bool(high_load_max)
                or bool(high_load_sum)
                or load_ratio_max >= max(3.0, float(self.load_confirm_max_ratio))
            )
        )
        guard_slowdown = bool(path_ok and high_load and progress_slowed)
        stall_candidate = bool(startup_stall or running_stall or running_wall)

        if bool(stall_candidate):
            if observer.get("candidate_start_t") is None:
                observer["candidate_start_t"] = float(now)
                observer["candidate_start_cmd_deg"] = float(command_progress_deg)
                observer["candidate_start_actual_deg"] = float(actual_progress_deg)
                observer["candidate_peak_sum_ma"] = float(current_sum_ma)
                observer["candidate_peak_max_ma"] = float(current_max_ma)
            else:
                observer["candidate_peak_sum_ma"] = max(
                    float(observer.get("candidate_peak_sum_ma", current_sum_ma)),
                    float(current_sum_ma),
                )
                observer["candidate_peak_max_ma"] = max(
                    float(observer.get("candidate_peak_max_ma", current_max_ma)),
                    float(current_max_ma),
                )
        elif bool(tracking_good) or not bool(high_load):
            observer["candidate_start_t"] = None
            observer["candidate_start_cmd_deg"] = 0.0
            observer["candidate_start_actual_deg"] = 0.0
            observer["candidate_peak_sum_ma"] = float(current_sum_ma)
            observer["candidate_peak_max_ma"] = float(current_max_ma)

        candidate_start_t = observer.get("candidate_start_t")
        candidate_elapsed_s = (
            0.0 if candidate_start_t is None else max(0.0, float(now) - float(candidate_start_t))
        )
        candidate_command_deg = max(
            0.0,
            float(command_progress_deg) - float(observer.get("candidate_start_cmd_deg", command_progress_deg)),
        )
        candidate_actual_deg = max(
            0.0,
            float(actual_progress_deg) - float(observer.get("candidate_start_actual_deg", actual_progress_deg)),
        )
        candidate_peak_sum_ma = max(float(observer.get("candidate_peak_sum_ma", current_sum_ma)), 1.0)
        candidate_peak_max_ma = max(float(observer.get("candidate_peak_max_ma", current_max_ma)), 1.0)
        load_not_falling = (
            float(current_sum_ma) >= 0.82 * float(candidate_peak_sum_ma)
            or float(current_max_ma) >= 0.82 * float(candidate_peak_max_ma)
        )
        confirm_load = (
            float(load_ratio_sum) >= float(self.load_confirm_sum_ratio)
            or float(load_ratio_max) >= float(self.load_confirm_max_ratio)
            or float(insert_load_ratio_sum) >= float(self.load_confirm_sum_ratio)
            or float(insert_load_ratio_max) >= float(self.load_confirm_max_ratio)
            or float(current_max_ma) >= float(self.load_guard_max_abs_ma)
        )
        immediate_wall = bool(
            startup_stall
            or (
                running_wall
                and (
                    bool(high_load_max)
                    or bool(high_load_sum)
                    or load_ratio_max >= 1.4 * float(self.load_confirm_max_ratio)
                )
            )
        )
        tightened = bool(
            bool(confirm_load)
            and (
                bool(immediate_wall)
                or (
                    candidate_start_t is not None
                    and candidate_elapsed_s >= float(self.load_confirm_window_s)
                    and candidate_command_deg >= float(self.load_min_command_window_deg)
                    and candidate_actual_deg <= float(self.load_confirm_progress_deg)
                    and bool(load_not_falling)
                )
            )
        )

        if tightened:
            observer_state = "tightened_confirmed"
        elif protected_recovery:
            observer_state = "protected_recovery"
        elif startup_stall:
            observer_state = "startup_stall"
        elif running_wall:
            observer_state = "running_wall"
        elif running_stall:
            observer_state = "running_stall"
        elif guard_slowdown:
            observer_state = "guard_slowdown"
        elif high_load:
            observer_state = "loaded_running"
        else:
            observer_state = "free_running"

        return {
            "load_observer_state": str(observer_state),
            "path_locked_ok": bool(path_ok),
            "protected_recovery": bool(protected_recovery),
            "rm_protection_edge": bool(protected_recovery),
            "insert_sum_ref_ma": float(insert_sum_ref_ma),
            "insert_max_ref_ma": float(insert_max_ref_ma),
            "detect_sum_ref_ma": float(running_sum_ref_ma),
            "detect_max_ref_ma": float(running_max_ref_ma),
            "current_sum_delta_ma": float(current_sum_ma - running_sum_ref_ma),
            "current_max_delta_ma": float(current_max_ma - running_max_ref_ma),
            "load_ratio_sum": float(load_ratio_sum),
            "load_ratio_max": float(load_ratio_max),
            "insert_load_ratio_sum": float(insert_load_ratio_sum),
            "insert_load_ratio_max": float(insert_load_ratio_max),
            "load_guard_max_threshold_ma": float(guard_max_threshold_ma),
            "high_load": bool(high_load),
            "high_load_max": bool(high_load_max),
            "high_load_sum": bool(high_load_sum),
            "high_load_ratio": bool(high_load_ratio),
            "guard_slowdown": bool(guard_slowdown),
            "stall_candidate": bool(stall_candidate),
            "startup_stall": bool(startup_stall),
            "startup_motion_collapsed": bool(startup_motion_collapsed),
            "running_stall": bool(running_stall),
            "running_wall": bool(running_wall),
            "progress_collapsed": bool(progress_collapsed),
            "tracking_collapsed": bool(tracking_collapsed),
            "motion_primed": bool(motion_primed),
            "tracking_good": bool(tracking_good),
            "command_actual_lag_deg": float(command_actual_lag_deg),
            "actual_to_command_ratio": float(total_tracking_ratio),
            "load_window_elapsed_s": float(window_elapsed_s),
            "load_window_command_deg": float(window_command_deg),
            "load_window_actual_deg": float(window_actual_deg),
            "theta_speed_ratio": float(window_speed_ratio),
            "candidate_active": bool(candidate_start_t is not None),
            "candidate_elapsed_s": float(candidate_elapsed_s),
            "candidate_command_deg": float(candidate_command_deg),
            "candidate_actual_deg": float(candidate_actual_deg),
            "candidate_peak_sum_ma": float(candidate_peak_sum_ma),
            "candidate_peak_max_ma": float(candidate_peak_max_ma),
            "tightened": bool(tightened),
            "tightened_mode": (
                "startup_stall"
                if bool(tightened and startup_stall)
                else (
                    "running_wall"
                    if bool(tightened and running_wall)
                    else ("running_stall" if bool(tightened) else "")
                )
            ),
            "next_speed_scale": (
                float(self.load_slowdown_scale)
                if observer_state in ["guard_slowdown", "startup_stall", "running_stall", "running_wall"]
                else 1.0
            ),
        }

    def _append_orbit_history(
        self,
        geometry,
        sample,
        theta_origin,
        theta_cmd,
        command_progress_deg,
        actual_progress_deg,
        q_target_deg=None,
        logical_pose=None,
        history_kind="sample",
    ):
        signals = sample.get("signals", {}) if isinstance(sample, dict) else {}
        q_actual_deg = signals.get("joint_positions_deg", [])
        if not isinstance(q_actual_deg, (list, tuple)) or not q_actual_deg:
            return
        entry = {
            "timestamp": float(time.time()),
            "theta_origin": float(theta_origin),
            "theta_est": float(sample.get("theta_est", theta_origin)),
            "theta_cmd": float(theta_cmd),
            "command_progress_deg": float(command_progress_deg),
            "actual_progress_deg": float(actual_progress_deg),
            "q_actual_deg": [float(value) for value in q_actual_deg],
            "q_target_deg": (
                [float(value) for value in q_target_deg]
                if isinstance(q_target_deg, (list, tuple))
                else None
            ),
            "q_replay_deg": (
                [float(value) for value in q_target_deg]
                if isinstance(q_target_deg, (list, tuple))
                else [float(value) for value in q_actual_deg]
            ),
            "history_kind": str(history_kind),
            "logical_pose": (
                [float(value) for value in logical_pose[:6]]
                if self._valid_pose6(logical_pose)
                else None
            ),
            "pose_curr": (
                [float(value) for value in sample.get("pose_curr", [])[:6]]
                if self._valid_pose6(sample.get("pose_curr"))
                else None
            ),
            "path_locked_ok": bool(self._load_path_ok(sample)),
            "current_sum_ma": float(signals.get("current_sum", 0.0)),
            "current_max_ma": float(signals.get("current_max", 0.0)),
            "currents_ma": [float(value) for value in signals.get("currents", [])],
        }
        history = self.last_orbit_history if isinstance(self.last_orbit_history, list) else []
        history.append(entry)
        cutoff_progress = max(float(actual_progress_deg), float(command_progress_deg)) - float(
            self.orbit_history_max_deg
        )
        history = [
            item
            for item in history
            if max(
                float(item.get("actual_progress_deg", 0.0)),
                float(item.get("command_progress_deg", 0.0)),
            )
            + 1e-6
            >= cutoff_progress
        ]
        if len(history) > 800:
            history = history[-800:]
        self.last_orbit_history = history

    def _run_continuous_orbit(self, geometry, stop_policy, target_turn_deg=None, theta_start=0.0):
        motion_sign = 1.0 if float(geometry["sign"]) >= 0.0 else -1.0
        theta_origin = float(theta_start)
        self.last_orbit_history = []
        self.last_orbit_geometry = dict(geometry)
        if self.arm is None:
            theta_curr = float(theta_start)
            target_deg = 180.0 if target_turn_deg is None else max(0.0, float(target_turn_deg))
            while abs(math.degrees(theta_curr - float(theta_start))) + 1e-6 < float(target_deg):
                remaining_deg = max(0.0, float(target_deg) - abs(math.degrees(theta_curr - float(theta_start))))
                step_deg = min(
                    float(self.orbit_tangent_speed_deg_s) * float(self.orbit_control_period_s),
                    float(remaining_deg),
                )
                theta_curr += float(motion_sign) * math.radians(float(step_deg))
                logical_pose = self._build_pose_at_theta(geometry, theta_curr)
                self.last_target_pose = [float(v) for v in logical_pose[:6]]
                self.last_target_sdk_pose = [float(v) for v in logical_pose[:6]]
                time.sleep(min(0.01, float(self.orbit_control_period_s)))
            stop_reason = "fixed_turn_completed" if target_turn_deg is not None else "tightened"
            return True, stop_reason, {
                "stop_reason": str(stop_reason),
                "progress_deg": float(abs(math.degrees(theta_curr - float(theta_start)))),
                "theta_end": float(theta_curr),
                "path_controller": "continuous_history",
            }

        q_start_deg, joint_msg = self._read_current_joint_positions_deg()
        if q_start_deg is None:
            return False, f"orbit missing joint seed: {joint_msg}", {
                "stop_reason": "orbit_state_unavailable",
                "progress_deg": 0.0,
                "theta_end": float(theta_start),
            }

        q_anchor_deg = [float(value) for value in q_start_deg]
        theta_est = float(theta_start)
        theta_cmd = float(theta_start)
        q_plan_seed_deg = [float(value) for value in q_start_deg]
        last_sample_t = time.time()
        last_actual_progress_deg = 0.0
        command_progress_deg = 0.0
        last_commanded_speed_deg_s = float(self.orbit_tangent_speed_deg_s)
        observer = self._new_load_observer_state() if stop_policy == "tighten_detect" else None
        observer_meta = None
        speed_scale = 1.0
        cycle_index = 0
        target_deg = None if target_turn_deg is None else max(0.0, float(target_turn_deg))

        while True:
            cycle_start_t = time.time()
            sample = self._sample_orbit_state(geometry, theta_est)
            signals = sample["signals"]
            theta_est = float(sample["theta_est"])
            actual_progress_deg = self._orbit_progress_deg(geometry, theta_est, theta_origin)
            dt = max(1e-3, float(cycle_start_t) - float(last_sample_t))
            actual_speed_deg_s = max(0.0, float(actual_progress_deg - last_actual_progress_deg) / dt)
            commanded_speed_deg_s = max(1e-6, float(last_commanded_speed_deg_s))
            speed_ratio = (
                1.0 if commanded_speed_deg_s <= 1e-6 else float(actual_speed_deg_s) / float(commanded_speed_deg_s)
            )
            last_sample_t = float(cycle_start_t)
            last_actual_progress_deg = float(actual_progress_deg)
            self._append_orbit_history(
                geometry,
                sample,
                theta_origin,
                theta_cmd,
                command_progress_deg,
                actual_progress_deg,
                q_target_deg=q_plan_seed_deg,
                logical_pose=self.last_target_pose,
            )

            rm_protection_active = self._is_rm_protection(signals)
            if stop_policy == "tighten_detect":
                observer_meta = self._update_load_observer(
                    observer,
                    signals,
                    command_progress_deg,
                    actual_progress_deg,
                    cycle_start_t,
                    sample,
                )
                speed_scale = float(observer_meta.get("next_speed_scale", 1.0))
                rm_protection_active = bool(rm_protection_active or observer_meta.get("protected_recovery", False))

            if bool(rm_protection_active):
                self._safe_slow_stop()
                self._clear_rm_motion_errors()
                self._update_last_target_from_current_pose()
                return False, "orbit hard fault", {
                    "stop_reason": "orbit_hard_fault",
                    "progress_deg": float(actual_progress_deg),
                    "command_progress_deg": float(command_progress_deg),
                    "theta_end": float(theta_est),
                    "theta_speed_deg_s": float(actual_speed_deg_s),
                    "theta_speed_ratio": float(speed_ratio),
                    "path_controller": "continuous_history",
                    "rm_protection_edge": True,
                    "orbit_issue": "rm_protection_signal",
                    **(observer_meta or {}),
                }

            if stop_policy == "tighten_detect":
                if bool(observer_meta.get("tightened", False)):
                    stop_settle_meta = self._capture_stop_state(min_wait_s=0.12, max_wait_s=0.45)
                    stop_msg = (
                        f"tightened: progress={actual_progress_deg:.2f}deg "
                        f"cmd={command_progress_deg:.2f}deg "
                        f"load_ratio={observer_meta['load_ratio_sum']:.2f}/{observer_meta['load_ratio_max']:.2f} "
                        f"window_speed_ratio={observer_meta['theta_speed_ratio']:.2f}"
                    )
                    return True, stop_msg, {
                        "stop_reason": "tightened",
                        "progress_deg": float(actual_progress_deg),
                        "command_progress_deg": float(command_progress_deg),
                        "theta_end": float(theta_est),
                        "theta_speed_deg_s": float(actual_speed_deg_s),
                        "theta_speed_ratio": float(observer_meta.get("theta_speed_ratio", speed_ratio)),
                        "path_controller": "continuous_history",
                        **observer_meta,
                        **stop_settle_meta,
                    }

            if stop_policy == "fixed_turn" and target_deg is not None:
                if actual_progress_deg + 1e-6 >= float(target_deg):
                    stop_settle_meta = self._capture_stop_state(min_wait_s=0.1, max_wait_s=0.4)
                    return True, f"fixed-turn completed: {actual_progress_deg:.1f}deg", {
                        "stop_reason": "fixed_turn_completed",
                        "progress_deg": float(actual_progress_deg),
                        "command_progress_deg": float(command_progress_deg),
                        "theta_end": float(theta_est),
                        "theta_speed_deg_s": float(actual_speed_deg_s),
                        "theta_speed_ratio": float(speed_ratio),
                        "path_controller": "continuous_history",
                        **stop_settle_meta,
                    }

            step_nominal_deg = max(
                0.05,
                float(self.orbit_tangent_speed_deg_s)
                * float(self.orbit_control_period_s)
                * max(0.10, float(speed_scale)),
            )
            if target_deg is not None:
                remaining_deg = max(0.0, float(target_deg) - float(actual_progress_deg))
                if remaining_deg <= 1e-6:
                    sleep_s = max(0.0, float(self.orbit_control_period_s) - (time.time() - cycle_start_t))
                    if sleep_s > 1e-4:
                        time.sleep(float(sleep_s))
                    continue
                step_nominal_deg = min(float(step_nominal_deg), float(remaining_deg))
            plan, plan_msg = self._plan_locked_orbit_step(
                geometry,
                q_plan_seed_deg,
                q_anchor_deg,
                theta_cmd,
                float(motion_sign) * float(step_nominal_deg),
                float(self.orbit_control_period_s),
            )
            if plan is None:
                q_retry_deg, _ = self._read_current_joint_positions_deg()
                if q_retry_deg is not None:
                    q_plan_seed_deg = [float(value) for value in q_retry_deg]
                theta_cmd = float(theta_est)
                rm_fault_active = (
                    self._signals_have_arm_error(signals, "4109")
                    or self._signals_have_arm_error(signals, "4116")
                )
                if bool(rm_fault_active):
                    self._safe_slow_stop()
                    self._clear_rm_motion_errors()
                    self._update_last_target_from_current_pose()
                    return False, "orbit hard fault", {
                        "stop_reason": "orbit_hard_fault",
                        "progress_deg": float(actual_progress_deg),
                        "command_progress_deg": float(command_progress_deg),
                        "theta_end": float(theta_est),
                        "theta_speed_deg_s": float(actual_speed_deg_s),
                        "theta_speed_ratio": float(speed_ratio),
                        "path_controller": "continuous_history",
                        "rm_protection_edge": True,
                        "orbit_issue": str(plan_msg or "orbit_step_plan_failed"),
                        **(observer_meta or {}),
                    }

                poll_extra = {
                    "theta_est_rad": float(theta_est),
                    "theta_target_rad": float(theta_cmd),
                    "progress_deg": float(actual_progress_deg),
                    "command_progress_deg": float(command_progress_deg),
                    "theta_speed_deg_s": float(actual_speed_deg_s),
                    "theta_speed_ratio": float(speed_ratio),
                    "joint_follow_mode": "plan_retry",
                    "radius_est_m": sample.get("radius_est"),
                    "cycle_index": int(cycle_index),
                    "stop_policy": str(stop_policy),
                    "path_controller": "continuous_history",
                    "speed_scale": float(speed_scale),
                    "history_points": int(len(self.last_orbit_history)),
                    "orbit_issue": str(plan_msg or "orbit_step_plan_failed"),
                }
                if observer_meta is not None:
                    poll_extra.update(observer_meta)
                self.record_monitor_snapshot("orbit_poll", signals=signals, extra=poll_extra)
                sleep_s = max(0.0, float(self.orbit_control_period_s) - (time.time() - cycle_start_t))
                if sleep_s > 1e-4:
                    time.sleep(float(sleep_s))
                continue

            ret_send, send_mode = self._send_joint_follow_target(plan["q_target_deg"])
            if ret_send != 0:
                fail_signals = self._read_monitor_signals(force_diag=True)
                rm_fault_active = (
                    self._signals_have_arm_error(fail_signals, "4109")
                    or self._signals_have_arm_error(fail_signals, "4116")
                )
                if bool(rm_fault_active):
                    self._safe_slow_stop()
                    self._clear_rm_motion_errors()
                    self._update_last_target_from_current_pose()
                    return False, "orbit hard fault", {
                        "stop_reason": "orbit_hard_fault",
                        "progress_deg": float(actual_progress_deg),
                        "command_progress_deg": float(command_progress_deg),
                        "theta_end": float(theta_est),
                        "theta_speed_deg_s": float(actual_speed_deg_s),
                        "theta_speed_ratio": float(speed_ratio),
                        "send_mode": str(send_mode),
                        "rm_protection_edge": True,
                        "orbit_issue": str(send_mode),
                        "path_controller": "continuous_history",
                        **(observer_meta or {}),
                    }

                poll_extra = {
                    "theta_est_rad": float(theta_est),
                    "theta_target_rad": float(plan["theta_target"]),
                    "progress_deg": float(actual_progress_deg),
                    "command_progress_deg": float(command_progress_deg),
                    "joint_margin_deg": plan.get("joint_margin_deg"),
                    "joint_step_peak_deg": plan.get("joint_step_peak_deg"),
                    "accepted_step_deg": plan.get("accepted_step_deg"),
                    "ik_candidate_count": plan.get("ik_candidate_count"),
                    "radial_error_m": sample.get("radial_error_m"),
                    "axial_error_m": sample.get("axial_error_m"),
                    "orientation_error_deg": sample.get("orientation_error_deg"),
                    "theta_speed_deg_s": float(actual_speed_deg_s),
                    "theta_speed_ratio": float(speed_ratio),
                    "joint_follow_mode": str(send_mode),
                    "radius_est_m": sample.get("radius_est"),
                    "cycle_index": int(cycle_index),
                    "stop_policy": str(stop_policy),
                    "path_controller": "continuous_history",
                    "speed_scale": float(speed_scale),
                    "history_points": int(len(self.last_orbit_history)),
                    "orbit_issue": str(send_mode),
                    "send_failed": True,
                }
                if observer_meta is not None:
                    poll_extra.update(observer_meta)
                self.record_monitor_snapshot("orbit_poll", signals=fail_signals, extra=poll_extra)
                sleep_s = max(0.0, float(self.orbit_control_period_s) - (time.time() - cycle_start_t))
                if sleep_s > 1e-4:
                    time.sleep(float(sleep_s))
                continue

            self.last_target_pose = [float(value) for value in plan["logical_pose"][:6]]
            self.last_target_sdk_pose = [float(value) for value in plan["sdk_pose"][:6]]
            q_plan_seed_deg = [float(value) for value in plan["q_target_deg"]]
            theta_cmd = float(plan["theta_target"])
            command_progress_deg += abs(float(plan["accepted_step_deg"]))
            self._append_orbit_history(
                geometry,
                sample,
                theta_origin,
                theta_cmd,
                command_progress_deg,
                actual_progress_deg,
                q_target_deg=q_plan_seed_deg,
                logical_pose=plan["logical_pose"],
                history_kind="command",
            )
            last_commanded_speed_deg_s = float(plan["accepted_step_deg"]) / max(float(self.orbit_control_period_s), 1e-3)
            cycle_index += 1

            poll_extra = {
                "theta_est_rad": float(theta_est),
                "theta_target_rad": float(plan["theta_target"]),
                "progress_deg": float(actual_progress_deg),
                "command_progress_deg": float(command_progress_deg),
                "joint_margin_deg": plan.get("joint_margin_deg"),
                "joint_step_peak_deg": plan.get("joint_step_peak_deg"),
                "accepted_step_deg": plan.get("accepted_step_deg"),
                "ik_candidate_count": plan.get("ik_candidate_count"),
                "radial_error_m": sample.get("radial_error_m"),
                "axial_error_m": sample.get("axial_error_m"),
                "orientation_error_deg": sample.get("orientation_error_deg"),
                "theta_speed_deg_s": float(actual_speed_deg_s),
                "theta_speed_ratio": float(speed_ratio),
                "joint_follow_mode": str(send_mode),
                "radius_est_m": sample.get("radius_est"),
                "cycle_index": int(cycle_index),
                "stop_policy": str(stop_policy),
                "path_controller": "continuous_history",
                "speed_scale": float(speed_scale),
                "history_points": int(len(self.last_orbit_history)),
            }
            if observer_meta is not None:
                poll_extra.update(observer_meta)
            self.record_monitor_snapshot("orbit_poll", signals=signals, extra=poll_extra)

            sleep_s = max(0.0, float(self.orbit_control_period_s) - (time.time() - cycle_start_t))
            if sleep_s > 1e-4:
                time.sleep(float(sleep_s))

    def _run_generated_reverse_arc(
        self,
        geometry,
        theta_start,
        release_deg,
        release_target_deg,
        released_before_deg=0.0,
    ):
        release_deg = max(0.0, float(release_deg))
        done_tolerance_deg = self._exit_release_done_tolerance_deg(release_target_deg)
        meta = {
            "exit_release_generated_deg": 0.0,
            "exit_release_generated_points": 0,
            "exit_release_generated_done": release_deg <= done_tolerance_deg,
            "exit_release_done_tolerance_deg": float(done_tolerance_deg),
        }
        if release_deg <= done_tolerance_deg:
            meta["exit_release_generated_stop_reason"] = "within_tolerance"
            return True, "generated reverse already within tolerance", meta

        motion_sign = 1.0 if float(geometry["sign"]) >= 0.0 else -1.0
        if self.arm is None:
            theta_end = float(theta_start) - float(motion_sign) * math.radians(float(release_deg))
            pose = self._build_pose_at_theta(geometry, theta_end)
            self.last_target_pose = [float(value) for value in pose[:6]]
            self.last_target_sdk_pose = [float(value) for value in pose[:6]]
            meta.update(
                {
                    "exit_release_generated_deg": float(release_deg),
                    "exit_release_generated_points": 1,
                    "exit_release_generated_done": True,
                    "exit_release_generated_mode": "mock",
                }
            )
            return True, "generated reverse done(mock)", meta

        q_seed_deg, joint_msg = self._read_current_joint_positions_deg()
        if q_seed_deg is None:
            meta["exit_release_generated_stop_reason"] = "missing_joint_seed"
            return False, f"generated reverse missing joint seed: {joint_msg}", meta
        q_seed_deg = [float(value) for value in q_seed_deg]
        q_anchor_deg = q_seed_deg.copy()

        sample = self._sample_orbit_state(geometry, float(theta_start))
        theta_curr = float(sample.get("theta_est", theta_start))
        theta_release_start = float(theta_curr)
        remaining_deg = float(release_deg)
        generated_deg = 0.0
        commanded_deg = 0.0
        sent_count = 0
        last_send_mode = ""
        last_plan_msg = ""

        while remaining_deg > done_tolerance_deg:
            step_deg = min(float(remaining_deg), max(0.12, min(0.55, float(self.orbit_tangent_speed_deg_s) * 0.020)))
            plan, plan_msg = self._plan_locked_orbit_step(
                geometry,
                q_seed_deg,
                q_anchor_deg,
                theta_curr,
                -float(motion_sign) * float(step_deg),
                float(self.orbit_control_period_s),
            )
            last_plan_msg = str(plan_msg)
            if plan is None:
                self._safe_slow_stop()
                meta.update(
                    {
                        "exit_release_generated_done": False,
                        "exit_release_generated_stop_reason": "plan_failed",
                        "exit_release_generated_message": str(plan_msg),
                        "exit_release_generated_deg": float(generated_deg),
                        "exit_release_generated_points": int(sent_count),
                    }
                )
                return False, f"generated reverse plan failed: {plan_msg}", meta

            ret_send, send_mode = self._send_joint_follow_target(plan["q_target_deg"])
            last_send_mode = str(send_mode)
            if ret_send != 0:
                self._safe_slow_stop()
                fail_signals = self._read_monitor_signals(force_diag=True)
                if self._is_rm_protection(fail_signals):
                    self._clear_rm_motion_errors()
                    self._update_last_target_from_current_pose()
                    meta.update(
                        {
                            "exit_release_generated_done": False,
                            "exit_release_generated_stop_reason": "protected_recovery",
                            "exit_release_generated_send_mode": str(send_mode),
                            "exit_release_generated_ret": int(ret_send),
                            "exit_release_generated_deg": float(generated_deg),
                            "exit_release_generated_points": int(sent_count),
                        }
                    )
                    return False, "generated reverse hit RM protection", meta
                meta.update(
                    {
                        "exit_release_generated_done": False,
                        "exit_release_generated_stop_reason": "joint_follow_failed",
                        "exit_release_generated_send_mode": str(send_mode),
                        "exit_release_generated_ret": int(ret_send),
                        "exit_release_generated_deg": float(generated_deg),
                        "exit_release_generated_points": int(sent_count),
                    }
                )
                return False, f"generated reverse failed: {send_mode}", meta

            accepted_deg = abs(float(plan.get("accepted_step_deg", step_deg)))
            commanded_deg += float(accepted_deg)
            theta_curr = float(plan["theta_target"])
            q_seed_deg = [float(value) for value in plan["q_target_deg"]]
            self.last_target_pose = [float(value) for value in plan["logical_pose"][:6]]
            self.last_target_sdk_pose = [float(value) for value in plan["sdk_pose"][:6]]
            sent_count += 1

            time.sleep(max(0.02, float(self.orbit_control_period_s)))
            sample_after = self._sample_orbit_state(geometry, theta_curr)
            signals = sample_after["signals"]
            theta_curr = float(sample_after.get("theta_est", theta_curr))
            q_actual_deg = signals.get("joint_positions_deg", [])
            if isinstance(q_actual_deg, (list, tuple)) and q_actual_deg:
                q_seed_deg = [float(value) for value in q_actual_deg]
            actual_generated_deg = max(
                0.0,
                float(motion_sign) * math.degrees(float(theta_release_start) - float(theta_curr)),
            )
            if sample_after.get("pose_curr") is not None:
                generated_deg = max(float(generated_deg), float(actual_generated_deg))
            else:
                generated_deg = max(float(generated_deg), float(commanded_deg))
            remaining_deg = max(0.0, float(release_deg) - float(generated_deg))
            protected_recovery = (
                self._signals_have_arm_error(signals, "4109")
                or self._signals_have_arm_error(signals, "4116")
            )
            self.record_monitor_snapshot(
                "exit_release_reverse",
                signals=signals,
                force=True,
                extra={
                    "exit_release_method": "generated_reverse",
                    "exit_release_actual_deg": float(released_before_deg + generated_deg),
                    "exit_release_generated_deg": float(generated_deg),
                    "exit_release_target_deg": float(release_target_deg),
                    "exit_release_generated_points": int(sent_count),
                    "joint_follow_mode": str(send_mode),
                    "joint_step_peak_deg": plan.get("joint_step_peak_deg"),
                    "accepted_step_deg": plan.get("accepted_step_deg"),
                },
            )
            if bool(protected_recovery):
                self._safe_slow_stop()
                self._clear_rm_motion_errors()
                self._update_last_target_from_current_pose()
                meta.update(
                    {
                        "exit_release_generated_done": False,
                        "exit_release_generated_stop_reason": "protected_recovery",
                        "exit_release_generated_deg": float(generated_deg),
                        "exit_release_generated_points": int(sent_count),
                    }
                )
                return False, "generated reverse hit RM protection", meta

        self._update_last_target_from_current_pose()
        meta.update(
            {
                "exit_release_generated_deg": float(generated_deg),
                "exit_release_generated_points": int(sent_count),
                "exit_release_generated_done": True,
                "exit_release_generated_send_mode": str(last_send_mode),
                "exit_release_generated_last_plan": str(last_plan_msg),
            }
        )
        return True, "generated reverse done", meta

    def _run_exit_release_arc(self, geometry, theta_stop, release_arc_deg, min_actual_deg=None):
        meta = {
            "exit_release_done": True,
            "exit_release_actual_deg": 0.0,
            "exit_release_target_deg": float(max(0.0, release_arc_deg)),
            "exit_release_method": "history_replay",
        }
        if float(release_arc_deg) <= 1e-6:
            meta["exit_release_stop_reason"] = "no_release_arc"
            return True, "no release arc", meta

        history = [
            entry
            for entry in (self.last_orbit_history if isinstance(self.last_orbit_history, list) else [])
            if isinstance(entry.get("q_actual_deg"), list) and entry.get("q_actual_deg")
        ]
        meta["exit_release_history_points"] = int(len(history))
        theta_origin = float(theta_stop)
        start_progress_deg = 0.0
        if history:
            theta_origin = float(history[-1].get("theta_origin", 0.0))
            start_progress_deg = float(history[-1].get("actual_progress_deg", 0.0))
        sample = self._sample_orbit_state(geometry, float(theta_stop))
        if sample.get("pose_curr") is not None:
            current_progress_deg = self._orbit_progress_deg(geometry, sample["theta_est"], theta_origin)
            if current_progress_deg > 1e-6:
                if history:
                    start_progress_deg = min(
                        max(float(entry.get("actual_progress_deg", 0.0)) for entry in history),
                        float(current_progress_deg),
                    )
                else:
                    start_progress_deg = float(current_progress_deg)
        release_target_deg = float(release_arc_deg)
        min_actual = (
            min(float(release_target_deg), float(self.exit_release_min_actual_deg))
            if min_actual_deg is None
            else min(float(release_target_deg), float(min_actual_deg))
        )
        meta["exit_release_start_progress_deg"] = float(start_progress_deg)
        meta["exit_release_target_deg"] = float(release_target_deg)
        meta["exit_release_min_actual_deg"] = float(min_actual)
        done_tolerance_deg = self._exit_release_done_tolerance_deg(min_actual)
        meta["exit_release_done_tolerance_deg"] = float(done_tolerance_deg)
        if release_target_deg <= 1e-6 or min_actual <= 1e-6:
            meta["exit_release_stop_reason"] = "insufficient_forward_history"
            return True, "no usable release distance", meta

        if not history:
            ok_extra, extra_msg, extra_meta = self._run_generated_reverse_arc(
                geometry,
                float(sample.get("theta_est", theta_stop)),
                float(min_actual),
                release_target_deg,
                released_before_deg=0.0,
            )
            meta.update(extra_meta)
            meta["exit_release_actual_deg"] = float(extra_meta.get("exit_release_generated_deg", 0.0))
            meta["exit_release_replay_points"] = 0
            meta["exit_release_done"] = bool(ok_extra)
            meta["exit_release_stop_reason"] = (
                "generated_reverse_done" if bool(ok_extra) else str(extra_meta.get("exit_release_generated_stop_reason", "generated_reverse_failed"))
            )
            if ok_extra:
                return True, "generated reverse done", meta
            return False, extra_msg, meta

        def select_history_points(require_path_ok):
            selected = []
            last_progress = float(start_progress_deg)
            min_gap_deg = max(0.10, min(0.45, 0.18 * float(release_target_deg)))
            for entry in reversed(history):
                entry_progress = float(entry.get("actual_progress_deg", 0.0))
                if entry_progress >= start_progress_deg - 1e-6:
                    continue
                if bool(require_path_ok) and not bool(entry.get("path_locked_ok", False)):
                    continue
                released = float(start_progress_deg) - float(entry_progress)
                if released + 1e-6 >= float(release_target_deg) or last_progress - entry_progress >= min_gap_deg:
                    selected.append(entry)
                    last_progress = float(entry_progress)
                if released + 1e-6 >= float(release_target_deg):
                    break
            return selected

        selected_points = select_history_points(True)
        selected_release_deg = (
            0.0
            if not selected_points
            else float(start_progress_deg) - float(selected_points[-1].get("actual_progress_deg", start_progress_deg))
        )
        if not selected_points or selected_release_deg + done_tolerance_deg < float(min_actual):
            fallback_points = select_history_points(False)
            fallback_release_deg = (
                0.0
                if not fallback_points
                else float(start_progress_deg)
                - float(fallback_points[-1].get("actual_progress_deg", start_progress_deg))
            )
            if fallback_release_deg > selected_release_deg:
                selected_points = fallback_points
                selected_release_deg = float(fallback_release_deg)
        if not selected_points:
            selected_points = []
        first_replay_step_deg = (
            0.0
            if not selected_points
            else float(start_progress_deg) - float(selected_points[0].get("actual_progress_deg", start_progress_deg))
        )
        meta["exit_release_first_replay_step_deg"] = float(first_replay_step_deg)
        if first_replay_step_deg > max(1.20, 1.35 * float(release_target_deg)):
            meta["exit_release_history_skipped"] = "oversized_first_step"
            selected_points = []

        load_ref_sum_ma = max(1.0, float(history[-1].get("current_sum_ma", 0.0)))
        load_ref_max_ma = max(1.0, float(history[-1].get("current_max_ma", 0.0)))
        released_deg = 0.0
        relieved = False
        sent_count = 0
        last_pose = None
        last_send_mode = ""
        for entry in selected_points:
            ret_send, send_mode = self._send_joint_follow_target(entry["q_actual_deg"])
            last_send_mode = str(send_mode)
            if ret_send != 0:
                self._safe_slow_stop()
                fail_signals = self._read_monitor_signals(force_diag=True)
                if self._is_rm_protection(fail_signals):
                    self._clear_rm_motion_errors()
                    self._update_last_target_from_current_pose()
                    meta.update(
                        {
                            "exit_release_done": False,
                            "exit_release_stop_reason": "protected_recovery",
                            "exit_release_send_mode": str(send_mode),
                            "exit_release_ret": int(ret_send),
                            "exit_release_actual_deg": float(released_deg),
                            "exit_release_replay_points": int(sent_count),
                        }
                    )
                    return False, "release replay hit RM protection", meta
                meta.update(
                    {
                        "exit_release_done": False,
                        "exit_release_stop_reason": "joint_follow_failed",
                        "exit_release_send_mode": str(send_mode),
                        "exit_release_ret": int(ret_send),
                        "exit_release_actual_deg": float(released_deg),
                        "exit_release_replay_points": int(sent_count),
                    }
                )
                return False, f"release replay failed: {send_mode}", meta
            sent_count += 1
            released_deg = max(
                float(released_deg),
                float(start_progress_deg) - float(entry.get("actual_progress_deg", start_progress_deg)),
            )
            if self._valid_pose6(entry.get("pose_curr")):
                last_pose = [float(value) for value in entry["pose_curr"][:6]]
                self.last_target_pose = last_pose.copy()
                sdk_pose, _, _ = self._logical_tcp_to_sdk_pose(last_pose)
                if sdk_pose is not None:
                    self.last_target_sdk_pose = [float(value) for value in sdk_pose[:6]]
            time.sleep(max(0.02, float(self.orbit_control_period_s)))
            signals = self._read_monitor_signals(force_diag=True)
            current_sum_ma = float(signals.get("current_sum", 0.0))
            current_max_ma = float(signals.get("current_max", 0.0))
            protected_recovery = (
                self._signals_have_arm_error(signals, "4109")
                or self._signals_have_arm_error(signals, "4116")
            )
            self.record_monitor_snapshot(
                "exit_release_replay",
                signals=signals,
                force=True,
                extra={
                    "exit_release_method": "history_replay",
                    "exit_release_actual_deg": float(released_deg),
                    "exit_release_target_deg": float(release_target_deg),
                    "exit_release_replay_points": int(sent_count),
                    "exit_release_history_progress_deg": float(entry.get("actual_progress_deg", 0.0)),
                    "joint_follow_mode": str(send_mode),
                },
            )
            if bool(protected_recovery):
                self._safe_slow_stop()
                self._clear_rm_motion_errors()
                self._update_last_target_from_current_pose()
                meta.update(
                    {
                        "exit_release_done": False,
                        "exit_release_stop_reason": "protected_recovery",
                        "exit_release_actual_deg": float(released_deg),
                        "exit_release_replay_points": int(sent_count),
                    }
                )
                return False, "release replay hit RM protection", meta
            if (
                released_deg + done_tolerance_deg >= float(min_actual)
                and current_sum_ma <= float(self.load_current_drop_ratio) * float(load_ref_sum_ma)
                and current_max_ma <= float(self.load_current_drop_ratio) * float(load_ref_max_ma)
            ):
                relieved = True
                break

        if released_deg + done_tolerance_deg < float(min_actual):
            extra_needed_deg = max(0.0, float(min_actual) - float(released_deg))
            extra_theta = float(sample.get("theta_est", theta_stop))
            latest_sample = self._sample_orbit_state(geometry, extra_theta)
            if latest_sample.get("pose_curr") is not None:
                extra_theta = float(latest_sample.get("theta_est", extra_theta))
            ok_extra, extra_msg, extra_meta = self._run_generated_reverse_arc(
                geometry,
                extra_theta,
                extra_needed_deg,
                release_target_deg,
                released_before_deg=released_deg,
            )
            meta.update(extra_meta)
            if not ok_extra:
                meta.update(
                    {
                        "exit_release_done": False,
                        "exit_release_stop_reason": str(
                            extra_meta.get("exit_release_generated_stop_reason", "generated_reverse_failed")
                        ),
                        "exit_release_actual_deg": float(
                            released_deg + float(extra_meta.get("exit_release_generated_deg", 0.0))
                        ),
                        "exit_release_replay_points": int(sent_count),
                    }
                )
                return False, extra_msg, meta
            released_deg += float(extra_meta.get("exit_release_generated_deg", 0.0))

        self._update_last_target_from_current_pose()
        if last_pose is not None and not self._valid_pose6(self.last_target_pose):
            self.last_target_pose = last_pose.copy()
            self.last_target_sdk_pose = last_pose.copy()
        done = bool(released_deg + done_tolerance_deg >= float(min_actual))
        generated_used = float(meta.get("exit_release_generated_deg", 0.0) or 0.0) > 1e-6
        meta.update(
            {
                "exit_release_done": bool(done),
                "exit_release_stop_reason": (
                    "current_relieved"
                    if bool(relieved)
                    else ("history_plus_generated_reverse_done" if bool(generated_used) else "history_replay_done")
                ),
                "exit_release_actual_deg": float(released_deg),
                "exit_release_signed_actual_deg": float(released_deg),
                "exit_release_replay_points": int(sent_count),
                "exit_release_send_mode": str(last_send_mode),
                "exit_release_relieved": bool(relieved),
                "exit_release_load_ref_sum_ma": float(load_ref_sum_ma),
                "exit_release_load_ref_max_ma": float(load_ref_max_ma),
            }
        )
        if not done:
            msg = (
                f"release replay insufficient: {released_deg:.3f}deg < "
                f"{min_actual:.3f}deg (tol={done_tolerance_deg:.3f}deg)"
            )
            meta["exit_release_message"] = msg
            return False, msg, meta
        return True, "release replay done", meta

    def _release_failed_on_protection(self, message, meta):
        text = str(message).lower()
        stop_reason = str(meta.get("exit_release_stop_reason", "")).lower()
        generated_stop_reason = str(meta.get("exit_release_generated_stop_reason", "")).lower()
        return (
            "protection" in text
            or "protected_recovery" in stop_reason
            or "protected_recovery" in generated_stop_reason
        )

    def _execute_protected_exit_fallback(
        self,
        geometry,
        theta_stop,
        retract_normal_xyz,
        retract_distance_m,
        release_arc_deg,
        reason,
    ):
        fallback_release_deg = max(float(self.exit_release_replay_deg), float(release_arc_deg), 0.5)
        meta = {
            "exit_done": False,
            "exit_recovery_used": True,
            "exit_protection_fallback_used": True,
            "exit_protection_fallback_reason": str(reason),
            "exit_protection_release_arc_deg": float(fallback_release_deg),
            "exit_protection_fallback_attempts": 0,
        }
        last_message = ""

        for attempt in range(1, 3):
            prefix = f"exit_protection_attempt_{attempt}"
            meta["exit_protection_fallback_attempts"] = int(attempt)
            meta[f"{prefix}_clear"] = self._clear_rm_motion_errors()
            self._update_last_target_from_current_pose()
            time.sleep(0.05)

            ok_release, release_msg, release_meta = self._run_exit_release_arc(
                geometry,
                theta_stop,
                fallback_release_deg,
                min_actual_deg=fallback_release_deg,
            )
            meta.update(release_meta)
            meta[f"{prefix}_release_done"] = bool(ok_release)
            meta[f"{prefix}_release_message"] = str(release_msg)
            if not ok_release:
                last_message = f"protected fallback release failed: {release_msg}"
                release_protected = self._release_failed_on_protection(release_msg, release_meta)
                meta[f"{prefix}_release_protected"] = bool(release_protected)
                if bool(release_protected):
                    meta[f"{prefix}_release_clear"] = self._clear_rm_motion_errors()
                    self._update_last_target_from_current_pose()
                    time.sleep(0.05)
                    meta["exit_release_partial_ok"] = True
                    meta["exit_release_partial_message"] = str(release_msg)
                else:
                    return False, last_message, meta

            ok_retract, retract_msg = self.retract_from_valve(
                retract_normal_xyz,
                retract_distance_m,
            )
            meta[f"{prefix}_retract_done"] = bool(ok_retract)
            meta[f"{prefix}_retract_message"] = str(retract_msg)
            if ok_retract:
                meta["exit_done"] = True
                meta["exit_release_done"] = bool(ok_release)
                return True, "protected fallback exit done", meta

            last_message = f"protected fallback retract failed: {retract_msg}"
            retract_signals = self._read_monitor_signals(force_diag=True)
            retract_protected = self._is_rm_protection(retract_signals) or "protection" in str(retract_msg).lower()
            meta[f"{prefix}_retract_protected"] = bool(retract_protected)
            if bool(retract_protected):
                meta[f"{prefix}_retract_clear"] = self._clear_rm_motion_errors()
                self._update_last_target_from_current_pose()
                time.sleep(0.05)
                if attempt < 2:
                    continue
            return False, last_message, meta

        return False, last_message or "protected fallback exit failed", meta

    def _execute_orbit_exit(
        self,
        geometry,
        theta_stop,
        retract_normal_xyz,
        retract_distance_m,
        release_arc_deg,
        protected_exit=False,
    ):
        release_arc_deg = max(0.0, float(release_arc_deg))
        retract_distance_m = max(0.0, float(retract_distance_m))
        exit_meta = {
            "exit_done": False,
            "exit_release_arc_deg": float(release_arc_deg),
            "exit_retract_distance_m": float(retract_distance_m),
            "exit_recovery_used": False,
        }

        self._update_last_target_from_current_pose()
        if bool(protected_exit):
            ok_fallback, fallback_msg, fallback_meta = self._execute_protected_exit_fallback(
                geometry,
                theta_stop,
                retract_normal_xyz,
                retract_distance_m,
                release_arc_deg,
                "protected_exit",
            )
            exit_meta.update(fallback_meta)
            return ok_fallback, fallback_msg, exit_meta

        mandatory_release_min_deg = None
        if release_arc_deg > 1e-6:
            mandatory_release_min_deg = float(release_arc_deg)
        def release_min_ready(meta_obj):
            if mandatory_release_min_deg is None:
                return False
            return float(meta_obj.get("exit_release_actual_deg", 0.0) or 0.0) + self._exit_release_done_tolerance_deg(
                mandatory_release_min_deg
            ) >= float(mandatory_release_min_deg)
        ok_release, release_msg, release_meta = self._run_exit_release_arc(
            geometry,
            theta_stop,
            release_arc_deg,
            min_actual_deg=mandatory_release_min_deg,
        )
        exit_meta.update(release_meta)
        if not ok_release:
            if bool(self.exit_recovery_enabled) and self._release_failed_on_protection(release_msg, release_meta):
                ok_fallback, fallback_msg, fallback_meta = self._execute_protected_exit_fallback(
                    geometry,
                    theta_stop,
                    retract_normal_xyz,
                    retract_distance_m,
                    release_arc_deg,
                    "release_protection",
                )
                exit_meta.update(fallback_meta)
                return ok_fallback, fallback_msg, exit_meta
            if release_min_ready(release_meta):
                exit_meta["exit_release_done"] = True
                exit_meta["exit_release_partial_ok"] = True
                exit_meta["exit_release_partial_message"] = str(release_msg)
            else:
                return False, f"release arc failed: {release_msg}", exit_meta

        signals_pre_release = self._read_monitor_signals(force_diag=True)
        exit_meta["exit_pre_retract_current_sum_ma"] = float(signals_pre_release.get("current_sum", 0.0))
        exit_meta["exit_pre_retract_current_max_ma"] = float(signals_pre_release.get("current_max", 0.0))
        exit_meta["exit_release_strategy"] = "reverse_arc_only"

        ok_retract, retract_msg = self.retract_from_valve(
            retract_normal_xyz,
            retract_distance_m,
        )
        if not ok_retract:
            exit_meta["exit_retract_message"] = str(retract_msg)
            retract_signals = self._read_monitor_signals(force_diag=True)
            retract_protected = self._is_rm_protection(retract_signals) or "protection" in str(retract_msg).lower()
            if bool(self.exit_recovery_enabled) and bool(retract_protected):
                ok_fallback, fallback_msg, fallback_meta = self._execute_protected_exit_fallback(
                    geometry,
                    theta_stop,
                    retract_normal_xyz,
                    retract_distance_m,
                    release_arc_deg,
                    "retract_protection",
                )
                exit_meta.update(fallback_meta)
                return ok_fallback, fallback_msg, exit_meta
            return False, retract_msg, exit_meta

        exit_meta["exit_done"] = True
        if not bool(exit_meta.get("exit_release_done", True)):
            return False, str(exit_meta.get("exit_release_message", "release arc failed")), exit_meta
        return True, "orbit exit done", exit_meta

    def _execute_atomic_orbit(
        self,
        geometry,
        stop_policy,
        target_turn_deg,
        retract_normal_xyz,
        retract_distance_m,
    ):
        run_ok, run_msg, run_meta = self._run_continuous_orbit(
            geometry,
            stop_policy,
            target_turn_deg=target_turn_deg,
            theta_start=0.0,
        )
        stop_reason = str(run_meta.get("stop_reason", ""))
        theta_stop = float(run_meta.get("theta_end", 0.0))
        tightened = stop_reason == "tightened"
        fixed_turn_completed = stop_reason == "fixed_turn_completed"
        rm_fault_exit = bool(run_meta.get("rm_protection_edge", False)) or stop_reason == "orbit_hard_fault"
        progress_deg = abs(float(run_meta.get("progress_deg", 0.0) or 0.0))
        release_arc_deg = 0.0
        if tightened or fixed_turn_completed:
            release_arc_deg = float(self.exit_release_replay_deg)
        elif bool(rm_fault_exit):
            release_arc_deg = float(self.exit_release_replay_deg)
        elif progress_deg > 0.30:
            release_arc_deg = min(1.5, max(0.5, float(progress_deg)))

        exit_signals = self._read_monitor_signals(force_diag=True)
        protected_exit = (
            bool(rm_fault_exit)
            or self._signals_have_arm_error(exit_signals, "4109")
            or self._signals_have_arm_error(exit_signals, "4116")
        )
        if bool(protected_exit):
            release_arc_deg = max(float(release_arc_deg), float(self.exit_release_replay_deg))
        exit_ok, exit_msg, exit_meta = self._execute_orbit_exit(
            geometry,
            theta_stop,
            retract_normal_xyz,
            retract_distance_m,
            release_arc_deg,
            protected_exit=bool(protected_exit),
        )
        protected_tightened = bool(
            rm_fault_exit
            and exit_ok
            and progress_deg >= max(2.0, float(self.load_min_command_window_deg))
            and (
                bool(run_meta.get("rm_protection_edge", False))
                or bool(run_meta.get("protected_recovery", False))
                or bool(run_meta.get("high_load", False))
            )
        )
        feedback_meta = {
            "stop_reason": "protected_tightened" if bool(protected_tightened) else str(stop_reason),
            "progress_deg": run_meta.get("progress_deg"),
            "theta_end": run_meta.get("theta_end"),
            "exit_done": bool(exit_meta.get("exit_done", False)),
            "tightened": bool(tightened or protected_tightened),
            "fixed_turn_completed": bool(fixed_turn_completed),
            "protected_recovery": bool(protected_exit),
            "protected_tightened_exit_done": bool(protected_tightened),
            **run_meta,
            **exit_meta,
        }
        feedback_meta["protected_recovery"] = bool(protected_exit)
        if bool(protected_tightened):
            feedback_meta["stop_reason"] = "protected_tightened"
            feedback_meta["tightened"] = True
            feedback_meta["protected_tightened_exit_done"] = True
            return True, "protected tighten and exit done", feedback_meta
        if bool(fixed_turn_completed) and run_ok and exit_ok:
            return True, "fixed-turn and exit done", feedback_meta
        if tightened and run_ok and exit_ok:
            return True, "tighten and exit done", feedback_meta
        if run_ok and exit_ok:
            return False, run_msg, feedback_meta
        if not exit_ok:
            return False, f"{run_msg}; {exit_msg}", feedback_meta
        return False, run_msg, feedback_meta

    def _update_last_target_from_current_pose(self):
        pose_curr, _, pose_msg = self._read_current_tcp_pose()
        if pose_curr is None:
            return None, str(pose_msg)
        self.last_target_pose = [float(v) for v in pose_curr[:6]]
        sdk_pose, _, sdk_msg = self._logical_tcp_to_sdk_pose(self.last_target_pose)
        if sdk_pose is not None:
            self.last_target_sdk_pose = [float(v) for v in sdk_pose[:6]]
        return self.last_target_pose, ("ok" if sdk_pose is not None else str(sdk_msg))

    def _capture_stop_state(self, min_wait_s=0.15, max_wait_s=0.6):
        self._safe_slow_stop()
        stop_settle_meta = self._settle_after_contact_stop(min_wait_s=min_wait_s, max_wait_s=max_wait_s)
        self._update_last_target_from_current_pose()
        return stop_settle_meta

    def _settle_after_contact_stop(self, min_wait_s=0.15, max_wait_s=0.6, pose_eps_m=0.0005):
        if self.arm is None:
            return {
                "post_stop_settle_elapsed_s": 0.0,
                "post_stop_pose_delta_m": 0.0,
                "post_stop_stable_hits": 0,
                "post_stop_current_sum_ma": 0.0,
                "post_stop_current_max_ma": 0.0,
                "post_stop_pose_capture_status": "mock",
            }

        settle_start = time.time()
        pose_prev, _, _ = self._read_current_tcp_pose()
        pose_delta = None
        stable_hits = 0

        while True:
            now = time.time()
            if now - settle_start >= max_wait_s:
                break
            time.sleep(0.05)
            pose_curr, _, _ = self._read_current_tcp_pose()
            if pose_prev is not None and pose_curr is not None:
                pose_delta = self._pose_distance(pose_curr, pose_prev)
                stable_hits = stable_hits + 1 if pose_delta <= pose_eps_m else 0
                pose_prev = pose_curr
            elif pose_curr is not None:
                pose_prev = pose_curr
            if now - settle_start >= min_wait_s and stable_hits >= 2:
                break

        _, pose_capture_status = self._update_last_target_from_current_pose()
        signals = self._read_monitor_signals()
        return {
            "post_stop_settle_elapsed_s": float(time.time() - settle_start),
            "post_stop_pose_delta_m": (None if pose_delta is None else float(pose_delta)),
            "post_stop_stable_hits": int(stable_hits),
            "post_stop_current_sum_ma": float(signals.get("current_sum", 0.0)),
            "post_stop_current_max_ma": float(signals.get("current_max", 0.0)),
            "post_stop_pose_capture_status": str(pose_capture_status),
        }

    def orbit_valve_segmented(
        self,
        center_xyz,
        radius_m,
        direction,
        normal_xyz,
        stop_policy,
        target_turn_deg,
        base_rpy=None,
        retract_normal_xyz=None,
        retract_distance_m=0.05,
    ):
        pose_curr, source, pose_msg = self._read_current_tcp_pose()
        if pose_curr is not None:
            self.last_insert_pose = [float(v) for v in pose_curr[:6]]
            print(f"[rm63b] orbit refresh insert pose source={source} pose={self.last_insert_pose}")
        else:
            print(f"[rm63b] orbit refresh insert pose unavailable: {pose_msg}")

        geometry, geom_msg = self._build_orbit_geometry(center_xyz, radius_m, normal_xyz, direction)
        if geometry is None:
            return False, geom_msg, {"stop_reason": "invalid_orbit_geometry", "exit_done": False}
        insert_rpy = [float(value) for value in self.last_insert_pose[3:6]]
        effective_base_rpy = (
            [float(base_rpy[0]), float(base_rpy[1]), float(base_rpy[2])]
            if base_rpy is not None
            else insert_rpy.copy()
        )
        geometry["follow_rpy"] = insert_rpy.copy()
        geometry["lock_radial"] = [float(value) for value in geometry["u"][:3]]
        base_rpy_delta_deg = self._rotation_distance_deg(insert_rpy, effective_base_rpy)

        policy = str(stop_policy).lower()
        if policy not in ["fixed_turn", "tighten_detect"]:
            policy = str(self.default_stop_policy)

        target_deg = None
        if policy == "fixed_turn":
            try:
                target_deg = max(1.0, float(target_turn_deg))
            except Exception:
                target_deg = max(1.0, float(self.default_target_turn_deg))
        retract_normal = self._vec_normalize(retract_normal_xyz) if retract_normal_xyz is not None else None
        if retract_normal is None:
            return False, "missing or invalid retract normal", {"stop_reason": "invalid_exit_normal", "exit_done": False}

        print(
            "[rm63b] orbit_valve "
            f"center={center_xyz} normal={normal_xyz} radius={geometry['radius']:.4f} "
            f"start_radius={geometry['start_radius']:.4f} axis_offset={geometry['axis_offset']:.4f} "
            f"dir={geometry['resolved_direction']} policy={policy} controller=continuous_history "
            f"lock_delta={base_rpy_delta_deg:.2f}deg"
        )
        self.record_monitor_snapshot(
            "before_action",
            force=True,
            extra={
                "action_label": "orbit_valve",
                "stop_policy": str(policy),
                "direction": str(geometry["resolved_direction"]),
                "radius_m": float(geometry["radius"]),
                "start_radius_m": float(geometry["start_radius"]),
                "requested_radius_m": float(geometry["requested_radius"]),
                "axis_offset_m": float(geometry["axis_offset"]),
                "target_turn_deg": (None if target_deg is None else float(target_deg)),
                "controller_mode": "continuous_history",
                "lock_reference": "insert_pose",
                "base_rpy_delta_deg": float(base_rpy_delta_deg),
                "tangent_speed_deg_s": float(self.orbit_tangent_speed_deg_s),
                "control_period_s": float(self.orbit_control_period_s),
                "retract_distance_m": float(retract_distance_m),
            },
        )
        ok, message, orbit_meta = self._execute_atomic_orbit(
            geometry,
            policy,
            target_deg,
            retract_normal,
            retract_distance_m,
        )
        self.record_monitor_snapshot(
            "after_action",
            force=True,
            extra={
                "action_label": "orbit_valve",
                "stop_policy": str(policy),
                "result": "ok" if ok else "failed",
                "message": message,
                "progress_deg": orbit_meta.get("progress_deg"),
                "controller_mode": "continuous_history",
                **orbit_meta,
            },
        )
        return ok, message, {
            "stop_reason": str(orbit_meta.get("stop_reason", "")),
            "progress_deg": orbit_meta.get("progress_deg"),
            "exit_done": bool(orbit_meta.get("exit_done", False)),
            "tightened": bool(orbit_meta.get("tightened", False)),
            "protected_recovery": bool(orbit_meta.get("protected_recovery", False)),
            "load_observer_state": orbit_meta.get("load_observer_state"),
        }

    def retract_from_valve(self, normal_xyz, retract_distance_m):
        if self.last_target_pose is None:
            return False, "missing last_target_pose"

        n = self._vec_normalize(normal_xyz)
        if n is None:
            return False, f"invalid retract normal: {normal_xyz}"

        target_pose = self.last_target_pose.copy()
        target_pose[0] += float(retract_distance_m) * n[0]
        target_pose[1] += float(retract_distance_m) * n[1]
        target_pose[2] += float(retract_distance_m) * n[2]

        sdk_pose, cmd_frame, resolve_msg = self._logical_tcp_to_sdk_pose(target_pose)
        if sdk_pose is None:
            return False, f"retract pose resolve failed: {resolve_msg}"

        self.record_monitor_snapshot(
            "before_action",
            force=True,
            extra={
                "action_label": "retract",
                "retract_distance_m": float(retract_distance_m),
                "logical_target_pose": target_pose,
                "sdk_target_pose": sdk_pose,
                "cartesian_cmd_frame": str(cmd_frame),
            },
        )

        if self.arm is None:
            self.last_target_pose = [float(v) for v in target_pose[:6]]
            self.last_target_sdk_pose = [float(v) for v in sdk_pose[:6]]
            self.record_monitor_snapshot(
                "after_action",
                force=True,
                extra={"action_label": "retract", "result": "ok", "mode": "mock"},
            )
            return True, "retract done(mock)"

        try:
            ret = self.arm.rm_movel(sdk_pose, self.move_speed_percent, 0, 0, 1)
        except Exception as exc:
            self.record_monitor_snapshot(
                "after_action",
                force=True,
                extra={"action_label": "retract", "result": "exception", "message": str(exc)},
            )
            return False, f"retract exception: {exc}"
        if ret != 0:
            self.record_monitor_snapshot(
                "after_action",
                force=True,
                extra={
                    "action_label": "retract",
                    "result": "failed",
                    "ret": int(ret),
                    "cartesian_cmd_frame": str(cmd_frame),
                },
            )
            return False, f"retract move failed: {ret}"

        self.last_target_pose = [float(v) for v in target_pose[:6]]
        self.last_target_sdk_pose = [float(v) for v in sdk_pose[:6]]
        signals = self._read_monitor_signals(force_diag=True)
        self.record_monitor_snapshot(
            "after_action",
            signals=signals,
            force=True,
            extra={
                "action_label": "retract",
                "result": "ok",
                "cartesian_cmd_frame": str(cmd_frame),
                "logical_target_pose": target_pose,
                "sdk_target_pose": sdk_pose,
                "retract_mode": "smooth",
                "retract_final_distance_m": float(retract_distance_m),
            },
        )
        if self._signals_have_arm_error(signals, "4109") or self._signals_have_arm_error(signals, "4116"):
            self._safe_slow_stop()
            self._clear_rm_motion_errors()
            self._update_last_target_from_current_pose()
            return False, "retract hit RM protection"
        return True, "retract done"
