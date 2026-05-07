import math
import time

import numpy as np


class OrbitPlanningMixin:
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
        lock = getattr(self, "_rm_motion_lock", None)
        if lock is None:
            return self._send_joint_follow_target_unlocked(q_target_deg)
        with lock:
            if self._has_orbit_realtime_watchdog_event():
                return -7, "watchdog_stop_latched"
            return self._send_joint_follow_target_unlocked(q_target_deg)

    def _send_joint_follow_target_unlocked(self, q_target_deg):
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
        if stop_policy == "tighten_detect":
            self._start_orbit_realtime_watchdog(geometry, theta_origin)

        def consume_watchdog_result():
            watchdog_event = self._consume_orbit_realtime_watchdog_event()
            if watchdog_event is None:
                return None
            event_meta = dict(watchdog_event)
            for stale_key in (
                "kind",
                "signals",
                "sample",
                "timestamp",
                "progress_deg",
                "command_progress_deg",
                "theta_end",
            ):
                event_meta.pop(stale_key, None)
            if "timestamp" in watchdog_event:
                event_meta["watchdog_timestamp"] = float(watchdog_event.get("timestamp", 0.0))
            event_progress_deg = max(
                float(watchdog_event.get("progress_deg", last_actual_progress_deg)),
                float(last_actual_progress_deg),
            )
            event_command_deg = max(
                float(watchdog_event.get("command_progress_deg", command_progress_deg)),
                float(command_progress_deg),
            )
            event_theta = float(watchdog_event.get("theta_end", theta_est))
            try:
                fresh_sample = self._sample_orbit_state(geometry, theta_est)
                fresh_theta = fresh_sample.get("theta_est")
                if fresh_theta is not None:
                    event_theta = float(fresh_theta)
                    event_progress_deg = max(
                        0.0,
                        self._orbit_progress_deg(geometry, event_theta, theta_origin),
                    )
            except Exception:
                pass
            if str(watchdog_event.get("kind", "")) == "tightened":
                stop_settle_meta = self._capture_stop_state(min_wait_s=0.08, max_wait_s=0.35)
                return True, f"watchdog tightened: {event_progress_deg:.2f}deg", {
                    "stop_reason": "tightened",
                    "progress_deg": float(event_progress_deg),
                    "command_progress_deg": float(event_command_deg),
                    "theta_end": float(event_theta),
                    "path_controller": "continuous_history",
                    "watchdog_stop": True,
                    "watchdog_stop_reason": str(watchdog_event.get("watchdog_stop_reason", "watchdog_tightened")),
                    "tightened_mode": "watchdog_tightened",
                    **event_meta,
                    **stop_settle_meta,
                }
            self._safe_slow_stop()
            self._clear_rm_motion_errors()
            self._update_last_target_from_current_pose()
            return False, "orbit hard fault", {
                "stop_reason": "orbit_hard_fault",
                "progress_deg": float(event_progress_deg),
                "command_progress_deg": float(event_command_deg),
                "theta_end": float(event_theta),
                "path_controller": "continuous_history",
                "rm_protection_edge": True,
                "watchdog_stop": True,
                "watchdog_stop_reason": str(watchdog_event.get("watchdog_stop_reason", "watchdog_rm_protection")),
                "orbit_issue": "watchdog_rm_protection",
                **event_meta,
            }

        while True:
            cycle_start_t = time.time()
            watchdog_result = consume_watchdog_result()
            if watchdog_result is not None:
                return watchdog_result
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

            watchdog_result = consume_watchdog_result()
            if watchdog_result is not None:
                return watchdog_result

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
            watchdog_result = consume_watchdog_result()
            if watchdog_result is not None:
                return watchdog_result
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

            watchdog_result = consume_watchdog_result()
            if watchdog_result is not None:
                return watchdog_result

            self.last_target_pose = [float(value) for value in plan["logical_pose"][:6]]
            self.last_target_sdk_pose = [float(value) for value in plan["sdk_pose"][:6]]
            q_plan_seed_deg = [float(value) for value in plan["q_target_deg"]]
            theta_cmd = float(plan["theta_target"])
            command_progress_deg += abs(float(plan["accepted_step_deg"]))
            self._update_orbit_realtime_watchdog_command(theta_cmd, command_progress_deg)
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
