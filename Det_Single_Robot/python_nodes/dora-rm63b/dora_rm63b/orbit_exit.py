import math
import time

class OrbitExitMixin:
    def _exit_release_done_tolerance_deg(self, target_deg):
        target_deg = max(0.0, float(target_deg))
        return max(0.10, min(0.20, 0.005 * target_deg))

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
