import math
import time

class OrbitObserverMixin:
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
            running_wall
            and (
                bool(high_load_max)
                or bool(high_load_sum)
                or load_ratio_max >= 1.4 * float(self.load_confirm_max_ratio)
            )
        )
        startup_candidate = bool(startup_stall and not motion_primed)
        candidate_confirm_s = (
            max(float(self.load_confirm_window_s), 0.30)
            if bool(startup_candidate)
            else float(self.load_confirm_window_s)
        )
        candidate_min_command_deg = (
            max(4.0, 2.5 * float(self.load_min_command_window_deg))
            if bool(startup_candidate)
            else float(self.load_min_command_window_deg)
        )
        tightened = bool(
            bool(confirm_load)
            and (
                bool(immediate_wall)
                or (
                    candidate_start_t is not None
                    and candidate_elapsed_s >= float(candidate_confirm_s)
                    and candidate_command_deg >= float(candidate_min_command_deg)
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
            "startup_candidate": bool(startup_candidate),
            "candidate_confirm_s": float(candidate_confirm_s),
            "candidate_min_command_deg": float(candidate_min_command_deg),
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
