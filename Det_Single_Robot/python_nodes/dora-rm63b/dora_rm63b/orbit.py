import time

from .orbit_exit import OrbitExitMixin
from .orbit_geometry import OrbitGeometryMixin
from .orbit_observer import OrbitObserverMixin
from .orbit_planning import OrbitPlanningMixin


class OrbitMixin(OrbitGeometryMixin, OrbitPlanningMixin, OrbitObserverMixin, OrbitExitMixin):
    def _execute_atomic_orbit(
        self,
        geometry,
        stop_policy,
        target_turn_deg,
        retract_normal_xyz,
        retract_distance_m,
    ):
        try:
            run_ok, run_msg, run_meta = self._run_continuous_orbit(
                geometry,
                stop_policy,
                target_turn_deg=target_turn_deg,
                theta_start=0.0,
            )
        finally:
            self._stop_orbit_realtime_watchdog()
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
            # Debug/test mode: force a known turn angle without load-based tightening detection.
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
