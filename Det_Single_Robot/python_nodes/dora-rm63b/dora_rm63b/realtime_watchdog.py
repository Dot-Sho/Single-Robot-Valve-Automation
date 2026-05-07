import math
import os
import socket
import threading
import time

import numpy as np


class RealtimeWatchdogMixin:
    def _init_realtime_watchdog_attrs(self):
        self.realtime_watchdog_enabled = str(os.getenv("RM_REALTIME_WATCHDOG_ENABLED", "1")).lower() in [
            "1",
            "true",
            "yes",
        ]
        self.realtime_watchdog_active_stop = str(os.getenv("RM_REALTIME_WATCHDOG_ACTIVE_STOP", "1")).lower() in [
            "1",
            "true",
            "yes",
        ]
        self.realtime_push_configure = str(os.getenv("RM_REALTIME_PUSH_CONFIGURE", "1")).lower() in [
            "1",
            "true",
            "yes",
        ]
        self.realtime_push_target_ip = str(os.getenv("RM_REALTIME_PUSH_TARGET_IP", "auto")).strip()
        self.realtime_push_port = int(os.getenv("RM_REALTIME_PUSH_PORT", "8098"))
        cycle_ms = int(float(os.getenv("RM_REALTIME_PUSH_CYCLE_MS", "10")))
        self.realtime_push_cycle_ms = max(5, int(math.ceil(float(cycle_ms) / 5.0) * 5))
        self.realtime_watchdog_loop_s = max(
            0.005, float(os.getenv("RM_REALTIME_WATCHDOG_LOOP_S", "0.01"))
        )
        self.realtime_watchdog_stale_s = max(
            0.05, float(os.getenv("RM_REALTIME_WATCHDOG_STALE_S", "0.20"))
        )
        self.realtime_watchdog_confirm_s = max(
            0.02, float(os.getenv("RM_REALTIME_WATCHDOG_CONFIRM_S", "0.08"))
        )
        self._realtime_lock = threading.RLock()
        self._realtime_latest = None
        self._realtime_callback_ref = None
        self._realtime_thread = None
        self._realtime_thread_stop = threading.Event()
        self._realtime_orbit_session = None
        self._realtime_orbit_event = None
        self._realtime_slow_stop_sent = False
        self._rm_motion_lock = threading.RLock()
        self._realtime_setup_status = "disabled"
        self._realtime_setup_meta = {}

    def _guess_realtime_target_ip(self):
        target = str(self.realtime_push_target_ip or "").strip()
        if target and target.lower() not in ["auto", "default"]:
            return target, "env"
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                sock.connect((str(self.arm_ip), int(self.arm_port)))
                return str(sock.getsockname()[0]), "auto"
            finally:
                sock.close()
        except Exception as exc:
            return "", f"auto_failed: {exc}"

    def _setup_realtime_watchdog(self):
        if not bool(self.realtime_watchdog_enabled) or self.arm is None:
            return
        try:
            from Robotic_Arm.rm_ctypes_wrap import (
                rm_realtime_arm_state_callback_ptr,
                rm_realtime_push_config_t,
                rm_udp_custom_config_t,
            )
        except Exception as exc:
            self._realtime_setup_status = f"import_failed: {exc}"
            print(f"[rm63b] realtime watchdog disabled: {self._realtime_setup_status}")
            return

        setup_meta = {
            "configure_push": bool(self.realtime_push_configure),
            "target_ip": "",
            "target_ip_source": "",
            "push_port": int(self.realtime_push_port),
            "push_cycle_ms": int(self.realtime_push_cycle_ms),
            "set_realtime_push_ret": None,
            "callback_registered": False,
        }

        if bool(self.realtime_push_configure) and hasattr(self.arm, "rm_set_realtime_push"):
            target_ip, target_source = self._guess_realtime_target_ip()
            setup_meta["target_ip"] = str(target_ip)
            setup_meta["target_ip_source"] = str(target_source)
            if target_ip:
                try:
                    custom_config = rm_udp_custom_config_t(joint_speed=1, arm_current_status=1)
                    config = rm_realtime_push_config_t(
                        cycle=int(self.realtime_push_cycle_ms),
                        enable=True,
                        port=int(self.realtime_push_port),
                        force_coordinate=-1,
                        ip=str(target_ip),
                        custom_config=custom_config,
                    )
                    setup_meta["set_realtime_push_ret"] = int(self.arm.rm_set_realtime_push(config))
                except Exception as exc:
                    setup_meta["set_realtime_push_ret"] = f"exception: {exc}"
            else:
                setup_meta["set_realtime_push_ret"] = "skipped: target_ip_unavailable"

        def _on_realtime_state(state):
            try:
                signals = self._realtime_state_to_signals(state)
            except Exception:
                return
            with self._realtime_lock:
                self._realtime_latest = signals

        try:
            self._realtime_callback_ref = rm_realtime_arm_state_callback_ptr(_on_realtime_state)
            self.arm.rm_realtime_arm_state_call_back(self._realtime_callback_ref)
            setup_meta["callback_registered"] = True
        except Exception as exc:
            setup_meta["callback_registered"] = False
            setup_meta["callback_error"] = str(exc)
            self._realtime_setup_status = f"callback_failed: {exc}"
            self._realtime_setup_meta = dict(setup_meta)
            print(f"[rm63b] realtime watchdog callback failed: {exc}")
            return

        self._realtime_setup_status = "ready"
        self._realtime_setup_meta = dict(setup_meta)
        self._start_realtime_watchdog_thread()
        print(
            "[rm63b] realtime watchdog ready "
            f"target={setup_meta.get('target_ip') or 'existing-config'} "
            f"port={self.realtime_push_port} cycle={self.realtime_push_cycle_ms}ms "
            f"active_stop={self.realtime_watchdog_active_stop}"
        )

    def _start_realtime_watchdog_thread(self):
        if self._realtime_thread is not None and self._realtime_thread.is_alive():
            return
        self._realtime_thread_stop.clear()
        self._realtime_thread = threading.Thread(
            target=self._realtime_watchdog_loop,
            name="rm63b-realtime-watchdog",
            daemon=True,
        )
        self._realtime_thread.start()

    def _realtime_state_to_signals(self, state):
        now = time.time()
        dof = int(self.arm_dof or 6)
        joint_status = getattr(state, "joint_status", None)

        def read_list(obj, name, limit):
            values = getattr(obj, name, []) if obj is not None else []
            try:
                return [float(v) for v in list(values)[:limit]]
            except Exception:
                return []

        currents = [abs(float(v)) for v in read_list(joint_status, "joint_current", dof)]
        joint_positions_deg = read_list(joint_status, "joint_position", dof)
        joint_speeds_deg_s = read_list(joint_status, "joint_speed", dof)
        joint_err_codes = []
        try:
            joint_err_codes = [int(v) for v in list(getattr(joint_status, "joint_err_code", []))[:dof]]
        except Exception:
            joint_err_codes = []

        arm_err = None
        err_obj = getattr(state, "err", None)
        if err_obj is not None:
            try:
                err_len = int(getattr(err_obj, "err_len", 0))
                err_values = list(getattr(err_obj, "err", []))
                arm_err = {
                    "err_len": err_len,
                    "err": [str(int(err_values[idx])) for idx in range(max(0, min(err_len, len(err_values))))],
                }
            except Exception:
                arm_err = None

        tcp_pose = None
        waypoint = getattr(state, "waypoint", None)
        try:
            pos = getattr(waypoint, "position")
            euler = getattr(waypoint, "euler")
            tcp_pose = [
                float(getattr(pos, "x")),
                float(getattr(pos, "y")),
                float(getattr(pos, "z")),
                float(getattr(euler, "rx")),
                float(getattr(euler, "ry")),
                float(getattr(euler, "rz")),
            ]
        except Exception:
            tcp_pose = None

        current_sum = float(sum(currents)) if currents else 0.0
        current_max = float(max(currents)) if currents else 0.0
        max_speed_deg_s = (
            float(max(abs(float(v)) for v in joint_speeds_deg_s))
            if joint_speeds_deg_s
            else 0.0
        )
        dominant_current_joint = None
        dominant_current_ma = 0.0
        if currents:
            dominant_current_joint = int(max(range(len(currents)), key=lambda idx: float(currents[idx]))) + 1
            dominant_current_ma = float(currents[int(dominant_current_joint) - 1])
        dominant_speed_joint = None
        if joint_speeds_deg_s:
            dominant_speed_joint = int(
                max(range(len(joint_speeds_deg_s)), key=lambda idx: abs(float(joint_speeds_deg_s[idx])))
            ) + 1

        signals = {
            "timestamp": float(now),
            "source": "realtime_udp",
            "max_speed": math.radians(float(max_speed_deg_s)),
            "currents": currents,
            "current_sum": current_sum,
            "current_max": current_max,
            "joint_positions_deg": joint_positions_deg,
            "joint_speeds_deg_s": joint_speeds_deg_s,
            "joint_peak_speed_deg_s": float(max_speed_deg_s),
            "dominant_current_joint": dominant_current_joint,
            "dominant_current_ma": float(dominant_current_ma),
            "dominant_speed_joint": dominant_speed_joint,
            "joint_err_codes": joint_err_codes,
            "arm_current_status": int(getattr(state, "arm_current_status", -1)),
            "realtime_err_code": int(getattr(state, "errCode", 0)),
        }
        if arm_err is not None:
            signals["arm_err"] = arm_err
        if tcp_pose is not None:
            signals["tcp_pose"] = tcp_pose
        return signals

    def _latest_realtime_signals(self):
        with self._realtime_lock:
            latest = None if self._realtime_latest is None else dict(self._realtime_latest)
        if latest is None:
            return None
        if time.time() - float(latest.get("timestamp", 0.0)) > float(self.realtime_watchdog_stale_s):
            return None
        return latest

    def _start_orbit_realtime_watchdog(self, geometry, theta_origin, start_signals=None):
        if (
            not bool(self.realtime_watchdog_enabled)
            or self.arm is None
            or self._realtime_thread is None
            or not self._realtime_thread.is_alive()
        ):
            return False
        if start_signals is None:
            start_signals = self._latest_realtime_signals() or self._read_monitor_signals()
        observer = self._new_load_observer_state(signals=start_signals)
        with self._realtime_lock:
            self._realtime_orbit_session = {
                "active": True,
                "geometry": dict(geometry),
                "theta_origin": float(theta_origin),
                "theta_est": float(theta_origin),
                "theta_cmd": float(theta_origin),
                "command_progress_deg": 0.0,
                "observer": observer,
                "started_t": time.time(),
            }
            self._realtime_orbit_event = None
            self._realtime_slow_stop_sent = False
        return True

    def _stop_orbit_realtime_watchdog(self):
        with self._realtime_lock:
            self._realtime_orbit_session = None
            self._realtime_orbit_event = None
            self._realtime_slow_stop_sent = False

    def _update_orbit_realtime_watchdog_command(self, theta_cmd, command_progress_deg):
        with self._realtime_lock:
            session = self._realtime_orbit_session
            if not isinstance(session, dict):
                return
            session["theta_cmd"] = float(theta_cmd)
            session["command_progress_deg"] = float(command_progress_deg)

    def _consume_orbit_realtime_watchdog_event(self):
        with self._realtime_lock:
            event = self._realtime_orbit_event
            self._realtime_orbit_event = None
            if event is not None:
                self._realtime_orbit_session = None
                self._realtime_slow_stop_sent = False
        if event is None:
            return None
        return dict(event)

    def _has_orbit_realtime_watchdog_event(self):
        with self._realtime_lock:
            return self._realtime_orbit_session is not None and self._realtime_orbit_event is not None

    def _realtime_watchdog_loop(self):
        while not self._realtime_thread_stop.is_set():
            time.sleep(float(self.realtime_watchdog_loop_s))
            event = None
            should_stop = False
            with self._realtime_lock:
                session = self._realtime_orbit_session
                latest = self._realtime_latest
                if (
                    isinstance(session, dict)
                    and bool(session.get("active", False))
                    and isinstance(latest, dict)
                    and self._realtime_orbit_event is None
                    and time.time() - float(latest.get("timestamp", 0.0)) <= float(self.realtime_watchdog_stale_s)
                ):
                    event = self._evaluate_orbit_realtime_watchdog_locked(session, latest)
                    if event is not None:
                        self._realtime_orbit_event = dict(event)
                        should_stop = bool(self.realtime_watchdog_active_stop and not self._realtime_slow_stop_sent)
                        self._realtime_slow_stop_sent = True
            if should_stop:
                self._safe_slow_stop()

    def _evaluate_orbit_realtime_watchdog_locked(self, session, signals):
        geometry = session.get("geometry")
        if not isinstance(geometry, dict):
            return None
        now = float(signals.get("timestamp", time.time()))
        if self._is_rm_protection(signals):
            return {
                "kind": "protection",
                "watchdog_stop_reason": "watchdog_rm_protection",
                "timestamp": now,
                "rm_protection_edge": True,
                "signals": dict(signals),
            }

        pose_curr = signals.get("tcp_pose")
        if not isinstance(pose_curr, list) or len(pose_curr) < 6:
            return None
        theta_hint = float(session.get("theta_est", session.get("theta_origin", 0.0)))
        theta_raw, radius_est = self._estimate_orbit_theta_from_pose(geometry, pose_curr)
        if theta_raw is None:
            return None
        theta_est = self._unwrap_theta_near_reference(theta_raw, theta_hint)
        session["theta_est"] = float(theta_est)

        point = np.array([float(value) for value in pose_curr[:3]], dtype=np.float64)
        plane_center = np.array(geometry["plane_center"], dtype=np.float64)
        plane_normal = np.array(geometry["n"], dtype=np.float64)
        rel = point - plane_center
        axial_error_m = float(np.dot(rel, plane_normal))
        radial_error_m = None if radius_est is None else float(radius_est - float(geometry["radius"]))
        pose_target = self._build_pose_at_theta(geometry, theta_est)
        orientation_error_deg = self._rotation_distance_deg(pose_curr[3:6], pose_target[3:6])
        sample = {
            "signals": dict(signals),
            "pose_curr": [float(value) for value in pose_curr[:6]],
            "theta_est": float(theta_est),
            "radius_est": (None if radius_est is None else float(radius_est)),
            "radial_error_m": radial_error_m,
            "axial_error_m": float(axial_error_m),
            "orientation_error_deg": float(orientation_error_deg),
        }
        command_progress_deg = float(session.get("command_progress_deg", 0.0))
        actual_progress_deg = self._orbit_progress_deg(
            geometry,
            theta_est,
            float(session.get("theta_origin", 0.0)),
        )
        meta = self._update_load_observer(
            session["observer"],
            signals,
            command_progress_deg,
            actual_progress_deg,
            now,
            sample,
        )
        early_tightened = bool(meta.get("tightened", False))
        if not early_tightened:
            startup_candidate = bool(meta.get("startup_candidate", False))
            confirm_s = (
                max(float(meta.get("candidate_confirm_s", self.load_confirm_window_s)), 0.30)
                if bool(startup_candidate)
                else float(self.realtime_watchdog_confirm_s)
            )
            min_command_deg = (
                max(float(meta.get("candidate_min_command_deg", self.load_min_command_window_deg)), 4.0)
                if bool(startup_candidate)
                else float(self.load_min_command_window_deg)
            )
            early_tightened = bool(
                meta.get("high_load", False)
                and (
                    meta.get("startup_stall", False)
                    or meta.get("running_stall", False)
                    or meta.get("running_wall", False)
                )
                and meta.get("candidate_active", False)
                and float(meta.get("candidate_elapsed_s", 0.0)) >= float(confirm_s)
                and float(meta.get("candidate_command_deg", 0.0)) >= float(min_command_deg)
                and float(meta.get("candidate_actual_deg", 0.0)) <= max(
                    float(self.load_confirm_progress_deg),
                    0.50,
                )
            )
        if not early_tightened:
            return None
        return {
            "kind": "tightened",
            "watchdog_stop_reason": "watchdog_tightened",
            "timestamp": now,
            "progress_deg": float(actual_progress_deg),
            "command_progress_deg": float(command_progress_deg),
            "theta_end": float(theta_est),
            "signals": dict(signals),
            "sample": sample,
            **meta,
            "tightened": True,
            "tightened_mode": "watchdog_tightened",
            "watchdog_stop": True,
            "watchdog_confirm_s": float(self.realtime_watchdog_confirm_s),
        }
