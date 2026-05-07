import json
import math
import os
import time

import numpy as np


from .monitor import MonitorMixin
from .orbit import OrbitMixin
from .pose_math import PoseMathMixin
from .realtime_watchdog import RealtimeWatchdogMixin


class RM63BController(PoseMathMixin, MonitorMixin, RealtimeWatchdogMixin, OrbitMixin):
    def __init__(self):
        self.enable_sdk = str(os.getenv("RM_ENABLE_SDK", "0")).lower() in ["1", "true", "yes"]
        self.arm_ip = os.getenv("RM_ARM_IP", "192.168.1.18")
        self.arm_port = int(os.getenv("RM_ARM_PORT", "8080"))
        self.move_speed_percent = int(os.getenv("RM_MOVE_SPEED_PERCENT", "12"))
        self.orbit_control_period_s = max(0.02, float(os.getenv("RM_ORBIT_CONTROL_PERIOD_S", "0.04")))
        self.orbit_tangent_speed_deg_s = max(
            2.0, float(os.getenv("RM_ORBIT_TANGENT_SPEED_DEG_S", "26.0"))
        )
        self.orbit_joint_guard_deg = max(2.0, float(os.getenv("RM_ORBIT_JOINT_GUARD_DEG", "8.0")))
        self.orbit_max_joint_step_deg = max(0.1, float(os.getenv("RM_ORBIT_MAX_JOINT_STEP_DEG", "0.9")))

        # "fixed_turn" is intentionally kept for future tool/rotation validation.
        self.default_stop_policy = "tighten_detect"
        self.default_target_turn_deg = 180.0
        polarity_text = str(os.getenv("RM_DIRECTION_POLARITY", "1")).strip()
        self.direction_polarity = -1.0 if polarity_text in ["-1", "-1.0"] else 1.0

        self.load_window_s = max(0.15, float(os.getenv("RM_LOAD_OBSERVER_WINDOW_S", "0.28")))
        self.load_confirm_window_s = max(0.12, float(os.getenv("RM_LOAD_CONFIRM_WINDOW_S", "0.24")))
        self.load_min_command_window_deg = max(0.4, float(os.getenv("RM_LOAD_MIN_COMMAND_WINDOW_DEG", "1.2")))
        self.load_stall_progress_deg = max(0.05, float(os.getenv("RM_LOAD_STALL_PROGRESS_DEG", "0.30")))
        self.load_confirm_progress_deg = max(
            float(self.load_stall_progress_deg),
            float(os.getenv("RM_LOAD_CONFIRM_PROGRESS_DEG", "0.40")),
        )
        self.load_stall_speed_ratio = max(0.01, float(os.getenv("RM_LOAD_STALL_SPEED_RATIO", "0.18")))
        self.load_guard_speed_ratio = max(0.05, float(os.getenv("RM_LOAD_GUARD_SPEED_RATIO", "0.25")))
        self.load_guard_max_abs_ma = max(2000.0, float(os.getenv("RM_LOAD_GUARD_MAX_ABS_MA", "8500.0")))
        self.load_guard_sum_ratio = max(1.2, float(os.getenv("RM_LOAD_GUARD_SUM_RATIO", "2.5")))
        self.load_guard_max_ratio = max(1.2, float(os.getenv("RM_LOAD_GUARD_MAX_RATIO", "1.55")))
        self.load_confirm_sum_ratio = max(1.2, float(os.getenv("RM_LOAD_CONFIRM_SUM_RATIO", "2.4")))
        self.load_confirm_max_ratio = max(1.2, float(os.getenv("RM_LOAD_CONFIRM_MAX_RATIO", "1.55")))
        self.load_slowdown_scale = min(
            1.0, max(0.15, float(os.getenv("RM_LOAD_SLOWDOWN_SCALE", "0.35")))
        )
        self.load_baseline_alpha = min(
            0.5, max(0.02, float(os.getenv("RM_LOAD_BASELINE_ALPHA", "0.10")))
        )
        self.load_path_radial_tol_m = max(0.0004, float(os.getenv("RM_LOAD_PATH_RADIAL_TOL_M", "0.0015")))
        self.load_path_axial_tol_m = max(0.0010, float(os.getenv("RM_LOAD_PATH_AXIAL_TOL_M", "0.0060")))
        self.load_path_orientation_tol_deg = max(
            0.10, float(os.getenv("RM_LOAD_PATH_ORIENTATION_TOL_DEG", "0.35"))
        )
        self.load_current_drop_ratio = min(
            0.95, max(0.10, float(os.getenv("RM_LOAD_RELEASE_DROP_RATIO", "0.65")))
        )
        self.orbit_history_max_deg = max(4.0, float(os.getenv("RM_ORBIT_HISTORY_MAX_DEG", "20.0")))
        self.exit_release_replay_deg = max(0.5, float(os.getenv("RM_EXIT_RELEASE_REPLAY_DEG", "7.0")))
        self.exit_recovery_enabled = str(os.getenv("RM_EXIT_RECOVERY_ENABLED", "1")).lower() in [
            "1",
            "true",
            "yes",
        ]
        self.exit_release_min_actual_deg = max(
            0.10, float(os.getenv("RM_EXIT_RELEASE_MIN_ACTUAL_DEG", "0.80"))
        )
        self.monitor_log_path = str(os.getenv("RM_MONITOR_LOG_PATH", "")).strip()
        self.monitor_log_interval_s = 0.05
        self.monitor_diag_interval_s = max(0.05, float(os.getenv("RM_MONITOR_DIAG_INTERVAL_S", "0.12")))
        self.current_log_context = {
            "phase": "idle",
            "task_id": "",
            "action_type": "",
        }
        self.last_monitor_log_t = 0.0
        self.last_monitor_joint_sample = None
        self.last_monitor_diag_t = 0.0
        self.last_monitor_diag = {}

        self.use_manual_tool_frame = str(os.getenv("RM_USE_MANUAL_TOOL_FRAME", "1")).lower() in [
            "1",
            "true",
            "yes",
        ]
        self.tool_name = os.getenv("RM_TOOL_NAME", "rodv1")
        self.tool_length_m = float(os.getenv("RM_TOOL_LENGTH_M", "0.15"))
        self.tool_payload_kg = float(os.getenv("RM_TOOL_PAYLOAD_KG", "0.0"))
        self.tool_com_x_m = float(os.getenv("RM_TOOL_COM_X_M", "0.0"))
        self.tool_com_y_m = float(os.getenv("RM_TOOL_COM_Y_M", "0.0"))
        self.tool_com_z_m = float(os.getenv("RM_TOOL_COM_Z_M", "0.075"))
        self.snapshot_pose_match_tol_m = float(os.getenv("RM_SNAPSHOT_POSE_MATCH_TOL_M", "0.03"))
        self.cartesian_cmd_frame = str(os.getenv("RM_CARTESIAN_CMD_FRAME", "auto")).strip().lower()
        if self.cartesian_cmd_frame not in ["auto", "tool", "end"]:
            print(f"[rm63b] invalid RM_CARTESIAN_CMD_FRAME={self.cartesian_cmd_frame}, fallback to auto")
            self.cartesian_cmd_frame = "auto"

        self.arm = None
        self.arm_dof = 0
        self.rm_pose_t_cls = None
        self.rm_position_t_cls = None
        self.rm_euler_t_cls = None
        self.rm_inverse_kinematics_params_t_cls = None
        self.frozen_frame_name = "flange0"
        self.frozen_flange_pose_base = None
        self.frozen_pose_source = ""
        self.state_pose_frame_guess = "unknown"
        self.last_target_pose = None
        self.last_target_sdk_pose = None
        self.last_insert_pose = None
        self.last_orbit_history = []
        self.last_orbit_geometry = None
        self.joint_min_deg = None
        self.joint_max_deg = None
        self._init_realtime_watchdog_attrs()
        self._prepare_log_sink()
        self._try_init_arm()
        print(
            f"[rm63b] controller initialized, sdk={'on' if self.arm is not None else 'off'} "
            f"exit_release_replay_deg={self.exit_release_replay_deg:.3f} "
            f"orbit_history_max_deg={self.orbit_history_max_deg:.3f}"
        )

    def _try_init_arm(self):
        if not self.enable_sdk:
            return
        try:
            from Robotic_Arm.rm_robot_interface import RoboticArm, rm_frame_t, rm_thread_mode_e
            from Robotic_Arm.rm_ctypes_wrap import (
                rm_euler_t,
                rm_inverse_kinematics_params_t,
                rm_pose_t,
                rm_position_t,
            )

            arm = RoboticArm(rm_thread_mode_e.RM_TRIPLE_MODE_E)
            handle = arm.rm_create_robot_arm(self.arm_ip, self.arm_port, level=3)
            if getattr(handle, "id", -1) == -1:
                print("[rm63b] failed to connect robot arm handle")
                return
            self.arm = arm
            self.arm_dof = int(getattr(arm, "arm_dof", 0) or 0)
            self.rm_pose_t_cls = rm_pose_t
            self.rm_position_t_cls = rm_position_t
            self.rm_euler_t_cls = rm_euler_t
            self.rm_inverse_kinematics_params_t_cls = rm_inverse_kinematics_params_t
            print(f"[rm63b] connected to RM arm {self.arm_ip}:{self.arm_port}")
            self._setup_realtime_watchdog()

            if self.use_manual_tool_frame:
                frame = rm_frame_t(
                    frame_name=self.tool_name,
                    pose=(0.0, 0.0, self.tool_length_m, 0.0, 0.0, 0.0),
                    payload=self.tool_payload_kg,
                    x=self.tool_com_x_m,
                    y=self.tool_com_y_m,
                    z=self.tool_com_z_m,
                )
                ret_set = self.arm.rm_set_manual_tool_frame(frame)
                if ret_set != 0:
                    ret_set = self.arm.rm_update_tool_frame(frame)
                ret_change = self.arm.rm_change_tool_frame(self.tool_name)
                print(
                    f"[rm63b] tool frame setup name={self.tool_name} "
                    f"len={self.tool_length_m:.3f} set={ret_set} change={ret_change}"
                )
            try:
                ret_min, joint_min = self.arm.rm_get_joint_min_pos()
                ret_max, joint_max = self.arm.rm_get_joint_max_pos()
                if ret_min == 0 and ret_max == 0 and isinstance(joint_min, list) and isinstance(joint_max, list):
                    dof = int(self.arm_dof or min(len(joint_min), len(joint_max)))
                    if dof > 0:
                        self.joint_min_deg = [float(v) for v in joint_min[:dof]]
                        self.joint_max_deg = [float(v) for v in joint_max[:dof]]
                        print(
                            "[rm63b] joint limits loaded "
                            f"dof={dof} min={self.joint_min_deg} max={self.joint_max_deg}"
                        )
            except Exception as exc:
                print(f"[rm63b] joint limit query failed: {exc}")
        except Exception as exc:
            print(f"[rm63b] sdk init failed, fallback to mock: {exc}")
            self.arm = None

    def _safe_slow_stop(self):
        if self.arm is None:
            return
        lock = getattr(self, "_rm_motion_lock", None)
        try:
            if lock is None:
                self.arm.rm_set_arm_slow_stop()
            else:
                with lock:
                    self.arm.rm_set_arm_slow_stop()
        except Exception:
            pass

    def _clear_rm_motion_errors(self):
        meta = {
            "clear_system_err_ret": None,
            "clear_joint_err_ret": [],
            "arm_power_state_before": None,
            "arm_power_state_after": None,
        }
        if self.arm is None:
            meta["clear_system_err_ret"] = 0
            return meta
        if hasattr(self.arm, "rm_get_arm_power_state"):
            try:
                ret_power, power_state = self.arm.rm_get_arm_power_state()
                if ret_power == 0:
                    meta["arm_power_state_before"] = int(power_state)
                    if int(power_state) == 0:
                        meta["clear_skipped"] = "arm_power_off"
                        return meta
            except Exception as exc:
                meta["arm_power_state_before"] = f"exception: {exc}"
        try:
            self.arm.rm_set_arm_slow_stop()
        except Exception:
            pass
        if hasattr(self.arm, "rm_clear_system_err"):
            try:
                meta["clear_system_err_ret"] = int(self.arm.rm_clear_system_err())
            except Exception as exc:
                meta["clear_system_err_ret"] = f"exception: {exc}"
        dof = int(self.arm_dof or 6)
        if hasattr(self.arm, "rm_set_joint_clear_err"):
            for joint_idx in range(1, dof + 1):
                try:
                    ret = int(self.arm.rm_set_joint_clear_err(joint_idx))
                except Exception as exc:
                    ret = f"exception: {exc}"
                meta["clear_joint_err_ret"].append(ret)
        time.sleep(0.08)
        if hasattr(self.arm, "rm_get_arm_power_state"):
            try:
                ret_power, power_state = self.arm.rm_get_arm_power_state()
                if ret_power == 0:
                    meta["arm_power_state_after"] = int(power_state)
            except Exception as exc:
                meta["arm_power_state_after"] = f"exception: {exc}"
        return meta

    def _read_current_joint_positions_deg(self):
        if self.arm is None:
            return None, "sdk unavailable"
        try:
            ret_state, state = self.arm.rm_get_current_arm_state()
        except Exception as exc:
            return None, f"rm_get_current_arm_state exception: {exc}"
        if ret_state != 0 or not isinstance(state, dict):
            return None, f"rm_get_current_arm_state failed: {ret_state}"
        joints = state.get("joint") if isinstance(state.get("joint"), list) else None
        if not joints:
            return None, "joint state unavailable"
        dof = int(self.arm_dof or len(joints))
        return [float(v) for v in joints[:dof]], "ok"

    def _joint_limit_margin_deg(self, joint_deg):
        if joint_deg is None or self.joint_min_deg is None or self.joint_max_deg is None:
            return float("inf")
        dof = min(len(joint_deg), len(self.joint_min_deg), len(self.joint_max_deg))
        if dof <= 0:
            return float("inf")
        margins = []
        for idx in range(dof):
            q = float(joint_deg[idx])
            margins.append(q - float(self.joint_min_deg[idx]))
            margins.append(float(self.joint_max_deg[idx]) - q)
        return float(min(margins)) if margins else float("inf")

    def move_to_init_joint(self, joints):
        self.frozen_flange_pose_base = None
        self.frozen_pose_source = ""
        self.state_pose_frame_guess = "unknown"
        self.last_target_pose = None
        self.last_target_sdk_pose = None
        self.last_insert_pose = None
        self.record_monitor_snapshot(
            "before_action",
            force=True,
            extra={"action_label": "init_pose"},
        )
        if self.arm is None:
            print(f"[rm63b] move_to_init_joint(mock) -> {joints}")
            self.frozen_flange_pose_base = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            self.frozen_pose_source = "mock_identity"
            self.record_monitor_snapshot(
                "after_action",
                force=True,
                extra={"action_label": "init_pose", "result": "ok", "mode": "mock"},
            )
            return True, "init pose reached(mock)"

        print(f"[rm63b] move_to_init_joint -> {joints}")
        try:
            ret = self.arm.rm_movej([float(v) for v in joints], self.move_speed_percent, 0, 0, 1)
            if ret == 0:
                _, source, snapshot_msg = self._capture_frozen_flange_pose()
                if self.frozen_flange_pose_base is None:
                    self.record_monitor_snapshot(
                        "after_action",
                        force=True,
                        extra={
                            "action_label": "init_pose",
                            "result": "snapshot_failed",
                            "ret": ret,
                            "message": str(snapshot_msg),
                        },
                    )
                    return False, f"init pose reached but snapshot failed: {snapshot_msg}"
                print(
                    "[rm63b] frozen flange0 snapshot "
                    f"source={source} pose={self.frozen_flange_pose_base}"
                )
            self.record_monitor_snapshot(
                "after_action",
                force=True,
                extra={
                    "action_label": "init_pose",
                    "result": "ok" if ret == 0 else "failed",
                    "ret": ret,
                    "snapshot_source": str(self.frozen_pose_source),
                },
            )
            return ret == 0, f"init pose result={ret}"
        except Exception as exc:
            self.record_monitor_snapshot(
                "after_action",
                force=True,
                extra={"action_label": "init_pose", "result": "exception", "message": str(exc)},
            )
            return False, f"init pose exception: {exc}"

    def move_to_named_pose(self, logical_tcp_pose, action_type):
        logical_tcp_pose = [float(v) for v in logical_tcp_pose[:6]]
        sdk_pose, cmd_frame, resolve_msg = self._logical_tcp_to_sdk_pose(logical_tcp_pose)
        if sdk_pose is None:
            return False, f"{action_type} cartesian resolve failed: {resolve_msg}"
        self.record_monitor_snapshot(
            "before_action",
            force=True,
            extra={
                "action_label": str(action_type),
                "target_pose": logical_tcp_pose,
                "logical_target_pose": logical_tcp_pose,
                "sdk_target_pose": sdk_pose,
                "cartesian_cmd_frame": str(cmd_frame),
                "cartesian_resolve": str(resolve_msg),
            },
        )
        if self.arm is None:
            self.last_target_pose = logical_tcp_pose.copy()
            self.last_target_sdk_pose = sdk_pose.copy()
            if action_type == "insert_pose":
                self.last_insert_pose = logical_tcp_pose.copy()
            print(
                f"[rm63b] move_to_named_pose(mock) action={action_type} "
                f"logical={logical_tcp_pose} sdk={sdk_pose} cmd_frame={cmd_frame}"
            )
            self.record_monitor_snapshot(
                "after_action",
                force=True,
                extra={
                    "action_label": str(action_type),
                    "result": "ok",
                    "mode": "mock",
                    "logical_target_pose": logical_tcp_pose,
                    "sdk_target_pose": sdk_pose,
                    "cartesian_cmd_frame": str(cmd_frame),
                },
            )
            return True, f"{action_type} done(mock)"

        print(
            f"[rm63b] move_to_named_pose action={action_type} "
            f"logical={logical_tcp_pose} sdk={sdk_pose} cmd_frame={cmd_frame}"
        )
        try:
            if action_type == "insert_pose":
                ret = self.arm.rm_movel(sdk_pose, self.move_speed_percent, 0, 0, 1)
            else:
                ret = self.arm.rm_movej_p(sdk_pose, self.move_speed_percent, 0, 0, 1)
            if ret == 0:
                self.last_target_pose = logical_tcp_pose.copy()
                self.last_target_sdk_pose = sdk_pose.copy()
                if action_type == "insert_pose":
                    self.last_insert_pose = logical_tcp_pose.copy()
            self.record_monitor_snapshot(
                "after_action",
                force=True,
                extra={
                    "action_label": str(action_type),
                    "result": "ok" if ret == 0 else "failed",
                    "ret": ret,
                    "logical_target_pose": logical_tcp_pose,
                    "sdk_target_pose": sdk_pose,
                    "cartesian_cmd_frame": str(cmd_frame),
                },
            )
            return ret == 0, f"{action_type} result={ret}"
        except Exception as exc:
            self.record_monitor_snapshot(
                "after_action",
                force=True,
                extra={
                    "action_label": str(action_type),
                    "result": "exception",
                    "message": str(exc),
                    "logical_target_pose": logical_tcp_pose,
                    "sdk_target_pose": sdk_pose,
                    "cartesian_cmd_frame": str(cmd_frame),
                },
            )
            return False, f"{action_type} exception: {exc}"


RM63BControllerSkeleton = RM63BController
