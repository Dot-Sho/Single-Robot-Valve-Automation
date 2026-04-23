import json
import math
import os
import time

import numpy as np
import pyarrow as pa
from dora import Node


def send_feedback(node, success, action_type, request_id, task_id, message, extra_meta=None):
    metadata = {
        "action_type": action_type,
        "request_id": request_id,
        "task_id": task_id,
        "message": message,
        "timestamp": time.time(),
    }
    if extra_meta:
        metadata.update(extra_meta)
    node.send_output(
        "arm_feedback",
        pa.array([bool(success)]),
        metadata=metadata,
    )


class RM63BControllerSkeleton:
    def __init__(self):
        self.enable_sdk = str(os.getenv("RM_ENABLE_SDK", "0")).lower() in ["1", "true", "yes"]
        self.arm_ip = os.getenv("RM_ARM_IP", "192.168.1.18")
        self.arm_port = int(os.getenv("RM_ARM_PORT", "8080"))
        self.move_speed_percent = int(os.getenv("RM_MOVE_SPEED_PERCENT", "12"))
        self.orbit_max_duration_s = float(os.getenv("RM_ORBIT_MAX_DURATION_S", "60.0"))
        self.orbit_control_period_s = max(0.02, float(os.getenv("RM_ORBIT_CONTROL_PERIOD_S", "0.04")))
        self.orbit_tangent_speed_deg_s = max(
            2.0, float(os.getenv("RM_ORBIT_TANGENT_SPEED_DEG_S", "26.0"))
        )
        self.orbit_joint_guard_deg = max(2.0, float(os.getenv("RM_ORBIT_JOINT_GUARD_DEG", "8.0")))
        self.orbit_max_joint_step_deg = max(0.1, float(os.getenv("RM_ORBIT_MAX_JOINT_STEP_DEG", "0.9")))

        self.default_stop_policy = str(os.getenv("RM_STOP_POLICY", "tighten_detect")).lower()
        if self.default_stop_policy not in ["fixed_turn", "tighten_detect"]:
            self.default_stop_policy = "tighten_detect"
        self.default_target_turn_deg = float(os.getenv("RM_TARGET_TURN_DEG", "10.0"))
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
        self.exit_release_replay_deg = max(0.5, float(os.getenv("RM_EXIT_RELEASE_REPLAY_DEG", "3.0")))
        self.exit_recovery_enabled = str(os.getenv("RM_EXIT_RECOVERY_ENABLED", "1")).lower() in [
            "1",
            "true",
            "yes",
        ]
        self.exit_release_min_actual_deg = max(
            0.10, float(os.getenv("RM_EXIT_RELEASE_MIN_ACTUAL_DEG", "0.80"))
        )
        self.exit_release_visible_ratio = min(
            1.0, max(0.20, float(os.getenv("RM_EXIT_RELEASE_VISIBLE_RATIO", "0.67")))
        )
        self.monitor_log_path = str(os.getenv("RM_MONITOR_LOG_PATH", "")).strip()
        self.monitor_log_interval_s = 0.05
        self.monitor_diag_interval_s = max(0.05, float(os.getenv("RM_MONITOR_DIAG_INTERVAL_S", "0.12")))
        self.monitor_force_poll = str(os.getenv("RM_MONITOR_FORCE_POLL", "1")).lower() in [
            "1",
            "true",
            "yes",
        ]
        self.current_log_context = {
            "phase": "idle",
            "task_id": "",
            "action_type": "",
        }
        self.last_monitor_log_t = 0.0
        self.last_monitor_joint_sample = None
        self.last_monitor_diag_t = 0.0
        self.last_monitor_diag = {}
        self.force_monitor_disabled_reason = ""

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
        self._prepare_log_sink()
        self._try_init_arm()
        print(f"[rm63b] controller initialized, sdk={'on' if self.arm is not None else 'off'}")

    def _orbit_total_timeout_s(self):
        timeout_s = float(self.orbit_max_duration_s)
        return timeout_s if timeout_s > 0.0 else None

    def _prepare_log_sink(self):
        if not self.monitor_log_path:
            return
        parent = os.path.dirname(self.monitor_log_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(self.monitor_log_path, "a", encoding="utf-8") as fp:
            fp.write("")

    def _write_log_record(self, record):
        if not self.monitor_log_path:
            return
        try:
            with open(self.monitor_log_path, "a", encoding="utf-8") as fp:
                fp.write(json.dumps(record, ensure_ascii=True) + "\n")
        except Exception as exc:
            print(f"[rm63b] monitor log write failed: {exc}")

    def set_log_context(self, phase, task_id="", action_type="", extra=None):
        self.current_log_context = {
            "phase": str(phase),
            "task_id": str(task_id or ""),
            "action_type": str(action_type or ""),
        }
        if extra:
            self.current_log_context.update(extra)

    def clear_log_context(self):
        self.current_log_context = {
            "phase": "idle",
            "task_id": "",
            "action_type": "",
        }

    def _round_list(self, values, ndigits=3):
        if not isinstance(values, (list, tuple)):
            return []
        rounded = []
        for value in values:
            try:
                rounded.append(round(float(value), ndigits))
            except Exception:
                rounded.append(value)
        return rounded

    def _sanitize_nested(self, value, ndigits=4):
        if isinstance(value, dict):
            return {str(k): self._sanitize_nested(v, ndigits=ndigits) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._sanitize_nested(v, ndigits=ndigits) for v in value]
        if isinstance(value, (float, int, np.floating, np.integer)):
            return round(float(value), ndigits)
        return value

    def _signals_have_arm_error(self, signals, code):
        arm_err = signals.get("arm_err") if isinstance(signals, dict) else None
        code_text = str(code)

        def contains(value):
            if isinstance(value, dict):
                return any(contains(v) for v in value.values())
            if isinstance(value, (list, tuple, set)):
                return any(contains(v) for v in value)
            try:
                return str(int(float(value))) == code_text
            except Exception:
                return str(value).strip() == code_text

        return bool(contains(arm_err))

    def record_monitor_snapshot(self, sample_kind, signals=None, force=False, extra=None):
        if not self.monitor_log_path:
            return
        now = time.time()
        if not force and now - self.last_monitor_log_t < self.monitor_log_interval_s:
            return

        if signals is None:
            force_diag = bool(force or sample_kind in ["before_action", "after_action", "startup"])
            signals = self._read_monitor_signals(force_diag=force_diag)

        record = {
            "timestamp": now,
            "sample_kind": str(sample_kind),
            "phase": str(self.current_log_context.get("phase", "idle")),
            "task_id": str(self.current_log_context.get("task_id", "")),
            "action_type": str(self.current_log_context.get("action_type", "")),
            "currents_ma": [float(v) for v in signals.get("currents", [])],
            "current_sum_ma": float(signals.get("current_sum", 0.0)),
            "current_max_ma": float(signals.get("current_max", 0.0)),
            "max_speed_rad_s": float(signals.get("max_speed", 0.0)),
            "joint_positions_deg": self._round_list(signals.get("joint_positions_deg", [])),
            "joint_speeds_deg_s": self._round_list(signals.get("joint_speeds_deg_s", [])),
            "joint_peak_speed_deg_s": float(signals.get("joint_peak_speed_deg_s", 0.0)),
            "dominant_current_joint": signals.get("dominant_current_joint"),
            "dominant_current_ma": signals.get("dominant_current_ma"),
            "dominant_speed_joint": signals.get("dominant_speed_joint"),
        }
        optional_signal_fields = [
            "collision_stage",
            "joint_err_flags",
            "joint_brake_states",
            "joint_temperatures_c",
            "joint_voltages_v",
            "joint_en_flags",
            "joint_err_codes",
            "arm_power_state",
            "controller_voltage_v",
            "controller_current_a",
            "controller_temperature_c",
            "controller_system_error",
            "arm_err",
            "force_sensor_available",
            "force_raw",
            "force_zero",
            "force_work_zero",
            "force_tool_zero",
            "force_tool_norm_n",
            "torque_tool_norm_nm",
        ]
        for key in optional_signal_fields:
            if key in signals and signals.get(key) is not None:
                record[key] = signals.get(key)
        for key, value in self.current_log_context.items():
            if key not in record and key not in ["phase", "task_id", "action_type"]:
                record[key] = value
        if extra:
            record.update(extra)

        self._write_log_record(record)
        self.last_monitor_log_t = now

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

    def _read_monitor_diag(self, now, force=False):
        if self.arm is None:
            return {}
        if (
            not force
            and self.last_monitor_diag
            and now - float(self.last_monitor_diag_t) < float(self.monitor_diag_interval_s)
        ):
            return dict(self.last_monitor_diag)

        diag = {}

        try:
            ret_collision, collision_stage = self.arm.rm_get_collision_stage()
            if ret_collision == 0:
                diag["collision_stage"] = int(collision_stage)
        except Exception:
            pass

        try:
            joint_err = self.arm.rm_get_joint_err_flag()
            if isinstance(joint_err, dict) and int(joint_err.get("return_code", -1)) == 0:
                diag["joint_err_flags"] = [int(v) for v in joint_err.get("err_flag", [])]
                diag["joint_brake_states"] = [int(v) for v in joint_err.get("brake_state", [])]
        except Exception:
            pass

        try:
            controller_state = self.arm.rm_get_controller_state()
            if isinstance(controller_state, dict) and int(controller_state.get("return_code", -1)) == 0:
                diag["controller_voltage_v"] = round(float(controller_state.get("voltage", 0.0)), 3)
                diag["controller_current_a"] = round(float(controller_state.get("current", 0.0)), 3)
                diag["controller_temperature_c"] = round(float(controller_state.get("temperature", 0.0)), 3)
                diag["controller_system_error"] = int(controller_state.get("system_error", 0))
        except Exception:
            pass

        if hasattr(self.arm, "rm_get_arm_power_state"):
            try:
                ret_power, power_state = self.arm.rm_get_arm_power_state()
                if ret_power == 0:
                    diag["arm_power_state"] = int(power_state)
            except Exception:
                pass

        try:
            ret_all_state, arm_all_state = self.arm.rm_get_arm_all_state()
            if ret_all_state == 0 and isinstance(arm_all_state, dict):
                diag["joint_temperatures_c"] = self._round_list(arm_all_state.get("joint_temperature", []))
                diag["joint_voltages_v"] = self._round_list(arm_all_state.get("joint_voltage", []))
                diag["joint_en_flags"] = [int(v) for v in arm_all_state.get("joint_en_flag", [])]
                diag["joint_err_codes"] = [int(v) for v in arm_all_state.get("joint_err_code", [])]
                if isinstance(arm_all_state.get("err"), dict):
                    diag["arm_err"] = self._sanitize_nested(arm_all_state.get("err"), ndigits=0)
        except Exception:
            pass

        if self.monitor_force_poll:
            try:
                ret_force, force_data = self.arm.rm_get_force_data()
                force_ok = bool(ret_force == 0 and isinstance(force_data, dict))
                diag["force_sensor_available"] = force_ok
                if force_ok:
                    tool_force = [float(v) for v in force_data.get("tool_zero_force_data", [])[:6]]
                    work_force = [float(v) for v in force_data.get("work_zero_force_data", [])[:6]]
                    raw_force = [float(v) for v in force_data.get("force_data", [])[:6]]
                    zero_force = [float(v) for v in force_data.get("zero_force_data", [])[:6]]
                    diag["force_raw"] = self._round_list(raw_force, ndigits=4)
                    diag["force_zero"] = self._round_list(zero_force, ndigits=4)
                    diag["force_work_zero"] = self._round_list(work_force, ndigits=4)
                    diag["force_tool_zero"] = self._round_list(tool_force, ndigits=4)
                    if len(tool_force) >= 6:
                        diag["force_tool_norm_n"] = round(
                            float(np.linalg.norm(np.array(tool_force[:3], dtype=np.float64))),
                            4,
                        )
                        diag["torque_tool_norm_nm"] = round(
                            float(np.linalg.norm(np.array(tool_force[3:6], dtype=np.float64))),
                            4,
                        )
                else:
                    self.monitor_force_poll = False
                    self.force_monitor_disabled_reason = f"rm_get_force_data ret={ret_force}"
                    print(f"[rm63b] disable force monitor polling: {self.force_monitor_disabled_reason}")
            except Exception:
                diag["force_sensor_available"] = False
                self.monitor_force_poll = False
                self.force_monitor_disabled_reason = "rm_get_force_data exception"
                print(f"[rm63b] disable force monitor polling: {self.force_monitor_disabled_reason}")

        self.last_monitor_diag = dict(diag)
        self.last_monitor_diag_t = float(now)
        return dict(diag)

    def _read_monitor_signals(self, force_diag=False):
        if self.arm is None:
            return {
                "max_speed": 0.0,
                "currents": [],
                "current_sum": 0.0,
                "current_max": 0.0,
                "joint_positions_deg": [],
                "joint_speeds_deg_s": [],
                "joint_peak_speed_deg_s": 0.0,
            }

        now = time.time()
        max_speed = 0.0
        currents = []
        joint_positions_deg = []
        joint_speeds_deg_s = []
        dominant_current_joint = None
        dominant_current_ma = 0.0
        dominant_speed_joint = None
        arm_err = None

        try:
            ret_state, state = self.arm.rm_get_current_arm_state()
            if ret_state == 0:
                if isinstance(state, dict):
                    joints = state.get("joint") if isinstance(state.get("joint"), list) else []
                    if joints:
                        dof = int(self.arm_dof or len(joints))
                        joint_positions_deg = [float(v) for v in joints[:dof]]
                    if isinstance(state.get("err"), dict):
                        arm_err = self._sanitize_nested(state.get("err"), ndigits=0)
        except Exception:
            pass

        if joint_positions_deg:
            prev_sample = self.last_monitor_joint_sample
            if (
                isinstance(prev_sample, dict)
                and isinstance(prev_sample.get("joint_positions_deg"), list)
                and len(prev_sample.get("joint_positions_deg", [])) == len(joint_positions_deg)
            ):
                dt = max(1e-3, float(now) - float(prev_sample.get("timestamp", now)))
                joint_speeds_deg_s = [
                    (float(q_now) - float(q_prev)) / dt
                    for q_now, q_prev in zip(joint_positions_deg, prev_sample["joint_positions_deg"])
                ]
            else:
                joint_speeds_deg_s = [0.0 for _ in joint_positions_deg]
            self.last_monitor_joint_sample = {
                "timestamp": float(now),
                "joint_positions_deg": [float(v) for v in joint_positions_deg],
            }
        max_speed_deg_s = (
            float(max(abs(float(v)) for v in joint_speeds_deg_s))
            if joint_speeds_deg_s
            else 0.0
        )
        max_speed = math.radians(float(max_speed_deg_s))
        if joint_speeds_deg_s:
            dominant_speed_joint = int(
                max(range(len(joint_speeds_deg_s)), key=lambda idx: abs(float(joint_speeds_deg_s[idx])))
            ) + 1

        try:
            ret_current, current_list = self.arm.rm_get_current_joint_current()
            if ret_current == 0 and isinstance(current_list, list):
                currents = [abs(float(v)) for v in current_list]
        except Exception:
            pass

        current_sum = float(sum(currents)) if currents else 0.0
        current_max = float(max(currents)) if currents else 0.0
        if currents:
            dominant_current_joint = int(max(range(len(currents)), key=lambda idx: float(currents[idx]))) + 1
            dominant_current_ma = float(currents[int(dominant_current_joint) - 1])

        signals = {
            "max_speed": max_speed,
            "currents": currents,
            "current_sum": current_sum,
            "current_max": current_max,
            "joint_positions_deg": [float(v) for v in joint_positions_deg],
            "joint_speeds_deg_s": [float(v) for v in joint_speeds_deg_s],
            "joint_peak_speed_deg_s": float(max_speed_deg_s),
            "dominant_current_joint": dominant_current_joint,
            "dominant_current_ma": float(dominant_current_ma),
            "dominant_speed_joint": dominant_speed_joint,
        }
        if arm_err is not None:
            signals["arm_err"] = arm_err
        signals.update(self._read_monitor_diag(now, force=bool(force_diag)))
        return signals

    def _safe_slow_stop(self):
        if self.arm is None:
            return
        try:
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

    def _vec_norm(self, v):
        return math.sqrt(sum(float(x) * float(x) for x in v))

    def _vec_normalize(self, v, eps=1e-9):
        n = self._vec_norm(v)
        if n < eps:
            return None
        return [float(x) / n for x in v]

    def _vec_dot(self, a, b):
        return float(a[0]) * float(b[0]) + float(a[1]) * float(b[1]) + float(a[2]) * float(b[2])

    def _vec_cross(self, a, b):
        return [
            float(a[1]) * float(b[2]) - float(a[2]) * float(b[1]),
            float(a[2]) * float(b[0]) - float(a[0]) * float(b[2]),
            float(a[0]) * float(b[1]) - float(a[1]) * float(b[0]),
        ]

    def _valid_pose6(self, pose):
        return isinstance(pose, (list, tuple)) and len(pose) >= 6

    def _pose_distance(self, pose_a, pose_b):
        pa = np.array([float(v) for v in pose_a[:3]], dtype=np.float64)
        pb = np.array([float(v) for v in pose_b[:3]], dtype=np.float64)
        return float(np.linalg.norm(pa - pb))

    def _pose_debug_text(self, pose):
        if not self._valid_pose6(pose):
            return "None"
        vals = [float(v) for v in pose[:6]]
        return "[" + ", ".join(f"{v:.6f}" for v in vals) + "]"

    def _build_rm_pose(self, pose):
        if self.rm_pose_t_cls is None or self.rm_position_t_cls is None or self.rm_euler_t_cls is None:
            return None
        pose_value = self.rm_pose_t_cls()
        pose_value.position = self.rm_position_t_cls(*[float(v) for v in pose[:3]])
        pose_value.euler = self.rm_euler_t_cls(*[float(v) for v in pose[3:6]])
        return pose_value

    def _tool_pose_to_end_pose(self, tool_pose):
        if self.arm is None:
            return None, "sdk unavailable"
        pose_value = self._build_rm_pose(tool_pose)
        if pose_value is None:
            return None, "rm_pose_t unavailable"
        try:
            pose_end = self.arm.rm_algo_tool2end(pose_value, 1)
            if self._valid_pose6(pose_end):
                return [float(v) for v in pose_end[:6]], "ok"
            return None, "tool2end returned invalid pose"
        except Exception as exc:
            return None, f"tool2end exception: {exc}"

    def _end_pose_to_tool_pose(self, end_pose):
        if self.arm is None:
            return None, "sdk unavailable"
        pose_value = self._build_rm_pose(end_pose)
        if pose_value is None:
            return None, "rm_pose_t unavailable"
        try:
            pose_tool = self.arm.rm_algo_end2tool(pose_value, 1)
            if self._valid_pose6(pose_tool):
                return [float(v) for v in pose_tool[:6]], "ok"
            return None, "end2tool returned invalid pose"
        except Exception as exc:
            return None, f"end2tool exception: {exc}"

    def _fallback_euler_to_rot(self, rpy_rad):
        rx, ry, rz = [float(v) for v in rpy_rad[:3]]
        sx, cx = math.sin(rx), math.cos(rx)
        sy, cy = math.sin(ry), math.cos(ry)
        sz, cz = math.sin(rz), math.cos(rz)
        rx_mat = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
        ry_mat = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
        rz_mat = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        return rz_mat @ ry_mat @ rx_mat

    def _fallback_rot_to_euler(self, rot):
        rot = np.array(rot, dtype=np.float64).reshape((3, 3))
        sy = -float(rot[2, 0])
        sy = max(-1.0, min(1.0, sy))
        ry = math.asin(sy)
        cy = math.cos(ry)
        if abs(cy) > 1e-8:
            rx = math.atan2(float(rot[2, 1]), float(rot[2, 2]))
            rz = math.atan2(float(rot[1, 0]), float(rot[0, 0]))
        else:
            rx = math.atan2(-float(rot[1, 2]), float(rot[1, 1]))
            rz = 0.0
        return [float(rx), float(ry), float(rz)]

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

    def _fallback_pose_move_in_local_frame(self, base_pose, delta_xyz):
        base_pose = [float(v) for v in base_pose[:6]]
        rot = self._fallback_euler_to_rot(base_pose[3:])
        translated = np.array(base_pose[:3], dtype=np.float64) + rot @ np.array(delta_xyz[:3], dtype=np.float64)
        return [
            float(translated[0]),
            float(translated[1]),
            float(translated[2]),
            float(base_pose[3]),
            float(base_pose[4]),
            float(base_pose[5]),
        ]

    def _pose_move_in_local_frame(self, base_pose, delta_xyz):
        base_pose = [float(v) for v in base_pose[:6]]
        delta_xyz = [float(v) for v in delta_xyz[:3]]
        if self.arm is not None:
            try:
                return self.arm.rm_algo_pose_move(base_pose, delta_xyz + [0.0, 0.0, 0.0], 1)
            except Exception as exc:
                print(f"[rm63b] rm_algo_pose_move fallback: {exc}")
        return self._fallback_pose_move_in_local_frame(base_pose, delta_xyz)

    def _local_point_to_base(self, point_local):
        if self.frozen_flange_pose_base is None:
            return None
        pose = self._pose_move_in_local_frame(self.frozen_flange_pose_base, point_local[:3])
        return [float(pose[0]), float(pose[1]), float(pose[2])]

    def _local_vector_to_base(self, vec_local):
        origin = self._local_point_to_base([0.0, 0.0, 0.0])
        tip = self._local_point_to_base(vec_local[:3])
        if origin is None or tip is None:
            return None
        vec = [float(tip[i] - origin[i]) for i in range(3)]
        norm = self._vec_norm(vec)
        if norm < 1e-9:
            return None
        return [float(v / norm) for v in vec]

    def _local_tcp_pose_to_base(self, pose_local):
        if self.frozen_flange_pose_base is None:
            return None, "missing frozen flange0 snapshot"
        pose_local = [float(v) for v in pose_local[:6]]
        if any(abs(v) > 1e-7 for v in pose_local[3:6]):
            return None, "non-zero local rpy is not supported for flange0 targets"
        pose_base = self._pose_move_in_local_frame(self.frozen_flange_pose_base, pose_local[:3])
        return [float(v) for v in pose_base[:6]], "ok"

    def _resolve_target_base_rpy(self, metadata, fallback_pose=None):
        if all(k in metadata for k in ["base_rx", "base_ry", "base_rz"]):
            try:
                return [
                    float(metadata["base_rx"]),
                    float(metadata["base_ry"]),
                    float(metadata["base_rz"]),
                ]
            except Exception:
                pass
        if self._valid_pose6(fallback_pose):
            return [float(v) for v in fallback_pose[3:6]]
        if self._valid_pose6(self.frozen_flange_pose_base):
            return [float(v) for v in self.frozen_flange_pose_base[3:6]]
        return None

    def _resolve_cartesian_cmd_frame(self):
        if self.cartesian_cmd_frame in ["tool", "end"]:
            return self.cartesian_cmd_frame
        # auto mode: prefer runtime evidence from state pose semantics.
        if self.state_pose_frame_guess in ["tool", "end"]:
            return self.state_pose_frame_guess
        # conservative fallback when manual tool is enabled:
        # state pose has repeatedly matched FK(end) in real logs.
        if self.use_manual_tool_frame:
            return "end"
        return "tool"

    def _logical_tcp_to_sdk_pose(self, logical_tcp_pose):
        logical_tcp_pose = [float(v) for v in logical_tcp_pose[:6]]
        cmd_frame = self._resolve_cartesian_cmd_frame()
        if self.arm is None:
            return logical_tcp_pose.copy(), cmd_frame, "mock_passthrough"
        if cmd_frame == "tool":
            return logical_tcp_pose.copy(), cmd_frame, "tool_passthrough"
        if cmd_frame == "end":
            end_pose, msg = self._tool_pose_to_end_pose(logical_tcp_pose)
            if end_pose is None:
                return None, cmd_frame, f"tool2end failed: {msg}"
            return [float(v) for v in end_pose[:6]], cmd_frame, "tool2end"
        return None, cmd_frame, f"unsupported cmd_frame: {cmd_frame}"

    def _read_current_tcp_pose(self):
        if self.arm is None:
            if self._valid_pose6(self.last_target_pose):
                return [float(v) for v in self.last_target_pose[:6]], "mock_last_target", "ok"
            return None, "", "mock pose unavailable"
        try:
            ret_state, state = self.arm.rm_get_current_arm_state()
        except Exception as exc:
            return None, "", f"rm_get_current_arm_state exception: {exc}"
        if ret_state != 0 or not isinstance(state, dict):
            return None, "", f"rm_get_current_arm_state failed: {ret_state}"

        reported_pose = state.get("pose") if self._valid_pose6(state.get("pose")) else None
        joints = state.get("joint") if isinstance(state.get("joint"), list) else None
        fk_pose = None
        if joints:
            try:
                fk_pose = self.arm.rm_algo_forward_kinematics([float(v) for v in joints], 1)
            except Exception as exc:
                return None, "", f"forward kinematics exception: {exc}"

        if self.use_manual_tool_frame:
            match_tol = float(self.snapshot_pose_match_tol_m)
            fk_tool_pose = None
            fk_tool_msg = ""
            if self._valid_pose6(fk_pose):
                fk_tool_pose, fk_tool_msg = self._end_pose_to_tool_pose(fk_pose)

            if reported_pose is not None and fk_tool_pose is not None:
                dist = self._pose_distance(reported_pose, fk_tool_pose)
                if dist <= match_tol:
                    return [
                        float(v) for v in reported_pose[:6]
                    ], f"state_pose(tool_verified_by_end2tool_fk={dist:.3f}m)", "ok"

            if reported_pose is not None and self._valid_pose6(fk_pose) and fk_tool_pose is not None:
                dist = self._pose_distance(reported_pose, fk_pose)
                if dist <= match_tol:
                    return [
                        float(v) for v in fk_tool_pose[:6]
                    ], f"end2tool(forward_kinematics;state_was_end={dist:.3f}m)", "ok"

            if fk_tool_pose is not None:
                return [float(v) for v in fk_tool_pose[:6]], "end2tool(forward_kinematics)", "ok"

            if reported_pose is not None:
                return [float(v) for v in reported_pose[:6]], "state_pose(unverified_tool)", "ok"

            if self._valid_pose6(fk_pose):
                return [float(v) for v in fk_pose[:6]], "forward_kinematics(unverified_tool)", "ok"

            if fk_tool_msg:
                return None, "", f"forward kinematics end2tool failed: {fk_tool_msg}"
        else:
            if reported_pose is not None and self._valid_pose6(fk_pose):
                dist = self._pose_distance(reported_pose, fk_pose)
                if dist <= float(self.snapshot_pose_match_tol_m):
                    return [
                        float(v) for v in reported_pose[:6]
                    ], f"state_pose(verified_by_fk={dist:.3f}m)", "ok"
            if reported_pose is not None:
                return [float(v) for v in reported_pose[:6]], "state_pose", "ok"
            if self._valid_pose6(fk_pose):
                return [float(v) for v in fk_pose[:6]], "forward_kinematics", "ok"
        return None, "", "current pose unavailable"

    def _build_snapshot_meta(self):
        if self.frozen_flange_pose_base is None:
            return {}
        pose = self.frozen_flange_pose_base
        return {
            "snapshot_frame": self.frozen_frame_name,
            "snapshot_source": str(self.frozen_pose_source),
            "snapshot_x": float(pose[0]),
            "snapshot_y": float(pose[1]),
            "snapshot_z": float(pose[2]),
            "snapshot_rx": float(pose[3]),
            "snapshot_ry": float(pose[4]),
            "snapshot_rz": float(pose[5]),
            "state_pose_frame_guess": str(self.state_pose_frame_guess),
            "cartesian_cmd_frame_mode": str(self.cartesian_cmd_frame),
            "cartesian_cmd_frame_resolved": str(self._resolve_cartesian_cmd_frame()),
        }

    def _capture_frozen_flange_pose(self):
        if self.arm is None:
            self.frozen_flange_pose_base = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            self.frozen_pose_source = "mock_identity"
            return self.frozen_flange_pose_base, self.frozen_pose_source, "ok"

        try:
            ret_state, state = self.arm.rm_get_current_arm_state()
        except Exception as exc:
            return None, "", f"rm_get_current_arm_state exception: {exc}"
        if ret_state != 0 or not isinstance(state, dict):
            return None, "", f"rm_get_current_arm_state failed: {ret_state}"

        reported_pose = state.get("pose") if self._valid_pose6(state.get("pose")) else None
        joints = state.get("joint") if isinstance(state.get("joint"), list) else None

        fk_pose = None
        if joints:
            try:
                fk_pose = self.arm.rm_algo_forward_kinematics([float(v) for v in joints], 1)
            except Exception as exc:
                print(f"[rm63b] forward kinematics unavailable for snapshot: {exc}")

        tool2end_pose = None
        tool2end_msg = ""
        fk_tool_pose = None
        fk_tool_msg = ""
        if self.use_manual_tool_frame and reported_pose is not None:
            tool2end_pose, tool2end_msg = self._tool_pose_to_end_pose(reported_pose)
            if tool2end_pose is None:
                print(f"[rm63b] tool2end unavailable for snapshot: {tool2end_msg}")
        if self.use_manual_tool_frame and self._valid_pose6(fk_pose):
            fk_tool_pose, fk_tool_msg = self._end_pose_to_tool_pose(fk_pose)
            if fk_tool_pose is None and fk_tool_msg:
                print(f"[rm63b] end2tool unavailable for snapshot: {fk_tool_msg}")

        dist_state_fk = None
        dist_tool2end_fk = None
        dist_state_fk_tool = None
        if reported_pose is not None and self._valid_pose6(fk_pose):
            dist_state_fk = self._pose_distance(reported_pose, fk_pose)
        if tool2end_pose is not None and self._valid_pose6(fk_pose):
            dist_tool2end_fk = self._pose_distance(tool2end_pose, fk_pose)
        if reported_pose is not None and fk_tool_pose is not None:
            dist_state_fk_tool = self._pose_distance(reported_pose, fk_tool_pose)

        print(
            "[rm63b] snapshot candidates "
            f"state={self._pose_debug_text(reported_pose)} "
            f"fk={self._pose_debug_text(fk_pose)} "
            f"tool2end(state)={self._pose_debug_text(tool2end_pose)} "
            f"end2tool(fk)={self._pose_debug_text(fk_tool_pose)}"
        )
        print(
            "[rm63b] snapshot distances "
            f"state_vs_fk={dist_state_fk if dist_state_fk is not None else 'na'} "
            f"tool2end_vs_fk={dist_tool2end_fk if dist_tool2end_fk is not None else 'na'} "
            f"state_vs_end2tool_fk={dist_state_fk_tool if dist_state_fk_tool is not None else 'na'}"
        )

        self.state_pose_frame_guess = "unknown"
        if dist_state_fk is not None and dist_state_fk <= float(self.snapshot_pose_match_tol_m):
            self.state_pose_frame_guess = "end"
        elif dist_state_fk_tool is not None and dist_state_fk_tool <= float(self.snapshot_pose_match_tol_m):
            self.state_pose_frame_guess = "tool"

        chosen_pose = None
        chosen_source = ""
        match_tol = float(self.snapshot_pose_match_tol_m)
        if self.use_manual_tool_frame:
            if self._valid_pose6(fk_pose):
                if dist_state_fk is not None and dist_state_fk <= match_tol:
                    chosen_pose = [float(v) for v in fk_pose[:6]]
                    chosen_source = f"forward_kinematics(state_matches_end={dist_state_fk:.3f}m)"
                elif dist_state_fk_tool is not None and dist_state_fk_tool <= match_tol:
                    chosen_pose = [float(v) for v in fk_pose[:6]]
                    chosen_source = f"forward_kinematics(state_matches_tcp={dist_state_fk_tool:.3f}m)"
                elif dist_tool2end_fk is not None and dist_tool2end_fk <= match_tol:
                    chosen_pose = [float(v) for v in fk_pose[:6]]
                    chosen_source = f"forward_kinematics(tool2end_matches_fk={dist_tool2end_fk:.3f}m)"
                else:
                    chosen_pose = [float(v) for v in fk_pose[:6]]
                    chosen_source = "forward_kinematics(preferred_over_ambiguous_state)"
                    print(
                        "[rm63b] snapshot warning: using forward_kinematics despite ambiguous "
                        f"state/tool semantics (tol={match_tol:.3f}m)"
                    )
            elif tool2end_pose is not None:
                chosen_pose = [float(v) for v in tool2end_pose[:6]]
                chosen_source = "tool2end(state_pose)"
            elif reported_pose is not None:
                chosen_pose = [float(v) for v in reported_pose[:6]]
                chosen_source = "state_pose(unverified_end)"
                print("[rm63b] snapshot warning: falling back to unverified state pose as flange snapshot")
            elif fk_pose is not None:
                chosen_pose = [float(v) for v in fk_pose[:6]]
                chosen_source = "forward_kinematics"
            else:
                return None, "", (
                    "failed to recover flange pose from tool-frame state pose"
                    if reported_pose is not None
                    else "missing both joint fk and reported state pose for flange snapshot"
                )
        else:
            if self._valid_pose6(fk_pose) and reported_pose is not None:
                dist = self._pose_distance(reported_pose, fk_pose)
                if dist > match_tol:
                    print(
                        "[rm63b] snapshot warning: using forward_kinematics despite state mismatch "
                        f"state_vs_fk={dist:.3f}m > {match_tol:.3f}m"
                    )
                chosen_pose = [float(v) for v in fk_pose[:6]]
                chosen_source = f"forward_kinematics(verified_by_state={dist:.3f}m)"
            elif self._valid_pose6(fk_pose):
                chosen_pose = [float(v) for v in fk_pose[:6]]
                chosen_source = "forward_kinematics"
            elif reported_pose is not None:
                chosen_pose = [float(v) for v in reported_pose[:6]]
                chosen_source = "state_pose"

        if chosen_pose is None:
            return None, "", "failed to infer frozen flange0 snapshot pose"

        self.frozen_flange_pose_base = chosen_pose
        self.frozen_pose_source = chosen_source
        print(
            "[rm63b] cartesian semantics "
            f"state_pose_frame_guess={self.state_pose_frame_guess} "
            f"cmd_frame_mode={self.cartesian_cmd_frame} "
            f"cmd_frame_resolved={self._resolve_cartesian_cmd_frame()}"
        )
        return chosen_pose, chosen_source, "ok"

    def _resolve_direction(self, direction):
        d = str(direction).lower()
        if d in ["cw", "ccw"]:
            return d
        return None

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

    def _move_linear_tcp_offset(self, delta_xyz, action_label):
        delta_xyz = [float(delta_xyz[0]), float(delta_xyz[1]), float(delta_xyz[2])]
        pose_start, _, pose_msg = self._read_current_tcp_pose()
        if pose_start is None:
            if not self._valid_pose6(self.last_target_pose):
                return False, f"{action_label} pose unavailable: {pose_msg}"
            pose_start = [float(v) for v in self.last_target_pose[:6]]
        target_pose = [float(v) for v in pose_start[:6]]
        target_pose[0] += float(delta_xyz[0])
        target_pose[1] += float(delta_xyz[1])
        target_pose[2] += float(delta_xyz[2])
        sdk_pose, cmd_frame, resolve_msg = self._logical_tcp_to_sdk_pose(target_pose)
        if sdk_pose is None:
            return False, f"{action_label} resolve failed: {resolve_msg}"

        self.record_monitor_snapshot(
            "before_action",
            force=True,
            extra={
                "action_label": str(action_label),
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
                extra={"action_label": str(action_label), "result": "ok", "mode": "mock"},
            )
            return True, f"{action_label} done(mock)"

        try:
            ret = self.arm.rm_movel(sdk_pose, self.move_speed_percent, 0, 0, 1)
        except Exception as exc:
            self.record_monitor_snapshot(
                "after_action",
                force=True,
                extra={"action_label": str(action_label), "result": "exception", "message": str(exc)},
            )
            return False, f"{action_label} exception: {exc}"
        if ret != 0:
            self.record_monitor_snapshot(
                "after_action",
                force=True,
                extra={"action_label": str(action_label), "result": "failed", "ret": int(ret)},
            )
            return False, f"{action_label} failed: {ret}"

        self.last_target_pose = [float(v) for v in target_pose[:6]]
        self.last_target_sdk_pose = [float(v) for v in sdk_pose[:6]]
        self.record_monitor_snapshot(
            "after_action",
            force=True,
            extra={
                "action_label": str(action_label),
                "result": "ok",
                "logical_target_pose": target_pose,
                "sdk_target_pose": sdk_pose,
                "cartesian_cmd_frame": str(cmd_frame),
            },
        )
        return True, f"{action_label} done"

    def _build_progressive_distances(self, total_distance_m, first_step_m=0.0015, max_step_m=0.006, growth=1.45):
        total_distance_m = max(0.0, float(total_distance_m))
        if total_distance_m <= 1e-6:
            return []

        first_step_m = max(0.0008, float(first_step_m))
        max_step_m = max(first_step_m, float(max_step_m))
        growth = max(1.0, float(growth))

        distances = []
        cumulative = 0.0
        step_m = min(total_distance_m, first_step_m)
        while cumulative + 1e-9 < total_distance_m:
            step_m = min(step_m, total_distance_m - cumulative)
            cumulative += step_m
            distances.append(float(cumulative))
            step_m = min(max_step_m, max(0.0008, step_m * growth))
        return distances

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
        startup_stall = (
            not bool(motion_primed)
            and bool(path_ok)
            and bool(high_load)
            and bool(startup_motion_collapsed)
            and command_actual_lag_deg >= float(startup_lag_limit_deg)
        )
        running_stall = (
            bool(motion_primed)
            and bool(path_ok)
            and bool(high_load)
            and bool(progress_collapsed)
        )
        running_wall = (
            bool(motion_primed)
            and bool(path_ok)
            and bool(high_load)
            and command_actual_lag_deg >= max(2.2, float(lag_limit_deg))
            and window_speed_ratio <= max(float(self.load_guard_speed_ratio), 0.25)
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
            not protected_recovery
            and bool(path_ok)
            and bool(confirm_load)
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

        if protected_recovery:
            observer_state = "protected_recovery"
        elif tightened:
            observer_state = "tightened_confirmed"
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
        t0 = time.time()
        last_sample_t = float(t0)
        last_actual_progress_deg = 0.0
        command_progress_deg = 0.0
        last_commanded_speed_deg_s = float(self.orbit_tangent_speed_deg_s)
        hard_timeout_s = self._orbit_total_timeout_s()
        observer = self._new_load_observer_state() if stop_policy == "tighten_detect" else None
        observer_meta = None
        speed_scale = 1.0
        cycle_index = 0
        target_deg = None if target_turn_deg is None else max(0.0, float(target_turn_deg))

        while True:
            cycle_start_t = time.time()
            if hard_timeout_s is not None and cycle_start_t - t0 > hard_timeout_s:
                self._safe_slow_stop()
                self._update_last_target_from_current_pose()
                return False, "orbit timeout", {
                    "stop_reason": "orbit_timeout",
                    "progress_deg": float(last_actual_progress_deg),
                    "theta_end": float(theta_est),
                    "command_progress_deg": float(command_progress_deg),
                    "path_controller": "continuous_history",
                }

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
                if bool(observer_meta.get("protected_recovery", False)):
                    stop_settle_meta = self._capture_stop_state(min_wait_s=0.05, max_wait_s=0.25)
                    return False, "protected recovery requested", {
                        "stop_reason": "protected_recovery",
                        "progress_deg": float(actual_progress_deg),
                        "command_progress_deg": float(command_progress_deg),
                        "theta_end": float(theta_est),
                        "theta_speed_deg_s": float(actual_speed_deg_s),
                        "theta_speed_ratio": float(observer_meta.get("theta_speed_ratio", speed_ratio)),
                        "path_controller": "continuous_history",
                        **observer_meta,
                        **stop_settle_meta,
                    }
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
                if command_progress_deg + 1e-6 >= float(target_deg):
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
                remaining_deg = max(0.0, float(target_deg) - float(command_progress_deg))
                if remaining_deg <= 1e-6:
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
                self._safe_slow_stop()
                self._update_last_target_from_current_pose()
                return False, f"orbit step plan failed: {plan_msg}", {
                    "stop_reason": "orbit_step_plan_failed",
                    "progress_deg": float(actual_progress_deg),
                    "command_progress_deg": float(command_progress_deg),
                    "theta_end": float(theta_est),
                    "theta_speed_deg_s": float(actual_speed_deg_s),
                    "theta_speed_ratio": float(speed_ratio),
                    "path_controller": "continuous_history",
                    **(observer_meta or {}),
                }

            ret_send, send_mode = self._send_joint_follow_target(plan["q_target_deg"])
            if ret_send != 0:
                self._safe_slow_stop()
                self._update_last_target_from_current_pose()
                fail_signals = self._read_monitor_signals(force_diag=True)
                protected_recovery = (
                    self._signals_have_arm_error(fail_signals, "4109")
                    or self._signals_have_arm_error(fail_signals, "4116")
                )
                return False, f"joint follow failed: {send_mode}", {
                    "stop_reason": "protected_recovery" if bool(protected_recovery) else "joint_follow_failed",
                    "progress_deg": float(actual_progress_deg),
                    "command_progress_deg": float(command_progress_deg),
                    "theta_end": float(theta_est),
                    "send_mode": str(send_mode),
                    "protected_recovery": bool(protected_recovery),
                    "rm_protection_edge": bool(protected_recovery),
                    "path_controller": "continuous_history",
                    **(observer_meta or {}),
                }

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
        meta = {
            "exit_release_generated_deg": 0.0,
            "exit_release_generated_points": 0,
            "exit_release_generated_done": release_deg <= 1e-6,
        }
        if release_deg <= 1e-6:
            return True, "no generated reverse needed", meta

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
        remaining_deg = float(release_deg)
        generated_deg = 0.0
        sent_count = 0
        last_send_mode = ""
        last_plan_msg = ""

        while remaining_deg > 1e-6:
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
            generated_deg += float(accepted_deg)
            remaining_deg = max(0.0, float(release_deg) - float(generated_deg))
            theta_curr = float(plan["theta_target"])
            q_seed_deg = [float(value) for value in plan["q_target_deg"]]
            self.last_target_pose = [float(value) for value in plan["logical_pose"][:6]]
            self.last_target_sdk_pose = [float(value) for value in plan["sdk_pose"][:6]]
            sent_count += 1

            time.sleep(max(0.02, float(self.orbit_control_period_s)))
            signals = self._read_monitor_signals(force_diag=True)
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
        if not selected_points or selected_release_deg + 1e-6 < float(min_actual):
            fallback_points = select_history_points(False)
            fallback_release_deg = (
                0.0
                if not fallback_points
                else float(start_progress_deg)
                - float(fallback_points[-1].get("actual_progress_deg", start_progress_deg))
            )
            if fallback_release_deg > selected_release_deg:
                selected_points = fallback_points
        if not selected_points:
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
                released_deg + 1e-6 >= float(min_actual)
                and current_sum_ma <= float(self.load_current_drop_ratio) * float(load_ref_sum_ma)
                and current_max_ma <= float(self.load_current_drop_ratio) * float(load_ref_max_ma)
            ):
                relieved = True
                break

        if released_deg + 1e-6 < float(min_actual):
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
        done = bool(released_deg + 1e-6 >= float(min_actual))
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
            msg = f"release replay insufficient: {released_deg:.3f}deg < {min_actual:.3f}deg"
            meta["exit_release_message"] = msg
            return False, msg, meta
        return True, "release replay done", meta

    def _execute_orbit_exit(
        self,
        geometry,
        theta_stop,
        retract_normal_xyz,
        retract_distance_m,
        lift_distance_m,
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
            exit_start_signals = self._read_monitor_signals(force_diag=True)
            if (
                self._signals_have_arm_error(exit_start_signals, "4109")
                or self._signals_have_arm_error(exit_start_signals, "4116")
            ):
                exit_meta["exit_pre_release_clear"] = self._clear_rm_motion_errors()
                self._update_last_target_from_current_pose()
                time.sleep(0.05)
        mandatory_release_min_deg = None
        if release_arc_deg > 1e-6:
            mandatory_release_min_deg = min(
                float(release_arc_deg),
                max(float(self.exit_release_min_actual_deg), float(self.exit_release_visible_ratio) * float(release_arc_deg)),
            )
        ok_release, release_msg, release_meta = self._run_exit_release_arc(
            geometry,
            theta_stop,
            release_arc_deg,
            min_actual_deg=mandatory_release_min_deg,
        )
        exit_meta.update(release_meta)
        if not ok_release:
            if bool(protected_exit) and bool(self.exit_recovery_enabled) and release_arc_deg > 1e-6:
                exit_meta["exit_recovery_used"] = True
                exit_meta["exit_recovery_release_clear"] = self._clear_rm_motion_errors()
                self._update_last_target_from_current_pose()
                recovery_arc_deg = float(release_arc_deg)
                ok_retry, retry_msg, retry_meta = self._run_exit_release_arc(
                    geometry,
                    theta_stop,
                    recovery_arc_deg,
                    min_actual_deg=mandatory_release_min_deg,
                )
                exit_meta["exit_recovery_release_arc_deg"] = float(recovery_arc_deg)
                exit_meta["exit_recovery_release_actual_deg"] = float(
                    retry_meta.get("exit_release_actual_deg", 0.0)
                )
                exit_meta["exit_recovery_release_done"] = bool(ok_retry)
                if ok_retry:
                    exit_meta.update(retry_meta)
                else:
                    exit_meta["exit_recovery_release_message"] = str(retry_msg)
                    return False, f"release arc failed: {retry_msg}", exit_meta
            else:
                return False, f"release arc failed: {release_msg}", exit_meta

        signals_pre_release = self._read_monitor_signals(force_diag=True)
        exit_meta["exit_pre_retract_current_sum_ma"] = float(signals_pre_release.get("current_sum", 0.0))
        exit_meta["exit_pre_retract_current_max_ma"] = float(signals_pre_release.get("current_max", 0.0))

        exit_meta["exit_release_normal_done"] = True
        exit_meta["exit_release_normal_distance_m"] = 0.0

        ok_retract, retract_msg = self._retract_from_valve_smooth(
            retract_normal_xyz,
            retract_distance_m,
            lift_distance_m,
        )
        if not ok_retract:
            exit_meta["exit_retract_message"] = str(retract_msg)
            retry_retract = bool(self.exit_recovery_enabled) and (
                bool(protected_exit)
                or "protection" in str(retract_msg).lower()
                or "load high" in str(retract_msg).lower()
            )
            if not retry_retract:
                return False, retract_msg, exit_meta
            exit_meta["exit_recovery_used"] = True
            exit_meta["exit_recovery_retract_clear"] = self._clear_rm_motion_errors()
            self._update_last_target_from_current_pose()
            extra_release_deg = max(0.5, min(float(self.exit_release_replay_deg), max(float(release_arc_deg), 0.5)))
            ok_extra_release, extra_release_msg, extra_release_meta = self._run_exit_release_arc(
                geometry,
                theta_stop,
                extra_release_deg,
                min_actual_deg=min(0.50, extra_release_deg),
            )
            exit_meta["exit_recovery_extra_release_done"] = bool(ok_extra_release)
            exit_meta["exit_recovery_extra_release_message"] = str(extra_release_msg)
            exit_meta["exit_recovery_extra_release_meta"] = extra_release_meta
            if not ok_extra_release:
                return False, f"retract recovery release failed: {extra_release_msg}", exit_meta
            ok_retry_retract, retry_retract_msg = self.retract_from_valve(
                retract_normal_xyz,
                retract_distance_m,
                lift_distance_m,
            )
            exit_meta["exit_recovery_retract_done"] = bool(ok_retry_retract)
            exit_meta["exit_recovery_retract_message"] = str(retry_retract_msg)
            if not ok_retry_retract:
                return False, retry_retract_msg, exit_meta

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
        lift_distance_m,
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
        protected_recovery = bool(run_meta.get("protected_recovery", False)) or stop_reason == "protected_recovery"
        progress_deg = abs(float(run_meta.get("progress_deg", 0.0) or 0.0))
        release_arc_deg = 0.0
        if tightened:
            release_arc_deg = float(self.exit_release_replay_deg)
        elif bool(protected_recovery):
            release_arc_deg = float(self.exit_release_replay_deg)
        elif progress_deg > 0.30:
            release_arc_deg = min(1.5, max(0.5, float(progress_deg)))

        exit_signals = self._read_monitor_signals(force_diag=True)
        protected_exit = (
            bool(protected_recovery)
            or bool(run_meta.get("rm_protection_edge", False))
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
            lift_distance_m,
            release_arc_deg,
            protected_exit=bool(protected_exit),
        )
        feedback_meta = {
            "stop_reason": str(stop_reason),
            "progress_deg": run_meta.get("progress_deg"),
            "theta_end": run_meta.get("theta_end"),
            "exit_done": bool(exit_meta.get("exit_done", False)),
            "tightened": bool(tightened),
            "protected_recovery": bool(protected_recovery),
            **run_meta,
            **exit_meta,
        }
        if stop_policy == "fixed_turn" and run_ok and exit_ok:
            return True, "fixed-turn and exit done", feedback_meta
        if tightened and run_ok and exit_ok:
            return True, "tighten and exit done", feedback_meta
        if bool(protected_recovery) and exit_ok:
            return False, "protected recovery exit done", feedback_meta
        if run_ok and exit_ok:
            if stop_policy == "fixed_turn":
                return True, "fixed-turn and exit done", feedback_meta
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
        lift_distance_m=0.0,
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
            lift_distance_m,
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

    def _retract_from_valve_smooth(self, normal_xyz, retract_distance_m, lift_distance_m):
        if self.last_target_pose is None:
            return False, "missing last_target_pose"

        n = self._vec_normalize(normal_xyz)
        if n is None:
            return False, f"invalid retract normal: {normal_xyz}"

        target_pose = self.last_target_pose.copy()
        target_pose[0] += float(retract_distance_m) * n[0]
        target_pose[1] += float(retract_distance_m) * n[1]
        target_pose[2] += float(retract_distance_m) * n[2]
        if abs(float(lift_distance_m)) > 1e-6:
            target_pose[2] += float(lift_distance_m)

        sdk_pose, cmd_frame, resolve_msg = self._logical_tcp_to_sdk_pose(target_pose)
        if sdk_pose is None:
            return False, f"smooth retract pose resolve failed: {resolve_msg}"

        self.record_monitor_snapshot(
            "before_action",
            force=True,
            extra={
                "action_label": "retract_smooth",
                "retract_distance_m": float(retract_distance_m),
                "lift_distance_m": float(lift_distance_m),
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
                extra={"action_label": "retract_smooth", "result": "ok", "mode": "mock"},
            )
            return True, "smooth retract done(mock)"

        try:
            ret = self.arm.rm_movel(sdk_pose, self.move_speed_percent, 0, 0, 1)
        except Exception as exc:
            self.record_monitor_snapshot(
                "after_action",
                force=True,
                extra={"action_label": "retract_smooth", "result": "exception", "message": str(exc)},
            )
            return False, f"smooth retract exception: {exc}"
        if ret != 0:
            self.record_monitor_snapshot(
                "after_action",
                force=True,
                extra={
                    "action_label": "retract_smooth",
                    "result": "failed",
                    "ret": int(ret),
                    "cartesian_cmd_frame": str(cmd_frame),
                },
            )
            return False, f"smooth retract move failed: {ret}"

        self.last_target_pose = [float(v) for v in target_pose[:6]]
        self.last_target_sdk_pose = [float(v) for v in sdk_pose[:6]]
        signals = self._read_monitor_signals(force_diag=True)
        self.record_monitor_snapshot(
            "after_action",
            signals=signals,
            force=True,
            extra={
                "action_label": "retract_smooth",
                "result": "ok",
                "cartesian_cmd_frame": str(cmd_frame),
                "logical_target_pose": target_pose,
                "sdk_target_pose": sdk_pose,
                "retract_stage_count": 1,
                "retract_final_distance_m": float(retract_distance_m),
            },
        )
        if self._signals_have_arm_error(signals, "4109") or self._signals_have_arm_error(signals, "4116"):
            self._safe_slow_stop()
            return False, "smooth retract hit RM protection"
        return True, "smooth retract done"

    def retract_from_valve(self, normal_xyz, retract_distance_m, lift_distance_m):
        if self.last_target_pose is None:
            return False, "missing last_target_pose"

        n = self._vec_normalize(normal_xyz)
        if n is None:
            return False, f"invalid retract normal: {normal_xyz}"

        self.record_monitor_snapshot(
            "before_action",
            force=True,
            extra={
                "action_label": "retract",
                "retract_distance_m": float(retract_distance_m),
                "lift_distance_m": float(lift_distance_m),
            },
        )

        if self.arm is None:
            print(
                "[rm63b] retract_from_valve(mock) "
                f"normal={n} retract={retract_distance_m:.3f} lift={lift_distance_m:.3f}"
            )
            pose = self.last_target_pose.copy()
            pose[0] += float(retract_distance_m) * n[0]
            pose[1] += float(retract_distance_m) * n[1]
            pose[2] += float(retract_distance_m) * n[2]
            if abs(float(lift_distance_m)) > 1e-6:
                pose[2] += float(lift_distance_m)
            self.last_target_pose = pose
            self.last_target_sdk_pose = pose.copy()
            self.record_monitor_snapshot(
                "after_action",
                force=True,
                extra={"action_label": "retract", "result": "ok", "mode": "mock"},
            )
            return True, "retract done(mock)"

        try:
            retreat_pose = self.last_target_pose.copy()
            retract_waypoints = self._build_progressive_distances(
                float(retract_distance_m),
                first_step_m=min(0.001, max(0.0, float(retract_distance_m))),
                max_step_m=min(0.004, max(0.0, float(retract_distance_m))),
                growth=2.0,
            )

            current_pose = retreat_pose.copy()
            current_sdk = None
            last_cmd_frame = None
            stage_index = 0
            stage_pos = 0
            while stage_pos < len(retract_waypoints):
                stage_index += 1
                stage_distance_m = float(retract_waypoints[stage_pos])
                stage_pose = retreat_pose.copy()
                stage_pose[0] += float(stage_distance_m) * n[0]
                stage_pose[1] += float(stage_distance_m) * n[1]
                stage_pose[2] += float(stage_distance_m) * n[2]
                stage_sdk, cmd_frame_stage, msg_stage = self._logical_tcp_to_sdk_pose(stage_pose)
                if stage_sdk is None:
                    return False, f"retract pose resolve failed: {msg_stage}"
                ret_stage = self.arm.rm_movel(stage_sdk, self.move_speed_percent, 0, 0, 1)
                if ret_stage != 0:
                    prev_distance_m = float(retract_waypoints[stage_pos - 1]) if stage_pos > 0 else 0.0
                    failed_step_m = float(stage_distance_m - prev_distance_m)
                    if failed_step_m > 0.0012:
                        reduced_step_m = max(0.0012, 0.5 * failed_step_m)
                        reduced_target_m = prev_distance_m + reduced_step_m
                        retract_waypoints.insert(stage_pos, float(reduced_target_m))
                        continue
                    self.record_monitor_snapshot(
                        "after_action",
                        force=True,
                        extra={
                            "action_label": "retract",
                            "result": "failed",
                            "ret": ret_stage,
                            "cartesian_cmd_frame": str(cmd_frame_stage),
                            "retract_stage": int(stage_index),
                            "retract_stage_distance_m": float(stage_distance_m),
                            "retract_stage_step_m": float(failed_step_m),
                        },
                    )
                    return False, f"retract move failed: {ret_stage}"
                self.last_target_pose = stage_pose.copy()
                self.last_target_sdk_pose = stage_sdk.copy()
                current_pose = stage_pose.copy()
                current_sdk = stage_sdk.copy()
                last_cmd_frame = str(cmd_frame_stage)
                stage_signals = self._read_monitor_signals(force_diag=True)
                stage_current_max_ma = float(stage_signals.get("current_max", 0.0))
                stage_current_sum_ma = float(stage_signals.get("current_sum", 0.0))
                self.record_monitor_snapshot(
                    "retract_poll",
                    signals=stage_signals,
                    force=True,
                    extra={
                        "action_label": "retract",
                        "retract_stage": int(stage_index),
                        "retract_stage_distance_m": float(stage_distance_m),
                        "retract_current_sum_ma": float(stage_current_sum_ma),
                        "retract_current_max_ma": float(stage_current_max_ma),
                    },
                )
                if (
                    self._signals_have_arm_error(stage_signals, "4109")
                    or self._signals_have_arm_error(stage_signals, "4116")
                ):
                    self._safe_slow_stop()
                    return False, "retract hit RM protection"
                if stage_current_max_ma >= max(16000.0, 1.8 * float(self.load_guard_max_abs_ma)):
                    self._safe_slow_stop()
                    return False, f"retract load high: {stage_current_max_ma:.0f}mA"
                stage_pos += 1
                time.sleep(0.04)

            if abs(float(lift_distance_m)) > 1e-6:
                lift_pose = current_pose.copy()
                lift_pose[2] += float(lift_distance_m)
                lift_sdk, lift_cmd_frame, lift_msg = self._logical_tcp_to_sdk_pose(lift_pose)
                if lift_sdk is None:
                    return False, f"lift pose resolve failed: {lift_msg}"
                ret_lift = self.arm.rm_movel(lift_sdk, self.move_speed_percent, 0, 0, 1)
                if ret_lift != 0:
                    self.record_monitor_snapshot(
                        "after_action",
                        force=True,
                        extra={
                            "action_label": "retract",
                            "result": "failed",
                            "ret": ret_lift,
                            "cartesian_cmd_frame": str(lift_cmd_frame),
                            "retract_stage": int(len(retract_waypoints) + 1),
                            "retract_stage_distance_m": float(lift_distance_m),
                        },
                    )
                    return False, f"lift move failed: {ret_lift}"
                self.last_target_pose = lift_pose.copy()
                self.last_target_sdk_pose = lift_sdk.copy()
                current_pose = lift_pose.copy()
                current_sdk = lift_sdk.copy()
                last_cmd_frame = str(lift_cmd_frame)

            self.record_monitor_snapshot(
                "after_action",
                force=True,
                extra={
                    "action_label": "retract",
                    "result": "ok",
                    "cartesian_cmd_frame": str(last_cmd_frame),
                    "logical_target_pose": current_pose,
                    "sdk_target_pose": current_sdk,
                    "retract_stage_count": int(len(retract_waypoints)),
                    "retract_first_stage_distance_m": (
                        float(retract_waypoints[0]) if retract_waypoints else 0.0
                    ),
                    "retract_final_distance_m": float(retract_distance_m),
                },
            )
            return True, "retract done"
        except Exception as exc:
            self.record_monitor_snapshot(
                "after_action",
                force=True,
                extra={"action_label": "retract", "result": "exception", "message": str(exc)},
            )
            return False, f"retract exception: {exc}"


def main():
    node = Node()
    controller = RM63BControllerSkeleton()
    print("[rm63b] control node started")

    controller.record_monitor_snapshot("startup", force=True, extra={"sdk_enabled": bool(controller.arm is not None)})

    while True:
        event = node.next(timeout=0.05)
        if event is None:
            controller.record_monitor_snapshot("periodic_idle")
            continue

        if event["type"] != "INPUT":
            continue

        event_id = event["id"]
        meta = event.get("metadata", {})
        request_id = meta.get("request_id", "")
        task_id = meta.get("task_id", "unknown")

        if event_id == "init_joint_cmd":
            controller.set_log_context("init_pose", task_id=task_id, action_type="init_pose")
            joints = event["value"].to_numpy(zero_copy_only=False).tolist()
            ok, msg = controller.move_to_init_joint(joints)
            send_feedback(node, ok, "init_pose", request_id, task_id, msg, controller._build_snapshot_meta())
            controller.clear_log_context()

        elif event_id == "arm_target_pose":
            pose = event["value"].to_numpy(zero_copy_only=False).tolist()
            action_type = str(meta.get("action_type", "arm_target_pose"))
            frame = str(meta.get("frame", "base"))
            feedback_extra = {}
            controller.set_log_context(
                str(action_type),
                task_id=task_id,
                action_type=action_type,
                extra={"stage": str(meta.get("stage", "")), "frame": frame},
            )
            if frame == controller.frozen_frame_name:
                pose_base, resolve_msg = controller._local_tcp_pose_to_base(pose)
                if pose_base is None:
                    ok, msg = False, resolve_msg
                else:
                    base_rpy = controller._resolve_target_base_rpy(meta, fallback_pose=pose_base)
                    if base_rpy is not None:
                        pose_base[3] = float(base_rpy[0])
                        pose_base[4] = float(base_rpy[1])
                        pose_base[5] = float(base_rpy[2])
                    sdk_pose, cmd_frame, cmd_msg = controller._logical_tcp_to_sdk_pose(pose_base)
                    if sdk_pose is None:
                        ok, msg = False, f"cartesian resolve failed: {cmd_msg}"
                    else:
                        print(
                            f"[rm63b] resolve {frame} tcp target -> logical_base {pose_base} "
                            f"sdk_base {sdk_pose} cmd_frame={cmd_frame} ({cmd_msg})"
                        )
                        feedback_extra.update(
                            {
                                "cartesian_cmd_frame": str(cmd_frame),
                                "cartesian_resolve": str(cmd_msg),
                                "logical_target_x": float(pose_base[0]),
                                "logical_target_y": float(pose_base[1]),
                                "logical_target_z": float(pose_base[2]),
                                "sdk_target_x": float(sdk_pose[0]),
                                "sdk_target_y": float(sdk_pose[1]),
                                "sdk_target_z": float(sdk_pose[2]),
                            }
                        )
                        ok, msg = controller.move_to_named_pose(pose_base, action_type)
            elif frame == "base":
                base_rpy = controller._resolve_target_base_rpy(meta, fallback_pose=pose)
                if base_rpy is not None and len(pose) >= 6:
                    pose[3] = float(base_rpy[0])
                    pose[4] = float(base_rpy[1])
                    pose[5] = float(base_rpy[2])
                sdk_pose, cmd_frame, cmd_msg = controller._logical_tcp_to_sdk_pose(pose)
                if sdk_pose is not None:
                    feedback_extra.update(
                        {
                            "cartesian_cmd_frame": str(cmd_frame),
                            "cartesian_resolve": str(cmd_msg),
                            "logical_target_x": float(pose[0]),
                            "logical_target_y": float(pose[1]),
                            "logical_target_z": float(pose[2]),
                            "sdk_target_x": float(sdk_pose[0]),
                            "sdk_target_y": float(sdk_pose[1]),
                            "sdk_target_z": float(sdk_pose[2]),
                        }
                    )
                ok, msg = controller.move_to_named_pose(pose, action_type)
            else:
                ok, msg = False, f"unsupported arm_target_pose frame: {frame}"

            if ok and action_type == "insert_pose":
                pose_curr, source, pose_msg = controller._read_current_tcp_pose()
                if pose_curr is not None:
                    controller.last_insert_pose = [float(v) for v in pose_curr[:6]]
                    feedback_extra["insert_pose_source"] = str(source)
                else:
                    msg = f"{msg}; insert_pose_refresh_unavailable: {pose_msg}"

            send_feedback(node, ok, action_type, request_id, task_id, msg, extra_meta=feedback_extra)
            controller.clear_log_context()

        elif event_id == "arm_action":
            action = event["value"][0].as_py() if len(event["value"]) > 0 else ""
            print(f"[rm63b] arm_action -> {action}")
            frame = str(meta.get("frame", "base"))
            if action == "orbit_valve":
                center_xyz = [
                    float(meta.get("center_x", 0.0)),
                    float(meta.get("center_y", 0.0)),
                    float(meta.get("center_z", 0.0)),
                ]
                normal_xyz = [
                    float(meta.get("normal_x", 0.0)),
                    float(meta.get("normal_y", 0.0)),
                    float(meta.get("normal_z", 1.0)),
                ]
                retract_normal_xyz = [
                    float(meta.get("retract_normal_x", 0.0)),
                    float(meta.get("retract_normal_y", 0.0)),
                    float(meta.get("retract_normal_z", 1.0)),
                ]
                if frame == controller.frozen_frame_name:
                    center_base = controller._local_point_to_base(center_xyz)
                    normal_base = controller._local_vector_to_base(normal_xyz)
                    retract_normal_base = controller._local_vector_to_base(retract_normal_xyz)
                    if center_base is None or normal_base is None or retract_normal_base is None:
                        send_feedback(
                            node,
                            False,
                            "orbit_valve",
                            request_id,
                            task_id,
                            f"missing or invalid {frame} snapshot for orbit geometry",
                        )
                        continue
                    center_xyz = center_base
                    normal_xyz = normal_base
                    retract_normal_xyz = retract_normal_base
                elif frame != "base":
                    send_feedback(node, False, "orbit_valve", request_id, task_id, f"unsupported arm_action frame: {frame}")
                    continue
                radius_m = float(meta.get("radius_m", 0.0))
                direction = str(meta.get("direction", "ccw"))
                stop_policy = str(meta.get("stop_policy", controller.default_stop_policy))
                target_turn_deg = float(meta.get("target_turn_deg", controller.default_target_turn_deg))
                retract_distance_m = float(meta.get("retract_distance_m", 0.05))
                lift_distance_m = float(meta.get("lift_distance_m", 0.0))
                base_rpy = controller._resolve_target_base_rpy(meta)
                controller.set_log_context(
                    "orbit_valve",
                    task_id=task_id,
                    action_type="orbit_valve",
                    extra={"direction": direction, "stop_policy": stop_policy},
                )
                ok, msg, orbit_feedback_meta = controller.orbit_valve_segmented(
                    center_xyz,
                    radius_m,
                    direction,
                    normal_xyz,
                    stop_policy,
                    target_turn_deg,
                    base_rpy=base_rpy,
                    retract_normal_xyz=retract_normal_xyz,
                    retract_distance_m=retract_distance_m,
                    lift_distance_m=lift_distance_m,
                )
                send_feedback(
                    node,
                    ok,
                    "orbit_valve",
                    request_id,
                    task_id,
                    msg,
                    extra_meta=(orbit_feedback_meta or None),
                )
                controller.clear_log_context()
            elif action == "retract":
                normal_xyz = [
                    float(meta.get("normal_x", 0.0)),
                    float(meta.get("normal_y", 0.0)),
                    float(meta.get("normal_z", 1.0)),
                ]
                if frame == controller.frozen_frame_name:
                    normal_base = controller._local_vector_to_base(normal_xyz)
                    if normal_base is None:
                        send_feedback(
                            node,
                            False,
                            "retract",
                            request_id,
                            task_id,
                            f"missing or invalid {frame} snapshot for retract normal",
                        )
                        continue
                    normal_xyz = normal_base
                elif frame != "base":
                    send_feedback(node, False, "retract", request_id, task_id, f"unsupported arm_action frame: {frame}")
                    continue
                retract_distance_m = float(meta.get("retract_distance_m", 0.05))
                lift_distance_m = float(meta.get("lift_distance_m", 0.0))
                controller.set_log_context("retract", task_id=task_id, action_type="retract")
                ok, msg = controller.retract_from_valve(
                    normal_xyz,
                    retract_distance_m,
                    lift_distance_m,
                )
                send_feedback(node, ok, "retract", request_id, task_id, msg)
                controller.clear_log_context()
            else:
                send_feedback(node, False, action, request_id, task_id, f"unknown action: {action}")


if __name__ == "__main__":
    main()
