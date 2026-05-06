import json
import math
import os
import time

import numpy as np


class MonitorMixin:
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

    def _is_rm_protection(self, signals):
        return (
            self._signals_have_arm_error(signals, "4109")
            or self._signals_have_arm_error(signals, "4116")
        )
