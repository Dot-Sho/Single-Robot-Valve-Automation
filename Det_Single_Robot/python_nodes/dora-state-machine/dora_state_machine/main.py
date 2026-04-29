import json
import os
import uuid
from enum import Enum

import numpy as np
import pyarrow as pa
from dora import Node


def _parse_mat3(text):
    vals = [float(v.strip()) for v in str(text).split(",") if v.strip()]
    if len(vals) != 9:
        return np.eye(3, dtype=np.float64)
    return np.array(vals, dtype=np.float64).reshape((3, 3))


def _parse_vec3_col(text):
    vals = [float(v.strip()) for v in str(text).split(",") if v.strip()]
    if len(vals) != 3:
        return np.zeros((3, 1), dtype=np.float64)
    return np.array(vals, dtype=np.float64).reshape((3, 1))

handeye_flange_R = _parse_mat3(os.getenv("HAND_EYE_RIGHT_R", "1,0,0,0,1,0,0,0,1"))
handeye_flange_t = _parse_vec3_col(os.getenv("HAND_EYE_RIGHT_T", "0,0,0"))

FIXED_STOP_POLICY = "tighten_detect"
FIXED_TARGET_TURN_DEG = 180.0
FIXED_PRE_INSERT_DISTANCE_M = 0.02
FIXED_INSERT_DEPTH_M = 0.03
FIXED_RETRACT_DISTANCE_M = 0.10


class State(Enum):
    IDLE = "idle"
    WAIT_SYSTEM_HOME_DONE = "wait_system_home_done"
    WAIT_VALVE_INIT_DONE = "wait_valve_init_done"
    WAIT_VALVE_GEOMETRY = "wait_valve_geometry"
    WAIT_PRE_INSERT_DONE = "wait_pre_insert_done"
    WAIT_INSERT_DONE = "wait_insert_done"
    WAIT_ORBIT_DONE = "wait_orbit_done"
    WAIT_RETURN_HOME_DONE = "wait_return_home_done"


class ValveStateMachine:
    def __init__(self, node):
        self.node = node
        self.local_frame_name = "flange0"
        self.front_normal_sign = float(os.getenv("VALVE_FRONT_NORMAL_SIGN", "1.0"))
        self.system_home_joint_deg = self._parse_required_joint_env("SYSTEM_HOME_JOINT_DEG")

        self.state = State.IDLE
        self.task_id = None
        self.valve_id = None
        self.pending_request_id = None
        self.rotate_direction = None
        self.approach_rpy_rad = None
        self.stop_policy = FIXED_STOP_POLICY
        self.orbit_target_deg = FIXED_TARGET_TURN_DEG
        self.pre_insert_distance_m = FIXED_PRE_INSERT_DISTANCE_M
        self.insert_depth_m = FIXED_INSERT_DEPTH_M
        self.retract_distance_m = FIXED_RETRACT_DISTANCE_M
        self.valve_center_f0 = None
        self.valve_plane_normal_f0 = None
        self.valve_front_normal_f0 = None
        self.valve_junction_f0 = None
        self.slot_center_f0 = None
        self.orbit_radius_m = None
        self.pre_insert_pose_f0 = None
        self.insert_pose_f0 = None
        self.pending_completion_message = None
        self.pending_completion_meta = None
        self.home_command_reason = ""

    def _reset_runtime(self):
        self.state = State.IDLE
        self.task_id = None
        self.valve_id = None
        self.pending_request_id = None
        self.rotate_direction = None
        self.approach_rpy_rad = None
        self.stop_policy = FIXED_STOP_POLICY
        self.orbit_target_deg = FIXED_TARGET_TURN_DEG
        self.pre_insert_distance_m = FIXED_PRE_INSERT_DISTANCE_M
        self.insert_depth_m = FIXED_INSERT_DEPTH_M
        self.retract_distance_m = FIXED_RETRACT_DISTANCE_M
        self.valve_center_f0 = None
        self.valve_plane_normal_f0 = None
        self.valve_front_normal_f0 = None
        self.valve_junction_f0 = None
        self.slot_center_f0 = None
        self.orbit_radius_m = None
        self.pre_insert_pose_f0 = None
        self.insert_pose_f0 = None
        self.pending_completion_message = None
        self.pending_completion_meta = None
        self.home_command_reason = ""

    def _new_request(self):
        self.pending_request_id = str(uuid.uuid4())
        return self.pending_request_id

    def _send_bridge_reply(self, status, message, extra_meta=None):
        payload = {
            "task_id": self.task_id,
            "valve_id": self.valve_id,
            "status": status,
            "message": message,
        }
        if extra_meta:
            payload.update(extra_meta)
        self.node.send_output("bridge_reply", pa.array([json.dumps(payload, ensure_ascii=True)]))

    def _fail_and_reset(self, message, extra_meta=None):
        self._send_bridge_reply("failed", message, extra_meta=extra_meta)
        self._reset_runtime()

    def _build_orbit_reply_meta(self, meta):
        if not isinstance(meta, dict):
            return {}
        reply_meta = {}
        stop_reason = str(meta.get("stop_reason", "")).strip()
        if stop_reason:
            reply_meta["stop_reason"] = stop_reason
        for key in ["progress_deg"]:
            if key in meta:
                try:
                    reply_meta[key] = float(meta[key])
                except Exception:
                    pass
        for key in ["tightened", "exit_done", "protected_recovery", "protected_tightened_exit_done"]:
            if key in meta:
                reply_meta[key] = self._parse_boolish(meta.get(key), default=False)
        return reply_meta

    def _tf_point_cam_to_f0(self, p_cam):
        arr = np.array([float(p_cam[0]), float(p_cam[1]), float(p_cam[2])], dtype=np.float64).reshape(3, 1)
        point_f0 = np.dot(handeye_flange_R, arr) + handeye_flange_t
        return point_f0.flatten().astype(float).tolist()

    def _tf_vec_cam_to_f0(self, v_cam):
        v = np.dot(handeye_flange_R, np.array(v_cam[:3], dtype=np.float64).reshape(3, 1)).flatten()
        n = float(np.linalg.norm(v))
        if n < 1e-9:
            return [0.0, 0.0, 1.0]
        v = v / n
        return [float(v[0]), float(v[1]), float(v[2])]

    def _normalize(self, vec):
        arr = np.array(vec[:3], dtype=np.float64)
        norm = float(np.linalg.norm(arr))
        if norm < 1e-9:
            return None
        return arr / norm

    def _coerce_triplet(self, value):
        if isinstance(value, (list, tuple)) and len(value) >= 3:
            try:
                return [float(value[0]), float(value[1]), float(value[2])]
            except Exception:
                return None
        return None

    def _parse_required_joint_env(self, key):
        text = str(os.getenv(key, "")).strip()
        vals = [segment.strip() for segment in text.split(",") if segment.strip()]
        if len(vals) != 6:
            raise ValueError(f"{key} must contain 6 comma-separated joint values")
        try:
            return [float(v) for v in vals]
        except Exception as exc:
            raise ValueError(f"{key} must contain numeric joint values") from exc

    def _parse_boolish(self, value, default=False):
        if isinstance(value, bool):
            return value
        if value is None:
            return bool(default)
        text = str(value).strip().lower()
        if text in ["1", "true", "yes", "y", "on"]:
            return True
        if text in ["0", "false", "no", "n", "off", ""]:
            return False
        return bool(default)

    def _parse_approach_rpy_rad(self, packet):
        for key in ["approach_rpy_rad", "approach_rpy", "rpy_rad", "rpy"]:
            triplet = self._coerce_triplet(packet.get(key))
            if triplet is not None:
                return triplet
        init_pose = packet.get("init_pose_base")
        if isinstance(init_pose, dict):
            if all(k in init_pose for k in ["rx_rad", "ry_rad", "rz_rad"]):
                try:
                    return [
                        float(init_pose["rx_rad"]),
                        float(init_pose["ry_rad"]),
                        float(init_pose["rz_rad"]),
                    ]
                except Exception:
                    pass
        return None

    def _parse_required_float(self, packet, key):
        if key not in packet:
            raise ValueError(f"task_packet missing required field: {key}")
        try:
            return float(packet[key])
        except Exception:
            raise ValueError(f"task_packet field {key} must be numeric")

    def _parse_required_init_joint(self, packet):
        init_joint = packet.get("init_joint")
        if not isinstance(init_joint, (list, tuple)) or len(init_joint) != 6:
            raise ValueError("task_packet init_joint must be a 6-element list")
        try:
            return [float(v) for v in init_joint[:6]]
        except Exception:
            raise ValueError("task_packet init_joint must contain numeric values")

    def _parse_required_task_config(self, packet):
        task_id = str(packet.get("task_id", "")).strip()
        if not task_id:
            raise ValueError("task_packet missing required field: task_id")

        if "valve_id" not in packet:
            raise ValueError("task_packet missing required field: valve_id")
        try:
            valve_id = int(packet["valve_id"])
        except Exception:
            raise ValueError("task_packet field valve_id must be an integer")

        pkt_dir = str(packet.get("direction", packet.get("rotate_dir", ""))).lower().strip()
        if pkt_dir not in ["cw", "ccw"]:
            raise ValueError("task_packet must include direction as 'cw' or 'ccw'")

        approach_rpy_rad = self._parse_approach_rpy_rad(packet)
        if approach_rpy_rad is None:
            raise ValueError(
                "task_packet must include approach_rpy_rad or init_pose_base.rx_rad/ry_rad/rz_rad"
            )

        init_joint = self._parse_required_init_joint(packet)

        return {
            "task_id": task_id,
            "valve_id": valve_id,
            "direction": pkt_dir,
            "approach_rpy_rad": approach_rpy_rad,
            "init_joint": init_joint,
        }

    def _send_joint_command(self, joints_deg, action_type, task_id="", extra_meta=None):
        req_id = self._new_request()
        metadata = {
            "request_id": req_id,
            "task_id": str(task_id or ""),
            "action_type": str(action_type),
            "snapshot_frame": self.local_frame_name,
        }
        if extra_meta:
            metadata.update(extra_meta)
        self.node.send_output("init_joint_cmd", pa.array([float(v) for v in joints_deg[:6]]), metadata=metadata)

    def _send_system_home(self, reason, task_id=""):
        self.home_command_reason = str(reason)
        self._send_joint_command(
            self.system_home_joint_deg,
            "system_home_pose",
            task_id=task_id,
            extra_meta={"home_reason": str(reason)},
        )

    def start_system_home(self):
        if self.state != State.IDLE:
            return
        self._send_system_home("startup")
        self.state = State.WAIT_SYSTEM_HOME_DONE

    def _build_local_tcp_poses(self, slot_center_f0, normal_f0):
        # box-to-pose now emits a front-facing plane normal consistently.
        n_front = self._normalize(np.array(normal_f0, dtype=np.float64) * float(self.front_normal_sign))
        if n_front is None:
            return None, None, None
        slot_center = np.array(slot_center_f0[:3], dtype=np.float64)
        pre_insert = slot_center + float(self.pre_insert_distance_m) * n_front
        insert = slot_center - float(self.insert_depth_m) * n_front
        pre_insert_pose = [float(pre_insert[0]), float(pre_insert[1]), float(pre_insert[2]), 0.0, 0.0, 0.0]
        insert_pose = [float(insert[0]), float(insert[1]), float(insert[2]), 0.0, 0.0, 0.0]
        return pre_insert_pose, insert_pose, n_front.astype(float).tolist()

    def _trigger_vision(self):
        trigger = {
            "task_id": self.task_id,
            "valve_id": self.valve_id,
            "mode": "valve_circle",
            "stage": "slot_probe",
            "direction": self.rotate_direction,
        }
        self.node.send_output("vision_trigger", pa.array([json.dumps(trigger, ensure_ascii=True)]))

    def _send_arm_pose(self, pose, action_type, extra_meta=None):
        req_id = self._new_request()
        metadata = {
            "request_id": req_id,
            "task_id": self.task_id,
            "action_type": action_type,
            "frame": self.local_frame_name,
            "target_semantics": "tcp_pose_in_f0",
            "base_rx": float(self.approach_rpy_rad[0]),
            "base_ry": float(self.approach_rpy_rad[1]),
            "base_rz": float(self.approach_rpy_rad[2]),
        }
        if extra_meta:
            metadata.update(extra_meta)
        self.node.send_output("arm_target_pose", pa.array([float(v) for v in pose[:6]]), metadata=metadata)

    def _send_arm_action(self, action_name, action_type, extra_meta=None):
        req_id = self._new_request()
        metadata = {
            "request_id": req_id,
            "task_id": self.task_id,
            "action_type": action_type,
            "frame": self.local_frame_name,
            "base_rx": float(self.approach_rpy_rad[0]),
            "base_ry": float(self.approach_rpy_rad[1]),
            "base_rz": float(self.approach_rpy_rad[2]),
        }
        if extra_meta:
            metadata.update(extra_meta)
        self.node.send_output("arm_action", pa.array([str(action_name)]), metadata=metadata)

    def handle_task_packet(self, event):
        if self.state != State.IDLE:
            print("[state-machine] busy, ignore new task")
            return

        packet = json.loads(event["value"][0].as_py())

        try:
            task_cfg = self._parse_required_task_config(packet)
        except ValueError as exc:
            self._fail_and_reset(str(exc))
            return

        self.task_id = str(task_cfg["task_id"])
        self.valve_id = int(task_cfg["valve_id"])
        self.rotate_direction = str(task_cfg["direction"])
        self.approach_rpy_rad = [float(v) for v in task_cfg["approach_rpy_rad"]]
        self.stop_policy = FIXED_STOP_POLICY
        self.orbit_target_deg = FIXED_TARGET_TURN_DEG
        self.pre_insert_distance_m = FIXED_PRE_INSERT_DISTANCE_M
        self.insert_depth_m = FIXED_INSERT_DEPTH_M
        self.retract_distance_m = FIXED_RETRACT_DISTANCE_M

        self._send_joint_command(task_cfg["init_joint"], "valve_init_pose", task_id=self.task_id)
        self.state = State.WAIT_VALVE_INIT_DONE
        print(
            f"[state-machine] task accepted: valve_id={self.valve_id} "
            f"dir={self.rotate_direction} approach_rpy_rad={self.approach_rpy_rad} "
            f"fixed_stop_policy={self.stop_policy} fixed_target_turn_deg={self.orbit_target_deg} "
            f"pre_insert_distance_m={self.pre_insert_distance_m:.3f} "
            f"insert_depth_m={self.insert_depth_m:.3f} "
            f"retract_distance_m={self.retract_distance_m:.3f}"
        )

    def handle_arm_feedback(self, event):
        meta = event.get("metadata", {})
        success = bool(event["value"][0].as_py()) if len(event["value"]) > 0 else False
        action_type = meta.get("action_type", "")
        request_id = meta.get("request_id", "")

        if request_id != self.pending_request_id:
            print(f"[state-machine] skip stale feedback: action={action_type} request={request_id}")
            return

        if not success:
            if self.state == State.WAIT_SYSTEM_HOME_DONE and action_type == "system_home_pose":
                print(f"[state-machine] startup system home failed: {meta.get('message', '')}")
                self._reset_runtime()
                return
            if self.state == State.WAIT_RETURN_HOME_DONE and action_type == "system_home_pose":
                failure_meta = dict(self.pending_completion_meta or {})
                failure_meta["returned_home"] = False
                failure_meta["home_reason"] = "task_complete"
                failure_message = f"arm action failed: {action_type}; {meta.get('message', '')}"
                self._fail_and_reset(failure_message, extra_meta=failure_meta)
                return
            failure_message = f"arm action failed: {action_type}; {meta.get('message', '')}"
            failure_meta = self._build_orbit_reply_meta(meta) if action_type == "orbit_valve" else None
            self._fail_and_reset(failure_message, extra_meta=failure_meta)
            return

        if self.state == State.WAIT_SYSTEM_HOME_DONE and action_type == "system_home_pose":
            print("[state-machine] system home ready")
            self.state = State.IDLE
            self.pending_request_id = None
            self.home_command_reason = ""
            return

        if self.state == State.WAIT_VALVE_INIT_DONE and action_type == "valve_init_pose":
            self._trigger_vision()
            self.state = State.WAIT_VALVE_GEOMETRY
            return

        if self.state == State.WAIT_PRE_INSERT_DONE and action_type == "pre_insert_pose":
            self._send_arm_pose(self.insert_pose_f0, "insert_pose", {"stage": "insert"})
            self.state = State.WAIT_INSERT_DONE
            return

        if self.state == State.WAIT_INSERT_DONE and action_type == "insert_pose":
            orbit_meta = {
                "center_x": float(self.valve_center_f0[0]),
                "center_y": float(self.valve_center_f0[1]),
                "center_z": float(self.valve_center_f0[2]),
                "normal_x": float(self.valve_plane_normal_f0[0]),
                "normal_y": float(self.valve_plane_normal_f0[1]),
                "normal_z": float(self.valve_plane_normal_f0[2]),
                "retract_normal_x": float(self.valve_front_normal_f0[0]),
                "retract_normal_y": float(self.valve_front_normal_f0[1]),
                "retract_normal_z": float(self.valve_front_normal_f0[2]),
                "radius_m": float(self.orbit_radius_m),
                "direction": self.rotate_direction,
                "stop_policy": self.stop_policy,
                "retract_distance_m": float(self.retract_distance_m),
            }
            if self.stop_policy == "fixed_turn":
                orbit_meta["target_turn_deg"] = float(self.orbit_target_deg)
            self._send_arm_action(
                "orbit_valve",
                "orbit_valve",
                orbit_meta,
            )
            self.state = State.WAIT_ORBIT_DONE
            return

        if self.state == State.WAIT_ORBIT_DONE and action_type == "orbit_valve":
            self.pending_completion_message = str(
                meta.get("message", "valve probe flow done: pre_insert -> insert -> orbit+exit")
            )
            self.pending_completion_meta = self._build_orbit_reply_meta(meta)
            self._send_system_home("task_complete", task_id=self.task_id)
            self.state = State.WAIT_RETURN_HOME_DONE
            return

        if self.state == State.WAIT_RETURN_HOME_DONE and action_type == "system_home_pose":
            reply_meta = dict(self.pending_completion_meta or {})
            reply_meta["returned_home"] = True
            reply_meta["home_reason"] = "task_complete"
            self._send_bridge_reply(
                "completed",
                str(self.pending_completion_message or "valve task done and returned home"),
                extra_meta=reply_meta,
            )
            self._reset_runtime()

    def handle_valve_geometry(self, event):
        if self.state != State.WAIT_VALVE_GEOMETRY:
            return

        meta = event.get("metadata", {})
        meta_task_id = str(meta.get("task_id", ""))
        if meta_task_id and self.task_id and meta_task_id != self.task_id:
            print(f"[state-machine] skip stale valve_geometry: task_id={meta_task_id}")
            return

        vec = event["value"].to_numpy(zero_copy_only=False).astype(float).tolist()
        if len(vec) < 13:
            self._fail_and_reset(f"invalid valve_geometry length: {len(vec)}")
            return

        geometry_valid = self._parse_boolish(meta.get("geometry_valid", 1), default=True)
        geometry_conf = float(meta.get("confidence", 0.0))
        gate_reason = str(meta.get("gate_reason", "unknown"))
        selected_side = str(meta.get("selected_side", ""))
        if not geometry_valid:
            self._fail_and_reset(
                "valve_geometry rejected: "
                f"conf={geometry_conf:.2f}; "
                f"side={selected_side or 'n/a'}; "
                f"reason={gate_reason}"
            )
            return

        center_cam = [float(vec[0]), float(vec[1]), float(vec[2])]
        junction_cam = [float(vec[3]), float(vec[4]), float(vec[5])]
        normal_cam = [float(vec[6]), float(vec[7]), float(vec[8])]
        orbit_radius_m = float(vec[9])
        slot_center_cam = [float(vec[10]), float(vec[11]), float(vec[12])]

        center_f0 = self._tf_point_cam_to_f0(center_cam)
        junction_f0 = self._tf_point_cam_to_f0(junction_cam)
        slot_center_f0 = self._tf_point_cam_to_f0(slot_center_cam)
        normal_f0_raw = self._tf_vec_cam_to_f0(normal_cam)
        pre_insert_pose_f0, insert_pose_f0, normal_front_f0 = self._build_local_tcp_poses(slot_center_f0, normal_f0_raw)
        if pre_insert_pose_f0 is None or insert_pose_f0 is None or normal_front_f0 is None:
            self._fail_and_reset("failed to build TCP poses from valve_geometry")
            return

        self.valve_center_f0 = center_f0
        self.valve_junction_f0 = junction_f0
        self.slot_center_f0 = slot_center_f0
        self.valve_plane_normal_f0 = self._normalize(np.array(normal_f0_raw, dtype=np.float64)).astype(float).tolist()
        self.valve_front_normal_f0 = normal_front_f0
        self.orbit_radius_m = max(0.001, float(orbit_radius_m))
        self.pre_insert_pose_f0 = pre_insert_pose_f0
        self.insert_pose_f0 = insert_pose_f0

        print(
            "[state-machine] accept valve_geometry "
            f"conf={geometry_conf:.2f} "
            f"side={selected_side or 'n/a'} dir={self.rotate_direction} "
            f"center_f0=({self.valve_center_f0[0]:.3f},{self.valve_center_f0[1]:.3f},{self.valve_center_f0[2]:.3f}) "
            f"junction_f0=({self.valve_junction_f0[0]:.3f},{self.valve_junction_f0[1]:.3f},{self.valve_junction_f0[2]:.3f}) "
            f"slot_center_f0=({self.slot_center_f0[0]:.3f},{self.slot_center_f0[1]:.3f},{self.slot_center_f0[2]:.3f}) "
            f"plane_normal_f0=({self.valve_plane_normal_f0[0]:.3f},{self.valve_plane_normal_f0[1]:.3f},{self.valve_plane_normal_f0[2]:.3f}) "
            f"front_normal_f0=({self.valve_front_normal_f0[0]:.3f},{self.valve_front_normal_f0[1]:.3f},{self.valve_front_normal_f0[2]:.3f}) "
            f"orbit_radius={self.orbit_radius_m:.4f}m"
        )

        self._send_arm_pose(
            self.pre_insert_pose_f0,
            "pre_insert_pose",
            {
                "stage": "pre_insert",
                "normal_x": float(self.valve_front_normal_f0[0]),
                "normal_y": float(self.valve_front_normal_f0[1]),
                "normal_z": float(self.valve_front_normal_f0[2]),
            },
        )
        self.state = State.WAIT_PRE_INSERT_DONE


def main():
    node = Node()
    sm = ValveStateMachine(node)
    print("[state-machine] started")
    sm.start_system_home()

    for event in node:
        if event["type"] != "INPUT":
            continue
        if event["id"] == "task_packet":
            sm.handle_task_packet(event)
        elif event["id"] == "arm_feedback":
            sm.handle_arm_feedback(event)
        elif event["id"] == "valve_geometry":
            sm.handle_valve_geometry(event)


if __name__ == "__main__":
    main()
