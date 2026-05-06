import time

import pyarrow as pa
from dora import Node

from .controller import RM63BController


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


def main():
    node = Node()
    controller = RM63BController()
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
            init_action_type = str(meta.get("action_type", "init_pose"))
            controller.set_log_context(init_action_type, task_id=task_id, action_type=init_action_type)
            joints = event["value"].to_numpy(zero_copy_only=False).tolist()
            ok, msg = controller.move_to_init_joint(joints)
            send_feedback(node, ok, init_action_type, request_id, task_id, msg, controller._build_snapshot_meta())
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
                controller.set_log_context("retract", task_id=task_id, action_type="retract")
                ok, msg = controller.retract_from_valve(
                    normal_xyz,
                    retract_distance_m,
                )
                send_feedback(node, ok, "retract", request_id, task_id, msg)
                controller.clear_log_context()
            else:
                send_feedback(node, False, action, request_id, task_id, f"unknown action: {action}")


if __name__ == "__main__":
    main()
