import json
import math
import os
import time

import numpy as np


class PoseMathMixin:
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
