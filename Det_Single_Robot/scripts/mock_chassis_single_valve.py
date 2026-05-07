import argparse
import json
import socket
import time
from pathlib import Path


COMMON_PACKET = {
    "direction": "cw",
}


VALVE_PROFILES = {
    1: {
        "valve_id": 1,
        "init_joint": [-105.588, 43.486, -154.706, 82.930, -100.088, -110.896],
        "approach_rpy_rad": [-2.728, -1.517, 2.665],
        "init_pose_base": {
            "x_mm": -203.146,
            "y_mm": 235.360,
            "z_mm": 352.304,
            "rx_rad": -2.728,
            "ry_rad": -1.517,
            "rz_rad": 2.665,
        },
        "notes": "valve 1: previous physical valve pose from 2026-04-27 packet",
    },
    2: {
        "valve_id": 2,
        "init_joint": [27.816, -14.892, -45.733, 0.354, -117.052, -21.362],
        "approach_rpy_rad": [3.132, -0.040, -2.280],
        "init_pose_base": {
            "x_mm": -453.468,
            "y_mm": -240.897,
            "z_mm": 533.249,
            "rx_rad": 3.132,
            "ry_rad": -0.040,
            "rz_rad": -2.280,
        },
        "notes": "valve 2: latest teach pendant pose from 2026-04-27 screenshot",
    },
}


def clone_jsonable(value):
    return json.loads(json.dumps(value, ensure_ascii=True))


def build_profile_packet(valve_id):
    if valve_id not in VALVE_PROFILES:
        valid_ids = ", ".join(str(v) for v in sorted(VALVE_PROFILES))
        raise ValueError(f"unknown valve_id={valve_id}; valid valve ids: {valid_ids}")

    packet = clone_jsonable(COMMON_PACKET)
    packet.update(clone_jsonable(VALVE_PROFILES[valve_id]))
    return packet


def normalize_packet(packet):
    packet = clone_jsonable(packet)
    if not str(packet.get("task_id", "")).strip():
        valve_id = packet.get("valve_id", "unknown")
        packet["task_id"] = f"single-valve-{valve_id}-{int(time.time() * 1000)}"
    else:
        packet["task_id"] = str(packet["task_id"])
    return packet


def load_packet(packet_file, valve_id):
    if packet_file:
        text = Path(packet_file).read_text(encoding="utf-8")
        packet = json.loads(text)
    else:
        packet = build_profile_packet(valve_id)

    return normalize_packet(packet)


def print_available_valves():
    print("[mock-chassis] built-in valve profiles:")
    for valve_id in sorted(VALVE_PROFILES):
        packet = build_profile_packet(valve_id)
        pose = packet["init_pose_base"]
        joint_text = ", ".join(f"{float(v):.3f}" for v in packet["init_joint"])
        rpy_text = ", ".join(f"{float(v):.3f}" for v in packet["approach_rpy_rad"])
        pose_text = (
            f"x={float(pose['x_mm']):.3f}mm "
            f"y={float(pose['y_mm']):.3f}mm "
            f"z={float(pose['z_mm']):.3f}mm"
        )
        print(f"  {valve_id}: {packet.get('notes', '')}")
        print(f"     joint_deg=[{joint_text}]")
        print(f"     approach_rpy_rad=[{rpy_text}] {pose_text}")


def main():
    parser = argparse.ArgumentParser(description="Mock local chassis sender for valve test packets.")
    parser.add_argument(
        "--valve-id",
        type=int,
        choices=sorted(VALVE_PROFILES),
        default=None,
        help="Built-in valve profile to send. Required unless --packet-file is set.",
    )
    parser.add_argument(
        "--packet-file",
        type=str,
        default="",
        help="Optional full JSON packet file. When set, it overrides --valve-id.",
    )
    parser.add_argument("--list-valves", action="store_true", help="List built-in valve profiles and exit.")
    parser.add_argument("--dry-run", action="store_true", help="Print the selected packet and exit without sending UDP.")
    parser.add_argument("--send-ip", type=str, default="127.0.0.1", help="UDP bridge listen IP.")
    parser.add_argument("--send-port", type=int, default=9100, help="UDP bridge listen port.")
    parser.add_argument("--reply-ip", type=str, default="0.0.0.0", help="Local reply bind IP.")
    parser.add_argument("--reply-port", type=int, default=9101, help="Local reply bind port.")
    parser.add_argument(
        "--timeout",
        type=float,
        default=0.0,
        help="Seconds to wait for the bridge reply. Use 0 or a negative value to wait forever.",
    )
    parser.add_argument("--no-wait", action="store_true", help="Send packet and exit without waiting for reply.")
    args = parser.parse_args()

    if args.list_valves:
        print_available_valves()
        return

    if not args.packet_file and args.valve_id is None:
        valid_ids = ", ".join(str(v) for v in sorted(VALVE_PROFILES))
        parser.error(f"choose --valve-id from [{valid_ids}], or pass --packet-file")

    packet = load_packet(args.packet_file, args.valve_id)
    payload = json.dumps(packet, ensure_ascii=True).encode("utf-8")

    print("[mock-chassis] selected packet:")
    print(json.dumps(packet, ensure_ascii=False, indent=2))

    if args.dry_run:
        return

    recv_sock = None
    if not args.no_wait:
        recv_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        recv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        recv_sock.bind((args.reply_ip, args.reply_port))
        recv_sock.settimeout(None if float(args.timeout) <= 0.0 else float(args.timeout))

    send_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    try:
        send_sock.sendto(payload, (args.send_ip, args.send_port))
        print(f"[mock-chassis] sent to {args.send_ip}:{args.send_port}")

        if recv_sock is None:
            return

        wait_text = "forever" if float(args.timeout) <= 0.0 else f"up to {float(args.timeout):.1f}s"
        print(f"[mock-chassis] waiting reply on {args.reply_ip}:{args.reply_port} ({wait_text}) ...")
        data, addr = recv_sock.recvfrom(4096)
        reply_text = data.decode("utf-8", errors="replace")
        print(f"[mock-chassis] reply from {addr[0]}:{addr[1]}")
        try:
            reply_obj = json.loads(reply_text)
            print(json.dumps(reply_obj, ensure_ascii=False, indent=2))
        except Exception:
            print(reply_text)
    except socket.timeout:
        print(f"[mock-chassis] timed out after {args.timeout:.1f}s without reply")
        raise SystemExit(1)
    finally:
        send_sock.close()
        if recv_sock is not None:
            recv_sock.close()


if __name__ == "__main__":
    main()
