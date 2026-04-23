import argparse
import json
import socket
import time
from pathlib import Path


DEFAULT_PACKET = {
    "ready": True,
    "task_id": "single-valve-local-test",
    "valve_id": 1,
    "direction": "ccw",
    "stop_policy": "tighten_detect",
    "target_turn_deg": 180.0,
    "init_joint": [-5.598, 101.285, -163.130, 5.973, -27.015, -4.036],
    "approach_rpy_rad": [-0.771, -1.540, 0.721],
    "init_pose_base": {
        "x_mm": -302.285,
        "y_mm": 17.043,
        "z_mm": 355.425,
        "rx_rad": -0.771,
        "ry_rad": -1.540,
        "rz_rad": 0.721,
    },
    "notes": "single valve local test packet from updated teach pendant snapshot",
}


def load_packet(packet_file):
    if not packet_file:
        default_packet_file = Path(__file__).resolve().with_name("single_valve_packet.json")
        if default_packet_file.exists():
            text = default_packet_file.read_text(encoding="utf-8")
            packet = json.loads(text)
        else:
            packet = dict(DEFAULT_PACKET)
    else:
        text = Path(packet_file).read_text(encoding="utf-8")
        packet = json.loads(text)

    packet = json.loads(json.dumps(packet, ensure_ascii=True))
    packet["ready"] = bool(packet.get("ready", True))
    packet["task_id"] = str(packet.get("task_id") or f"single-valve-{int(time.time() * 1000)}")
    return packet


def main():
    parser = argparse.ArgumentParser(description="Mock local chassis sender for one valve test packet.")
    parser.add_argument("--packet-file", type=str, default="", help="Optional JSON file to send instead of the built-in single-valve packet.")
    parser.add_argument("--send-ip", type=str, default="127.0.0.1", help="UDP bridge listen IP.")
    parser.add_argument("--send-port", type=int, default=9100, help="UDP bridge listen port.")
    parser.add_argument("--reply-ip", type=str, default="0.0.0.0", help="Local reply bind IP.")
    parser.add_argument("--reply-port", type=int, default=9101, help="Local reply bind port.")
    parser.add_argument("--timeout", type=float, default=120.0, help="Seconds to wait for the bridge reply.")
    parser.add_argument("--no-wait", action="store_true", help="Send packet and exit without waiting for reply.")
    args = parser.parse_args()

    packet = load_packet(args.packet_file)
    payload = json.dumps(packet, ensure_ascii=True).encode("utf-8")

    recv_sock = None
    if not args.no_wait:
        recv_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        recv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        recv_sock.bind((args.reply_ip, args.reply_port))
        recv_sock.settimeout(args.timeout)

    send_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    try:
        print("[mock-chassis] send packet:")
        print(json.dumps(packet, ensure_ascii=False, indent=2))
        send_sock.sendto(payload, (args.send_ip, args.send_port))
        print(f"[mock-chassis] sent to {args.send_ip}:{args.send_port}")

        if recv_sock is None:
            return

        print(f"[mock-chassis] waiting reply on {args.reply_ip}:{args.reply_port} ...")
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
