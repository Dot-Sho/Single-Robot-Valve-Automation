import json
import os
import socket
import time

import pyarrow as pa
from dora import Node


class UDPBridge:
    def __init__(self):
        self.listen_ip = os.getenv("UDP_LISTEN_IP", "0.0.0.0")
        self.listen_port = int(os.getenv("UDP_LISTEN_PORT", "9100"))
        self.target_ip = os.getenv("UDP_TARGET_IP", "127.0.0.1")
        self.target_port = int(os.getenv("UDP_TARGET_PORT", "9101"))

        self.recv_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.recv_socket.bind((self.listen_ip, self.listen_port))
        self.recv_socket.settimeout(0.01)

        self.send_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

        print(f"[udp-bridge] listen: {self.listen_ip}:{self.listen_port}")
        print(f"[udp-bridge] target: {self.target_ip}:{self.target_port}")

    def poll_packet(self):
        try:
            data, addr = self.recv_socket.recvfrom(4096)
            text = data.decode("utf-8").strip()
            payload = json.loads(text)
            if "task_id" not in payload:
                payload["task_id"] = f"task-{int(time.time() * 1000)}"
            payload["source_ip"] = addr[0]
            payload["source_port"] = addr[1]
            return payload
        except socket.timeout:
            return None
        except Exception as exc:
            print(f"[udp-bridge] invalid packet: {exc}")
            return None

    def send_reply(self, payload):
        message = json.dumps(payload, ensure_ascii=True)
        self.send_socket.sendto(message.encode("utf-8"), (self.target_ip, self.target_port))
        print(f"[udp-bridge] reply sent: {message}")

    def close(self):
        self.recv_socket.close()
        self.send_socket.close()


def main():
    node = Node()
    bridge = UDPBridge()

    try:
        while True:
            event = node.next(timeout=0.05)

            if event is not None and event["type"] == "INPUT" and event["id"] == "bridge_reply":
                text = event["value"][0].as_py()
                try:
                    payload = json.loads(text)
                except Exception:
                    payload = {"status": "raw", "message": str(text)}
                bridge.send_reply(payload)

            incoming = bridge.poll_packet()
            if incoming is not None:
                node.send_output(
                    "task_packet",
                    pa.array([json.dumps(incoming, ensure_ascii=True)]),
                    metadata={"encoding": "json", "timestamp": time.time()},
                )
                print(f"[udp-bridge] task_packet -> {incoming}")

    except KeyboardInterrupt:
        print("[udp-bridge] stopped")
    finally:
        bridge.close()


if __name__ == "__main__":
    main()
