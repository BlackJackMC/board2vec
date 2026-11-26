import os
import socket
import sys


def check_health():
    host = os.environ.get("CRAFT_HOST", "127.0.0.1")
    port = int(os.environ.get("CRAFT_PORT", "50051"))
    try:
        with socket.create_connection((host, port), timeout=5):
            print(f"Healthcheck OK: {host}:{port} is reachable.")
            sys.exit(0)
    except OSError as e:
        print(f"Healthcheck FAILED: {e}")
        sys.exit(1)


if __name__ == "__main__":
    check_health()
