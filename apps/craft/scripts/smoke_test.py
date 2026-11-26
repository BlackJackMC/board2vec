import os
import sys
from pathlib import Path

SERVICE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVICE_DIR / "generated"))
sys.path.insert(0, str(SERVICE_DIR / "src"))

import grpc

import craft_pb2
import craft_pb2_grpc


def run_smoke_test():
    host = os.environ.get("CRAFT_HOST", "127.0.0.1")
    port = os.environ.get("CRAFT_PORT", "50051")
    target = f"{host}:{port}"

    print(f"Connecting to CRAFT service at {target}...")
    try:
        channel = grpc.insecure_channel(target)
        stub = craft_pb2_grpc.CraftDetectionServiceStub(channel)

        request = craft_pb2.DetectRequest(image_id="smoke_test_image_id")
        response = stub.Detect(request, timeout=5)

        print(f"Smoke test PASSED! Detected {len(response.boxes)} regions.")
        sys.exit(0)
    except grpc.RpcError as e:
        print(f"Status: {e.code()}")
        print(f"Details: {e.details()}")
        print(f"Debug: {e.debug_error_string()}")
        sys.exit(1)


if __name__ == "__main__":
    run_smoke_test()
