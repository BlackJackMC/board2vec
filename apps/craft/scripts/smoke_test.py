import argparse
import os
import sys
from pathlib import Path

SERVICE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVICE_DIR / "generated"))

import grpc

import craft_pb2
import craft_pb2_grpc


def run_smoke_test(image_id: str = "smoke_test_image_id") -> int:
    host = os.environ.get("CRAFT_HOST", "127.0.0.1")
    if host == "0.0.0.0":
        host = "127.0.0.1"
    port = os.environ.get("CRAFT_PORT", "50051")
    target = f"{host}:{port}"

    print(f"Connecting to CRAFT service at {target}...")
    try:
        with grpc.insecure_channel(target) as channel:
            stub = craft_pb2_grpc.CraftDetectionServiceStub(channel)
            request = craft_pb2.DetectRequest(image_id=image_id)
            response = stub.Detect(request, timeout=30)
    except grpc.RpcError as error:
        print(f"Smoke test FAILED ({error.code().name}): {error.details()}", file=sys.stderr)
        return 1

    if not response.boxes:
        print("Smoke test FAILED: no regions detected.", file=sys.stderr)
        return 1

    print(f"Smoke test PASSED! Detected {len(response.boxes)} regions.")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run CRAFT detection on a known text image.")
    parser.add_argument("image_id", nargs="?", default="smoke_test_image_id")
    raise SystemExit(run_smoke_test(parser.parse_args().image_id))
