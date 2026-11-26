import argparse
import os
import sys

import grpc
from grpc_health.v1 import health_pb2, health_pb2_grpc

DEFAULT_SERVICE = "deepsketch.v1.DeepSketchService"


def check_health(
    target: str,
    service: str = DEFAULT_SERVICE,
    timeout: float = 3.0,
) -> bool:
    try:
        with grpc.insecure_channel(target) as channel:
            stub = health_pb2_grpc.HealthStub(channel)
            response = stub.Check(
                health_pb2.HealthCheckRequest(service=service),
                timeout=timeout,
            )
            return response.status == health_pb2.HealthCheckResponse.SERVING
    except grpc.RpcError:
        return False


def main(argv: list[str] | None = None) -> int:
    default_port = os.environ.get("DEEPSKETCH_PORT", "50054")
    parser = argparse.ArgumentParser(
        description="Check DeepSketch gRPC server readiness."
    )
    parser.add_argument(
        "--target",
        default=f"127.0.0.1:{default_port}",
        help="gRPC server address (host:port).",
    )
    parser.add_argument(
        "--service",
        default=DEFAULT_SERVICE,
        help="gRPC health service name.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=3.0,
        help="Health check timeout in seconds.",
    )
    args = parser.parse_args(argv)
    ok = check_health(args.target, service=args.service, timeout=args.timeout)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
