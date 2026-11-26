import os
import sys

import grpc
from grpc_health.v1 import health_pb2, health_pb2_grpc

SERVICE_NAME = "board2vec.siglip2.v1.SigLIP2Service"


def main() -> int:
    target = f"127.0.0.1:{os.environ.get('SIGLIP2_PORT', '50052')}"
    try:
        with grpc.insecure_channel(target) as channel:
            response = health_pb2_grpc.HealthStub(channel).Check(
                health_pb2.HealthCheckRequest(service=SERVICE_NAME), timeout=2
            )
        return 0 if response.status == health_pb2.HealthCheckResponse.SERVING else 1
    except grpc.RpcError as error:
        print(f"SigLIP2 health check failed: {error.code().name}", file=sys.stderr)
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
