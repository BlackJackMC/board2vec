import os
from concurrent import futures

import grpc
from grpc_health.v1 import health, health_pb2, health_pb2_grpc

import craft_pb2
import craft_pb2_grpc
from app.use_cases.detect_regions import DetectRegions
from infra.cdn_image_retriever import CdnImageRetriever
from infra.craft_model_adapter import CraftInferenceAdapter
from infra.grpc.craft_detection_servicer import CraftDetectionServicer
from infra.mock_image_retriever import MockImageRetriever


def main() -> None:
    use_mock = os.environ.get("CRAFT_USE_MOCK", "true").lower() == "true"
    retriever = MockImageRetriever() if use_mock else CdnImageRetriever()
    detector = CraftInferenceAdapter()
    use_case = DetectRegions(
        image_retriever=retriever,
        detector=detector,
    )
    servicer = CraftDetectionServicer(use_case=use_case)

    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=int(os.environ.get("CRAFT_RPC_WORKERS", "4"))),
        options=[
            (
                "grpc.max_receive_message_length",
                int(os.environ.get("CRAFT_MAX_MESSAGE_BYTES", "16777216")),
            ),
        ],
    )

    craft_pb2_grpc.add_CraftDetectionServiceServicer_to_server(servicer, server)
    health_service = health.HealthServicer()
    health_pb2_grpc.add_HealthServicer_to_server(health_service, server)
    service_name = craft_pb2.DESCRIPTOR.services_by_name["CraftDetectionService"].full_name
    health_service.set(service_name, health_pb2.HealthCheckResponse.SERVING)

    host = os.environ.get("CRAFT_HOST", "0.0.0.0")
    port = os.environ.get("CRAFT_PORT", "50051")
    server.add_insecure_port(f"{host}:{port}")

    server.start()
    server.wait_for_termination()


if __name__ == "__main__":
    main()
