from concurrent import futures
import logging
import signal
import threading

import grpc
from grpc_health.v1 import health, health_pb2, health_pb2_grpc

import deepsketch_pb2_grpc

from app.interfaces.ports import ImageReader, VectorizationGateway
from app.use_cases.vectorize_sketch import VectorizeSketchUseCase
from config import ServiceConfig, load_config
from infra.grpc.servicer import DeepSketchServicer

SERVICE_NAME = "deepsketch.v1.DeepSketchService"
MAX_MESSAGE_BYTES = 64 * 1024 * 1024
SHUTDOWN_GRACE_SECONDS = 30.0
logger = logging.getLogger(__name__)


def create_server(
    config: ServiceConfig,
    gateway: VectorizationGateway | None = None,
    image_reader: ImageReader | None = None,
) -> tuple[grpc.Server, health.HealthServicer]:
    health_servicer = health.HealthServicer()
    health_servicer.set("", health_pb2.HealthCheckResponse.NOT_SERVING)
    health_servicer.set(SERVICE_NAME, health_pb2.HealthCheckResponse.NOT_SERVING)

    if gateway is None:
        from infra.model import DeepSketchModel

        gateway = DeepSketchModel(
            udf_weights=config.udf_weights,
            ndc_weights=config.ndc_weights,
            device=config.device,
        )

    if image_reader is None and config.garage_endpoint:
        from infra.cdn.garage import GarageConfig, GarageImageReader

        image_reader = GarageImageReader(
            GarageConfig(
                endpoint=config.garage_endpoint,
                bucket=config.garage_bucket,
                region=config.garage_region,
                access_key=config.garage_access_key,
                secret_key=config.garage_secret_key,
            )
        )

    use_case = VectorizeSketchUseCase(gateway=gateway, image_reader=image_reader)
    servicer = DeepSketchServicer(use_case=use_case)

    options = [
        ("grpc.max_receive_message_length", MAX_MESSAGE_BYTES),
        ("grpc.max_send_message_length", MAX_MESSAGE_BYTES),
    ]
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=4),
        options=options,
    )
    deepsketch_pb2_grpc.add_DeepSketchServiceServicer_to_server(servicer, server)
    health_pb2_grpc.add_HealthServicer_to_server(health_servicer, server)

    health_servicer.set("", health_pb2.HealthCheckResponse.SERVING)
    health_servicer.set(SERVICE_NAME, health_pb2.HealthCheckResponse.SERVING)
    return server, health_servicer


def serve(config: ServiceConfig | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    service_config = load_config() if config is None else config
    server, health_servicer = create_server(service_config)
    address = f"{service_config.host}:{service_config.port}"
    if server.add_insecure_port(address) == 0:
        raise RuntimeError(f"Failed to bind gRPC server on {address}")

    stop_event = threading.Event()

    def _handle_signal(signum: int, _frame: object) -> None:
        logger.info("Received signal %s, initiating graceful shutdown", signum)
        stop_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _handle_signal)
        except ValueError:
            pass

    server.start()
    logger.info(
        "DeepSketch gRPC server listening on %s (device=%s)",
        address,
        service_config.device,
    )

    try:
        while not stop_event.wait(timeout=0.5):
            pass
    except KeyboardInterrupt:
        pass
    finally:
        health_servicer.set("", health_pb2.HealthCheckResponse.NOT_SERVING)
        health_servicer.set(
            SERVICE_NAME, health_pb2.HealthCheckResponse.NOT_SERVING
        )
        server.stop(SHUTDOWN_GRACE_SECONDS).wait(
            timeout=SHUTDOWN_GRACE_SECONDS + 1.0
        )
        logger.info("DeepSketch gRPC server stopped")


if __name__ == "__main__":
    serve()
