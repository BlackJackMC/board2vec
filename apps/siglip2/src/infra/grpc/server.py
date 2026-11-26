import logging
import threading
from concurrent.futures import ThreadPoolExecutor

import grpc
import siglip2_pb2
import siglip2_pb2_grpc
from app.errors import (
    ClassificationInputError,
    ClassificationModelError,
    DownloadedImageInvalidError,
    ImageDownloadTooLargeError,
    ImageDownloadUnavailableError,
    ImageNotFoundError,
)
from app.interfaces.classify_regions import ClassifyRegions
from app.use_cases.resolve_board import ResolveBoard
from grpc_health.v1 import health, health_pb2, health_pb2_grpc
from infra.grpc.config import ServerConfig
from infra.grpc.mapper import request_from_proto, response_to_proto
from infra.grpc.validation import validate_image, validate_regions

LOGGER = logging.getLogger(__name__)
SERVICE_NAME = "board2vec.siglip2.v1.SigLIP2Service"


def _ensure_active(context: grpc.ServicerContext) -> None:
    remaining = context.time_remaining()
    if remaining is not None and remaining <= 0:
        context.abort(grpc.StatusCode.DEADLINE_EXCEEDED, "Request deadline exceeded.")
    if not context.is_active():
        context.abort(grpc.StatusCode.CANCELLED, "Request cancelled.")


class SigLIP2Servicer(siglip2_pb2_grpc.SigLIP2ServiceServicer):
    def __init__(
        self,
        use_case: ClassifyRegions,
        max_concurrent_inferences: int = 1,
        board_resolver: ResolveBoard | None = None,
    ) -> None:
        if max_concurrent_inferences < 1:
            raise ValueError("Inference concurrency must be positive.")
        self._use_case = use_case
        self._board_resolver = board_resolver or ResolveBoard()
        self._slots = threading.BoundedSemaphore(max_concurrent_inferences)

    def ClassifyRegions(
        self, request: siglip2_pb2.ClassifyRegionsRequest, context: grpc.ServicerContext
    ) -> siglip2_pb2.ClassifyRegionsResponse:
        _ensure_active(context)
        if not self._slots.acquire(blocking=False):
            context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, "SigLIP2 is busy. Retry later.")
        try:
            try:
                domain_request = request_from_proto(request)
                inline = bool(domain_request.board and domain_request.board.data)
                domain_request = self._board_resolver.execute(
                    domain_request, timeout_seconds=context.time_remaining()
                )
                try:
                    image_size = validate_image(domain_request)
                except ClassificationInputError as error:
                    if not inline:
                        raise DownloadedImageInvalidError(
                            "CDN object is not a usable image."
                        ) from error
                    raise
            except ClassificationInputError as error:
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(error))
            except ImageNotFoundError:
                context.abort(grpc.StatusCode.NOT_FOUND, "Image was not found on CDN.")
            except ImageDownloadTooLargeError:
                context.abort(
                    grpc.StatusCode.RESOURCE_EXHAUSTED, "CDN image exceeds the download limit."
                )
            except ImageDownloadUnavailableError:
                _ensure_active(context)
                context.abort(grpc.StatusCode.UNAVAILABLE, "CDN image retrieval is unavailable.")
            except DownloadedImageInvalidError:
                context.abort(
                    grpc.StatusCode.FAILED_PRECONDITION, "CDN object is not a usable image."
                )
            except Exception:
                LOGGER.exception("Unexpected SigLIP2 request mapping error")
                context.abort(grpc.StatusCode.INTERNAL, "Unexpected SigLIP2 error.")

            _ensure_active(context)
            try:
                validate_regions(domain_request, image_size)
            except ClassificationInputError as error:
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(error))
            except Exception:
                LOGGER.exception("Unexpected SigLIP2 region validation error")
                context.abort(grpc.StatusCode.INTERNAL, "Unexpected SigLIP2 error.")

            try:
                response = response_to_proto(self._use_case.classify(domain_request))
            except ClassificationInputError as error:
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(error))
            except ClassificationModelError:
                LOGGER.exception("SigLIP2 classification failed")
                context.abort(grpc.StatusCode.INTERNAL, "SigLIP2 classification failed.")
            except Exception:
                LOGGER.exception("Unexpected SigLIP2 error")
                context.abort(grpc.StatusCode.INTERNAL, "Unexpected SigLIP2 error.")
            _ensure_active(context)
            LOGGER.info("Classified %d regions", len(response.results))
            return response
        finally:
            self._slots.release()


class SigLIP2Server:
    def __init__(
        self,
        use_case: ClassifyRegions,
        config: ServerConfig,
        board_resolver: ResolveBoard | None = None,
    ) -> None:
        self._config = config
        self._executor = ThreadPoolExecutor(max_workers=config.rpc_workers)
        self._health = health.HealthServicer()
        self._health.set("", health_pb2.HealthCheckResponse.NOT_SERVING)
        self._health.set(SERVICE_NAME, health_pb2.HealthCheckResponse.NOT_SERVING)
        self._server = grpc.server(
            self._executor,
            maximum_concurrent_rpcs=config.rpc_workers,
            options=[
                ("grpc.max_receive_message_length", config.max_message_bytes),
                ("grpc.max_send_message_length", config.max_message_bytes),
            ],
        )
        siglip2_pb2_grpc.add_SigLIP2ServiceServicer_to_server(
            SigLIP2Servicer(use_case, config.max_concurrent_inferences, board_resolver),
            self._server,
        )
        health_pb2_grpc.add_HealthServicer_to_server(self._health, self._server)
        try:
            self.port = self._server.add_insecure_port(config.address)
            if not self.port:
                raise RuntimeError(f"Could not bind SigLIP2 server to {config.address}.")
        except Exception:
            self._server.stop(0)
            self._executor.shutdown(wait=True)
            raise

    def start(self) -> None:
        self._server.start()
        self._health.set("", health_pb2.HealthCheckResponse.SERVING)
        self._health.set(SERVICE_NAME, health_pb2.HealthCheckResponse.SERVING)

    def stop(self) -> None:
        self._health.enter_graceful_shutdown()
        self._server.stop(self._config.shutdown_grace_seconds).wait()
        self._executor.shutdown(wait=True)
