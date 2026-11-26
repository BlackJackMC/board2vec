from __future__ import annotations

import logging
import math
import threading
import time

import grpc

import deepsketch_pb2
import deepsketch_pb2_grpc
from packages.domain.bounding_box import Point
from packages.domain.entities import Board

from app.interfaces.ports import (
    ImageNotFoundError,
    ImageStoreUnavailableError,
)
from app.use_cases.vectorize_sketch import VectorizeSketchUseCase

logger = logging.getLogger(__name__)


def _is_oom_error(error: BaseException) -> bool:
    return (
        isinstance(error, MemoryError)
        or type(error).__name__ == "OutOfMemoryError"
        or "out of memory" in str(error).lower()
    )


class DeepSketchServicer(deepsketch_pb2_grpc.DeepSketchServiceServicer):
    def __init__(
        self,
        use_case: VectorizeSketchUseCase,
        inference_lock: threading.Lock | None = None,
    ) -> None:
        self.use_case = use_case
        self.inference_lock = (
            threading.Lock() if inference_lock is None else inference_lock
        )

    def _parse_request(
        self,
        request: deepsketch_pb2.VectorizeBatchRequest,
        context: grpc.ServicerContext,
    ) -> tuple[Board, list[str], list[list[Point]], bool, bool]:
        if not request.request_id.strip():
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                "request_id must not be empty",
            )
        board_id = (
            request.board.id.strip() if request.board.HasField("id") else ""
        )
        if not request.board.data and not board_id:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                "board.data or board.id must be provided",
            )

        refine = True
        rdp = False
        if request.HasField("options"):
            if request.options.HasField("refine"):
                refine = request.options.refine
            if request.options.HasField("rdp"):
                rdp = request.options.rdp

        region_ids: list[str] = []
        seen_ids: set[str] = set()
        regions: list[list[Point]] = []

        for region in request.regions:
            region_id = region.region_id.strip()
            if not region_id or region_id in seen_ids:
                context.abort(
                    grpc.StatusCode.INVALID_ARGUMENT,
                    f"Invalid or duplicate region_id: {region_id!r}",
                )
            seen_ids.add(region_id)

            raw_corners = region.bounding_box.corners
            if len(raw_corners) != 4:
                context.abort(
                    grpc.StatusCode.INVALID_ARGUMENT,
                    f"Region '{region_id}' must have exactly 4 corners",
                )

            corners: list[Point] = []
            for corner in raw_corners:
                if not math.isfinite(corner.x) or not math.isfinite(corner.y):
                    context.abort(
                        grpc.StatusCode.INVALID_ARGUMENT,
                        f"Region '{region_id}' contains non-finite coordinates",
                    )
                corners.append((float(corner.x), float(corner.y)))

            region_ids.append(region_id)
            regions.append(corners)

        board = Board(
            id=(request.board.id if request.board.HasField("id") else None) or None,
            data=request.board.data,
            extension=request.board.extension,
        )
        return board, region_ids, regions, refine, rdp

    def VectorizeBatch(
        self,
        request: deepsketch_pb2.VectorizeBatchRequest,
        context: grpc.ServicerContext,
    ) -> deepsketch_pb2.VectorizeBatchResponse:
        started = time.perf_counter()
        board, region_ids, regions, refine, rdp = self._parse_request(
            request, context
        )

        if not regions:
            return deepsketch_pb2.VectorizeBatchResponse(
                request_id=request.request_id,
                results=[],
            )

        try:
            with self.inference_lock:
                if not context.is_active():
                    context.abort(
                        grpc.StatusCode.CANCELLED,
                        "Request cancelled before inference started",
                    )
                svgs = self.use_case.execute(
                    board=board,
                    regions=regions,
                    refine=refine,
                    rdp=rdp,
                )
        except grpc.RpcError:
            raise
        except ValueError as error:
            logger.warning(
                "VectorizeBatch request_id=%s status=invalid error=%s",
                request.request_id,
                error,
            )
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(error))
        except ImageNotFoundError as error:
            logger.warning(
                "VectorizeBatch request_id=%s status=not_found error=%s",
                request.request_id,
                error,
            )
            context.abort(grpc.StatusCode.NOT_FOUND, str(error))
        except ImageStoreUnavailableError as error:
            logger.warning(
                "VectorizeBatch request_id=%s status=unavailable error=%s",
                request.request_id,
                error,
            )
            context.abort(grpc.StatusCode.UNAVAILABLE, str(error))
        except Exception as error:
            if _is_oom_error(error):
                logger.exception(
                    "VectorizeBatch request_id=%s status=oom", request.request_id
                )
                context.abort(
                    grpc.StatusCode.RESOURCE_EXHAUSTED,
                    "Insufficient memory for DeepSketch inference",
                )
            logger.exception(
                "VectorizeBatch request_id=%s status=internal", request.request_id
            )
            context.abort(
                grpc.StatusCode.INTERNAL,
                "Internal server error during vectorization",
            )

        results = [
            deepsketch_pb2.RegionResult(region_id=region_id, svg=svg)
            for region_id, svg in zip(region_ids, svgs, strict=True)
        ]
        logger.info(
            "VectorizeBatch request_id=%s regions=%d refine=%s rdp=%s duration_ms=%.1f",
            request.request_id,
            len(results),
            refine,
            rdp,
            (time.perf_counter() - started) * 1000.0,
        )
        return deepsketch_pb2.VectorizeBatchResponse(
            request_id=request.request_id,
            results=results,
        )
