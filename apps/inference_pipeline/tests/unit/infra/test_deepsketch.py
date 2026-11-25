from concurrent import futures

import grpc
import pytest

from app.dtos.vectorization import RegionVectorizationDTO, VectorizationResultDTO
from infra.deepsketch import DeepSketchModel
from infra.grpc.generated import deepsketch_pb2, deepsketch_pb2_grpc
from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board


class _FakeDeepSketchServicer(deepsketch_pb2_grpc.DeepSketchServiceServicer):
    def __init__(self, *, return_wrong_count: bool = False) -> None:
        self.return_wrong_count = return_wrong_count
        self.requests: list[deepsketch_pb2.VectorizeBatchRequest] = []

    def VectorizeBatch(self, request, context):
        self.requests.append(request)
        if self.return_wrong_count:
            return deepsketch_pb2.VectorizeBatchResponse(request_id=request.request_id, results=[])
        return deepsketch_pb2.VectorizeBatchResponse(
            request_id=request.request_id,
            results=[
                deepsketch_pb2.RegionResult(
                    region_id=region.region_id,
                    svg=f"<svg sketch='{region.region_id}'/>",
                )
                for region in reversed(request.regions)
            ],
        )


def _start_server(servicer: _FakeDeepSketchServicer):
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
    deepsketch_pb2_grpc.add_DeepSketchServiceServicer_to_server(servicer, server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    return server, f"127.0.0.1:{port}"


def test_deepsketch_empty_regions_returns_empty_dto() -> None:
    servicer = _FakeDeepSketchServicer()
    server, target = _start_server(servicer)
    try:
        with DeepSketchModel(target=target) as model:
            result = model.predict(Board("empty", b"", ".png"), [])
    finally:
        server.stop(grace=0)

    assert result == VectorizationResultDTO(results=())
    assert servicer.requests == []


def test_deepsketch_predict_returns_ordered_vectorization_dto() -> None:
    servicer = _FakeDeepSketchServicer()
    server, target = _start_server(servicer)
    boxes = [
        BoundingBox.from_xyxy(20, 20, 100, 100),
        BoundingBox.from_xyxy(120, 20, 200, 100),
    ]
    board = Board(id="board-9", data=b"png-bytes", extension=".png")
    try:
        with DeepSketchModel(target=target, refine=True, rdp=False) as model:
            result = model.predict(board, boxes, task_id="task-42")
    finally:
        server.stop(grace=0)

    assert isinstance(result, VectorizationResultDTO)
    assert result.request_id is not None
    assert servicer.requests[0].task_id == "task-42"
    assert servicer.requests[0].options.refine is True
    assert servicer.requests[0].options.rdp is False
    assert result.results == (
        RegionVectorizationDTO(region_id="0", svg="<svg sketch='0'/>"),
        RegionVectorizationDTO(region_id="1", svg="<svg sketch='1'/>"),
    )
    assert result.svgs == ("<svg sketch='0'/>", "<svg sketch='1'/>")


def test_deepsketch_rejects_wrong_result_count() -> None:
    servicer = _FakeDeepSketchServicer(return_wrong_count=True)
    server, target = _start_server(servicer)
    boxes = [BoundingBox.from_xyxy(20, 20, 100, 100)]
    try:
        with DeepSketchModel(target=target) as model:
            with pytest.raises(RuntimeError, match="SVGs"):
                model.predict(Board("board-9", b"png", ".png"), boxes)
    finally:
        server.stop(grace=0)
