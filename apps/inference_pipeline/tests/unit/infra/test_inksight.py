from concurrent import futures
from uuid import UUID

import grpc
import pytest

from app.dtos.vectorization import RegionVectorizationDTO, VectorizationResultDTO
from infra.grpc.generated import inksight_pb2, inksight_pb2_grpc
from infra.inksight import InkSightModel
from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board


class _FakeInkSightServicer(inksight_pb2_grpc.InkSightServiceServicer):
    def __init__(self, *, return_wrong_count: bool = False) -> None:
        self.return_wrong_count = return_wrong_count
        self.requests: list[inksight_pb2.VectorizeRequest] = []

    def Vectorize(self, request, context):
        self.requests.append(request)
        if self.return_wrong_count:
            return inksight_pb2.VectorizeResponse(results=[])
        return inksight_pb2.VectorizeResponse(
            results=[
                inksight_pb2.VectorizationResult(
                    region_id=region.region_id,
                    svg=f"<svg data-id='{region.region_id}'/>",
                )
                for region in reversed(request.regions)
            ]
        )


def _start_server(servicer: _FakeInkSightServicer):
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
    inksight_pb2_grpc.add_InkSightServiceServicer_to_server(servicer, server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    return server, f"127.0.0.1:{port}"


def test_inksight_empty_boxes_returns_empty_dto() -> None:
    servicer = _FakeInkSightServicer()
    server, target = _start_server(servicer)
    try:
        with InkSightModel(target=target) as model:
            result = model.predict(Board(id="img-1", data=b"", extension=".png"), [])
    finally:
        server.stop(grace=0)

    assert result == VectorizationResultDTO(results=())
    assert servicer.requests == []


def test_inksight_predict_returns_ordered_vectorization_dto() -> None:
    servicer = _FakeInkSightServicer()
    server, target = _start_server(servicer)
    boxes = [
        BoundingBox.from_xyxy(10, 20, 60, 40),
        BoundingBox.from_xyxy(70, 20, 120, 40),
    ]
    try:
        with InkSightModel(target=target) as model:
            result = model.predict(Board(id="img-1", data=b"raw", extension=".png"), boxes)
    finally:
        server.stop(grace=0)

    assert isinstance(result, VectorizationResultDTO)
    assert servicer.requests[0].image_id == "img-1"
    sent_ids = [region.region_id for region in servicer.requests[0].regions]
    assert len(sent_ids) == 2
    for region_id in sent_ids:
        UUID(region_id)
    assert result.results == tuple(
        RegionVectorizationDTO(region_id=rid, svg=f"<svg data-id='{rid}'/>")
        for rid in sent_ids
    )
    assert result.svgs == tuple(f"<svg data-id='{rid}'/>" for rid in sent_ids)


def test_inksight_rejects_wrong_result_count() -> None:
    servicer = _FakeInkSightServicer(return_wrong_count=True)
    server, target = _start_server(servicer)
    boxes = [BoundingBox.from_xyxy(10, 20, 60, 40)]
    try:
        with InkSightModel(target=target) as model:
            with pytest.raises(RuntimeError, match="SVGs"):
                model.predict(Board(id="img-1", data=b"raw", extension=".png"), boxes)
    finally:
        server.stop(grace=0)
