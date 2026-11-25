from concurrent import futures

import grpc
import pytest

from app.dtos.classification import (
    ClassificationResultDTO,
    ClassificationScoresDTO,
    RegionClassificationDTO,
)
from infra.grpc.generated import common_pb2, siglip2_pb2, siglip2_pb2_grpc
from infra.SigLIP2 import SigLIP2
from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board
from packages.domain.region_type import RegionType


class _FakeSigLIP2Servicer(siglip2_pb2_grpc.SigLIP2ServiceServicer):
    def __init__(self) -> None:
        self.requests: list[siglip2_pb2.ClassifyRegionsRequest] = []

    def ClassifyRegions(self, request, context):
        self.requests.append(request)
        # Return results in reverse order to verify region_id alignment
        return siglip2_pb2.ClassifyRegionsResponse(
            results=[
                siglip2_pb2.RegionClassification(
                    region_id="1",
                    label=common_pb2.REGION_TYPE_SKETCH,
                    scores=siglip2_pb2.ClassScores(handwriting=0.1, sketch=0.9),
                ),
                siglip2_pb2.RegionClassification(
                    region_id="0",
                    label=common_pb2.REGION_TYPE_HANDWRITING,
                    scores=siglip2_pb2.ClassScores(handwriting=0.85, sketch=0.15),
                ),
            ]
        )


@pytest.fixture
def siglip2_server():
    servicer = _FakeSigLIP2Servicer()
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
    siglip2_pb2_grpc.add_SigLIP2ServiceServicer_to_server(servicer, server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    try:
        yield f"127.0.0.1:{port}", servicer
    finally:
        server.stop(grace=0)


def test_siglip2_empty_boxes_returns_empty_dto(siglip2_server) -> None:
    target, servicer = siglip2_server
    board = Board(id="board-1", data=b"data", extension=".png")

    with SigLIP2(target=target) as model:
        result = model.predict(board, [])

    assert result == ClassificationResultDTO(results=())
    assert servicer.requests == []


def test_siglip2_predict_returns_ordered_classification_dto(siglip2_server) -> None:
    target, servicer = siglip2_server
    board = Board(id="board-1", data=b"image-bytes", extension=".png")
    boxes = [
        BoundingBox.from_xyxy(0, 0, 50, 50),
        BoundingBox.from_xyxy(60, 0, 120, 50),
    ]

    with SigLIP2(target=target) as model:
        result = model.predict(board, boxes)

    assert isinstance(result, ClassificationResultDTO)
    assert len(servicer.requests) == 1
    assert servicer.requests[0].board.id == "board-1"
    assert servicer.requests[0].board.data == b"image-bytes"
    assert result.labels == (RegionType.HANDWRITING, RegionType.SKETCH)
    assert result.results == (
        RegionClassificationDTO(
            region_id="0",
            label=RegionType.HANDWRITING,
            scores=ClassificationScoresDTO(handwriting=0.85, sketch=0.15),
        ),
        RegionClassificationDTO(
            region_id="1",
            label=RegionType.SKETCH,
            scores=ClassificationScoresDTO(handwriting=0.1, sketch=0.9),
        ),
    )
