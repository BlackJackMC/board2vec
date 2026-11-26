from concurrent import futures

import grpc
import pytest

from app.dtos.detection import DetectionResultDTO
from infra.craft import CraftDetector
from infra.grpc.generated import common_pb2, craft_pb2, craft_pb2_grpc
from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board


class _FakeCraftServicer(craft_pb2_grpc.CraftDetectionServiceServicer):
    def __init__(self) -> None:
        self.received_image_ids: list[str] = []

    def Detect(self, request, context):
        self.received_image_ids.append(request.image_id)
        return craft_pb2.DetectResponse(
            boxes=[
                common_pb2.BoundingBox(
                    corners=[
                        common_pb2.Point(x=10, y=20),
                        common_pb2.Point(x=110, y=20),
                        common_pb2.Point(x=110, y=80),
                        common_pb2.Point(x=10, y=80),
                    ]
                )
            ]
        )


@pytest.fixture
def craft_server():
    servicer = _FakeCraftServicer()
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
    craft_pb2_grpc.add_CraftDetectionServiceServicer_to_server(servicer, server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    try:
        yield f"127.0.0.1:{port}", servicer
    finally:
        server.stop(grace=0)


def test_craft_predict_returns_detection_dto(craft_server) -> None:
    target, servicer = craft_server
    board = Board(id="board-123", data=b"png-bytes", extension=".png")

    with CraftDetector(target=target) as detector:
        result = detector.predict(board)

    assert isinstance(result, DetectionResultDTO)
    assert servicer.received_image_ids == ["board-123"]
    assert result.boxes == (BoundingBox.from_xyxy(10, 20, 110, 80),)


def test_craft_predict_requires_board_id(craft_server) -> None:
    target, _ = craft_server
    board = Board(id=None, data=b"png-bytes", extension=".png")

    with CraftDetector(target=target) as detector:
        with pytest.raises(ValueError, match="Board id"):
            detector.predict(board)
