from collections.abc import Iterator
import os

import pytest

from app.dtos.detection import DetectionResultDTO
from infra.craft import DEFAULT_DETECTION_SERVICE_URL, CraftDetector
from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board
from tests.integration.conftest import resolve_grpc_service

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def craft_target() -> Iterator[str]:
    yield from resolve_grpc_service(
        service_name="CRAFT",
        image_env_var="CRAFT_TEST_IMAGE",
        url_env_var="DETECTION_SERVICE_URL",
        default_url=DEFAULT_DETECTION_SERVICE_URL,
        container_port=50051,
    )


def test_craft_detect_integration(craft_target: str) -> None:
    image_id = os.getenv("CRAFT_TEST_IMAGE_ID", "vid_0001_06480")
    board = Board(id=image_id, data=b"", extension=".png")

    with CraftDetector(target=craft_target) as detector:
        result = detector.predict(board)

    assert isinstance(result, DetectionResultDTO)
    assert all(isinstance(box, BoundingBox) for box in result.boxes)
    assert all(len(box.corners) == 4 for box in result.boxes)
