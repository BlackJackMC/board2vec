from collections.abc import Iterator
import os
from xml.etree import ElementTree as ET

import pytest

from app.dtos.vectorization import RegionVectorizationDTO, VectorizationResultDTO
from infra.inksight import DEFAULT_HANDWRITING_SVG_SERVICE_URL, InkSightModel
from packages.domain.entities import Board
from tests.integration.conftest import (
    load_sample_board_and_aabb,
    resolve_grpc_service,
)

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def inksight_target() -> Iterator[str]:
    yield from resolve_grpc_service(
        service_name="InkSight",
        image_env_var="INKSIGHT_TEST_IMAGE",
        url_env_var="HANDWRITING_SVG_SERVICE_URL",
        default_url=DEFAULT_HANDWRITING_SVG_SERVICE_URL,
        container_port=50053,
    )


def test_inksight_vectorize_integration(inksight_target: str) -> None:
    board, boxes = load_sample_board_and_aabb()
    image_id = os.getenv("INKSIGHT_TEST_IMAGE_ID", board.id or "vid_0001_06480")
    request_board = Board(id=image_id, data=board.data, extension=board.extension)
    sample_boxes = boxes[:2]

    with InkSightModel(target=inksight_target) as model:
        result = model.predict(request_board, sample_boxes)

    assert isinstance(result, VectorizationResultDTO)
    assert len(result.results) == len(sample_boxes)
    for item in result.results:
        assert isinstance(item, RegionVectorizationDTO)
        root = ET.fromstring(item.svg)
        assert root.tag.endswith("svg")
