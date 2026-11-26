from collections.abc import Iterator
from xml.etree import ElementTree as ET

import pytest

from app.dtos.vectorization import RegionVectorizationDTO, VectorizationResultDTO
from infra.deepsketch import DEFAULT_SKETCH_SVG_SERVICE_URL, DeepSketchModel
from tests.integration.conftest import (
    make_synthetic_board_and_boxes,
    resolve_grpc_service,
)

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def deepsketch_target() -> Iterator[str]:
    yield from resolve_grpc_service(
        service_name="DeepSketch",
        image_env_var="DEEPSKETCH_TEST_IMAGE",
        url_env_var="SKETCH_SVG_SERVICE_URL",
        default_url=DEFAULT_SKETCH_SVG_SERVICE_URL,
        container_port=50054,
    )


def test_deepsketch_vectorize_batch_integration(deepsketch_target: str) -> None:
    board, boxes = make_synthetic_board_and_boxes()

    with DeepSketchModel(target=deepsketch_target) as model:
        result = model.predict(board, boxes, task_id="integration-test-task")

    assert isinstance(result, VectorizationResultDTO)
    assert result.request_id is not None
    assert len(result.results) == len(boxes)
    for item in result.results:
        assert isinstance(item, RegionVectorizationDTO)
        root = ET.fromstring(item.svg)
        assert root.tag.endswith("svg")
