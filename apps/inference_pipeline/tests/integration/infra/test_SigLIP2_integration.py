from collections.abc import Iterator

import pytest

from app.dtos.classification import ClassificationResultDTO, RegionClassificationDTO
from infra.SigLIP2 import DEFAULT_CLASSIFICATION_SERVICE_URL, SigLIP2
from packages.domain.region_type import RegionType
from tests.integration.conftest import (
    load_sample_board_and_aabb,
    resolve_grpc_service,
)

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def siglip2_target() -> Iterator[str]:
    yield from resolve_grpc_service(
        service_name="SigLIP2",
        image_env_var="SIGLIP2_TEST_IMAGE",
        url_env_var="CLASSIFICATION_SERVICE_URL",
        default_url=DEFAULT_CLASSIFICATION_SERVICE_URL,
        container_port=50052,
    )


def test_siglip2_classify_regions_integration(siglip2_target: str) -> None:
    board, boxes = load_sample_board_and_aabb()
    sample_boxes = boxes[:5]

    with SigLIP2(target=siglip2_target) as classifier:
        result = classifier.predict(board, sample_boxes)

    assert isinstance(result, ClassificationResultDTO)
    assert len(result.results) == len(sample_boxes)
    assert len(result.labels) == len(sample_boxes)
    for item in result.results:
        assert isinstance(item, RegionClassificationDTO)
        assert isinstance(item.label, RegionType)
        if item.scores is not None:
            if item.scores.handwriting is not None:
                assert 0.0 <= item.scores.handwriting <= 1.0
            if item.scores.sketch is not None:
                assert 0.0 <= item.scores.sketch <= 1.0
