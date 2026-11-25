from unittest.mock import create_autospec
from uuid import UUID

import pytest

from apps.inksight.src.app.interfaces.handwriting_vectorizer import (
    HandwritingVectorizerGateway,
)
from apps.inksight.src.app.interfaces.image_store import ImageStoreGateway
from apps.inksight.src.app.use_cases.vectorize_handwriting import (
    VectorizeHandwritingUseCase,
)
from apps.inksight.src.domain.entities import HandwritingRegion
from packages.domain.bounding_box import BoundingBox

IMAGE_ID = str(UUID(int=1))
SVG_A = '<svg xmlns="http://www.w3.org/2000/svg" id="a"/>'
SVG_B = '<svg xmlns="http://www.w3.org/2000/svg" id="b"/>'


@pytest.fixture
def gateways():
    store = create_autospec(ImageStoreGateway, instance=True, spec_set=True)
    vectorizer = create_autospec(
        HandwritingVectorizerGateway, instance=True, spec_set=True
    )
    store.read.return_value = b"fake image"
    return store, vectorizer


@pytest.fixture
def regions():
    return [
        HandwritingRegion(str(UUID(int=2)), BoundingBox.from_xyxy(10, 20, 30, 40)),
        HandwritingRegion(str(UUID(int=3)), BoundingBox.from_xyxy(50, 20, 70, 40)),
    ]


def test_execute_matches_each_svg_to_its_region(gateways, regions):
    store, vectorizer = gateways
    vectorizer.vectorize.return_value = [SVG_A, SVG_B]
    use_case = VectorizeHandwritingUseCase(store, vectorizer)

    results = use_case.execute(IMAGE_ID, regions)

    store.read.assert_called_once_with(IMAGE_ID)
    vectorizer.vectorize.assert_called_once_with(
        b"fake image", [region.bounding_box for region in regions]
    )
    assert [(result.region_id, result.svg) for result in results] == [
        (regions[0].region_id, SVG_A),
        (regions[1].region_id, SVG_B),
    ]


def test_execute_rejects_duplicate_ids_before_calling_gateways(gateways, regions):
    store, vectorizer = gateways
    use_case = VectorizeHandwritingUseCase(store, vectorizer)

    with pytest.raises(ValueError, match="unique"):
        use_case.execute(IMAGE_ID, [regions[0], regions[0]])

    store.read.assert_not_called()
    vectorizer.vectorize.assert_not_called()


def test_execute_fails_if_model_returns_too_few_svgs(gateways, regions):
    store, vectorizer = gateways
    vectorizer.vectorize.return_value = [SVG_A]
    use_case = VectorizeHandwritingUseCase(store, vectorizer)

    with pytest.raises(RuntimeError, match="wrong number"):
        use_case.execute(IMAGE_ID, regions)