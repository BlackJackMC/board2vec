from typing import cast
from unittest.mock import Mock

import pytest
from app.errors import ClassificationInputError, ClassificationModelError
from app.interfaces.classify_regions import ClassifyRegions
from app.interfaces.scored_region_classifier import ScoredRegionClassifier
from app.use_cases.classify_regions import ClassifyRegionsUseCase
from domain.classification import (
    ClassifyRegionsRequest,
    ClassifyRegionsResponse,
    ClassScores,
    Prediction,
    Region,
    RegionClassification,
)

from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board
from packages.domain.region_type import RegionType


@pytest.fixture
def batch() -> ClassifyRegionsRequest:
    return ClassifyRegionsRequest(
        board=Board(None, b"image-bytes", "png"),
        regions=[
            Region("r2", BoundingBox([(0, 0), (12, 2), (10, 15), (0, 12)])),
            Region("r1", BoundingBox.from_xyxy(20, 20, 30, 30)),
        ],
    )


@pytest.fixture
def classifier() -> Mock:
    return Mock(
        spec=ScoredRegionClassifier,
        predict=Mock(return_value=[
            Prediction(RegionType.HANDWRITING, ClassScores(1.0, 0.0)),
            Prediction(RegionType.SKETCH, ClassScores(0.2, 0.8)),
        ]),
    )


def test_use_case_maps_predictions_to_ids_in_request_order(
    batch: ClassifyRegionsRequest, classifier: Mock
) -> None:
    use_case = ClassifyRegionsUseCase(classifier)

    response = use_case.classify(batch)

    assert isinstance(use_case, ClassifyRegions)
    assert response == ClassifyRegionsResponse([
        RegionClassification("r2", RegionType.HANDWRITING, ClassScores(1.0, 0.0)),
        RegionClassification("r1", RegionType.SKETCH, ClassScores(0.2, 0.8)),
    ])
    classifier.predict.assert_called_once_with(
        batch.board, [region.bounding_box for region in batch.regions]
    )
    assert classifier.predict.call_args.args[0] is batch.board
    assert classifier.predict.call_args.args[1][0] is batch.regions[0].bounding_box


@pytest.mark.parametrize("ids", [(None, "r1"), ("", "r1"), ("same", "same")])
def test_optional_empty_and_duplicate_ids_are_preserved(
    ids: tuple[str | None, str | None], batch: ClassifyRegionsRequest, classifier: Mock
) -> None:
    for region, region_id in zip(batch.regions, ids, strict=True):
        region.region_id = region_id

    response = ClassifyRegionsUseCase(classifier).classify(batch)

    assert [result.region_id for result in response.results] == list(ids)


def test_predictions_may_be_a_tuple(batch: ClassifyRegionsRequest, classifier: Mock) -> None:
    classifier.predict.return_value = tuple(classifier.predict.return_value)

    response = ClassifyRegionsUseCase(classifier).classify(batch)

    assert len(response.results) == 2


def test_empty_batch_returns_empty_results_without_inference(
    batch: ClassifyRegionsRequest, classifier: Mock
) -> None:
    batch.regions = []

    assert ClassifyRegionsUseCase(classifier).classify(batch).results == []
    classifier.predict.assert_not_called()


@pytest.mark.parametrize("empty_regions", [False, True])
def test_missing_board_is_rejected_even_for_empty_batch(
    empty_regions: bool, batch: ClassifyRegionsRequest, classifier: Mock
) -> None:
    batch.board = None
    if empty_regions:
        batch.regions = []

    with pytest.raises(ClassificationInputError, match="Board"):
        ClassifyRegionsUseCase(classifier).classify(batch)

    classifier.predict.assert_not_called()


@pytest.mark.parametrize("empty_regions", [False, True])
def test_empty_image_is_rejected_even_for_empty_batch(
    empty_regions: bool, batch: ClassifyRegionsRequest, classifier: Mock
) -> None:
    batch.board = Board(None, b"", "png")
    if empty_regions:
        batch.regions = []

    with pytest.raises(ClassificationInputError, match="image data"):
        ClassifyRegionsUseCase(classifier).classify(batch)

    classifier.predict.assert_not_called()


@pytest.mark.parametrize("index", [0, 1])
def test_missing_box_is_rejected_before_inference(
    index: int, batch: ClassifyRegionsRequest, classifier: Mock
) -> None:
    batch.regions[index].bounding_box = None

    with pytest.raises(ClassificationInputError, match=f"index {index}"):
        ClassifyRegionsUseCase(classifier).classify(batch)

    classifier.predict.assert_not_called()


@pytest.mark.parametrize("count", [0, 1, 3])
def test_wrong_prediction_count_is_a_model_error(
    count: int, batch: ClassifyRegionsRequest, classifier: Mock
) -> None:
    classifier.predict.return_value = (
        classifier.predict.return_value * 2
    )[:count]

    with pytest.raises(ClassificationModelError, match="count"):
        ClassifyRegionsUseCase(classifier).classify(batch)


@pytest.mark.parametrize("error", [ValueError("model input"), RuntimeError("model failed")])
def test_classifier_errors_are_wrapped_with_the_original_cause(
    error: Exception, batch: ClassifyRegionsRequest, classifier: Mock
) -> None:
    classifier.predict.side_effect = error

    with pytest.raises(ClassificationModelError) as caught:
        ClassifyRegionsUseCase(classifier).classify(batch)

    assert caught.value.__cause__ is error
    assert not isinstance(caught.value, ClassificationInputError)


@pytest.mark.parametrize("label", [None, 0, 99, "SKETCH"])
def test_invalid_prediction_labels_are_model_errors(
    label: object, batch: ClassifyRegionsRequest, classifier: Mock
) -> None:
    classifier.predict.return_value[0].label = cast(RegionType, label)

    with pytest.raises(ClassificationModelError, match="label"):
        ClassifyRegionsUseCase(classifier).classify(batch)


@pytest.mark.parametrize("scores", [None, ClassScores(), ClassScores(0.0), ClassScores(sketch=0.0)])
def test_incomplete_prediction_scores_are_model_errors(
    scores: ClassScores | None, batch: ClassifyRegionsRequest, classifier: Mock
) -> None:
    classifier.predict.return_value[0].scores = cast(ClassScores, scores)

    with pytest.raises(ClassificationModelError, match="incomplete scores"):
        ClassifyRegionsUseCase(classifier).classify(batch)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("field", ["handwriting", "sketch"])
def test_nonfinite_prediction_scores_are_model_errors(
    value: float, field: str, batch: ClassifyRegionsRequest, classifier: Mock
) -> None:
    setattr(classifier.predict.return_value[0].scores, field, value)

    with pytest.raises(ClassificationModelError, match="nonfinite scores"):
        ClassifyRegionsUseCase(classifier).classify(batch)
