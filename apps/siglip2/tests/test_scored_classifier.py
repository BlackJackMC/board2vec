from unittest.mock import Mock

import pytest

from app.interfaces.scored_region_classifier import ScoredRegionClassifier
from domain.classification import ClassScores, Prediction
from infra.scored_classifier import ScoredClassifierAdapter
from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board
from packages.domain.region_type import RegionType


@pytest.fixture
def board() -> Board:
    return Board(id=None, data=b"image", extension="png")


@pytest.fixture
def boxes() -> list[BoundingBox]:
    return [
        BoundingBox.from_xyxy(0, 0, 10, 10),
        BoundingBox.from_xyxy(20, 20, 30, 30),
    ]


def test_adapter_delegates_to_existing_model_and_preserves_order(
    board: Board, boxes: list[BoundingBox]
) -> None:
    model = Mock()
    model.predict.return_value = (
        [RegionType.SKETCH, RegionType.HANDWRITING],
        [[0.0, 1.0], [0.8, 0.2]],
    )
    adapter = ScoredClassifierAdapter(model)

    predictions = adapter.predict(board, boxes)

    assert isinstance(adapter, ScoredRegionClassifier)
    assert predictions == [
        Prediction(RegionType.SKETCH, ClassScores(handwriting=0.0, sketch=1.0)),
        Prediction(RegionType.HANDWRITING, ClassScores(handwriting=0.8, sketch=0.2)),
    ]
    model.predict.assert_called_once_with(board, boxes, return_probs=True)
    assert model.predict.call_args.args[0] is board
    assert model.predict.call_args.args[1] is boxes


def test_empty_batch_does_not_call_model(board: Board) -> None:
    model = Mock()

    assert ScoredClassifierAdapter(model).predict(board, []) == []
    model.predict.assert_not_called()


@pytest.mark.parametrize("label_count, score_count", [(0, 2), (1, 2), (3, 2), (2, 1), (2, 3)])
def test_mismatched_counts_are_rejected(
    label_count: int, score_count: int, board: Board, boxes: list[BoundingBox]
) -> None:
    model = Mock()
    model.predict.return_value = (
        [RegionType.HANDWRITING] * label_count,
        [[0.8, 0.2]] * score_count,
    )

    with pytest.raises(RuntimeError, match="per box"):
        ScoredClassifierAdapter(model).predict(board, boxes)


@pytest.mark.parametrize("pair", [[], [0.8], [0.8, 0.1, 0.1]])
def test_each_prediction_requires_two_scores(
    pair: list[float], board: Board, boxes: list[BoundingBox]
) -> None:
    model = Mock()
    model.predict.return_value = ([RegionType.HANDWRITING] * 2, [[0.8, 0.2], pair])

    with pytest.raises(RuntimeError, match="two scores"):
        ScoredClassifierAdapter(model).predict(board, boxes)


@pytest.mark.parametrize("label", [None, 0, 1, 99, "HANDWRITING"])
def test_labels_must_use_shared_domain_enum(
    label: object, board: Board, boxes: list[BoundingBox]
) -> None:
    model = Mock()
    model.predict.return_value = ([RegionType.HANDWRITING, label], [[0.8, 0.2], [0.2, 0.8]])

    with pytest.raises(RuntimeError, match="invalid label"):
        ScoredClassifierAdapter(model).predict(board, boxes)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_scores_are_rejected(
    value: float, board: Board, boxes: list[BoundingBox]
) -> None:
    model = Mock()
    model.predict.return_value = ([RegionType.HANDWRITING] * 2, [[value, 0.2], [0.8, 0.2]])

    with pytest.raises(RuntimeError, match="nonfinite"):
        ScoredClassifierAdapter(model).predict(board, boxes)


def test_model_failure_is_not_converted_to_a_prediction(
    board: Board, boxes: list[BoundingBox]
) -> None:
    model = Mock()
    error = RuntimeError("Model failed")
    model.predict.side_effect = error

    with pytest.raises(RuntimeError) as caught:
        ScoredClassifierAdapter(model).predict(board, boxes)

    assert caught.value is error
