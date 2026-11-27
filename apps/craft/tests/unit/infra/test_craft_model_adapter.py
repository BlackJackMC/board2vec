from unittest.mock import Mock

import numpy as np

from infra import craft_model_adapter
from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board


def _create_adapter(monkeypatch):
    model = Mock()
    monkeypatch.setattr(
        craft_model_adapter.runtime,
        "load_model",
        lambda: model,
    )
    return craft_model_adapter.CraftInferenceAdapter(), model


def _create_board() -> Board:
    return Board(
        id="board-001",
        data=b"image-data",
        extension=".png",
    )


def test_predict_converts_boxes_to_domain_coordinates(monkeypatch) -> None:
    adapter, model = _create_adapter(monkeypatch)

    score_text = np.zeros((100, 100), dtype=np.float32)
    score_link = np.zeros((100, 100), dtype=np.float32)

    boxes = [
        np.array(
            [
                [10, 20],
                [40, 20],
                [40, 50],
                [10, 50],
            ],
            dtype=np.float32,
        )
    ]

    monkeypatch.setattr(
        craft_model_adapter.runtime,
        "infer",
        Mock(return_value=(score_text, score_link, 0.5)),
    )
    get_boxes = Mock(return_value=(boxes, None))
    monkeypatch.setattr(craft_model_adapter.craft_utils, "getDetBoxes", get_boxes)

    result = adapter.predict(_create_board())

    assert result == [
        BoundingBox.from_xyxy(40, 80, 160, 200),
    ]

    craft_model_adapter.runtime.infer.assert_called_once_with(
        model,
        b"image-data",
    )


def test_predict_passes_configured_thresholds(monkeypatch) -> None:
    adapter, _ = _create_adapter(monkeypatch)

    monkeypatch.setattr(
        craft_model_adapter.runtime,
        "infer",
        Mock(return_value=(np.zeros((10, 10)), np.zeros((10, 10)), 1.0)),
    )
    get_boxes = Mock(return_value=([], None))
    monkeypatch.setattr(craft_model_adapter.craft_utils, "getDetBoxes", get_boxes)

    adapter.predict(_create_board())

    args = get_boxes.call_args.args
    assert args[2:] == (0.7, 0.4, 0.4, False)


def test_predict_returns_empty_list_when_no_text_is_detected(monkeypatch) -> None:
    adapter, _ = _create_adapter(monkeypatch)

    monkeypatch.setattr(
        craft_model_adapter.runtime,
        "infer",
        Mock(return_value=(np.zeros((10, 10)), np.zeros((10, 10)), 1.0)),
    )
    monkeypatch.setattr(
        craft_model_adapter.craft_utils,
        "getDetBoxes",
        Mock(return_value=([], None)),
    )

    assert adapter.predict(_create_board()) == []


def test_predict_skips_invalid_bounding_boxes(monkeypatch) -> None:
    adapter, _ = _create_adapter(monkeypatch)

    boxes = [
        np.array(
            [
                [10, 10],
                [20, 20],
                [30, 30],
                [40, 40],
            ],
            dtype=np.float32,
        ),
        np.array(
            [
                [50, 50],
                [80, 50],
                [80, 80],
                [50, 80],
            ],
            dtype=np.float32,
        ),
    ]

    monkeypatch.setattr(
        craft_model_adapter.runtime,
        "infer",
        Mock(return_value=(np.zeros((100, 100)), np.zeros((100, 100)), 1.0)),
    )
    monkeypatch.setattr(
        craft_model_adapter.craft_utils,
        "getDetBoxes",
        Mock(return_value=(boxes, None)),
    )

    result = adapter.predict(_create_board())

    assert result == [
        BoundingBox.from_xyxy(100, 100, 160, 160),
    ]


def test_predict_preserves_valid_box_order(monkeypatch) -> None:
    adapter, _ = _create_adapter(monkeypatch)

    first_box = np.array(
        [[50, 10], [70, 10], [70, 30], [50, 30]],
        dtype=np.float32,
    )
    second_box = np.array(
        [[10, 10], [30, 10], [30, 30], [10, 30]],
        dtype=np.float32,
    )

    monkeypatch.setattr(
        craft_model_adapter.runtime,
        "infer",
        Mock(return_value=(np.zeros((100, 100)), np.zeros((100, 100)), 1.0)),
    )
    monkeypatch.setattr(
        craft_model_adapter.craft_utils,
        "getDetBoxes",
        Mock(return_value=([first_box, second_box], None)),
    )

    result = adapter.predict(_create_board())

    assert result == [
        BoundingBox.from_xyxy(100, 20, 140, 60),
        BoundingBox.from_xyxy(20, 20, 60, 60),
    ]


import pytest


@pytest.mark.parametrize(
    "target_ratio",
    [0, -1.0, float("nan"), float("inf"), float("-inf")],
)
def test_predict_rejects_invalid_target_ratio(
    monkeypatch,
    target_ratio: float,
) -> None:
    adapter, _ = _create_adapter(monkeypatch)

    monkeypatch.setattr(
        craft_model_adapter.runtime,
        "infer",
        Mock(
            return_value=(
                np.zeros((10, 10)),
                np.zeros((10, 10)),
                target_ratio,
            )
        ),
    )
    get_boxes = Mock(return_value=([], None))
    monkeypatch.setattr(
        craft_model_adapter.craft_utils,
        "getDetBoxes",
        get_boxes,
    )

    with pytest.raises(
        ValueError,
        match="Target ratio must be a finite positive number",
    ):
        adapter.predict(_create_board())

    get_boxes.assert_not_called()
