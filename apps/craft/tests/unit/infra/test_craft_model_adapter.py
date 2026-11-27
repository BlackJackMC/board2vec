from unittest.mock import Mock

import numpy as np
import pytest

from infra import craft_model_adapter
from infra.craft_runtime.runtime import InferenceResult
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


def _inference_result(
    image_size: tuple[int, int] = (200, 200),
    resized_size: tuple[int, int] = (200, 200),
) -> InferenceResult:
    width, height = resized_size
    scores = np.zeros(((height + 1) // 2, (width + 1) // 2), dtype=np.float32)
    return InferenceResult(scores, scores.copy(), image_size, resized_size)


def test_predict_converts_boxes_to_domain_coordinates(monkeypatch) -> None:
    adapter, model = _create_adapter(monkeypatch)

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
        Mock(return_value=_inference_result(image_size=(400, 300), resized_size=(200, 120))),
    )
    get_boxes = Mock(return_value=(boxes, None))
    monkeypatch.setattr(craft_model_adapter.craft_utils, "getDetBoxes", get_boxes)

    result = adapter.predict(_create_board())

    assert result == [
        BoundingBox.from_xyxy(40, 100, 160, 250),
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
        Mock(return_value=_inference_result()),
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
        Mock(return_value=_inference_result()),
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
        Mock(return_value=_inference_result()),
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
        Mock(return_value=_inference_result()),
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


@pytest.mark.parametrize(
    ("corners", "expected"),
    [
        ([(94, 44), (106, 44), (106, 62), (94, 62)], BoundingBox.from_xyxy(94, 44, 99, 49)),
        ([(105, 44), (110, 44), (110, 49), (105, 49)], None),
        ([(98.7, 23), (104, 23), (104, 30), (98.7, 30)], None),
        ([(10, 10), (16, 16), (14, 18), (8, 12)], BoundingBox.from_xyxy(8, 10, 16, 18)),
        (
            [(8, 11), (24, 15), (22, 23), (6, 19)],
            BoundingBox([(8, 11), (24, 15), (22, 23), (6, 19)]),
        ),
    ],
    ids=["clipped", "outside", "empty-pixel-crop", "rotated-fallback", "rotated-preserved"],
)
def test_predict_returns_boxes_the_client_can_crop(monkeypatch, corners, expected) -> None:
    adapter, _ = _create_adapter(monkeypatch)
    monkeypatch.setattr(
        craft_model_adapter.runtime,
        "infer",
        Mock(return_value=_inference_result(image_size=(100, 50), resized_size=(200, 100))),
    )
    monkeypatch.setattr(
        craft_model_adapter.craft_utils,
        "getDetBoxes",
        Mock(return_value=([np.float32(corners)], None)),
    )

    result = adapter.predict(_create_board())

    if expected is None:
        assert result == []
    else:
        assert result == [expected]
        assert BoundingBox(result[0].corners) == expected
