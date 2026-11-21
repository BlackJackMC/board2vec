import io
from collections.abc import Sequence
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from infra.SigLIP2 import SigLIP2
from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board
from packages.domain.region_type import RegionType
from tests.shared.mocks.classification_input import get_mock_classification_input

ARTIFACTS_DIR = Path(__file__).resolve().parents[2] / "artifacts"

REGION_COLORS: dict[RegionType, tuple[int, int, int]] = {
    RegionType.HANDWRITING: (0, 180, 0),
    RegionType.SKETCH: (220, 50, 0),
}


def visualize_predictions(
    board: Board,
    bounding_boxes: Sequence[BoundingBox],
    predictions: Sequence[RegionType],
    probabilities: Sequence[Sequence[float]],
    output_path: Path,
) -> None:
    image = Image.open(io.BytesIO(board.data)).convert("RGB")
    draw = ImageDraw.Draw(image)

    for idx, (box, pred, probs) in enumerate(
        zip(bounding_boxes, predictions, probabilities, strict=True)
    ):
        color = REGION_COLORS.get(pred, (0, 120, 255))
        polygon = [*box.corners, box.corners[0]]
        draw.line(polygon, fill=color, width=3)

        x_min = min(p[0] for p in box.corners)
        y_min = min(p[1] for p in box.corners)
        hw_prob = probs[RegionType.HANDWRITING.value]
        sk_prob = probs[RegionType.SKETCH.value]
        label = f"#{idx} {pred.name} (HW:{hw_prob:.3f}, SK:{sk_prob:.3f})"

        text_bbox = draw.textbbox((x_min, max(0.0, y_min - 16)), label)
        draw.rectangle(text_bbox, fill=color)
        draw.text((text_bbox[0], text_bbox[1]), label, fill=(255, 255, 255))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


@pytest.fixture
def mock_input() -> tuple[Board, Sequence[BoundingBox]]:
    return get_mock_classification_input(video_id="vid_0001", frame_id="06480")


@pytest.fixture
def model() -> SigLIP2:
    return SigLIP2()


def test_siglip2_predict_returns_region_types(
    model: SigLIP2,
    mock_input: tuple[Board, Sequence[BoundingBox]],
) -> None:
    board, bounding_boxes = mock_input

    predictions, probabilities = model.predict(board, bounding_boxes, return_probs=True)

    assert len(predictions) == len(bounding_boxes)
    assert len(probabilities) == len(bounding_boxes)
    assert all(isinstance(pred, RegionType) for pred in predictions)

    output_path = ARTIFACTS_DIR / f"siglip2_{board.id}.png"
    visualize_predictions(board, bounding_boxes, predictions, probabilities, output_path)
