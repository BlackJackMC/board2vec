import io
from collections.abc import Sequence
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from infra.craft import CraftDetector
from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board
from tests.shared.mocks.detection_input import get_mock_detection_input

ROOT_DIR = Path(__file__).resolve().parents[3]
ARTIFACTS_DIR = ROOT_DIR / "tests" / "artifacts"


def visualize_predictions(
    board: Board,
    bounding_boxes: Sequence[BoundingBox],
    output_path: Path,
) -> None:
    image_data = io.BytesIO(board.data)
    image = Image.open(image_data)
    image = image.convert("RGB")
    draw = ImageDraw.Draw(image)

    for index, box in enumerate(bounding_boxes):
        points = list(box.corners)
        points.append(points[0])
        draw.line(points, fill=(0, 180, 0), width=3)

        position = box.corners[0]
        draw.text(position, str(index), fill=(220, 50, 0))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


@pytest.fixture
def mock_input() -> Board:
    return get_mock_detection_input(video_id="vid_0009", frame_id="99090")


@pytest.fixture
def model() -> CraftDetector:
    python_path = ROOT_DIR / ".venv-craft" / "Scripts" / "python.exe"
    weights_path = ROOT_DIR / "data" / "models" / "craft" / "craft_mlt_25k.pth"

    return CraftDetector(
        python=python_path,
        weights=weights_path,
        device="cpu",
    )


def test_craft_predict_returns_bounding_boxes(
    model: CraftDetector,
    mock_input: Board,
) -> None:
    board = mock_input
    bounding_boxes = model.predict(board)

    assert len(bounding_boxes) > 0
    for box in bounding_boxes:
        assert isinstance(box, BoundingBox)
        assert len(box.corners) == 4

    output_path = ARTIFACTS_DIR / f"craft_{board.id}.png"
    visualize_predictions(board, bounding_boxes, output_path)

    print("Detected boxes:", len(bounding_boxes))
    print("Output:", output_path)
