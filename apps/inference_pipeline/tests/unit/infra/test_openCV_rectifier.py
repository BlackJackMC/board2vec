import io
from pathlib import Path

import pytest
from PIL import Image

from infra.openCV_rectifier import OpenCVRectifier
from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board
from tests.shared.mocks.rectification_input import get_mock_rectification_input

ARTIFACTS_DIR = Path(__file__).resolve().parents[2] / "artifacts"


def save_rectified_board(
    rectified_board: Board,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(rectified_board.data)


@pytest.fixture
def mock_input() -> tuple[Board, BoundingBox]:
    return get_mock_rectification_input(video_id="vid_0001", frame_id="06480")


@pytest.fixture
def rectifier() -> OpenCVRectifier:
    return OpenCVRectifier()


def test_opencv_rectifier_returns_rectified_board_and_size(
    rectifier: OpenCVRectifier,
    mock_input: tuple[Board, BoundingBox],
) -> None:
    board, bounding_box = mock_input

    rectified_board, size = rectifier.rectify(board, bounding_box)

    assert isinstance(rectified_board, Board)
    assert rectified_board.id == board.id
    assert rectified_board.extension == board.extension
    assert len(rectified_board.data) > 0

    width, height = size
    assert width > 0
    assert height > 0

    rectified_image = Image.open(io.BytesIO(rectified_board.data))
    assert rectified_image.size == (width, height)

    output_path = ARTIFACTS_DIR / f"rectifier_{rectified_board.id}{rectified_board.extension}"
    save_rectified_board(rectified_board, output_path)
