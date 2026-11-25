import io
import json

from PIL import Image
import pytest

from app.dtos.rectification import RectificationResultDTO
from infra.openCV_rectifier import OpenCVRectifier
from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board
from tests.integration.conftest import SHARED_DATA_DIR

pytestmark = pytest.mark.integration


def test_opencv_rectifier_real_keyframe_integration() -> None:
    keyframe_path = SHARED_DATA_DIR / "keyframes" / "vid_0001" / "06480.png"
    obb_path = SHARED_DATA_DIR / "obb" / "vid_0001" / "06480.json"

    if not keyframe_path.is_file() or not obb_path.is_file():
        pytest.skip(f"Missing real sample keyframe/OBB data under {SHARED_DATA_DIR}")

    board = Board(
        id="vid_0001_06480",
        data=keyframe_path.read_bytes(),
        extension=keyframe_path.suffix,
    )
    obb_data = json.loads(obb_path.read_text(encoding="utf-8"))
    polygon = BoundingBox([(point["x"], point["y"]) for point in obb_data["board_obb"]])

    result = OpenCVRectifier().rectify(board, polygon)

    assert isinstance(result, RectificationResultDTO)
    assert result.board.id == board.id
    assert result.board.extension == board.extension
    assert result.width > 0
    assert result.height > 0

    rectified_image = Image.open(io.BytesIO(result.board.data))
    assert rectified_image.size == result.size
