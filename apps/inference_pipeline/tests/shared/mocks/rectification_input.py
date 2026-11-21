import json
from pathlib import Path

from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def get_mock_rectification_input(
    video_id: str,
    frame_id: str,
) -> tuple[Board, BoundingBox]:
    keyframe_path = DATA_DIR / "keyframes" / video_id / f"{frame_id}.png"
    obb_path = DATA_DIR / "obb" / video_id / f"{frame_id}.json"

    board = Board(
        id=f"{video_id}_{frame_id}",
        data=keyframe_path.read_bytes(),
        extension=keyframe_path.suffix,
    )

    with obb_path.open("r", encoding="utf-8") as f:
        obb_data = json.load(f)

    bounding_box = BoundingBox(
        [(point["x"], point["y"]) for point in obb_data["board_obb"]]
    )

    return board, bounding_box
