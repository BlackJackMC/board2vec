import json
from pathlib import Path

from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def get_mock_classification_input(
    video_id: str,
    frame_id: str,
) -> tuple[Board, list[BoundingBox]]:
    keyframe_path = DATA_DIR / "keyframes" / video_id / f"{frame_id}.png"
    aabb_path = DATA_DIR / "aabb" / video_id / f"{frame_id}.json"

    board = Board(
        id=f"{video_id}_{frame_id}",
        data=keyframe_path.read_bytes(),
        extension=keyframe_path.suffix,
    )

    with aabb_path.open("r", encoding="utf-8") as f:
        aabb_data = json.load(f)

    bounding_boxes = [
        BoundingBox.from_xyxy(
            x_min=box["x"],
            y_min=box["y"],
            x_max=box["x"] + box["w"],
            y_max=box["y"] + box["h"],
        )
        for box in aabb_data["boxes"]
    ]

    return board, bounding_boxes
