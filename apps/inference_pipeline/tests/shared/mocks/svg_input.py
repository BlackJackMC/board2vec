import json
from pathlib import Path

from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def get_mock_svg_input(video_id: str, frame_id: str):
    image_path = DATA_DIR / "keyframes" / video_id / f"{frame_id}.png"
    boxes_path = DATA_DIR / "svg" / video_id / f"{frame_id}.json"

    board = Board(
        id=f"{video_id}_{frame_id}",
        data=image_path.read_bytes(),
        extension=image_path.suffix,
    )
    with boxes_path.open(encoding="utf-8") as file:
        data = json.load(file)

    boxes = []
    for item in data["boxes"]:
        x_min = item["x"]
        y_min = item["y"]
        x_max = x_min + item["w"]
        y_max = y_min + item["h"]
        box = BoundingBox.from_xyxy(x_min, y_min, x_max, y_max)
        boxes.append(box)

    return board, boxes
