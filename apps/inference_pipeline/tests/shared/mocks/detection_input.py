from pathlib import Path

from packages.domain.entities import Board

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def get_mock_detection_input(video_id: str, frame_id: str) -> Board:
    keyframe_path = DATA_DIR / "keyframes" / video_id
    keyframe_path = keyframe_path / f"{frame_id}.png"

    board = Board(
        id=f"{video_id}_{frame_id}",
        data=keyframe_path.read_bytes(),
        extension=keyframe_path.suffix,
    )
    return board
