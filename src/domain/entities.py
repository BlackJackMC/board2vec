from dataclasses import dataclass

@dataclass
class Board:
    id: str
    data: bytes

@dataclass
class Task:
    id: str
    board_id: str


@dataclass
class RectificationRequest:
    image: bytes
    polygon: list[list[float]]
