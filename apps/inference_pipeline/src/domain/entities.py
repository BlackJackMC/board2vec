from dataclasses import dataclass

@dataclass
class Board:
    id: str | None
    data: bytes
    extension: str

@dataclass
class Task:
    id: str
    board_id: str
