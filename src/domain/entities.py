from dataclasses import dataclass

@dataclass
class Board:
    id: str

@dataclass
class Task:
    id: str
    board_url: str