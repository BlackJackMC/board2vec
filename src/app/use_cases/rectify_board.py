from collections.abc import Callable
from domain.entities import Board

Rectifier = Callable[[bytes, list[list[float]]], tuple[bytes, tuple[int, int]]]

class RectifyBoardUseCase:
    def __init__(self, rectifier: Rectifier) -> None:
        self._rectifier = rectifier

    def execute(
        self,
        board: Board,
        polygon: list[list[float]],
    ) -> tuple[Board, tuple[int, int]]:
        rectified_png, size = self._rectifier(board.data, polygon)
        return Board(id=board.id, data=rectified_png), size
