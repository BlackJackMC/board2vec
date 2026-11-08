from app.interfaces.rectify_board import BoardRectifierGateway
from domain.entities import Board, RectificationRequest


class RectifyBoardUseCase:
    def __init__(
        self,
        rectifier: BoardRectifierGateway,
    ) -> None:
        self._rectifier = rectifier

    def execute(
        self,
        board: Board,
        polygon: list[list[float]],
    ) -> tuple[Board, tuple[int, int]]:
        rectified_png, size = self._rectifier.rectify(
            RectificationRequest(image=board.data, polygon=polygon)
        )
        rectified_board = Board(id=board.id, data=rectified_png)
        return rectified_board, size
