from collections.abc import Callable, Sequence
from app.interfaces.rectify_board import (
    BoardRectifierGateway,
    RectifyBoardUseCaseInterface,
)

from app.interfaces.detection_model import DetectionModelGateway
from domain.bounding_box import BoundingBox
from domain.entities import Board

class RectifyBoardUseCase(RectifyBoardUseCaseInterface):
    def __init__(
        self, 
        rectifier: BoardRectifierGateway, 
        detector: DetectionModelGateway
    ) -> None:
        self._rectifier = rectifier
        self._detector = detector

    def execute(
        self,
        board: Board,
        polygon: list[list[float]],
    ) -> tuple[Board, tuple[int, int], Sequence[BoundingBox]]:
        rectified_png, size = self._rectifier.rectify(board.data,polygon)
        rectified_board = Board(id=board.id, data=rectified_png)
        boxes = self._detector.predict(rectified_board)
        return rectified_board, size, boxes
