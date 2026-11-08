from abc import ABC, abstractmethod
from domain.entities import Board
from domain.bounding_box import BoundingBox

class BoardRectifierGateway(ABC):
    @abstractmethod
    def rectify(
        self,
        board: Board,
        bounding_box: BoundingBox
    ) -> tuple[Board, tuple[int, int]]:
        pass
