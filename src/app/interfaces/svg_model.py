from abc import ABC, abstractmethod
from collections.abc import Sequence
from domain.entities import Board
from domain.bounding_box import BoundingBox

class SvgModelGateway(ABC):
    @abstractmethod
    def predict(self, board: Board, bounding_box: Sequence[BoundingBox]) -> Sequence[str]:
        pass