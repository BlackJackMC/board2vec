from abc import ABC, abstractmethod
from collections.abc import Sequence

from domain.entities import Board
from domain.bounding_box import BoundingBox
from collections.abc import Sequence


class DetectionModelGateway(ABC):
    @abstractmethod
    def predict(self, board: Board) -> Sequence[BoundingBox]:
        pass
