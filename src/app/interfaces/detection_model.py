from abc import ABC, abstractmethod
from domain.entities import Board
from domain.bounding_box import BoundingBox

class DetectionModelGateway(ABC):
    @abstractmethod
    def predict(self, board: Board) -> BoundingBox:
        pass
