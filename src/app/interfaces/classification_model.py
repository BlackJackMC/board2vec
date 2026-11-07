from abc import ABC, abstractmethod
from collections.abc import Sequence
from domain.entities import Board
from domain.bounding_box import BoundingBox
from domain.region_type import RegionType

class ClassificationModelGateway(ABC):
    @abstractmethod
    def predict(self, board: Board, bounding_box: Sequence[BoundingBox]) -> Sequence[RegionType]:
        pass
