from abc import ABC, abstractmethod
from collections.abc import Sequence

from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board


class DetectionModelGateway(ABC):
    @abstractmethod
    def predict(self, board: Board) -> Sequence[BoundingBox]:
        raise NotImplementedError
