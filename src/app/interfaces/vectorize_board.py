from abc import ABC, abstractmethod
from collections.abc import Sequence

from domain.bounding_box import BoundingBox
from domain.entities import Board


class VectorizeBoardUseCaseInterface(ABC):
    @abstractmethod
    def execute(
        self,
        board: Board,
        size: tuple[int, int],
        boxes: Sequence[BoundingBox],
    ) -> str:
        pass