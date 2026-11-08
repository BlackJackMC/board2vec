from abc import ABC, abstractmethod
from collections.abc import Sequence

from domain.bounding_box import BoundingBox
from domain.entities import Board


class BoardRectifierGateway(ABC):
    @abstractmethod
    def rectify(
        self,
        image: bytes,
        polygon: list[list[float]],
    ) -> tuple[bytes, tuple[int, int]]:
        pass


class RectifyBoardUseCaseInterface(ABC):
    @abstractmethod
    def execute(
        self,
        board: Board,
        polygon: list[list[float]],
    ) -> tuple[Board, tuple[int, int], Sequence[BoundingBox]]:
        pass