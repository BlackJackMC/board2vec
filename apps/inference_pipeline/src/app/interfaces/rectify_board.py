from abc import ABC, abstractmethod

from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board


class BoardRectifierGateway(ABC):
    @abstractmethod
    def rectify(
        self,
        board: Board,
        bounding_box: BoundingBox,
    ) -> tuple[Board, tuple[int, int]]:
        raise NotImplementedError
