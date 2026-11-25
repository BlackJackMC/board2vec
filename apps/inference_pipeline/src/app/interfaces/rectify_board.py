from abc import ABC, abstractmethod

from app.dtos.rectification import DerectificationResultDTO, RectificationResultDTO
from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board


class BoardRectifierGateway(ABC):
    @abstractmethod
    def rectify(
        self,
        board: Board,
        bounding_box: BoundingBox,
    ) -> RectificationResultDTO:
        raise NotImplementedError

    @abstractmethod
    def derectify(
        self,
        svg: str,
        rectification: RectificationResultDTO,
    ) -> DerectificationResultDTO:
        raise NotImplementedError
