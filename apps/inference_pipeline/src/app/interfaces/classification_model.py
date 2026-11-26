from abc import ABC, abstractmethod
from collections.abc import Sequence

from app.dtos.classification import ClassificationResultDTO
from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board


class ClassificationModelGateway(ABC):
    @abstractmethod
    def predict(
        self,
        board: Board,
        bounding_box: Sequence[BoundingBox],
    ) -> ClassificationResultDTO:
        raise NotImplementedError
