from abc import ABC, abstractmethod
from collections.abc import Sequence

from app.dtos.vectorization import VectorizationResultDTO
from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board


class SvgModelGateway(ABC):
    @abstractmethod
    def predict(
        self,
        board: Board,
        bounding_box: Sequence[BoundingBox],
        *,
        task_id: str | None = None,
    ) -> VectorizationResultDTO:
        raise NotImplementedError
