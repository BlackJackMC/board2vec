from abc import ABC, abstractmethod
from collections.abc import Sequence

from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board
from packages.domain.region_type import RegionType


class ClassificationModelGateway(ABC):
    @abstractmethod
    def predict(
        self, board: Board, bounding_box: Sequence[BoundingBox]
    ) -> Sequence[RegionType]:
        raise NotImplementedError
