from abc import ABC, abstractmethod
from collections.abc import Sequence

from packages.domain.bounding_box import Point
from packages.domain.entities import Board


class ImageNotFoundError(Exception):
    pass


class ImageStoreUnavailableError(Exception):
    pass


class ImageReader(ABC):
    @abstractmethod
    def read(self, board_id: str, extension: str = ".png") -> bytes:
        raise NotImplementedError


class VectorizationGateway(ABC):
    @abstractmethod
    def predict(
        self,
        board: Board,
        regions: Sequence[Sequence[Point]],
        refine: bool,
        rdp: bool,
    ) -> Sequence[str]:
        raise NotImplementedError
