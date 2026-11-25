from dataclasses import dataclass

from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board


@dataclass(frozen=True, slots=True)
class RectificationResultDTO:
    board: Board
    width: int
    height: int
    original_width: int = 0
    original_height: int = 0
    source_polygon: BoundingBox | None = None

    @property
    def size(self) -> tuple[int, int]:
        return (self.width, self.height)

    @property
    def original_size(self) -> tuple[int, int]:
        return (self.original_width, self.original_height)


@dataclass(frozen=True, slots=True)
class DerectificationResultDTO:
    svg: str
    width: int
    height: int

    @property
    def size(self) -> tuple[int, int]:
        return (self.width, self.height)
