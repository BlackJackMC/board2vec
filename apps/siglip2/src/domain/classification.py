from dataclasses import dataclass, field

from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board
from packages.domain.region_type import RegionType


@dataclass
class Region:
    region_id: str | None = None
    bounding_box: BoundingBox | None = None


@dataclass
class ClassScores:
    handwriting: float | None = None
    sketch: float | None = None


@dataclass
class Prediction:
    label: RegionType
    scores: ClassScores


@dataclass
class RegionClassification:
    region_id: str | None = None
    label: RegionType | None = None
    scores: ClassScores | None = None


@dataclass
class ClassifyRegionsRequest:
    board: Board | None = None
    regions: list[Region] = field(default_factory=list)


@dataclass
class ClassifyRegionsResponse:
    results: list[RegionClassification] = field(default_factory=list)
