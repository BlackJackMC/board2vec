from dataclasses import dataclass

from packages.domain.region_type import RegionType


@dataclass(frozen=True, slots=True)
class ClassificationScoresDTO:
    handwriting: float | None = None
    sketch: float | None = None


@dataclass(frozen=True, slots=True)
class RegionClassificationDTO:
    region_id: str
    label: RegionType
    scores: ClassificationScoresDTO | None = None


@dataclass(frozen=True, slots=True)
class ClassificationResultDTO:
    results: tuple[RegionClassificationDTO, ...]

    @property
    def labels(self) -> tuple[RegionType, ...]:
        return tuple(item.label for item in self.results)
