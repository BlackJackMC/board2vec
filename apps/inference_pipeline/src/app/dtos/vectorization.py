from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RegionVectorizationDTO:
    region_id: str
    svg: str


@dataclass(frozen=True, slots=True)
class VectorizationResultDTO:
    results: tuple[RegionVectorizationDTO, ...]
    request_id: str | None = None

    @property
    def svgs(self) -> tuple[str, ...]:
        return tuple(item.svg for item in self.results)
