from dataclasses import dataclass
from math import isfinite
from uuid import UUID

from packages.domain.bounding_box import BoundingBox

def validate_uuid(value: str) -> None:
    if not isinstance(value, str):
        raise ValueError("UUID is invalid")

    try:
        parsed = UUID(value)
    except ValueError as exc:
        raise ValueError("Invalid UUID") from exc

    if str(parsed) != value:
        raise ValueError("UUID must use canonical format")


@dataclass(frozen=True)
class HandwritingRegion:
     region_id: str
     bounding_box: BoundingBox

     def __post_init__(self) -> None:
        validate_uuid(self.region_id)

        if not isinstance(
            self.bounding_box,
            BoundingBox,
        ):
            raise TypeError(
                "bounding_box must be a BoundingBox"
            )

        corners = self.bounding_box.corners
        if len(set(corners)) != 4:
            raise ValueError("Region must have four distinct corners")

        for x, y in corners:
            if not isfinite(x) or not isfinite(y) or x < 0 or y < 0:
                raise ValueError("Region coordinates must be finite and non-negative")

@dataclass(frozen=True)
class VectorizationResult:
    region_id: str
    svg: str

    def __post_init__(self) -> None:
        validate_uuid(self.region_id)
        if not isinstance(self.svg, str) or not self.svg.strip():
            raise ValueError("SVG must be a non-blank string")