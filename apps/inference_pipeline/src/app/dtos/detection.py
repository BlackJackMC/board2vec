from dataclasses import dataclass

from packages.domain.bounding_box import BoundingBox


@dataclass(frozen=True, slots=True)
class DetectionResultDTO:
    boxes: tuple[BoundingBox, ...]
