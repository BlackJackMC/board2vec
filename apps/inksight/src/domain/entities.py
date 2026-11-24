from packages.domain.bounding_box import BoundingBox

from dataclasses import dataclass
from uuid import UUID

from .exceptions import InvalidIdentifierError


def validate_uuid(
    value: str, 
    field_name: str,
) -> str:
    if not isinstance(value, str):
            raise InvalidIdentifierError(
                  f"{field_name} must be a string"
            )

    try:
        parsed = UUID(value)
    except ValueError as error:
        raise InvalidIdentifierError(
            f"{field_name} must be a valid UUID"
        ) from error

    canonical = str(parsed)

    if value != canonical:
        raise InvalidIdentifierError(
            f"{field_name} must be a canonical UUID"
        )

    return canonical

@dataclass(frozen=True, slots=True)
class HandwritingRegion:
     region_id: str
     bounding_box: BoundingBox

     def __post_init__(self) -> None:
        validate_uuid(
            self.region_id,
            "region_id",
        )

        if not isinstance(
            self.bounding_box,
            BoundingBox,
        ):
            raise TypeError(
                "bounding_box must be a BoundingBox"
            )