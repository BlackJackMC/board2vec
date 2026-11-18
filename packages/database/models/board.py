from __future__ import annotations

from typing import TYPE_CHECKING

from beanie import BackLink, Document
from pydantic import Field

if TYPE_CHECKING:
    from .task import Task


class Board(Document):
    tasks: list[BackLink[Task]] = Field(
        default_factory=list,
        json_schema_extra={"original_field": "board"},
    )

    class Settings:
        name = "boards"
