from __future__ import annotations

from typing import Annotated

from beanie import Document, Indexed, Link, PydanticObjectId
from pydantic import Field

from .board import Board
from .status import Status


class Task(Document):
    board: Link[Board]
    status: Annotated[Status, Indexed()] = Field(default=Status.PENDING)

    @property
    def board_id(self) -> PydanticObjectId | None:
        if isinstance(self.board, Board):
            return self.board.id
        return self.board.ref.id

    class Settings:
        name = "tasks"
