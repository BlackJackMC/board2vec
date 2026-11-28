from __future__ import annotations

from dataclasses import dataclass


@dataclass
class BoardRecord:
    status: str = "pending"
    result_url: str | None = None
    filename: str = ""
    content_type: str = ""
    size_bytes: int = 0
    polygon: list[list[float]] | None = None


class MemoryBoardRepository:
    def __init__(self) -> None:
        self._boards: dict[str, BoardRecord] = {}

    def create(
        self, board_id: str, filename: str, content_type: str, size_bytes: int
    ) -> BoardRecord:
        record = BoardRecord(
            filename=filename,
            content_type=content_type,
            size_bytes=size_bytes,
        )
        self._boards[board_id] = record
        return record

    def get(self, board_id: str) -> BoardRecord | None:
        return self._boards.get(board_id)

    def save(self, board_id: str, record: BoardRecord) -> None:
        self._boards[board_id] = record

    def clear(self) -> None:
        self._boards.clear()


board_repository = MemoryBoardRepository()
