from __future__ import annotations

from typing import Protocol


class BoardRecordPort(Protocol):
    status: str
    result_url: str | None
    filename: str
    content_type: str
    size_bytes: int
    polygon: list[list[float]] | None


class BoardRepositoryPort(Protocol):
    def create(
        self, board_id: str, filename: str, content_type: str, size_bytes: int
    ) -> BoardRecordPort: ...

    def get(self, board_id: str) -> BoardRecordPort | None: ...

    def save(self, board_id: str, record: BoardRecordPort) -> None: ...
