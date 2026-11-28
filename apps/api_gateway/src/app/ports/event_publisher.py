from __future__ import annotations

from typing import Protocol


class BoardEventPublishError(RuntimeError):
    """Raised when the board-uploaded event cannot be published."""


class BoardEventPublisherPort(Protocol):
    def publish_board_uploaded(
        self,
        board_id: str,
        trace_id: str,
        polygon: list[list[float]] | None = None,
    ) -> None: ...
