from __future__ import annotations

from typing import Protocol


class InferencePipelinePort(Protocol):
    """Gateway-facing port for asking the inference pipeline to process a board."""

    def process_board(self, board_id: str) -> object: ...
