from __future__ import annotations

from collections.abc import Callable
from typing import Any


class GrpcPipelineClient:
    def __init__(
        self,
        rpc: Callable[..., Any],
        request_factory: Callable[[str], Any],
        timeout_seconds: float = 10.0,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self._rpc = rpc
        self._request_factory = request_factory
        self._timeout_seconds = timeout_seconds

    def process_board(self, board_id: str) -> Any:
        if not board_id:
            raise ValueError("board_id must not be empty")
        request = self._request_factory(board_id)
        try:
            return self._rpc(request, timeout=self._timeout_seconds)
        except Exception as error:
            raise PipelineUnavailableError("Inference pipeline RPC failed") from error


class PipelineUnavailableError(RuntimeError):
    """Raised when the configured inference pipeline RPC cannot complete."""
