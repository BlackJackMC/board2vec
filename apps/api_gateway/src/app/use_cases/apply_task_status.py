from __future__ import annotations

from collections.abc import Callable

from app.ports.board_repository import BoardRepositoryPort


class ApplyPipelineTaskStatus:
    def __init__(
        self,
        repository: BoardRepositoryPort,
        result_url_builder: Callable[[str], str] | None = None,
    ) -> None:
        self._repository = repository
        self._result_url_builder = result_url_builder

    def execute(self, event_type: str, board_id: str) -> bool:
        board = self._repository.get(board_id)
        if board is None:
            return False

        updated = False
        if event_type == "Task.Created":
            if board.status == "pending":
                board.status = "processing"
                updated = True
        elif event_type == "Task.Completed":
            if board.status in {"pending", "processing"}:
                board.status = "completed"
                if self._result_url_builder is not None and board.result_url is None:
                    board.result_url = self._result_url_builder(board_id)
                updated = True
        elif event_type == "Task.Failed":
            if board.status in {"pending", "processing"}:
                board.status = "failed"
                updated = True
        else:
            raise ValueError(f"Unsupported pipeline task event: {event_type}")

        if updated:
            self._repository.save(board_id, board)

        return True
