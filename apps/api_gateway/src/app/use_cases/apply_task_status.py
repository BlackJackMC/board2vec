from __future__ import annotations

from app.ports.board_repository import BoardRepositoryPort


class ApplyPipelineTaskStatus:
    def __init__(self, repository: BoardRepositoryPort) -> None:
        self._repository = repository

    def execute(self, event_type: str, board_id: str) -> bool:
        board = self._repository.get(board_id)
        if board is None:
            return False

        if event_type == "Task.Created":
            if board.status == "pending":
                board.status = "processing"
        elif event_type == "Task.Completed":
            if board.status in {"pending", "processing"}:
                board.status = "completed"
        else:
            raise ValueError(f"Unsupported pipeline task event: {event_type}")

        return True
