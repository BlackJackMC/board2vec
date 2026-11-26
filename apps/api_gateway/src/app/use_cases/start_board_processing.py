from __future__ import annotations

from uuid import uuid4

from app.ports.board_repository import BoardRepositoryPort
from app.ports.inference_pipeline import InferencePipelinePort


class BoardNotFoundError(LookupError):
    pass


class BoardNotReadyError(ValueError):
    pass


class StartBoardProcessing:
    def __init__(self, repository: BoardRepositoryPort, pipeline: InferencePipelinePort) -> None:
        self._repository = repository
        self._pipeline = pipeline

    def execute(self, board_id: str) -> str:
        if not board_id:
            raise ValueError("board_id must not be empty")

        board = self._repository.get(board_id)
        if board is None:
            raise BoardNotFoundError("Board does not exist.")
        if board.status != "pending":
            raise BoardNotReadyError("Board is not waiting to be processed.")

        task_id = self._pipeline.process_board(board_id, str(uuid4()))
        board.status = "processing"
        return task_id
