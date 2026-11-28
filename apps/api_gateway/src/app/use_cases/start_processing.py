from __future__ import annotations

from uuid import uuid4

from app.ports.board_repository import BoardRepositoryPort
from app.ports.event_publisher import BoardEventPublisherPort


class BoardNotFoundError(LookupError):
    pass


class BoardNotReadyError(ValueError):
    pass


class StartBoardProcessing:
    def __init__(self, repository: BoardRepositoryPort, publisher: BoardEventPublisherPort) -> None:
        self._repository = repository
        self._publisher = publisher

    def execute(
        self,
        board_id: str,
        polygon: list[list[float]] | None = None,
    ) -> str:
        if not board_id:
            raise ValueError("board_id must not be empty")

        board = self._repository.get(board_id)
        if board is None:
            raise BoardNotFoundError("Board does not exist.")
        if board.status != "pending":
            raise BoardNotReadyError("Board is not waiting to be processed.")

        trace_id = str(uuid4())
        previous_polygon = board.polygon
        board.status = "processing"
        if polygon is not None:
            board.polygon = polygon
        self._repository.save(board_id, board)
        try:
            if polygon is not None:
                self._publisher.publish_board_uploaded(board_id, trace_id, polygon=polygon)
            else:
                self._publisher.publish_board_uploaded(board_id, trace_id)
        except Exception:
            board.status = "pending"
            board.polygon = previous_polygon
            self._repository.save(board_id, board)
            raise
        return trace_id
