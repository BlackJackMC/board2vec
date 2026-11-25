from __future__ import annotations

from app.ports.inference_pipeline import InferencePipelinePort


class StartBoardProcessing:
    def __init__(self, pipeline: InferencePipelinePort) -> None:
        self._pipeline = pipeline

    def execute(self, board_id: str) -> object:
        if not board_id:
            raise ValueError("board_id must not be empty")
        return self._pipeline.process_board(board_id)
