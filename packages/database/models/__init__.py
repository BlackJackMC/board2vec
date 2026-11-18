from .board import Board
from .status import Status
from .task import Task

Board.model_rebuild(_types_namespace={"Task": Task})
Task.model_rebuild(_types_namespace={"Board": Board})

DOCUMENT_MODELS = [Board, Task]

__all__ = ["Board", "DOCUMENT_MODELS", "Status", "Task"]
