from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from app.ports.inference_pipeline import InferencePipelineError
from app.use_cases.start_board_processing import StartBoardProcessing
from infra.grpc_pipeline_client import GrpcPipelineClient, PipelineUnavailableError
from infra.memory_repository import MemoryBoardRepository


class FakeRpcError(Exception):
    pass


def test_grpc_client_builds_request_and_uses_deadline() -> None:
    calls: list[tuple[Any, float]] = []

    def rpc(request: Any, *, timeout: float) -> SimpleNamespace:
        calls.append((request, timeout))
        return SimpleNamespace(task_id="adfc3e53-7e16-4cbe-beb0-3b412d3bf618")

    client = GrpcPipelineClient(
        rpc=rpc,
        request_factory=lambda board_id, trace_id: {
            "board_id": board_id,
            "trace_id": trace_id,
        },
        timeout_seconds=3.5,
    )
    repository = MemoryBoardRepository()
    repository.create("board-123", "board.jpg", "image/jpeg", 10)

    result = StartBoardProcessing(repository, client).execute("board-123")

    assert result == "adfc3e53-7e16-4cbe-beb0-3b412d3bf618"
    request, timeout = calls[0]
    assert request["board_id"] == "board-123"
    assert request["trace_id"]
    assert timeout == 3.5
    assert repository.get("board-123").status == "processing"


def test_grpc_client_translates_rpc_failure() -> None:
    def rpc(request: Any, *, timeout: float) -> None:
        raise FakeRpcError()

    client = GrpcPipelineClient(
        rpc=rpc,
        request_factory=lambda board_id, trace_id: (board_id, trace_id),
    )

    with pytest.raises(PipelineUnavailableError) as raised:
        client.process_board("board-123", "trace-123")
    assert isinstance(raised.value.__cause__, FakeRpcError)


def test_grpc_client_rejects_empty_board_id() -> None:
    client = GrpcPipelineClient(
        rpc=lambda request, **kwargs: None,
        request_factory=lambda board_id, trace_id: (board_id, trace_id),
    )
    with pytest.raises(ValueError, match="board_id"):
        client.process_board("", "trace-123")


def test_grpc_client_rejects_non_uuid_task_id() -> None:
    client = GrpcPipelineClient(
        rpc=lambda request, **kwargs: SimpleNamespace(task_id="task-123"),
        request_factory=lambda board_id, trace_id: (board_id, trace_id),
    )
    with pytest.raises(InferencePipelineError, match="task_id"):
        client.process_board("board-123", "trace-123")
