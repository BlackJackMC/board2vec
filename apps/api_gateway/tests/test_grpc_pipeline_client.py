from __future__ import annotations

from typing import Any

import pytest

from app.use_cases.start_board_processing import StartBoardProcessing
from infra.grpc_pipeline_client import GrpcPipelineClient, PipelineUnavailableError


class FakeRpcError(Exception):
    pass


def test_grpc_client_builds_request_and_uses_deadline() -> None:
    calls: list[tuple[Any, float]] = []

    def rpc(request: Any, *, timeout: float) -> dict[str, str]:
        calls.append((request, timeout))
        return {"accepted": "yes"}

    client = GrpcPipelineClient(
        rpc=rpc,
        request_factory=lambda board_id: {"board_id": board_id},
        timeout_seconds=3.5,
    )

    result = StartBoardProcessing(client).execute("board-123")

    assert result == {"accepted": "yes"}
    assert calls == [({"board_id": "board-123"}, 3.5)]


def test_grpc_client_translates_rpc_failure() -> None:
    def rpc(request: Any, *, timeout: float) -> None:
        raise FakeRpcError()

    client = GrpcPipelineClient(rpc=rpc, request_factory=lambda board_id: board_id)

    with pytest.raises(PipelineUnavailableError) as raised:
        client.process_board("board-123")
    assert isinstance(raised.value.__cause__, FakeRpcError)


def test_grpc_client_rejects_empty_board_id() -> None:
    client = GrpcPipelineClient(rpc=lambda request, **kwargs: None, request_factory=str)
    with pytest.raises(ValueError, match="board_id"):
        client.process_board("")
