from __future__ import annotations

from collections.abc import Callable
from typing import Any
from uuid import UUID

from app.ports.inference_pipeline import InferencePipelineError


class GrpcPipelineClient:
    def __init__(
        self,
        rpc: Callable[..., Any],
        request_factory: Callable[[str, str], Any],
        timeout_seconds: float = 10.0,
        channel: Any | None = None,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self._rpc = rpc
        self._request_factory = request_factory
        self._timeout_seconds = timeout_seconds
        self._channel = channel

    @classmethod
    def connect(cls, target: str, timeout_seconds: float = 10.0) -> GrpcPipelineClient:
        if not target:
            raise ValueError("target must not be empty")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")

        import grpc

        from packages.contracts import inference_pipeline_pb2
        from packages.contracts import inference_pipeline_pb2_grpc

        channel = grpc.insecure_channel(target)
        try:
            stub = inference_pipeline_pb2_grpc.InferencePipelineServiceStub(channel)
        except Exception:
            channel.close()
            raise

        return cls(
            rpc=stub.StartBoardProcessing,
            request_factory=lambda board_id, trace_id: (
                inference_pipeline_pb2.StartBoardProcessingRequest(
                    board_id=board_id,
                    trace_id=trace_id,
                )
            ),
            timeout_seconds=timeout_seconds,
            channel=channel,
        )

    def process_board(self, board_id: str, trace_id: str) -> str:
        if not board_id or not trace_id:
            raise ValueError("board_id and trace_id are required")
        request = self._request_factory(board_id, trace_id)
        try:
            response = self._rpc(request, timeout=self._timeout_seconds)
        except Exception as error:
            raise InferencePipelineError("Inference pipeline RPC failed") from error

        task_id = getattr(response, "task_id", None)
        if not isinstance(task_id, str) or not task_id.strip():
            raise InferencePipelineError("Inference pipeline returned an invalid task_id")
        try:
            return str(UUID(task_id))
        except ValueError as error:
            raise InferencePipelineError("Inference pipeline returned an invalid task_id") from error

    def close(self) -> None:
        if self._channel is not None:
            self._channel.close()


PipelineUnavailableError = InferencePipelineError
