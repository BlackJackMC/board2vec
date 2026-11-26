import asyncio
import json
from uuid import uuid4

from app.dtos.cdn import CdnUploadResultDTO
from packages.domain.bounding_box import BoundingBox
from presentation.mq.main import (
    BOARD_UPLOADED_EVENT_TYPE,
    InferencePipelineMQWorker,
)


class _FakeIncomingMessage:
    def __init__(self, headers: dict | None, body: bytes) -> None:
        self.headers = headers
        self.body = body
        self.acked = False
        self.rejected: bool | None = None
        self.nacked: bool | None = None

    async def ack(self) -> None:
        self.acked = True

    async def reject(self, *, requeue: bool = False) -> None:
        self.rejected = requeue

    async def nack(self, *, requeue: bool = True) -> None:
        self.nacked = requeue


class _FakeProcessBoardUseCase:
    def __init__(self, *, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[tuple[str, BoundingBox, str | None]] = []

    def execute(
        self,
        board_id: str,
        polygon: BoundingBox,
        *,
        trace_id: str | None = None,
    ) -> CdnUploadResultDTO:
        self.calls.append((board_id, polygon, trace_id))
        if self.error is not None:
            raise self.error
        return CdnUploadResultDTO(
            bucket="board2vec",
            key=f"results/{board_id}.svg",
            url=f"http://localhost:3900/board2vec/results/{board_id}.svg",
        )


def test_worker_handles_valid_message_and_acks() -> None:
    trace_id = str(uuid4())
    board_id = str(uuid4())
    use_case = _FakeProcessBoardUseCase()

    async def load_polygon(bid: str) -> BoundingBox:
        return BoundingBox.from_xyxy(0, 0, 10, 10)

    worker = InferencePipelineMQWorker(
        use_case=use_case,  # type: ignore[arg-type]
        polygon_loader=load_polygon,
    )

    message = _FakeIncomingMessage(
        headers={"trace-id": trace_id, "event-type": BOARD_UPLOADED_EVENT_TYPE},
        body=json.dumps({"boardId": board_id}).encode("utf-8"),
    )

    asyncio.run(worker.handle_message(message))

    assert message.acked is True
    assert len(use_case.calls) == 1
    assert use_case.calls[0][0] == board_id
    assert use_case.calls[0][2] == trace_id


def test_worker_rejects_invalid_message_without_requeue() -> None:
    worker = InferencePipelineMQWorker(
        use_case=_FakeProcessBoardUseCase()  # type: ignore[arg-type]
    )
    message = _FakeIncomingMessage(headers={}, body=b"not-json")

    asyncio.run(worker.handle_message(message))

    assert message.acked is False
    assert message.rejected is False


def test_worker_nacks_with_requeue_on_processing_failure() -> None:
    trace_id = str(uuid4())
    board_id = str(uuid4())
    use_case = _FakeProcessBoardUseCase(error=RuntimeError("gRPC unavailable"))

    async def load_polygon(bid: str) -> BoundingBox:
        return BoundingBox.from_xyxy(0, 0, 10, 10)

    worker = InferencePipelineMQWorker(
        use_case=use_case,  # type: ignore[arg-type]
        polygon_loader=load_polygon,
    )

    message = _FakeIncomingMessage(
        headers={"trace-id": trace_id, "event-type": BOARD_UPLOADED_EVENT_TYPE},
        body=json.dumps({"boardId": board_id}).encode("utf-8"),
    )

    asyncio.run(worker.handle_message(message))

    assert message.acked is False
    assert message.nacked is True
