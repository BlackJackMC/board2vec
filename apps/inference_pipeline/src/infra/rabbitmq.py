from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass
import json
import os
import threading
from typing import Any
from uuid import UUID

from app.dtos.mq import EventPublishResultDTO
from app.interfaces.event_publisher import EventPublisherGateway

DEFAULT_RABBITMQ_URL = "amqp://board2vec_user:board2vec_password@localhost:5672/"
DEFAULT_QUEUE_NAME = "inference_pipeline.board.uploaded"
DEFAULT_MAX_RETRIES = 3

BOARD_EVENTS_EXCHANGE = "board_events_exchange"
BOARD_UPLOADED_ROUTING_KEY = "board.uploaded"
BOARD_UPLOADED_EVENT_TYPE = "Board.Uploaded"

DEAD_LETTER_EXCHANGE = "board_events_dlx"
DEAD_LETTER_QUEUE_NAME = "inference_pipeline.board.uploaded.dlq"
DEAD_LETTER_ROUTING_KEY = "board.uploaded.dead"

TASK_EVENTS_EXCHANGE = "task_events_exchange"
TASK_CREATED_ROUTING_KEY = "task.created"
TASK_CREATED_EVENT_TYPE = "Task.Created"

TASK_COMPLETED_ROUTING_KEY = "task.completed"
TASK_COMPLETED_EVENT_TYPE = "Task.Completed"

TASK_FAILED_ROUTING_KEY = "task.failed"
TASK_FAILED_EVENT_TYPE = "Task.Failed"


class InvalidEventError(ValueError):
    """Raised when an incoming AMQP message violates the AsyncAPI contract."""


def validate_uuid(value: Any, *, field_name: str) -> str:
    if not isinstance(value, str):
        raise InvalidEventError(f"{field_name} must be a UUID string")
    try:
        return str(UUID(value))
    except ValueError as error:
        raise InvalidEventError(f"{field_name} is not a valid UUID: {value!r}") from error


PolygonCorners = tuple[
    tuple[float, float],
    tuple[float, float],
    tuple[float, float],
    tuple[float, float],
]


@dataclass(frozen=True, slots=True)
class BoardUploadedEvent:
    trace_id: str
    board_id: str
    event_type: str = BOARD_UPLOADED_EVENT_TYPE
    polygon: PolygonCorners | None = None

    @classmethod
    def from_amqp(
        cls,
        headers: Mapping[str, Any] | None,
        body: bytes,
    ) -> BoardUploadedEvent:
        if not headers:
            raise InvalidEventError("Missing required AMQP headers: trace-id, event-type")

        allowed_headers = {"trace-id", "event-type"}
        extra_headers = set(headers.keys()) - allowed_headers
        if extra_headers:
            raise InvalidEventError(f"Unexpected AMQP headers: {sorted(extra_headers)}")

        raw_trace_id = headers.get("trace-id")
        raw_event_type = headers.get("event-type")

        if raw_event_type != BOARD_UPLOADED_EVENT_TYPE:
            raise InvalidEventError(
                f"Invalid event-type header: expected {BOARD_UPLOADED_EVENT_TYPE!r}, "
                f"got {raw_event_type!r}"
            )

        trace_id = validate_uuid(raw_trace_id, field_name="headers.trace-id")

        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise InvalidEventError("Message body must be valid UTF-8 JSON") from error

        if not isinstance(payload, dict):
            raise InvalidEventError("Message payload must be a JSON object")

        board_id = validate_uuid(payload.get("boardId"), field_name="payload.boardId")
        raw_polygon = payload.get("polygon")
        polygon = _parse_polygon(raw_polygon) if raw_polygon is not None else None
        return cls(trace_id=trace_id, board_id=board_id, polygon=polygon)


def _parse_polygon(raw: Any) -> PolygonCorners:
    if not isinstance(raw, list) or len(raw) != 4:
        raise InvalidEventError("payload.polygon must be a list of 4 [x, y] corners")
    points: list[tuple[float, float]] = []
    for corner in raw:
        if (
            not isinstance(corner, list)
            or len(corner) != 2
            or isinstance(corner[0], bool)
            or isinstance(corner[1], bool)
            or not isinstance(corner[0], (int, float))
            or not isinstance(corner[1], (int, float))
        ):
            raise InvalidEventError("Each polygon corner must be a numeric [x, y] pair")
        points.append((float(corner[0]), float(corner[1])))
    return (points[0], points[1], points[2], points[3])


@dataclass(frozen=True, slots=True)
class TaskStatusEvent:
    trace_id: str
    board_id: str
    event_type: str

    def to_headers(self) -> dict[str, str]:
        return {
            "trace-id": self.trace_id,
            "event-type": self.event_type,
        }

    def to_body(self) -> bytes:
        return json.dumps({"boardId": self.board_id}).encode("utf-8")


def TaskCreatedEvent(*, trace_id: str, board_id: str) -> TaskStatusEvent:
    return TaskStatusEvent(
        trace_id=trace_id,
        board_id=board_id,
        event_type=TASK_CREATED_EVENT_TYPE,
    )


def TaskCompletedEvent(*, trace_id: str, board_id: str) -> TaskStatusEvent:
    return TaskStatusEvent(
        trace_id=trace_id,
        board_id=board_id,
        event_type=TASK_COMPLETED_EVENT_TYPE,
    )


def TaskFailedEvent(*, trace_id: str, board_id: str) -> TaskStatusEvent:
    return TaskStatusEvent(
        trace_id=trace_id,
        board_id=board_id,
        event_type=TASK_FAILED_EVENT_TYPE,
    )


class RabbitMQEventPublisher(EventPublisherGateway):
    """Thread-safe RabbitMQ publisher backed by a dedicated aio-pika event loop."""

    def __init__(
        self,
        rabbitmq_url: str | None = None,
        *,
        exchange_name: str = TASK_EVENTS_EXCHANGE,
        timeout: float = 15.0,
    ) -> None:
        self.rabbitmq_url = rabbitmq_url or os.getenv("RABBITMQ_URL", DEFAULT_RABBITMQ_URL)
        self.exchange_name = exchange_name
        self.timeout = timeout

        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._connection: Any = None
        self._channel: Any = None
        self._exchange: Any = None

    def _ensure_connected(self) -> asyncio.AbstractEventLoop:
        with self._lock:
            if self._loop is not None and self._exchange is not None:
                return self._loop

            loop = asyncio.new_event_loop()
            thread = threading.Thread(
                target=loop.run_forever,
                name="rabbitmq-publisher-loop",
                daemon=True,
            )
            thread.start()

            try:
                future = asyncio.run_coroutine_threadsafe(self._async_connect(), loop)
                future.result(timeout=self.timeout)
            except Exception:
                loop.call_soon_threadsafe(loop.stop)
                thread.join(timeout=5.0)
                loop.close()
                raise

            self._loop = loop
            self._thread = thread
            return loop

    async def _async_connect(self) -> None:
        import aio_pika

        self._connection = await aio_pika.connect_robust(self.rabbitmq_url)
        self._channel = await self._connection.channel()
        self._exchange = await self._channel.declare_exchange(
            self.exchange_name,
            aio_pika.ExchangeType.TOPIC,
            durable=True,
            auto_delete=False,
        )

    async def _async_publish(self, event: TaskStatusEvent, routing_key: str) -> None:
        import aio_pika

        message = aio_pika.Message(
            body=event.to_body(),
            headers=event.to_headers(),
            content_type="application/json",
            delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
        )
        await self._exchange.publish(message, routing_key=routing_key)

    async def _async_close(self) -> None:
        if self._connection is not None and not self._connection.is_closed:
            await self._connection.close()
        self._connection = None
        self._channel = None
        self._exchange = None

    def _publish(
        self,
        *,
        event: TaskStatusEvent,
        routing_key: str,
    ) -> EventPublishResultDTO:
        loop = self._ensure_connected()
        future = asyncio.run_coroutine_threadsafe(
            self._async_publish(event, routing_key),
            loop,
        )
        future.result(timeout=self.timeout)
        return EventPublishResultDTO(
            exchange=self.exchange_name,
            routing_key=routing_key,
            trace_id=event.trace_id,
            board_id=event.board_id,
            event_type=event.event_type,
        )

    def publish_task_created(
        self,
        *,
        trace_id: str,
        board_id: str,
    ) -> EventPublishResultDTO:
        validated_trace_id = validate_uuid(trace_id, field_name="trace_id")
        validated_board_id = validate_uuid(board_id, field_name="board_id")
        event = TaskCreatedEvent(trace_id=validated_trace_id, board_id=validated_board_id)
        return self._publish(event=event, routing_key=TASK_CREATED_ROUTING_KEY)

    def publish_task_completed(
        self,
        *,
        trace_id: str,
        board_id: str,
    ) -> EventPublishResultDTO:
        validated_trace_id = validate_uuid(trace_id, field_name="trace_id")
        validated_board_id = validate_uuid(board_id, field_name="board_id")
        event = TaskCompletedEvent(trace_id=validated_trace_id, board_id=validated_board_id)
        return self._publish(event=event, routing_key=TASK_COMPLETED_ROUTING_KEY)

    def publish_task_failed(
        self,
        *,
        trace_id: str,
        board_id: str,
    ) -> EventPublishResultDTO:
        validated_trace_id = validate_uuid(trace_id, field_name="trace_id")
        validated_board_id = validate_uuid(board_id, field_name="board_id")
        event = TaskFailedEvent(trace_id=validated_trace_id, board_id=validated_board_id)
        return self._publish(event=event, routing_key=TASK_FAILED_ROUTING_KEY)

    def close(self) -> None:
        with self._lock:
            loop = self._loop
            thread = self._thread
            self._loop = None
            self._thread = None

        if loop is None:
            return

        try:
            future = asyncio.run_coroutine_threadsafe(self._async_close(), loop)
            future.result(timeout=self.timeout)
        finally:
            loop.call_soon_threadsafe(loop.stop)
            if thread is not None:
                thread.join(timeout=5.0)
            loop.close()

    def __enter__(self) -> "RabbitMQEventPublisher":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
