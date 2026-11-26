import json
from uuid import uuid4

import pytest

from app.dtos.mq import EventPublishResultDTO
from infra.rabbitmq import (
    BOARD_UPLOADED_EVENT_TYPE,
    TASK_COMPLETED_EVENT_TYPE,
    TASK_COMPLETED_ROUTING_KEY,
    TASK_CREATED_EVENT_TYPE,
    TASK_CREATED_ROUTING_KEY,
    TASK_EVENTS_EXCHANGE,
    BoardUploadedEvent,
    InvalidEventError,
    RabbitMQEventPublisher,
    TaskCompletedEvent,
    TaskCreatedEvent,
)


def test_board_uploaded_event_validates_contract() -> None:
    trace_id = str(uuid4())
    board_id = str(uuid4())
    event = BoardUploadedEvent.from_amqp(
        headers={"trace-id": trace_id, "event-type": BOARD_UPLOADED_EVENT_TYPE},
        body=json.dumps({"boardId": board_id}).encode("utf-8"),
    )
    assert event == BoardUploadedEvent(trace_id=trace_id, board_id=board_id)


def test_board_uploaded_event_rejects_extra_headers() -> None:
    with pytest.raises(InvalidEventError, match="Unexpected"):
        BoardUploadedEvent.from_amqp(
            headers={
                "trace-id": str(uuid4()),
                "event-type": BOARD_UPLOADED_EVENT_TYPE,
                "extra": "nope",
            },
            body=json.dumps({"boardId": str(uuid4())}).encode("utf-8"),
        )


def test_task_status_events_serialization() -> None:
    trace_id = str(uuid4())
    board_id = str(uuid4())

    created = TaskCreatedEvent(trace_id=trace_id, board_id=board_id)
    assert created.to_headers() == {
        "trace-id": trace_id,
        "event-type": TASK_CREATED_EVENT_TYPE,
    }
    assert json.loads(created.to_body().decode("utf-8")) == {"boardId": board_id}

    completed = TaskCompletedEvent(trace_id=trace_id, board_id=board_id)
    assert completed.to_headers() == {
        "trace-id": trace_id,
        "event-type": TASK_COMPLETED_EVENT_TYPE,
    }
    assert json.loads(completed.to_body().decode("utf-8")) == {"boardId": board_id}


def test_rabbitmq_publisher_returns_event_publish_dto(monkeypatch) -> None:
    trace_id = str(uuid4())
    board_id = str(uuid4())
    published: list[tuple[str, str, str]] = []

    publisher = RabbitMQEventPublisher(rabbitmq_url="amqp://guest:guest@localhost:5672/")

    def fake_publish(*, event, routing_key: str) -> EventPublishResultDTO:
        published.append((routing_key, event.event_type, event.board_id))
        return EventPublishResultDTO(
            exchange=TASK_EVENTS_EXCHANGE,
            routing_key=routing_key,
            trace_id=event.trace_id,
            board_id=event.board_id,
            event_type=event.event_type,
        )

    monkeypatch.setattr(publisher, "_publish", fake_publish)

    res1 = publisher.publish_task_created(trace_id=trace_id, board_id=board_id)
    res2 = publisher.publish_task_completed(trace_id=trace_id, board_id=board_id)

    assert res1 == EventPublishResultDTO(
        exchange=TASK_EVENTS_EXCHANGE,
        routing_key=TASK_CREATED_ROUTING_KEY,
        trace_id=trace_id,
        board_id=board_id,
        event_type=TASK_CREATED_EVENT_TYPE,
    )
    assert res2 == EventPublishResultDTO(
        exchange=TASK_EVENTS_EXCHANGE,
        routing_key=TASK_COMPLETED_ROUTING_KEY,
        trace_id=trace_id,
        board_id=board_id,
        event_type=TASK_COMPLETED_EVENT_TYPE,
    )
    assert published == [
        (TASK_CREATED_ROUTING_KEY, TASK_CREATED_EVENT_TYPE, board_id),
        (TASK_COMPLETED_ROUTING_KEY, TASK_COMPLETED_EVENT_TYPE, board_id),
    ]
