import asyncio
import json
from uuid import uuid4

import aio_pika
import pytest

from app.dtos.mq import EventPublishResultDTO
from infra.rabbitmq import (
    TASK_COMPLETED_EVENT_TYPE,
    TASK_COMPLETED_ROUTING_KEY,
    TASK_CREATED_EVENT_TYPE,
    TASK_CREATED_ROUTING_KEY,
    TASK_EVENTS_EXCHANGE,
    RabbitMQEventPublisher,
)

pytestmark = pytest.mark.integration


def test_rabbitmq_publisher_emits_created_and_completed_events(
    rabbitmq_url: str,
) -> None:
    trace_id = str(uuid4())
    board_id = str(uuid4())

    async def _run() -> None:
        connection = await aio_pika.connect_robust(rabbitmq_url)
        try:
            channel = await connection.channel()
            exchange = await channel.declare_exchange(
                TASK_EVENTS_EXCHANGE,
                aio_pika.ExchangeType.TOPIC,
                durable=True,
                auto_delete=False,
            )
            queue = await channel.declare_queue(exclusive=True)
            await queue.bind(exchange, routing_key="task.*")

            received: list[aio_pika.abc.AbstractIncomingMessage] = []
            done = asyncio.Event()

            async def on_message(msg: aio_pika.abc.AbstractIncomingMessage) -> None:
                await msg.ack()
                received.append(msg)
                if len(received) >= 2:
                    done.set()

            await queue.consume(on_message)

            def _publish_sync() -> tuple[EventPublishResultDTO, EventPublishResultDTO]:
                with RabbitMQEventPublisher(rabbitmq_url=rabbitmq_url) as publisher:
                    created = publisher.publish_task_created(
                        trace_id=trace_id,
                        board_id=board_id,
                    )
                    completed = publisher.publish_task_completed(
                        trace_id=trace_id,
                        board_id=board_id,
                    )
                    return created, completed

            created_dto, completed_dto = await asyncio.to_thread(_publish_sync)
            await asyncio.wait_for(done.wait(), timeout=10.0)

            assert created_dto.routing_key == TASK_CREATED_ROUTING_KEY
            assert completed_dto.routing_key == TASK_COMPLETED_ROUTING_KEY

            assert len(received) == 2
            assert received[0].routing_key == TASK_CREATED_ROUTING_KEY
            assert received[0].headers == {
                "trace-id": trace_id,
                "event-type": TASK_CREATED_EVENT_TYPE,
            }
            assert json.loads(received[0].body.decode("utf-8")) == {"boardId": board_id}

            assert received[1].routing_key == TASK_COMPLETED_ROUTING_KEY
            assert received[1].headers == {
                "trace-id": trace_id,
                "event-type": TASK_COMPLETED_EVENT_TYPE,
            }
            assert json.loads(received[1].body.decode("utf-8")) == {"boardId": board_id}
        finally:
            await connection.close()

    asyncio.run(_run())
