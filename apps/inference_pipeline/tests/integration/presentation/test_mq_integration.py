import asyncio
import json
from uuid import uuid4

import aio_pika
import pytest

from infra.rabbitmq import (
    BOARD_EVENTS_EXCHANGE,
    BOARD_UPLOADED_EVENT_TYPE,
    BOARD_UPLOADED_ROUTING_KEY,
    TASK_COMPLETED_EVENT_TYPE,
    TASK_COMPLETED_ROUTING_KEY,
    TASK_CREATED_EVENT_TYPE,
    TASK_CREATED_ROUTING_KEY,
    TASK_EVENTS_EXCHANGE,
    RabbitMQEventPublisher,
)
from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board
from presentation.mq.main import InferencePipelineMQWorker

pytestmark = pytest.mark.integration


class _PublishingUseCase:
    def __init__(self, publisher: RabbitMQEventPublisher) -> None:
        self._publisher = publisher
        self.calls: list[tuple[str | None, str | None]] = []

    def execute(
        self,
        board: Board,
        polygon: BoundingBox,
        *,
        trace_id: str | None = None,
    ) -> str:
        assert board.id is not None
        assert trace_id is not None
        self.calls.append((board.id, trace_id))
        self._publisher.publish_task_created(trace_id=trace_id, board_id=board.id)
        self._publisher.publish_task_completed(trace_id=trace_id, board_id=board.id)
        return "<svg xmlns='http://www.w3.org/2000/svg'/>"


def test_mq_worker_consumes_board_uploaded_and_emits_lifecycle_events(
    rabbitmq_url: str,
) -> None:
    async def _run() -> None:
        trace_id = str(uuid4())
        board_id = str(uuid4())

        async def load_board(bid: str) -> tuple[Board, BoundingBox]:
            return (
                Board(id=bid, data=b"png", extension=".png"),
                BoundingBox.from_xyxy(0, 0, 100, 100),
            )

        with RabbitMQEventPublisher(rabbitmq_url=rabbitmq_url) as publisher:
            use_case = _PublishingUseCase(publisher)
            queue_name = f"test.inference_pipeline.{uuid4().hex}"
            worker = InferencePipelineMQWorker(
                use_case=use_case,  # type: ignore[arg-type]
                rabbitmq_url=rabbitmq_url,
                queue_name=queue_name,
                board_loader=load_board,
            )

            await worker.start()
            connection = await aio_pika.connect_robust(rabbitmq_url)
            try:
                channel = await connection.channel()
                board_exchange = await channel.declare_exchange(
                    BOARD_EVENTS_EXCHANGE,
                    aio_pika.ExchangeType.TOPIC,
                    durable=True,
                    auto_delete=False,
                )
                task_exchange = await channel.declare_exchange(
                    TASK_EVENTS_EXCHANGE,
                    aio_pika.ExchangeType.TOPIC,
                    durable=True,
                    auto_delete=False,
                )

                observer_queue = await channel.declare_queue(exclusive=True)
                await observer_queue.bind(task_exchange, routing_key="task.*")

                received: list[aio_pika.abc.AbstractIncomingMessage] = []
                done = asyncio.Event()

                async def on_task_event(msg: aio_pika.abc.AbstractIncomingMessage) -> None:
                    await msg.ack()
                    received.append(msg)
                    if len(received) >= 2:
                        done.set()

                await observer_queue.consume(on_task_event)

                await board_exchange.publish(
                    aio_pika.Message(
                        body=json.dumps({"boardId": board_id}).encode("utf-8"),
                        headers={
                            "trace-id": trace_id,
                            "event-type": BOARD_UPLOADED_EVENT_TYPE,
                        },
                        content_type="application/json",
                        delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
                    ),
                    routing_key=BOARD_UPLOADED_ROUTING_KEY,
                )

                await asyncio.wait_for(done.wait(), timeout=10.0)

                assert [msg.routing_key for msg in received] == [
                    TASK_CREATED_ROUTING_KEY,
                    TASK_COMPLETED_ROUTING_KEY,
                ]
                assert received[0].headers == {
                    "trace-id": trace_id,
                    "event-type": TASK_CREATED_EVENT_TYPE,
                }
                assert received[1].headers == {
                    "trace-id": trace_id,
                    "event-type": TASK_COMPLETED_EVENT_TYPE,
                }
                assert use_case.calls == [(board_id, trace_id)]
            finally:
                await connection.close()
                await worker.stop()

    asyncio.run(_run())
