from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import ExitStack
import logging
import os
import signal
from typing import Any

from dotenv import load_dotenv

from app.interfaces.event_publisher import EventPublisherGateway
from app.use_cases.process_board import ProcessBoardUseCase
from app.use_cases.vectorize_board import VectorizeBoardUseCase
from infra.cdn import GarageCdnStorage
from infra.craft import CraftDetector
from infra.deepsketch import DeepSketchModel
from infra.inksight import InkSightModel
from infra.openCV_rectifier import OpenCVRectifier
from infra.rabbitmq import (
    BOARD_EVENTS_EXCHANGE,
    BOARD_UPLOADED_EVENT_TYPE,
    BOARD_UPLOADED_ROUTING_KEY,
    DEAD_LETTER_EXCHANGE,
    DEAD_LETTER_QUEUE_NAME,
    DEAD_LETTER_ROUTING_KEY,
    DEFAULT_MAX_RETRIES,
    DEFAULT_QUEUE_NAME,
    DEFAULT_RABBITMQ_URL,
    TASK_COMPLETED_EVENT_TYPE,
    TASK_COMPLETED_ROUTING_KEY,
    TASK_CREATED_EVENT_TYPE,
    TASK_CREATED_ROUTING_KEY,
    TASK_EVENTS_EXCHANGE,
    TASK_FAILED_EVENT_TYPE,
    TASK_FAILED_ROUTING_KEY,
    BoardUploadedEvent,
    InvalidEventError,
    RabbitMQEventPublisher,
    TaskCompletedEvent,
    TaskCreatedEvent,
    TaskFailedEvent,
)
from infra.SigLIP2 import SigLIP2
from packages.domain.bounding_box import BoundingBox
from packages.domain.region_type import RegionType

logger = logging.getLogger(__name__)

PolygonLoader = Callable[[str], Awaitable[BoundingBox]]

__all__ = [
    "BOARD_EVENTS_EXCHANGE",
    "BOARD_UPLOADED_EVENT_TYPE",
    "BOARD_UPLOADED_ROUTING_KEY",
    "BoardUploadedEvent",
    "DEFAULT_QUEUE_NAME",
    "DEFAULT_RABBITMQ_URL",
    "InferencePipelineMQWorker",
    "InvalidEventError",
    "PolygonLoader",
    "TASK_COMPLETED_EVENT_TYPE",
    "TASK_COMPLETED_ROUTING_KEY",
    "TASK_CREATED_EVENT_TYPE",
    "TASK_CREATED_ROUTING_KEY",
    "TASK_EVENTS_EXCHANGE",
    "TaskCompletedEvent",
    "TaskCreatedEvent",
    "build_use_case",
    "main",
    "run_worker",
]


class InferencePipelineMQWorker:
    def __init__(
        self,
        use_case: ProcessBoardUseCase,
        *,
        rabbitmq_url: str | None = None,
        queue_name: str = DEFAULT_QUEUE_NAME,
        prefetch_count: int = 1,
        max_retries: int = DEFAULT_MAX_RETRIES,
        polygon_loader: PolygonLoader | None = None,
        event_publisher: EventPublisherGateway | None = None,
    ) -> None:
        self._use_case = use_case
        self._rabbitmq_url = rabbitmq_url or os.getenv("RABBITMQ_URL", DEFAULT_RABBITMQ_URL)
        self._queue_name = queue_name
        self._prefetch_count = prefetch_count
        self._max_retries = max(1, int(max_retries))
        self._polygon_loader = polygon_loader
        self._event_publisher = event_publisher
        self._retry_counts: dict[tuple[str, str], int] = {}

        self._connection: Any = None
        self._channel: Any = None
        self._board_exchange: Any = None
        self._queue: Any = None
        self._consumer_tag: str | None = None

    async def start(self) -> None:
        try:
            import aio_pika
        except ImportError as error:
            raise RuntimeError(
                "aio-pika is required to run the RabbitMQ entrypoint. "
                "Install it with: pip install aio-pika"
            ) from error

        self._connection = await aio_pika.connect_robust(self._rabbitmq_url)
        self._channel = await self._connection.channel()
        await self._channel.set_qos(prefetch_count=self._prefetch_count)

        self._board_exchange = await self._channel.declare_exchange(
            BOARD_EVENTS_EXCHANGE,
            aio_pika.ExchangeType.TOPIC,
            durable=True,
            auto_delete=False,
        )

        dlx_exchange = await self._channel.declare_exchange(
            DEAD_LETTER_EXCHANGE,
            aio_pika.ExchangeType.TOPIC,
            durable=True,
            auto_delete=False,
        )
        dlq = await self._channel.declare_queue(
            DEAD_LETTER_QUEUE_NAME,
            durable=True,
            auto_delete=False,
        )
        await dlq.bind(dlx_exchange, routing_key=DEAD_LETTER_ROUTING_KEY)

        self._queue = await self._channel.declare_queue(
            self._queue_name,
            durable=True,
            auto_delete=False,
            arguments={
                "x-dead-letter-exchange": DEAD_LETTER_EXCHANGE,
                "x-dead-letter-routing-key": DEAD_LETTER_ROUTING_KEY,
            },
        )
        await self._queue.bind(
            self._board_exchange,
            routing_key=BOARD_UPLOADED_ROUTING_KEY,
        )

        self._consumer_tag = await self._queue.consume(self.handle_message, no_ack=False)
        logger.info(
            "Inference pipeline MQ worker listening on queue=%s (exchange=%s, routing_key=%s)",
            self._queue_name,
            BOARD_EVENTS_EXCHANGE,
            BOARD_UPLOADED_ROUTING_KEY,
        )

    async def handle_message(self, message: Any) -> None:
        try:
            event = BoardUploadedEvent.from_amqp(
                headers=getattr(message, "headers", None),
                body=message.body,
            )
        except InvalidEventError as error:
            logger.warning("Rejecting invalid board.uploaded message: %s", error)
            await message.reject(requeue=False)
            return

        logger.info(
            "Processing Board.Uploaded event (trace_id=%s, board_id=%s)",
            event.trace_id,
            event.board_id,
        )

        retry_key = (event.trace_id, event.board_id)
        try:
            polygon: BoundingBox | None = None
            if event.polygon is not None:
                polygon = BoundingBox(event.polygon)
            elif self._polygon_loader is not None:
                polygon = await self._polygon_loader(event.board_id)
            else:
                logger.info(
                    "No polygon provided for board_id=%s; "
                    "defaulting to full-frame polygon",
                    event.board_id,
                )

            await asyncio.to_thread(
                self._use_case.execute,
                board_id=event.board_id,
                polygon=polygon,
                trace_id=event.trace_id,
            )

            self._retry_counts.pop(retry_key, None)
            await message.ack()
            logger.info(
                "Completed vectorization for board_id=%s (trace_id=%s)",
                event.board_id,
                event.trace_id,
            )
        except Exception:
            attempts = self._retry_counts.get(retry_key, 0) + 1
            if attempts < self._max_retries:
                self._retry_counts[retry_key] = attempts
                logger.exception(
                    "Failed processing Board.Uploaded event "
                    "(attempt %d/%d, trace_id=%s, board_id=%s); requeuing",
                    attempts,
                    self._max_retries,
                    event.trace_id,
                    event.board_id,
                )
                await message.nack(requeue=True)
            else:
                self._retry_counts.pop(retry_key, None)
                logger.exception(
                    "Exhausted %d attempts for Board.Uploaded event "
                    "(trace_id=%s, board_id=%s); dead-lettering",
                    self._max_retries,
                    event.trace_id,
                    event.board_id,
                )
                if self._event_publisher is not None:
                    try:
                        await asyncio.to_thread(
                            self._event_publisher.publish_task_failed,
                            trace_id=event.trace_id,
                            board_id=event.board_id,
                        )
                    except Exception:
                        logger.exception(
                            "Failed to publish Task.Failed event (trace_id=%s, board_id=%s)",
                            event.trace_id,
                            event.board_id,
                        )
                await message.reject(requeue=False)

    async def stop(self) -> None:
        if self._queue is not None and self._consumer_tag is not None:
            try:
                await self._queue.cancel(self._consumer_tag)
            except Exception:
                logger.debug("Failed to cancel consumer cleanly", exc_info=True)
            finally:
                self._consumer_tag = None

        if self._connection is not None and not self._connection.is_closed:
            await self._connection.close()

        self._connection = None
        self._channel = None
        self._board_exchange = None
        self._queue = None
        logger.info("Inference pipeline MQ worker stopped")


def build_use_case(
    stack: ExitStack,
    *,
    rabbitmq_url: str | None = None,
) -> ProcessBoardUseCase:
    rectifier = OpenCVRectifier()
    detector = stack.enter_context(CraftDetector())
    classifier = stack.enter_context(SigLIP2())
    vectorizers = {
        RegionType.HANDWRITING: stack.enter_context(InkSightModel()),
        RegionType.SKETCH: stack.enter_context(DeepSketchModel()),
    }
    cdn = stack.enter_context(GarageCdnStorage())
    vectorize_use_case = VectorizeBoardUseCase(
        rectifier=rectifier,
        detector=detector,
        classifier=classifier,
        vectorizers=vectorizers,
        cdn=cdn,
    )
    event_publisher = stack.enter_context(RabbitMQEventPublisher(rabbitmq_url=rabbitmq_url))
    return ProcessBoardUseCase(
        vectorize_board=vectorize_use_case,
        cdn=cdn,
        event_publisher=event_publisher,
    )


async def run_worker(
    *,
    rabbitmq_url: str | None = None,
    queue_name: str = DEFAULT_QUEUE_NAME,
    prefetch_count: int = 1,
    max_retries: int = DEFAULT_MAX_RETRIES,
    polygon_loader: PolygonLoader | None = None,
) -> None:
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    with ExitStack() as stack:
        use_case = build_use_case(stack, rabbitmq_url=rabbitmq_url)
        event_publisher = getattr(use_case, "_event_publisher", None)
        worker = InferencePipelineMQWorker(
            use_case=use_case,
            rabbitmq_url=rabbitmq_url,
            queue_name=queue_name,
            prefetch_count=prefetch_count,
            max_retries=max_retries,
            polygon_loader=polygon_loader,
            event_publisher=event_publisher,
        )
        await worker.start()
        try:
            await stop_event.wait()
        finally:
            await worker.stop()


def main() -> None:
    load_dotenv()
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    asyncio.run(
        run_worker(
            rabbitmq_url=os.getenv("RABBITMQ_URL", DEFAULT_RABBITMQ_URL),
            queue_name=os.getenv("INFERENCE_QUEUE_NAME", DEFAULT_QUEUE_NAME),
            prefetch_count=int(os.getenv("RABBITMQ_PREFETCH_COUNT", "1")),
            max_retries=int(os.getenv("RABBITMQ_MAX_RETRIES", str(DEFAULT_MAX_RETRIES))),
        )
    )


if __name__ == "__main__":
    main()
