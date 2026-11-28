from __future__ import annotations

import json
import logging
import os
import threading
from collections.abc import Callable
from typing import Any
from uuid import UUID

from infra.rabbitmq_publisher import DEFAULT_RABBITMQ_URL

logger = logging.getLogger(__name__)

TASK_EVENTS_EXCHANGE = "task_events_exchange"
TASK_STATUS_QUEUE = "api_gateway.task.status"
TASK_STATUS_ROUTING_KEY = "task.*"
TASK_CREATED_EVENT_TYPE = "Task.Created"
TASK_COMPLETED_EVENT_TYPE = "Task.Completed"
TASK_FAILED_EVENT_TYPE = "Task.Failed"
_EVENT_ROUTING_KEYS = {
    TASK_CREATED_EVENT_TYPE: "task.created",
    TASK_COMPLETED_EVENT_TYPE: "task.completed",
    TASK_FAILED_EVENT_TYPE: "task.failed",
}


class InvalidTaskStatusEvent(ValueError):
    pass


class RabbitMQTaskStatusConsumer:
    def __init__(
        self,
        on_event: Callable[[str, str], bool],
        rabbitmq_url: str | None = None,
        queue_name: str | None = None,
        pika_module: Any = None,
        reconnect_seconds: float = 3.0,
    ) -> None:
        self.rabbitmq_url = rabbitmq_url or os.getenv("RABBITMQ_URL", DEFAULT_RABBITMQ_URL)
        self.queue_name = queue_name or os.getenv("API_GATEWAY_STATUS_QUEUE", TASK_STATUS_QUEUE)
        self._on_event = on_event
        self._pika = pika_module
        self._reconnect_seconds = reconnect_seconds
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._connection: Any = None
        self._channel: Any = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._consume_forever,
            name="api-gateway-task-status-consumer",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        connection = self._connection
        channel = self._channel
        if connection is not None and channel is not None and connection.is_open:
            try:
                connection.add_callback_threadsafe(channel.stop_consuming)
            except Exception:
                logger.debug("Could not stop RabbitMQ consumer cleanly", exc_info=True)
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def handle_message(self, channel: Any, method: Any, properties: Any, body: bytes) -> None:
        delivery_tag = method.delivery_tag
        try:
            event_type, board_id = self._parse_event(
                method.routing_key,
                getattr(properties, "headers", None),
                body,
            )
        except InvalidTaskStatusEvent as error:
            logger.warning("Rejecting invalid pipeline task event: %s", error)
            channel.basic_reject(delivery_tag=delivery_tag, requeue=False)
            return

        try:
            known_board = self._on_event(event_type, board_id)
        except Exception:
            logger.exception("Could not apply pipeline event to board %s", board_id)
            channel.basic_nack(delivery_tag=delivery_tag, requeue=True)
            return

        if not known_board:
            logger.warning("Rejecting pipeline event for unknown board %s", board_id)
            channel.basic_reject(delivery_tag=delivery_tag, requeue=False)
            return
        channel.basic_ack(delivery_tag=delivery_tag)

    def _parse_event(
        self,
        routing_key: str,
        headers: dict[str, Any] | None,
        body: bytes,
    ) -> tuple[str, str]:
        if not isinstance(headers, dict):
            raise InvalidTaskStatusEvent("Missing required headers")
        if set(headers) != {"trace-id", "event-type"}:
            raise InvalidTaskStatusEvent("Headers must contain only trace-id and event-type")

        try:
            UUID(str(headers["trace-id"]))
        except (ValueError, TypeError, AttributeError) as error:
            raise InvalidTaskStatusEvent("trace-id must be a UUID") from error

        event_type = headers["event-type"]
        if not isinstance(event_type, str) or event_type not in _EVENT_ROUTING_KEYS:
            raise InvalidTaskStatusEvent("Unsupported event-type")
        if routing_key != _EVENT_ROUTING_KEYS[event_type]:
            raise InvalidTaskStatusEvent("event-type does not match routing key")

        try:
            payload = json.loads(body.decode("utf-8"))
            board_id = str(UUID(payload["boardId"]))
        except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
            raise InvalidTaskStatusEvent("Payload must contain a UUID boardId") from error
        if not isinstance(payload, dict):
            raise InvalidTaskStatusEvent("Payload must be a JSON object")
        return event_type, board_id

    def _consume_forever(self) -> None:
        while not self._stop_event.is_set():
            connection = None
            try:
                if self._pika is None:
                    import pika

                    self._pika = pika
                connection = self._pika.BlockingConnection(
                    self._pika.URLParameters(self.rabbitmq_url)
                )
                self._connection = connection
                channel = connection.channel()
                self._channel = channel
                channel.exchange_declare(
                    exchange=TASK_EVENTS_EXCHANGE,
                    exchange_type="topic",
                    durable=True,
                    auto_delete=False,
                )
                channel.queue_declare(queue=self.queue_name, durable=True, auto_delete=False)
                channel.queue_bind(
                    queue=self.queue_name,
                    exchange=TASK_EVENTS_EXCHANGE,
                    routing_key=TASK_STATUS_ROUTING_KEY,
                )
                channel.basic_qos(prefetch_count=1)
                channel.basic_consume(
                    queue=self.queue_name,
                    on_message_callback=self.handle_message,
                    auto_ack=False,
                )
                channel.start_consuming()
            except Exception:
                if not self._stop_event.is_set():
                    logger.warning("RabbitMQ status consumer disconnected; retrying", exc_info=True)
            finally:
                self._channel = None
                self._connection = None
                if connection is not None and connection.is_open:
                    try:
                        connection.close()
                    except Exception:
                        logger.debug("Could not close RabbitMQ consumer connection", exc_info=True)
            self._stop_event.wait(self._reconnect_seconds)
