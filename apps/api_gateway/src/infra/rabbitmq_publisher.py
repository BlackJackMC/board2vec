from __future__ import annotations

import json
import os
from uuid import UUID

from app.ports.event_publisher import BoardEventPublishError

BOARD_EVENTS_EXCHANGE = "board_events_exchange"
BOARD_UPLOADED_ROUTING_KEY = "board.uploaded"
BOARD_UPLOADED_EVENT_TYPE = "Board.Uploaded"
DEFAULT_RABBITMQ_URL = "amqp://board2vec_user:board2vec_password@localhost:5672/"


class RabbitMQBoardEventPublisher:
    def __init__(self, rabbitmq_url: str | None = None, pika_module=None) -> None:
        self.rabbitmq_url = rabbitmq_url or os.getenv("RABBITMQ_URL", DEFAULT_RABBITMQ_URL)
        self._pika = pika_module

    def publish_board_uploaded(
        self,
        board_id: str,
        trace_id: str,
        polygon: list[list[float]] | None = None,
    ) -> None:
        board_id = str(UUID(board_id))
        trace_id = str(UUID(trace_id))
        connection = None

        try:
            if self._pika is None:
                import pika

                self._pika = pika

            connection = self._pika.BlockingConnection(
                self._pika.URLParameters(self.rabbitmq_url)
            )
            channel = connection.channel()
            channel.exchange_declare(
                exchange=BOARD_EVENTS_EXCHANGE,
                exchange_type="topic",
                durable=True,
                auto_delete=False,
            )
            channel.confirm_delivery()
            payload: dict[str, object] = {"boardId": board_id}
            if polygon is not None:
                payload["polygon"] = [[float(x), float(y)] for x, y in polygon]
            confirmed = channel.basic_publish(
                exchange=BOARD_EVENTS_EXCHANGE,
                routing_key=BOARD_UPLOADED_ROUTING_KEY,
                body=json.dumps(payload).encode("utf-8"),
                properties=self._pika.BasicProperties(
                    headers={"trace-id": trace_id, "event-type": BOARD_UPLOADED_EVENT_TYPE},
                    content_type="application/json",
                    delivery_mode=2,
                ),
                mandatory=True,
            )
            if confirmed is False:
                raise BoardEventPublishError("RabbitMQ did not confirm the board.uploaded event")
        except Exception as error:
            if isinstance(error, BoardEventPublishError):
                raise
            raise BoardEventPublishError("Could not publish board.uploaded event") from error
        finally:
            if connection is not None and connection.is_open:
                try:
                    connection.close()
                except Exception:
                    pass
