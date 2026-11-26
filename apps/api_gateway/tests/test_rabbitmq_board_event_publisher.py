from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.ports.board_event_publisher import BoardEventPublishError
from infra.rabbitmq_board_event_publisher import (
    BOARD_EVENTS_EXCHANGE,
    BOARD_UPLOADED_EVENT_TYPE,
    BOARD_UPLOADED_ROUTING_KEY,
    RabbitMQBoardEventPublisher,
)


class FakeChannel:
    def __init__(self) -> None:
        self.exchange_declaration = None
        self.confirmed = False
        self.published = None

    def exchange_declare(self, **kwargs) -> None:
        self.exchange_declaration = kwargs

    def confirm_delivery(self) -> None:
        self.confirmed = True

    def basic_publish(self, **kwargs) -> bool:
        self.published = kwargs
        return True


class FakePika:
    def __init__(self) -> None:
        self.channel_instance = FakeChannel()
        self.connection = None

    def URLParameters(self, url):
        return url

    def BasicProperties(self, **kwargs):
        return SimpleNamespace(**kwargs)

    def BlockingConnection(self, parameters):
        self.url = parameters
        owner = self

        class Connection:
            is_open = True

            def channel(self):
                return owner.channel_instance

            def close(self) -> None:
                self.is_open = False

        self.connection = Connection()
        return self.connection


def test_publisher_sends_contract_event_to_durable_topic_exchange() -> None:
    pika = FakePika()
    publisher = RabbitMQBoardEventPublisher(rabbitmq_url="amqp://test", pika_module=pika)
    board_id = "adfc3e53-7e16-4cbe-beb0-3b412d3bf618"
    trace_id = "59aa3f2e-c290-43ca-8e09-7bc70abc7f85"

    publisher.publish_board_uploaded(board_id, trace_id)

    assert pika.url == "amqp://test"
    assert pika.channel_instance.exchange_declaration == {
        "exchange": BOARD_EVENTS_EXCHANGE,
        "exchange_type": "topic",
        "durable": True,
        "auto_delete": False,
    }
    assert pika.channel_instance.confirmed
    published = pika.channel_instance.published
    assert published["routing_key"] == BOARD_UPLOADED_ROUTING_KEY
    assert published["body"] == f'{{"boardId": "{board_id}"}}'.encode()
    assert published["properties"].headers == {
        "trace-id": trace_id,
        "event-type": BOARD_UPLOADED_EVENT_TYPE,
    }
    assert published["properties"].content_type == "application/json"
    assert published["properties"].delivery_mode == 2
    assert published["mandatory"] is True
    assert pika.connection.is_open is False


def test_publisher_translates_broker_connection_failure() -> None:
    class FailingPika(FakePika):
        def BlockingConnection(self, parameters):
            raise OSError("RabbitMQ is offline")

    publisher = RabbitMQBoardEventPublisher(pika_module=FailingPika())

    with pytest.raises(BoardEventPublishError) as raised:
        publisher.publish_board_uploaded(
            "adfc3e53-7e16-4cbe-beb0-3b412d3bf618",
            "59aa3f2e-c290-43ca-8e09-7bc70abc7f85",
        )

    assert isinstance(raised.value.__cause__, OSError)
