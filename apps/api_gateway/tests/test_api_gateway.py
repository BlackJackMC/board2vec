from types import SimpleNamespace
from uuid import UUID

import pytest
from starlette.exceptions import HTTPException

from app.ports.board_event_publisher import BoardEventPublishError
from infra.memory_repository import board_repository
from infra.rabbitmq_board_event_publisher import RabbitMQBoardEventPublisher
from presentation.main import (
    app,
    configure_board_event_publisher,
    PresignRequest,
    UpdateBoardStatusRequest,
    create_board_download,
    create_board_upload,
    get_board_status,
    get_welcome,
    request_board_processing,
    update_board_status,
)


def setup_function() -> None:
    board_repository.clear()
    configure_board_event_publisher(RabbitMQBoardEventPublisher())


def test_welcome_returns_message() -> None:
    assert get_welcome() == {"message": "Welcome to Board2Vec!"}


def test_upload_status_update_and_download_flow() -> None:
    upload = create_board_upload(
        PresignRequest(filename="board.jpg", content_type="image/jpeg", size_bytes=2048)
    )
    board_id = UUID(str(upload["image_id"]))
    assert upload["expires_in"] == 300

    initial_status = get_board_status(board_id)
    assert initial_status == {"result_url": None, "status": "pending"}

    with pytest.raises(HTTPException) as not_ready:
        create_board_download(board_id)
    assert not_ready.value.status_code == 409

    updated = update_board_status(
        board_id,
        UpdateBoardStatusRequest(
            status="completed",
            result_url="https://files.example.test/result.svg",
        ),
    )
    assert updated == {
        "result_url": "https://files.example.test/result.svg",
        "status": "completed",
    }

    download = create_board_download(board_id)
    assert download["expires_in"] == 300
    assert str(download["download_url"]).startswith("https://")


def test_unsupported_upload_and_unknown_board_are_rejected() -> None:
    with pytest.raises(HTTPException) as unsupported:
        create_board_upload(
            PresignRequest(filename="board.txt", content_type="text/plain", size_bytes=10)
        )
    assert unsupported.value.status_code == 415

    with pytest.raises(HTTPException) as missing_board:
        get_board_status(UUID("00000000-0000-0000-0000-000000000000"))
    assert missing_board.value.status_code == 404


def test_unknown_status_does_not_change_board() -> None:
    upload = create_board_upload(
        PresignRequest(filename="board.jpg", content_type="image/jpeg", size_bytes=10)
    )
    board_id = UUID(str(upload["image_id"]))

    with pytest.raises(HTTPException) as invalid_status:
        update_board_status(board_id, UpdateBoardStatusRequest(status="unknown"))
    assert invalid_status.value.status_code == 400
    assert get_board_status(board_id)["status"] == "pending"


def test_process_endpoint_calls_pipeline_and_updates_status() -> None:
    class FakeBoardEventPublisher:
        def __init__(self) -> None:
            self.published: tuple[str, str] | None = None

        def publish_board_uploaded(self, board_id: str, trace_id: str) -> None:
            assert board_id == expected_board_id
            self.published = (board_id, trace_id)

    upload = create_board_upload(
        PresignRequest(filename="board.jpg", content_type="image/jpeg", size_bytes=10)
    )
    expected_board_id = str(upload["image_id"])

    publisher = FakeBoardEventPublisher()
    configure_board_event_publisher(publisher)

    result = request_board_processing(UUID(expected_board_id), SimpleNamespace(app=app))

    assert result["task_id"] == publisher.published[1]
    assert result["status"] == "processing"
    assert publisher.published[0] == expected_board_id
    assert get_board_status(UUID(expected_board_id))["status"] == "processing"


def test_process_endpoint_keeps_pending_status_when_broker_fails() -> None:
    class FailingPublisher:
        def publish_board_uploaded(self, board_id: str, trace_id: str) -> None:
            raise BoardEventPublishError("broker unavailable")

    upload = create_board_upload(
        PresignRequest(filename="board.jpg", content_type="image/jpeg", size_bytes=10)
    )
    board_id = UUID(str(upload["image_id"]))
    configure_board_event_publisher(FailingPublisher())

    with pytest.raises(HTTPException) as unavailable:
        request_board_processing(board_id, SimpleNamespace(app=app))

    assert unavailable.value.status_code == 503
    assert get_board_status(board_id)["status"] == "pending"
