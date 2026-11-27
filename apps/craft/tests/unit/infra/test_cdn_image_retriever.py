from unittest.mock import Mock

import boto3
import pytest
from botocore.exceptions import ClientError

from infra.cdn_image_retriever import CdnImageRetriever


@pytest.fixture
def s3_client(monkeypatch: pytest.MonkeyPatch) -> Mock:
    client = Mock()

    monkeypatch.setenv("CDN_ENDPOINT", "http://localhost:3900")
    monkeypatch.setenv("CDN_REGION", "garage")
    monkeypatch.setenv("CDN_ACCESS_KEY", "test-access-key")
    monkeypatch.setenv("CDN_SECRET_KEY", "test-secret-key")
    monkeypatch.setenv("CDN_BUCKET", "board2vec")

    monkeypatch.setattr(boto3, "client", Mock(return_value=client))

    return client


def test_retrieve_returns_board_and_closes_body(s3_client: Mock) -> None:
    body = Mock()
    body.read.return_value = b"image-bytes"
    s3_client.get_object.return_value = {"Body": body}

    retriever = CdnImageRetriever()
    board = retriever.retrieve("boards/image-001.PNG")

    assert board.id == "boards/image-001.PNG"
    assert board.data == b"image-bytes"
    assert board.extension == ".png"

    s3_client.get_object.assert_called_once_with(
        Bucket="board2vec",
        Key="boards/image-001.PNG",
    )
    body.read.assert_called_once_with()
    body.close.assert_called_once_with()


@pytest.mark.parametrize("image_id", ["", "   "])
def test_retrieve_rejects_empty_image_id(
    s3_client: Mock,
    image_id: str,
) -> None:
    retriever = CdnImageRetriever()

    with pytest.raises(ValueError, match="image_id must not be empty"):
        retriever.retrieve(image_id)

    s3_client.get_object.assert_not_called()


def test_retrieve_rejects_empty_object_body(s3_client: Mock) -> None:
    body = Mock()
    body.read.return_value = b""
    s3_client.get_object.return_value = {"Body": body}

    retriever = CdnImageRetriever()

    with pytest.raises(ValueError, match="must not be empty"):
        retriever.retrieve("image.png")

    body.close.assert_called_once_with()


def test_retrieve_maps_missing_object_to_file_not_found(
    s3_client: Mock,
) -> None:
    error = ClientError(
        {
            "Error": {"Code": "NoSuchKey", "Message": "Not found"},
            "ResponseMetadata": {"HTTPStatusCode": 404},
        },
        "GetObject",
    )
    s3_client.get_object.side_effect = error

    retriever = CdnImageRetriever()

    with pytest.raises(FileNotFoundError, match="was not found"):
        retriever.retrieve("missing.png")


def test_retrieve_propagates_other_s3_errors(s3_client: Mock) -> None:
    error = ClientError(
        {
            "Error": {"Code": "AccessDenied", "Message": "Denied"},
            "ResponseMetadata": {"HTTPStatusCode": 403},
        },
        "GetObject",
    )
    s3_client.get_object.side_effect = error

    retriever = CdnImageRetriever()

    with pytest.raises(ClientError):
        retriever.retrieve("private.png")


def test_retrieve_closes_body_when_read_fails(s3_client: Mock) -> None:
    body = Mock()
    body.read.side_effect = OSError("Connection interrupted")
    s3_client.get_object.return_value = {"Body": body}

    retriever = CdnImageRetriever()

    with pytest.raises(OSError, match="Connection interrupted"):
        retriever.retrieve("image.png")

    body.close.assert_called_once_with()


def test_retrieve_uses_empty_extension_without_suffix(
    s3_client: Mock,
) -> None:
    body = Mock()
    body.read.return_value = b"image-bytes"
    s3_client.get_object.return_value = {"Body": body}

    retriever = CdnImageRetriever()
    board = retriever.retrieve("image-without-extension")

    assert board.extension == ""
    body.close.assert_called_once_with()
