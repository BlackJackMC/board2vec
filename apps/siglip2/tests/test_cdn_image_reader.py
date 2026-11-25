import io
from unittest.mock import Mock

import pytest
from app.errors import (
    ImageDownloadTimeoutError,
    ImageDownloadTooLargeError,
    ImageDownloadUnavailableError,
    ImageNotFoundError,
)
from botocore.exceptions import ClientError, EndpointConnectionError, ReadTimeoutError
from infra.cdn.config import CdnConfig
from infra.cdn.image_reader import GarageImageReader


class FakeBody(io.BytesIO):
    def set_socket_timeout(self, seconds: float) -> None:
        assert seconds > 0


@pytest.fixture
def cdn_config() -> CdnConfig:
    return CdnConfig(endpoint="http://localhost:3900", access_key="test", secret_key="secret")


@pytest.fixture
def client(monkeypatch) -> Mock:
    client = Mock()
    session = Mock()
    session.client.return_value = client
    monkeypatch.setattr("infra.cdn.image_reader.boto3.session.Session", Mock(return_value=session))
    return client


def test_reader_uses_confirmed_object_key_and_closes_resources(cdn_config, client) -> None:
    body = FakeBody(b"image-data")
    client.get_object.return_value = {"Body": body, "ContentLength": 10}

    result = GarageImageReader(cdn_config).read("frame-1", timeout_seconds=2)

    assert result == b"image-data"
    client.get_object.assert_called_once_with(Bucket="board2vec", Key="boards/frame-1.png")
    assert body.closed
    client.close.assert_called_once_with()


def test_client_configuration_uses_path_addressing_and_no_retry(cdn_config, client) -> None:
    client.get_object.return_value = {"Body": FakeBody(b"image")}
    GarageImageReader(cdn_config).read("id", timeout_seconds=0.5)
    import infra.cdn.image_reader as reader_module

    args = reader_module.boto3.session.Session.return_value.client.call_args.kwargs
    assert args["endpoint_url"] == "http://localhost:3900"
    assert args["config"].signature_version == "s3v4"
    assert args["config"].s3["addressing_style"] == "path"
    assert args["config"].retries["total_max_attempts"] == 1
    assert 0 < args["config"].connect_timeout <= 0.5
    assert 0 < args["config"].read_timeout <= 0.5


@pytest.mark.parametrize("known_size", [True, False])
def test_reader_enforces_limit_even_without_content_length(known_size, client) -> None:
    config = CdnConfig("http://localhost:3900", "key", "secret", max_download_bytes=4)
    body = FakeBody(b"12345")
    response = {"Body": body}
    if known_size:
        response["ContentLength"] = 5
    client.get_object.return_value = response
    with pytest.raises(ImageDownloadTooLargeError):
        GarageImageReader(config).read("id")
    assert body.closed
    client.close.assert_called_once_with()


def test_reader_accepts_exact_byte_limit(client) -> None:
    config = CdnConfig("http://localhost:3900", "key", "secret", max_download_bytes=4)
    client.get_object.return_value = {"Body": FakeBody(b"1234"), "ContentLength": 4}
    assert GarageImageReader(config).read("id") == b"1234"


def test_empty_object_does_not_access_a_closed_socket(cdn_config, client) -> None:
    body = Mock()
    body.set_socket_timeout.side_effect = AssertionError("Socket is already closed")
    client.get_object.return_value = {"Body": body, "ContentLength": 0}
    assert GarageImageReader(cdn_config).read("id") == b""
    body.set_socket_timeout.assert_not_called()
    body.close.assert_called_once_with()


def test_incomplete_download_is_unavailable(cdn_config, client) -> None:
    body = FakeBody(b"123")
    client.get_object.return_value = {"Body": body, "ContentLength": 5}
    with pytest.raises(ImageDownloadUnavailableError, match="incomplete"):
        GarageImageReader(cdn_config).read("id")
    assert body.closed


@pytest.mark.parametrize("code", ["NoSuchKey", "NotFound", "404"])
def test_missing_object_is_distinct_from_cdn_failure(code, cdn_config, client) -> None:
    client.get_object.side_effect = ClientError({"Error": {"Code": code}}, "GetObject")
    with pytest.raises(ImageNotFoundError):
        GarageImageReader(cdn_config).read("id")
    client.close.assert_called_once_with()


@pytest.mark.parametrize("code", ["AccessDenied", "NoSuchBucket", "InternalError"])
def test_access_and_storage_errors_are_unavailable(code, cdn_config, client) -> None:
    client.get_object.side_effect = ClientError({"Error": {"Code": code}}, "GetObject")
    with pytest.raises(ImageDownloadUnavailableError):
        GarageImageReader(cdn_config).read("id")


@pytest.mark.parametrize(
    "error",
    [
        ReadTimeoutError(endpoint_url="http://localhost:3900"),
        EndpointConnectionError(endpoint_url="http://localhost:3900"),
    ],
)
def test_network_errors_are_wrapped(error, cdn_config, client) -> None:
    client.get_object.side_effect = error
    expected = (
        ImageDownloadTimeoutError
        if isinstance(error, ReadTimeoutError)
        else ImageDownloadUnavailableError
    )
    with pytest.raises(expected):
        GarageImageReader(cdn_config).read("id")


def test_stream_failure_closes_body(cdn_config, client) -> None:
    body = Mock()
    body.read.side_effect = ReadTimeoutError(endpoint_url="http://localhost:3900")
    client.get_object.return_value = {"Body": body}
    with pytest.raises(ImageDownloadTimeoutError):
        GarageImageReader(cdn_config).read("id")
    body.close.assert_called_once_with()
    client.close.assert_called_once_with()


@pytest.mark.parametrize("budget", [0, -1, float("nan"), float("inf")])
def test_expired_budget_does_not_call_storage(budget, cdn_config, client) -> None:
    with pytest.raises(ImageDownloadTimeoutError):
        GarageImageReader(cdn_config).read("id", timeout_seconds=budget)
    client.get_object.assert_not_called()


def test_total_budget_is_checked_after_get_object(monkeypatch, cdn_config, client) -> None:
    body = FakeBody(b"image")
    client.get_object.return_value = {"Body": body}
    times = iter([0.0, 0.0, 0.0, 11.0])
    monkeypatch.setattr("infra.cdn.image_reader.time.monotonic", lambda: next(times))
    with pytest.raises(ImageDownloadTimeoutError):
        GarageImageReader(cdn_config).read("id")
    assert body.closed


def test_config_is_optional_and_secrets_are_not_in_repr() -> None:
    assert CdnConfig.from_env({}) is None
    config = CdnConfig.from_env(
        {
            "CDN_ENDPOINT": "http://localhost:3900",
            "CDN_ACCESS_KEY": "private-access",
            "CDN_SECRET_KEY": "private-secret",
            "CDN_BUCKET": "images",
            "CDN_REGION": "garage",
            "SIGLIP2_CDN_DOWNLOAD_TIMEOUT_SECONDS": "2",
            "SIGLIP2_CDN_MAX_DOWNLOAD_BYTES": "1000",
        }
    )
    assert config.bucket == "images"
    assert config.download_timeout_seconds == 2
    assert config.max_download_bytes == 1000
    assert "private-access" not in repr(config)
    assert "private-secret" not in repr(config)


@pytest.mark.parametrize(
    "overrides",
    [
        {"CDN_ENDPOINT": "ftp://storage"},
        {"CDN_ENDPOINT": "http://user:password@storage"},
        {"CDN_SECRET_KEY": ""},
        {"SIGLIP2_CDN_DOWNLOAD_TIMEOUT_SECONDS": "nan"},
        {"SIGLIP2_CDN_DOWNLOAD_TIMEOUT_SECONDS": "0"},
        {"SIGLIP2_CDN_MAX_DOWNLOAD_BYTES": "0"},
    ],
)
def test_invalid_cdn_configuration_is_rejected(overrides) -> None:
    env = {
        "CDN_ENDPOINT": "http://localhost:3900",
        "CDN_ACCESS_KEY": "test",
        "CDN_SECRET_KEY": "secret",
    }
    with pytest.raises(ValueError):
        CdnConfig.from_env(env | overrides)
