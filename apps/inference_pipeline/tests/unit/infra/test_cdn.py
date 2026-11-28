import httpx
import pytest

from app.dtos.cdn import CdnDownloadResultDTO, CdnUploadResultDTO
from infra.cdn import GarageCdnStorage


def test_garage_cdn_upload_object_signs_request_and_returns_dto() -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    storage = GarageCdnStorage(
        endpoint="http://cdn.local:3900",
        bucket="board2vec",
        region="garage",
        access_key="test-key",
        secret_key="test-secret",
        client=client,
    )

    result = storage.upload_object("results/board-123.svg", b"<svg/>", "image/svg+xml")

    assert isinstance(result, CdnUploadResultDTO)
    assert result.bucket == "board2vec"
    assert result.key == "results/board-123.svg"
    assert result.url == "http://cdn.local:3900/board2vec/results/board-123.svg"
    assert result.content_type == "image/svg+xml"

    assert len(captured) == 1
    req = captured[0]
    assert req.method == "PUT"
    assert req.content == b"<svg/>"
    assert req.headers["content-type"] == "image/svg+xml"
    assert req.headers["authorization"].startswith("AWS4-HMAC-SHA256 Credential=test-key/")
    assert "x-amz-date" in req.headers
    assert "x-amz-content-sha256" in req.headers


def test_garage_cdn_download_object_returns_dto() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/board2vec/results/board-123.svg"
        return httpx.Response(200, content=b"<svg/>", headers={"content-type": "image/svg+xml"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    storage = GarageCdnStorage(
        endpoint="http://cdn.local:3900",
        bucket="board2vec",
        client=client,
    )

    result = storage.download_object("results/board-123.svg")

    assert result == CdnDownloadResultDTO(
        bucket="board2vec",
        key="results/board-123.svg",
        data=b"<svg/>",
        content_type="image/svg+xml",
    )


def test_garage_cdn_upload_requires_key() -> None:
    storage = GarageCdnStorage(client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200))))
    with pytest.raises(ValueError, match="Object key"):
        storage.upload_object("", b"<svg/>", "image/svg+xml")
