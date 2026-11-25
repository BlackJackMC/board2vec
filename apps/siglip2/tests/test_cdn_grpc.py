import io
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import Mock

import grpc
import pytest
import siglip2_pb2
import siglip2_pb2_grpc
from app.errors import (
    DownloadedImageInvalidError,
    ImageDownloadTimeoutError,
    ImageDownloadTooLargeError,
    ImageDownloadUnavailableError,
    ImageNotFoundError,
)
from app.interfaces.image_reader import ImageReader
from app.interfaces.scored_region_classifier import ScoredRegionClassifier
from app.use_cases.classify_regions import ClassifyRegionsUseCase
from app.use_cases.resolve_board import ResolveBoard
from domain.classification import ClassScores, Prediction
from infra.cdn.config import CdnConfig
from infra.cdn.image_reader import GarageImageReader
from infra.grpc.config import ServerConfig
from infra.grpc.server import SigLIP2Server
from PIL import Image

from packages.domain.region_type import RegionType


@pytest.fixture
def png() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (20, 20), "white").save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def request_message() -> siglip2_pb2.ClassifyRegionsRequest:
    message = siglip2_pb2.ClassifyRegionsRequest()
    message.board.id = "frame-1"
    message.board.extension = ".png"
    region = message.regions.add(region_id="r2")
    for x, y in ((0, 0), (10, 0), (10, 10), (0, 10)):
        region.bounding_box.corners.add(x=x, y=y)
    return message


@pytest.fixture
def classifier() -> Mock:
    classifier = Mock(spec=ScoredRegionClassifier)
    classifier.predict.return_value = [Prediction(RegionType.HANDWRITING, ClassScores(1.0, 0.0))]
    return classifier


@pytest.fixture
def reader(png: bytes) -> Mock:
    reader = Mock(spec=ImageReader)
    reader.read.return_value = png
    return reader


@pytest.fixture
def stub(classifier, reader) -> Iterator[siglip2_pb2_grpc.SigLIP2ServiceStub]:
    server = SigLIP2Server(
        ClassifyRegionsUseCase(classifier),
        ServerConfig(port=0, shutdown_grace_seconds=0),
        board_resolver=ResolveBoard(reader),
    )
    server.start()
    try:
        with grpc.insecure_channel(f"127.0.0.1:{server.port}") as channel:
            grpc.channel_ready_future(channel).result(timeout=5)
            yield siglip2_pb2_grpc.SigLIP2ServiceStub(channel)
    finally:
        server.stop()


def test_rpc_downloads_missing_bytes_and_preserves_ids(
    stub, request_message, reader, classifier, png
):
    response = stub.ClassifyRegions(request_message, timeout=5)

    assert response.results[0].region_id == "r2"
    assert response.results[0].HasField("label")
    assert response.results[0].label == 0
    assert response.results[0].scores.sketch == 0.0
    assert reader.read.call_args.args == ("frame-1",)
    # gRPC deadline propagation can round the remaining time slightly upward.
    assert 0 < reader.read.call_args.kwargs["timeout_seconds"] <= 5.1
    assert classifier.predict.call_args.args[0].data == png
    assert classifier.predict.call_args.args[0].id == "frame-1"
    assert request_message.board.data == b""


def test_rpc_with_inline_bytes_does_not_download(stub, request_message, reader, png):
    request_message.board.data = png
    stub.ClassifyRegions(request_message, timeout=5)
    reader.read.assert_not_called()


def test_invalid_inline_bytes_do_not_trigger_cdn_fallback(
    stub, request_message, reader, classifier
):
    request_message.board.data = b"invalid inline image"
    with pytest.raises(grpc.RpcError) as caught:
        stub.ClassifyRegions(request_message, timeout=5)
    assert caught.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    reader.read.assert_not_called()
    classifier.predict.assert_not_called()


@pytest.mark.parametrize("board_id", [None, "", " "])
def test_rpc_requires_id_if_bytes_are_missing(board_id, stub, request_message, reader, classifier):
    request_message.board.ClearField("id")
    if board_id is not None:
        request_message.board.id = board_id
    with pytest.raises(grpc.RpcError) as caught:
        stub.ClassifyRegions(request_message, timeout=5)
    assert caught.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    reader.read.assert_not_called()
    classifier.predict.assert_not_called()


@pytest.mark.parametrize(
    "error, expected",
    [
        (ImageNotFoundError("missing"), grpc.StatusCode.NOT_FOUND),
        (ImageDownloadUnavailableError("private credentials detail"), grpc.StatusCode.UNAVAILABLE),
        (ImageDownloadTimeoutError("timeout"), grpc.StatusCode.UNAVAILABLE),
        (ImageDownloadTooLargeError("large"), grpc.StatusCode.RESOURCE_EXHAUSTED),
        (DownloadedImageInvalidError("bad"), grpc.StatusCode.FAILED_PRECONDITION),
    ],
)
def test_rpc_maps_download_errors_and_does_not_run_model(
    error, expected, stub, request_message, reader, classifier
):
    reader.read.side_effect = error
    with pytest.raises(grpc.RpcError) as caught:
        stub.ClassifyRegions(request_message, timeout=5)
    assert caught.value.code() == expected
    assert "private credentials detail" not in caught.value.details()
    classifier.predict.assert_not_called()


@pytest.mark.parametrize("image", [b"", b"invalid CDN image"])
def test_invalid_downloaded_image_is_failed_precondition(
    image, stub, request_message, reader, classifier
):
    reader.read.return_value = image
    with pytest.raises(grpc.RpcError) as caught:
        stub.ClassifyRegions(request_message, timeout=5)
    assert caught.value.code() == grpc.StatusCode.FAILED_PRECONDITION
    classifier.predict.assert_not_called()


@pytest.mark.parametrize("coords", [(1, 1, 1.1, 1.1), (100, 100, 110, 110)])
def test_invalid_region_on_valid_cdn_image_is_invalid_argument(
    coords, stub, request_message, reader, classifier
):
    left, top, right, bottom = coords
    del request_message.regions[0].bounding_box.corners[:]
    for x, y in ((left, top), (right, top), (right, bottom), (left, bottom)):
        request_message.regions[0].bounding_box.corners.add(x=x, y=y)

    with pytest.raises(grpc.RpcError) as caught:
        stub.ClassifyRegions(request_message, timeout=5)

    assert caught.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    reader.read.assert_called_once()
    classifier.predict.assert_not_called()


def test_real_s3_adapter_downloads_from_local_storage_over_rpc(
    png: bytes, classifier: Mock, request_message: siglip2_pb2.ClassifyRegionsRequest
) -> None:
    requests_seen = []

    class StorageHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests_seen.append((self.path, self.headers.get("Authorization", "")))
            self.send_response(200)
            self.send_header("Content-Length", str(len(png)))
            self.send_header("Content-Type", "image/png")
            self.end_headers()
            self.wfile.write(png)

        def log_message(self, *args):
            pass

    storage = ThreadingHTTPServer(("127.0.0.1", 0), StorageHandler)
    thread = threading.Thread(target=storage.serve_forever, daemon=True)
    thread.start()
    reader = GarageImageReader(
        CdnConfig(
            endpoint=f"http://127.0.0.1:{storage.server_port}",
            access_key="test",
            secret_key="secret",
        )
    )
    server = SigLIP2Server(
        ClassifyRegionsUseCase(classifier),
        ServerConfig(port=0, shutdown_grace_seconds=0),
        board_resolver=ResolveBoard(reader),
    )
    try:
        server.start()
        with grpc.insecure_channel(f"127.0.0.1:{server.port}") as channel:
            response = siglip2_pb2_grpc.SigLIP2ServiceStub(channel).ClassifyRegions(
                request_message, timeout=5
            )
        assert response.results[0].region_id == "r2"
        assert classifier.predict.call_args.args[0].data == png
        assert requests_seen[0][0] == "/board2vec/boards/frame-1.png"
        assert requests_seen[0][1].startswith("AWS4-HMAC-SHA256")
    finally:
        server.stop()
        storage.shutdown()
        storage.server_close()
        thread.join(timeout=5)
