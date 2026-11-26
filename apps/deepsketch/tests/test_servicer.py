from collections.abc import Sequence

import grpc
import pytest

import common_pb2
import deepsketch_pb2
import deepsketch_pb2_grpc
from packages.domain.bounding_box import Point
from packages.domain.entities import Board

from app.interfaces.ports import (
    ImageNotFoundError,
    ImageReader,
    VectorizationGateway,
)
from config import load_config
from infra.grpc.server import create_server
from scripts.healthcheck import check_health


class FakeImageReader(ImageReader):
    def __init__(self, images: dict[str, bytes]) -> None:
        self.images = images
        self.requested: list[tuple[str, str]] = []

    def read(self, board_id: str, extension: str = ".png") -> bytes:
        self.requested.append((board_id, extension))
        if board_id not in self.images:
            raise ImageNotFoundError(f"Missing board_id={board_id}")
        return self.images[board_id]


class FakeGateway(VectorizationGateway):
    def __init__(
        self,
        outputs: Sequence[str] | None = None,
        error: BaseException | None = None,
    ) -> None:
        self.outputs = list(outputs) if outputs is not None else None
        self.error = error
        self.calls: list[dict[str, object]] = []

    def predict(
        self,
        board: Board,
        regions: Sequence[Sequence[Point]],
        refine: bool,
        rdp: bool,
    ) -> Sequence[str]:
        self.calls.append(
            {
                "board": board,
                "regions": regions,
                "refine": refine,
                "rdp": rdp,
            }
        )
        if self.error is not None:
            raise self.error
        if self.outputs is not None:
            return self.outputs
        return [
            f'<svg xmlns="http://www.w3.org/2000/svg" id="r{i}"></svg>'
            for i in range(len(regions))
        ]


def _start_test_server(
    gateway: VectorizationGateway,
    image_reader: ImageReader | None = None,
) -> tuple[grpc.Server, str]:
    config = load_config({})
    server, _ = create_server(
        config=config,
        gateway=gateway,
        image_reader=image_reader,
    )
    port = server.add_insecure_port("127.0.0.1:0")
    assert port > 0
    server.start()
    return server, f"127.0.0.1:{port}"


def _sample_region(region_id: str) -> deepsketch_pb2.SketchRegion:
    return deepsketch_pb2.SketchRegion(
        region_id=region_id,
        bounding_box=common_pb2.BoundingBox(
            corners=[
                common_pb2.Point(x=10.0, y=10.0),
                common_pb2.Point(x=60.0, y=10.0),
                common_pb2.Point(x=60.0, y=50.0),
                common_pb2.Point(x=10.0, y=50.0),
            ]
        ),
    )


def _sample_request(
    request_id: str = "req-1",
    regions: list[deepsketch_pb2.SketchRegion] | None = None,
    data: bytes = b"fake-png",
    board_id: str | None = "b1",
    options: deepsketch_pb2.VectorizationOptions | None = None,
) -> deepsketch_pb2.VectorizeBatchRequest:
    board = common_pb2.Board(data=data, extension=".png")
    if board_id is not None:
        board.id = board_id
    request = deepsketch_pb2.VectorizeBatchRequest(
        request_id=request_id,
        task_id="task-1",
        board=board,
        regions=[_sample_region("reg-1")] if regions is None else regions,
    )
    if options is not None:
        request.options.CopyFrom(options)
    return request


def test_grpc_vectorize_batch_success_defaults_and_healthcheck():
    gateway = FakeGateway()
    server, target = _start_test_server(gateway)
    try:
        assert check_health(target) is True

        with grpc.insecure_channel(target) as channel:
            stub = deepsketch_pb2_grpc.DeepSketchServiceStub(channel)
            response = stub.VectorizeBatch(
                _sample_request(
                    request_id="req-ok",
                    regions=[_sample_region("r-a"), _sample_region("r-b")],
                ),
                timeout=5.0,
            )

        assert response.request_id == "req-ok"
        assert [item.region_id for item in response.results] == ["r-a", "r-b"]
        assert gateway.calls[0]["refine"] is True
        assert gateway.calls[0]["rdp"] is False
    finally:
        server.stop(grace=1).wait()


def test_grpc_explicit_refine_false_and_empty_regions():
    gateway = FakeGateway()
    server, target = _start_test_server(gateway)
    try:
        with grpc.insecure_channel(target) as channel:
            stub = deepsketch_pb2_grpc.DeepSketchServiceStub(channel)

            empty_resp = stub.VectorizeBatch(
                _sample_request(request_id="req-empty", regions=[]),
                timeout=5.0,
            )
            assert empty_resp.request_id == "req-empty"
            assert list(empty_resp.results) == []
            assert gateway.calls == []

            stub.VectorizeBatch(
                _sample_request(
                    request_id="req-no-refine-rdp",
                    options=deepsketch_pb2.VectorizationOptions(
                        refine=False, rdp=True
                    ),
                ),
                timeout=5.0,
            )
            assert len(gateway.calls) == 1
            assert gateway.calls[0]["refine"] is False
            assert gateway.calls[0]["rdp"] is True
    finally:
        server.stop(grace=1).wait()


def test_grpc_validation_errors():
    gateway = FakeGateway()
    server, target = _start_test_server(gateway)
    try:
        with grpc.insecure_channel(target) as channel:
            stub = deepsketch_pb2_grpc.DeepSketchServiceStub(channel)

            bad_cases = [
                _sample_request(request_id=""),
                _sample_request(data=b"", board_id=None),
                _sample_request(data=b"", board_id="   "),
                _sample_request(regions=[_sample_region("")]),
                _sample_request(
                    regions=[_sample_region("dup"), _sample_region("dup")]
                ),
            ]
            for bad_request in bad_cases:
                with pytest.raises(grpc.RpcError) as exc_info:
                    stub.VectorizeBatch(bad_request, timeout=5.0)
                assert exc_info.value.code() == grpc.StatusCode.INVALID_ARGUMENT
            assert gateway.calls == []
    finally:
        server.stop(grace=1).wait()


@pytest.mark.parametrize(
    ("gateway", "expected_code"),
    [
        (FakeGateway(error=ValueError("bad crop")), grpc.StatusCode.INVALID_ARGUMENT),
        (FakeGateway(error=MemoryError("cuda oom")), grpc.StatusCode.RESOURCE_EXHAUSTED),
        (FakeGateway(error=RuntimeError("boom")), grpc.StatusCode.INTERNAL),
        (FakeGateway(outputs=[]), grpc.StatusCode.INTERNAL),
    ],
)
def test_grpc_error_mapping_from_gateway(
    gateway: FakeGateway,
    expected_code: grpc.StatusCode,
):
    server, target = _start_test_server(gateway)
    try:
        with grpc.insecure_channel(target) as channel:
            stub = deepsketch_pb2_grpc.DeepSketchServiceStub(channel)
            with pytest.raises(grpc.RpcError) as exc_info:
                stub.VectorizeBatch(_sample_request(), timeout=5.0)
            assert exc_info.value.code() == expected_code
            assert "Traceback" not in (exc_info.value.details() or "")
    finally:
        server.stop(grace=1).wait()


def test_grpc_cdn_fallback_when_board_data_is_empty():
    gateway = FakeGateway()
    reader = FakeImageReader({"board-cdn": b"cdn-png-bytes"})
    server, target = _start_test_server(gateway, image_reader=reader)
    try:
        with grpc.insecure_channel(target) as channel:
            stub = deepsketch_pb2_grpc.DeepSketchServiceStub(channel)

            response = stub.VectorizeBatch(
                _sample_request(
                    request_id="req-cdn",
                    data=b"",
                    board_id="board-cdn",
                ),
                timeout=5.0,
            )
            assert response.request_id == "req-cdn"
            assert reader.requested == [("board-cdn", ".png")]
            assert gateway.calls[0]["board"].data == b"cdn-png-bytes"

            with pytest.raises(grpc.RpcError) as not_found:
                stub.VectorizeBatch(
                    _sample_request(
                        request_id="req-missing",
                        data=b"",
                        board_id="missing-id",
                    ),
                    timeout=5.0,
                )
            assert not_found.value.code() == grpc.StatusCode.NOT_FOUND
    finally:
        server.stop(grace=1).wait()


def test_grpc_cdn_fallback_returns_unavailable_when_unconfigured():
    gateway = FakeGateway()
    server, target = _start_test_server(gateway, image_reader=None)
    try:
        with grpc.insecure_channel(target) as channel:
            stub = deepsketch_pb2_grpc.DeepSketchServiceStub(channel)
            with pytest.raises(grpc.RpcError) as exc_info:
                stub.VectorizeBatch(
                    _sample_request(
                        request_id="req-no-cdn",
                        data=b"",
                        board_id="board-cdn",
                    ),
                    timeout=5.0,
                )
            assert exc_info.value.code() == grpc.StatusCode.UNAVAILABLE
    finally:
        server.stop(grace=1).wait()
