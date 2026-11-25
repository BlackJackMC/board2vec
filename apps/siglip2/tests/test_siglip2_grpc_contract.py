import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import siglip2_pb2
import siglip2_pb2_grpc

SERVICE_DIR = Path(__file__).resolve().parents[1]
GENERATED_FILES = (
    "common_pb2.py",
    "common_pb2.pyi",
    "siglip2_pb2.py",
    "siglip2_pb2.pyi",
    "siglip2_pb2_grpc.py",
)


def test_service_defines_the_approved_unary_method() -> None:
    service = siglip2_pb2.DESCRIPTOR.services_by_name["SigLIP2Service"]

    assert service.full_name == "board2vec.siglip2.v1.SigLIP2Service"
    assert len(service.methods) == 1
    method = service.methods[0]
    assert method.name == "ClassifyRegions"
    assert not method.client_streaming
    assert not method.server_streaming
    assert method.input_type.full_name == "board2vec.siglip2.v1.ClassifyRegionsRequest"
    assert method.output_type.full_name == "board2vec.siglip2.v1.ClassifyRegionsResponse"


def test_client_stub_uses_the_approved_route_and_serializers() -> None:
    channel = Mock()

    stub = siglip2_pb2_grpc.SigLIP2ServiceStub(channel)

    channel.unary_unary.assert_called_once_with(
        "/board2vec.siglip2.v1.SigLIP2Service/ClassifyRegions",
        request_serializer=siglip2_pb2.ClassifyRegionsRequest.SerializeToString,
        response_deserializer=siglip2_pb2.ClassifyRegionsResponse.FromString,
        _registered_method=True,
    )
    assert stub.ClassifyRegions is channel.unary_unary.return_value


def test_servicer_registration_exposes_the_approved_service() -> None:
    server = Mock()
    servicer = siglip2_pb2_grpc.SigLIP2ServiceServicer()

    siglip2_pb2_grpc.add_SigLIP2ServiceServicer_to_server(servicer, server)

    server.add_generic_rpc_handlers.assert_called_once()
    name, handlers = server.add_registered_method_handlers.call_args.args
    assert name == "board2vec.siglip2.v1.SigLIP2Service"
    assert set(handlers) == {"ClassifyRegions"}
    assert not handlers["ClassifyRegions"].request_streaming
    assert not handlers["ClassifyRegions"].response_streaming


def test_generation_is_reproducible_and_imports_work_outside_repo(tmp_path: Path) -> None:
    subprocess.run(
        [
            sys.executable,
            str(SERVICE_DIR / "scripts/generate_stubs.py"),
            "--output",
            str(tmp_path),
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    for name in GENERATED_FILES:
        assert (tmp_path / name).read_bytes() == (SERVICE_DIR / "generated" / name).read_bytes()

    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(tmp_path)
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import common_pb2, siglip2_pb2, siglip2_pb2_grpc; "
                "assert siglip2_pb2_grpc.SigLIP2ServiceStub; "
                "assert siglip2_pb2_grpc.SigLIP2ServiceServicer"
            ),
        ],
        cwd=tmp_path,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
