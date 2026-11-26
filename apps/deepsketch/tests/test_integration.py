import io
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import grpc
from PIL import Image, ImageDraw
import pytest

import common_pb2
import deepsketch_pb2
import deepsketch_pb2_grpc

from app.interfaces.ports import ImageReader, VectorizationGateway
from config import load_config
from infra.grpc.server import create_server

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[3]
GARAGE_IMAGE = "dxflrs/garage:v2.5.0"
GARAGE_RPC_SECRET = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
GARAGE_ADMIN_TOKEN = "board2vec_admin_token"
GARAGE_ACCESS_KEY = "GK0123456789abcdef01234567"
GARAGE_SECRET_KEY = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
GARAGE_BUCKET = "board2vec"
GARAGE_REGION = "garage"


def _make_synthetic_png() -> bytes:
    image = Image.new("RGB", (256, 192), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((40, 40, 120, 120), outline="black", width=3)
    draw.ellipse((150, 50, 210, 110), outline="black", width=3)
    draw.line([(120, 80), (150, 80)], fill="black", width=3)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _pipeline_like_request(
    *,
    data: bytes,
    board_id: str = "synthetic_board",
    request_id: str = "pipeline-req-1",
) -> deepsketch_pb2.VectorizeBatchRequest:
    return deepsketch_pb2.VectorizeBatchRequest(
        request_id=request_id,
        task_id="integration-test-task",
        board=common_pb2.Board(id=board_id, data=data, extension=".png"),
        regions=[
            deepsketch_pb2.SketchRegion(
                region_id="0",
                bounding_box=common_pb2.BoundingBox(
                    corners=[
                        common_pb2.Point(x=20.0, y=20.0),
                        common_pb2.Point(x=235.0, y=20.0),
                        common_pb2.Point(x=235.0, y=155.0),
                        common_pb2.Point(x=20.0, y=155.0),
                    ]
                ),
            )
        ],
        options=deepsketch_pb2.VectorizationOptions(),
    )


class _StubGateway(VectorizationGateway):
    def predict(self, board, regions, refine, rdp):
        return [
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 192">'
            '<path d="M 40 40 L 120 120" fill="none" stroke="black"/>'
            "</svg>"
            for _ in regions
        ]


def test_pipeline_compatible_grpc_request_response_ci():
    server, _ = create_server(load_config({}), gateway=_StubGateway())
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    try:
        with grpc.insecure_channel(f"127.0.0.1:{port}") as channel:
            stub = deepsketch_pb2_grpc.DeepSketchServiceStub(channel)
            response = stub.VectorizeBatch(
                _pipeline_like_request(data=_make_synthetic_png()),
                timeout=10.0,
            )

        assert response.request_id == "pipeline-req-1"
        assert len(response.results) == 1
        assert response.results[0].region_id == "0"
        root = ET.fromstring(response.results[0].svg)
        assert root.tag.endswith("svg")
    finally:
        server.stop(grace=1).wait()


def _require_docker() -> None:
    import docker
    from docker.errors import DockerException

    try:
        client = docker.from_env()
        client.ping()
        client.close()
    except DockerException as error:
        pytest.skip(f"Docker is not available for testcontainers: {error}")


def test_deepsketch_container_grpc_via_testcontainers():
    image = os.getenv("DEEPSKETCH_TEST_IMAGE")
    if not image:
        pytest.skip("Set DEEPSKETCH_TEST_IMAGE=<docker-image> to run container test")

    _require_docker()
    from testcontainers.core.container import DockerContainer

    container = DockerContainer(image).with_exposed_ports(50054)
    with container:
        host = container.get_container_host_ip()
        port = container.get_exposed_port(50054)
        target = f"{host}:{port}"
        with grpc.insecure_channel(target) as channel:
            grpc.channel_ready_future(channel).result(timeout=60.0)
            stub = deepsketch_pb2_grpc.DeepSketchServiceStub(channel)
            response = stub.VectorizeBatch(
                _pipeline_like_request(data=_make_synthetic_png()),
                timeout=120.0,
            )

    assert response.request_id == "pipeline-req-1"
    assert len(response.results) == 1
    assert response.results[0].region_id == "0"
    assert ET.fromstring(response.results[0].svg).tag.endswith("svg")


def test_garage_cdn_fallback_via_testcontainers():
    garage_cfg = REPO_ROOT / "deploy" / "cdn" / "garage.toml"
    if not garage_cfg.is_file():
        pytest.skip(f"Missing {garage_cfg} for Garage testcontainer")

    _require_docker()
    import boto3
    from botocore.config import Config
    from testcontainers.core.container import DockerContainer
    from testcontainers.core.wait_strategies import LogMessageWaitStrategy

    from infra.cdn.garage import GarageConfig, GarageImageReader

    container = (
        DockerContainer(os.getenv("GARAGE_TEST_IMAGE", GARAGE_IMAGE))
        .with_command("/garage server --single-node --default-bucket")
        .with_env("GARAGE_RPC_SECRET", GARAGE_RPC_SECRET)
        .with_env("GARAGE_ADMIN_TOKEN", GARAGE_ADMIN_TOKEN)
        .with_env("GARAGE_DEFAULT_ACCESS_KEY", GARAGE_ACCESS_KEY)
        .with_env("GARAGE_DEFAULT_SECRET_KEY", GARAGE_SECRET_KEY)
        .with_env("GARAGE_DEFAULT_BUCKET", GARAGE_BUCKET)
        .with_volume_mapping(str(garage_cfg), "/etc/garage.toml", mode="ro")
        .with_exposed_ports(3900)
        .waiting_for(
            LogMessageWaitStrategy("S3 API server listening").with_startup_timeout(60)
        )
    )
    with container:
        endpoint = (
            f"http://{container.get_container_host_ip()}:"
            f"{container.get_exposed_port(3900)}"
        )
        png_bytes = _make_synthetic_png()
        s3 = boto3.client(
            "s3",
            endpoint_url=endpoint,
            region_name=GARAGE_REGION,
            aws_access_key_id=GARAGE_ACCESS_KEY,
            aws_secret_access_key=GARAGE_SECRET_KEY,
            config=Config(
                signature_version="s3v4",
                s3={"addressing_style": "path"},
            ),
        )
        s3.put_object(
            Bucket=GARAGE_BUCKET,
            Key="boards/synthetic_board.png",
            Body=png_bytes,
        )

        reader: ImageReader = GarageImageReader(
            GarageConfig(
                endpoint=endpoint,
                bucket=GARAGE_BUCKET,
                region=GARAGE_REGION,
                access_key=GARAGE_ACCESS_KEY,
                secret_key=GARAGE_SECRET_KEY,
            )
        )
        server, _ = create_server(
            load_config({}),
            gateway=_StubGateway(),
            image_reader=reader,
        )
        port = server.add_insecure_port("127.0.0.1:0")
        server.start()
        try:
            with grpc.insecure_channel(f"127.0.0.1:{port}") as channel:
                stub = deepsketch_pb2_grpc.DeepSketchServiceStub(channel)
                response = stub.VectorizeBatch(
                    _pipeline_like_request(data=b"", board_id="synthetic_board"),
                    timeout=15.0,
                )
        finally:
            server.stop(grace=1).wait()

    assert response.request_id == "pipeline-req-1"
    assert len(response.results) == 1
    assert ET.fromstring(response.results[0].svg).tag.endswith("svg")
