from collections.abc import Iterator
import io
import json
import os
from pathlib import Path

import docker
from docker.errors import DockerException
from dotenv import load_dotenv
import grpc
from PIL import Image, ImageDraw
import pytest
from testcontainers.core.container import DockerContainer
from testcontainers.core.wait_strategies import LogMessageWaitStrategy

from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board

load_dotenv()

TESTS_DIR = Path(__file__).resolve().parent.parent
SHARED_DATA_DIR = TESTS_DIR / "shared" / "data"
REPO_ROOT = Path(__file__).resolve().parents[4]
GARAGE_CONFIG_PATH = REPO_ROOT / "deploy" / "cdn" / "garage.toml"

DEFAULT_RABBITMQ_IMAGE = "rabbitmq:4-management"
RABBITMQ_USER = "board2vec_user"
RABBITMQ_PASS = "board2vec_password"

DEFAULT_GARAGE_IMAGE = "dxflrs/garage:v2.5.0"
GARAGE_RPC_SECRET = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
GARAGE_ADMIN_TOKEN = "board2vec_admin_token"
GARAGE_ACCESS_KEY = "GK0123456789abcdef01234567"
GARAGE_SECRET_KEY = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
GARAGE_BUCKET = "board2vec"
GARAGE_REGION = "garage"


def require_docker() -> None:
    try:
        client = docker.from_env()
        client.ping()
        client.close()
    except DockerException as error:
        pytest.skip(f"Docker is not available for testcontainers: {error}")


def wait_for_grpc_ready(target: str, *, timeout: float = 30.0) -> None:
    channel = grpc.insecure_channel(target)
    try:
        grpc.channel_ready_future(channel).result(timeout=timeout)
    finally:
        channel.close()


def resolve_grpc_service(
    *,
    service_name: str,
    image_env_var: str,
    url_env_var: str,
    default_url: str,
    container_port: int,
    startup_timeout: float = 60.0,
) -> Iterator[str]:
    """Yield a gRPC target from a testcontainer image (if configured) or a live URL."""
    image = os.getenv(image_env_var)
    if image:
        require_docker()
        container = DockerContainer(image).with_exposed_ports(container_port)
        with container:
            host = container.get_container_host_ip()
            port = container.get_exposed_port(container_port)
            target = f"{host}:{port}"
            try:
                wait_for_grpc_ready(target, timeout=startup_timeout)
            except grpc.FutureTimeoutError:
                pytest.fail(
                    f"{service_name} container ({image}) did not become ready on {target} "
                    f"within {startup_timeout}s"
                )
            yield target
        return

    target = os.getenv(url_env_var, default_url)
    try:
        wait_for_grpc_ready(target, timeout=2.0)
    except grpc.FutureTimeoutError:
        pytest.skip(
            f"{service_name} gRPC service is not reachable at {target} and "
            f"{image_env_var} is not set. Set {image_env_var}=<docker-image> for "
            f"testcontainers CI runs or start the service at {url_env_var}."
        )
    yield target


@pytest.fixture(scope="session")
def rabbitmq_url() -> Iterator[str]:
    require_docker()
    image = os.getenv("RABBITMQ_TEST_IMAGE", DEFAULT_RABBITMQ_IMAGE)
    container = (
        DockerContainer(image)
        .with_env("RABBITMQ_DEFAULT_USER", RABBITMQ_USER)
        .with_env("RABBITMQ_DEFAULT_PASS", RABBITMQ_PASS)
        .with_exposed_ports(5672)
        .waiting_for(LogMessageWaitStrategy("Server startup complete").with_startup_timeout(60))
    )
    with container:
        host = container.get_container_host_ip()
        port = container.get_exposed_port(5672)
        yield f"amqp://{RABBITMQ_USER}:{RABBITMQ_PASS}@{host}:{port}/"


@pytest.fixture(scope="session")
def garage_cdn_config() -> Iterator[dict[str, str]]:
    require_docker()
    if not GARAGE_CONFIG_PATH.is_file():
        pytest.skip(f"Missing Garage config file at {GARAGE_CONFIG_PATH}")

    image = os.getenv("GARAGE_TEST_IMAGE", DEFAULT_GARAGE_IMAGE)
    container = (
        DockerContainer(image)
        .with_command("/garage server --single-node --default-bucket")
        .with_env("GARAGE_RPC_SECRET", GARAGE_RPC_SECRET)
        .with_env("GARAGE_ADMIN_TOKEN", GARAGE_ADMIN_TOKEN)
        .with_env("GARAGE_DEFAULT_ACCESS_KEY", GARAGE_ACCESS_KEY)
        .with_env("GARAGE_DEFAULT_SECRET_KEY", GARAGE_SECRET_KEY)
        .with_env("GARAGE_DEFAULT_BUCKET", GARAGE_BUCKET)
        .with_volume_mapping(str(GARAGE_CONFIG_PATH), "/etc/garage.toml", mode="ro")
        .with_exposed_ports(3900)
        .waiting_for(LogMessageWaitStrategy("S3 API server listening").with_startup_timeout(60))
    )
    with container:
        host = container.get_container_host_ip()
        port = container.get_exposed_port(3900)
        yield {
            "endpoint": f"http://{host}:{port}",
            "bucket": GARAGE_BUCKET,
            "region": GARAGE_REGION,
            "access_key": GARAGE_ACCESS_KEY,
            "secret_key": GARAGE_SECRET_KEY,
        }


def load_sample_board_and_aabb(
    video_id: str = "vid_0001",
    frame_id: str = "06480",
) -> tuple[Board, list[BoundingBox]]:
    keyframe_path = SHARED_DATA_DIR / "keyframes" / video_id / f"{frame_id}.png"
    aabb_path = SHARED_DATA_DIR / "aabb" / video_id / f"{frame_id}.json"

    if keyframe_path.is_file() and aabb_path.is_file():
        board = Board(
            id=f"{video_id}_{frame_id}",
            data=keyframe_path.read_bytes(),
            extension=keyframe_path.suffix,
        )
        aabb_data = json.loads(aabb_path.read_text(encoding="utf-8"))
        boxes = [
            BoundingBox.from_xyxy(
                x_min=box["x"],
                y_min=box["y"],
                x_max=box["x"] + box["w"],
                y_max=box["y"] + box["h"],
            )
            for box in aabb_data["boxes"]
        ]
        return board, boxes

    return make_synthetic_board_and_boxes()


def make_synthetic_board_and_boxes() -> tuple[Board, list[BoundingBox]]:
    image = Image.new("RGB", (256, 192), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((40, 40, 120, 120), outline="black", width=3)
    draw.ellipse((150, 50, 210, 110), outline="black", width=3)
    draw.line([(120, 80), (150, 80)], fill="black", width=3)

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    board = Board(id="synthetic_board", data=buffer.getvalue(), extension=".png")
    boxes = [BoundingBox.from_xyxy(20, 20, 235, 155)]
    return board, boxes
