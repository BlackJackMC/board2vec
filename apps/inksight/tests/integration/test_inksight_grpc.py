from unittest.mock import Mock

import common_pb2
import grpc
import inksight_pb2
import inksight_pb2_grpc
import pytest

from apps.inksight.src.app.use_cases.vectorize_handwriting import (
    VectorizeHandwritingUseCase,
)
from apps.inksight.src.presentation.grpc.server import create_server

IMAGE_ID = "00000000-0000-0000-0000-000000000001"
REGION_A_ID = "00000000-0000-0000-0000-000000000002"
REGION_B_ID = "00000000-0000-0000-0000-000000000003"
SVG_A = '<svg xmlns="http://www.w3.org/2000/svg" id="a"/>'
SVG_B = '<svg xmlns="http://www.w3.org/2000/svg" id="b"/>'


@pytest.fixture
def grpc_client():
    store = Mock()
    store.read.return_value = b"fake image"

    vectorizer = Mock()
    vectorizer.vectorize.return_value = [SVG_A, SVG_B]

    use_case = VectorizeHandwritingUseCase(store, vectorizer)
    server, port = create_server(use_case, "127.0.0.1:0")
    server.start()

    try:
        with grpc.insecure_channel(f"127.0.0.1:{port}") as channel:
            yield inksight_pb2_grpc.InkSightServiceStub(channel), store, vectorizer
    finally:
        server.stop(0).wait()


def make_region(region_id: str, left: int):
    corners = [
        (left, 10),
        (left + 20, 10),
        (left + 20, 30),
        (left, 30),
    ]
    return inksight_pb2.HandwritingRegion(
        region_id=region_id,
        bounding_box=common_pb2.BoundingBox(
            corners=[common_pb2.Point(x=x, y=y) for x, y in corners],
        ),
    )

def test_vectorize_returns_svg_for_each_region(grpc_client):
    stub, store, _ = grpc_client
    request = inksight_pb2.VectorizeRequest(
        image_id=IMAGE_ID,
        regions=[
            make_region(REGION_A_ID, left=10),
            make_region(REGION_B_ID, left=50),
        ],
    )

    response = stub.Vectorize(request, timeout=5)

    assert [(item.region_id, item.svg) for item in response.results] == [
        (REGION_A_ID, SVG_A),
        (REGION_B_ID, SVG_B),
    ]
    store.read.assert_called_once_with(IMAGE_ID)


def test_vectorize_rejects_empty_batch(grpc_client):
    stub, store, vectorizer = grpc_client
    request = inksight_pb2.VectorizeRequest(image_id=IMAGE_ID)

    with pytest.raises(grpc.RpcError) as exc:
        stub.Vectorize(request, timeout=5)

    assert exc.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    store.read.assert_not_called()
    vectorizer.vectorize.assert_not_called()