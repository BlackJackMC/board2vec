from concurrent import futures
from pathlib import Path

import cv2
import grpc
import numpy as np
import pytest

import craft_pb2
import craft_pb2_grpc
from app.interfaces.image_retriever import ImageRetrieverGateway
from app.use_cases.detect_regions import DetectRegions
from infra.craft_model_adapter import CraftInferenceAdapter
from infra.grpc.craft_detection_servicer import CraftDetectionServicer
from packages.domain.entities import Board


class FixtureImageRetriever(ImageRetrieverGateway):
    def __init__(self, image_data: bytes) -> None:
        self._image_data = image_data

    def retrieve(self, image_id: str) -> Board:
        if image_id != "craft-grpc-real-test":
            raise ValueError("Unknown image_id.")

        return Board(
            id=image_id,
            data=self._image_data,
            extension=".png",
        )


def test_grpc_detect_runs_real_craft_inference() -> None:
    fixture_path = Path(__file__).resolve().parents[1] / "fixtures" / "craft_sample.png"
    image_data = fixture_path.read_bytes()

    image = cv2.imdecode(
        np.frombuffer(image_data, dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )
    assert image is not None

    height, width = image.shape[:2]

    retriever = FixtureImageRetriever(image_data)
    detector = CraftInferenceAdapter()
    use_case = DetectRegions(
        image_retriever=retriever,
        detector=detector,
    )
    servicer = CraftDetectionServicer(use_case=use_case)

    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=1),
    )
    craft_pb2_grpc.add_CraftDetectionServiceServicer_to_server(
        servicer,
        server,
    )

    port = server.add_insecure_port("127.0.0.1:0")
    assert port > 0

    server.start()
    channel = grpc.insecure_channel(f"127.0.0.1:{port}")

    try:
        grpc.channel_ready_future(channel).result(timeout=10)

        stub = craft_pb2_grpc.CraftDetectionServiceStub(channel)

        with pytest.raises(grpc.RpcError) as empty_id_error:
            stub.Detect(
                craft_pb2.DetectRequest(image_id=""),
                timeout=10,
            )

        assert empty_id_error.value.code() == grpc.StatusCode.INVALID_ARGUMENT

        with pytest.raises(grpc.RpcError) as unknown_id_error:
            stub.Detect(
                craft_pb2.DetectRequest(image_id="unknown-image"),
                timeout=10,
            )

        assert unknown_id_error.value.code() == grpc.StatusCode.INVALID_ARGUMENT

        response = stub.Detect(
            craft_pb2.DetectRequest(
                image_id="craft-grpc-real-test",
            ),
            timeout=60,
        )

        assert len(response.boxes) > 0, (
            "The real CRAFT model returned no text regions through gRPC."
        )

        for box in response.boxes:
            assert len(box.corners) == 4

            for point in box.corners:
                assert np.isfinite(point.x)
                assert np.isfinite(point.y)
                assert -2 <= point.x <= width + 2
                assert -2 <= point.y <= height + 2
    finally:
        channel.close()
        server.stop(grace=0).wait()
