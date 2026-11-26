"""Exercise the service through an actual localhost gRPC connection."""

import io
import json
import math
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock

import grpc
import pytest
import siglip2_pb2
import siglip2_pb2_grpc
from app.interfaces.scored_region_classifier import ScoredRegionClassifier
from app.use_cases.classify_regions import ClassifyRegionsUseCase
from domain.classification import ClassScores, Prediction
from grpc_health.v1 import health_pb2, health_pb2_grpc
from infra.grpc.config import ServerConfig
from infra.grpc.server import SERVICE_NAME, SigLIP2Server
from PIL import Image
from scripts.inference_artifacts import load_sample, write_artifacts

from packages.domain.region_type import RegionType

pytestmark = pytest.mark.integration
SERVICE_DIR = Path(__file__).resolve().parents[1]
SCORE_ABS_TOLERANCE = 1e-6
SCORE_REL_TOLERANCE = 1e-5


@contextmanager
def connect(server: SigLIP2Server) -> Iterator[grpc.Channel]:
    server.start()
    channel = grpc.insecure_channel(
        f"127.0.0.1:{server.port}",
        options=[("grpc.max_send_message_length", 16777216)],
    )
    try:
        grpc.channel_ready_future(channel).result(timeout=10)
        health = health_pb2_grpc.HealthStub(channel).Check(
            health_pb2.HealthCheckRequest(service=SERVICE_NAME), timeout=5
        )
        assert health.status == health_pb2.HealthCheckResponse.SERVING
        yield channel
    finally:
        channel.close()
        server.stop()


def make_request(data: bytes, boxes, board_id: str = "integration-board"):
    request = siglip2_pb2.ClassifyRegionsRequest()
    request.board.id = board_id
    request.board.data = data
    request.board.extension = ".png"
    for index, corners in enumerate(boxes):
        region = request.regions.add(region_id=str(index))
        for x, y in corners:
            region.bounding_box.corners.add(x=x, y=y)
    return request


@pytest.fixture
def connection() -> Iterator[tuple[grpc.Channel, Mock]]:
    classifier = Mock(spec=ScoredRegionClassifier)
    classifier.predict.return_value = [
        Prediction(RegionType.HANDWRITING, ClassScores(0.9, 0.1)),
        Prediction(RegionType.SKETCH, ClassScores(0.2, 0.8)),
    ]
    server = SigLIP2Server(
        ClassifyRegionsUseCase(classifier), ServerConfig(port=0, shutdown_grace_seconds=0)
    )
    with connect(server) as channel:
        yield channel, classifier


def test_classify_regions_over_grpc(connection) -> None:
    channel, classifier = connection
    buffer = io.BytesIO()
    Image.new("RGB", (100, 80), "white").save(buffer, format="PNG")
    boxes = [((1, 1), (30, 1), (30, 25), (1, 25)), ((40, 30), (90, 30), (90, 70), (40, 70))]
    request = make_request(buffer.getvalue(), boxes)
    response = siglip2_pb2_grpc.SigLIP2ServiceStub(channel).ClassifyRegions(request, timeout=10)

    assert [item.region_id for item in response.results] == ["0", "1"]
    assert [item.label for item in response.results] == [0, 1]
    for item, expected in zip(response.results, [(0.9, 0.1), (0.2, 0.8)], strict=True):
        assert item.HasField("region_id") and item.HasField("label")
        assert item.HasField("scores")
        assert item.scores.HasField("handwriting") and item.scores.HasField("sketch")
        assert (item.scores.handwriting, item.scores.sketch) == pytest.approx(expected)
    board, mapped_boxes = classifier.predict.call_args.args
    assert board.id == request.board.id
    assert board.data == request.board.data
    assert [tuple(box.corners) for box in mapped_boxes] == boxes
    classifier.predict.assert_called_once()


def test_missing_board_returns_invalid_argument(connection) -> None:
    channel, classifier = connection
    with pytest.raises(grpc.RpcError) as error:
        siglip2_pb2_grpc.SigLIP2ServiceStub(channel).ClassifyRegions(
            siglip2_pb2.ClassifyRegionsRequest(), timeout=10
        )
    assert error.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    classifier.predict.assert_not_called()


@pytest.mark.real_model
@pytest.mark.skipif(
    os.environ.get("SIGLIP2_RUN_REAL_MODEL") != "1",
    reason="Set SIGLIP2_RUN_REAL_MODEL=1 and SIGLIP2_DATASET_ROOT for real gRPC inference.",
)
def test_real_model_direct_matches_rpc_and_exports_artifacts() -> None:
    dataset = os.environ.get("SIGLIP2_DATASET_ROOT")
    if not dataset:
        pytest.fail("SIGLIP2_DATASET_ROOT must point to keyframes/ and aabb/.")
    sample = load_sample(Path(dataset), os.environ.get("SIGLIP2_SAMPLE", "vid_0001/06480"))

    from infra.scored_classifier import ScoredClassifierAdapter
    from infra.SigLIP2 import SigLIP2

    started = time.perf_counter()
    model = SigLIP2()
    loaded = time.perf_counter()
    direct_labels, direct_scores = model.predict(sample.board, sample.boxes, return_probs=True)
    direct_seconds = time.perf_counter() - loaded
    server = SigLIP2Server(
        ClassifyRegionsUseCase(ScoredClassifierAdapter(model)),
        ServerConfig(port=0, shutdown_grace_seconds=0),
    )
    request = make_request(
        sample.board.data, [box.corners for box in sample.boxes], sample.board.id
    )
    with connect(server) as channel:
        rpc_started = time.perf_counter()
        response = siglip2_pb2_grpc.SigLIP2ServiceStub(channel).ClassifyRegions(
            request, timeout=120
        )
        elapsed = time.perf_counter() - rpc_started

    assert len(response.results) == len(sample.boxes)
    assert [item.region_id for item in response.results] == [
        str(i) for i in range(len(sample.boxes))
    ]
    assert len(direct_labels) == len(direct_scores) == len(sample.boxes)
    comparisons = []
    for index, (item, label, pair) in enumerate(
        zip(response.results, direct_labels, direct_scores, strict=True)
    ):
        assert item.HasField("region_id") and item.HasField("label")
        assert item.HasField("scores")
        assert item.scores.HasField("handwriting") and item.scores.HasField("sketch")
        rpc_pair = (item.scores.handwriting, item.scores.sketch)
        assert len(pair) == 2
        assert all(math.isfinite(value) for value in (*pair, *rpc_pair))
        assert RegionType(item.label) is label, f"Label mismatch at region {index}"
        assert rpc_pair == pytest.approx(pair, rel=SCORE_REL_TOLERANCE, abs=SCORE_ABS_TOLERANCE), (
            f"Score mismatch at region {index}"
        )
        comparisons.append(
            {
                "region_id": item.region_id,
                "direct_label": label.name,
                "rpc_label": RegionType(item.label).name,
                "direct_scores": {"handwriting": pair[0], "sketch": pair[1]},
                "rpc_scores": {"handwriting": rpc_pair[0], "sketch": rpc_pair[1]},
                "max_absolute_score_difference": max(
                    abs(direct - rpc) for direct, rpc in zip(pair, rpc_pair, strict=True)
                ),
            }
        )
    output_root = Path(
        os.environ.get("SIGLIP2_ARTIFACTS_DIR", str(SERVICE_DIR / "tests/artifacts"))
    )
    output = write_artifacts(
        sample,
        [RegionType(item.label) for item in response.results],
        [(item.scores.handwriting, item.scores.sketch) for item in response.results],
        output_root / "grpc",
        model_id=model.model_id,
        device=model.device,
        model_load_seconds=loaded - started,
        inference_seconds=elapsed,
    )
    (output / "response.pb").write_bytes(response.SerializeToString())
    comparison = {
        "matched": True,
        "model_id": model.model_id,
        "device": model.device,
        "absolute_tolerance": SCORE_ABS_TOLERANCE,
        "relative_tolerance": SCORE_REL_TOLERANCE,
        "direct_inference_seconds": direct_seconds,
        "rpc_seconds": elapsed,
        "region_count": len(comparisons),
        "max_absolute_score_difference": max(
            row["max_absolute_score_difference"] for row in comparisons
        ),
        "results": comparisons,
    }
    (output / "comparison.json").write_text(
        json.dumps(comparison, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"gRPC artifacts: {output} (inference_seconds includes full RPC)")
    print(f"Direct/RPC matched for {len(comparisons)} regions")
