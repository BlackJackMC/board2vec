"""Test container helper commands over localhost without requiring Docker."""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import grpc
import pytest
from app.interfaces.scored_region_classifier import ScoredRegionClassifier
from app.use_cases.classify_regions import ClassifyRegionsUseCase
from domain.classification import ClassScores, Prediction
from grpc_health.v1 import health, health_pb2, health_pb2_grpc
from infra.grpc.config import ServerConfig
from infra.grpc.server import SERVICE_NAME, SigLIP2Server
from PIL import Image

from packages.domain.region_type import RegionType

SERVICE_DIR = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.integration


@pytest.mark.parametrize(
    "status, expected_code",
    [
        (health_pb2.HealthCheckResponse.SERVING, 0),
        (health_pb2.HealthCheckResponse.NOT_SERVING, 1),
        (None, 1),
    ],
)
def test_healthcheck_command_uses_named_service_status(status, expected_code, tmp_path) -> None:
    with ThreadPoolExecutor(max_workers=1) as executor:
        server = grpc.server(executor)
        service = health.HealthServicer()
        if status is not None:
            service.set(SERVICE_NAME, status)
        health_pb2_grpc.add_HealthServicer_to_server(service, server)
        port = server.add_insecure_port("127.0.0.1:0")
        server.start()
        environment = os.environ.copy()
        environment.pop("PYTHONPATH", None)
        environment["SIGLIP2_PORT"] = str(port)
        try:
            result = subprocess.run(
                [sys.executable, str(SERVICE_DIR / "scripts/healthcheck.py")],
                cwd=tmp_path,
                env=environment,
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            assert result.returncode == expected_code, result.stderr
        finally:
            server.stop(0).wait()


def test_external_smoke_client_checks_response_and_writes_artifacts(tmp_path) -> None:
    dataset = tmp_path / "dataset"
    frames = dataset / "keyframes/video"
    boxes = dataset / "aabb/video"
    frames.mkdir(parents=True)
    boxes.mkdir(parents=True)
    Image.new("RGB", (20, 20), "white").save(frames / "frame.png")
    (boxes / "frame.json").write_text(
        json.dumps(
            {
                "boxes": [
                    {"x": 0, "y": 0, "w": 10, "h": 10},
                    {"x": 10, "y": 10, "w": 10, "h": 10},
                ]
            }
        )
    )
    classifier = Mock(spec=ScoredRegionClassifier)
    classifier.predict.return_value = [
        Prediction(RegionType.HANDWRITING, ClassScores(1.0, 0.0)),
        Prediction(RegionType.SKETCH, ClassScores(0.0, 1.0)),
    ]
    server = SigLIP2Server(
        ClassifyRegionsUseCase(classifier), ServerConfig(port=0, shutdown_grace_seconds=0)
    )
    server.start()
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    output = tmp_path / "artifacts"
    try:
        result = subprocess.run(
            [
                sys.executable,
                str(SERVICE_DIR / "scripts/smoke_test.py"),
                "--target",
                f"127.0.0.1:{server.port}",
                "--dataset-root",
                str(dataset),
                "--sample",
                "video/frame",
                "--output-dir",
                str(output),
            ],
            cwd=tmp_path,
            env=environment,
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
    finally:
        server.stop()
    assert "PASS: health, 2 regions and INVALID_ARGUMENT" in result.stdout
    report = json.loads((output / "video/frame/response.json").read_text())
    assert [item["region_id"] for item in report["results"]] == ["0", "1"]
    assert report["results"][0]["label"] == "REGION_TYPE_HANDWRITING"
    assert report["results"][0]["scores"]["sketch"] == 0.0
    assert (output / "video/frame/response.pb").is_file()
    classifier.predict.assert_called_once()
