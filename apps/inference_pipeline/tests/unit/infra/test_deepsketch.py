import io
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from PIL import Image, ImageDraw

from infra.deepsketch import DeepSketchModel
from infra.deepsketch import runtime
from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board

ROOT_DIR = Path(__file__).resolve().parents[3]
ARTIFACTS_DIR = ROOT_DIR / "tests" / "artifacts"


@pytest.fixture
def mock_input():
    image = Image.new("RGB", (256, 192), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((45, 40, 125, 120), outline="black", width=3)
    draw.ellipse((155, 60, 215, 120), outline="black", width=3)
    draw.line([(125, 80), (155, 80)], fill="black", width=3)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    board = Board("sketch_shapes", buffer.getvalue(), ".png")
    boxes = [BoundingBox.from_xyxy(20, 20, 235, 155)]
    return board, boxes


def test_empty_regions_do_not_start_model(tmp_path, monkeypatch):
    weights = tmp_path / "weights.pth"
    weights.touch()
    model = DeepSketchModel(sys.executable, weights, weights)
    def fail(*args, **kwargs):
        raise AssertionError("Empty input must not start inference")
    monkeypatch.setattr("infra.deepsketch.subprocess.run", fail)
    assert model.predict(Board("empty", b"", ".png"), []) == []


def test_rotated_region_maps_back_to_board():
    image = np.full((200, 400, 3), 255, dtype=np.uint8)
    corners = [[100, 80], [180, 60], [200, 140], [120, 160]]
    tensor, inverse, size = runtime.prepare_region(image, corners, 512)
    width, height = size
    center = [(width - 1) / 2, (height - 1) / 2]
    line = [[center, [center[0] + 1, center[1]]]]
    svg = runtime.render_svg(line, inverse, size, (400, 200))
    root = ET.fromstring(svg)
    coords = root[0].attrib["d"].split()
    assert float(coords[1]) == pytest.approx(150, abs=0.01)
    assert float(coords[2]) == pytest.approx(110, abs=0.01)
    assert tensor.shape[-1] % 8 == 0
    assert tensor.shape[-2] % 8 == 0
    assert root.attrib["viewBox"] == "0 0 400 200"


def test_empty_lines_produce_valid_svg():
    svg = runtime.render_svg([], np.eye(3), (20, 20), (100, 80))
    root = ET.fromstring(svg)
    assert len(root) == 0
    assert root.attrib["viewBox"] == "0 0 100 80"


def test_real_deepsketch_returns_svg(mock_input):
    python = os.environ.get("DEEPSKETCH_PYTHON")
    if not python:
        pytest.skip("Set DEEPSKETCH_PYTHON to run real model inference")
    model = DeepSketchModel(
        python=python,
        udf_weights=ROOT_DIR / "data/models/deepsketch/udf_light.pth",
        ndc_weights=ROOT_DIR / "data/models/deepsketch/ndc_light.pth",
        device="cpu",
    )
    board, boxes = mock_input
    svgs = model.predict(board, boxes)
    assert len(svgs) == len(boxes)
    root = ET.fromstring(svgs[0])
    assert root.attrib["viewBox"] == "0 0 256 192"
    assert len(root) > 0
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = ARTIFACTS_DIR / f"deepsketch_{board.id}.svg"
    output_path.write_text(svgs[0], encoding="utf-8")
    (ARTIFACTS_DIR / f"deepsketch_{board.id}_input.png").write_bytes(board.data)
    print("Paths:", len(root))
    print("Output:", output_path)
