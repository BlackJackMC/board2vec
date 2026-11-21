import io
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from PIL import Image

from infra.inksight import InkSightModel
from infra.inksight import runtime
from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board
from tests.shared.mocks.svg_input import get_mock_svg_input


def sample_board():
    image = Image.new("RGB", (400, 200), "white")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return Board(id="sample", data=buffer.getvalue(), extension=".png")


def test_empty_input_does_not_start_model(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("Subprocess should not start")

    monkeypatch.setattr(subprocess, "run", fail)
    model = InkSightModel(python=sys.executable)
    assert model.predict(sample_board(), []) == []


def test_adapter_returns_one_svg_per_box(monkeypatch):
    boxes = [
        BoundingBox.from_xyxy(10, 20, 60, 40),
        BoundingBox.from_xyxy(70, 20, 120, 40),
    ]
    output = ["<svg/>", "<svg/>"]

    def fake_run(command, input, **kwargs):
        request = json.loads(input)
        assert len(request["boxes"]) == 2
        assert request["model_path"] == "Derendering/InkSight-Small-p"
        return subprocess.CompletedProcess(command, 0, json.dumps({"svgs": output}), "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    model = InkSightModel(python=sys.executable)
    assert model.predict(sample_board(), boxes) == output


def test_adapter_rejects_wrong_result_count(monkeypatch):
    def fake_run(command, input, **kwargs):
        return subprocess.CompletedProcess(command, 0, '{"svgs": []}', "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    model = InkSightModel(python=sys.executable)
    boxes = [BoundingBox.from_xyxy(10, 20, 60, 40)]
    with pytest.raises(RuntimeError, match="number"):
        model.predict(sample_board(), boxes)


def test_ink_token_decoder():
    text = "<ink_token_450><ink_token_10><ink_token_245>"
    text += "<ink_token_20><ink_token_255>"
    assert runtime.decode_ink(text) == [[(10, 20), (20, 30)]]


def test_svg_coordinates_use_full_board():
    image = np.zeros((200, 400, 3), dtype=np.uint8)
    corners = [[100, 50], [300, 50], [300, 150], [100, 150]]
    _, geometry = runtime.prepare_region(image, corners)
    svg = runtime.render_svg([[(112, 112), (123, 112)]], geometry, (400, 200))

    root = ET.fromstring(svg)
    assert root.attrib["viewBox"] == "0 0 400 200"
    path = list(root)[0]
    assert path.tag.endswith("path")
    numbers = path.attrib["d"].split()
    assert float(numbers[1]) == pytest.approx(200, abs=1)
    assert float(numbers[2]) == pytest.approx(100, abs=1)


def test_svg_empty_strokes_is_valid():
    image = np.zeros((200, 400, 3), dtype=np.uint8)
    corners = [[100, 50], [300, 50], [300, 150], [100, 150]]
    _, geometry = runtime.prepare_region(image, corners)
    svg = runtime.render_svg([], geometry, (400, 200))
    assert len(list(ET.fromstring(svg))) == 0


def test_decoder_skips_incomplete_coordinate_pair():
    text = "<ink_token_10><ink_token_450><ink_token_20><ink_token_245>"
    assert runtime.decode_ink(text) == [[(20, 20)]]


def test_decoder_rejects_invalid_token():
    with pytest.raises(ValueError, match="Invalid"):
        runtime.decode_ink("<ink_token_451>")


def test_rotated_box_maps_center_back_to_board():
    image = np.zeros((200, 400, 3), dtype=np.uint8)
    corners = [[100, 80], [180, 60], [200, 140], [120, 160]]
    _, geometry = runtime.prepare_region(image, corners)
    svg = runtime.render_svg([[(112, 112), (113, 112)]], geometry, (400, 200))
    path = list(ET.fromstring(svg))[0]
    coordinates = path.attrib["d"].split()
    assert float(coordinates[1]) == pytest.approx(150, abs=1)
    assert float(coordinates[2]) == pytest.approx(110, abs=1)


def test_runtime_empty_boxes_does_not_load_model(monkeypatch, tmp_path):
    image = tmp_path / "board.png"
    Image.new("RGB", (40, 20), "white").save(image)

    def fail(*args, **kwargs):
        raise AssertionError("Model should not load")

    monkeypatch.setattr(runtime, "load_model", fail)
    result = runtime.infer({
        "image": str(image),
        "boxes": [],
        "model_path": "unused",
    })
    assert result == {"svgs": []}


def test_adapter_propagates_subprocess_failure(monkeypatch):
    def fake_run(command, input, **kwargs):
        return subprocess.CompletedProcess(command, 1, "", "model failed")

    monkeypatch.setattr(subprocess, "run", fake_run)
    model = InkSightModel(python=sys.executable)
    boxes = [BoundingBox.from_xyxy(10, 20, 60, 40)]
    with pytest.raises(RuntimeError, match="model failed"):
        model.predict(sample_board(), boxes)


def test_preprocess_black_padding_matches_reference():
    image = np.full((50, 200, 3), 255, dtype=np.uint8)
    padded, geometry = runtime.prepare_region(
        image,
        [[0, 0], [199, 0], [199, 49], [0, 49]],
    )
    assert padded.shape == (224, 224, 3)
    assert np.all(padded[0] == 0)
    assert np.all(padded[112] > 200)
    assert geometry[2] > 0


def test_infer_loads_model_once_for_many_boxes(monkeypatch, tmp_path):
    image_path = tmp_path / "board.png"
    Image.new("RGB", (400, 200), "white").save(image_path)
    count = 0

    def fake_load(path):
        nonlocal count
        count += 1
        return object(), object()

    monkeypatch.setattr(runtime, "load_model", fake_load)
    monkeypatch.setattr(
        runtime, "predict_ink", lambda image, tf, model: [[(112, 112)]],
    )
    result = runtime.infer({
        "image": str(image_path),
        "model_path": "mock",
        "boxes": [
            [[10, 20], [60, 20], [60, 60], [10, 60]],
            [[100, 50], [200, 50], [200, 100], [100, 100]],
        ],
    })
    assert count == 1
    assert len(result["svgs"]) == 2
    assert all(ET.fromstring(svg).attrib["viewBox"] == "0 0 400 200"
               for svg in result["svgs"])


def test_render_svg_matches_reference_stroke_width():
    image = np.zeros((200, 400, 3), dtype=np.uint8)
    _, geometry = runtime.prepare_region(
        image, [[10, 20], [100, 20], [100, 70], [10, 70]]
    )
    svg = runtime.render_svg([[(10, 10), (30, 20)]], geometry, (400, 200))
    path = list(ET.fromstring(svg))[0]
    assert path.attrib["stroke-width"] == "1.5"


@pytest.fixture
def mock_svg_input():
    return get_mock_svg_input(video_id="vid_0001", frame_id="06480")


@pytest.fixture
def real_model():
    model_path = os.environ.get("INKSIGHT_MODEL_PATH")
    if not model_path:
        pytest.skip("Set INKSIGHT_MODEL_PATH to run real InkSight inference")
    return InkSightModel(python=sys.executable, model_path=model_path)


def test_inksight_predict_returns_real_svgs(real_model, mock_svg_input):
    board, boxes = mock_svg_input
    svgs = real_model.predict(board, boxes)

    assert len(svgs) == len(boxes)
    assert len(svgs) > 0

    artifacts = Path(__file__).resolve().parents[2] / "artifacts"
    output_dir = artifacts / f"inksight_{board.id}"
    output_dir.mkdir(parents=True, exist_ok=True)

    combined = None
    stroke_count = 0
    for index, svg in enumerate(svgs):
        root = ET.fromstring(svg)
        assert root.tag == "{http://www.w3.org/2000/svg}svg"
        output_path = output_dir / f"region_{index:04d}.svg"
        output_path.write_text(svg, encoding="utf-8")

        if combined is None:
            combined = ET.Element(root.tag, root.attrib)
        for stroke in root:
            combined.append(stroke)
            stroke_count += 1

    output_path = output_dir / "combined.svg"
    ET.ElementTree(combined).write(output_path, encoding="utf-8", xml_declaration=True)
    assert stroke_count > 0, "No strokes produced for the handwriting sample"
    print("SVG regions:", len(svgs))
    print("Strokes:", stroke_count)
    print("Output:", output_path)
