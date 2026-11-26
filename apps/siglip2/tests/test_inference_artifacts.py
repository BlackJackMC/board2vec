import json
from pathlib import Path

import pytest
from PIL import Image
from scripts.inference_artifacts import load_sample, write_artifacts

from packages.domain.region_type import RegionType


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    images = tmp_path / "keyframes/video"
    regions = tmp_path / "aabb/video"
    images.mkdir(parents=True)
    regions.mkdir(parents=True)
    Image.new("RGB", (400, 160), "white").save(images / "frame.png")
    (regions / "frame.json").write_text(
        json.dumps(
            {
                "boxes": [
                    {"x": 10.5, "y": 25.0, "w": 100.0, "h": 30.0},
                    {"x": 200.0, "y": 80.0, "w": 90.0, "h": 40.0},
                ]
            }
        )
    )
    return tmp_path


def test_sample_aabb_is_loaded_in_original_order(dataset: Path) -> None:
    sample = load_sample(dataset, "video/frame")
    assert sample.board.id == "video_frame"
    assert sample.boxes[0].corners == ((10.5, 25.0), (110.5, 25.0), (110.5, 55.0), (10.5, 55.0))
    assert sample.boxes[1].corners[0] == (200.0, 80.0)


def test_artifacts_preserve_input_and_include_labels_scores_and_corners(dataset: Path) -> None:
    sample = load_sample(dataset, "video/frame")
    output = write_artifacts(
        sample,
        [RegionType.HANDWRITING, RegionType.SKETCH],
        [[1.0, 0.0], [0.2, 0.8]],
        dataset / "artifacts",
        model_id="test-model",
        device="cpu",
        model_load_seconds=1.0,
        inference_seconds=0.5,
    )
    report = json.loads((output / "predictions.json").read_text())
    assert (output / "input.png").read_bytes() == sample.board.data
    assert report["model_id"] == "test-model"
    assert [result["label"] for result in report["results"]] == ["HANDWRITING", "SKETCH"]
    assert report["results"][0]["scores"] == {"handwriting": 1.0, "sketch": 0.0}
    assert report["results"][0]["bounding_box"]["corners"][0] == {"x": 10.5, "y": 25.0}
    with Image.open(output / "predictions.png") as image:
        assert image.size == (400, 160)
        assert image.convert("RGB").getpixel((10, 40)) != (255, 255, 255)


@pytest.mark.parametrize("scores", [[[0.5, 0.5]], [[float("nan"), 0.0], [0.0, 1.0]]])
def test_invalid_predictions_do_not_write_success_artifacts(dataset: Path, scores) -> None:
    with pytest.raises(ValueError):
        write_artifacts(
            load_sample(dataset, "video/frame"),
            [RegionType.HANDWRITING, RegionType.SKETCH],
            scores,
            dataset / "artifacts",
            model_id="test-model",
            device="cpu",
            model_load_seconds=0.0,
            inference_seconds=0.0,
        )
    assert not (dataset / "artifacts").exists()


@pytest.mark.parametrize("sample", ["frame", "../frame", "video/../frame"])
def test_invalid_sample_name_is_rejected(dataset: Path, sample: str) -> None:
    with pytest.raises(ValueError):
        load_sample(dataset, sample)
