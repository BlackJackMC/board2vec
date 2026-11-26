import json
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest
import torch

from packages.domain.entities import Board

from infra.model import DeepSketchModel, resolve_device

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
UDF_FULL = REPOSITORY_ROOT / "data" / "models" / "deepsketch" / "udf_full.pth"
NDC_FULL = REPOSITORY_ROOT / "data" / "models" / "deepsketch" / "ndc_full.pth"
SAMPLE_IMAGE = REPOSITORY_ROOT / "tests" / "shared" / "data" / "06480.png"
SAMPLE_REGION_9 = (
    REPOSITORY_ROOT / "tests" / "shared" / "data" / "06480" / "region_0009.json"
)
SAMPLE_REGION_10 = (
    REPOSITORY_ROOT / "tests" / "shared" / "data" / "06480" / "region_0010.json"
)


def _crop_to_corners(crop: list[float]) -> list[tuple[float, float]]:
    x, y, w, h = crop
    return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]


def test_missing_udf_weights_raises_file_not_found(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="UDF weights not found"):
        DeepSketchModel(
            udf_weights=tmp_path / "missing_udf.pth",
            ndc_weights=NDC_FULL,
            device="cpu",
            max_size=512,
        )


def test_missing_ndc_weights_raises_file_not_found(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="NDC weights not found"):
        DeepSketchModel(
            udf_weights=UDF_FULL,
            ndc_weights=tmp_path / "missing_ndc.pth",
            device="cpu",
            max_size=512,
        )


def test_cuda_unavailable_fails_fast_without_cpu_fallback(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="CUDA is not available"):
        resolve_device("cuda:0")


def test_cuda_invalid_index_fails_fast(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)

    with pytest.raises(RuntimeError, match="out of range"):
        resolve_device("cuda:3")


def test_full_model_inference_refine_options_and_repeated_predict():
    if not UDF_FULL.is_file() or not NDC_FULL.is_file():
        pytest.skip("Full DeepSketch weights not present in data/models/deepsketch")
    if not SAMPLE_IMAGE.is_file() or not SAMPLE_REGION_9.is_file():
        pytest.skip("Sample board data not present in tests/shared/data")

    target_device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = DeepSketchModel(
        udf_weights=UDF_FULL,
        ndc_weights=NDC_FULL,
        device=target_device,
        max_size=512,
    )

    assert not model.udf_model.training
    assert not model.ndc_model.training
    assert next(model.udf_model.parameters()).device == model.device
    assert next(model.ndc_model.parameters()).device == model.device
    assert model.ndc_model.device == model.device

    board = Board(
        id="06480",
        data=SAMPLE_IMAGE.read_bytes(),
        extension=".png",
    )
    crop_9 = json.loads(SAMPLE_REGION_9.read_text(encoding="utf-8"))["crop"]
    crop_10 = json.loads(SAMPLE_REGION_10.read_text(encoding="utf-8"))["crop"]
    regions = [_crop_to_corners(crop_9), _crop_to_corners(crop_10)]

    svgs_refined = model.predict(
        board=board, regions=regions, refine=True, rdp=False
    )
    svgs_raw = model.predict(
        board=board, regions=regions, refine=False, rdp=False
    )
    svgs_rdp = model.predict(
        board=board, regions=regions, refine=True, rdp=True
    )

    assert len(svgs_refined) == 2
    assert len(svgs_raw) == 2
    assert len(svgs_rdp) == 2

    for svg in (*svgs_refined, *svgs_raw, *svgs_rdp):
        root = ET.fromstring(svg)
        assert root.tag.endswith("svg")
        assert root.attrib["viewBox"] == "0 0 1280 720"
        assert len(list(root)) > 0

    for refined_svg, rdp_svg in zip(svgs_refined, svgs_rdp, strict=True):
        refined_paths = len(list(ET.fromstring(refined_svg)))
        rdp_paths = len(list(ET.fromstring(rdp_svg)))
        assert rdp_paths < refined_paths
        assert len(rdp_svg) < len(refined_svg)
