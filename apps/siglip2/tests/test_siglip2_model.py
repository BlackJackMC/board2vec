import importlib
import io
import json
from unittest.mock import Mock

import pytest
from app.errors import ClassificationInputError
from PIL import Image

from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board
from packages.domain.region_type import RegionType


@pytest.fixture
def model(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    model_class = importlib.import_module("infra.SigLIP2").SigLIP2
    (tmp_path / "preprocessor_config.json").write_text(json.dumps({
        "image_processor_type": "Siglip2ImageProcessor",
        "patch_size": 2,
        "max_num_patches": 4,
    }))
    config = transformers.Siglip2Config(
        text_config={
            "vocab_size": 100, "hidden_size": 16, "intermediate_size": 32,
            "num_hidden_layers": 1, "num_attention_heads": 2,
            "max_position_embeddings": 64, "bos_token_id": None, "eos_token_id": None,
        },
        vision_config={
            "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1,
            "num_attention_heads": 2, "patch_size": 2, "num_patches": 4,
        },
    )
    # Exercise the real inference method with a tiny random model, without downloading weights.
    instance = model_class.__new__(model_class)
    instance.device = "cpu"
    instance.processor = transformers.AutoImageProcessor.from_pretrained(
        tmp_path, local_files_only=True
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        instance.model = transformers.Siglip2Model(config).eval()
    instance.prompts_embeddings = torch.eye(16)[:2]
    return instance


def make_board(color: str = "white") -> Board:
    buffer = io.BytesIO()
    Image.new("RGB", (20, 20), color).save(buffer, format="PNG")
    return Board(None, buffer.getvalue(), "png")


def test_model_passes_all_processor_fields_and_preserves_score_algorithm(model, monkeypatch) -> None:
    torch = importlib.import_module("torch")
    board = make_board()
    boxes = [BoundingBox.from_xyxy(0, 0, 10, 10), BoundingBox.from_xyxy(10, 10, 20, 20)]
    original_get_features = model.model.get_image_features
    get_features = Mock(wraps=original_get_features)
    monkeypatch.setattr(model.model, "get_image_features", get_features)

    labels, scores = model.predict(board, boxes, return_probs=True)

    fields = get_features.call_args.kwargs
    assert set(fields) == {"pixel_values", "pixel_attention_mask", "spatial_shapes", "return_dict"}
    assert fields["return_dict"] is True
    assert all(fields[key].device.type == model.device for key in (
        "pixel_values", "pixel_attention_mask", "spatial_shapes"
    ))
    inputs = model.processor(images=[Image.new("RGB", (10, 10), "white")] * 2, return_tensors="pt")
    with torch.no_grad():
        raw = original_get_features(**inputs).pooler_output
        embeddings = raw / raw.norm(p=2, dim=-1, keepdim=True)
        logits = (embeddings @ model.prompts_embeddings.T) * model.model.logit_scale.exp()
        expected = torch.softmax(logits + model.model.logit_bias, dim=-1)
    torch.testing.assert_close(torch.tensor(scores), expected)
    assert labels == [RegionType(index) for index in expected.argmax(dim=-1).tolist()]
    assert model.predict(board, boxes) == labels


@pytest.mark.parametrize("coords", [
    (1, 1, 1.1, 1.1), (100, 100, 110, 110), (-20000, -20000, 20, 20)
])
def test_model_rejects_bad_crop_before_processor(model, coords) -> None:
    processor = Mock()
    model.processor = processor

    with pytest.raises(ClassificationInputError):
        model.predict(make_board(), [BoundingBox.from_xyxy(*coords)])

    processor.assert_not_called()


def test_black_image_is_valid_and_both_output_modes_work(model) -> None:
    board = make_board("black")
    boxes = [BoundingBox.from_xyxy(0, 0, 10, 10)]

    labels, scores = model.predict(board, boxes, return_probs=True)

    assert len(labels) == len(scores) == 1
    assert isinstance(labels[0], RegionType)
    assert len(scores[0]) == 2
    assert model.predict(board, boxes) == labels


def test_partial_overlap_keeps_existing_mask_and_padding_in_model(model) -> None:
    processor = Mock(wraps=model.processor)
    model.processor = processor

    model.predict(make_board(), [BoundingBox.from_xyxy(-2, -2, 5, 5)])

    crop = processor.call_args.kwargs["images"][0]
    assert crop.size == (7, 7)
    assert crop.getpixel((0, 0)) == (0, 0, 0)
    assert crop.getpixel((3, 3)) == (255, 255, 255)


def test_empty_batch_keeps_existing_return_modes_without_inference(model) -> None:
    model.processor = Mock()
    board = Board(None, b"", "png")

    assert model.predict(board, []) == []
    assert model.predict(board, [], return_probs=True) == ([], [])
    model.processor.assert_not_called()


def test_direct_model_rejects_total_crop_budget_before_image_mask_or_processor(model, monkeypatch):
    import infra.region_crop as crop

    model_module = importlib.import_module("infra.SigLIP2")
    board = make_board()
    boxes = [BoundingBox.from_xyxy(0, 0, 10, 10)] * 2
    monkeypatch.setattr(crop, "MAX_BATCH_CROP_PIXELS", 199)
    decode = Mock(side_effect=AssertionError("Must reject before image decoding."))
    mask = Mock(side_effect=AssertionError("Must reject before mask allocation."))
    monkeypatch.setattr(model_module.Image, "open", decode)
    monkeypatch.setattr(model_module, "prepare_region_mask", mask)
    model.processor = Mock()

    with pytest.raises(ClassificationInputError, match="Batch crop area"):
        model.predict(board, boxes, return_probs=True)

    decode.assert_not_called()
    mask.assert_not_called()
    model.processor.assert_not_called()
