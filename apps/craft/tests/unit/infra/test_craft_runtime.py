from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import torch

from infra.craft_runtime import runtime


def _encode_image(
    image: np.ndarray,
    extension: str = ".png",
) -> bytes:
    success, encoded = cv2.imencode(extension, image)

    assert success
    return encoded.tobytes()


@pytest.mark.parametrize(
    "image",
    [
        np.full((64, 96, 3), 255, dtype=np.uint8),
        np.full((64, 96), 255, dtype=np.uint8),
        np.full((64, 96, 4), 255, dtype=np.uint8),
    ],
    ids=["rgb", "grayscale", "rgba"],
)
def test_infer_decodes_supported_images(
    image: np.ndarray,
) -> None:
    model = Mock()
    prediction = torch.zeros((1, 48, 80, 2))
    model.return_value = (prediction, None)

    result = runtime.infer(
        (model, torch.device("cpu")),
        _encode_image(image),
    )

    assert result.score_text.shape == (48, 72)
    assert result.score_link.shape == (48, 72)
    assert result.image_size == (96, 64)
    assert result.resized_size == (144, 96)
    assert model.call_args.args[0].shape == (1, 3, 96, 160)


def test_infer_crops_padding_but_preserves_last_pixel_on_odd_sizes() -> None:
    model = Mock()
    prediction = torch.ones((1, 48, 80, 2))
    prediction[:, :38, :76, :] = 0
    prediction[:, 37, 75, 0] = 0.5
    model.return_value = (prediction, None)

    result = runtime.infer(
        (model, torch.device("cpu")),
        _encode_image(np.zeros((50, 101, 3), dtype=np.uint8)),
    )

    assert result.image_size == (101, 50)
    assert result.resized_size == (151, 75)
    assert result.score_text.shape == result.score_link.shape == (38, 76)
    assert result.score_text[-1, -1] == 0.5
    assert np.count_nonzero(result.score_text) == 1
    assert np.count_nonzero(result.score_link) == 0


def test_infer_rejects_extreme_aspect_ratio_before_model_call() -> None:
    model = Mock()

    with pytest.raises(ValueError, match="aspect ratio is too extreme"):
        runtime.infer(
            (model, torch.device("cpu")),
            _encode_image(np.zeros((1, 4096, 3), dtype=np.uint8)),
        )

    model.assert_not_called()


@pytest.mark.parametrize(
    "image_data",
    [
        b"",
        b"not-an-image",
        b"\x00\x01\x02\x03",
    ],
    ids=["empty", "invalid", "corrupted"],
)
def test_infer_rejects_invalid_image_data(
    image_data: bytes,
) -> None:
    model = Mock()

    expected_message = (
        "Image data must not be empty" if not image_data else "Unable to decode input image"
    )

    with pytest.raises(ValueError, match=expected_message):
        runtime.infer(
            (model, torch.device("cpu")),
            image_data,
        )

    model.assert_not_called()


def test_load_model_raises_when_checkpoint_is_missing(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint_path = tmp_path / "missing.pth"
    monkeypatch.setenv("CRAFT_MODEL_PATH", str(checkpoint_path))

    model_factory = Mock()
    load_checkpoint = Mock()

    monkeypatch.setattr(runtime, "CRAFT", model_factory)
    monkeypatch.setattr(torch, "load", load_checkpoint)

    with pytest.raises(FileNotFoundError, match="CRAFT weights not found"):
        runtime.load_model()

    model_factory.assert_not_called()
    load_checkpoint.assert_not_called()


@pytest.mark.parametrize(
    "checkpoint",
    [
        {"layer.weight": torch.tensor([1.0])},
        {"state_dict": {"layer.weight": torch.tensor([1.0])}},
        {"module.layer.weight": torch.tensor([1.0])},
        {"state_dict": {"module.layer.weight": torch.tensor([1.0])}},
    ],
    ids=[
        "plain-state-dict",
        "nested-state-dict",
        "module-prefix",
        "nested-state-dict-with-module-prefix",
    ],
)
def test_load_model_loads_and_normalizes_checkpoint(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    checkpoint: dict,
) -> None:
    checkpoint_path = tmp_path / "craft.pth"
    checkpoint_path.touch()

    monkeypatch.setenv("CRAFT_MODEL_PATH", str(checkpoint_path))

    device = torch.device("cpu")
    monkeypatch.setattr(runtime, "_get_device", lambda: device)

    model = Mock()
    model_factory = Mock(return_value=model)
    load_checkpoint = Mock(return_value=checkpoint)

    monkeypatch.setattr(runtime, "CRAFT", model_factory)
    monkeypatch.setattr(torch, "load", load_checkpoint)

    model_bundle = runtime.load_model()

    expected_weight = torch.tensor([1.0])

    assert model_bundle == (model, device)

    model_factory.assert_called_once_with(pretrained=False)
    load_checkpoint.assert_called_once_with(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict.assert_called_once_with(
        {"layer.weight": expected_weight},
        strict=True,
    )
    model.to.assert_called_once_with(device)
    model.eval.assert_called_once()


def test_load_model_propagates_checkpoint_loading_errors(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint_path = tmp_path / "craft.pth"
    checkpoint_path.touch()

    monkeypatch.setenv("CRAFT_MODEL_PATH", str(checkpoint_path))
    monkeypatch.setattr(
        runtime,
        "_get_device",
        lambda: torch.device("cpu"),
    )

    model = Mock()
    monkeypatch.setattr(
        runtime,
        "CRAFT",
        Mock(return_value=model),
    )

    load_checkpoint = Mock(side_effect=RuntimeError("Invalid checkpoint"))
    monkeypatch.setattr(torch, "load", load_checkpoint)

    with pytest.raises(RuntimeError, match="Invalid checkpoint"):
        runtime.load_model()

    model.load_state_dict.assert_not_called()
    model.to.assert_not_called()
    model.eval.assert_not_called()
