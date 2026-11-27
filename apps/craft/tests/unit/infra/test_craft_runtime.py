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
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = Mock()
    prediction = torch.zeros((1, 32, 48, 2))
    model.return_value = (prediction, None)

    monkeypatch.setattr(
        runtime.imgproc,
        "resize_aspect_ratio",
        lambda image, **kwargs: (
            np.zeros((64, 96, 3), dtype=np.float32),
            1.0,
            (48, 32),
        ),
    )

    monkeypatch.setattr(
        runtime.imgproc,
        "normalizeMeanVariance",
        lambda image: image,
    )

    text_map, link_map, ratio = runtime.infer(
        (model, torch.device("cpu")),
        _encode_image(image),
    )

    assert text_map.shape == (32, 48)
    assert link_map.shape == (32, 48)
    assert ratio == 1.0
    model.assert_called_once()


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
