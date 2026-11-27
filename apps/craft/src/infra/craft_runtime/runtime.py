import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from infra.craft_runtime import imgproc
from infra.craft_runtime.craft import CRAFT


@dataclass(frozen=True)
class InferenceResult:
    score_text: np.ndarray
    score_link: np.ndarray
    image_size: tuple[int, int]
    resized_size: tuple[int, int]


def _get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _checkpoint_path() -> Path:
    configured_path = os.environ.get("CRAFT_MODEL_PATH")
    if configured_path:
        return Path(configured_path)

    return Path(__file__).resolve().parents[3] / "weights" / "craft_mlt_25k.pth"


def load_model():
    checkpoint_path = _checkpoint_path()

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"CRAFT weights not found: {checkpoint_path}. "
            "Download craft_mlt_25k.pth before starting the service."
        )

    device = _get_device()
    model = CRAFT(pretrained=False)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]

    state_dict = {}
    for key, value in checkpoint.items():
        normalized_key = key.removeprefix("module.")
        state_dict[normalized_key] = value

    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()

    return model, device


def infer(model_bundle, image_data: bytes) -> InferenceResult:
    model, device = model_bundle

    if not image_data:
        raise ValueError("Image data must not be empty.")

    encoded_image = np.frombuffer(image_data, dtype=np.uint8)

    try:
        image = cv2.imdecode(encoded_image, cv2.IMREAD_COLOR)
    except cv2.error as error:
        raise ValueError("Unable to decode input image.") from error

    if image is None:
        raise ValueError("Unable to decode input image.")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    resized_image, (resized_width, resized_height) = imgproc.resize_aspect_ratio(
        image,
        square_size=1280,
        interpolation=cv2.INTER_LINEAR,
        mag_ratio=1.5,
    )

    normalized_image = imgproc.normalizeMeanVariance(resized_image)
    image_tensor = torch.from_numpy(normalized_image)
    image_tensor = image_tensor.permute(2, 0, 1).unsqueeze(0).float()
    image_tensor = image_tensor.to(device)

    with torch.inference_mode():
        prediction, _ = model(image_tensor)

    score_maps = prediction[0, : (resized_height + 1) // 2, : (resized_width + 1) // 2]
    score_maps = score_maps.float().cpu().numpy()
    height, width = image.shape[:2]
    return InferenceResult(
        score_text=score_maps[:, :, 0],
        score_link=score_maps[:, :, 1],
        image_size=(width, height),
        resized_size=(resized_width, resized_height),
    )
