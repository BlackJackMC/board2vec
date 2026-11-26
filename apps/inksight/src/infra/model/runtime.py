import os
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from math import ceil, floor
from pathlib import Path

import numpy as np
from PIL import Image

MODEL_SIZE = 224
TOKEN_RE = re.compile(r"<ink_token_(\d+)>")


def load_model(model_path: str):
    os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

    import tensorflow as tf
    import tensorflow_text  # Registers the text ops used by SavedModel.

    if Path(model_path).is_dir():
        model = tf.saved_model.load(model_path)
    else:
        from huggingface_hub import from_pretrained_keras

        model = from_pretrained_keras(model_path)

    return tf, model.signatures["serving_default"]

@dataclass(frozen=True)
class CropGeometry:
    left: int
    top: int
    pad_x: int
    pad_y: int
    scale_x: float
    scale_y: float


def prepare_region(
    board: np.ndarray,
    corners: Sequence[tuple[float, float]],
) -> tuple[np.ndarray, CropGeometry]:
    xs, ys = zip(*corners)
    height, width = board.shape[:2]

    if not (0 <= min(xs) < max(xs) < width and 0 <= min(ys) < max(ys) < height):
        raise ValueError("Bounding box must be inside the image")

    left, top = floor(min(xs)), floor(min(ys))
    right = min(width, ceil(max(xs)) + 1)
    bottom = min(height, ceil(max(ys)) + 1)
    crop = board[top:bottom, left:right]

    crop_height, crop_width = crop.shape[:2]
    ratio = min(MODEL_SIZE / crop_width, MODEL_SIZE / crop_height)
    new_width = max(1, int(crop_width * ratio))
    new_height = max(1, int(crop_height * ratio))
    resized = Image.fromarray(crop).resize((new_width, new_height))

    pad_x = (MODEL_SIZE - new_width) // 2
    pad_y = (MODEL_SIZE - new_height) // 2
    padded = Image.new("RGB", (MODEL_SIZE, MODEL_SIZE))
    padded.paste(resized, (pad_x, pad_y))

    return np.asarray(padded), CropGeometry(
        left=left,
        top=top,
        pad_x=pad_x,
        pad_y=pad_y,
        scale_x=new_width / crop_width,
        scale_y=new_height / crop_height,
    )


def decode_ink(text: str) -> list[list[tuple[int, int]]]:
    tokens = [int(value) for value in TOKEN_RE.findall(text)]
    if any(token > 450 for token in tokens):
        raise ValueError("Invalid InkSight ink token")

    strokes = []
    points = []
    for token in [*tokens, 450]:
        if token != 450:
            points.append(token)
            continue

        stroke = [
            (x, encoded_y - 225)
            for x, encoded_y in zip(points[::2], points[1::2])
            if 0 <= x <= 224 and 225 <= encoded_y <= 449
        ]
        if stroke:
            strokes.append(stroke)
        points.clear()

    return strokes


def predict_ink(image: np.ndarray, tf, infer) -> list[list[tuple[int, int]]]:
    encoded = tf.reshape(tf.io.encode_jpeg(image), (1, 1))

    for prompt in ("Recognize and derender.", "Derender the ink."):
        outputs = infer(**{
            "input_text": tf.constant([prompt], dtype=tf.string),
            "image/encoded": encoded,
        })
        text = outputs["output_0"].numpy()[0][0].decode("utf-8")
        strokes = decode_ink(text)
        if strokes:
            return strokes

    return []

def render_svg(
    strokes: Sequence[Sequence[tuple[int, int]]],
    geometry: CropGeometry,
    board_size: tuple[int, int],
) -> str:
    width, height = board_size
    root = ET.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        width=str(width),
        height=str(height),
        viewBox=f"0 0 {width} {height}",
    )

    for stroke in strokes:
        points = [
            (
                geometry.left + (x - geometry.pad_x) / geometry.scale_x,
                geometry.top + (y - geometry.pad_y) / geometry.scale_y,
            )
            for x, y in stroke
        ]
        if not points:
            continue

        x, y = points[0]
        if len(points) == 1:
            ET.SubElement(root, "circle", cx=f"{x:.3f}", cy=f"{y:.3f}", r="0.75")
            continue

        commands = [f"M {x:.3f} {y:.3f}"]
        commands.extend(f"L {x:.3f} {y:.3f}" for x, y in points[1:])
        ET.SubElement(
            root,
            "path",
            {
                "d": " ".join(commands),
                "fill": "none",
                "stroke": "black",
                "stroke-width": "1.5",
                "stroke-linecap": "round",
            },
        )

    return ET.tostring(root, encoding="unicode")

