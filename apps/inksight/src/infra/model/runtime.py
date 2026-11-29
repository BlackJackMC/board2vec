import logging
import os
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from math import ceil, floor
from pathlib import Path

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

MODEL_SIZE = 224
DEFAULT_BATCH_SIZE = 16
TOKEN_RE = re.compile(r"<ink_token_(\d+)>")


def load_model(model_path: str):
    os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

    import tensorflow as tf
    import tensorflow_text  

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


def _decode_output_texts(raw_output: np.ndarray) -> list[str]:
    texts: list[str] = []
    for item in raw_output:
        value = item[0] if getattr(item, "ndim", 0) > 0 else item
        texts.append(value.decode("utf-8") if isinstance(value, (bytes, bytearray)) else str(value))
    return texts


def predict_ink(image: np.ndarray, tf, infer) -> list[list[tuple[int, int]]]:
    encoded = tf.reshape(tf.io.encode_jpeg(image), (1, 1))

    for prompt in ("Recognize and derender.", "Derender the ink."):
        outputs = infer(**{
            "input_text": tf.constant([prompt], dtype=tf.string),
            "image/encoded": encoded,
        })
        text = _decode_output_texts(outputs["output_0"].numpy())[0]
        strokes = decode_ink(text)
        if strokes:
            return strokes

    return []


def predict_ink_batch(
    images: Sequence[np.ndarray],
    tf,
    infer,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> list[list[list[tuple[int, int]]]]:
    if not images:
        return []
    if len(images) == 1 or batch_size <= 1:
        return [predict_ink(img, tf, infer) for img in images]

    results: list[list[list[tuple[int, int]]]] = [[] for _ in images]
    step = max(1, int(batch_size))

    for start in range(0, len(images), step):
        chunk = images[start : start + step]
        try:
            chunk_results = _run_batch_chunk(chunk, tf, infer, fixed_batch_size=step)
        except Exception as exc:
            logger.warning(
                "Batched InkSight inference (batch_size=%d) failed (%s); "
                "falling back to sequential per-region inference.",
                len(chunk),
                exc,
            )
            chunk_results = [predict_ink(img, tf, infer) for img in chunk]

        for offset, strokes in enumerate(chunk_results):
            results[start + offset] = strokes

    return results


def _infer_padded_batch(
    encoded_items: Sequence[object],
    prompt: str,
    fixed_batch_size: int,
    tf,
    infer,
) -> list[str]:
    real_count = len(encoded_items)
    if real_count == 0:
        return []
    padded = list(encoded_items)
    if real_count < fixed_batch_size:
        padded.extend([encoded_items[-1]] * (fixed_batch_size - real_count))

    encoded = tf.reshape(tf.stack(padded, axis=0), (fixed_batch_size, 1))
    outputs = infer(**{
        "input_text": tf.constant([prompt] * fixed_batch_size, dtype=tf.string),
        "image/encoded": encoded,
    })
    return _decode_output_texts(outputs["output_0"].numpy())[:real_count]


def _run_batch_chunk(
    chunk: Sequence[np.ndarray],
    tf,
    infer,
    *,
    fixed_batch_size: int,
) -> list[list[list[tuple[int, int]]]]:
    encoded_list = [tf.io.encode_jpeg(img) for img in chunk]

    texts = _infer_padded_batch(
        encoded_list,
        "Recognize and derender.",
        fixed_batch_size,
        tf,
        infer,
    )
    results = [decode_ink(text) for text in texts]

    empty_indices = [idx for idx, strokes in enumerate(results) if not strokes]
    if empty_indices:
        retry_texts = _infer_padded_batch(
            [encoded_list[idx] for idx in empty_indices],
            "Derender the ink.",
            fixed_batch_size,
            tf,
            infer,
        )
        for idx, text in zip(empty_indices, retry_texts):
            results[idx] = decode_ink(text)

    return results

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

