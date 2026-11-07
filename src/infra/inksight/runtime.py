"""InkSight Small-p inference in a separate Python environment."""

import contextlib
import json
import os
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image


MODEL_SIZE = 224
TOKEN_RE = re.compile(r"<ink_token_(\d+)>")


def load_model(model_path):
    os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
    os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")

    import tensorflow as tf
    import tensorflow_text  # Registers TensorFlow text operations.

    if Path(model_path).is_dir():
        model = tf.saved_model.load(str(model_path))
    else:
        from huggingface_hub import from_pretrained_keras
        model = from_pretrained_keras(model_path)

    return tf, model.signatures["serving_default"]


def order_corners(corners):
    points = np.asarray(corners, dtype=np.float32)
    if points.shape != (4, 2):
        raise ValueError("Expected four (x, y) corners")

    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    points = points[np.argsort(angles)]
    start = np.argmin(points.sum(axis=1))
    return np.roll(points, -start, axis=0)


def prepare_region(image, corners):
    points = order_corners(corners)
    top, right, bottom, left = points
    width = round(max(np.linalg.norm(right - top), np.linalg.norm(bottom - left)))
    height = round(max(np.linalg.norm(left - top), np.linalg.norm(bottom - right)))
    if width < 2 or height < 2:
        raise ValueError("Bounding box is too small")

    target = np.float32([
        [0, 0], [width - 1, 0],
        [width - 1, height - 1], [0, height - 1],
    ])
    transform = cv2.getPerspectiveTransform(points, target)
    inverse = cv2.getPerspectiveTransform(target, points)
    crop = cv2.warpPerspective(image, transform, (width, height))

    ratio = min(MODEL_SIZE / width, MODEL_SIZE / height)
    new_width = max(1, int(width * ratio))
    new_height = max(1, int(height * ratio))
    resized = Image.fromarray(crop).resize((new_width, new_height))

    pad_x = (MODEL_SIZE - new_width) // 2
    pad_y = (MODEL_SIZE - new_height) // 2
    padded = Image.new("RGB", (MODEL_SIZE, MODEL_SIZE), (0, 0, 0))
    padded.paste(resized, (pad_x, pad_y))

    scale_x = new_width / width
    scale_y = new_height / height
    geometry = (inverse, pad_x, pad_y, scale_x, scale_y)
    return np.asarray(padded), geometry


def decode_ink(text):
    tokens = [int(value) for value in TOKEN_RE.findall(text)]
    if any(token < 0 or token > 450 for token in tokens):
        raise ValueError("Invalid InkSight ink token")

    strokes = []
    stroke = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token == 450:
            if stroke:
                strokes.append(stroke)
            stroke = []
            index += 1
        elif index + 1 < len(tokens) and tokens[index + 1] != 450:
            x = token
            y = tokens[index + 1] - 225
            if 0 <= x <= 224 and 0 <= y <= 224:
                stroke.append((x, y))
            index += 2
        else:
            index += 1

    if stroke:
        strokes.append(stroke)
    return strokes


def predict_ink(image, tf, model):
    encoded = tf.reshape(tf.io.encode_jpeg(image), (1, 1))

    for prompt in ("Recognize and derender.", "Derender the ink."):
        output = model(**{
            "input_text": tf.constant([prompt], dtype=tf.string),
            "image/encoded": encoded,
        })
        text = output["output_0"].numpy()[0][0].decode("utf-8")
        strokes = decode_ink(text)
        if strokes:
            return strokes

    return []


def render_svg(strokes, geometry, board_size):
    inverse, pad_x, pad_y, scale_x, scale_y = geometry
    width, height = board_size
    root = ET.Element("svg", {
        "xmlns": "http://www.w3.org/2000/svg",
        "width": str(width),
        "height": str(height),
        "viewBox": f"0 0 {width} {height}",
    })

    for stroke in strokes:
        if not stroke:
            continue

        points = np.asarray(stroke, dtype=np.float32)
        points[:, 0] = (points[:, 0] - pad_x) / scale_x
        points[:, 1] = (points[:, 1] - pad_y) / scale_y
        points = cv2.perspectiveTransform(points[None, :, :], inverse)[0]
        if not np.isfinite(points).all():
            raise ValueError("Invalid InkSight stroke coordinates")

        if len(points) == 1:
            x, y = points[0]
            ET.SubElement(root, "circle", {
                "cx": f"{x:.3f}",
                "cy": f"{y:.3f}",
                "r": "0.75",
                "fill": "black",
            })
            continue

        commands = [f"M {points[0, 0]:.3f} {points[0, 1]:.3f}"]
        for x, y in points[1:]:
            commands.append(f"L {x:.3f} {y:.3f}")
        ET.SubElement(root, "path", {
            "d": " ".join(commands),
            "fill": "none",
            "stroke": "black",
            "stroke-width": "1.5",
            "stroke-linecap": "round",
            "stroke-linejoin": "round",
        })

    return ET.tostring(root, encoding="unicode")


def infer(request):
    boxes = request["boxes"]
    if not boxes:
        return {"svgs": []}

    with Image.open(request["image"]) as source:
        image = np.asarray(source.convert("RGB"))

    tf, model = load_model(request["model_path"])
    svgs = []
    board_size = (image.shape[1], image.shape[0])
    for corners in boxes:
        crop, geometry = prepare_region(image, corners)
        strokes = predict_ink(crop, tf, model)
        svgs.append(render_svg(strokes, geometry, board_size))
    return {"svgs": svgs}


if __name__ == "__main__":
    request = json.load(sys.stdin)
    with contextlib.redirect_stdout(sys.stderr):
        result = infer(request)
    print(json.dumps(result, allow_nan=False))
