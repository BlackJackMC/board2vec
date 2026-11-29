import io
import xml.etree.ElementTree as ET
from collections import Counter

import numpy as np
import resvg_py
from PIL import Image
from svgelements import SVG, Circle, Move, Path as SVGPath, Shape


def render_svg(path, threshold):
    root = ET.parse(path).getroot()
    if root.tag.split("}")[-1] != "svg":
        raise ValueError("Root element must be svg")

    png = resvg_py.svg_to_bytes(svg_path=str(path), background="white")
    image = Image.open(io.BytesIO(png)).convert("RGB")
    gray = np.asarray(image.convert("L"))

    counts = Counter()
    for element in root.iter():
        name = element.tag.split("}")[-1]
        counts[name] += 1

    info = {
        "svg_bytes": path.stat().st_size,
        "path_count": counts["path"],
        "circle_count": counts["circle"],
        "width": image.width,
        "height": image.height,
    }
    return gray < threshold, info


def sample_subpath(subpath, step):
    pieces = []
    segment_count = 0
    for segment in subpath:
        if isinstance(segment, Move):
            continue
        segment_count += 1
        sample_count = int(np.ceil(segment.length() / (step / 4))) + 1
        sample_count = max(2, sample_count)
        positions = np.linspace(0, 1, sample_count)
        pieces.append(np.asarray(segment.npoint(positions)))

    if not pieces:
        return None, 0.0, segment_count

    dense_points = np.concatenate(pieces)
    offsets = np.diff(dense_points, axis=0)
    segment_lengths = np.linalg.norm(offsets, axis=1)
    arc_lengths = np.concatenate(([0], np.cumsum(segment_lengths)))
    keep = np.concatenate(([True], np.diff(arc_lengths) > 1e-10))
    dense_points = dense_points[keep]
    arc_lengths = arc_lengths[keep]

    length = float(arc_lengths[-1])
    sample_count = max(1, int(np.ceil(length / step)) + 1)
    positions = np.linspace(0, length, sample_count)
    x = np.interp(positions, arc_lengths, dense_points[:, 0])
    y = np.interp(positions, arc_lengths, dense_points[:, 1])
    points = np.column_stack((x, y))
    return points, length, segment_count


def sample_strokes(path, step):
    strokes = []
    lengths = []
    widths = []
    segment_count = 0

    svg = SVG.parse(str(path))
    for shape in svg.elements():
        if not isinstance(shape, Shape):
            continue
        if shape.values.get("visibility") == "hidden":
            continue
        if isinstance(shape, Circle) and shape.fill.value is not None:
            center = np.array([[float(shape.cx), float(shape.cy)]])
            strokes.append(center)
            lengths.append(0.0)
            widths.append(float(shape.rx) * 2)
            continue

        curve = SVGPath(shape)
        curve.reify()
        for subpath in curve.as_subpaths():
            points, length, count = sample_subpath(subpath, step)
            segment_count += count
            if points is None:
                continue
            strokes.append(points)
            lengths.append(length)
            widths.append(float(shape.stroke_width or 0))

    return strokes, np.asarray(lengths), np.asarray(widths), segment_count


def save_overlay(path, pred_mask, gt_mask):
    height, width = gt_mask.shape
    image = np.full((height, width, 3), 255, dtype=np.uint8)
    image[gt_mask & ~pred_mask] = (0, 100, 255)
    image[pred_mask & ~gt_mask] = (255, 70, 30)
    image[pred_mask & gt_mask] = (0, 0, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(path)
