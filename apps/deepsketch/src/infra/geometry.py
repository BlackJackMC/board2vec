from collections.abc import Sequence
import io
import math
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from packages.domain.bounding_box import Point


def decode_board_image(data: bytes, max_decoded_pixels: int) -> np.ndarray:
    if not data:
        raise ValueError("Board image data is empty")
    if max_decoded_pixels <= 0:
        raise ValueError("max_decoded_pixels must be positive")

    try:
        with Image.open(io.BytesIO(data)) as source:
            width, height = source.size
            if width <= 0 or height <= 0:
                raise ValueError("Decoded board image has non-positive dimensions")
            if width * height > max_decoded_pixels:
                raise ValueError(
                    f"Image pixel count {width * height} exceeds limit "
                    f"{max_decoded_pixels}"
                )

            has_alpha = (
                source.mode in ("RGBA", "LA")
                or (source.mode == "P" and "transparency" in source.info)
            )
            if has_alpha:
                rgba = source.convert("RGBA")
                background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                composed = Image.alpha_composite(background, rgba)
                rgb = composed.convert("RGB")
            else:
                rgb = source.convert("RGB")
            return np.asarray(rgb, dtype=np.uint8)
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError("Cannot decode board image") from error


def validate_and_order_corners(
    corners: Sequence[Point],
    board_size: tuple[int, int],
) -> np.ndarray:
    if len(corners) != 4:
        raise ValueError(f"Expected 4 corners, got {len(corners)}")

    width, height = board_size
    points: list[Point] = []
    for raw_x, raw_y in corners:
        x = float(raw_x)
        y = float(raw_y)
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError("Region corners must be finite numbers")
        if x < 0.0 or x > width - 1 or y < 0.0 or y > height - 1:
            raise ValueError(
                f"Corner ({x}, {y}) is outside image bounds "
                f"[0, {width - 1}] x [0, {height - 1}]"
            )
        points.append((x, y))

    if len(set(points)) != 4:
        raise ValueError("Region corners must be 4 distinct points")

    cross_products: list[float] = []
    for index in range(4):
        p0 = points[index]
        p1 = points[(index + 1) % 4]
        p2 = points[(index + 2) % 4]
        dx1 = p1[0] - p0[0]
        dy1 = p1[1] - p0[1]
        dx2 = p2[0] - p1[0]
        dy2 = p2[1] - p1[1]
        cross_products.append(dx1 * dy2 - dy1 * dx2)

    all_positive = all(cp > 0.0 for cp in cross_products)
    all_negative = all(cp < 0.0 for cp in cross_products)
    if not (all_positive or all_negative):
        raise ValueError(
            "Region corners must form a strictly convex quadrilateral"
        )

    ordered = list(points)
    if all_negative:
        ordered.reverse()

    start_index = min(
        range(4),
        key=lambda i: (ordered[i][0] + ordered[i][1], ordered[i][1], ordered[i][0]),
    )
    rolled = ordered[start_index:] + ordered[:start_index]
    return np.asarray(rolled, dtype=np.float32)


def prepare_region(
    image: np.ndarray,
    corners: Sequence[Point],
    max_size: int,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    if max_size < 8:
        raise ValueError("max_size must be at least 8")

    board_size = (image.shape[1], image.shape[0])
    points = validate_and_order_corners(corners, board_size)

    top = float(np.linalg.norm(points[1] - points[0]))
    bottom = float(np.linalg.norm(points[2] - points[3]))
    left = float(np.linalg.norm(points[3] - points[0]))
    right = float(np.linalg.norm(points[2] - points[1]))
    width = round(max(top, bottom))
    height = round(max(left, right))
    if min(width, height) < 2:
        raise ValueError("Region crop is too small to vectorize")

    ratio = min(1.0, max_size / max(width, height))
    width = max(2, round(width * ratio))
    height = max(2, round(height * ratio))

    target = np.float32(
        [
            [0.0, 0.0],
            [width - 1.0, 0.0],
            [width - 1.0, height - 1.0],
            [0.0, height - 1.0],
        ]
    )
    transform = cv2.getPerspectiveTransform(points, target)
    inverse = cv2.getPerspectiveTransform(target, points)
    crop = cv2.warpPerspective(
        image,
        transform,
        (width, height),
        borderValue=(255, 255, 255),
    )

    gray = np.asarray(Image.fromarray(crop).convert("L"), dtype=np.uint8)
    padded_height = (height + 7) // 8 * 8
    padded_width = (width + 7) // 8 * 8
    padded = np.full((padded_height, padded_width), 255, dtype=np.uint8)
    padded[:height, :width] = gray
    normalized = padded.astype(np.float32) / 255.0

    return normalized, inverse, (width, height)


def transform_lines_to_board(
    lines: np.ndarray,
    inverse: np.ndarray,
    region_size: tuple[int, int],
) -> list[tuple[Point, Point]]:
    region_width, region_height = region_size
    segments: list[tuple[Point, Point]] = []

    for raw_line in lines:
        line = np.asarray(raw_line, dtype=np.float32).copy()
        if line.shape != (2, 2):
            raise ValueError(f"Expected line segment shape (2, 2), got {line.shape}")
        if not np.isfinite(line).all():
            raise ValueError("Non-finite DeepSketch coordinates")

        line[:, 0] = np.clip(line[:, 0], 0.0, region_width - 1.0)
        line[:, 1] = np.clip(line[:, 1], 0.0, region_height - 1.0)
        transformed = cv2.perspectiveTransform(line[None], inverse)[0]
        if not np.isfinite(transformed).all():
            raise ValueError("Non-finite board coordinates after inverse transform")

        start = (float(transformed[0][0]), float(transformed[0][1]))
        end = (float(transformed[1][0]), float(transformed[1][1]))
        if np.allclose(start, end):
            continue
        segments.append((start, end))

    return segments


def render_svg(
    segments: Sequence[tuple[Point, Point]],
    board_size: tuple[int, int],
) -> str:
    width, height = board_size
    root = ET.Element(
        "svg",
        {
            "xmlns": "http://www.w3.org/2000/svg",
            "width": str(width),
            "height": str(height),
            "viewBox": f"0 0 {width} {height}",
        },
    )

    for start, end in segments:
        if not (
            math.isfinite(start[0])
            and math.isfinite(start[1])
            and math.isfinite(end[0])
            and math.isfinite(end[1])
        ):
            raise ValueError("Non-finite SVG path coordinates")

        path_data = (
            f"M {start[0]:.3f} {start[1]:.3f} L {end[0]:.3f} {end[1]:.3f}"
        )
        ET.SubElement(
            root,
            "path",
            {
                "d": path_data,
                "fill": "none",
                "stroke": "black",
                "stroke-width": "1",
                "stroke-linecap": "round",
            },
        )

    return ET.tostring(root, encoding="unicode")


def render_polylines_svg(
    polylines: Sequence[Sequence[Point]],
    board_size: tuple[int, int],
) -> str:
    width, height = board_size
    root = ET.Element(
        "svg",
        {
            "xmlns": "http://www.w3.org/2000/svg",
            "width": str(width),
            "height": str(height),
            "viewBox": f"0 0 {width} {height}",
        },
    )

    for points in polylines:
        if len(points) < 2:
            continue
        for x, y in points:
            if not math.isfinite(x) or not math.isfinite(y):
                raise ValueError("Non-finite SVG polyline coordinates")

        commands = [f"M {points[0][0]:.3f} {points[0][1]:.3f}"]
        for x, y in points[1:]:
            commands.append(f"L {x:.3f} {y:.3f}")
        ET.SubElement(
            root,
            "path",
            {
                "d": " ".join(commands),
                "fill": "none",
                "stroke": "black",
                "stroke-width": "1",
                "stroke-linecap": "round",
                "stroke-linejoin": "round",
            },
        )

    return ET.tostring(root, encoding="unicode")
