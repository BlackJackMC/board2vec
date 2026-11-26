import io
import math
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
import pytest

from infra.geometry import (
    decode_board_image,
    prepare_region,
    render_svg,
    transform_lines_to_board,
    validate_and_order_corners,
)


def _encode_png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_decode_board_image_composites_alpha_on_white():
    rgba = Image.new("RGBA", (16, 12), (0, 0, 0, 0))
    rgba.putpixel((2, 3), (10, 20, 30, 255))
    decoded = decode_board_image(_encode_png(rgba), max_decoded_pixels=10_000)

    assert decoded.shape == (12, 16, 3)
    assert tuple(decoded[0, 0]) == (255, 255, 255)
    assert tuple(decoded[3, 2]) == (10, 20, 30)


def test_decode_board_image_rejects_empty_corrupt_and_oversized():
    with pytest.raises(ValueError, match="empty"):
        decode_board_image(b"", max_decoded_pixels=10_000)

    with pytest.raises(ValueError, match="Cannot decode"):
        decode_board_image(b"not-an-image", max_decoded_pixels=10_000)

    image = Image.new("RGB", (100, 100), (255, 255, 255))
    with pytest.raises(ValueError, match="exceeds limit"):
        decode_board_image(_encode_png(image), max_decoded_pixels=5_000)


def test_validate_and_order_corners_handles_symmetric_diamond():
    diamond = [
        (50.0, 10.0),
        (90.0, 50.0),
        (50.0, 90.0),
        (10.0, 50.0),
    ]
    ordered = validate_and_order_corners(diamond, (100, 100))

    assert ordered.shape == (4, 2)
    unique_points = {tuple(point) for point in ordered.tolist()}
    assert len(unique_points) == 4
    assert unique_points == set(diamond)


def test_validate_and_order_corners_accepts_ccw_and_rejects_self_intersecting():
    ccw_rect = [
        (10.0, 10.0),
        (10.0, 60.0),
        (80.0, 60.0),
        (80.0, 10.0),
    ]
    ordered = validate_and_order_corners(ccw_rect, (100, 100))
    expected = np.float32(
        [[10.0, 10.0], [80.0, 10.0], [80.0, 60.0], [10.0, 60.0]]
    )
    assert np.allclose(ordered, expected)

    bowtie = [
        (10.0, 10.0),
        (80.0, 60.0),
        (80.0, 10.0),
        (10.0, 60.0),
    ]
    with pytest.raises(ValueError, match="strictly convex"):
        validate_and_order_corners(bowtie, (100, 100))


def test_validate_and_order_corners_rejects_out_of_bounds_and_nonfinite():
    out_of_bounds = [
        (0.0, 0.0),
        (100.0, 0.0),
        (100.0, 50.0),
        (0.0, 50.0),
    ]
    with pytest.raises(ValueError, match="outside image bounds"):
        validate_and_order_corners(out_of_bounds, (100, 100))

    nonfinite = [
        (0.0, 0.0),
        (math.nan, 0.0),
        (50.0, 50.0),
        (0.0, 50.0),
    ]
    with pytest.raises(ValueError, match="finite"):
        validate_and_order_corners(nonfinite, (100, 100))


def test_prepare_region_and_inverse_transform_for_rotated_resized_padded_box():
    board = np.full((400, 500, 3), 255, dtype=np.uint8)
    angle = math.radians(30.0)
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    cx, cy = 250.0, 200.0
    half_w, half_h = 120.0, 55.0
    local = [
        (-half_w, -half_h),
        (half_w, -half_h),
        (half_w, half_h),
        (-half_w, half_h),
    ]
    rotated = [
        (cx + x * cos_a - y * sin_a, cy + x * sin_a + y * cos_a)
        for x, y in local
    ]

    normalized, inverse, region_size = prepare_region(
        board, rotated, max_size=100
    )
    width, height = region_size

    assert max(width, height) == 100
    assert normalized.shape[0] % 8 == 0
    assert normalized.shape[1] % 8 == 0
    assert normalized.shape[0] >= height
    assert normalized.shape[1] >= width

    diagonal = np.array(
        [[[0.0, 0.0], [width - 1.0, height - 1.0]]], dtype=np.float32
    )
    segments = transform_lines_to_board(diagonal, inverse, region_size)
    assert len(segments) == 1

    ordered = validate_and_order_corners(rotated, (500, 400))
    start, end = segments[0]
    assert np.allclose(start, ordered[0], atol=1e-3)
    assert np.allclose(end, ordered[2], atol=1e-3)


def test_render_svg_valid_for_empty_and_nonempty_segments():
    empty_svg = render_svg([], (320, 240))
    empty_root = ET.fromstring(empty_svg)
    assert empty_root.attrib["viewBox"] == "0 0 320 240"
    assert list(empty_root) == []

    svg = render_svg([((10.0, 20.0), (30.5, 40.25))], (320, 240))
    root = ET.fromstring(svg)
    paths = list(root)
    assert len(paths) == 1
    assert paths[0].attrib["d"] == "M 10.000 20.000 L 30.500 40.250"
