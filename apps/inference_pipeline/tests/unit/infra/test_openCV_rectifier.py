import io
from xml.etree import ElementTree as ET

import pytest
from PIL import Image

from app.dtos.rectification import DerectificationResultDTO, RectificationResultDTO
from infra.openCV_rectifier import OpenCVRectifier
from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board


@pytest.fixture
def mock_input() -> tuple[Board, BoundingBox]:
    image = Image.new("RGB", (300, 200), "white")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    board = Board(id="sample_board", data=buffer.getvalue(), extension=".png")
    bounding_box = BoundingBox([(40, 30), (260, 20), (250, 170), (50, 180)])
    return board, bounding_box


@pytest.fixture
def rectifier() -> OpenCVRectifier:
    return OpenCVRectifier()


def test_opencv_rectifier_returns_rectification_dto(
    rectifier: OpenCVRectifier,
    mock_input: tuple[Board, BoundingBox],
) -> None:
    board, bounding_box = mock_input

    result = rectifier.rectify(board, bounding_box)

    assert isinstance(result, RectificationResultDTO)
    assert isinstance(result.board, Board)
    assert result.board.id == board.id
    assert result.board.extension == board.extension
    assert result.original_size == (300, 200)
    assert result.source_polygon == bounding_box
    assert len(result.board.data) > 0

    width, height = result.size
    rectified_image = Image.open(io.BytesIO(result.board.data))
    assert rectified_image.size == (width, height)


def test_opencv_rectifier_derectify_maps_corners_back_to_original_perspective(
    rectifier: OpenCVRectifier,
    mock_input: tuple[Board, BoundingBox],
) -> None:
    board, bounding_box = mock_input
    rectified = rectifier.rectify(board, bounding_box)

    flat_svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{rectified.width}" height="{rectified.height}" '
        f'viewBox="0 0 {rectified.width} {rectified.height}">'
        f'<path d="M 0 0 L {rectified.width - 1} 0 '
        f'L {rectified.width - 1} {rectified.height - 1} '
        f'L 0 {rectified.height - 1} Z" />'
        f"</svg>"
    )

    derectified = rectifier.derectify(flat_svg, rectified)

    assert isinstance(derectified, DerectificationResultDTO)
    assert derectified.size == (300, 200)

    root = ET.fromstring(derectified.svg)
    assert root.attrib["viewBox"] == "0 0 300 200"
    path = next(elem for elem in root.iter() if elem.tag.endswith("path"))
    tokens = path.attrib["d"].split()

    # Check the 4 corners map back to the original polygon corners (tl, tr, br, bl)
    tl, tr, br, bl = bounding_box.corners
    assert float(tokens[1]) == pytest.approx(tl[0], abs=0.5)
    assert float(tokens[2]) == pytest.approx(tl[1], abs=0.5)
    assert float(tokens[4]) == pytest.approx(tr[0], abs=0.5)
    assert float(tokens[5]) == pytest.approx(tr[1], abs=0.5)
    assert float(tokens[7]) == pytest.approx(br[0], abs=0.5)
    assert float(tokens[8]) == pytest.approx(br[1], abs=0.5)
    assert float(tokens[10]) == pytest.approx(bl[0], abs=0.5)
    assert float(tokens[11]) == pytest.approx(bl[1], abs=0.5)
