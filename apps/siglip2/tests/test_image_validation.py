import io

import pytest
from app.errors import ClassificationInputError
from domain.classification import ClassifyRegionsRequest
from infra.grpc.validation import validate_image
from PIL import Image

from packages.domain.entities import Board


@pytest.mark.parametrize("format", ["PNG", "JPEG"])
def test_valid_images_can_be_decoded_without_modifying_board(format: str) -> None:
    buffer = io.BytesIO()
    Image.new("RGB", (10, 10), "white").save(buffer, format=format)
    board = Board(None, buffer.getvalue(), format.lower())
    before = board.data

    validate_image(ClassifyRegionsRequest(board))

    assert board.data == before


@pytest.mark.parametrize("data", [b"", b"not an image", b"\x89PNG\r\n\x1a\n"])
def test_bad_image_is_an_input_error(data: bytes) -> None:
    with pytest.raises(ClassificationInputError):
        validate_image(ClassifyRegionsRequest(Board(None, data, "png")))


def test_missing_board_is_an_input_error() -> None:
    with pytest.raises(ClassificationInputError):
        validate_image(ClassifyRegionsRequest())


def test_pillow_decompression_warning_becomes_an_input_error(monkeypatch) -> None:
    buffer = io.BytesIO()
    Image.new("RGB", (10, 10)).save(buffer, format="PNG")
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 75)

    with pytest.raises(ClassificationInputError):
        validate_image(ClassifyRegionsRequest(Board(None, buffer.getvalue(), "png")))
