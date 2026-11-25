from unittest.mock import Mock

import pytest
from app.errors import (
    ClassificationInputError,
    DownloadedImageInvalidError,
    ImageDownloadUnavailableError,
    ImageNotFoundError,
)
from app.interfaces.image_reader import ImageReader
from app.use_cases.resolve_board import ResolveBoard
from domain.classification import ClassifyRegionsRequest, Region

from packages.domain.entities import Board


def test_inline_bytes_are_used_without_downloading_even_if_id_exists() -> None:
    reader = Mock(spec=ImageReader)
    request = ClassifyRegionsRequest(Board("r1", b"even-invalid-inline-bytes", "png"))

    assert ResolveBoard(reader).execute(request) is request
    reader.read.assert_not_called()


def test_missing_bytes_are_loaded_without_mutating_request() -> None:
    reader = Mock(spec=ImageReader)
    reader.read.return_value = b"downloaded-image"
    request = ClassifyRegionsRequest(Board("frame-1", b"", ".png"), [Region("r2"), Region(None)])

    resolved = ResolveBoard(reader).execute(request, timeout_seconds=1.5)

    reader.read.assert_called_once_with("frame-1", timeout_seconds=1.5)
    assert request.board.data == b""
    assert resolved.board == Board("frame-1", b"downloaded-image", ".png")
    assert resolved.regions == request.regions
    assert [region.region_id for region in resolved.regions] == ["r2", None]


@pytest.mark.parametrize("board_id", [None, "", " "])
def test_missing_bytes_require_nonempty_id(board_id: str | None) -> None:
    reader = Mock(spec=ImageReader)

    with pytest.raises(ClassificationInputError):
        ResolveBoard(reader).execute(ClassifyRegionsRequest(Board(board_id, b"", "png")))

    reader.read.assert_not_called()


def test_missing_board_does_not_download() -> None:
    reader = Mock(spec=ImageReader)
    with pytest.raises(ClassificationInputError):
        ResolveBoard(reader).execute(ClassifyRegionsRequest())
    reader.read.assert_not_called()


def test_missing_cdn_configuration_is_unavailable_but_bytes_still_work() -> None:
    with pytest.raises(ImageDownloadUnavailableError):
        ResolveBoard().execute(ClassifyRegionsRequest(Board("id", b"", "png")))
    request = ClassifyRegionsRequest(Board(None, b"image", "png"))
    assert ResolveBoard().execute(request) is request


def test_empty_cdn_object_is_invalid() -> None:
    reader = Mock(spec=ImageReader)
    reader.read.return_value = b""
    with pytest.raises(DownloadedImageInvalidError):
        ResolveBoard(reader).execute(ClassifyRegionsRequest(Board("id", b"", "png")))


def test_retrieval_error_is_preserved() -> None:
    reader = Mock(spec=ImageReader)
    error = ImageNotFoundError("missing")
    reader.read.side_effect = error
    with pytest.raises(ImageNotFoundError) as caught:
        ResolveBoard(reader).execute(ClassifyRegionsRequest(Board("id", b"", "png")))
    assert caught.value is error
