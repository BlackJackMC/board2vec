from dataclasses import replace

from app.errors import (
    ClassificationInputError,
    DownloadedImageInvalidError,
    ImageDownloadUnavailableError,
)
from app.interfaces.image_reader import ImageReader
from domain.classification import ClassifyRegionsRequest


class ResolveBoard:
    def __init__(self, image_reader: ImageReader | None = None) -> None:
        self._image_reader = image_reader

    def execute(
        self, request: ClassifyRegionsRequest, *, timeout_seconds: float | None = None
    ) -> ClassifyRegionsRequest:
        board = request.board
        if board is None:
            raise ClassificationInputError("Board is needed to classify regions.")
        if board.data:
            return request
        if board.id is None or not board.id.strip():
            raise ClassificationInputError("Board needs image bytes or a nonempty CDN image ID.")
        if self._image_reader is None:
            raise ImageDownloadUnavailableError("CDN image retrieval is not configured.")

        data = self._image_reader.read(board.id, timeout_seconds=timeout_seconds)
        if not data:
            raise DownloadedImageInvalidError("CDN returned an empty image.")
        return replace(request, board=replace(board, data=data))
