import io
from pathlib import PurePosixPath
import uuid

from PIL import Image

from app.dtos.cdn import CdnUploadResultDTO
from app.interfaces.cdn_storage import CdnStorageGateway
from app.interfaces.event_publisher import EventPublisherGateway
from app.use_cases.vectorize_board import VectorizeBoardUseCase
from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board

_CONTENT_TYPE_TO_EXT = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/webp": ".webp",
}


class ProcessBoardUseCase:
    def __init__(
        self,
        vectorize_board: VectorizeBoardUseCase,
        cdn: CdnStorageGateway,
        event_publisher: EventPublisherGateway,
        *,
        uploads_prefix: str = "uploads",
        results_prefix: str = "results",
    ) -> None:
        self._vectorize_board = vectorize_board
        self._cdn = cdn
        self._event_publisher = event_publisher
        self._uploads_prefix = uploads_prefix.strip("/")
        self._results_prefix = results_prefix.strip("/")

    def execute(
        self,
        board_id: str,
        polygon: BoundingBox | None = None, # Frontend hasn't implemented manual ROI yet 
        *,
        trace_id: str | None = None,
        board_key: str | None = None,
        default_extension: str = ".png",
    ) -> CdnUploadResultDTO:
        if not board_id:
            raise ValueError("board_id is required to process a board")

        active_trace_id = trace_id or str(uuid.uuid4())
        object_key = board_key or (
            f"{self._uploads_prefix}/{board_id}" if self._uploads_prefix else board_id
        )

        self._event_publisher.publish_task_created(
            trace_id=active_trace_id,
            board_id=board_id,
        )

        downloaded = self._cdn.download_object(object_key)
        extension = _resolve_extension(
            key=downloaded.key,
            content_type=downloaded.content_type,
            default=default_extension,
        )
        board = Board(
            id=board_id,
            data=downloaded.data,
            extension=extension,
        )

        resolved_polygon = polygon or _full_frame_polygon(downloaded.data)

        svg = self._vectorize_board.execute(
            board=board,
            polygon=resolved_polygon,
            task_id=active_trace_id,
        )

        result_key = (
            f"{self._results_prefix}/{board_id}.svg"
            if self._results_prefix
            else f"{board_id}.svg"
        )
        uploaded = self._cdn.upload_object(
            key=result_key,
            data=svg.encode("utf-8"),
            content_type="image/svg+xml",
        )

        self._event_publisher.publish_task_completed(
            trace_id=active_trace_id,
            board_id=board_id,
        )

        return uploaded


def _full_frame_polygon(image_bytes: bytes) -> BoundingBox:
    with Image.open(io.BytesIO(image_bytes)) as img:
        width, height = img.size
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid board image dimensions: {width}x{height}")
    return BoundingBox.from_xyxy(0, 0, width, height)


def _resolve_extension(*, key: str, content_type: str | None, default: str) -> str:
    if content_type:
        media_type = content_type.split(";", 1)[0].strip().lower()
        if media_type in _CONTENT_TYPE_TO_EXT:
            return _CONTENT_TYPE_TO_EXT[media_type]
    suffix = PurePosixPath(key).suffix
    if suffix:
        return suffix
    return default
