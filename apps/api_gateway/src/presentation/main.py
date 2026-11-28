from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import hmac
import math
import os
from uuid import UUID, uuid4

from fastapi import Body, FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.ports.board_repository import BoardRepositoryPort
from app.ports.event_publisher import BoardEventPublishError, BoardEventPublisherPort
from app.use_cases.apply_task_status import ApplyPipelineTaskStatus
from app.use_cases.start_processing import (
    BoardNotFoundError,
    BoardNotReadyError,
    StartBoardProcessing,
)
from infra.garage_presigner import GaragePresigner
from infra.memory_repository import board_repository as memory_board_repository
from infra.mongo_repository import MongoBoardRepository
from infra.rabbitmq_consumer import RabbitMQTaskStatusConsumer
from infra.rabbitmq_publisher import RabbitMQBoardEventPublisher

DEFAULT_CORS_ORIGINS = (
    "http://localhost:3000,http://127.0.0.1:3000,"
    "http://localhost:5173,http://127.0.0.1:5173"
)


def _is_truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def _build_default_repository() -> BoardRepositoryPort:
    backend = os.getenv("BOARD_REPOSITORY_BACKEND", "memory").strip().lower()
    if backend == "mongodb":
        return MongoBoardRepository()
    return memory_board_repository


def _build_default_presigner() -> GaragePresigner | None:
    if _is_truthy(os.getenv("CDN_PRESIGN_ENABLED")):
        return GaragePresigner()
    return None


def _parse_cors_origins() -> list[str]:
    raw = os.getenv("CORS_ALLOW_ORIGINS", DEFAULT_CORS_ORIGINS)
    origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
    return origins or ["*"]


board_repository: BoardRepositoryPort = _build_default_repository()
cdn_presigner: GaragePresigner | None = _build_default_presigner()


MAX_UPLOAD_BYTES = 100 * 1024 * 1024


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PresignRequest(StrictModel):
    filename: str = Field(min_length=1, max_length=255)
    content_type: str = Field(min_length=1, max_length=127)
    size_bytes: int = Field(gt=0, le=MAX_UPLOAD_BYTES)


class UpdateBoardStatusRequest(StrictModel):
    status: str
    result_url: str | None = None


def _is_convex_quad(points: list[list[float]]) -> bool:
    cross_products: list[float] = []
    for index in range(4):
        p0 = points[index]
        p1 = points[(index + 1) % 4]
        p2 = points[(index + 2) % 4]
        dx1, dy1 = p1[0] - p0[0], p1[1] - p0[1]
        dx2, dy2 = p2[0] - p1[0], p2[1] - p1[1]
        cross_products.append(dx1 * dy2 - dy1 * dx2)
    return all(cp > 0 for cp in cross_products) or all(cp < 0 for cp in cross_products)


class ProcessBoardRequest(StrictModel):
    polygon: list[list[float]] | None = None

    @field_validator("polygon")
    @classmethod
    def validate_polygon(cls, value: list[list[float]] | None) -> list[list[float]] | None:
        if value is None:
            return None
        if len(value) != 4:
            raise ValueError("polygon must have exactly 4 corners.")
        normalized: list[list[float]] = []
        for corner in value:
            if len(corner) != 2:
                raise ValueError("Each polygon corner must have [x, y] coordinates.")
            x, y = float(corner[0]), float(corner[1])
            if not (math.isfinite(x) and math.isfinite(y)) or x < 0 or y < 0:
                raise ValueError("Polygon coordinates must be finite non-negative numbers.")
            normalized.append([x, y])
        if not _is_convex_quad(normalized):
            raise ValueError("Polygon corners must form a strictly convex quadrilateral.")
        return normalized


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    application.state.pipeline_task_status_consumer.start()
    try:
        yield
    finally:
        application.state.pipeline_task_status_consumer.stop()
        close_repo = getattr(board_repository, "close", None)
        if callable(close_repo):
            close_repo()


app = FastAPI(title="Board2Vec API", version="1.0.0-alpha", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_parse_cors_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)
app.state.board_event_publisher = RabbitMQBoardEventPublisher()
app.state.start_board_processing = StartBoardProcessing(
    board_repository,
    app.state.board_event_publisher,
)
app.state.apply_pipeline_task_status = ApplyPipelineTaskStatus(
    board_repository,
    result_url_builder=cdn_presigner.result_object_url if cdn_presigner is not None else None,
)
app.state.pipeline_task_status_consumer = RabbitMQTaskStatusConsumer(
    app.state.apply_pipeline_task_status.execute
)
ALLOWED_STATUSES = {"pending", "processing", "completed", "failed", "canceled"}
ALLOWED_IMAGE_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}


def configure_board_event_publisher(publisher: BoardEventPublisherPort) -> None:
    app.state.board_event_publisher = publisher
    app.state.start_board_processing = StartBoardProcessing(board_repository, publisher)


def configure_board_repository(repository: BoardRepositoryPort) -> None:
    global board_repository
    board_repository = repository
    app.state.start_board_processing = StartBoardProcessing(
        board_repository,
        app.state.board_event_publisher,
    )
    app.state.apply_pipeline_task_status = ApplyPipelineTaskStatus(
        board_repository,
        result_url_builder=cdn_presigner.result_object_url if cdn_presigner is not None else None,
    )


def configure_cdn_presigner(presigner: GaragePresigner | None) -> None:
    global cdn_presigner
    cdn_presigner = presigner
    app.state.apply_pipeline_task_status = ApplyPipelineTaskStatus(
        board_repository,
        result_url_builder=cdn_presigner.result_object_url if cdn_presigner is not None else None,
    )


def problem(status: int, title: str, detail: str, instance: str) -> JSONResponse:
    body = {"type": "about:blank", "title": title, "status": status, "detail": detail}
    if instance:
        body["instance"] = instance
    return JSONResponse(body, status_code=status, media_type="application/problem+json")


@app.exception_handler(StarletteHTTPException)
async def http_error_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    titles = {
        403: "Forbidden",
        404: "Not Found",
        409: "Conflict",
        413: "Payload Too Large",
        415: "Unsupported Media Type",
        503: "Service Unavailable",
    }
    return problem(
        exc.status_code,
        titles.get(exc.status_code, "Bad Request"),
        str(exc.detail),
        request.url.path,
    )


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    detail = "; ".join(error["msg"] for error in exc.errors())
    return problem(400, "Bad Request", detail or "Request is invalid.", request.url.path)


@app.get("/api/v1/")
def get_welcome() -> dict[str, str]:
    return {"message": "Welcome to Board2Vec!"}


@app.post("/api/v1/boards", status_code=201)
def create_board_upload(payload: PresignRequest) -> dict[str, object]:
    media_type = payload.content_type.split(";", 1)[0].strip().lower()
    if media_type not in ALLOWED_IMAGE_CONTENT_TYPES:
        raise StarletteHTTPException(
            status_code=415,
            detail="Only JPEG, PNG, and WebP image uploads are supported.",
        )

    board_id = str(uuid4())
    board_repository.create(
        board_id,
        filename=payload.filename,
        content_type=payload.content_type,
        size_bytes=payload.size_bytes,
    )
    if cdn_presigner is not None:
        upload_url, expires_in = cdn_presigner.presign_upload(board_id)
    else:
        upload_url = f"https://storage.example.test/uploads/{board_id}"
        expires_in = 300
    return {
        "image_id": board_id,
        "upload_url": upload_url,
        "expires_in": expires_in,
    }


@app.get("/api/v1/boards/{board_id}")
def get_board_status(board_id: UUID) -> dict[str, str | None]:
    record = board_repository.get(str(board_id))
    if record is None:
        raise StarletteHTTPException(status_code=404, detail="Board does not exist.")
    return {"result_url": record.result_url, "status": record.status}


@app.post("/api/v1/boards/{board_id}/process", status_code=202)
def request_board_processing(
    board_id: UUID,
    request: Request,
    payload: ProcessBoardRequest | None = Body(default=None),
) -> dict[str, str]:
    use_case = request.app.state.start_board_processing
    if use_case is None:
        raise StarletteHTTPException(
            status_code=503,
            detail="Board event publisher is not configured.",
        )

    polygon = payload.polygon if payload is not None else None
    try:
        task_id = use_case.execute(str(board_id), polygon=polygon)
    except BoardNotFoundError as error:
        raise StarletteHTTPException(status_code=404, detail=str(error)) from error
    except BoardNotReadyError as error:
        raise StarletteHTTPException(status_code=409, detail=str(error)) from error
    except BoardEventPublishError as error:
        raise StarletteHTTPException(status_code=503, detail=str(error)) from error

    return {"task_id": task_id, "status": "processing"}


@app.patch("/api/v1/boards/{board_id}", include_in_schema=False)
def update_board_status(
    board_id: UUID,
    payload: UpdateBoardStatusRequest,
    x_internal_api_key: str | None = Header(default=None, alias="X-Internal-API-Key"),
) -> dict[str, str | None]:
    expected_key = os.getenv("INTERNAL_API_KEY", "").strip()
    if expected_key and (
        not isinstance(x_internal_api_key, str)
        or not hmac.compare_digest(x_internal_api_key, expected_key)
    ):
        raise StarletteHTTPException(status_code=403, detail="Forbidden.")

    record = board_repository.get(str(board_id))
    if record is None:
        raise StarletteHTTPException(status_code=404, detail="Board does not exist.")
    if payload.status not in ALLOWED_STATUSES:
        raise StarletteHTTPException(status_code=400, detail="Status is not supported.")
    if payload.result_url is not None and not payload.result_url.startswith(("http://", "https://")):
        raise StarletteHTTPException(status_code=400, detail="result_url must be an HTTP or HTTPS URL.")

    record.status = payload.status
    if "result_url" in payload.model_fields_set:
        record.result_url = payload.result_url
    board_repository.save(str(board_id), record)
    return {"result_url": record.result_url, "status": record.status}


@app.post("/api/v1/boards/{board_id}/download", status_code=201)
def create_board_download(board_id: UUID) -> dict[str, object]:
    record = board_repository.get(str(board_id))
    if record is None:
        raise StarletteHTTPException(status_code=404, detail="Board does not exist.")
    if record.status != "completed" or record.result_url is None:
        raise StarletteHTTPException(status_code=409, detail="Board result is not ready to download.")
    if cdn_presigner is not None:
        download_url, expires_in = cdn_presigner.presign_download(str(board_id))
    else:
        download_url = f"https://storage.example.test/downloads/{board_id}"
        expires_in = 300
    return {
        "download_url": download_url,
        "expires_in": expires_in,
    }


