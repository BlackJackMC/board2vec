from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from uuid import UUID, uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.ports.board_repository import BoardRepositoryPort
from app.ports.event_publisher import BoardEventPublishError, BoardEventPublisherPort
from app.use_cases.apply_task_status import ApplyPipelineTaskStatus
from app.use_cases.start_processing import (
    BoardNotFoundError,
    BoardNotReadyError,
    StartBoardProcessing,
)
from infra.memory_repository import board_repository as memory_board_repository
from infra.rabbitmq_publisher import RabbitMQBoardEventPublisher
from infra.rabbitmq_consumer import RabbitMQTaskStatusConsumer

board_repository: BoardRepositoryPort = memory_board_repository


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PresignRequest(StrictModel):
    filename: str = Field(min_length=1, max_length=255)
    content_type: str = Field(min_length=1, max_length=127)
    size_bytes: int = Field(gt=0)


class UpdateBoardStatusRequest(StrictModel):
    status: str
    result_url: str | None = None


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    application.state.pipeline_task_status_consumer.start()
    try:
        yield
    finally:
        application.state.pipeline_task_status_consumer.stop()


app = FastAPI(title="Board2Vec API", version="1.0.0-alpha", lifespan=lifespan)
app.state.board_event_publisher = RabbitMQBoardEventPublisher()
app.state.start_board_processing = StartBoardProcessing(
    board_repository,
    app.state.board_event_publisher,
)
app.state.apply_pipeline_task_status = ApplyPipelineTaskStatus(board_repository)
app.state.pipeline_task_status_consumer = RabbitMQTaskStatusConsumer(
    app.state.apply_pipeline_task_status.execute
)
ALLOWED_STATUSES = {"pending", "processing", "completed", "failed", "canceled"}


def configure_board_event_publisher(publisher: BoardEventPublisherPort) -> None:
    app.state.board_event_publisher = publisher
    app.state.start_board_processing = StartBoardProcessing(board_repository, publisher)


def problem(status: int, title: str, detail: str, instance: str) -> JSONResponse:
    body = {"type": "about:blank", "title": title, "status": status, "detail": detail}
    if instance:
        body["instance"] = instance
    return JSONResponse(body, status_code=status, media_type="application/problem+json")


@app.exception_handler(StarletteHTTPException)
async def http_error_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    titles = {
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
    if not payload.content_type.lower().startswith("image/"):
        raise StarletteHTTPException(status_code=415, detail="Only image uploads are supported.")

    board_id = str(uuid4())
    board_repository.create(
        board_id,
        filename=payload.filename,
        content_type=payload.content_type,
        size_bytes=payload.size_bytes,
    )
    return {
        "image_id": board_id,
        "upload_url": f"https://storage.example.test/uploads/{board_id}",
        "expires_in": 300,
    }


@app.get("/api/v1/boards/{board_id}")
def get_board_status(board_id: UUID) -> dict[str, str | None]:
    record = board_repository.get(str(board_id))
    if record is None:
        raise StarletteHTTPException(status_code=404, detail="Board does not exist.")
    return {"result_url": record.result_url, "status": record.status}


@app.post("/api/v1/boards/{board_id}/process", status_code=202)
def request_board_processing(board_id: UUID, request: Request) -> dict[str, str]:
    use_case = request.app.state.start_board_processing
    if use_case is None:
        raise StarletteHTTPException(
            status_code=503,
            detail="Board event publisher is not configured.",
        )

    try:
        task_id = use_case.execute(str(board_id))
    except BoardNotFoundError as error:
        raise StarletteHTTPException(status_code=404, detail=str(error)) from error
    except BoardNotReadyError as error:
        raise StarletteHTTPException(status_code=409, detail=str(error)) from error
    except BoardEventPublishError as error:
        raise StarletteHTTPException(status_code=503, detail=str(error)) from error

    return {"task_id": task_id, "status": "processing"}


@app.patch("/api/v1/boards/{board_id}")
def update_board_status(
    board_id: UUID, payload: UpdateBoardStatusRequest
) -> dict[str, str | None]:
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
    return {"result_url": record.result_url, "status": record.status}


@app.post("/api/v1/boards/{board_id}/download", status_code=201)
def create_board_download(board_id: UUID) -> dict[str, object]:
    record = board_repository.get(str(board_id))
    if record is None:
        raise StarletteHTTPException(status_code=404, detail="Board does not exist.")
    if record.status != "completed" or record.result_url is None:
        raise StarletteHTTPException(status_code=409, detail="Board result is not ready to download.")
    return {
        "download_url": f"https://storage.example.test/downloads/{board_id}",
        "expires_in": 300,
    }


