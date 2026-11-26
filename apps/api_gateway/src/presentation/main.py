from __future__ import annotations

from contextlib import asynccontextmanager
import os
from uuid import UUID, uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.ports.board_repository import BoardRepositoryPort
from app.ports.inference_pipeline import InferencePipelineError, InferencePipelinePort
from app.use_cases.start_board_processing import (
    BoardNotFoundError,
    BoardNotReadyError,
    StartBoardProcessing,
)
from infra.grpc_pipeline_client import GrpcPipelineClient
from infra.memory_repository import board_repository as memory_board_repository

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
async def lifespan(application: FastAPI):
    yield
    client = getattr(application.state, "pipeline_client", None)
    close = getattr(client, "close", None)
    if close is not None:
        close()


app = FastAPI(title="Board2Vec API", version="1.0.0-alpha", lifespan=lifespan)
app.state.pipeline_client = None
app.state.start_board_processing = None
ALLOWED_STATUSES = {"pending", "processing", "completed", "failed", "canceled"}


def configure_pipeline_client(
    client: InferencePipelinePort | None = None,
    *,
    target: str | None = None,
) -> None:
    if client is None:
        if not target:
            raise ValueError("Provide a pipeline client or gRPC target")
        client = GrpcPipelineClient.connect(target)
    previous_client = app.state.pipeline_client
    close = getattr(previous_client, "close", None)
    if close is not None and previous_client is not client:
        close()
    app.state.pipeline_client = client
    app.state.start_board_processing = StartBoardProcessing(board_repository, client)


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
            detail="Inference pipeline gRPC client is not configured.",
        )

    try:
        task_id = use_case.execute(str(board_id))
    except BoardNotFoundError as error:
        raise StarletteHTTPException(status_code=404, detail=str(error)) from error
    except BoardNotReadyError as error:
        raise StarletteHTTPException(status_code=409, detail=str(error)) from error
    except InferencePipelineError as error:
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


_pipeline_target = os.getenv("INFERENCE_PIPELINE_GRPC_TARGET")
if _pipeline_target:
    configure_pipeline_client(target=_pipeline_target)
