ARG PYTHON_IMAGE=python:3.13-slim-bookworm
FROM ghcr.io/astral-sh/uv:0.6 AS uv_bin

FROM ${PYTHON_IMAGE}

COPY --from=uv_bin /uv /usr/local/bin/uv

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy

WORKDIR /workspace

COPY apps/inference_pipeline/requirements.txt /tmp/pipeline-requirements.txt
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system -r /tmp/pipeline-requirements.txt grpcio-tools \
    && rm -f /tmp/pipeline-requirements.txt

COPY packages/ packages/
COPY apps/inference_pipeline/ apps/inference_pipeline/

RUN mkdir -p /workspace/apps/inference_pipeline/src/infra/grpc/generated \
    && touch /workspace/apps/inference_pipeline/src/infra/grpc/generated/__init__.py \
    && python -m grpc_tools.protoc \
        -I/workspace/packages/contracts \
        --python_out=/workspace/apps/inference_pipeline/src/infra/grpc/generated \
        --grpc_python_out=/workspace/apps/inference_pipeline/src/infra/grpc/generated \
        /workspace/packages/contracts/common.proto \
        /workspace/packages/contracts/craft.proto \
        /workspace/packages/contracts/siglip2.proto \
        /workspace/packages/contracts/inksight.proto \
        /workspace/packages/contracts/deepsketch.proto \
    && uv pip uninstall --system grpcio-tools \
    && useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /workspace

USER appuser

ENV PYTHONPATH=/workspace/apps/inference_pipeline/src:/workspace/apps/inference_pipeline/src/infra/grpc/generated:/workspace
WORKDIR /workspace/apps/inference_pipeline

CMD ["python", "-m", "presentation.mq.main"]
