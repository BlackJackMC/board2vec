ARG PYTHON_IMAGE=python:3.13-slim-bookworm
FROM ghcr.io/astral-sh/uv:0.6 AS uv_bin

FROM ${PYTHON_IMAGE}

COPY --from=uv_bin /uv /usr/local/bin/uv

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy

WORKDIR /workspace

COPY apps/api_gateway/requirements.txt /tmp/api-gateway-requirements.txt
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system -r /tmp/api-gateway-requirements.txt \
    && rm -f /tmp/api-gateway-requirements.txt

COPY packages/ packages/
COPY apps/api_gateway/ apps/api_gateway/

RUN useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /workspace

USER appuser

ENV PYTHONPATH=/workspace/apps/api_gateway/src:/workspace
WORKDIR /workspace/apps/api_gateway

EXPOSE 8000

CMD ["uvicorn", "presentation.main:app", "--host", "0.0.0.0", "--port", "8000"]
