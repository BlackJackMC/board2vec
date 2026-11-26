FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DEEPSKETCH_HOST=0.0.0.0 \
    DEEPSKETCH_PORT=50054 \
    DEEPSKETCH_DEVICE=cuda:0 \
    DEEPSKETCH_UDF_WEIGHTS=/models/deepsketch/udf_full.pth \
    DEEPSKETCH_NDC_WEIGHTS=/models/deepsketch/ndc_full.pth \
    PYTHONPATH=/app/apps/deepsketch/src:/app/apps/deepsketch/generated:/app/apps/deepsketch:/app

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY apps/deepsketch/requirements.txt /tmp/requirements.txt

RUN python -m pip install --upgrade pip \
    && python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124 \
    && python -m pip install -r /tmp/requirements.txt grpcio-tools==1.71.2 \
    && rm -f /tmp/requirements.txt

COPY packages/contracts/common.proto packages/contracts/deepsketch.proto /app/packages/contracts/
COPY packages/domain/ /app/packages/domain/
COPY apps/deepsketch/pyproject.toml /app/apps/deepsketch/pyproject.toml
COPY apps/deepsketch/scripts/ /app/apps/deepsketch/scripts/
COPY apps/deepsketch/src/ /app/apps/deepsketch/src/

RUN mkdir -p /app/apps/deepsketch/generated \
    && python -m grpc_tools.protoc \
        -I/app/packages/contracts \
        --python_out=/app/apps/deepsketch/generated \
        --grpc_python_out=/app/apps/deepsketch/generated \
        /app/packages/contracts/common.proto \
        /app/packages/contracts/deepsketch.proto \
    && rm -f /app/apps/deepsketch/generated/common_pb2_grpc.py \
    && python -m pip uninstall -y grpcio-tools \
    && useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 50054

HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "/app/apps/deepsketch/scripts/healthcheck.py"]

CMD ["python", "/app/apps/deepsketch/src/main.py"]
