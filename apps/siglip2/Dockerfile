# syntax=docker/dockerfile:1
ARG PYTHON_IMAGE=python:3.13-slim-bookworm
FROM ${PYTHON_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/home/siglip2/.cache/huggingface \
    SIGLIP2_HOST=0.0.0.0 \
    SIGLIP2_PORT=50052

WORKDIR /opt/board2vec

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 siglip2 \
    && useradd --uid 10001 --gid siglip2 --create-home siglip2

COPY apps/siglip2/requirements.txt apps/siglip2/requirements-server.txt apps/siglip2/requirements-grpc.txt ./apps/siglip2/

# Install CPU wheels explicitly; the regular Linux torch distribution can pull CUDA libraries.
RUN python -m pip install --no-cache-dir --only-binary=:all: \
        --index-url https://download.pytorch.org/whl/cpu "torch==2.15.0" \
    && python -m pip install --no-cache-dir --only-binary=:all: \
        -r apps/siglip2/requirements.txt \
    && python -m pip check

COPY packages/domain ./packages/domain
COPY apps/siglip2/src ./apps/siglip2/src
COPY apps/siglip2/generated ./apps/siglip2/generated
COPY apps/siglip2/scripts/run_server.py apps/siglip2/scripts/healthcheck.py ./apps/siglip2/scripts/

RUN mkdir -p /home/siglip2/.cache/huggingface \
    && chown -R siglip2:siglip2 /home/siglip2/.cache

USER siglip2
EXPOSE 50052
STOPSIGNAL SIGTERM
HEALTHCHECK --interval=30s --timeout=5s --start-period=600s --retries=3 \
    CMD ["python", "/opt/board2vec/apps/siglip2/scripts/healthcheck.py"]
ENTRYPOINT ["python", "/opt/board2vec/apps/siglip2/scripts/run_server.py"]
