ARG PYTHON_IMAGE=python:3.13-slim-bookworm
FROM ${PYTHON_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /workspace

COPY apps/craft/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY packages/domain/ packages/domain/
COPY apps/craft/ apps/craft/

RUN useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /workspace

USER appuser

ENV PYTHONPATH=/workspace/apps/craft/src:/workspace/apps/craft/generated:/workspace
WORKDIR /workspace/apps/craft

EXPOSE 50051
HEALTHCHECK --interval=10s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "scripts/healthcheck.py"]

CMD ["python", "scripts/run_server.py"]
