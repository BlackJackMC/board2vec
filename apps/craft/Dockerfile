ARG PYTHON_IMAGE=python:3.13-slim-bookworm
FROM ${PYTHON_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /workspace

COPY apps/craft/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY packages/ packages/
COPY apps/craft/ apps/craft/

ENV PYTHONPATH=/workspace/apps/craft/src:/workspace/apps/craft/generated:/workspace
WORKDIR /workspace/apps/craft

EXPOSE 50051

CMD ["python", "scripts/run_server.py"]
