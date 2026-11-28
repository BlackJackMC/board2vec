FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app:/app/packages/contracts/generated \
    HF_HOME=/model-cache/huggingface

COPY apps/inksight/requirements.txt /tmp/inksight-requirements.txt
RUN python -m pip install --no-cache-dir -r /tmp/inksight-requirements.txt

COPY apps/inksight/src ./apps/inksight/src
COPY packages/domain ./packages/domain
COPY packages/contracts/generated ./packages/contracts/generated

RUN mkdir -p /model-cache \
    && useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app /model-cache

USER appuser

EXPOSE 50053

CMD ["python", "-m", "apps.inksight.src.main"]