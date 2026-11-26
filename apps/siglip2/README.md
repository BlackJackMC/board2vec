# SigLIP2

Run from the repository root.

## Install

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r apps/siglip2/requirements.txt -r apps/siglip2/requirements-dev.txt
.venv/bin/python apps/siglip2/scripts/generate_stubs.py
```

## Run locally

```bash
HF_HOME="$PWD/apps/siglip2/.cache/huggingface" \
  .venv/bin/python apps/siglip2/scripts/run_server.py
```

## Test and lint

```bash
.venv/bin/python -m pytest -c apps/siglip2/pyproject.toml apps/siglip2/tests -q
.venv/bin/python -m ruff check --config apps/siglip2/pyproject.toml apps/siglip2
```

## Test with the real model

```bash
HF_HOME="$PWD/apps/siglip2/.cache/huggingface" \
SIGLIP2_RUN_REAL_MODEL=1 \
SIGLIP2_DATASET_ROOT=/Users/yippie/small_dataset \
  .venv/bin/python -m pytest -c apps/siglip2/pyproject.toml apps/siglip2/tests -q
```

## Docker

```bash
docker compose -p board2vec-siglip2 -f apps/siglip2/compose.yaml up -d --build
docker compose -p board2vec-siglip2 -f apps/siglip2/compose.yaml logs -f siglip2
docker compose -p board2vec-siglip2 -f apps/siglip2/compose.yaml ps
```

## Smoke test

Run after the server is ready.

```bash
.venv/bin/python apps/siglip2/scripts/smoke_test.py \
  --target 127.0.0.1:50052 \
  --dataset-root /Users/yippie/small_dataset \
  --sample vid_0001/06480
```

## Stop and restart

```bash
docker compose -p board2vec-siglip2 -f apps/siglip2/compose.yaml stop
docker compose -p board2vec-siglip2 -f apps/siglip2/compose.yaml start
```
