# CRAFT service

CRAFT exposes `Detect(image_id)` on gRPC port `50051`. The response contains four-corner bounding boxes in pixel coordinates relative to the image loaded for that ID.

Boxes stay inside the decoded image and can be reconstructed from the four coordinates returned by gRPC. A readable blank image returns an empty list. An image whose short dimension would resize to fewer than two pixels returns `INVALID_ARGUMENT`.

## Run a local smoke test

Download [craft_mlt_25k.zip](https://github.com/JaidedAI/EasyOCR/releases/download/pre-v1.1.6/craft_mlt_25k.zip) and extract `craft_mlt_25k.pth` to `apps/craft/weights/`. The checkpoint SHA-256 is `4a5efbfb48b4081100544e75e1e2b57f8de3d84f213004b14b85fd4b3748db17`. Compose mounts the weights directory read-only.

Run from the repository root with `CRAFT_USE_MOCK=true` in `apps/craft/.env`, or with the Compose defaults when that file is absent.

```sh
docker compose -f apps/craft/compose.yaml up --build --wait
docker compose -f apps/craft/compose.yaml exec craft python scripts/smoke_test.py
```

The default smoke test requests the bundled PNG fixture. It passes only when CRAFT returns at least one box. Docker uses the standard gRPC health service to check readiness.

## Read images from Garage

Copy `.env.example` to `.env` in `apps/craft`. Set `CRAFT_USE_MOCK=false` and configure the `CDN_*` settings for your Garage instance. Use an endpoint reachable from the CRAFT container. On Docker Desktop, `http://host.docker.internal:3900` reaches Garage when its S3 port is published on the host. Containers sharing a Docker network can use Garage's service hostname.

Choose the object key format with `CRAFT_IMAGE_KEY_PREFIX`.

| Setting | Example `image_id` | Garage object key |
|---|---|---|
| Empty | `boards/board-001.png` | `boards/board-001.png` |
| `rectified` | `board-001` | `rectified/board-001` |

For a caller that crops the rectified board, store that same rectified image under its mapped key before calling `Detect`. A missing object returns `NOT_FOUND`. Use the caller's ID as the final component exactly, including an extension only if the ID includes one.

After changing `.env`, recreate the CRAFT container and run the smoke test using an ID that resolves to a known text image.

```sh
docker compose -f apps/craft/compose.yaml up --wait
docker compose -f apps/craft/compose.yaml exec craft python scripts/smoke_test.py board-001
```

## Evaluate a rectified whiteboard

Set `CRAFT_IMAGE_KEY_PREFIX=rectified` in Garage mode. With the Garage credentials configured in your S3 client, upload the exact fixture used for the overlay. Run the evaluator from the repository root in a Python environment with the CRAFT requirements installed.

```sh
aws --endpoint-url http://localhost:3900 --region garage s3api put-object \
  --bucket board2vec --key rectified/vid_0001_06480 --content-type image/png \
  --body apps/craft/tests/fixtures/whiteboard_rectified.png
python apps/craft/scripts/evaluate.py /tmp/craft-evaluation
```

The default manifest contains manual annotations for one BOARD2VEC frame, including words, standalone formulas and whole diagrams. Diagram labels are included in their diagram regions. The evaluator matches polygons one-to-one by descending IoU with a default threshold of 0.50. It reports overall precision, recall and F1, plus recall by reference category because CRAFT returns unlabeled boxes. Latency covers the Garage read, inference and gRPC round trip after one warm-up call.

`report.json` contains the scores. `overlay.png` shows reference regions in yellow, matched predictions in green and unmatched predictions in red. The single annotated frame supports a repeatable integration check. Use an annotated dataset to estimate accuracy across different boards.
