import json
import os
import time
from pathlib import Path

import pytest
from PIL import Image
from scripts.inference_artifacts import load_sample, write_artifacts

SERVICE_DIR = Path(__file__).resolve().parents[1]


@pytest.mark.real_model
@pytest.mark.skipif(
    os.environ.get("SIGLIP2_RUN_REAL_MODEL") != "1",
    reason="Set SIGLIP2_RUN_REAL_MODEL=1 and SIGLIP2_DATASET_ROOT to run checkpoint inference.",
)
def test_checkpoint_inference_exports_artifacts() -> None:
    dataset = os.environ.get("SIGLIP2_DATASET_ROOT")
    if not dataset:
        pytest.fail("SIGLIP2_DATASET_ROOT must point to a dataset with keyframes/ and aabb/.")
    sample = load_sample(Path(dataset), os.environ.get("SIGLIP2_SAMPLE", "vid_0001/06480"))

    from infra.SigLIP2 import SigLIP2

    started = time.perf_counter()
    model = SigLIP2()
    loaded = time.perf_counter()
    labels, scores = model.predict(sample.board, sample.boxes, return_probs=True)
    finished = time.perf_counter()
    output = write_artifacts(
        sample,
        labels,
        scores,
        Path(os.environ.get("SIGLIP2_ARTIFACTS_DIR", str(SERVICE_DIR / "tests/artifacts"))),
        model_id=model.model_id,
        device=model.device,
        model_load_seconds=loaded - started,
        inference_seconds=finished - loaded,
    )

    assert (output / "input.png").read_bytes() == sample.board.data
    with Image.open(output / "predictions.png") as image:
        image.verify()
    report = json.loads((output / "predictions.json").read_text(encoding="utf-8"))
    assert len(report["results"]) == len(sample.boxes)
    assert [result["region_id"] for result in report["results"]] == [
        str(index) for index in range(len(sample.boxes))
    ]
    print(f"Artifacts: {output}")
