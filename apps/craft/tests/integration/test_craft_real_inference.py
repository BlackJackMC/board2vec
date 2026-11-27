from pathlib import Path

import cv2
import numpy as np

from infra.craft_model_adapter import CraftInferenceAdapter
from packages.domain.entities import Board


def test_real_craft_model_detects_text_regions() -> None:
    fixture_path = Path(__file__).resolve().parents[1] / "fixtures" / "craft_sample.png"
    image_data = fixture_path.read_bytes()

    image = cv2.imdecode(
        np.frombuffer(image_data, dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )
    assert image is not None

    height, width = image.shape[:2]

    board = Board(
        id="craft-real-inference-test",
        data=image_data,
        extension=".png",
    )

    adapter = CraftInferenceAdapter()
    boxes = adapter.predict(board)

    assert len(boxes) > 0, "CRAFT did not detect any text regions."

    for box in boxes:
        assert len(box.corners) == 4

        for x, y in box.corners:
            assert np.isfinite(x)
            assert np.isfinite(y)
            assert 0 <= x < width
            assert 0 <= y < height

    encoded, blank = cv2.imencode(".png", np.full_like(image, 255))
    assert encoded
    assert adapter.predict(Board(id="blank-board", data=blank.tobytes(), extension=".png")) == []
