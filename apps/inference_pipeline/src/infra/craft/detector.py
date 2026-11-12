from collections.abc import Sequence
import json
from pathlib import Path
import subprocess
import tempfile

from app.interfaces.detection_model import DetectionModelGateway
from domain.bounding_box import BoundingBox
from domain.entities import Board


class CraftDetector(DetectionModelGateway):
    def __init__(
        self,
        python,
        weights,
        device = "cpu",
        text_threshold = 0.6,
        link_threshold = 0.3,
        low_text = 0.3,
        canvas_size = 2560,
        mag_ratio = 1.5,
        refiner_weights = None,
        timeout = 180,
    ):
        python_path = Path(python)
        python_path = python_path.resolve(strict=True)
        self.python = str(python_path)

        weights_path = Path(weights)
        weights_path = weights_path.resolve(strict=True)
        weights = str(weights_path)

        runtime_path = Path(__file__)
        runtime_path = runtime_path.with_name("runtime.py")
        self.runtime = str(runtime_path)

        if refiner_weights is not None:
            refiner_path = Path(refiner_weights)
            refiner_path = refiner_path.resolve(strict=True)
            refiner_weights = str(refiner_path)
        self.timeout = timeout
        self.options = {
            "weights": weights,
            "device": device,
            "text_threshold": text_threshold,
            "link_threshold": link_threshold,
            "low_text": low_text,
            "canvas_size": canvas_size,
            "mag_ratio": mag_ratio,
            "refiner_weights": refiner_weights,
        }

    def predict(self, board: Board) -> Sequence[BoundingBox]:
        with tempfile.TemporaryDirectory(prefix="board2vec-craft-") as folder:
            image_path = Path(folder)
            image_path = image_path / "image"
            image_path.write_bytes(board.data)

            request = self.options.copy()
            request["image"] = str(image_path)
            request_json = json.dumps(request)

            command = [self.python, self.runtime]
            process = subprocess.run(
                command,
                input=request_json,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=self.timeout,
            )
            if process.returncode != 0:
                raise RuntimeError(process.stderr)

        result = json.loads(process.stdout)
        boxes = []

        for corners in result["boxes"]:
            box = BoundingBox(corners)
            boxes.append(box)

        return boxes
