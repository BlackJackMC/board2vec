import json
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path

from app.interfaces.svg_model import SvgModelGateway
from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board


class DeepSketchModel(SvgModelGateway):
    def __init__(self, python, udf_weights, ndc_weights, device="cpu", max_size=512, timeout=600):
        self.python = str(Path(python).absolute())
        self.udf_weights = str(Path(udf_weights).resolve(strict=True))
        self.ndc_weights = str(Path(ndc_weights).resolve(strict=True))
        self.device = device
        self.max_size = max_size
        self.timeout = timeout
        runtime_path = Path(__file__).with_name("runtime.py")
        self.runtime = str(runtime_path)

    def predict(self, board: Board, bounding_box: Sequence[BoundingBox]) -> Sequence[str]:
        if not bounding_box:
            return []

        corners = []
        for box in bounding_box:
            corners.append(list(box.corners))

        with tempfile.TemporaryDirectory() as folder:
            image_path = Path(folder) / "image.png"
            image_path.write_bytes(board.data)
            request = {
                "image": str(image_path),
                "boxes": corners,
                "udf_weights": self.udf_weights,
                "ndc_weights": self.ndc_weights,
                "device": self.device,
                "max_size": self.max_size,
            }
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
        svgs = result["svgs"]
        if len(svgs) != len(bounding_box):
            raise RuntimeError("DeepSketch returned the wrong number of SVGs")
        return svgs
