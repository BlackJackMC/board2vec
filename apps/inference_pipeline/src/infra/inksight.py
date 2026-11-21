import json
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path

from app.interfaces.svg_model import SvgModelGateway
from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board


class InkSightModel(SvgModelGateway):
    def __init__(
        self,
        python,
        model_path="Derendering/InkSight-Small-p",
        timeout=600,
    ):
        self.python = str(Path(python).absolute())
        self.model_path = str(model_path)
        self.timeout = timeout
        self.runtime = str(Path(__file__).with_name("runtime.py"))

    def predict(
        self,
        board: Board,
        bounding_box: Sequence[BoundingBox],
    ) -> Sequence[str]:
        if not bounding_box:
            return []

        with tempfile.TemporaryDirectory(prefix="board2vec-inksight-") as folder:
            image_path = Path(folder) / "image.png"
            image_path.write_bytes(board.data)

            request = {
                "image": str(image_path),
                "model_path": self.model_path,
                "boxes": [list(box.corners) for box in bounding_box],
            }
            process = subprocess.run(
                [self.python, self.runtime],
                input=json.dumps(request),
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=self.timeout,
            )

        if process.returncode != 0:
            message = process.stderr.strip()
            raise RuntimeError(message or "InkSight runtime failed")

        try:
            result = json.loads(process.stdout)
            svgs = result["svgs"]
        except (ValueError, KeyError, TypeError) as error:
            raise RuntimeError("Invalid InkSight response") from error

        if not isinstance(svgs, list):
            raise RuntimeError("InkSight response must contain a list")
        if len(svgs) != len(bounding_box):
            raise RuntimeError("InkSight returned the wrong number of SVGs")
        if not all(isinstance(svg, str) for svg in svgs):
            raise RuntimeError("InkSight response contains a non-string SVG")

        return svgs
