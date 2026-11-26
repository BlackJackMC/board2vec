from collections.abc import Sequence
from io import BytesIO

import numpy as np
from PIL import Image

from packages.domain.bounding_box import BoundingBox

from ...app.interfaces.handwriting_vectorizer import HandwritingVectorizerGateway
from . import runtime


class TensorFlowInkSightModel(HandwritingVectorizerGateway):
    def __init__(self, model_path: str) -> None:
        self._tf, self._infer = runtime.load_model(model_path)

    def vectorize(
        self,
        image: bytes,
        boxes: Sequence[BoundingBox],
    ) -> list[str]:
        if not boxes:
            return []

        with Image.open(BytesIO(image)) as source:
            board = np.asarray(source.convert("RGB"))

        height, width = board.shape[:2]
        svgs: list[str] = []

        for box in boxes:
            crop, geometry = runtime.prepare_region(board, box.corners)
            strokes = runtime.predict_ink(crop, self._tf, self._infer)
            svgs.append(runtime.render_svg(strokes, geometry, (width, height)))

        return svgs
    