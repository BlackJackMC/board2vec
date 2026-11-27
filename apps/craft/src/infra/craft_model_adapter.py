import math
from collections.abc import Sequence

from app.interfaces.detection_model import DetectionModelGateway
from infra.craft_runtime import craft_utils, runtime
from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board


class CraftInferenceAdapter(DetectionModelGateway):
    def __init__(self) -> None:
        self._model = runtime.load_model()
        self._text_threshold = 0.7
        self._link_threshold = 0.4
        self._low_text = 0.4
        self._poly = False

    def predict(self, board: Board) -> Sequence[BoundingBox]:
        score_text, score_link, target_ratio = runtime.infer(
            self._model,
            board.data,
        )

        if not math.isfinite(target_ratio) or target_ratio <= 0:
            raise ValueError("Target ratio must be a finite positive number.")

        boxes, _ = craft_utils.getDetBoxes(
            score_text,
            score_link,
            self._text_threshold,
            self._link_threshold,
            self._low_text,
            self._poly,
        )

        coordinate_scale = 2.0 / target_ratio
        domain_boxes = []

        for box in boxes:
            corners = [
                (
                    float(point[0] * coordinate_scale),
                    float(point[1] * coordinate_scale),
                )
                for point in box
            ]

            try:
                domain_boxes.append(BoundingBox(corners=corners))
            except ValueError:
                continue

        return domain_boxes
