import math
from collections.abc import Sequence

import cv2
import numpy as np

from app.interfaces.detection_model import DetectionModelGateway
from infra.craft_runtime import craft_utils, runtime
from packages.domain.bounding_box import BoundingBox, Point
from packages.domain.entities import Board


class CraftInferenceAdapter(DetectionModelGateway):
    def __init__(self) -> None:
        self._model = runtime.load_model()
        self._text_threshold = 0.7
        self._link_threshold = 0.4
        self._low_text = 0.4
        self._poly = False

    def predict(self, board: Board) -> Sequence[BoundingBox]:
        result = runtime.infer(self._model, board.data)

        boxes, _ = craft_utils.getDetBoxes(
            result.score_text,
            result.score_link,
            self._text_threshold,
            self._link_threshold,
            self._low_text,
            self._poly,
        )

        width, height = result.image_size
        resized_width, resized_height = result.resized_size
        scale_x = 2.0 * width / resized_width
        scale_y = 2.0 * height / resized_height
        domain_boxes = []

        for box in boxes:
            corners = [(float(x) * scale_x, float(y) * scale_y) for x, y in box]
            bounded_box = _fit_box_to_image(corners, width, height)
            if bounded_box is not None:
                domain_boxes.append(bounded_box)

        return domain_boxes


def _fit_box_to_image(corners: list[Point], width: int, height: int) -> BoundingBox | None:
    if not all(math.isfinite(value) for point in corners for value in point):
        return None
    try:
        box = BoundingBox(corners)
    except ValueError:
        return None

    right, bottom = width - 1, height - 1
    if any(not (0 <= x <= right and 0 <= y <= bottom) for x, y in corners):
        image_corners = np.float32([(0, 0), (right, 0), (right, bottom), (0, bottom)])
        area, clipped = cv2.intersectConvexConvex(np.float32(corners), image_corners)
        if area <= 0 or clipped is None:
            return None
        corners = [
            (min(right, max(0.0, float(x))), min(bottom, max(0.0, float(y))))
            for x, y in clipped.reshape(-1, 2)
        ]
        try:
            box = BoundingBox(corners)
        except ValueError:
            box = None

    xs, ys = zip(*corners, strict=True)
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    if round(x_min) >= round(x_max) or round(y_min) >= round(y_max):
        return None

    if box is not None:
        try:
            if BoundingBox(box.corners) == box:
                return box
        except ValueError:
            pass
    return BoundingBox.from_xyxy(x_min, y_min, x_max, y_max)
