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
        score_text, score_link = runtime.infer(self._model, board.data)
        boxes, _ = craft_utils.getDetBoxes(
            score_text,
            score_link,
            self._text_threshold,
            self._link_threshold,
            self._low_text,
            self._poly,
        )

        domain_boxes = []
        for box in boxes:
            corners = [(float(pt[0]), float(pt[1])) for pt in box]
            domain_boxes.append(BoundingBox(corners=corners))

        return domain_boxes
