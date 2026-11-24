import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

from app.interfaces.scored_region_classifier import ScoredRegionClassifier
from domain.classification import ClassScores, Prediction
from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board
from packages.domain.region_type import RegionType

if TYPE_CHECKING:
    from infra.SigLIP2 import SigLIP2


class ScoredClassifierAdapter(ScoredRegionClassifier):
    def __init__(self, model: "SigLIP2") -> None:
        self._model = model

    def predict(self, board: Board, boxes: Sequence[BoundingBox]) -> Sequence[Prediction]:
        if not boxes:
            return []

        labels, scores = self._model.predict(board, boxes, return_probs=True)
        if len(labels) != len(boxes) or len(scores) != len(boxes):
            raise RuntimeError("Model must return one label and one score pair per box.")

        predictions = []
        for index, (label, pair) in enumerate(zip(labels, scores, strict=True)):
            if not isinstance(label, RegionType):
                raise RuntimeError(f"Model returned an invalid label at index {index}.")
            if len(pair) != 2:
                raise RuntimeError(f"Model must return two scores at index {index}.")
            if not all(math.isfinite(score) for score in pair):
                raise RuntimeError(f"Model returned nonfinite scores at index {index}.")
            predictions.append(
                Prediction(
                    label=label,
                    scores=ClassScores(handwriting=pair[0], sketch=pair[1]),
                )
            )

        return predictions
