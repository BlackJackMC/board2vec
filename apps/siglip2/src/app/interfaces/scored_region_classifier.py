from abc import ABC, abstractmethod
from collections.abc import Sequence

from domain.classification import Prediction

from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board


class ScoredRegionClassifier(ABC):
    @abstractmethod
    def predict(self, board: Board, boxes: Sequence[BoundingBox]) -> Sequence[Prediction]:
        """Return a label and both scores for each box, in input order."""
        raise NotImplementedError
