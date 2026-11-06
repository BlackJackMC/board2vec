from app.interfaces.classification_model import ClassificationModelGateway
from collections.abc import Sequence
from domain.entities import Board
from domain.bounding_box import BoundingBox
from domain.region_type import RegionType

class SigLIP2(ClassificationModelGateway):
    def __init__(self):
        pass

    def predict(self, board: Board, bounding_box: Sequence[BoundingBox]) -> RegionType:
        return RegionType.HANDWRITING # Dummy return to pylance stfu for a moment