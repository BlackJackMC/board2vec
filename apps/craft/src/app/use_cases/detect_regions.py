from collections.abc import Sequence

from app.interfaces.detection_model import DetectionModelGateway
from app.interfaces.image_retriever import ImageRetrieverGateway
from packages.domain.bounding_box import BoundingBox


class DetectRegions:
    def __init__(
        self,
        image_retriever: ImageRetrieverGateway,
        detector: DetectionModelGateway,
    ) -> None:
        self._image_retriever = image_retriever
        self._detector = detector

    def execute(self, image_id: str) -> Sequence[BoundingBox]:
        if not image_id.strip():
            raise ValueError("image_id must not be empty.")

        board = self._image_retriever.retrieve(image_id)
        return self._detector.predict(board)
