import math

from app.errors import ClassificationInputError, ClassificationModelError
from app.interfaces.classify_regions import ClassifyRegions
from app.interfaces.scored_region_classifier import ScoredRegionClassifier
from domain.classification import (
    ClassifyRegionsRequest,
    ClassifyRegionsResponse,
    RegionClassification,
)

from packages.domain.region_type import RegionType


class ClassifyRegionsUseCase(ClassifyRegions):
    def __init__(self, classifier: ScoredRegionClassifier) -> None:
        self._classifier = classifier

    def classify(self, request: ClassifyRegionsRequest) -> ClassifyRegionsResponse:
        board = request.board
        if board is None:
            raise ClassificationInputError("Board is needed to classify regions.")
        if not board.data:
            raise ClassificationInputError("Board image data must not be empty.")

        boxes = []
        for index, region in enumerate(request.regions):
            if region.bounding_box is None:
                raise ClassificationInputError(
                    f"Region at index {index} is missing its bounding box."
                )
            boxes.append(region.bounding_box)

        if not boxes:
            return ClassifyRegionsResponse()

        try:
            predictions = list(self._classifier.predict(board, boxes))
        except Exception as error:
            raise ClassificationModelError("Classifier failed to predict regions.") from error

        if len(predictions) != len(request.regions):
            raise ClassificationModelError("Prediction count does not match the region count.")

        results = []
        for index, (region, prediction) in enumerate(
            zip(request.regions, predictions, strict=True)
        ):
            if not isinstance(prediction.label, RegionType):
                raise ClassificationModelError(
                    f"Classifier returned an invalid label at index {index}."
                )
            scores = prediction.scores
            if scores is None or scores.handwriting is None or scores.sketch is None:
                raise ClassificationModelError(
                    f"Classifier returned incomplete scores at index {index}."
                )
            if not math.isfinite(scores.handwriting) or not math.isfinite(scores.sketch):
                raise ClassificationModelError(
                    f"Classifier returned nonfinite scores at index {index}."
                )
            results.append(
                RegionClassification(
                    region_id=region.region_id,
                    label=prediction.label,
                    scores=scores,
                )
            )

        return ClassifyRegionsResponse(results=results)
