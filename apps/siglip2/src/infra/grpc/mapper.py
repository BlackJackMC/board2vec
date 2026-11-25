import math

import common_pb2
import siglip2_pb2
from app.errors import ClassificationInputError, ClassificationModelError
from domain.classification import (
    ClassifyRegionsRequest,
    ClassifyRegionsResponse,
    Region,
)

from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board
from packages.domain.region_type import RegionType


def request_from_proto(message: siglip2_pb2.ClassifyRegionsRequest) -> ClassifyRegionsRequest:
    board = None
    if message.HasField("board"):
        board = Board(
            id=message.board.id if message.board.HasField("id") else None,
            data=message.board.data,
            extension=message.board.extension,
        )

    regions = []
    for index, source in enumerate(message.regions):
        bounding_box = None
        if source.HasField("bounding_box"):
            corners = [(point.x, point.y) for point in source.bounding_box.corners]
            if not all(math.isfinite(value) for point in corners for value in point):
                raise ClassificationInputError(
                    f"Region at index {index} has nonfinite bounding box coordinates."
                )
            try:
                bounding_box = BoundingBox(corners)
            except ValueError as error:
                raise ClassificationInputError(
                    f"Region at index {index} has an invalid bounding box: {error}"
                ) from error
        regions.append(
            Region(
                region_id=source.region_id if source.HasField("region_id") else None,
                bounding_box=bounding_box,
            )
        )

    return ClassifyRegionsRequest(board=board, regions=regions)


def response_to_proto(response: ClassifyRegionsResponse) -> siglip2_pb2.ClassifyRegionsResponse:
    message = siglip2_pb2.ClassifyRegionsResponse()
    for index, result in enumerate(response.results):
        target = message.results.add()
        if result.region_id is not None:
            target.region_id = result.region_id
        if result.label is not None:
            if result.label is RegionType.HANDWRITING:
                target.label = common_pb2.REGION_TYPE_HANDWRITING
            elif result.label is RegionType.SKETCH:
                target.label = common_pb2.REGION_TYPE_SKETCH
            else:
                raise ClassificationModelError(
                    f"Result at index {index} has an unsupported domain label."
                )
        if result.scores is not None:
            target.scores.SetInParent()
            if result.scores.handwriting is not None:
                target.scores.handwriting = result.scores.handwriting
            if result.scores.sketch is not None:
                target.scores.sketch = result.scores.sketch
    return message
