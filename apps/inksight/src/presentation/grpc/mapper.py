from collections.abc import Sequence

import inksight_pb2

from packages.domain.bounding_box import BoundingBox

from ...domain.entities import HandwritingRegion, VectorizationResult


def to_domain_regions(
    request: inksight_pb2.VectorizeRequest,
) -> list[HandwritingRegion]:
    return [
        HandwritingRegion(
            region_id=region.region_id,
            bounding_box=BoundingBox(
                [(point.x, point.y) for point in region.bounding_box.corners]
            ),
        )
        for region in request.regions
    ]


def to_proto_response(
    results: Sequence[VectorizationResult],
) -> inksight_pb2.VectorizeResponse:
    return inksight_pb2.VectorizeResponse(
        results=[
            inksight_pb2.VectorizationResult(
                region_id=result.region_id,
                svg=result.svg,
            )
            for result in results
        ]
    )