from collections.abc import Sequence
from xml.etree import ElementTree

from ...domain.entities import HandwritingRegion, VectorizationResult, validate_uuid

from ..interfaces.handwriting_vectorizer import HandwritingVectorizerGateway
from ..interfaces.image_store import ImageStoreGateway

MAX_REGIONS = 64
MAX_SVG_BYTES = 1024 * 1024
SVG_TAG = "{http://www.w3.org/2000/svg}svg"

class ResourceLimitExceededError(RuntimeError):
    """An InkSight service limit was exceeded."""

class InvalidVectorizationRequestError(ValueError):
    """The vectorization request contains invalid input."""

class VectorizeHandwritingUseCase:
    def __init__(
        self,
        image_store: ImageStoreGateway,
        vectorizer: HandwritingVectorizerGateway,
    ) -> None:
        self._image_store = image_store
        self._vectorizer = vectorizer

    def execute(
        self,
        image_id: str,
        regions: Sequence[HandwritingRegion],
    ) -> list[VectorizationResult]:
        try:
            validate_uuid(image_id)
        except ValueError as exc:
            raise InvalidVectorizationRequestError("Invalid image_id") from exc

        batch = tuple(regions)
        if not batch:
            raise InvalidVectorizationRequestError("At least one handwriting region is required")
        if len(batch) > MAX_REGIONS:
            raise ResourceLimitExceededError("At most 64 regions are allowed")

        region_ids = {region.region_id for region in batch}
        if len(region_ids) != len(batch):
            raise InvalidVectorizationRequestError("Region IDs must be unique within a batch")

        image = self._image_store.read(image_id)
        boxes = [region.bounding_box for region in batch]
        svgs = self._vectorizer.vectorize(image, boxes)

        if len(svgs) != len(batch):
            raise RuntimeError("Vectorizer returned the wrong number of SVGs")

        results: list[VectorizationResult] = []
        for region, svg in zip(batch, svgs, strict=True):
            self._validate_svg(svg)
            results.append(VectorizationResult(region_id=region.region_id, svg=svg))

        return results

    @staticmethod
    def _validate_svg(svg: str) -> None:
        if not isinstance(svg, str) or not svg.strip():
            raise RuntimeError("Vectorizer must return a non-blank SVG string")

        if len(svg.encode("utf-8")) > MAX_SVG_BYTES:
            raise ResourceLimitExceededError("Each SVG must be at most 1 MiB")

        try:
            root = ElementTree.fromstring(svg)
        except ElementTree.ParseError as exc:
            raise RuntimeError("Vectorizer returned malformed SVG") from exc

        if root.tag != SVG_TAG:
            raise RuntimeError("Vectorizer output must have an SVG root element")