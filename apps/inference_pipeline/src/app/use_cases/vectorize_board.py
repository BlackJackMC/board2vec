from collections.abc import Mapping, Sequence
import logging
from xml.etree import ElementTree as ET

from app.interfaces.cdn_storage import CdnStorageGateway
from app.interfaces.classification_model import ClassificationModelGateway
from app.interfaces.detection_model import DetectionModelGateway
from app.interfaces.rectify_board import BoardRectifierGateway
from app.interfaces.svg_model import SvgModelGateway
from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board
from packages.domain.region_type import RegionType

logger = logging.getLogger(__name__)


SVG_TAG = "{http://www.w3.org/2000/svg}svg"
_ALLOWED_SVG_TAGS = frozenset(
    {"svg", "g", "path", "polyline", "polygon", "line", "rect", "circle", "ellipse"}
)
_EXT_TO_CONTENT_TYPE = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}


class VectorizeBoardUseCase:
    def __init__(
        self,
        rectifier: BoardRectifierGateway,
        detector: DetectionModelGateway,
        classifier: ClassificationModelGateway,
        vectorizers: Mapping[RegionType, SvgModelGateway],
        *,
        cdn: CdnStorageGateway | None = None,
    ) -> None:
        self._rectifier = rectifier
        self._detector = detector
        self._classifier = classifier
        self._vectorizers = vectorizers
        self._cdn = cdn

    def execute(
        self,
        board: Board,
        polygon: BoundingBox,
        *,
        task_id: str | None = None,
    ) -> str:
        rectified = self._rectifier.rectify(board=board, bounding_box=polygon)
        rectified_key: str | None = None
        if self._cdn is not None and rectified.board.id:
            ext = rectified.board.extension.lower()
            if ext and not ext.startswith("."):
                ext = f".{ext}"
            rectified_key = f"rectified/{rectified.board.id}"
            self._cdn.upload_object(
                key=rectified_key,
                data=rectified.board.data,
                content_type=_EXT_TO_CONTENT_TYPE.get(ext, "image/png"),
            )

        try:
            detection = self._detector.predict(board=rectified.board)
            if not detection.boxes:
                flat_svg = _compose_board_svg(rectified.size, [])
            else:
                classification = self._classifier.predict(rectified.board, detection.boxes)
                region_svgs = self._vectorize_regions(
                    rectified.board,
                    detection.boxes,
                    classification.labels,
                    task_id=task_id,
                )
                flat_svg = _compose_board_svg(rectified.size, region_svgs)

            derectified = self._rectifier.derectify(svg=flat_svg, rectification=rectified)
            return _sanitize_svg(derectified.svg)
        finally:
            if self._cdn is not None and rectified_key is not None:
                try:
                    self._cdn.delete_object(rectified_key)
                except Exception:
                    logger.warning(
                        "Failed to clean up temporary rectified image %s from CDN",
                        rectified_key,
                        exc_info=True,
                    )

    def _vectorize_regions(
        self,
        board: Board,
        boxes: Sequence[BoundingBox],
        labels: Sequence[RegionType],
        *,
        task_id: str | None = None,
    ) -> list[str]:
        regions_by_type: dict[RegionType, list[tuple[int, BoundingBox]]] = {}
        for index, (box, label) in enumerate(zip(boxes, labels, strict=True)):
            regions_by_type.setdefault(label, []).append((index, box))

        svg_by_index: dict[int, str] = {}
        for label, regions in regions_by_type.items():
            vectorizer = self._vectorizers[label]
            region_boxes = [box for _, box in regions]
            vectorization = vectorizer.predict(board, region_boxes, task_id=task_id)

            for (index, _), svg in zip(regions, vectorization.svgs, strict=True):
                svg_by_index[index] = svg

        return [svg_by_index[index] for index in range(len(boxes))]


def _compose_board_svg(
    size: tuple[int, int],
    region_svgs: Sequence[str],
) -> str:
    width, height = size
    root = ET.Element(
        SVG_TAG,
        width=str(width),
        height=str(height),
        viewBox=f"0 0 {width} {height}",
    )

    for svg_text in region_svgs:
        region = ET.fromstring(svg_text)
        if region.tag != SVG_TAG:
            raise ValueError("Expected an SVG document from the vectorizer")
        root.append(region)

    return ET.tostring(root, encoding="unicode")


def _sanitize_svg(svg_text: str) -> str:
    root = ET.fromstring(svg_text)

    def _clean(element: ET.Element) -> None:
        for attr in list(element.attrib):
            local_attr = attr.split("}")[-1].lower()
            value = element.attrib[attr].strip().lower()
            if local_attr.startswith("on") or value.startswith("javascript:"):
                del element.attrib[attr]

        for child in list(element):
            local_tag = child.tag.split("}")[-1].lower()
            if local_tag not in _ALLOWED_SVG_TAGS:
                element.remove(child)
            else:
                _clean(child)

    _clean(root)
    return ET.tostring(root, encoding="unicode")
