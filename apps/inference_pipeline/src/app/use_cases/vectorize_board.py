from collections.abc import Mapping, Sequence
from xml.etree import ElementTree as ET

from app.interfaces.classification_model import ClassificationModelGateway
from app.interfaces.detection_model import DetectionModelGateway
from app.interfaces.rectify_board import BoardRectifierGateway  # Weird name
from app.interfaces.svg_model import SvgModelGateway
from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board
from packages.domain.region_type import RegionType


SVG_TAG = "{http://www.w3.org/2000/svg}svg"


class VectorizeBoardUseCase:
    def __init__(
        self,
        rectifier: BoardRectifierGateway,
        detector: DetectionModelGateway,
        classifier: ClassificationModelGateway,
        vectorizers: Mapping[RegionType, SvgModelGateway],
    ) -> None:
        # Weird convention
        self._rectifier = rectifier
        self._detector = detector
        self._classifier = classifier
        self._vectorizers = vectorizers

    def execute(
        self,
        board: Board,
        polygon: BoundingBox,
    ) -> str:
        
        board, size = self._rectifier.rectify(board=board, bounding_box=polygon)
        
        boxes = self._detector.predict(board=board)
        
        if not boxes:
            return _compose_board_svg(size, []) # Wtf why helper function

        labels = self._classifier.predict(board, boxes)
        region_svgs = self._vectorize_regions(board, boxes, labels)
        
        # Still missing one step
        
        return _compose_board_svg(size, region_svgs)

    def _vectorize_regions(
        self,
        board: Board,
        boxes: Sequence[BoundingBox],
        labels: Sequence[RegionType],
    ) -> list[str]:
        regions_by_type: dict[RegionType, list[tuple[int, BoundingBox]]] = {}
        for index, (box, label) in enumerate(zip(boxes, labels, strict=True)):
            regions_by_type.setdefault(label, []).append((index, box))

        svg_by_index: dict[int, str] = {}
        for label, regions in regions_by_type.items():
            vectorizer = self._vectorizers[label]
            region_boxes = [box for _, box in regions]
            svgs = vectorizer.predict(board, region_boxes)

            for (index, _), svg in zip(regions, svgs, strict=True):
                svg_by_index[index] = svg

        return [svg_by_index[index] for index in range(len(boxes))]


def _compose_board_svg(
    size: tuple[int, int], 
    region_svgs: Sequence[str]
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
