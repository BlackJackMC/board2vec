import pytest

from apps.inksight.src.domain.entities import HandwritingRegion, VectorizationResult
from packages.domain.bounding_box import BoundingBox

REGION_ID = "7f985c76-1a1b-43a0-8d53-49ec067e9342"
SVG = '<svg xmlns="http://www.w3.org/2000/svg"/>'

def test_region_accepts_valid_rectangle():
    box = BoundingBox.from_xyxy(10, 20, 100, 80)

    region = HandwritingRegion(region_id=REGION_ID, bounding_box=box)

    assert region.region_id == REGION_ID
    assert region.bounding_box == box


@pytest.mark.parametrize("region_id", ["abc", REGION_ID.replace("-", "")])
def test_region_rejects_invalid_identifier(region_id):
    box = BoundingBox.from_xyxy(10, 20, 100, 80)

    with pytest.raises(ValueError):
        HandwritingRegion(region_id=region_id, bounding_box=box)


def test_region_rejects_negative_coordinates():
    box = BoundingBox.from_xyxy(-1, 20, 100, 80)

    with pytest.raises(ValueError):
        HandwritingRegion(region_id=REGION_ID, bounding_box=box)


def test_result_preserves_region_id_and_svg():
    result = VectorizationResult(region_id=REGION_ID, svg=SVG)

    assert result.region_id == REGION_ID
    assert result.svg == SVG


@pytest.mark.parametrize("svg", ["", "   "])
def test_result_rejects_blank_svg(svg):
    with pytest.raises(ValueError):
        VectorizationResult(region_id=REGION_ID, svg=svg)