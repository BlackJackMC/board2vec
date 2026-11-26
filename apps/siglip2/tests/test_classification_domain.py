from pathlib import Path

from app.interfaces import classification_model
from domain.classification import (
    ClassifyRegionsRequest,
    ClassifyRegionsResponse,
    ClassScores,
    Prediction,
    Region,
    RegionClassification,
)

from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board
from packages.domain.region_type import RegionType


def test_gateway_import_uses_siglip2_source() -> None:
    service = Path(__file__).resolve().parents[1]
    expected = service / "src/app/interfaces/classification_model.py"

    assert Path(classification_model.__file__).resolve() == expected


def test_request_reuses_shared_board_and_four_corner_box() -> None:
    board = Board(id=None, data=b"image", extension="png")
    box = BoundingBox([(0, 0), (12, 2), (10, 15), (0, 12)])
    region = Region(region_id="r1", bounding_box=box)

    request = ClassifyRegionsRequest(board=board, regions=[region])

    assert request.board is board
    assert request.regions[0].bounding_box is box
    assert len(box.corners) == 4


def test_absent_fields_are_distinct_from_zero_values() -> None:
    absent = RegionClassification()
    result = RegionClassification(
        label=RegionType.HANDWRITING,
        scores=ClassScores(handwriting=0.0, sketch=1.0),
    )

    assert absent.region_id is None
    assert absent.label is None
    assert absent.scores is None
    assert ClassScores().handwriting is None
    assert ClassScores().sketch is None
    assert result.label is RegionType.HANDWRITING
    assert result.label.value == 0
    assert result.scores == ClassScores(0.0, 1.0)
    assert Region().bounding_box is None
    assert ClassifyRegionsRequest().board is None


def test_prediction_uses_shared_enum_and_both_scores() -> None:
    scores = ClassScores(handwriting=0.2, sketch=0.8)

    prediction = Prediction(label=RegionType.SKETCH, scores=scores)

    assert prediction.label is RegionType.SKETCH
    assert prediction.scores is scores


def test_requests_do_not_share_region_lists() -> None:
    first = ClassifyRegionsRequest()
    second = ClassifyRegionsRequest()

    first.regions.append(Region(region_id="r1"))

    assert second.regions == []


def test_responses_preserve_order_without_sharing_result_lists() -> None:
    first = ClassifyRegionsResponse()
    second = ClassifyRegionsResponse()
    results = [RegionClassification("r2"), RegionClassification("r1")]

    first.results.extend(results)

    assert [result.region_id for result in first.results] == ["r2", "r1"]
    assert second.results == []
