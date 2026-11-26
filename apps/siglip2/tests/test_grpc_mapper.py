from typing import cast
from unittest.mock import Mock

import common_pb2
import pytest
import siglip2_pb2
from app.errors import ClassificationInputError, ClassificationModelError
from app.interfaces.scored_region_classifier import ScoredRegionClassifier
from app.use_cases.classify_regions import ClassifyRegionsUseCase
from domain.classification import (
    ClassifyRegionsResponse,
    ClassScores,
    Prediction,
    RegionClassification,
)
from infra.grpc.mapper import request_from_proto, response_to_proto

from packages.domain.region_type import RegionType

CORNERS = [(1.0, 1.0), (12.0, 2.0), (10.0, 15.0), (0.0, 12.0)]


@pytest.fixture
def wire_request() -> siglip2_pb2.ClassifyRegionsRequest:
    message = siglip2_pb2.ClassifyRegionsRequest()
    message.board.data = b"\x89PNG\r\n\x1a\n\x00\xff"
    message.board.extension = ".png"
    for region_id in ("r2", "r1"):
        region = message.regions.add(region_id=region_id)
        for x, y in CORNERS:
            region.bounding_box.corners.add(x=x, y=y)
    return message


def test_request_maps_board_and_boxes_without_mutating_protobuf(
    wire_request: siglip2_pb2.ClassifyRegionsRequest,
) -> None:
    before = wire_request.SerializeToString()

    request = request_from_proto(wire_request)

    assert request.board is not None
    assert request.board.data == wire_request.board.data
    assert request.board.extension == ".png"
    assert [region.region_id for region in request.regions] == ["r2", "r1"]
    assert request.regions[0].bounding_box is not None
    assert request.regions[0].bounding_box.corners == tuple(CORNERS)
    assert wire_request.SerializeToString() == before


@pytest.mark.parametrize("board_id", [None, "", "board-1"])
def test_request_preserves_optional_board_id(
    board_id: str | None, wire_request: siglip2_pb2.ClassifyRegionsRequest
) -> None:
    if board_id is not None:
        wire_request.board.id = board_id

    request = request_from_proto(wire_request)

    assert request.board is not None
    assert request.board.id == board_id


@pytest.mark.parametrize("region_id", [None, "", "duplicate"])
def test_request_preserves_optional_and_duplicate_region_ids(
    region_id: str | None, wire_request: siglip2_pb2.ClassifyRegionsRequest
) -> None:
    for region in wire_request.regions:
        region.ClearField("region_id")
        if region_id is not None:
            region.region_id = region_id

    request = request_from_proto(wire_request)

    assert [region.region_id for region in request.regions] == [region_id, region_id]


def test_absent_board_and_box_remain_absent() -> None:
    message = siglip2_pb2.ClassifyRegionsRequest()
    message.regions.add()

    request = request_from_proto(message)

    assert request.board is None
    assert request.regions[0].bounding_box is None
    assert request.regions[0].region_id is None
    assert not message.HasField("board")
    assert not message.regions[0].HasField("bounding_box")


def test_present_empty_board_is_distinct_from_absent_board() -> None:
    message = siglip2_pb2.ClassifyRegionsRequest()
    message.board.SetInParent()

    request = request_from_proto(message)

    assert request.board is not None
    assert request.board.id is None
    assert request.board.data == b""
    assert request.board.extension == ""
    assert request.regions == []


@pytest.mark.parametrize("count", [0, 1, 3, 5])
def test_box_corner_count_must_fit_shared_domain_type(count: int) -> None:
    message = siglip2_pb2.ClassifyRegionsRequest()
    region = message.regions.add()
    region.bounding_box.SetInParent()
    for x, y in (CORNERS + [(20.0, 20.0)])[:count]:
        region.bounding_box.corners.add(x=x, y=y)

    with pytest.raises(ClassificationInputError, match="index 0") as caught:
        request_from_proto(message)

    assert isinstance(caught.value.__cause__, ValueError)


@pytest.mark.parametrize(
    "corners",
    [
        [(0, 0), (1, 1), (2, 2), (3, 3)],
        [(0, 0), (10, 0), (2, 2), (0, 10)],
        [(0, 0), (10, 10), (10, 0), (0, 10)],
    ],
)
def test_invalid_quadrilateral_is_an_input_error(corners: list[tuple[int, int]]) -> None:
    message = siglip2_pb2.ClassifyRegionsRequest()
    region = message.regions.add()
    for x, y in corners:
        region.bounding_box.corners.add(x=x, y=y)

    with pytest.raises(ClassificationInputError, match="invalid bounding box"):
        request_from_proto(message)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("coordinate", ["x", "y"])
def test_nonfinite_coordinates_are_rejected(
    value: float, coordinate: str, wire_request: siglip2_pb2.ClassifyRegionsRequest
) -> None:
    setattr(wire_request.regions[1].bounding_box.corners[0], coordinate, value)

    with pytest.raises(ClassificationInputError, match="index 1.*nonfinite"):
        request_from_proto(wire_request)


def test_response_preserves_order_labels_and_zero_scores_after_wire_round_trip() -> None:
    response = ClassifyRegionsResponse([
        RegionClassification("r2", RegionType.SKETCH, ClassScores(0.0, 1.0)),
        RegionClassification("r1", RegionType.HANDWRITING, ClassScores(1.0, 0.0)),
    ])

    encoded = response_to_proto(response)
    restored = siglip2_pb2.ClassifyRegionsResponse.FromString(encoded.SerializeToString())

    assert [result.region_id for result in restored.results] == ["r2", "r1"]
    assert [result.label for result in restored.results] == [
        common_pb2.REGION_TYPE_SKETCH,
        common_pb2.REGION_TYPE_HANDWRITING,
    ]
    assert restored.results[1].HasField("label")
    assert restored.results[1].label == 0
    assert restored.results[0].scores.HasField("handwriting")
    assert restored.results[0].scores.handwriting == 0.0
    assert restored.results[1].scores.HasField("sketch")
    assert restored.results[1].scores.sketch == 0.0


@pytest.mark.parametrize("region_id", [None, "", "r1"])
def test_response_preserves_id_presence(region_id: str | None) -> None:
    message = response_to_proto(ClassifyRegionsResponse([RegionClassification(region_id)]))
    restored = siglip2_pb2.ClassifyRegionsResponse.FromString(message.SerializeToString())

    assert restored.results[0].HasField("region_id") == (region_id is not None)
    if region_id is not None:
        assert restored.results[0].region_id == region_id


def test_absent_result_fields_are_not_filled_with_zero_defaults() -> None:
    message = response_to_proto(ClassifyRegionsResponse([RegionClassification()]))

    assert not message.results[0].HasField("label")
    assert not message.results[0].HasField("scores")


@pytest.mark.parametrize(
    "scores", [ClassScores(), ClassScores(handwriting=0.0), ClassScores(sketch=0.0)]
)
def test_present_scores_message_preserves_individual_field_presence(scores: ClassScores) -> None:
    message = response_to_proto(ClassifyRegionsResponse([RegionClassification(scores=scores)]))
    restored = siglip2_pb2.ClassifyRegionsResponse.FromString(message.SerializeToString())
    result = restored.results[0]

    assert result.HasField("scores")
    assert result.scores.HasField("handwriting") == (scores.handwriting is not None)
    assert result.scores.HasField("sketch") == (scores.sketch is not None)


@pytest.mark.parametrize("label", [0, 1, 99, "HANDWRITING"])
def test_unsupported_domain_label_is_a_model_error(label: object) -> None:
    response = ClassifyRegionsResponse([
        RegionClassification(label=cast(RegionType, label)),
    ])

    with pytest.raises(ClassificationModelError, match="unsupported domain label"):
        response_to_proto(response)


def test_empty_response_serializes_without_results() -> None:
    assert list(response_to_proto(ClassifyRegionsResponse()).results) == []


def test_mappers_connect_to_use_case_with_a_fake_classifier(
    wire_request: siglip2_pb2.ClassifyRegionsRequest,
) -> None:
    wire_request.regions[0].ClearField("region_id")
    classifier = Mock(spec=ScoredRegionClassifier)
    classifier.predict.return_value = [
        Prediction(RegionType.HANDWRITING, ClassScores(1.0, 0.0)),
        Prediction(RegionType.SKETCH, ClassScores(0.0, 1.0)),
    ]

    request = request_from_proto(wire_request)
    response = ClassifyRegionsUseCase(classifier).classify(request)
    message = response_to_proto(response)

    assert not message.results[0].HasField("region_id")
    assert message.results[1].region_id == "r1"
    assert message.results[0].HasField("label")
    assert message.results[0].label == common_pb2.REGION_TYPE_HANDWRITING
    classifier.predict.assert_called_once()
