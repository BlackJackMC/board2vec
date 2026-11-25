import common_pb2
import pytest
import siglip2_pb2
from google.protobuf.descriptor import FieldDescriptor


@pytest.mark.parametrize(
    "message, expected",
    [
        (siglip2_pb2.ClassifyRegionsRequest, {"board": 1, "regions": 2}),
        (siglip2_pb2.ClassifyRegionsResponse, {"results": 1}),
        (siglip2_pb2.Region, {"region_id": 1, "bounding_box": 2}),
        (siglip2_pb2.RegionClassification, {"region_id": 1, "label": 2, "scores": 3}),
        (siglip2_pb2.ClassScores, {"handwriting": 1, "sketch": 2}),
    ],
)
def test_message_field_names_and_numbers(message: type, expected: dict[str, int]) -> None:
    assert {field.name: field.number for field in message.DESCRIPTOR.fields} == expected


def test_request_uses_shared_board_and_bounding_box_types() -> None:
    request = siglip2_pb2.ClassifyRegionsRequest.DESCRIPTOR
    region = siglip2_pb2.Region.DESCRIPTOR

    assert request.fields_by_name["board"].message_type.full_name == "common.v1.Board"
    assert region.fields_by_name["bounding_box"].message_type.full_name == "common.v1.BoundingBox"
    assert request.fields_by_name["regions"].is_repeated
    assert siglip2_pb2.ClassifyRegionsResponse.DESCRIPTOR.fields_by_name["results"].is_repeated
    assert common_pb2.Board.DESCRIPTOR.fields_by_name["data"].type == FieldDescriptor.TYPE_BYTES
    assert common_pb2.BoundingBox.DESCRIPTOR.fields_by_name["corners"].is_repeated


def test_label_uses_exactly_two_shared_enum_values() -> None:
    field = siglip2_pb2.RegionClassification.DESCRIPTOR.fields_by_name["label"]

    assert field.enum_type.full_name == "common.v1.RegionType"
    assert dict(common_pb2.RegionType.items()) == {
        "REGION_TYPE_HANDWRITING": 0,
        "REGION_TYPE_SKETCH": 1,
    }


def test_optional_scalar_presence_distinguishes_missing_from_zero() -> None:
    result = siglip2_pb2.RegionClassification()
    assert not result.HasField("region_id")
    assert not result.HasField("label")
    assert not result.HasField("scores")

    result.region_id = ""
    result.label = common_pb2.REGION_TYPE_HANDWRITING
    result.scores.handwriting = 0.0
    result.scores.sketch = 1.0
    restored = siglip2_pb2.RegionClassification.FromString(result.SerializeToString())

    assert restored.HasField("region_id")
    assert restored.HasField("label")
    assert restored.label == 0
    assert restored.HasField("scores")
    assert restored.scores.HasField("handwriting")
    assert restored.scores.handwriting == 0.0


def test_request_binary_round_trip_preserves_image_and_corner_order() -> None:
    request = siglip2_pb2.ClassifyRegionsRequest()
    request.board.data = b"\x89PNG\r\n\x1a\n\x00\xff"
    request.board.extension = "png"
    assert not request.board.HasField("id")
    corners = [(0.0, 0.0), (12.0, 2.0), (10.0, 15.0), (0.0, 12.0)]
    for region_id in ("r2", "r1"):
        region = request.regions.add(region_id=region_id)
        for x, y in corners:
            region.bounding_box.corners.add(x=x, y=y)

    restored = siglip2_pb2.ClassifyRegionsRequest.FromString(request.SerializeToString())

    assert restored == request
    assert restored.HasField("board")
    assert not restored.board.HasField("id")
    assert [region.region_id for region in restored.regions] == ["r2", "r1"]
    assert [(point.x, point.y) for point in restored.regions[0].bounding_box.corners] == corners


def test_response_binary_round_trip_preserves_ids_labels_and_scores() -> None:
    response = siglip2_pb2.ClassifyRegionsResponse()
    for region_id, label in (
        ("r2", common_pb2.REGION_TYPE_SKETCH),
        ("r1", common_pb2.REGION_TYPE_HANDWRITING),
    ):
        result = response.results.add(region_id=region_id, label=label)
        result.scores.handwriting = 1.0 - label
        result.scores.sketch = float(label)

    restored = siglip2_pb2.ClassifyRegionsResponse.FromString(response.SerializeToString())

    assert restored == response
    assert [result.region_id for result in restored.results] == ["r2", "r1"]
    assert all(result.HasField("label") for result in restored.results)
    assert restored.results[0].scores.HasField("handwriting")
    assert restored.results[0].scores.handwriting == 0.0


def test_unknown_enum_values_require_application_validation() -> None:
    result = siglip2_pb2.RegionClassification(label=99)

    restored = siglip2_pb2.RegionClassification.FromString(result.SerializeToString())

    assert restored.label == 99
    assert restored.label not in common_pb2.RegionType.values()


def test_empty_repeated_fields_and_absent_message_fields_are_preserved() -> None:
    request = siglip2_pb2.ClassifyRegionsRequest()
    region = siglip2_pb2.Region()

    assert not request.HasField("board")
    assert list(request.regions) == []
    assert not region.HasField("bounding_box")
    assert not region.HasField("region_id")
    assert list(siglip2_pb2.ClassifyRegionsResponse().results) == []
