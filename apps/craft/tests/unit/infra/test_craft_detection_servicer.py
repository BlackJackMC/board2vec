from unittest.mock import Mock

import grpc

import craft_pb2
from app.use_cases.detect_regions import DetectRegions
from infra.grpc.craft_detection_servicer import CraftDetectionServicer
from packages.domain.bounding_box import BoundingBox


def test_detect_maps_domain_boxes_to_proto() -> None:
    use_case = Mock(spec=DetectRegions)
    use_case.execute.return_value = [
        BoundingBox.from_xyxy(1, 2, 10, 20),
    ]

    servicer = CraftDetectionServicer(use_case)

    request = craft_pb2.DetectRequest(
        image_id="image-001",
    )
    context = Mock()

    response = servicer.Detect(request, context)

    assert len(response.boxes) == 1
    assert len(response.boxes[0].corners) == 4

    assert [(point.x, point.y) for point in response.boxes[0].corners] == [
        (1.0, 2.0),
        (10.0, 2.0),
        (10.0, 20.0),
        (1.0, 20.0),
    ]

    use_case.execute.assert_called_once_with("image-001")


def test_detect_maps_value_error_to_invalid_argument() -> None:
    use_case = Mock(spec=DetectRegions)
    use_case.execute.side_effect = ValueError("Invalid image ID.")

    servicer = CraftDetectionServicer(use_case)

    request = craft_pb2.DetectRequest(
        image_id="",
    )
    context = Mock()
    context.abort.side_effect = grpc.RpcError("aborted")

    try:
        servicer.Detect(request, context)
    except grpc.RpcError:
        pass

    context.abort.assert_called_once_with(
        grpc.StatusCode.INVALID_ARGUMENT,
        "Invalid image ID.",
    )


def test_detect_hides_unexpected_internal_error() -> None:
    use_case = Mock(spec=DetectRegions)
    use_case.execute.side_effect = RuntimeError("Sensitive internal detail")

    servicer = CraftDetectionServicer(use_case)

    request = craft_pb2.DetectRequest(
        image_id="image-001",
    )
    context = Mock()
    context.abort.side_effect = grpc.RpcError("aborted")

    try:
        servicer.Detect(request, context)
    except grpc.RpcError:
        pass

    context.abort.assert_called_once_with(
        grpc.StatusCode.INTERNAL,
        "An internal error occurred.",
    )


def test_detect_maps_missing_image_to_not_found() -> None:
    use_case = Mock(spec=DetectRegions)
    use_case.execute.side_effect = FileNotFoundError("Image not found.")

    servicer = CraftDetectionServicer(use_case)

    request = craft_pb2.DetectRequest(image_id="missing.png")
    context = Mock()
    context.abort.side_effect = grpc.RpcError("aborted")

    try:
        servicer.Detect(request, context)
    except grpc.RpcError:
        pass

    context.abort.assert_called_once_with(
        grpc.StatusCode.NOT_FOUND,
        "Image not found.",
    )
