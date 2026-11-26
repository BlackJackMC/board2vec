import io
import threading
from collections.abc import Iterator
from unittest.mock import Mock

import grpc
import pytest
import siglip2_pb2
import siglip2_pb2_grpc
from app.errors import ClassificationModelError
from app.interfaces.classify_regions import ClassifyRegions
from app.interfaces.scored_region_classifier import ScoredRegionClassifier
from app.use_cases.classify_regions import ClassifyRegionsUseCase
from domain.classification import ClassScores, Prediction
from grpc_health.v1 import health_pb2, health_pb2_grpc
from infra.grpc.config import ServerConfig
from infra.grpc.server import SERVICE_NAME, SigLIP2Server, SigLIP2Servicer
from PIL import Image

from packages.domain.region_type import RegionType


@pytest.fixture
def request_message() -> siglip2_pb2.ClassifyRegionsRequest:
    buffer = io.BytesIO()
    Image.new("RGB", (20, 20), "white").save(buffer, format="PNG")
    message = siglip2_pb2.ClassifyRegionsRequest()
    message.board.data = buffer.getvalue()
    message.board.extension = "png"
    for region_id in (None, "r1"):
        region = message.regions.add()
        if region_id is not None:
            region.region_id = region_id
        for x, y in ((0, 0), (10, 0), (10, 10), (0, 10)):
            region.bounding_box.corners.add(x=x, y=y)
    return message


@pytest.fixture
def classifier() -> Mock:
    model = Mock(spec=ScoredRegionClassifier)
    model.predict.return_value = [
        Prediction(RegionType.HANDWRITING, ClassScores(1.0, 0.0)),
        Prediction(RegionType.SKETCH, ClassScores(0.0, 1.0)),
    ]
    return model


@pytest.fixture
def connection(classifier: Mock) -> Iterator[tuple[grpc.Channel, SigLIP2Server]]:
    server = SigLIP2Server(
        ClassifyRegionsUseCase(classifier), ServerConfig(port=0, shutdown_grace_seconds=0)
    )
    server.start()
    channel = grpc.insecure_channel(f"127.0.0.1:{server.port}")
    try:
        grpc.channel_ready_future(channel).result(timeout=5)
        yield channel, server
    finally:
        channel.close()
        server.stop()


def test_real_rpc_returns_labels_scores_and_optional_ids(
    connection: tuple[grpc.Channel, SigLIP2Server],
    request_message: siglip2_pb2.ClassifyRegionsRequest,
    classifier: Mock,
) -> None:
    response = siglip2_pb2_grpc.SigLIP2ServiceStub(connection[0]).ClassifyRegions(
        request_message, timeout=5
    )

    assert len(response.results) == 2
    assert not response.results[0].HasField("region_id")
    assert response.results[1].region_id == "r1"
    assert response.results[0].HasField("label")
    assert response.results[0].label == 0
    assert response.results[1].label == 1
    assert response.results[0].scores.HasField("sketch")
    assert response.results[0].scores.sketch == 0.0
    assert response.results[1].scores.handwriting == 0.0
    assert classifier.predict.call_count == 1
    assert classifier.predict.call_args.args[0].data == request_message.board.data


@pytest.mark.parametrize("service", ["", SERVICE_NAME])
def test_health_reports_serving_after_start(
    connection: tuple[grpc.Channel, SigLIP2Server], service: str
) -> None:
    response = health_pb2_grpc.HealthStub(connection[0]).Check(
        health_pb2.HealthCheckRequest(service=service), timeout=5
    )
    assert response.status == health_pb2.HealthCheckResponse.SERVING


@pytest.mark.parametrize("invalid", [
    "board", "data", "decode", "box", "corners", "tiny_crop", "outside_crop", "empty_mask",
    "oversized_crop", "wide_crop", "tall_crop",
])
def test_invalid_input_returns_invalid_argument_before_model(
    invalid: str,
    connection: tuple[grpc.Channel, SigLIP2Server],
    request_message: siglip2_pb2.ClassifyRegionsRequest,
    classifier: Mock,
) -> None:
    if invalid == "board":
        request_message.ClearField("board")
    elif invalid == "data":
        request_message.board.data = b""
    elif invalid == "decode":
        request_message.board.data = b"invalid image"
    elif invalid == "box":
        request_message.regions[0].ClearField("bounding_box")
    elif invalid == "corners":
        del request_message.regions[0].bounding_box.corners[-1]
    else:
        if invalid == "tiny_crop":
            corners = [(1, 1), (1.1, 1), (1.1, 1.1), (1, 1.1)]
        elif invalid == "outside_crop":
            corners = [(100, 100), (110, 100), (110, 110), (100, 110)]
        elif invalid == "oversized_crop":
            corners = [(-20000, -20000), (20, -20000), (20, 20), (-20000, 20)]
        elif invalid == "wide_crop":
            corners = [(-20000, 0), (20, 0), (20, 1), (-20000, 1)]
        elif invalid == "tall_crop":
            corners = [(0, -20000), (1, -20000), (1, 20), (0, 20)]
        else:
            corners = [(15, 40), (40, 15), (45, 20), (20, 45)]
        del request_message.regions[0].bounding_box.corners[:]
        for x, y in corners:
            request_message.regions[0].bounding_box.corners.add(x=x, y=y)

    with pytest.raises(grpc.RpcError) as caught:
        siglip2_pb2_grpc.SigLIP2ServiceStub(connection[0]).ClassifyRegions(
            request_message, timeout=5
        )

    assert caught.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    classifier.predict.assert_not_called()


def test_empty_regions_return_empty_results(
    connection: tuple[grpc.Channel, SigLIP2Server],
    request_message: siglip2_pb2.ClassifyRegionsRequest,
    classifier: Mock,
) -> None:
    del request_message.regions[:]

    response = siglip2_pb2_grpc.SigLIP2ServiceStub(connection[0]).ClassifyRegions(
        request_message, timeout=5
    )

    assert list(response.results) == []
    classifier.predict.assert_not_called()


def test_transport_rejects_oversized_request_without_model(
    classifier: Mock, request_message: siglip2_pb2.ClassifyRegionsRequest
) -> None:
    server = SigLIP2Server(
        ClassifyRegionsUseCase(classifier),
        ServerConfig(port=0, max_message_bytes=64, shutdown_grace_seconds=0),
    )
    server.start()
    try:
        with grpc.insecure_channel(f"127.0.0.1:{server.port}") as channel:
            grpc.channel_ready_future(channel).result(timeout=5)
            with pytest.raises(grpc.RpcError) as caught:
                siglip2_pb2_grpc.SigLIP2ServiceStub(channel).ClassifyRegions(
                    request_message, timeout=5
                )
        assert caught.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
        classifier.predict.assert_not_called()
    finally:
        server.stop()


def test_model_failure_is_internal_and_does_not_leak_exception_details(
    connection: tuple[grpc.Channel, SigLIP2Server],
    request_message: siglip2_pb2.ClassifyRegionsRequest,
    classifier: Mock,
) -> None:
    classifier.predict.side_effect = ValueError("private-model-detail")
    stub = siglip2_pb2_grpc.SigLIP2ServiceStub(connection[0])

    with pytest.raises(grpc.RpcError) as caught:
        stub.ClassifyRegions(request_message, timeout=5)

    assert caught.value.code() == grpc.StatusCode.INTERNAL
    assert "private-model-detail" not in caught.value.details()
    classifier.predict.side_effect = None
    assert len(stub.ClassifyRegions(request_message, timeout=5).results) == 2


def test_active_inference_keeps_slot_after_client_deadline(
    connection: tuple[grpc.Channel, SigLIP2Server],
    request_message: siglip2_pb2.ClassifyRegionsRequest,
    classifier: Mock,
) -> None:
    entered = threading.Event()
    release = threading.Event()
    completed = threading.Event()
    predictions = classifier.predict.return_value

    def blocking_predict(*_):
        entered.set()
        try:
            assert release.wait(timeout=5)
            return predictions
        finally:
            completed.set()

    classifier.predict.side_effect = blocking_predict
    stub = siglip2_pb2_grpc.SigLIP2ServiceStub(connection[0])
    future = stub.ClassifyRegions.future(request_message, timeout=1)
    try:
        assert entered.wait(timeout=5)
        with pytest.raises(grpc.RpcError) as caught:
            future.result(timeout=3)
        assert caught.value.code() == grpc.StatusCode.DEADLINE_EXCEEDED
        with pytest.raises(grpc.RpcError) as busy:
            stub.ClassifyRegions(request_message, timeout=2)
        assert busy.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
        assert classifier.predict.call_count == 1
    finally:
        release.set()
        assert completed.wait(timeout=5)


class Aborted(Exception):
    def __init__(self, code: grpc.StatusCode) -> None:
        self.code = code


def test_deadline_is_checked_again_after_image_validation(
    monkeypatch, request_message: siglip2_pb2.ClassifyRegionsRequest
) -> None:
    context = Mock(spec=grpc.ServicerContext)
    context.time_remaining.return_value = 5.0
    context.is_active.return_value = True
    context.abort.side_effect = lambda code, _: (_ for _ in ()).throw(Aborted(code))

    def expires_during_validation(_):
        context.time_remaining.return_value = 0.0

    monkeypatch.setattr("infra.grpc.server.validate_image", expires_during_validation)
    use_case = Mock(spec=ClassifyRegions)

    with pytest.raises(Aborted) as caught:
        SigLIP2Servicer(use_case).ClassifyRegions(request_message, context)

    assert caught.value.code == grpc.StatusCode.DEADLINE_EXCEEDED
    use_case.classify.assert_not_called()


@pytest.mark.parametrize(
    "remaining, active, expected",
    [(0, True, grpc.StatusCode.DEADLINE_EXCEEDED), (None, False, grpc.StatusCode.CANCELLED)],
)
def test_inactive_request_does_not_enter_use_case(
    remaining: float | None,
    active: bool,
    expected: grpc.StatusCode,
    request_message: siglip2_pb2.ClassifyRegionsRequest,
) -> None:
    context = Mock(spec=grpc.ServicerContext)
    context.time_remaining.return_value = remaining
    context.is_active.return_value = active
    context.abort.side_effect = lambda code, _: (_ for _ in ()).throw(Aborted(code))
    use_case = Mock(spec=ClassifyRegions)

    with pytest.raises(Aborted) as caught:
        SigLIP2Servicer(use_case).ClassifyRegions(request_message, context)

    assert caught.value.code == expected
    use_case.classify.assert_not_called()


@pytest.mark.parametrize("error", [ClassificationModelError("bad model"), KeyError("private")])
def test_unexpected_use_case_errors_return_internal(
    error: Exception, request_message: siglip2_pb2.ClassifyRegionsRequest
) -> None:
    context = Mock(spec=grpc.ServicerContext)
    context.time_remaining.return_value = None
    context.is_active.return_value = True
    context.abort.side_effect = lambda code, _: (_ for _ in ()).throw(Aborted(code))
    use_case = Mock(spec=ClassifyRegions)
    use_case.classify.side_effect = error

    with pytest.raises(Aborted) as caught:
        SigLIP2Servicer(use_case).ClassifyRegions(request_message, context)

    assert caught.value.code == grpc.StatusCode.INTERNAL


@pytest.mark.parametrize("budget, accepted", [(199, False), (200, True)])
def test_rpc_checks_total_crop_budget_before_masks_and_classifier(
    budget, accepted, connection, request_message, classifier, monkeypatch
) -> None:
    import infra.region_crop as crop
    from infra.grpc import validation

    # The fixture has two 10x10 regions, and the classifier returns two predictions.
    monkeypatch.setattr(crop, "MAX_BATCH_CROP_PIXELS", budget)
    create_mask = Mock(wraps=validation.prepare_region_mask)
    monkeypatch.setattr(validation, "prepare_region_mask", create_mask)
    stub = siglip2_pb2_grpc.SigLIP2ServiceStub(connection[0])
    if accepted:
        response = stub.ClassifyRegions(request_message, timeout=5)
        assert len(response.results) == 2
        assert create_mask.call_count == 2
        classifier.predict.assert_called_once()
    else:
        with pytest.raises(grpc.RpcError) as caught:
            stub.ClassifyRegions(request_message, timeout=5)
        assert caught.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        assert "Batch crop area" in caught.value.details()
        create_mask.assert_not_called()
        classifier.predict.assert_not_called()


@pytest.mark.parametrize("cancelled", [False, True])
def test_request_ending_during_region_validation_does_not_enter_use_case(
    cancelled, monkeypatch, request_message
) -> None:
    context = Mock(spec=grpc.ServicerContext)
    context.time_remaining.return_value = 5.0
    context.is_active.return_value = True
    context.abort.side_effect = lambda code, _: (_ for _ in ()).throw(Aborted(code))

    def request_ends_during_regions(*_):
        if cancelled:
            context.is_active.return_value = False
        else:
            context.time_remaining.return_value = 0.0

    monkeypatch.setattr("infra.grpc.server.validate_regions", request_ends_during_regions)
    use_case = Mock(spec=ClassifyRegions)
    expected = grpc.StatusCode.CANCELLED if cancelled else grpc.StatusCode.DEADLINE_EXCEEDED
    with pytest.raises(Aborted) as caught:
        SigLIP2Servicer(use_case).ClassifyRegions(request_message, context)

    assert caught.value.code == expected
    # The abort must propagate once, rather than being caught and changed to INTERNAL.
    context.abort.assert_called_once()
    use_case.classify.assert_not_called()


@pytest.mark.parametrize("cancelled", [False, True])
def test_rpc_ending_during_region_validation_skips_model_and_releases_slot(
    cancelled, monkeypatch, request_message, classifier
) -> None:
    from infra.grpc import server as module

    entered = threading.Event()
    release = threading.Event()
    request_ended = threading.Event()
    handler_finished = threading.Event()
    original_validate = module.validate_regions
    original_handler = module.SigLIP2Servicer.ClassifyRegions

    def blocking_validation(request, size):
        entered.set()
        assert release.wait(timeout=5)
        original_validate(request, size)

    def tracked_handler(self, request, context):
        context.add_callback(request_ended.set)
        try:
            return original_handler(self, request, context)
        finally:
            handler_finished.set()

    monkeypatch.setattr(module, "validate_regions", blocking_validation)
    monkeypatch.setattr(module.SigLIP2Servicer, "ClassifyRegions", tracked_handler)
    server = SigLIP2Server(
        ClassifyRegionsUseCase(classifier), ServerConfig(port=0, shutdown_grace_seconds=0)
    )
    server.start()
    try:
        with grpc.insecure_channel(f"127.0.0.1:{server.port}") as channel:
            grpc.channel_ready_future(channel).result(timeout=5)
            stub = siglip2_pb2_grpc.SigLIP2ServiceStub(channel)
            future = stub.ClassifyRegions.future(request_message, timeout=5 if cancelled else 1)
            assert entered.wait(timeout=3)
            if cancelled:
                assert future.cancel()
                with pytest.raises(grpc.FutureCancelledError):
                    future.result(timeout=3)
            else:
                with pytest.raises(grpc.RpcError) as caught:
                    future.result(timeout=3)
                assert caught.value.code() == grpc.StatusCode.DEADLINE_EXCEEDED
            assert request_ended.wait(timeout=3)
            release.set()
            assert handler_finished.wait(timeout=3)
            classifier.predict.assert_not_called()

            # The abandoned request must not retain the only inference slot.
            response = stub.ClassifyRegions(request_message, timeout=5)
            assert len(response.results) == 2
            classifier.predict.assert_called_once()
    finally:
        release.set()
        server.stop()
