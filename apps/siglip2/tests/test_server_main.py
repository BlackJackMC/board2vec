import sys
from types import ModuleType
from unittest.mock import Mock

import main as entrypoint
from domain.classification import ClassifyRegionsRequest, Region

from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board
from packages.domain.region_type import RegionType


def test_factory_wires_the_existing_model_through_the_scored_adapter(monkeypatch) -> None:
    module = ModuleType("infra.SigLIP2")
    model = Mock()
    model.predict.return_value = ([RegionType.HANDWRITING], [[1.0, 0.0]])
    model_factory = Mock(return_value=model)
    monkeypatch.setattr(module, "SigLIP2", model_factory, raising=False)
    monkeypatch.setitem(sys.modules, "infra.SigLIP2", module)

    use_case = entrypoint.create_use_case()
    request = ClassifyRegionsRequest(
        Board(None, b"image", "png"), [Region("r1", BoundingBox.from_xyxy(0, 0, 10, 10))]
    )
    response = use_case.classify(request)

    model_factory.assert_called_once_with()
    model.predict.assert_called_once_with(
        request.board, [request.regions[0].bounding_box], return_probs=True
    )
    assert response.results[0].region_id == "r1"
    assert response.results[0].label is RegionType.HANDWRITING


def test_main_loads_use_case_once_before_server_start(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["siglip2-server"])
    shutdown = Mock()
    shutdown.is_set.return_value = False
    monkeypatch.setattr(entrypoint.threading, "Event", Mock(return_value=shutdown))
    monkeypatch.setattr(entrypoint.signal, "signal", Mock())
    create_use_case = Mock()
    monkeypatch.setattr(entrypoint, "create_use_case", create_use_case)
    server_factory = Mock()
    monkeypatch.setattr(entrypoint, "SigLIP2Server", server_factory)
    order = Mock()
    order.attach_mock(create_use_case, "model")
    order.attach_mock(server_factory, "server")

    assert entrypoint.main() == 0

    create_use_case.assert_called_once_with()
    assert order.mock_calls[0][0] == "model"
    assert order.mock_calls[1][0] == "server"
    server_factory.return_value.start.assert_called_once_with()
    server_factory.return_value.stop.assert_called_once_with()
    shutdown.wait.assert_called_once_with()


def test_startup_model_failure_does_not_start_server(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["siglip2-server"])
    monkeypatch.setattr(entrypoint.signal, "signal", Mock())
    monkeypatch.setattr(
        entrypoint, "create_use_case", Mock(side_effect=RuntimeError("load failed"))
    )
    server_factory = Mock()
    monkeypatch.setattr(entrypoint, "SigLIP2Server", server_factory)

    assert entrypoint.main() == 1

    server_factory.assert_not_called()


def test_invalid_config_does_not_load_model(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["siglip2-server"])
    monkeypatch.setattr(entrypoint.signal, "signal", Mock())
    monkeypatch.setenv("SIGLIP2_PORT", "invalid")
    factory = Mock()
    monkeypatch.setattr(entrypoint, "create_use_case", factory)

    assert entrypoint.main() == 1

    factory.assert_not_called()


def test_main_injects_configured_cdn_reader_into_resolver(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["siglip2-server"])
    shutdown = Mock()
    shutdown.is_set.return_value = False
    monkeypatch.setattr(entrypoint.threading, "Event", Mock(return_value=shutdown))
    monkeypatch.setattr(entrypoint.signal, "signal", Mock())
    monkeypatch.setattr(entrypoint, "create_use_case", Mock())
    config = Mock()
    monkeypatch.setattr(entrypoint.CdnConfig, "from_env", Mock(return_value=config))
    reader_factory = Mock()
    resolver_factory = Mock()
    server_factory = Mock()
    monkeypatch.setattr(entrypoint, "GarageImageReader", reader_factory)
    monkeypatch.setattr(entrypoint, "ResolveBoard", resolver_factory)
    monkeypatch.setattr(entrypoint, "SigLIP2Server", server_factory)

    assert entrypoint.main() == 0

    reader_factory.assert_called_once_with(config)
    resolver_factory.assert_called_once_with(reader_factory.return_value)
    assert server_factory.call_args.kwargs["board_resolver"] is resolver_factory.return_value


def test_invalid_cdn_configuration_fails_before_loading_model(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["siglip2-server"])
    monkeypatch.setattr(entrypoint.signal, "signal", Mock())
    monkeypatch.setattr(
        entrypoint.CdnConfig, "from_env", Mock(side_effect=ValueError("bad CDN config"))
    )
    factory = Mock()
    monkeypatch.setattr(entrypoint, "create_use_case", factory)

    assert entrypoint.main() == 1

    factory.assert_not_called()
