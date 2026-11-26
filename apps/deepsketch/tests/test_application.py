from collections.abc import Sequence
from pathlib import Path

import pytest

from packages.domain.bounding_box import Point
from packages.domain.entities import Board

from app.interfaces.ports import VectorizationGateway
from app.use_cases.vectorize_sketch import VectorizeSketchUseCase
from config import load_config


class FakeGateway(VectorizationGateway):
    def __init__(self, outputs: Sequence[str]) -> None:
        self.outputs = list(outputs)
        self.calls: list[dict[str, object]] = []

    def predict(
        self,
        board: Board,
        regions: Sequence[Sequence[Point]],
        refine: bool,
        rdp: bool,
    ) -> Sequence[str]:
        self.calls.append(
            {
                "board": board,
                "regions": regions,
                "refine": refine,
                "rdp": rdp,
            }
        )
        return self.outputs


def _sample_board() -> Board:
    return Board(id="board-1", data=b"png-bytes", extension=".png")


def _sample_region() -> tuple[Point, Point, Point, Point]:
    return ((0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0))


def test_application_returns_svgs_and_forwards_arguments():
    gateway = FakeGateway(["<svg id='1'/>", "<svg id='2'/>"])
    app = VectorizeSketchUseCase(gateway=gateway)
    board = _sample_board()
    regions = [_sample_region(), _sample_region()]

    result = app.execute(board=board, regions=regions, refine=False, rdp=True)

    assert result == ["<svg id='1'/>", "<svg id='2'/>"]
    assert len(gateway.calls) == 1
    assert gateway.calls[0]["board"] is board
    assert gateway.calls[0]["regions"] == regions
    assert gateway.calls[0]["refine"] is False
    assert gateway.calls[0]["rdp"] is True


def test_application_short_circuits_empty_regions():
    gateway = FakeGateway(["<svg/>"])
    app = VectorizeSketchUseCase(gateway=gateway)

    result = app.execute(board=_sample_board(), regions=[])

    assert result == []
    assert gateway.calls == []


def test_application_rejects_mismatched_svg_count():
    gateway = FakeGateway(["<svg id='1'/>"])
    app = VectorizeSketchUseCase(gateway=gateway)

    with pytest.raises(RuntimeError, match="Expected 2 SVGs"):
        app.execute(
            board=_sample_board(),
            regions=[_sample_region(), _sample_region()],
        )


def test_load_config_defaults():
    config = load_config({})

    assert config.host == "0.0.0.0"
    assert config.port == 50054
    assert config.device == "cuda:0"
    assert config.udf_weights == Path("data/models/deepsketch/udf_full.pth")
    assert config.ndc_weights == Path("data/models/deepsketch/ndc_full.pth")


def test_load_config_env_overrides():
    config = load_config(
        {
            "DEEPSKETCH_HOST": "127.0.0.1",
            "DEEPSKETCH_PORT": "50099",
            "DEEPSKETCH_DEVICE": "cpu",
        }
    )

    assert config.host == "127.0.0.1"
    assert config.port == 50099
    assert config.device == "cpu"


@pytest.mark.parametrize(
    "env",
    [
        {"DEEPSKETCH_PORT": "0"},
        {"DEEPSKETCH_PORT": "not-an-int"},
        {"DEEPSKETCH_HOST": "   "},
        {"DEEPSKETCH_DEVICE": ""},
    ],
)
def test_load_config_rejects_invalid_values(env: dict[str, str]):
    with pytest.raises(ValueError):
        load_config(env)
