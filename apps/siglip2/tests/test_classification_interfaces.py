from typing import get_type_hints

import pytest

from app.interfaces.classify_regions import ClassifyRegions
from app.interfaces.scored_region_classifier import ScoredRegionClassifier
from domain.classification import ClassifyRegionsRequest, ClassifyRegionsResponse


@pytest.mark.parametrize("port", [ClassifyRegions, ScoredRegionClassifier])
def test_ports_require_an_implementation(port: type) -> None:
    with pytest.raises(TypeError, match="abstract"):
        port()


def test_primary_port_uses_domain_request_and_response() -> None:
    assert get_type_hints(ClassifyRegions.classify) == {
        "request": ClassifyRegionsRequest,
        "return": ClassifyRegionsResponse,
    }
