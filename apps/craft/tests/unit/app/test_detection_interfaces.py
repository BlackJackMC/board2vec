import pytest

from app.interfaces.detection_model import DetectionModelGateway
from app.interfaces.image_retriever import ImageRetrieverGateway


@pytest.mark.parametrize(
    "port",
    [
        DetectionModelGateway,
        ImageRetrieverGateway,
    ],
)
def test_ports_require_an_implementation(port: type) -> None:
    with pytest.raises(TypeError, match="abstract"):
        port()
