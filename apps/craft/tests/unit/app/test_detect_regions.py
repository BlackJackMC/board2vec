from unittest.mock import Mock

import pytest

from app.interfaces.detection_model import DetectionModelGateway
from app.interfaces.image_retriever import ImageRetrieverGateway
from app.use_cases.detect_regions import DetectRegions
from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board


@pytest.fixture
def board() -> Board:
    return Board(
        id="image-001",
        data=b"image-data",
        extension="png",
    )


@pytest.fixture
def boxes() -> list[BoundingBox]:
    return [
        BoundingBox.from_xyxy(0, 0, 10, 10),
        BoundingBox.from_xyxy(20, 20, 30, 30),
    ]


def test_detect_regions_retrieves_image_and_predicts(
    board: Board,
    boxes: list[BoundingBox],
) -> None:
    retriever = Mock(spec=ImageRetrieverGateway)
    detector = Mock(spec=DetectionModelGateway)

    retriever.retrieve.return_value = board
    detector.predict.return_value = boxes

    use_case = DetectRegions(
        image_retriever=retriever,
        detector=detector,
    )

    result = use_case.execute("image-001")

    retriever.retrieve.assert_called_once_with("image-001")
    detector.predict.assert_called_once_with(board)
    assert result == boxes


def test_detect_regions_rejects_empty_image_id() -> None:
    retriever = Mock(spec=ImageRetrieverGateway)
    detector = Mock(spec=DetectionModelGateway)

    use_case = DetectRegions(
        image_retriever=retriever,
        detector=detector,
    )

    with pytest.raises(ValueError, match="image_id must not be empty"):
        use_case.execute("   ")

    retriever.retrieve.assert_not_called()
    detector.predict.assert_not_called()


def test_detect_regions_returns_empty_list_when_no_boxes(
    board: Board,
) -> None:
    retriever = Mock(spec=ImageRetrieverGateway)
    detector = Mock(spec=DetectionModelGateway)

    retriever.retrieve.return_value = board
    detector.predict.return_value = []

    use_case = DetectRegions(
        image_retriever=retriever,
        detector=detector,
    )

    result = use_case.execute("image-001")

    assert result == []
    retriever.retrieve.assert_called_once_with("image-001")
    detector.predict.assert_called_once_with(board)
