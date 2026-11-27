from pathlib import Path

from app.interfaces.image_retriever import ImageRetrieverGateway
from packages.domain.entities import Board


class MockImageRetriever(ImageRetrieverGateway):
    def __init__(self) -> None:
        fixture = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "craft_sample.png"
        self._image_data = fixture.read_bytes()

    def retrieve(self, image_id: str) -> Board:
        if image_id != "smoke_test_image_id":
            raise FileNotFoundError(f"Image '{image_id}' was not found.")

        return Board(
            id=image_id,
            data=self._image_data,
            extension=".png",
        )
