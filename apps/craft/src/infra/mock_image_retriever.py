from app.interfaces.image_retriever import ImageRetrieverGateway
from packages.domain.entities import Board


class MockImageRetriever(ImageRetrieverGateway):
    def retrieve(self, image_id: str) -> Board:
        return Board(
            id=image_id,
            data=b"mock_image_data",
            extension=".png",
        )
