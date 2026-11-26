from abc import ABC, abstractmethod

from packages.domain.entities import Board


class ImageRetrieverGateway(ABC):
    @abstractmethod
    def retrieve(self, image_id: str) -> Board:
        raise NotImplementedError
