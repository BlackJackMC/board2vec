from abc import ABC, abstractmethod

class ImageStoreGateway(ABC):
    @abstractmethod
    def read(self, image_id: str) -> bytes:
        """Return the contents of the rectified board image."""
        raise NotImplementedError