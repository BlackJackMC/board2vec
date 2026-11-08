from abc import ABC, abstractmethod

from domain.entities import RectificationRequest


class BoardRectifierGateway(ABC):
    @abstractmethod
    def rectify(
        self,
        request: RectificationRequest,
    ) -> tuple[bytes, tuple[int, int]]:
        pass
