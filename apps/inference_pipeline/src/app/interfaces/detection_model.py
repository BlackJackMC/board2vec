from abc import ABC, abstractmethod

from app.dtos.detection import DetectionResultDTO
from packages.domain.entities import Board


class DetectionModelGateway(ABC):
    @abstractmethod
    def predict(self, board: Board) -> DetectionResultDTO:
        raise NotImplementedError
