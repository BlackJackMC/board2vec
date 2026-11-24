from abc import ABC, abstractmethod

from domain.classification import ClassifyRegionsRequest, ClassifyRegionsResponse


class ClassifyRegions(ABC):
    @abstractmethod
    def classify(self, request: ClassifyRegionsRequest) -> ClassifyRegionsResponse:
        raise NotImplementedError
