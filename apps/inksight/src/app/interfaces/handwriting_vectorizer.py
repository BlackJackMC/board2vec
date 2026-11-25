from abc import ABC, abstractmethod
from collections.abc import Sequence

from packages.domain.bounding_box import BoundingBox

class HandwritingVectorizerGateway(ABC):
    @abstractmethod
    def vectorize(
        self,
        image: bytes,
        boxes: Sequence[BoundingBox]
    ) -> Sequence[str]:
        """Return one SVG per bounding box, in input order."""
        raise NotImplementedError