from abc import ABC, abstractmethod


class ImageReader(ABC):
    @abstractmethod
    def read(self, board_id: str, *, timeout_seconds: float | None = None) -> bytes:
        """Read boards/{board_id}.png, respecting the supplied download budget."""
        raise NotImplementedError
