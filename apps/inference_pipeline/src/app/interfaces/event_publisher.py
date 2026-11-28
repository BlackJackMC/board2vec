from abc import ABC, abstractmethod

from app.dtos.mq import EventPublishResultDTO


class EventPublisherGateway(ABC):
    @abstractmethod
    def publish_task_created(
        self,
        *,
        trace_id: str,
        board_id: str,
    ) -> EventPublishResultDTO:
        raise NotImplementedError

    @abstractmethod
    def publish_task_completed(
        self,
        *,
        trace_id: str,
        board_id: str,
    ) -> EventPublishResultDTO:
        raise NotImplementedError

    @abstractmethod
    def publish_task_failed(
        self,
        *,
        trace_id: str,
        board_id: str,
    ) -> EventPublishResultDTO:
        raise NotImplementedError
