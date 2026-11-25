from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class EventPublishResultDTO:
    exchange: str
    routing_key: str
    trace_id: str
    board_id: str
    event_type: str
