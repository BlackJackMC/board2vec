import os

import grpc

from app.dtos.detection import DetectionResultDTO
from app.interfaces.detection_model import DetectionModelGateway
from infra.grpc.generated import craft_pb2, craft_pb2_grpc
from infra.grpc.mappers import from_proto_bounding_box
from packages.domain.entities import Board

DEFAULT_DETECTION_SERVICE_URL = "localhost:50051"
DEFAULT_MAX_MESSAGE_BYTES = 64 * 1024 * 1024


class CraftDetector(DetectionModelGateway):
    def __init__(
        self,
        target: str | None = None,
        *,
        channel: grpc.Channel | None = None,
        timeout: float | None = None,
        max_message_bytes: int = DEFAULT_MAX_MESSAGE_BYTES,
    ) -> None:
        self.target = target or os.getenv("DETECTION_SERVICE_URL", DEFAULT_DETECTION_SERVICE_URL)
        self.timeout = (
            float(timeout)
            if timeout is not None
            else float(os.getenv("CRAFT_GRPC_TIMEOUT_SECONDS", "60.0"))
        )
        self._owns_channel = channel is None
        self._channel = channel or grpc.insecure_channel(
            self.target,
            options=[
                ("grpc.max_send_message_length", max_message_bytes),
                ("grpc.max_receive_message_length", max_message_bytes),
            ],
        )
        self._stub = craft_pb2_grpc.CraftDetectionServiceStub(self._channel)

    def predict(self, board: Board) -> DetectionResultDTO:
        if not board.id:
            raise ValueError("Board id is required for CRAFT detection")

        request = craft_pb2.DetectRequest(image_id=board.id)
        response = self._stub.Detect(request, timeout=self.timeout)
        boxes = tuple(from_proto_bounding_box(proto_box) for proto_box in response.boxes)
        return DetectionResultDTO(boxes=boxes)

    def close(self) -> None:
        if self._owns_channel:
            self._channel.close()

    def __enter__(self) -> "CraftDetector":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
