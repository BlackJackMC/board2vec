import os
from collections.abc import Sequence

import grpc

from app.dtos.classification import (
    ClassificationResultDTO,
    ClassificationScoresDTO,
    RegionClassificationDTO,
)
from app.interfaces.classification_model import ClassificationModelGateway
from infra.grpc.generated import siglip2_pb2, siglip2_pb2_grpc
from infra.grpc.mappers import (
    from_proto_region_type,
    to_proto_board,
    to_proto_bounding_box,
)
from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board

DEFAULT_CLASSIFICATION_SERVICE_URL = "localhost:50052"
DEFAULT_MAX_MESSAGE_BYTES = 64 * 1024 * 1024


class SigLIP2(ClassificationModelGateway):
    def __init__(
        self,
        target: str | None = None,
        *,
        channel: grpc.Channel | None = None,
        timeout: float | None = None,
        max_message_bytes: int = DEFAULT_MAX_MESSAGE_BYTES,
    ) -> None:
        self.target = target or os.getenv(
            "CLASSIFICATION_SERVICE_URL",
            DEFAULT_CLASSIFICATION_SERVICE_URL,
        )
        self.timeout = (
            float(timeout)
            if timeout is not None
            else float(os.getenv("SIGLIP2_GRPC_TIMEOUT_SECONDS", "60.0"))
        )
        self._owns_channel = channel is None
        self._channel = channel or grpc.insecure_channel(
            self.target,
            options=[
                ("grpc.max_send_message_length", max_message_bytes),
                ("grpc.max_receive_message_length", max_message_bytes),
            ],
        )
        self._stub = siglip2_pb2_grpc.SigLIP2ServiceStub(self._channel)

    def predict(
        self,
        board: Board,
        bounding_box: Sequence[BoundingBox],
    ) -> ClassificationResultDTO:
        if not bounding_box:
            return ClassificationResultDTO(results=())

        expected_ids = [str(index) for index in range(len(bounding_box))]
        request = siglip2_pb2.ClassifyRegionsRequest(
            board=to_proto_board(board),
            regions=[
                siglip2_pb2.Region(
                    region_id=region_id,
                    bounding_box=to_proto_bounding_box(box),
                )
                for region_id, box in zip(expected_ids, bounding_box, strict=True)
            ],
        )

        response = self._stub.ClassifyRegions(request, timeout=self.timeout)
        if len(response.results) != len(bounding_box):
            raise RuntimeError(
                f"SigLIP2 returned {len(response.results)} results for {len(bounding_box)} regions"
            )

        by_region_id: dict[str, RegionClassificationDTO] = {}
        ordered_fallback: list[RegionClassificationDTO] = []

        for index, item in enumerate(response.results):
            if not item.HasField("label"):
                raise RuntimeError(f"SigLIP2 result at index {index} is missing a label")

            scores: ClassificationScoresDTO | None = None
            if item.HasField("scores"):
                scores = ClassificationScoresDTO(
                    handwriting=item.scores.handwriting if item.scores.HasField("handwriting") else None,
                    sketch=item.scores.sketch if item.scores.HasField("sketch") else None,
                )

            region_id = item.region_id if item.HasField("region_id") else expected_ids[index]
            dto = RegionClassificationDTO(
                region_id=region_id,
                label=from_proto_region_type(item.label),
                scores=scores,
            )
            ordered_fallback.append(dto)
            if item.HasField("region_id"):
                by_region_id[item.region_id] = dto

        if len(by_region_id) == len(expected_ids) and all(
            region_id in by_region_id for region_id in expected_ids
        ):
            ordered_results = tuple(by_region_id[region_id] for region_id in expected_ids)
        else:
            ordered_results = tuple(ordered_fallback)

        return ClassificationResultDTO(results=ordered_results)

    def close(self) -> None:
        if self._owns_channel:
            self._channel.close()

    def __enter__(self) -> "SigLIP2":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
