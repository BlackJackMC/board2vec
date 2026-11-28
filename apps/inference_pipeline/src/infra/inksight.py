import os
from collections.abc import Sequence
import uuid

import grpc

from app.dtos.vectorization import RegionVectorizationDTO, VectorizationResultDTO
from app.interfaces.svg_model import SvgModelGateway
from infra.grpc.generated import inksight_pb2, inksight_pb2_grpc
from infra.grpc.mappers import to_proto_bounding_box
from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board

DEFAULT_HANDWRITING_SVG_SERVICE_URL = "localhost:50053"
DEFAULT_MAX_MESSAGE_BYTES = 64 * 1024 * 1024
DEFAULT_MAX_REGIONS_PER_REQUEST = 64


class InkSightModel(SvgModelGateway):
    def __init__(
        self,
        target: str | None = None,
        *,
        channel: grpc.Channel | None = None,
        timeout: float | None = None,
        max_message_bytes: int = DEFAULT_MAX_MESSAGE_BYTES,
        max_regions_per_request: int = DEFAULT_MAX_REGIONS_PER_REQUEST,
    ) -> None:
        self.target = target or os.getenv(
            "HANDWRITING_SVG_SERVICE_URL",
            DEFAULT_HANDWRITING_SVG_SERVICE_URL,
        )
        self.timeout = (
            float(timeout)
            if timeout is not None
            else float(os.getenv("INKSIGHT_GRPC_TIMEOUT_SECONDS", "600.0"))
        )
        self.max_regions_per_request = max(1, int(max_regions_per_request))
        self._owns_channel = channel is None
        self._channel = channel or grpc.insecure_channel(
            self.target,
            options=[
                ("grpc.max_send_message_length", max_message_bytes),
                ("grpc.max_receive_message_length", max_message_bytes),
            ],
        )
        self._stub = inksight_pb2_grpc.InkSightServiceStub(self._channel)

    def predict(
        self,
        board: Board,
        bounding_box: Sequence[BoundingBox],
        *,
        task_id: str | None = None,
    ) -> VectorizationResultDTO:
        if not bounding_box:
            return VectorizationResultDTO(results=())

        if not board.id:
            raise ValueError("Board id is required for InkSight vectorization")

        all_results: list[RegionVectorizationDTO] = []
        for start in range(0, len(bounding_box), self.max_regions_per_request):
            chunk = bounding_box[start : start + self.max_regions_per_request]
            all_results.extend(self._predict_chunk(board.id, chunk))

        return VectorizationResultDTO(results=tuple(all_results))

    def _predict_chunk(
        self,
        board_id: str,
        bounding_box: Sequence[BoundingBox],
    ) -> list[RegionVectorizationDTO]:
        expected_ids = [str(uuid.uuid4()) for _ in bounding_box]
        request = inksight_pb2.VectorizeRequest(
            image_id=board_id,
            regions=[
                inksight_pb2.HandwritingRegion(
                    region_id=region_id,
                    bounding_box=to_proto_bounding_box(box),
                )
                for region_id, box in zip(expected_ids, bounding_box, strict=True)
            ],
        )

        response = self._stub.Vectorize(request, timeout=self.timeout)
        if len(response.results) != len(bounding_box):
            raise RuntimeError(
                f"InkSight returned {len(response.results)} SVGs for {len(bounding_box)} regions"
            )

        by_region_id = {
            item.region_id: RegionVectorizationDTO(region_id=item.region_id, svg=item.svg)
            for item in response.results
        }
        if len(by_region_id) == len(expected_ids) and all(
            region_id in by_region_id for region_id in expected_ids
        ):
            return [by_region_id[region_id] for region_id in expected_ids]
        return [
            RegionVectorizationDTO(region_id=item.region_id, svg=item.svg)
            for item in response.results
        ]

    def close(self) -> None:
        if self._owns_channel:
            self._channel.close()

    def __enter__(self) -> "InkSightModel":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
