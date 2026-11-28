import os
import uuid
from collections.abc import Sequence

import grpc

from app.dtos.vectorization import RegionVectorizationDTO, VectorizationResultDTO
from app.interfaces.svg_model import SvgModelGateway
from infra.grpc.generated import deepsketch_pb2, deepsketch_pb2_grpc
from infra.grpc.mappers import to_proto_board, to_proto_bounding_box
from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board

DEFAULT_SKETCH_SVG_SERVICE_URL = "localhost:50054"
DEFAULT_MAX_MESSAGE_BYTES = 64 * 1024 * 1024


class DeepSketchModel(SvgModelGateway):
    def __init__(
        self,
        target: str | None = None,
        *,
        channel: grpc.Channel | None = None,
        refine: bool | None = None,
        rdp: bool | None = None,
        timeout: float | None = None,
        max_message_bytes: int = DEFAULT_MAX_MESSAGE_BYTES,
    ) -> None:
        self.target = target or os.getenv(
            "SKETCH_SVG_SERVICE_URL",
            DEFAULT_SKETCH_SVG_SERVICE_URL,
        )
        self.refine = refine
        self.rdp = rdp
        self.timeout = (
            float(timeout)
            if timeout is not None
            else float(os.getenv("DEEPSKETCH_GRPC_TIMEOUT_SECONDS", "600.0"))
        )
        self._owns_channel = channel is None
        self._channel = channel or grpc.insecure_channel(
            self.target,
            options=[
                ("grpc.max_send_message_length", max_message_bytes),
                ("grpc.max_receive_message_length", max_message_bytes),
            ],
        )
        self._stub = deepsketch_pb2_grpc.DeepSketchServiceStub(self._channel)

    def predict(
        self,
        board: Board,
        bounding_box: Sequence[BoundingBox],
        *,
        task_id: str | None = None,
    ) -> VectorizationResultDTO:
        if not bounding_box:
            return VectorizationResultDTO(results=())

        expected_ids = [str(index) for index in range(len(bounding_box))]
        request_id = str(uuid.uuid4())

        options_kwargs: dict[str, bool] = {}
        if self.refine is not None:
            options_kwargs["refine"] = self.refine
        if self.rdp is not None:
            options_kwargs["rdp"] = self.rdp

        request = deepsketch_pb2.VectorizeBatchRequest(
            request_id=request_id,
            task_id=task_id or "",
            board=to_proto_board(board),
            regions=[
                deepsketch_pb2.SketchRegion(
                    region_id=region_id,
                    bounding_box=to_proto_bounding_box(box),
                )
                for region_id, box in zip(expected_ids, bounding_box, strict=True)
            ],
            options=deepsketch_pb2.VectorizationOptions(**options_kwargs),
        )

        response = self._stub.VectorizeBatch(request, timeout=self.timeout)
        if len(response.results) != len(bounding_box):
            raise RuntimeError(
                f"DeepSketch returned {len(response.results)} SVGs for {len(bounding_box)} regions"
            )

        by_region_id = {
            item.region_id: RegionVectorizationDTO(region_id=item.region_id, svg=item.svg)
            for item in response.results
        }
        if len(by_region_id) == len(expected_ids) and all(
            region_id in by_region_id for region_id in expected_ids
        ):
            ordered_results = tuple(by_region_id[region_id] for region_id in expected_ids)
        else:
            ordered_results = tuple(
                RegionVectorizationDTO(region_id=item.region_id, svg=item.svg)
                for item in response.results
            )

        return VectorizationResultDTO(
            request_id=response.request_id or request_id,
            results=ordered_results,
        )

    def close(self) -> None:
        if self._owns_channel:
            self._channel.close()

    def __enter__(self) -> "DeepSketchModel":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
