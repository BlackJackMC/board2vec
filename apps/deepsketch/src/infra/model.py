from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from packages.domain.bounding_box import Point
from packages.domain.entities import Board

from app.interfaces.ports import VectorizationGateway
from infra.geometry import (
    decode_board_image,
    prepare_region,
    render_polylines_svg,
    render_svg,
    transform_lines_to_board,
)
from infra.simplify import simplify_segments
from infra.vendor.checkpoints import (
    load_checkpoint_ndc,
    load_checkpoint_udf,
)
from infra.vendor.ndc_tools import (
    init_base_coord,
    map_to_lines,
    pre_to_map,
)

MAX_DECODED_PIXELS = 25_000_000


def resolve_device(device_name: str) -> torch.device:
    if not device_name or not device_name.strip():
        raise ValueError("Device name must not be empty")

    device = torch.device(device_name.strip())
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"CUDA device '{device_name}' requested, but CUDA is not available"
            )
        index = 0 if device.index is None else device.index
        if not 0 <= index < torch.cuda.device_count():
            raise RuntimeError(
                f"CUDA device index {index} out of range "
                f"(available: {torch.cuda.device_count()})"
            )
    return device


class DeepSketchModel(VectorizationGateway):
    def __init__(
        self,
        udf_weights: Path,
        ndc_weights: Path,
        device: str,
        max_size: int = 512,
        rdp_tolerance: float = 1.0,
    ) -> None:
        if max_size < 8:
            raise ValueError("max_size must be at least 8")
        if rdp_tolerance < 0.0:
            raise ValueError("rdp_tolerance must be non-negative")

        udf_path = Path(udf_weights)
        ndc_path = Path(ndc_weights)
        if not udf_path.is_file():
            raise FileNotFoundError(f"UDF weights not found: {udf_path}")
        if not ndc_path.is_file():
            raise FileNotFoundError(f"NDC weights not found: {ndc_path}")

        self.device = resolve_device(device)
        self.max_size = max_size
        self.rdp_tolerance = rdp_tolerance

        self.udf_model, self.udf_args = load_checkpoint_udf(str(udf_path))
        self.ndc_model, self.ndc_args = load_checkpoint_ndc(str(ndc_path))

        self.udf_model = self.udf_model.to(self.device).eval()
        self.ndc_model = self.ndc_model.to(self.device).eval()
        self.ndc_model.device = self.device

    def predict_lines(self, tensor: torch.Tensor, refine: bool) -> np.ndarray:
        with torch.inference_mode():
            udf, _ = self.udf_model.forward_with_downscale_outs(tensor)
            udf = (udf * self.udf_args.dist_clip).clamp(0, self.ndc_args.dist_clip)
            udf = udf / self.ndc_args.dist_clip

            grid_size = [0.5] if self.udf_args.up_scale else [1]
            base = init_base_coord(udf[..., :-1, :-1], tensor.device, grid_size)
            edges, points = self.ndc_model(udf, grid_size)
            points = (points + base)[0].permute(1, 2, 0).cpu().numpy()
            edges = edges.permute(0, 2, 3, 1)[0, :, :, :-1]
            edge_x, edge_y, _ = pre_to_map(edges)
            edge_map = torch.stack((edge_x, edge_y), dim=-1).cpu().numpy()

        lines, _, _, _ = map_to_lines(edge_map, points, refine=refine)
        return lines.reshape(-1, 2, 2)

    def predict(
        self,
        board: Board,
        regions: Sequence[Sequence[Point]],
        refine: bool,
        rdp: bool,
    ) -> Sequence[str]:
        if not regions:
            return []

        image = decode_board_image(board.data, MAX_DECODED_PIXELS)
        board_size = (image.shape[1], image.shape[0])
        prepared = [
            prepare_region(image, corners, self.max_size) for corners in regions
        ]

        svgs: list[str] = []
        for normalized, inverse, region_size in prepared:
            tensor = torch.from_numpy(normalized).unsqueeze(0).unsqueeze(0)
            tensor = tensor.to(self.device)
            lines = self.predict_lines(tensor, refine=refine)
            segments = transform_lines_to_board(lines, inverse, region_size)
            if rdp:
                polylines = simplify_segments(segments, self.rdp_tolerance)
                svgs.append(render_polylines_svg(polylines, board_size))
            else:
                svgs.append(render_svg(segments, board_size))
        return svgs
