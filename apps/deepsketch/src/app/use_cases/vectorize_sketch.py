from collections.abc import Sequence
from dataclasses import replace

from packages.domain.bounding_box import Point
from packages.domain.entities import Board

from app.interfaces.ports import (
    ImageReader,
    ImageStoreUnavailableError,
    VectorizationGateway,
)


class VectorizeSketchUseCase:
    def __init__(
        self,
        gateway: VectorizationGateway,
        image_reader: ImageReader | None = None,
    ) -> None:
        self.gateway = gateway
        self.image_reader = image_reader

    def _resolve_board(self, board: Board) -> Board:
        if board.data:
            return board
        if not board.id or not board.id.strip():
            raise ValueError("Board requires image bytes or a non-empty board.id")
        if self.image_reader is None:
            raise ImageStoreUnavailableError(
                "CDN image retrieval is not configured"
            )

        data = self.image_reader.read(board.id.strip(), board.extension or ".png")
        if not data:
            raise ValueError("CDN returned empty image data")
        return replace(board, data=data)

    def execute(
        self,
        board: Board,
        regions: Sequence[Sequence[Point]],
        refine: bool = True,
        rdp: bool = False,
    ) -> list[str]:
        if not regions:
            return []

        resolved_board = self._resolve_board(board)
        svgs = list(
            self.gateway.predict(
                board=resolved_board,
                regions=regions,
                refine=refine,
                rdp=rdp,
            )
        )
        if len(svgs) != len(regions):
            raise RuntimeError(
                f"Expected {len(regions)} SVGs from gateway, got {len(svgs)}"
            )
        return svgs
