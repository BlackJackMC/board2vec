import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from app.interfaces.rectify_board import RectifyBoardUseCaseInterface
from app.interfaces.vectorize_board import VectorizeBoardUseCaseInterface
from domain.entities import Board


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the whiteboard rectification and vectorization pipeline.",
    )

    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to the original image.",
    )
    parser.add_argument(
        "--polygon",
        type=Path,
        required=True,
        help="Path to the polygon JSON file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="New directory for output files.",
    )

    return parser


def main(
    rectify_use_case: RectifyBoardUseCaseInterface,
    vectorize_use_case: VectorizeBoardUseCaseInterface,
    argv: Sequence[str] | None = None,
) -> int:
    parser = create_parser()
    args = parser.parse_args(argv)

    try:
        # Đọc dữ liệu đầu vào.
        board = Board(
            id=args.input.stem,
            data=args.input.read_bytes(),
        )

        polygon_data = json.loads(
            args.polygon.read_text(encoding="utf-8"),
        )
        polygon = (
            polygon_data["polygon"]
            if isinstance(polygon_data, dict)
            else polygon_data
        )

        args.output_dir.mkdir(
            parents=True,
            exist_ok=False,
        )

        # Use case 1: rectify và detect.
        rectified_board, size, boxes = rectify_use_case.execute(
            board=board,
            polygon=polygon,
        )

        rectified_path = args.output_dir / "rectified.png"
        rectified_path.write_bytes(rectified_board.data)

        # Use case 2: classify và vectorize.
        svg = vectorize_use_case.execute(
            board=rectified_board,
            size=size,
            boxes=boxes,
        )

        svg_path = args.output_dir / "board.svg"
        svg_path.write_text(svg, encoding="utf-8")

    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        parser.exit(
            status=1,
            message=f"Error: {error}\n",
        )

    print(f"Rectified image saved to: {rectified_path}")
    print(f"SVG saved to: {svg_path}")
    return 0