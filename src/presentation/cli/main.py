import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from app.use_cases.rectify_board import RectifyBoardUseCase
from app.use_cases.vectorize_board import VectorizeBoardUseCase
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
    rectify_use_case: RectifyBoardUseCase,
    vectorize_use_case: VectorizeBoardUseCase,
    argv: Sequence[str] | None = None,
) -> int:
    parser = create_parser()
    args = parser.parse_args(argv)

    try:
        # Read input data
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

        if args.output_dir.exists():
            raise FileExistsError(args.output_dir)

        # Use case 1: rectify.
        rectified_board, size = rectify_use_case.execute(
            board=board,
            polygon=polygon,
        )

        # Use case 2: detect, classify, vectorize, and compose SVG.
        svg = vectorize_use_case.execute(
            board=rectified_board,
            size=size,
        )

        args.output_dir.mkdir(
            parents=True,
            exist_ok=False,
        )

        rectified_path = args.output_dir / "rectified.png"
        rectified_path.write_bytes(rectified_board.data)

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