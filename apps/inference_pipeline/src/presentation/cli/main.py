import argparse
from contextlib import ExitStack
import json
from pathlib import Path

from dotenv import load_dotenv

from app.use_cases.vectorize_board import VectorizeBoardUseCase
from infra.craft import CraftDetector
from infra.deepsketch import DeepSketchModel
from infra.inksight import InkSightModel
from infra.openCV_rectifier import OpenCVRectifier
from infra.SigLIP2 import SigLIP2
from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board
from packages.domain.region_type import RegionType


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
        "--output",
        type=Path,
        required=True,
        help="New directory for output files.",
    )

    return parser


def main(
    vectorize_use_case: VectorizeBoardUseCase,
    args: argparse.Namespace,
    parser: argparse.ArgumentParser | None = None,
) -> int:
    try:
        board = Board(
            id=args.input.stem,
            data=args.input.read_bytes(),
            extension=args.input.suffix,
        )

        polygon_data = json.loads(
            args.polygon.read_text(encoding="utf-8"),
        )
        raw_points = (
            polygon_data.get("board_obb") or polygon_data["polygon"]
            if isinstance(polygon_data, dict)
            else polygon_data
        )
        polygon = BoundingBox(
            [
                (point["x"], point["y"]) if isinstance(point, dict) else (point[0], point[1])
                for point in raw_points
            ]
        )

        args.output.mkdir(
            parents=True,
            exist_ok=True,
        )

        svg = vectorize_use_case.execute(board=board, polygon=polygon)

        svg_path = args.output / f"{args.input.stem}.svg"
        svg_path.write_text(svg, encoding="utf-8")

    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        if parser is not None:
            parser.exit(
                status=1,
                message=f"Error: {error}\n",
            )
        raise

    print(f"SVG saved to: {svg_path}")
    return 0


if __name__ == "__main__":
    load_dotenv()
    parser = create_parser()
    args = parser.parse_args()

    with ExitStack() as stack:
        rectifier = OpenCVRectifier()
        detector = stack.enter_context(CraftDetector())
        classifier = stack.enter_context(SigLIP2())
        vectorizers = {
            RegionType.HANDWRITING: stack.enter_context(InkSightModel()),
            RegionType.SKETCH: stack.enter_context(DeepSketchModel()),
        }

        vectorize_use_case = VectorizeBoardUseCase(
            rectifier=rectifier,
            detector=detector,
            classifier=classifier,
            vectorizers=vectorizers,
        )

        main(vectorize_use_case=vectorize_use_case, args=args, parser=parser)
