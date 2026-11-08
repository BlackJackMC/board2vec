import argparse
import json
from pathlib import Path


from infra.craft.detector import CraftDetector
from infra.inksight.svg import InkSightModel
from infra.deepsketch.svg import DeepSketchModel
from infra.SigLIP2 import SigLIP2

from app.interfaces.rectify_board import BoardRectifierGateway
from domain.bounding_box import BoundingBox

from app.use_cases.vectorize_board import VectorizeBoardUseCase
from domain.entities import Board
from domain.region_type import RegionType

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
    args
) -> int:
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

        args.output.mkdir(
            parents=True,
            exist_ok=True,
        )

        svg = vectorize_use_case.execute(board=board, polygon=polygon)

        svg_path = args.output_dir / "board.svg"
        svg_path.write_text(svg, encoding="utf-8")

    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        parser.exit(
            status=1,
            message=f"Error: {error}\n",
        )

    print(f"SVG saved to: {svg_path}")
    return 0

if __name__ == "__main__":
    parser = create_parser()
    args = parser.parse_args()

    # Dummy class    
    class TBA(BoardRectifierGateway):
        def rectify(
                self,
                board: Board,
                bounding_box: BoundingBox
            ) -> tuple[Board, tuple[int, int]]:
                return (Board(str(), bytes()), (0, 0))
    
    rectifier = TBA() # ???
    detector = CraftDetector(
        python=None, # TBA
        weights=None, # TBA
    )
    classifier = SigLIP2()
    vectorizer = {
        RegionType.HANDWRITING: InkSightModel(
            python=None, # TBA
            model_path="" # TBA
        ),
        RegionType.SKETCH: DeepSketchModel(
            python=None, # TBA
            udf_weights=None, # TBA
            ndc_weights=None, # TBA
        )
    }
    
    vectorize_use_case = VectorizeBoardUseCase(
        rectifier=rectifier, 
        detector=detector, 
        classifier=classifier, 
        vectorizers=vectorizer,
    )
    
    main(vectorize_use_case=vectorize_use_case, args=args)