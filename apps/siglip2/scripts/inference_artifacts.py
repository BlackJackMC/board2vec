import io
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board
from packages.domain.region_type import RegionType


@dataclass
class InferenceSample:
    board: Board
    boxes: list[BoundingBox]
    image_path: Path
    regions_path: Path

def load_sample(dataset_root: Path, sample: str) -> InferenceSample:
    parts = sample.split("/")
    if len(parts) != 2 or any(part in ("", ".", "..") for part in parts):
        raise ValueError("Sample must have the form video_id/frame_id, without an extension.")
    video_id, frame_id = parts
    root = dataset_root.expanduser().resolve()
    image_path = root / "keyframes" / video_id / f"{frame_id}.png"
    regions_path = root / "aabb" / video_id / f"{frame_id}.json"
    entries = json.loads(regions_path.read_text(encoding="utf-8"))["boxes"]
    boxes = [
        BoundingBox.from_xyxy(
            entry["x"], entry["y"], entry["x"] + entry["w"], entry["y"] + entry["h"]
        )
        for entry in entries
    ]
    if not boxes:
        raise ValueError("Inference artifact test needs at least one input region.")
    board = Board(f"{video_id}_{frame_id}", image_path.read_bytes(), ".png")
    return InferenceSample(board, boxes, image_path, regions_path)


def write_artifacts(
    sample: InferenceSample,
    labels: Sequence[RegionType],
    scores: Sequence[Sequence[float]],
    output_root: Path,
    *,
    model_id: str,
    device: str,
    model_load_seconds: float,
    inference_seconds: float,
) -> Path:
    if len(labels) != len(sample.boxes) or len(scores) != len(sample.boxes):
        raise ValueError("Prediction count must match the number of input regions.")
    for label, pair in zip(labels, scores, strict=True):
        if not isinstance(label, RegionType):
            raise TypeError("Prediction label must be a shared RegionType.")
        if len(pair) != 2 or not all(math.isfinite(score) for score in pair):
            raise ValueError("Each prediction needs two finite scores.")

    with Image.open(io.BytesIO(sample.board.data)) as source:
        image = source.convert("RGB")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=16)
    colors = {RegionType.HANDWRITING: (0, 150, 0), RegionType.SKETCH: (220, 70, 0)}
    results = []
    for index, (box, label, pair) in enumerate(zip(sample.boxes, labels, scores, strict=True)):
        handwriting, sketch = map(float, pair)
        results.append(
            {
                "region_id": str(index),
                "bounding_box": {"corners": [{"x": x, "y": y} for x, y in box.corners]},
                "label": label.name,
                "scores": {"handwriting": handwriting, "sketch": sketch},
            }
        )
        color = colors[label]
        draw.line([*box.corners, box.corners[0]], fill=color, width=3)
        text = f"#{index} {label.name} H:{handwriting:.3f} S:{sketch:.3f}"
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        x = max(0, min(round(min(point[0] for point in box.corners)), image.width - right - 6))
        y = max(
            0,
            min(
                round(min(point[1] for point in box.corners)) - bottom - 8,
                image.height - bottom - 4,
            ),
        )
        draw.rectangle((x, y, x + right - left + 6, y + bottom - top + 6), fill=color)
        draw.text((x + 3 - left, y + 3 - top), text, font=font, fill="white")

    report = {
        "board_id": sample.board.id,
        "model_id": model_id,
        "device": device,
        "source_image": str(sample.image_path),
        "source_regions": str(sample.regions_path),
        "region_id_source": "original_array_index",
        "image_size": {"width": image.width, "height": image.height},
        "model_load_seconds": model_load_seconds,
        "inference_seconds": inference_seconds,
        "results": results,
    }
    report_json = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    output = (
        output_root.expanduser().resolve() / sample.image_path.parent.name / sample.image_path.stem
    )
    output.mkdir(parents=True, exist_ok=True)
    (output / "input.png").write_bytes(sample.board.data)
    image.save(output / "predictions.png")
    (output / "predictions.json").write_text(report_json + "\n", encoding="utf-8")
    return output
