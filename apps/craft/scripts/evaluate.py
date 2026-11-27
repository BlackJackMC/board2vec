import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2
import grpc
import numpy as np

SERVICE_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SERVICE_DIR / "generated"), str(SERVICE_DIR.parents[1])]

import craft_pb2
import craft_pb2_grpc
from packages.domain.bounding_box import BoundingBox


def match_regions(
    predictions: list[np.ndarray],
    references: list[np.ndarray],
    threshold: float,
) -> list[tuple[float, int, int]]:
    predicted_areas = [cv2.contourArea(polygon) for polygon in predictions]
    reference_areas = [cv2.contourArea(polygon) for polygon in references]
    candidates = []
    for pred_index, predicted in enumerate(predictions):
        for ref_index, reference in enumerate(references):
            intersection, _ = cv2.intersectConvexConvex(predicted, reference)
            union = predicted_areas[pred_index] + reference_areas[ref_index] - intersection
            if union > 0 and (iou := intersection / union) >= threshold:
                candidates.append((iou, pred_index, ref_index))

    matched_predictions = set()
    matched_references = set()
    matches = []
    for iou, pred_index, ref_index in sorted(candidates, key=lambda match: -match[0]):
        if pred_index in matched_predictions or ref_index in matched_references:
            continue
        matched_predictions.add(pred_index)
        matched_references.add(ref_index)
        matches.append((iou, pred_index, ref_index))
    return matches


def evaluate(
    annotations: Path,
    output_dir: Path,
    target: str,
    threshold: float,
    repeats: int,
) -> dict:
    sample = json.loads(annotations.read_text(encoding="utf-8"))
    image_path = annotations.parent / sample["image"]
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Unable to decode evaluation image: {image_path}")

    height, width = image.shape[:2]
    labels = sample["regions"]
    references = [np.float32(BoundingBox.from_xyxy(*label["xyxy"]).corners) for label in labels]
    request = craft_pb2.DetectRequest(image_id=sample["image_id"])
    timings = []
    with grpc.insecure_channel(target) as channel:
        detect = craft_pb2_grpc.CraftDetectionServiceStub(channel).Detect
        detect(request, timeout=60)
        for _ in range(repeats):
            start = perf_counter()
            response = detect(request, timeout=60)
            timings.append((perf_counter() - start) * 1000)

    predictions = []
    for box in response.boxes:
        corners = tuple((point.x, point.y) for point in box.corners)
        if BoundingBox(corners).corners != corners or not all(
            0 <= x < width and 0 <= y < height for x, y in corners
        ):
            raise ValueError(f"CRAFT returned invalid corners for the evaluation image: {corners}")
        predictions.append(np.float32(corners))

    matches = match_regions(predictions, references, threshold)
    matched_predictions = {pred_index for _, pred_index, _ in matches}
    totals_by_category = Counter(label["category"] for label in labels)
    matched_by_category = Counter(labels[ref_index]["category"] for _, _, ref_index in matches)
    true_positives = len(matches)
    precision = true_positives / len(predictions) if predictions else 0.0
    recall = true_positives / len(references) if references else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    report = {
        "image_id": sample["image_id"],
        "image_size": [width, height],
        "iou_threshold": threshold,
        "predicted_regions": len(predictions),
        "reference_regions": len(references),
        "true_positives": true_positives,
        "false_positives": len(predictions) - true_positives,
        "false_negatives": len(references) - true_positives,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "categories": {
            category: {
                "matched": matched_by_category[category],
                "total": total,
                "recall": matched_by_category[category] / total,
            }
            for category, total in totals_by_category.items()
        },
        "rpc_latency_ms": {
            "samples": len(timings),
            "median": float(np.median(timings)),
            "p95": float(np.percentile(timings, 95)),
        },
    }

    for polygon in references:
        cv2.polylines(image, [np.rint(polygon).astype(np.int32)], True, (0, 220, 255), 2)
    for index, polygon in enumerate(predictions):
        color = (0, 255, 0) if index in matched_predictions else (50, 80, 255)
        cv2.polylines(image, [np.rint(polygon).astype(np.int32)], True, color, 2)

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not cv2.imwrite(str(output_dir / "overlay.png"), image):
        raise OSError(f"Unable to write overlay in {output_dir}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure CRAFT region detection through gRPC.")
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--annotations", type=Path, default=SERVICE_DIR / "tests/fixtures/whiteboard_regions.json"
    )
    parser.add_argument("--target", default="127.0.0.1:50051")
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--repeats", type=int, default=5)
    options = parser.parse_args()
    if not (0 < options.iou <= 1) or options.repeats < 1:
        parser.error("IoU must be in (0, 1] and repeats must be positive.")
    report = evaluate(
        options.annotations, options.output_dir, options.target, options.iou, options.repeats
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
