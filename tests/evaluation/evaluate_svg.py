import argparse
import json
from pathlib import Path

from evaluation_report import add_timing, read_timings, write_reports
from evaluation_runner import evaluate_keyframe


TESTS_DIR = Path(__file__).resolve().parents[1]
INPUT_DIR = TESTS_DIR / "evaluation_input"
OUTPUT_DIR = TESTS_DIR / "evaluation_outputs"


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Compare full-board GT SVGs with pipeline predictions."
    )
    parser.add_argument("--gt", type=Path, default=INPUT_DIR / "gt composed full")
    parser.add_argument("--pred", type=Path, default=INPUT_DIR / "predictions")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "svg_metrics_full")
    parser.add_argument("--threshold", type=int, default=128)
    parser.add_argument("--sample-step", type=float, default=1.0)
    parser.add_argument("--stroke-tolerance", type=float, default=3.0)
    parser.add_argument("--stroke-coverage", type=float, default=0.8)
    parser.add_argument("--performance-csv", type=Path)
    parser.add_argument("--save-overlays", action="store_true")
    args = parser.parse_args()

    if not 0 < args.threshold < 256:
        parser.error("Invalid threshold, sample step, or tolerance")
    if args.sample_step <= 0 or args.stroke_tolerance < 0:
        parser.error("Invalid threshold, sample step, or tolerance")
    if not 0 < args.stroke_coverage <= 1:
        parser.error("Stroke coverage must be in (0, 1]")
    files = sorted(args.gt.glob("*/*.svg"))
    if not files:
        parser.error(f"No GT SVG files in {args.gt}")
    try:
        timings = read_timings(args.performance_csv)
    except ValueError as error:
        parser.error(str(error))
    return args, files, timings


def main():
    args, files, timings = parse_arguments()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, gt_path in enumerate(files, 1):
        relative = gt_path.relative_to(args.gt)
        row = evaluate_keyframe(gt_path, args)
        timing = timings.get(relative.as_posix())
        add_timing(row, timing, args.performance_csv is not None)
        rows.append(row)
        print(f"[{index}/{len(files)}] {relative}: {row['status']}", flush=True)

    summary = write_reports(rows, args)
    print(json.dumps(summary["status_counts"]))
    print(f"Results: {args.output.resolve()}")


if __name__ == "__main__":
    main()
