import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

def read_timings(path):
    timings = {}
    if path is None:
        return timings
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            filename = row["filename"].replace("\\", "/")
            key = Path(filename).with_suffix(".svg").as_posix()
            if key in timings:
                raise ValueError(f"Duplicate timing key: {key}; provide one benchmark run")
            timings[key] = row
    return timings


def add_timing(row, timing, has_performance_file):
    if has_performance_file:
        row["latency_status"] = "missing_timing"
    if not timing:
        return
    row["latency_status"] = timing["status"]
    if timing["status"] not in ("ok", "success", "completed"):
        return
    if row["status"] != "ok":
        return
    if int(timing["svg_bytes"]) != row["pred_svg_bytes"]:
        row["latency_status"] = "svg_size_mismatch"
        return
    row["latency_s"] = float(timing["elapsed_s"])


def write_csv(path, rows):
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize_metrics(rows):
    good_rows = []
    numeric_fields = set()
    for row in rows:
        if row["status"] != "ok":
            continue
        good_rows.append(row)
        for key, value in row.items():
            if key in ("svg_valid", "prediction_present"):
                continue
            if isinstance(value, (int, float)):
                numeric_fields.add(key)

    summary_rows = []
    for key in sorted(numeric_fields):
        values = []
        for row in good_rows:
            value = row.get(key)
            if value is not None and np.isfinite(value):
                values.append(float(value))
        if not values:
            continue
        summary_rows.append({
            "metric": key,
            "n": len(values),
            "mean": np.mean(values),
            "median": np.median(values),
            "std": np.std(values),
            "min": min(values),
            "max": max(values),
        })
    return summary_rows


def write_reports(rows, args):
    write_csv(args.output / "per_keyframe.csv", rows)
    write_csv(args.output / "summary.csv", summarize_metrics(rows))

    status_counts = Counter()
    valid_count = 0
    present_count = 0
    for row in rows:
        status_counts[row["status"]] += 1
        valid_count += row["svg_valid"]
        present_count += row["prediction_present"]

    settings = {}
    for key, value in vars(args).items():
        if isinstance(value, Path):
            value = str(value)
        settings[key] = value

    summary = {
        "selected_gt": len(rows),
        "status_counts": dict(status_counts),
        "valid_svg_count": valid_count,
        "prediction_present_count": present_count,
        "settings": settings,
    }
    text = json.dumps(summary, indent=2, ensure_ascii=False)
    (args.output / "summary.json").write_text(text, encoding="utf-8")
    return summary
