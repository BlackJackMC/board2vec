import numpy as np

from geometry_metrics import geometry_metrics
from raster_metrics import raster_metrics
from stroke_metrics import stroke_metrics
from svg_io import render_svg, sample_strokes, save_overlay


def add_svg_info(row, prefix, info):
    for key, value in info.items():
        row[f"{prefix}_{key}"] = value


def evaluate_keyframe(gt_path, args):
    relative = gt_path.relative_to(args.gt)
    pred_path = args.pred / relative
    row = {
        "video": relative.parts[0],
        "keyframe": relative.stem,
        "status": "ok",
        "error": "",
        "prediction_present": int(pred_path.exists()),
        "svg_valid": 0,
        "latency_s": None,
        "latency_status": "not_provided",
    }
    try:
        gt_mask, gt_info = render_svg(gt_path, args.threshold)
        add_svg_info(row, "gt", gt_info)
        if not pred_path.exists():
            row["status"] = "missing_prediction"
            return row

        pred_mask, pred_info = render_svg(pred_path, args.threshold)
        row["svg_valid"] = 1
        add_svg_info(row, "pred", pred_info)
        row.update(raster_metrics(pred_mask, gt_mask, (1, 2, 3, 5)))

        pred_strokes = sample_strokes(pred_path, args.sample_step)
        gt_strokes = sample_strokes(gt_path, args.sample_step)
        height, width = gt_mask.shape
        diagonal = np.hypot(height, width)
        row.update(geometry_metrics(pred_strokes[0], gt_strokes[0], diagonal))
        row.update(stroke_metrics(
            pred_strokes,
            gt_strokes,
            args.stroke_tolerance,
            args.stroke_coverage,
        ))
        row["svg_size_ratio"] = pred_info["svg_bytes"] / gt_info["svg_bytes"]

        if args.save_overlays:
            target = args.output / "overlays" / relative.with_suffix(".png")
            save_overlay(target, pred_mask, gt_mask)
    except Exception as error:
        row["status"] = "evaluation_error"
        row["error"] = f"{type(error).__name__}: {error}"
    return row
