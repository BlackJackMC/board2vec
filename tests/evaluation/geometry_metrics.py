import numpy as np

from metric_utils import distances


def join_points(strokes):
    if not strokes:
        return np.empty((0, 2))
    return np.concatenate(strokes)


def geometry_metrics(pred_strokes, gt_strokes, diagonal):
    pred_points = join_points(pred_strokes)
    gt_points = join_points(gt_strokes)
    if len(pred_points) == 0 or len(gt_points) == 0:
        value = None
        if len(pred_points) == 0 and len(gt_points) == 0:
            value = 0.0
        return {
            "chamfer_px": value,
            "chamfer_normalized": value,
            "hausdorff_px": value,
            "hd95_px": value,
        }

    pred_distances, gt_distances = distances(pred_points, gt_points)
    chamfer = float(pred_distances.mean() + gt_distances.mean())
    hausdorff = float(max(pred_distances.max(), gt_distances.max()))
    pred_hd95 = np.percentile(pred_distances, 95)
    gt_hd95 = np.percentile(gt_distances, 95)
    return {
        "chamfer_px": chamfer,
        "chamfer_normalized": chamfer / diagonal,
        "hausdorff_px": hausdorff,
        "hd95_px": float(max(pred_hd95, gt_hd95)),
    }
