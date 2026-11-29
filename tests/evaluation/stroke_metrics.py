import numpy as np
from scipy.spatial import cKDTree

from metric_utils import harmonic


def find_candidates(pred_strokes, gt_strokes, tolerance, coverage):
    gt_trees = []
    gt_min = []
    gt_max = []
    for stroke in gt_strokes:
        gt_trees.append(cKDTree(stroke))
        gt_min.append(stroke.min(axis=0))
        gt_max.append(stroke.max(axis=0))
    gt_min = np.array(gt_min).reshape(-1, 2)
    gt_max = np.array(gt_max).reshape(-1, 2)

    candidates = []
    for pred_index, points in enumerate(pred_strokes):
        lower = points.min(axis=0) - tolerance
        upper = points.max(axis=0) + tolerance
        overlap = np.all(gt_max >= lower, axis=1) & np.all(gt_min <= upper, axis=1)
        possible = np.flatnonzero(overlap)
        pred_tree = cKDTree(points)
        for gt_index in possible:
            pred_distances = gt_trees[gt_index].query(points)[0]
            precision = float(np.mean(pred_distances <= tolerance))
            if precision < coverage:
                continue
            gt_distances = pred_tree.query(gt_strokes[gt_index])[0]
            recall = float(np.mean(gt_distances <= tolerance))
            if recall >= coverage:
                score = harmonic(precision, recall)
                candidates.append((-score, pred_index, int(gt_index)))
    candidates.sort()
    return candidates


def match_strokes(candidates):
    used_pred = set()
    used_gt = set()
    pairs = []
    for score, pred_index, gt_index in candidates:
        if pred_index in used_pred or gt_index in used_gt:
            continue
        pairs.append((pred_index, gt_index))
        used_pred.add(pred_index)
        used_gt.add(gt_index)

    duplicates = set()
    for score, pred_index, gt_index in candidates:
        if pred_index not in used_pred and gt_index in used_gt:
            duplicates.add(pred_index)
    return pairs, duplicates


def matched_error(pred_values, gt_values, pairs):
    if not pairs:
        return None
    errors = []
    for pred_index, gt_index in pairs:
        errors.append(abs(pred_values[pred_index] - gt_values[gt_index]))
    return float(np.mean(errors))


def stroke_metrics(pred, gt, tolerance, coverage):
    pred_strokes, pred_lengths, pred_widths, pred_segments = pred
    gt_strokes, gt_lengths, gt_widths, gt_segments = gt
    candidates = find_candidates(pred_strokes, gt_strokes, tolerance, coverage)
    pairs, duplicates = match_strokes(candidates)
    pred_count = len(pred_strokes)
    gt_count = len(gt_strokes)
    missing = gt_count - len(pairs)
    extra = pred_count - len(pairs)

    missing_rate = None
    extra_rate = None
    if gt_count > 0:
        missing_rate = missing / gt_count
        extra_rate = extra / gt_count
    duplicate_rate = 0.0
    if pred_count > 0:
        duplicate_rate = len(duplicates) / pred_count

    return {
        "pred_strokes": pred_count,
        "gt_strokes": gt_count,
        "matched_strokes": len(pairs),
        "missing_strokes": missing,
        "extra_strokes": extra,
        "duplicate_strokes": len(duplicates),
        "missing_stroke_rate": missing_rate,
        "extra_stroke_rate": extra_rate,
        "duplicate_stroke_rate": duplicate_rate,
        "matched_width_mae_px": matched_error(pred_widths, gt_widths, pairs),
        "matched_length_mae_px": matched_error(pred_lengths, gt_lengths, pairs),
        "pred_length_px": float(pred_lengths.sum()),
        "gt_length_px": float(gt_lengths.sum()),
        "total_length_error_px": float(abs(pred_lengths.sum() - gt_lengths.sum())),
        "pred_segments": pred_segments,
        "gt_segments": gt_segments,
    }
