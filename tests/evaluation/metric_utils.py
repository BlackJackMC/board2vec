import numpy as np
from scipy.spatial import cKDTree


def harmonic(precision, recall):
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def distances(pred_points, gt_points):
    if len(pred_points) == 0 or len(gt_points) == 0:
        pred_distances = np.full(len(pred_points), np.inf)
        gt_distances = np.full(len(gt_points), np.inf)
        return pred_distances, gt_distances

    gt_tree = cKDTree(gt_points)
    pred_tree = cKDTree(pred_points)
    pred_distances = gt_tree.query(pred_points)[0]
    gt_distances = pred_tree.query(gt_points)[0]
    return pred_distances, gt_distances


def coverage_score(point_distances, tolerance, other_count):
    if len(point_distances) == 0:
        if other_count == 0:
            return 1.0
        return 0.0
    return float(np.mean(point_distances <= tolerance))


def precision_recall(pred_points, gt_points, tolerance):
    pred_distances, gt_distances = distances(pred_points, gt_points)
    precision = coverage_score(pred_distances, tolerance, len(gt_points))
    recall = coverage_score(gt_distances, tolerance, len(pred_points))
    return precision, recall, harmonic(precision, recall)
