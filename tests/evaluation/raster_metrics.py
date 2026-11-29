import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from metric_utils import coverage_score, harmonic, precision_recall


def pixel_metrics(pred_mask, gt_mask):
    intersection = int((pred_mask & gt_mask).sum())
    union = int((pred_mask | gt_mask).sum())
    pred_count = int(pred_mask.sum())
    gt_count = int(gt_mask.sum())

    precision = float(gt_count == 0)
    if pred_count > 0:
        precision = intersection / pred_count
    recall = float(pred_count == 0)
    if gt_count > 0:
        recall = intersection / gt_count
    iou = 1.0
    if union > 0:
        iou = intersection / union

    return {
        "pixel_iou": iou,
        "pixel_precision": precision,
        "pixel_recall": recall,
        "pixel_f1": harmonic(precision, recall),
    }


def mask_distances(source, target):
    if not target.any():
        return np.full(source.sum(), np.inf)
    distance_map = ndimage.distance_transform_edt(~target)
    return distance_map[source]


def tolerance_metrics(pred_mask, gt_mask, tolerances):
    pred_distances = mask_distances(pred_mask, gt_mask)
    gt_distances = mask_distances(gt_mask, pred_mask)
    result = {}
    for tolerance in tolerances:
        precision = coverage_score(pred_distances, tolerance, gt_mask.sum())
        recall = coverage_score(gt_distances, tolerance, pred_mask.sum())
        result[f"svg_precision_{tolerance}px"] = precision
        result[f"svg_recall_{tolerance}px"] = recall
        result[f"svg_f1_{tolerance}px"] = harmonic(precision, recall)
    return result


def skeleton_overlap(skeleton, mask, other_skeleton):
    if skeleton.any():
        return float(mask[skeleton].mean())
    return float(not other_skeleton.any())


def feature_points(skeleton, feature):
    neighborhood = np.ones((3, 3))
    degree = ndimage.convolve(skeleton.astype(int), neighborhood, mode="constant")
    degree -= skeleton
    if feature == "endpoint":
        mask = skeleton & (degree == 1)
    else:
        mask = skeleton & (degree >= 3)
    labels, count = ndimage.label(mask, neighborhood)
    centers = ndimage.center_of_mass(mask, labels, range(1, count + 1))
    return np.asarray(centers).reshape(-1, 2)


def matched_point_scores(pred_points, gt_points, tolerance):
    if len(pred_points) == 0 or len(gt_points) == 0:
        return precision_recall(pred_points, gt_points, tolerance)

    candidates = cKDTree(gt_points).query_ball_point(pred_points, tolerance)
    rows = []
    columns = []
    for pred_index, gt_indices in enumerate(candidates):
        for gt_index in gt_indices:
            rows.append(pred_index)
            columns.append(gt_index)

    weights = np.ones(len(rows))
    shape = (len(pred_points), len(gt_points))
    graph = csr_matrix((weights, (rows, columns)), shape=shape)
    matches = maximum_bipartite_matching(graph, perm_type="column")
    matched_count = int((matches >= 0).sum())
    precision = matched_count / len(pred_points)
    recall = matched_count / len(gt_points)
    return precision, recall, harmonic(precision, recall)


def topology_metrics(pred_mask, gt_mask):
    pred_skeleton = skeletonize(pred_mask)
    gt_skeleton = skeletonize(gt_mask)
    precision = skeleton_overlap(pred_skeleton, gt_mask, gt_skeleton)
    recall = skeleton_overlap(gt_skeleton, pred_mask, pred_skeleton)
    pred_components = ndimage.label(pred_mask, np.ones((3, 3)))[1]
    gt_components = ndimage.label(gt_mask, np.ones((3, 3)))[1]
    result = {
        "cldice": harmonic(precision, recall),
        "pred_components": pred_components,
        "gt_components": gt_components,
        "component_count_error": abs(pred_components - gt_components),
    }
    for feature in ("endpoint", "junction"):
        pred_points = feature_points(pred_skeleton, feature)
        gt_points = feature_points(gt_skeleton, feature)
        precision, recall, f1 = matched_point_scores(pred_points, gt_points, 3)
        result[f"{feature}_precision_3px"] = precision
        result[f"{feature}_recall_3px"] = recall
        result[f"{feature}_f1_3px"] = f1
    return result


def raster_metrics(pred_mask, gt_mask, tolerances):
    if pred_mask.shape != gt_mask.shape:
        raise ValueError(f"Canvas mismatch: prediction {pred_mask.shape}, GT {gt_mask.shape}")
    result = pixel_metrics(pred_mask, gt_mask)
    result.update(tolerance_metrics(pred_mask, gt_mask, tolerances))
    result.update(topology_metrics(pred_mask, gt_mask))
    return result
