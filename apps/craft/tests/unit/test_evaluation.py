import numpy as np
import pytest

from scripts.evaluate import match_regions


def test_match_regions_counts_each_prediction_and_reference_once() -> None:
    left = np.float32([(0, 0), (10, 0), (10, 10), (0, 10)])
    right = left + np.float32([20, 0])
    duplicate = left + np.float32([1, 0])
    below_threshold = right + np.float32([6, 0])

    matches = match_regions([duplicate, left, right, below_threshold], [left, right], 0.5)

    assert [(pred, ref) for _, pred, ref in matches] == [(1, 0), (2, 1)]
    assert [iou for iou, _, _ in matches] == pytest.approx([1.0, 1.0])
