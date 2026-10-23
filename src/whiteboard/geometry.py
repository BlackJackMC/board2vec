
"""Estimate whiteboard corners from a segmentation mask."""

import cv2
import numpy as np


MAX_ROI_DIM = 1000
MARGIN = 0.15


def line_intersection(line1, line2):
    p, d = line1
    q, e = line2

    den = float(d[0] * e[1] - d[1] * e[0])

    # Near parallel: unreliable corner.
    if abs(den) < 0.12:
        return None

    t = float(
        ((q[0] - p[0]) * e[1] - (q[1] - p[1]) * e[0]) / den
    )

    return p + t * d


def mask_overlap(mask, quad):
    raster = np.zeros(mask.shape, np.uint8)
    cv2.fillConvexPoly(
        raster,
        np.rint(quad).astype(np.int32),
        255
    )

    positive = mask > 0
    quad_pixels = raster > 0

    nmask = int(np.count_nonzero(positive))
    intersection = int(np.count_nonzero(positive & quad_pixels))
    union = int(np.count_nonzero(positive | quad_pixels))

    return (
        intersection / max(union, 1),
        intersection / max(nmask, 1)
    )


def edge_support(edge_map, a, b, tolerance=4):
    # Fraction of sampled positions with nearby edge evidence;
    # not ground truth.
    h, w = edge_map.shape

    n = max(30, int(np.linalg.norm(b - a) / 3))
    t = np.linspace(0.06, 0.94, n)

    samples = a[None, :] + (b - a)[None, :] * t[:, None]
    xy = np.rint(samples).astype(int)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (2 * tolerance + 1,) * 2
    )
    expanded = cv2.dilate(edge_map, kernel)

    valid = (
        (xy[:, 0] >= 0)
        & (xy[:, 0] < w)
        & (xy[:, 1] >= 0)
        & (xy[:, 1] < h)
    )

    if not valid.any():
        return 0.0

    return float(
        np.count_nonzero(
            expanded[xy[valid, 1], xy[valid, 0]]
        ) / n
    )


def roi_candidate(image, mask, bbox):
    """
    ROI-wide Hough detection.

    Candidate lines are scored against the mask boundary.
    The search is independent of the initial polygon position
    and uses the bounding box and mask outline.
    """
    H, W = image.shape[:2]

    x1, y1, x2, y2 = [float(v) for v in bbox]
    dx, dy = x2 - x1, y2 - y1

    ox1 = max(0, int(x1 - MARGIN * dx))
    oy1 = max(0, int(y1 - MARGIN * dy))
    ox2 = min(W, int(x2 + MARGIN * dx))
    oy2 = min(H, int(y2 + MARGIN * dy))

    if ox2 - ox1 < 30 or oy2 - oy1 < 30:
        return None, None, None, "tiny_roi", {}

    crop = image[oy1:oy2, ox1:ox2]
    m_crop = mask[oy1:oy2, ox1:ox2]

    ch, cw = crop.shape[:2]
    scale = min(1.0, MAX_ROI_DIM / max(ch, cw))

    sw = max(1, round(cw * scale))
    sh = max(1, round(ch * scale))

    small = cv2.resize(
        crop,
        (sw, sh),
        interpolation=cv2.INTER_AREA
    )
    sm = cv2.resize(
        m_crop,
        (sw, sh),
        interpolation=cv2.INTER_NEAREST
    )

    grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    grey = cv2.GaussianBlur(grey, (5, 5), 0)
    edge = cv2.Canny(grey, 40, 120)

    # Mask boundary is used for ranking, not restricting Hough detection.
    boundary = cv2.morphologyEx(
        sm,
        cv2.MORPH_GRADIENT,
        np.ones((5, 5), np.uint8)
    )
    dilated_boundary = cv2.dilate(
        boundary,
        np.ones((25, 25), np.uint8)
    )

    minlen = max(24, int(min(sw, sh) * 0.12))

    lines = cv2.HoughLinesP(
        edge,
        1,
        np.pi / 360,
        threshold=26,
        minLineLength=minlen,
        maxLineGap=18
    )

    debug = cv2.cvtColor(edge, cv2.COLOR_GRAY2BGR)

    if lines is None:
        return None, edge, small, "no_lines", {"line_count": 0}

    # Score Hough segments against the mask boundary.
    segments = []

    for v in lines.reshape(-1, 4):
        p = np.array(v[:2], np.float32)
        q = np.array(v[2:], np.float32)

        direction = q - p
        length = float(np.linalg.norm(direction))

        if length < minlen:
            continue

        tangent = direction / length

        steps = max(10, int(length / 4))
        t = np.linspace(0, 1, steps)

        pts = np.rint(
            p[None, :] + t[:, None] * direction[None, :]
        ).astype(int)

        pts[:, 0] = np.clip(pts[:, 0], 0, sw - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, sh - 1)

        near = float(
            np.mean(dilated_boundary[pts[:, 1], pts[:, 0]] > 0)
        )

        # Do not consider arbitrary handwriting as board edges.
        if near < 0.35:
            continue

        midpoint = (p + q) / 2
        segments.append(
            (p, q, tangent, length, near, midpoint)
        )

        cv2.line(
            debug,
            tuple(np.rint(p).astype(int)),
            tuple(np.rint(q).astype(int)),
            (0, 180, 0),
            1
        )

    if not segments:
        return (
            None,
            edge,
            debug,
            "no_boundary_lines",
            {"line_count": len(lines)}
        )

    # Classify candidates relative to the mask's bounding box.
    ys, xs = np.where(sm > 0)

    if len(xs) == 0:
        return None, edge, debug, "empty_mask", {}

    mx1, mx2 = map(float, np.percentile(xs, [2, 98]))
    my1, my2 = map(float, np.percentile(ys, [2, 98]))

    mx = (mx1 + mx2) / 2
    my = (my1 + my2) / 2

    # Horizontal/vertical grouping assumes typical perspective views.
    # Extreme tilt may require a different search method.
    groups = {
        side: []
        for side in ("top", "right", "bottom", "left")
    }

    for seg in segments:
        p, q, tangent, length, near, mid = seg

        horizontal = abs(tangent[0]) >= abs(tangent[1])

        if horizontal:
            side = "top" if mid[1] < my else "bottom"
        else:
            side = "left" if mid[0] < mx else "right"

        target = {
            "top": my1,
            "bottom": my2,
            "left": mx1,
            "right": mx2
        }[side]

        offset = abs(
            float(mid[1] if horizontal else mid[0]) - target
        )
        normalizer = (
            (my2 - my1) if horizontal else (mx2 - mx1)
        )

        positional = np.exp(
            -offset / max(15, 0.20 * normalizer)
        )
        score = (
            (length / max(sw, sh))
            * near
            * positional
        )

        groups[side].append((score, p, q, tangent))

    # Require an independent Hough segment for each side.
    if any(not groups[side] for side in groups):
        return (
            None,
            edge,
            debug,
            "missing_side",
            {
                "side_counts": {
                    side: len(options)
                    for side, options in groups.items()
                }
            }
        )

    # Fit consistent, highly ranked segments for each side.
    selected = {}

    for side, options in groups.items():
        options = sorted(
            options,
            key=lambda item: item[0],
            reverse=True
        )

        _, p, q, tan = options[0]
        points = [p, q]

        base_normal = np.array(
            [-tan[1], tan[0]],
            np.float32
        )

        for score, a, b, d in options[1:12]:
            if abs(np.dot(d, tan)) < 0.96:
                continue

            distance = abs(
                np.dot(
                    (a + b) / 2 - (p + q) / 2,
                    base_normal
                )
            )

            if distance > max(6, 0.012 * max(sw, sh)):
                continue

            points.extend([a, b])

        vx, vy, x0, y0 = cv2.fitLine(
            np.array(points, np.float32),
            cv2.DIST_HUBER,
            0,
            0.01,
            0.01
        ).flatten()

        direction = np.array([vx, vy], np.float32)

        selected[side] = (
            np.array([x0, y0], np.float32),
            direction
        )

    intersections = [
        line_intersection(selected["top"], selected["left"]),
        line_intersection(selected["top"], selected["right"]),
        line_intersection(selected["bottom"], selected["right"]),
        line_intersection(selected["bottom"], selected["left"])
    ]

    if any(pt is None for pt in intersections):
        return None, edge, debug, "parallel_lines", {}

    quad_small = np.array(intersections, np.float32)

    # Convert resized ROI coordinates back to original image coordinates.
    quad = quad_small / scale + np.array(
        [ox1, oy1],
        np.float32
    )

    return (
        quad,
        edge,
        debug,
        "four_lines",
        {
            "side_counts": {
                side: len(options)
                for side, options in groups.items()
            },
            "roi_scale": scale
        }
    )


def validate_quad(quad, mask, image):
    if quad is None:
        return False, "manual_required_no_geometry", {}

    H, W = image.shape[:2]
    q = np.asarray(quad, np.float32)

    if q.shape != (4, 2) or not np.isfinite(q).all():
        return False, "invalid_geometry", {}

    if (
        np.any(q[:, 0] < 0)
        or np.any(q[:, 0] >= W)
        or np.any(q[:, 1] < 0)
        or np.any(q[:, 1] >= H)
    ):
        return False, "outside_image", {}

    if not cv2.isContourConvex(q):
        return False, "non_convex", {}

    area = float(cv2.contourArea(q))

    if area < 0.04 * H * W:
        return False, "too_small", {"area": area}

    lengths = np.linalg.norm(
        np.roll(q, -1, axis=0) - q,
        axis=1
    )

    if min(lengths) < 25:
        return False, "short_side", {}

    iou, coverage = mask_overlap(mask, q)

    if coverage < 0.85:
        return (
            False,
            "mask_crop_risk",
            {"iou": iou, "mask_coverage": coverage}
        )

    if iou < 0.60:
        return (
            False,
            "mask_disagreement",
            {"iou": iou, "mask_coverage": coverage}
        )

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edge = cv2.Canny(
        cv2.GaussianBlur(gray, (5, 5), 0),
        40,
        120
    )

    supports = [
        edge_support(edge, q[i], q[(i + 1) % 4])
        for i in range(4)
    ]

    metrics = {
        "iou": iou,
        "mask_coverage": coverage,
        "edge_support": supports
    }

    # Even accepted candidates still require visual review.
    if min(supports) < 0.18 or np.mean(supports) < 0.38:
        return False, "review_weak_edges", metrics

    return True, "candidate_needs_visual_review", metrics
