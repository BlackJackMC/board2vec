from collections import defaultdict
from collections.abc import Sequence
import math

from packages.domain.bounding_box import Point


def _point_to_segment_distance(
    point: Point,
    start: Point,
    end: Point,
) -> float:
    px, py = point
    x1, y1 = start
    x2, y2 = end
    dx = x2 - x1
    dy = y2 - y1
    length_sq = dx * dx + dy * dy
    if length_sq == 0.0:
        return math.hypot(px - x1, py - y1)

    t = ((px - x1) * dx + (py - y1) * dy) / length_sq
    t = max(0.0, min(1.0, t))
    proj_x = x1 + t * dx
    proj_y = y1 + t * dy
    return math.hypot(px - proj_x, py - proj_y)


def _rdp_open(points: Sequence[Point], tolerance: float) -> list[Point]:
    if len(points) <= 2 or tolerance <= 0.0:
        return list(points)

    keep = [False] * len(points)
    keep[0] = True
    keep[-1] = True
    stack: list[tuple[int, int]] = [(0, len(points) - 1)]

    while stack:
        start_idx, end_idx = stack.pop()
        if end_idx <= start_idx + 1:
            continue

        start_pt = points[start_idx]
        end_pt = points[end_idx]
        max_dist = -1.0
        max_idx = -1

        for idx in range(start_idx + 1, end_idx):
            dist = _point_to_segment_distance(points[idx], start_pt, end_pt)
            if dist > max_dist:
                max_dist = dist
                max_idx = idx

        if max_dist > tolerance and max_idx != -1:
            keep[max_idx] = True
            stack.append((start_idx, max_idx))
            stack.append((max_idx, end_idx))

    return [pt for pt, flag in zip(points, keep, strict=True) if flag]


def rdp_simplify(
    points: Sequence[Point],
    tolerance: float,
    closed: bool = False,
) -> list[Point]:
    if tolerance < 0.0:
        raise ValueError("tolerance must be non-negative")
    if len(points) <= 2 or tolerance == 0.0:
        return list(points)

    if not closed:
        return _rdp_open(points, tolerance)

    ring = list(points[:-1]) if points[0] == points[-1] else list(points)
    if len(ring) < 3:
        return list(points)

    anchor = ring[0]
    farthest_idx = max(
        range(1, len(ring)),
        key=lambda i: math.hypot(ring[i][0] - anchor[0], ring[i][1] - anchor[1]),
    )
    first_half = _rdp_open(ring[: farthest_idx + 1], tolerance)
    second_half = _rdp_open(ring[farthest_idx:] + [anchor], tolerance)
    simplified = first_half[:-1] + second_half

    if len(simplified) < 4:
        return list(points)
    return simplified


def build_polylines(
    segments: Sequence[tuple[Point, Point]],
) -> list[tuple[list[Point], bool]]:
    if not segments:
        return []

    adjacency: dict[Point, list[tuple[int, Point]]] = defaultdict(list)
    edges: list[tuple[Point, Point]] = []
    for start, end in segments:
        if start == end:
            continue
        edge_id = len(edges)
        edges.append((start, end))
        adjacency[start].append((edge_id, end))
        adjacency[end].append((edge_id, start))

    visited: set[int] = set()
    polylines: list[tuple[list[Point], bool]] = []

    def _walk_chain(
        start_vertex: Point,
        first_edge: int,
        next_vertex: Point,
    ) -> tuple[list[Point], bool]:
        visited.add(first_edge)
        chain = [start_vertex, next_vertex]
        current = next_vertex

        while len(adjacency[current]) == 2:
            advanced = False
            for edge_id, neighbor in adjacency[current]:
                if edge_id not in visited:
                    visited.add(edge_id)
                    chain.append(neighbor)
                    current = neighbor
                    advanced = True
                    break
            if not advanced:
                break

        is_closed = len(chain) >= 4 and chain[0] == chain[-1]
        return chain, is_closed

    for vertex, neighbors in adjacency.items():
        if len(neighbors) == 2:
            continue
        for edge_id, neighbor in neighbors:
            if edge_id in visited:
                continue
            polylines.append(_walk_chain(vertex, edge_id, neighbor))

    for edge_id, (start, end) in enumerate(edges):
        if edge_id in visited:
            continue
        polylines.append(_walk_chain(start, edge_id, end))

    return polylines


def simplify_segments(
    segments: Sequence[tuple[Point, Point]],
    tolerance: float,
) -> list[list[Point]]:
    if tolerance < 0.0:
        raise ValueError("tolerance must be non-negative")
    polylines = build_polylines(segments)
    return [
        rdp_simplify(points, tolerance=tolerance, closed=is_closed)
        for points, is_closed in polylines
    ]
