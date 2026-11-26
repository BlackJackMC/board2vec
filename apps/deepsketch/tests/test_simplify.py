import math

import pytest

from infra.simplify import (
    _point_to_segment_distance,
    build_polylines,
    rdp_simplify,
    simplify_segments,
)


def _segments_from_chain(points: list[tuple[float, float]]):
    return [(points[i], points[i + 1]) for i in range(len(points) - 1)]


def _max_distance_to_polyline(
    original: list[tuple[float, float]],
    simplified: list[tuple[float, float]],
) -> float:
    worst = 0.0
    for point in original:
        best = min(
            _point_to_segment_distance(point, simplified[i], simplified[i + 1])
            for i in range(len(simplified) - 1)
        )
        worst = max(worst, best)
    return worst


def test_empty_and_short_segment():
    assert simplify_segments([], tolerance=1.0) == []
    assert simplify_segments([((0.0, 0.0), (5.0, 5.0))], tolerance=1.0) == [
        [(0.0, 0.0), (5.0, 5.0)]
    ]


def test_straight_line_collapses_to_endpoints():
    chain = [(float(x), 10.0) for x in range(0, 101, 5)]
    polylines = simplify_segments(_segments_from_chain(chain), tolerance=0.5)

    assert len(polylines) == 1
    assert polylines[0] == [(0.0, 10.0), (100.0, 10.0)]


def test_sharp_corner_is_preserved():
    chain = [
        (0.0, 0.0),
        (25.0, 0.0),
        (50.0, 0.0),
        (50.0, 25.0),
        (50.0, 50.0),
    ]
    polylines = simplify_segments(_segments_from_chain(chain), tolerance=1.0)

    assert len(polylines) == 1
    assert polylines[0] == [(0.0, 0.0), (50.0, 0.0), (50.0, 50.0)]


def test_t_junction_preserves_junction_vertex_and_all_three_branches():
    junction = (50.0, 50.0)
    branch_left = _segments_from_chain([(0.0, 50.0), (25.0, 50.0), junction])
    branch_right = _segments_from_chain([junction, (75.0, 50.0), (100.0, 50.0)])
    branch_down = _segments_from_chain([junction, (50.0, 75.0), (50.0, 100.0)])

    polylines = simplify_segments(
        branch_left + branch_right + branch_down,
        tolerance=1.0,
    )

    assert len(polylines) == 3
    endpoints = {tuple(sorted((poly[0], poly[-1]))) for poly in polylines}
    assert endpoints == {
        ((0.0, 50.0), junction),
        (junction, (100.0, 50.0)),
        (junction, (50.0, 100.0)),
    }


def test_closed_square_loop_is_preserved_without_collapsing():
    square = [
        (0.0, 0.0),
        (25.0, 0.0),
        (50.0, 0.0),
        (50.0, 25.0),
        (50.0, 50.0),
        (25.0, 50.0),
        (0.0, 50.0),
        (0.0, 25.0),
        (0.0, 0.0),
    ]
    chains = build_polylines(_segments_from_chain(square))
    assert len(chains) == 1
    assert chains[0][1] is True

    polylines = simplify_segments(_segments_from_chain(square), tolerance=0.5)
    assert len(polylines) == 1
    loop = polylines[0]
    assert loop[0] == loop[-1]
    assert len(loop) == 5
    assert set(loop[:-1]) == {(0.0, 0.0), (50.0, 0.0), (50.0, 50.0), (0.0, 50.0)}


def test_nearby_disconnected_strokes_are_not_merged():
    stroke_a = _segments_from_chain([(0.0, 0.0), (10.0, 0.0), (20.0, 0.0)])
    stroke_b = _segments_from_chain([(20.1, 0.0), (30.0, 0.0), (40.0, 0.0)])

    polylines = simplify_segments(stroke_a + stroke_b, tolerance=1.0)
    assert len(polylines) == 2


def test_curve_simplification_respects_tolerance_bound():
    curve = [
        (float(i), 20.0 * math.sin(i * math.pi / 50.0)) for i in range(101)
    ]
    tolerance = 1.5
    simplified = rdp_simplify(curve, tolerance=tolerance, closed=False)

    assert len(simplified) < len(curve)
    assert simplified[0] == curve[0]
    assert simplified[-1] == curve[-1]
    assert _max_distance_to_polyline(curve, simplified) <= tolerance + 1e-9


def test_negative_tolerance_raises_value_error():
    with pytest.raises(ValueError, match="non-negative"):
        simplify_segments([], tolerance=-0.5)
