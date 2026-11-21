from collections.abc import Sequence

Point = tuple[float, float]


class BoundingBox:
    def __init__(self, corners: Sequence[Point]) -> None:
        if len(corners) != 4:
            raise ValueError(f"BoundingBox must have exactly 4 corners, got {len(corners)}.")

        pts: tuple[Point, Point, Point, Point] = (
            (float(corners[0][0]), float(corners[0][1])),
            (float(corners[1][0]), float(corners[1][1])),
            (float(corners[2][0]), float(corners[2][1])),
            (float(corners[3][0]), float(corners[3][1])),
        )

        if not self._is_convex(pts):
            raise ValueError(
                "BoundingBox corners must form a strictly convex quadrilateral."
            )

        self.corners: tuple[Point, Point, Point, Point] = self._xyxy_sort(pts)

    @staticmethod
    def _xyxy_sort(pts: tuple[Point, Point, Point, Point]) -> tuple[Point, Point, Point, Point]:
        tl = min(pts, key=lambda p: p[0] + p[1])
        tr = min(pts, key=lambda p: p[1] - p[0])
        bl = max(pts, key=lambda p: p[1] - p[0])
        br = max(pts, key=lambda p: p[0] + p[1])
        
        return (tl, tr, br, bl)

    @staticmethod
    def _is_convex(pts: tuple[Point, Point, Point, Point]) -> bool:
        cross_products: list[float] = []
        for i in range(4):
            p0 = pts[i]
            p1 = pts[(i + 1) % 4]
            p2 = pts[(i + 2) % 4]

            dx1, dy1 = p1[0] - p0[0], p1[1] - p0[1]
            dx2, dy2 = p2[0] - p1[0], p2[1] - p1[1]
            cross_products.append(dx1 * dy2 - dy1 * dx2)

        all_positive = all(cp > 0 for cp in cross_products)
        all_negative = all(cp < 0 for cp in cross_products)
        return all_positive or all_negative

    @classmethod
    def from_xyxy(cls, x_min: float, y_min: float, x_max: float, y_max: float) -> "BoundingBox":
        return cls([
            (x_min, y_min),
            (x_max, y_min),
            (x_max, y_max),
            (x_min, y_max),
        ])

    def __repr__(self) -> str:
        return f"BoundingBox(corners={list(self.corners)})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BoundingBox):
            return NotImplemented
        return self.corners == other.corners