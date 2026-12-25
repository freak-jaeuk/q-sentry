"""Geometry of zone and line rules: validation of configured shapes and vectorized tests in pixels.

Coordinates. Zones and lines are configured in normalized image coordinates (x to the right, y
downwards, 0..1 across the frame). The engine scales them to source pixels for each frame size, so
a zone keeps its place when a camera changes resolution.

Validation (configuration time):

* polygon: at least 3 vertices, finite numbers within [0, 1] (a tolerance of ``NORM_EPS`` is
  clamped away), no repeated consecutive vertex (a closing copy of the first vertex is dropped),
  area of at least ``MIN_POLYGON_AREA``, and no self-intersection (non-adjacent edges must not
  touch, adjacent edges must not fold back onto each other).
* polyline (line): at least 2 points under the same number rules, no zero-length segment, and no
  two non-adjacent segments touching.

Vectorized tests (every call covers many points, steps or boxes against every shape of one kind):

* :meth:`EdgeSet.contains`: point in polygon by the crossing number with half-open edges (an edge
  counts when exactly one of its end points lies strictly below the point's row), so a point on an
  edge shared by two zones belongs to exactly one of them and the answer never depends on order.
* :meth:`EdgeSet.crossings`: does the step P->Q (two consecutive anchor positions of a track) cross
  each edge, and in which direction. Two segments cross when the end points of each lie on
  different sides of the other's line. Every side is decided once (a point against an edge line,
  a vertex against a step line; a value of zero counts as the positive side), so a point on a line
  lies on one side consistently: a step through a shared vertex of a polyline crosses exactly one
  of the two segments, a step that only touches the line and returns crosses it zero or two times
  with opposite signs, and moving along the line crosses nothing. :meth:`EdgeSet.passes_through`
  marks steps that crossed a polygon's boundary a non-zero even number of times (in and out again
  between two samples, neither end inside); :meth:`EdgeSet.net_per_shape` sums signed crossings.
* :meth:`EdgeSet.distances2`: squared distance from points to each polyline.
* :meth:`EdgeSet.overlap_areas`: area(box ∩ polygon) for axis-aligned boxes and possibly concave
  polygons. By Green's theorem the area is the boundary integral of ``F(y) dx`` with
  ``F(y) = clamp(y, y1, y2) - y1`` taken over the parts of the polygon edges whose x lies in
  ``[x1, x2]``; each edge contributes a closed-form integral of a clamped linear function. This is
  the area that clipping the polygon against the box rectangle (Sutherland-Hodgman with the box as
  the convex clip window) followed by the shoelace formula gives -- :func:`clip_polygon_to_box` and
  :func:`polygon_area` implement that reference and the tests check that both agree -- but it runs
  for all boxes and polygons in one pass of array operations instead of a Python loop per pair.

Side convention of a directed line (first point -> last point): the cross product
``(B - A) x (X - A) = (Bx - Ax)(Xy - Ay) - (By - Ay)(Xx - Ax)`` is positive on side A and negative
on side B. In image coordinates (y downwards) side A is on the right of the arrow from the first
point to the last as drawn on the screen: below a line drawn left to right, left of a line drawn
top to bottom.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

NORM_EPS = 1e-6           # tolerance on the normalized [0, 1] range (clamped)
MIN_POLYGON_AREA = 1e-6   # normalized area (a 0.1% x 0.1% square)
MAX_VERTICES = 64
_COLLINEAR_EPS = 1e-12    # orientation values below this count as collinear (normalized units)

Point = tuple[float, float]


# ---------------------------------------------------------------------------------------------
# validation (normalized coordinates)

def _points(raw: object, min_points: int, what: str) -> list[Point]:
    if isinstance(raw, (str, bytes)) or not isinstance(raw, (list, tuple)):
        raise ValueError(f"{what} must be a list of [x, y] pairs")
    out: list[Point] = []
    for k, p in enumerate(raw):
        if isinstance(p, (str, bytes)) or not isinstance(p, (list, tuple)) or len(p) != 2:
            raise ValueError(f"{what}[{k}] must be an [x, y] pair")
        xy = []
        for v in p:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(f"{what}[{k}] must hold two finite numbers")
            try:
                v = float(v)  # an integer too large for a float raises OverflowError
            except OverflowError:
                raise ValueError(f"{what}[{k}] must be normalized coordinates within [0, 1]") from None
            if not math.isfinite(v):
                raise ValueError(f"{what}[{k}] must hold two finite numbers")
            if not -NORM_EPS <= v <= 1.0 + NORM_EPS:
                raise ValueError(f"{what}[{k}] must be normalized coordinates within [0, 1]")
            xy.append(min(max(v, 0.0), 1.0))
        out.append((xy[0], xy[1]))
    if len(out) > MAX_VERTICES + 1:
        raise ValueError(f"{what} has more than {MAX_VERTICES} points")
    if len(out) < min_points:
        raise ValueError(f"{what} needs at least {min_points} points")
    return out


def _orient(a: Point, b: Point, c: Point) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(a: Point, b: Point, p: Point) -> bool:
    """p (collinear with a-b) lies within the bounding box of a-b."""
    return (min(a[0], b[0]) - 1e-12 <= p[0] <= max(a[0], b[0]) + 1e-12
            and min(a[1], b[1]) - 1e-12 <= p[1] <= max(a[1], b[1]) + 1e-12)


def segments_touch(p1: Point, p2: Point, q1: Point, q2: Point) -> bool:
    """True when the closed segments p1-p2 and q1-q2 share at least one point."""
    d1 = _orient(q1, q2, p1)
    d2 = _orient(q1, q2, p2)
    d3 = _orient(p1, p2, q1)
    d4 = _orient(p1, p2, q2)
    e = _COLLINEAR_EPS
    if ((d1 > e and d2 < -e) or (d1 < -e and d2 > e)) and ((d3 > e and d4 < -e) or (d3 < -e and d4 > e)):
        return True
    return ((abs(d1) <= e and _on_segment(q1, q2, p1)) or (abs(d2) <= e and _on_segment(q1, q2, p2))
            or (abs(d3) <= e and _on_segment(p1, p2, q1)) or (abs(d4) <= e and _on_segment(p1, p2, q2)))


def _folds_back(a: Point, b: Point, c: Point) -> bool:
    """Edges a-b and b-c are collinear and c turns back over a-b."""
    if abs(_orient(a, b, c)) > _COLLINEAR_EPS:
        return False
    return (a[0] - b[0]) * (c[0] - b[0]) + (a[1] - b[1]) * (c[1] - b[1]) > 0.0


def signed_area(points: Sequence[Point]) -> float:
    """Shoelace formula (positive for counter-clockwise order in a y-up frame)."""
    n = len(points)
    s = 0.0
    for i in range(n):
        x0, y0 = points[i]
        x1, y1 = points[(i + 1) % n]
        s += x0 * y1 - x1 * y0
    return 0.5 * s


def check_polygon(raw: object, what: str = "polygon") -> tuple[Point, ...]:
    """Validate a normalized polygon; returns its vertices (closing duplicate dropped)."""
    pts = _points(raw, 3, what)
    if len(pts) > 3 and pts[0] == pts[-1]:
        pts = pts[:-1]
    if len(pts) > MAX_VERTICES:
        raise ValueError(f"{what} has more than {MAX_VERTICES} vertices")
    if len(pts) < 3:
        raise ValueError(f"{what} needs at least 3 distinct vertices")
    n = len(pts)
    for i in range(n):
        if pts[i] == pts[(i + 1) % n]:
            raise ValueError(f"{what}: vertex {i} repeats the next vertex")
    for i in range(n):
        a, b, c = pts[i], pts[(i + 1) % n], pts[(i + 2) % n]
        if _folds_back(a, b, c):
            raise ValueError(f"{what} is self-intersecting (edge {(i + 1) % n} folds back over edge {i})")
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue  # adjacent through the closing edge
            if segments_touch(pts[i], pts[(i + 1) % n], pts[j], pts[(j + 1) % n]):
                raise ValueError(f"{what} is self-intersecting (edges {i} and {j})")
    # A simple polygon's signed area is its area (checked after self-intersection: a bowtie's cancels).
    if abs(signed_area(pts)) < MIN_POLYGON_AREA:
        raise ValueError(f"{what} has (almost) zero area")
    return tuple(pts)


def check_polyline(raw: object, what: str = "points") -> tuple[Point, ...]:
    """Validate a normalized line (2 points) or polyline."""
    pts = _points(raw, 2, what)
    n = len(pts)
    for i in range(n - 1):
        if pts[i] == pts[i + 1]:
            raise ValueError(f"{what}: segment {i} has zero length")
    for i in range(n - 2):
        if _folds_back(pts[i], pts[i + 1], pts[i + 2]):
            raise ValueError(f"{what} is self-intersecting (segment {i + 1} folds back over segment {i})")
    for i in range(n - 1):
        for j in range(i + 2, n - 1):
            if segments_touch(pts[i], pts[i + 1], pts[j], pts[j + 1]):
                raise ValueError(f"{what} is self-intersecting (segments {i} and {j})")
    return tuple(pts)


# ---------------------------------------------------------------------------------------------
# reference implementations (one box, one polygon; used by tests and for spot checks)

def clip_polygon_to_box(polygon: Sequence[Point], box: Sequence[float]) -> list[Point]:
    """Sutherland-Hodgman: clip a (possibly concave) polygon against the rectangle ``box``
    (x1, y1, x2, y2), the convex clip window. The result may contain zero-width bridges along the
    window border when a concave polygon falls apart into pieces; its shoelace area is still exact."""
    x1, y1, x2, y2 = (float(v) for v in box)
    out = [(float(x), float(y)) for x, y in polygon]
    # (inside test, intersection with the clip edge) for the left, right, top and bottom edges
    for axis, bound, keep_greater in ((0, x1, True), (0, x2, False), (1, y1, True), (1, y2, False)):
        if not out:
            break
        inp, out = out, []

        def inside(p: Point) -> bool:
            return p[axis] >= bound if keep_greater else p[axis] <= bound

        def cut(s: Point, e: Point) -> Point:
            f = (bound - s[axis]) / (e[axis] - s[axis])
            other = 1 - axis
            v = s[other] + f * (e[other] - s[other])
            return (bound, v) if axis == 0 else (v, bound)

        s = inp[-1]
        for e in inp:
            if inside(e):
                if not inside(s):
                    out.append(cut(s, e))
                out.append(e)
            elif inside(s):
                out.append(cut(s, e))
            s = e
    return out


def polygon_area(points: Sequence[Point]) -> float:
    return abs(signed_area(points)) if len(points) >= 3 else 0.0


def overlap_ratio(box: Sequence[float], polygon: Sequence[Point]) -> float:
    """area(box ∩ polygon) / area(box) by clipping (reference for :meth:`EdgeSet.overlap_areas`)."""
    area = (float(box[2]) - float(box[0])) * (float(box[3]) - float(box[1]))
    if not area > 0.0:
        return 0.0
    return polygon_area(clip_polygon_to_box(polygon, box)) / area


# ---------------------------------------------------------------------------------------------
# vectorized tests in pixels

def _relu_integral(a: np.ndarray, b: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Integral of max(0, f) over an interval of width ``w`` where f runs linearly from a to b."""
    ra = np.maximum(a, 0.0)
    rb = np.maximum(b, 0.0)
    d = b - a
    # Fraction of the interval where f > 0 times the mean of the positive part, written so that two
    # positive end points give exactly (a + b) / 2 (no cancellation) and equal end points no 0 / 0.
    frac = np.divide(rb - ra, d, out=(a > 0.0).astype(np.float64), where=d != 0.0)
    return w * 0.5 * (ra + rb) * frac


class EdgeSet:
    """The edges of several shapes in pixels, concatenated in shape order.

    ``closed`` (one flag, or one per shape) marks polygons, whose last vertex joins the first;
    open shapes are polylines. Results come per edge or per shape (columns in the given order).
    """

    __slots__ = ("n_shapes", "n_edges", "starts", "ax", "ay", "bx", "by", "ex", "ey", "inv_len2", "pip_k", "vx",
                 "vy", "ia", "ib", "lo", "hi", "slope", "sgn", "lengths", "bbox", "side_k", "vert_k")

    def __init__(self, shapes: Sequence[np.ndarray], closed: bool | Sequence[bool]) -> None:
        self.n_shapes = len(shapes)
        flags = [closed] * len(shapes) if isinstance(closed, bool) else list(closed)
        if len(flags) != len(shapes):
            raise ValueError("one closed flag per shape")
        ax, ay, bx, by, starts, ia, ib, vx, vy, lengths, bbox = [], [], [], [], [], [], [], [], [], [], []
        v0 = 0
        for pts, is_closed in zip(shapes, flags):
            pts = np.asarray(pts, np.float64)
            k = pts.shape[0]
            starts.append(len(ax))
            idx = list(range(k))
            nxt = [(i + 1) % k for i in idx] if is_closed else idx[1:]
            cur = idx if is_closed else idx[:-1]
            for i, j in zip(cur, nxt):
                ax.append(pts[i, 0])
                ay.append(pts[i, 1])
                bx.append(pts[j, 0])
                by.append(pts[j, 1])
                ia.append(v0 + i)
                ib.append(v0 + j)
            vx.extend(pts[:, 0].tolist())
            vy.extend(pts[:, 1].tolist())
            ring = np.vstack([pts, pts[:1]]) if is_closed else pts
            lengths.append(float(np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1])).sum()))
            bbox.append((float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()),
                         float(pts[:, 1].max())))
            v0 += k
        f = np.float64
        self.n_edges = len(ax)
        self.starts = np.array(starts, np.intp)
        self.ax, self.ay, self.bx, self.by = (np.array(v, f) for v in (ax, ay, bx, by))
        self.ex = self.bx - self.ax
        self.ey = self.by - self.ay
        len2 = self.ex * self.ex + self.ey * self.ey
        self.inv_len2 = np.divide(1.0, len2, out=np.zeros_like(len2), where=len2 > 0.0)
        # crossing-number slope dx/dy (unused for horizontal edges, which never straddle a row)
        self.pip_k = np.divide(self.ex, self.ey, out=np.zeros_like(self.ex), where=self.ey != 0.0)
        self.vx = np.array(vx, f)
        self.vy = np.array(vy, f)
        self.ia = np.array(ia, np.intp)
        self.ib = np.array(ib, np.intp)
        self.lo = np.minimum(self.ax, self.bx)
        self.hi = np.maximum(self.ax, self.bx)
        self.slope = np.divide(self.ey, self.ex, out=np.zeros_like(self.ey), where=self.ex != 0.0)
        self.sgn = np.sign(self.ex)  # vertical edges contribute nothing to the area integral
        self.lengths = np.array(lengths, f)
        self.bbox = bbox
        # [y, x, 1] @ side_k = ex * (y - ay) - ey * (x - ax): the side of a point for every edge line;
        # [fx, fy, c] @ vert_k = fx * vy - fy * vx + c: the side of every vertex for a step line.
        self.side_k = np.vstack([self.ex, -self.ey, self.ey * self.ax - self.ex * self.ay])
        self.vert_k = np.vstack([self.vy, -self.vx, np.ones_like(self.vx)])

    def contains(self, px: np.ndarray, py: np.ndarray) -> np.ndarray:
        """(P, S) bool: point p inside closed shape s (crossing number with half-open edges)."""
        pyc = py[:, None]
        c = (self.ay > pyc) != (self.by > pyc)
        c &= px[:, None] < self.ax + (pyc - self.ay) * self.pip_k
        return np.logical_xor.reduceat(c, self.starts, axis=1)

    def crossings(self, px: np.ndarray, py: np.ndarray, qx: np.ndarray, qy: np.ndarray) -> np.ndarray:
        """(M, E) int8: +1 where the step P->Q crosses edge e from side A (cross product >= 0) to side
        B, -1 for B to A, 0 where it does not cross (see the module docstring for the convention).

        Each side is computed once (a point against an edge line, a vertex against a step line), so
        a point exactly on a line lies on one side consistently, whichever way rounding decides."""
        m = px.shape[0]
        pq = np.empty((2 * m, 3))
        pq[:m, 0] = py
        pq[m:, 0] = qy
        pq[:m, 1] = px
        pq[m:, 1] = qx
        pq[:, 2] = 1.0
        side = (pq @ self.side_k) >= 0.0
        s_p, s_q = side[:m], side[m:]
        fx = qx - px
        fy = qy - py
        f = np.empty((m, 3))
        f[:, 0] = fx
        f[:, 1] = fy
        f[:, 2] = fy * px - fx * py
        s_v = (f @ self.vert_k) >= 0.0
        hit = (s_v[:, self.ia] != s_v[:, self.ib]) & (s_p != s_q)
        return hit * (s_p.view(np.int8) * np.int8(2) - np.int8(1))

    def shape_slice(self, first: int, last: int) -> tuple[slice, np.ndarray]:
        """Edge columns of shapes ``first..last-1`` and their start offsets within that slice."""
        e0 = int(self.starts[first])
        e1 = int(self.starts[last]) if last < self.n_shapes else self.n_edges
        return slice(e0, e1), self.starts[first:last] - e0

    def any_per_shape(self, cr: np.ndarray, first: int = 0, last: int | None = None) -> np.ndarray:
        """(M, k) bool from :meth:`crossings` output: the step crosses shape s at least once."""
        cols, starts = self.shape_slice(first, self.n_shapes if last is None else last)
        return np.logical_or.reduceat(cr[:, cols] != 0, starts, axis=1)

    def passes_through(self, cr: np.ndarray, first: int = 0, last: int | None = None) -> np.ndarray:
        """(M, k) bool from :meth:`crossings` output for closed shapes: the step crosses the boundary
        a non-zero even number of times, i.e. it went through the shape with neither end inside (an
        odd number means one end is inside)."""
        cols, starts = self.shape_slice(first, self.n_shapes if last is None else last)
        count = np.add.reduceat((cr[:, cols] != 0).view(np.uint8), starts, axis=1)
        return (count > 0) & ((count & 1) == 0)

    def net_per_shape(self, cr: np.ndarray, first: int = 0, last: int | None = None) -> np.ndarray:
        """(M, k) int from :meth:`crossings` output: signed crossings of each shape (A->B positive)."""
        cols, starts = self.shape_slice(first, self.n_shapes if last is None else last)
        return np.add.reduceat(cr[:, cols], starts, axis=1, dtype=np.int32)

    def any_crossing(self, px: np.ndarray, py: np.ndarray, qx: np.ndarray, qy: np.ndarray) -> np.ndarray:
        """(M, S) bool: the step P->Q crosses the boundary of shape s at least once."""
        return self.any_per_shape(self.crossings(px, py, qx, qy))

    def net_crossings(self, px: np.ndarray, py: np.ndarray, qx: np.ndarray, qy: np.ndarray) -> np.ndarray:
        """(M, S) int: signed number of crossings of each polyline by the step P->Q (A->B positive)."""
        return self.net_per_shape(self.crossings(px, py, qx, qy))

    def distances2(self, qx: np.ndarray, qy: np.ndarray, first: int = 0, last: int | None = None) -> np.ndarray:
        """(M, k) squared distance from each point to the edges of shapes ``first..last-1``."""
        cols, starts = self.shape_slice(first, self.n_shapes if last is None else last)
        ax, ay, ex, ey = self.ax[cols], self.ay[cols], self.ex[cols], self.ey[cols]
        dxa = qx[:, None] - ax
        dya = qy[:, None] - ay
        u = (dxa * ex + dya * ey) * self.inv_len2[cols]
        u = np.minimum(np.maximum(u, 0.0, out=u), 1.0, out=u)
        dx = dxa - u * ex
        dy = dya - u * ey
        return np.minimum.reduceat(dx * dx + dy * dy, starts, axis=1)

    def overlap_areas(self, boxes: np.ndarray) -> np.ndarray:
        """(N, S) area of box ∩ polygon for (N, 4) xyxy boxes (closed shapes only)."""
        x1, y1, x2, y2 = boxes[:, 0:1], boxes[:, 1:2], boxes[:, 2:3], boxes[:, 3:4]
        u0 = np.maximum(self.lo, x1)
        u1 = np.minimum(self.hi, x2)
        w = np.maximum(u1 - u0, 0.0)
        p = self.ay + self.slope * (u0 - self.ax)
        q = self.ay + self.slope * (u1 - self.ax)
        part = _relu_integral(p - y1, q - y1, w) - _relu_integral(p - y2, q - y2, w)
        return np.abs(np.add.reduceat(part * self.sgn, self.starts, axis=1))


def scale_shape(points: Sequence[Point], width: float, height: float) -> np.ndarray:
    """Normalized points to pixel coordinates."""
    return np.asarray(points, np.float64) * np.array([width, height], np.float64)
