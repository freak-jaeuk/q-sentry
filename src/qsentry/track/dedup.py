"""Suppression of duplicate boxes within a class group (design 10장 16).

D-FINE-N has no NMS and sometimes returns two boxes on one object with different classes of one
class group, typically a car box and a truck box on one vehicle. The tracker associates within
class groups, so each box can feed its own track and one vehicle gets two confirmed tracks; counts
in a zone double as well. ``dedup_mask`` keeps, within each class group (the definition of
``TrackerConfig.class_groups``: classes not listed form groups of their own), the highest-scoring
box of every cluster of boxes whose IoU reaches ``iou_thr`` (0.9, a proposal: on the people test
clip 491 same-group pairs overlapped at IoU >= 0.9 in 101 samples, 483 of them vehicles).

Greedy order: score descending, ties broken by the lower class id and then the lower input index.
A box is suppressed when its IoU with an already kept box of its group is at least ``iou_thr``;
suppressed boxes do not suppress others. Everything is deterministic. Boxes with non-finite values
or coordinates beyond ``MAX_COORD_PX`` never suppress and are never suppressed (the tracker
ignores them anyway; huge values would also overflow the area arithmetic).

Cost: IoU >= thr needs |x1a - x1b| <= (1 - thr) * max(wa, wb), so the pairs are found by sorting
on x1 and sweeping a window of (1 - thr) times the widest box; only those pairs get an IoU. The
work grows with N log N plus the number of near pairs instead of N^2.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..common.types import ProductClass
from .config import DEFAULT_CLASS_GROUPS

# Group id offset for class ids outside the product classes (each is a group of its own).
_UNKNOWN_GROUP = 1 << 40
MAX_COORD_PX = 1.0e5  # same bound as qsentry.track.tracker (not imported: that module loads scipy)


def group_table(groups: Sequence[Sequence[str]] = DEFAULT_CLASS_GROUPS) -> np.ndarray:
    """Group index of every product class id; classes not listed get groups of their own."""
    n = len(groups)
    table = np.arange(n, n + len(ProductClass), dtype=np.int64)
    for g, names in enumerate(groups):
        for name in names:
            table[int(ProductClass.from_name(name))] = g
    return table


def class_groups_of(classes: np.ndarray, table: np.ndarray) -> np.ndarray:
    """Group id per class id (ids outside the table map to groups of their own)."""
    c = np.asarray(classes).astype(np.int64, copy=False).reshape(-1)
    known = (c >= 0) & (c < table.size)
    return np.where(known, table[np.where(known, c, 0)], _UNKNOWN_GROUP + c)


def dedup_mask(boxes, scores, classes, groups: Sequence[Sequence[str]] | np.ndarray = DEFAULT_CLASS_GROUPS,
               iou_thr: float = 0.9) -> np.ndarray:
    """Keep mask (N,) bool for xyxy ``boxes`` (N, 4), ``scores`` (N,) and product class ids ``classes``
    (N,). ``groups`` is a class-group definition (tuple of tuples of class names, as in
    ``TrackerConfig.class_groups``) or a precomputed :func:`group_table`."""
    if not 0.0 < float(iou_thr) <= 1.0:
        raise ValueError("iou_thr must be within (0, 1]")
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    c_raw = np.asarray(classes).reshape(-1)
    n = s.shape[0]
    if b.shape[0] != n or c_raw.shape[0] != n:
        raise ValueError("boxes, scores and classes must have the same length")
    keep = np.ones(n, bool)
    if n < 2:
        return keep
    sane = (np.abs(b) <= MAX_COORD_PX).all(axis=1) & np.isfinite(s)  # NaN and inf fail the bound too
    if c_raw.dtype.kind == "f":
        sane &= np.isfinite(c_raw)
        c = np.where(sane, c_raw, -1).astype(np.int64)
    else:
        c = c_raw.astype(np.int64)
    if not sane.all():
        b = np.where(sane[:, None], b, 0.0)  # malformed rows become empty boxes: no overlap, no warnings

    # Candidate pairs: x1 within (1 - thr) times the widest box (a necessary condition for the IoU;
    # the small margin keeps pairs exactly at the threshold despite rounding).
    x1 = b[:, 0]
    width = np.maximum(b[:, 2] - x1, 0.0)
    reach = (1.0 - iou_thr) * float(width.max()) * (1.0 + 1e-9) + 1e-9
    order = np.argsort(x1, kind="stable")
    xs = x1[order]
    count = np.searchsorted(xs, xs + reach, side="right") - np.arange(1, n + 1)
    total = int(count.sum())
    if total == 0:
        return keep
    first = np.repeat(np.arange(n), count)
    second = first + 1 + (np.arange(total) - np.repeat(np.cumsum(count) - count, count))
    ia, ib = order[first], order[second]
    table = groups if isinstance(groups, np.ndarray) else group_table(groups)
    grp = class_groups_of(c, table)
    ok = (grp[ia] == grp[ib]) & sane[ia] & sane[ib]
    ia, ib = ia[ok], ib[ok]
    if ia.size == 0:
        return keep
    pa, pb = b[ia], b[ib]
    iw = np.minimum(pa[:, 2], pb[:, 2]) - np.maximum(pa[:, 0], pb[:, 0])
    ih = np.minimum(pa[:, 3], pb[:, 3]) - np.maximum(pa[:, 1], pb[:, 1])
    inter = np.maximum(iw, 0.0) * np.maximum(ih, 0.0)
    area_a = np.maximum(pa[:, 2] - pa[:, 0], 0.0) * np.maximum(pa[:, 3] - pa[:, 1], 0.0)
    area_b = np.maximum(pb[:, 2] - pb[:, 0], 0.0) * np.maximum(pb[:, 3] - pb[:, 1], 0.0)
    union = area_a + area_b - inter
    iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0.0)
    hit = iou >= iou_thr
    if not hit.any():
        return keep
    neighbours: dict[int, list[int]] = {}
    for i, j in zip(ia[hit].tolist(), ib[hit].tolist()):
        neighbours.setdefault(i, []).append(j)
        neighbours.setdefault(j, []).append(i)
    # Greedy over the boxes that have a conflict: score descending, then class id, then index.
    involved = np.fromiter(neighbours, np.int64, len(neighbours))
    suppressed: set[int] = set()
    for i in involved[np.lexsort((involved, c[involved], -s[involved]))].tolist():
        if i not in suppressed:
            suppressed.update(neighbours[i])
    keep[list(suppressed)] = False
    return keep
