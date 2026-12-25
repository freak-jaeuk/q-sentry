"""Similarity matrices and gated one-to-one assignment for the tracker.

Assignment with a cost for staying unmatched
--------------------------------------------
Each association stage has a cost ``c_ij`` for valid (gated) pairs and a cost ``alpha`` for
leaving a track or a detection unmatched. The stage solves

    minimise  sum(c_ij over chosen pairs) + alpha * (unmatched tracks + unmatched detections)

as one square linear assignment problem: the (n x m) cost block is padded with an (n x n)
block holding ``alpha`` on the diagonal (track i stays unmatched), an (m x m) block holding
``alpha`` on the diagonal (detection j stays unmatched) and an (m x n) block of zeros; gated-out
entries get a prohibitive cost. A pair is then only chosen when it is worth more than leaving
both sides unmatched (``c_ij < 2 * alpha``), and one strong pair is preferred over two weak
ones. The padded problem is solved with ``scipy.optimize.linear_sum_assignment``
(BSD-3-Clause), which is deterministic for a given matrix.

Pairs that form a component of their own (the track's only valid detection has no other valid
track) are assigned directly, which keeps the solver small in ordinary scenes.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

_FORBIDDEN = 1.0e6
_EMPTY = np.zeros((0,), np.int64)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between (N, 4) and (M, 4) xyxy boxes, float64 (N, M)."""
    if a.shape[0] == 0 or b.shape[0] == 0:
        return np.zeros((a.shape[0], b.shape[0]), np.float64)
    area_a = np.maximum(a[:, 2] - a[:, 0], 0.0) * np.maximum(a[:, 3] - a[:, 1], 0.0)
    area_b = np.maximum(b[:, 2] - b[:, 0], 0.0) * np.maximum(b[:, 3] - b[:, 1], 0.0)
    iw = np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0])
    ih = np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1])
    inter = np.maximum(iw, 0.0) * np.maximum(ih, 0.0)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / np.maximum(union, 1e-12), 0.0)


def center_distance_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Centre distance in box sizes between (N, 4) and (M, 4) xyxy boxes.

    ``sqrt((dx / w_mean)^2 + (dy / h_mean)^2)`` where ``w_mean`` and ``h_mean`` are the mean
    width and height of the two boxes. A box shifted sideways by one box width scores 1.0.
    """
    if a.shape[0] == 0 or b.shape[0] == 0:
        return np.zeros((a.shape[0], b.shape[0]), np.float64)
    aw = np.maximum(a[:, 2] - a[:, 0], 1e-6)
    ah = np.maximum(a[:, 3] - a[:, 1], 1e-6)
    bw = np.maximum(b[:, 2] - b[:, 0], 1e-6)
    bh = np.maximum(b[:, 3] - b[:, 1], 1e-6)
    dx = 0.5 * ((b[None, :, 0] + b[None, :, 2]) - (a[:, None, 0] + a[:, None, 2]))
    dy = 0.5 * ((b[None, :, 1] + b[None, :, 3]) - (a[:, None, 1] + a[:, None, 3]))
    mw = 0.5 * (aw[:, None] + bw[None, :])
    mh = 0.5 * (ah[:, None] + bh[None, :])
    return np.sqrt((dx / mw) ** 2 + (dy / mh) ** 2)


def size_ratio_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """max(width ratio, height ratio) between (N, 4) and (M, 4) xyxy boxes, each ratio >= 1."""
    if a.shape[0] == 0 or b.shape[0] == 0:
        return np.zeros((a.shape[0], b.shape[0]), np.float64)
    aw = np.maximum(a[:, 2] - a[:, 0], 1e-6)[:, None]
    ah = np.maximum(a[:, 3] - a[:, 1], 1e-6)[:, None]
    bw = np.maximum(b[:, 2] - b[:, 0], 1e-6)[None, :]
    bh = np.maximum(b[:, 3] - b[:, 1], 1e-6)[None, :]
    rw = np.maximum(aw / bw, bw / aw)
    rh = np.maximum(ah / bh, bh / ah)
    return np.maximum(rw, rh)


def _solve_padded(cost: np.ndarray, valid: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    n, m = cost.shape
    big = np.full((n + m, m + n), _FORBIDDEN, np.float64)
    big[:n, :m] = np.where(valid, cost, _FORBIDDEN)
    big[np.arange(n), m + np.arange(n)] = alpha
    big[n + np.arange(m), np.arange(m)] = alpha
    big[n:, m:] = 0.0
    rows, cols = linear_sum_assignment(big)
    sel = (rows < n) & (cols < m)
    rows, cols = rows[sel], cols[sel]
    ok = valid[rows, cols]
    return rows[ok].astype(np.int64), cols[ok].astype(np.int64)


def assign(cost: np.ndarray, valid: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Gated one-to-one assignment (see module docstring).

    ``cost`` and ``valid`` are (n, m); ``alpha`` is the cost of leaving one side unmatched.
    Returns (rows, cols) of the chosen pairs, sorted by row.
    """
    n, m = valid.shape
    if n == 0 or m == 0:
        return _EMPTY, _EMPTY
    valid = valid & (cost < 2.0 * alpha)
    if not valid.any():
        return _EMPTY, _EMPTY
    row_count = valid.sum(axis=1)
    col_count = valid.sum(axis=0)
    single_rows = np.flatnonzero(row_count == 1)
    single_cols = valid[single_rows].argmax(axis=1)
    isolated = col_count[single_cols] == 1
    iso_rows = single_rows[isolated]
    iso_cols = single_cols[isolated]

    rest_rows_mask = row_count > 0
    rest_rows_mask[iso_rows] = False
    rest_cols_mask = col_count > 0
    rest_cols_mask[iso_cols] = False
    rest_rows = np.flatnonzero(rest_rows_mask)
    rest_cols = np.flatnonzero(rest_cols_mask)
    if rest_rows.size and rest_cols.size:
        sub = np.ix_(rest_rows, rest_cols)
        r, c = _solve_padded(cost[sub], valid[sub], alpha)
        rows = np.concatenate([iso_rows, rest_rows[r]])
        cols = np.concatenate([iso_cols, rest_cols[c]])
    else:
        rows, cols = iso_rows, iso_cols
    order = np.argsort(rows, kind="stable")
    return rows[order].astype(np.int64), cols[order].astype(np.int64)
