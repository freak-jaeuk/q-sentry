"""Adversarial tests of the duplicate-box suppression (qsentry.track.dedup.dedup_mask) from the
branch's tester (the file is named test_rules_* to stay within the branch's test files).

* A brute-force greedy reference on random clustered inputs: ties, chains, unknown class ids, other
  class groupings, inverted, empty and non-finite boxes.
* Defect found in review: huge finite coordinates overflowed the area arithmetic (floating-point
  warnings, NaN IoUs). Such boxes are now malformed like non-finite ones (the tracker ignores
  boxes beyond 1e5 px too).
"""

from __future__ import annotations

import math
import unittest
import warnings

import numpy as np

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry before openvino)
from qsentry.common.types import ProductClass
from qsentry.track.config import DEFAULT_CLASS_GROUPS
from qsentry.track.dedup import MAX_COORD_PX, dedup_mask, group_table

PERSON, BICYCLE, CAR, MOTORCYCLE, BUS, TRUCK = (int(c) for c in ProductClass)


def reference(boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray, groups, thr: float) -> list[bool]:
    """Plain greedy: in order of score (descending), class id, index, keep a box unless it overlaps
    a kept box of its group with IoU >= thr. Malformed boxes are kept and never suppress."""
    table = group_table(groups).tolist()
    n = len(scores)

    def group(c: int):
        return table[c] if 0 <= c < len(table) else ("unknown", c)

    def sane(i: int) -> bool:
        return all(math.isfinite(v) and abs(v) <= MAX_COORD_PX for v in boxes[i]) and math.isfinite(scores[i])

    def iou(a, b) -> float:
        iw = min(a[2], b[2]) - max(a[0], b[0])
        ih = min(a[3], b[3]) - max(a[1], b[1])
        inter = max(iw, 0.0) * max(ih, 0.0)
        area_a = max(a[2] - a[0], 0.0) * max(a[3] - a[1], 0.0)
        area_b = max(b[2] - b[0], 0.0) * max(b[3] - b[1], 0.0)
        union = area_a + area_b - inter
        return inter / union if union > 0.0 else 0.0

    keep = [True] * n
    kept: list[int] = []
    for i in sorted((i for i in range(n) if sane(i)), key=lambda i: (-scores[i], classes[i], i)):
        b = boxes[i].tolist()
        if any(group(classes[j]) == group(classes[i]) and iou(b, boxes[j].tolist()) >= thr for j in kept):
            keep[i] = False
        else:
            kept.append(i)
    return keep


def random_case(rng: np.random.Generator):
    n = int(rng.integers(0, 70))
    base = np.column_stack([rng.uniform(0, 1500, n), rng.uniform(0, 900, n)])
    wh = rng.uniform(5, 300, (n, 2))
    boxes = np.column_stack([base, base + wh])
    # clusters: copy some boxes with small offsets so that many pairs sit around the threshold
    for k in range(n):
        if k and rng.random() < 0.5:
            src = boxes[int(rng.integers(0, k))]
            boxes[k] = src + rng.normal(0, rng.choice([0.5, 2.0, 6.0]), 4)
    scores = np.round(rng.uniform(0.3, 1.0, n), 1)  # many ties
    classes = rng.choice([PERSON, BICYCLE, CAR, MOTORCYCLE, BUS, TRUCK, 7, 99, -1], n,
                         p=[0.2, 0.05, 0.25, 0.05, 0.1, 0.25, 0.04, 0.03, 0.03])
    if n:
        bad = rng.random(n)
        boxes[bad < 0.03, 0] = np.nan
        boxes[(bad >= 0.03) & (bad < 0.06)] = boxes[(bad >= 0.03) & (bad < 0.06)][:, [2, 3, 0, 1]]  # inverted
        scores[(bad >= 0.06) & (bad < 0.08)] = np.nan
    return boxes, scores, classes


class ReferenceTests(unittest.TestCase):
    def test_matches_the_brute_force_greedy(self):
        rng = np.random.default_rng(2026)
        groupings = [DEFAULT_CLASS_GROUPS, tuple((c.label,) for c in ProductClass), (("car", "truck"), ("person",))]
        cases = 0
        for k in range(400):
            boxes, scores, classes = random_case(rng)
            groups = groupings[k % 3]
            thr = float(rng.choice([0.5, 0.8, 0.9, 0.95, 1.0]))
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                got = dedup_mask(boxes, scores, classes, groups, thr).tolist()
            want = reference(boxes, scores, classes, groups, thr)
            self.assertEqual(got, want, f"case {k}")
            cases += not all(want)
        self.assertGreater(cases, 150)  # the generator does produce suppressions

    def test_permutation_changes_nothing_but_ties(self):
        rng = np.random.default_rng(7)
        for _ in range(100):
            boxes, scores, classes = random_case(rng)
            scores = scores + rng.uniform(0, 1e-3, scores.shape)  # no ties, so the order of input does not matter
            keep = dedup_mask(boxes, scores, classes)
            perm = rng.permutation(len(scores))
            keep_p = dedup_mask(boxes[perm], scores[perm], classes[perm])
            np.testing.assert_array_equal(keep[perm], keep_p)


class HugeCoordinateTests(unittest.TestCase):
    def test_huge_finite_boxes_are_malformed_and_raise_no_warnings(self):
        boxes = np.array([[1e308, 0.0, 1.5e308, 10.0], [1e308, 0.0, 1.5e308, 10.0], [-1e308, 0.0, 1e308, 10.0],
                          [0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 10.0], [2e5, 0.0, 2e5 + 10.0, 10.0],
                          [2e5, 0.0, 2e5 + 10.0, 10.0]])
        scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            keep = dedup_mask(boxes, scores, np.full(7, CAR))
        self.assertEqual(keep.tolist(), [True, True, True, True, False, True, True])


if __name__ == "__main__":
    unittest.main()
