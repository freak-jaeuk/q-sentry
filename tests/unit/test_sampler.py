import unittest
from fractions import Fraction

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.ingest.sampler import PtsGridSampler


def run(fps: Fraction, seconds: float = 120.0, start: float = 0.0) -> list[float]:
    s = PtsGridSampler(0.2)
    picked = []
    n = int(float(fps) * seconds)
    for i in range(n):
        t = start + i / float(fps)
        if s.offer(t):
            picked.append(t)
    return picked


def intervals_ms(picked: list[float]) -> list[float]:
    return [1000 * (b - a) for a, b in zip(picked, picked[1:])]


class SamplerTests(unittest.TestCase):
    def check_bound(self, fps: Fraction, expect_rate: float) -> None:
        picked = run(fps)
        iv = intervals_ms(picked)
        self.assertTrue(all(160 - 1e-6 <= x <= 240 + 1e-6 for x in iv), (fps, min(iv), max(iv)))
        self.assertAlmostEqual(len(picked) / 120.0, expect_rate, delta=0.05)

    def test_25fps_every_fifth_frame(self):
        iv = intervals_ms(run(Fraction(25)))
        self.assertTrue(all(abs(x - 200) < 1e-6 for x in iv))

    def test_30fps(self):
        iv = intervals_ms(run(Fraction(30)))
        self.assertTrue(all(abs(x - 200) < 1e-6 for x in iv))

    def test_2997fps_within_bound(self):
        self.check_bound(Fraction(30000, 1001), 5.0)

    def test_125fps_alternates(self):
        iv = intervals_ms(run(Fraction(25, 2), seconds=10))
        self.assertEqual(sorted(set(round(x) for x in iv)), [160, 240])

    def test_5fps_every_frame(self):
        picked = run(Fraction(5), seconds=10)
        self.assertEqual(len(picked), 50)

    def test_low_fps_counts_skipped_grid_points(self):
        s = PtsGridSampler(0.2)
        for i in range(20):
            s.offer(i * 0.5)  # 2 fps
        self.assertEqual(s.stats.selected, 20)
        self.assertGreater(s.stats.skipped_grid_points, 0)

    def test_discontinuity_reanchors(self):
        s = PtsGridSampler(0.2)
        for i in range(50):
            s.offer(i * 0.04)
        before = s.stats.selected
        self.assertTrue(s.offer(100.0))  # jump forward > max_gap: new timeline, first frame is a sample
        self.assertEqual(s.stats.discontinuities, 1)
        self.assertTrue(s.offer(1.0) or True)  # backwards: re-anchor again
        self.assertEqual(s.stats.discontinuities, 2)
        self.assertEqual(s.stats.selected, before + 2)

    def test_duplicate_pts_is_not_a_sample(self):
        s = PtsGridSampler(0.2)
        self.assertTrue(s.offer(0.0))
        self.assertFalse(s.offer(0.0))
        self.assertEqual(s.stats.duplicate_pts, 1)

    def test_nonzero_start(self):
        picked = run(Fraction(25), seconds=4, start=1234.56)
        self.assertEqual(len(picked), 20)


if __name__ == "__main__":
    unittest.main()
