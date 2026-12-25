"""Evaluation statistics against known values: Wilson intervals (analysis MUST-04 AC5), exact Poisson
upper bounds (Garwood table; MUST-04 AC6), percentiles and the required-positives helper (62 by the
analysis, the plan's 67 explained)."""

import math
import unittest

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.eval.stats import (exposure_needed, percentile, poisson_cdf, poisson_upper, required_positives,
                                wilson_bounds, wilson_interval, z_value)


class WilsonTests(unittest.TestCase):
    def test_z(self):
        self.assertAlmostEqual(z_value(0.95), 1.959964, places=6)
        self.assertAlmostEqual(z_value(0.90), 1.644854, places=6)

    def test_27_of_30_is_about_074_to_097(self):
        lo, hi = wilson_interval(27, 30)
        self.assertAlmostEqual(lo, 0.743789, places=6)
        self.assertAlmostEqual(hi, 0.965400, places=6)
        self.assertEqual((round(lo, 2), round(hi, 2)), (0.74, 0.97))  # analysis text '0.74~0.97'

    def test_wilson_table(self):
        # Wilson 95 % bounds of the analysis (3 decimals)
        table = {(27, 30): (0.744, 0.965), (28, 30): (0.787, 0.982), (30, 30): (0.886, 1.0), (54, 60): (0.799, 0.953),
                 (57, 60): (0.863, 0.983), (90, 100): (0.826, 0.945), (95, 100): (0.888, 0.978),
                 (135, 150): (0.842, 0.938), (143, 150): (0.907, 0.977), (180, 200): (0.851, 0.934),
                 (190, 200): (0.91, 0.973)}
        for (k, n), expected in table.items():
            lo, hi = wilson_interval(k, n)
            self.assertEqual((round(lo, 3), round(hi, 3)), expected, (k, n))

    def test_hand_computed_all_successes(self):
        # p = 1: lower = 1 / (1 + z^2 / n); 27/27 -> 1 / 1.142276 = 0.875445
        z2 = z_value() ** 2
        lo, hi = wilson_interval(27, 27)
        self.assertAlmostEqual(lo, 1.0 / (1.0 + z2 / 27), places=12)
        self.assertEqual(hi, 1.0)
        self.assertAlmostEqual(lo, 0.875445, places=6)

    def test_edges(self):
        self.assertEqual(wilson_interval(0, 10)[0], 0.0)
        self.assertEqual(wilson_interval(10, 10)[1], 1.0)
        self.assertIsNone(wilson_interval(0, 0))
        for k, n in ((5, 4), (-1, 3), (1.5, 3), (True, 3)):
            with self.assertRaises(ValueError):
                wilson_interval(k, n)
        with self.assertRaises(ValueError):
            wilson_bounds(0.5, 0)
        with self.assertRaises(ValueError):
            wilson_interval(1, 2, confidence=1.0)

    def test_lower_bound_at_exactly_090(self):
        # analysis: observed 0.90 reaches a lower bound of 0.80 from 62 trials
        self.assertLess(wilson_bounds(0.9, 61)[0], 0.80)
        self.assertGreaterEqual(wilson_bounds(0.9, 62)[0], 0.80)
        self.assertAlmostEqual(wilson_bounds(0.9, 62)[0], 0.8005, places=4)


class PoissonTests(unittest.TestCase):
    def test_garwood_table(self):
        # one-sided 95 % upper limits (chi-square(0.95, 2k + 2) / 2)
        known = {0: 2.995732, 1: 4.743865, 2: 6.295794, 3: 7.753657, 4: 9.153519, 5: 10.513035, 10: 16.962219}
        for k, expected in known.items():
            self.assertAlmostEqual(poisson_upper(k), expected, places=5, msg=str(k))

    def test_defines_the_tail(self):
        for k in (0, 1, 7, 50, 400):
            ub = poisson_upper(k)
            self.assertAlmostEqual(poisson_cdf(k, ub), 0.05, places=9, msg=str(k))
        self.assertAlmostEqual(poisson_upper(3, 0.90), 6.680783, places=5)

    def test_matches_scipy_when_available(self):
        try:
            from scipy.special import gammaincinv
        except ImportError:  # pragma: no cover
            self.skipTest("scipy not available")
        for k in (0, 1, 2, 9, 33, 250):
            self.assertAlmostEqual(poisson_upper(k), float(gammaincinv(k + 1, 0.95)), places=6, msg=str(k))

    def test_zero_alarms_rule_of_three(self):
        # analysis MUST-04 AC6: 24 channel-hours without an alarm -> upper bound about 0.125 FA/ch·h,
        # a target of 0.0125 needs about 240 channel-hours ('3 / target'; exactly -ln(0.05) / target)
        self.assertAlmostEqual(poisson_upper(0) / 24.0, 0.124822, places=6)
        self.assertEqual(round(poisson_upper(0) / 24.0, 3), 0.125)
        self.assertAlmostEqual(exposure_needed(0.0125), -math.log(0.05) / 0.0125, places=9)
        self.assertAlmostEqual(exposure_needed(0.0125), 239.658582, places=5)
        self.assertEqual(round(exposure_needed(0.0125), -1), 240.0)
        with self.assertRaises(ValueError):
            exposure_needed(0.0)
        with self.assertRaises(ValueError):
            poisson_upper(-1)

    def test_cdf(self):
        self.assertAlmostEqual(poisson_cdf(0, 2.0), math.exp(-2.0), places=12)
        self.assertAlmostEqual(poisson_cdf(2, 1.5), math.exp(-1.5) * (1 + 1.5 + 1.125), places=12)
        self.assertEqual(poisson_cdf(3, 0.0), 1.0)
        self.assertEqual(poisson_cdf(-1, 1.0), 0.0)


class PercentileTests(unittest.TestCase):
    def test_linear_interpolation(self):
        xs = [1.0, 0.4, 0.6, 1.45]
        self.assertAlmostEqual(percentile(xs, 50), 0.8)
        self.assertAlmostEqual(percentile(xs, 95), 1.0 + 0.85 * 0.45)
        self.assertEqual(percentile(xs, 0), 0.4)
        self.assertEqual(percentile(xs, 100), 1.45)
        self.assertEqual(percentile([3.0], 95), 3.0)
        with self.assertRaises(ValueError):
            percentile([], 50)
        with self.assertRaises(ValueError):
            percentile([1.0], 101)


class RequiredPositivesTests(unittest.TestCase):
    def test_62_and_the_plans_67(self):
        # analysis MUST-04 AC5: observed 0.90, lower bound 0.80 -> 62
        self.assertEqual(required_positives(0.90, 0.80), 62)
        # whole detections k = floor(0.9 n): the observed share drops below 0.90 when 0.9 n is not whole
        self.assertEqual(required_positives(0.90, 0.80, counts="floor"), 68)
        # ... and with the bound rounded to 3 decimals: the plan's 67 (60/67 -> 0.7997 shown as 0.800)
        self.assertEqual(required_positives(0.90, 0.80, counts="floor", decimals=3), 67)
        self.assertAlmostEqual(wilson_interval(60, 67)[0], 0.79969, places=5)
        # 54/60 is exactly 0.90 yet below 0.80; 55/61 passes (point estimate >= 0.90 from 61 on)
        self.assertLess(wilson_interval(54, 60)[0], 0.80)
        self.assertGreaterEqual(wilson_interval(55, 61)[0], 0.80)

    def test_other_targets(self):
        # observed 0.95 (floor, 3 decimals): 0.80 -> 33, 0.85 -> 55
        self.assertEqual(required_positives(0.95, 0.80, counts="floor", decimals=3), 33)
        self.assertEqual(required_positives(0.95, 0.85, counts="floor", decimals=3), 55)
        n = required_positives(0.80, 0.70)  # basic_only precision profile
        self.assertLess(wilson_bounds(0.8, n - 1)[0], 0.70)
        self.assertGreaterEqual(wilson_bounds(0.8, n)[0], 0.70)
        self.assertIsNone(required_positives(0.80, 0.80))  # never: the bound stays below the estimate
        with self.assertRaises(ValueError):
            required_positives(0.9, 0.8, counts="ceil")


if __name__ == "__main__":
    unittest.main()
