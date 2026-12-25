"""Statistics of the evaluation report (stdlib only, deterministic).

* Wilson score interval of a proportion (recall, precision, specificity; analysis MUST-04 AC5).
* Exact one-sided upper bound of a Poisson rate (FA/ch·h; MUST-04 AC6). With no events it is
  -ln(1 - confidence) / exposure = 2.996 / hours at 95 %, which the analysis rounds to the
  'rule of three' (3 / hours).
* Percentiles with linear interpolation between order statistics (numpy's default method).
* :func:`required_positives`: how many positives the AC5 gate needs.
"""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Sequence


def _check_confidence(confidence: float) -> float:
    c = float(confidence)
    if not 0.0 < c < 1.0:
        raise ValueError(f"confidence must be between 0 and 1, got {confidence!r}")
    return c


def z_value(confidence: float = 0.95) -> float:
    """Two-sided standard normal quantile (1.959964 for 0.95)."""
    c = _check_confidence(confidence)
    return NormalDist().inv_cdf(0.5 + c / 2.0)


def wilson_bounds(p: float, n: float, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval of an observed proportion ``p`` over ``n`` trials (``n`` > 0; ``p``
    need not be a ratio of whole numbers)."""
    if not 0.0 <= p <= 1.0 or not n > 0:
        raise ValueError(f"need 0 <= p <= 1 and n > 0, got p={p!r}, n={n!r}")
    return _wilson(p, n, z_value(confidence))


def _wilson(p: float, n: float, z: float) -> tuple[float, float]:
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = p + z2 / (2.0 * n)
    half = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))
    lo = 0.0 if p == 0.0 else (centre - half) / denom
    hi = 1.0 if p == 1.0 else (centre + half) / denom
    return max(0.0, lo), min(1.0, hi)


def wilson_interval(k: int, n: int, confidence: float = 0.95) -> tuple[float, float] | None:
    """Wilson score interval of ``k`` successes in ``n`` trials; None when ``n`` is 0."""
    if isinstance(k, bool) or isinstance(n, bool) or int(k) != k or int(n) != n or not 0 <= k <= n:
        raise ValueError(f"need whole numbers 0 <= k <= n, got k={k!r}, n={n!r}")
    if n == 0:
        return None
    return wilson_bounds(k / n, n, confidence)


def poisson_cdf(k: int, mean: float) -> float:
    """P(X <= k) for a Poisson variable with the given mean. Terms more than 12 standard
    deviations (+ 10) from the mean are left out: their share is below 1e-30."""
    if k < 0:
        return 0.0
    if mean <= 0.0:
        return 1.0
    spread = 12.0 * math.sqrt(mean + 1.0) + 10.0
    first = max(0, int(mean - spread))
    last = min(k, int(mean + spread) + 1)
    if last < first:  # k lies far below the mean
        return 0.0
    log_mean = math.log(mean)
    logs = [-mean + i * log_mean - math.lgamma(i + 1.0) for i in range(first, last + 1)]
    top = max(logs)
    return min(1.0, math.exp(top) * math.fsum(math.exp(x - top) for x in logs))


def poisson_upper(k: int, confidence: float = 0.95) -> float:
    """Exact (Garwood) one-sided upper confidence bound of a Poisson mean after observing ``k``
    events: the mean at which P(X <= k) = 1 - confidence (chi-square quantile(2k + 2) / 2).
    k = 0 gives -ln(1 - confidence) = 2.9957 at 95 %; k = 1, 2 give 4.7439, 6.2958."""
    if isinstance(k, bool) or int(k) != k or k < 0:
        raise ValueError(f"k must be a whole number >= 0, got {k!r}")
    k = int(k)
    alpha = 1.0 - _check_confidence(confidence)
    if k == 0:
        return -math.log(alpha)
    lo, hi = float(k), 2.0 * k + 10.0
    while poisson_cdf(k, hi) > alpha:
        lo, hi = hi, 2.0 * hi
    for _ in range(200):  # bisection: the cdf falls as the mean grows
        mid = 0.5 * (lo + hi)
        if poisson_cdf(k, mid) > alpha:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-12 * hi:
            break
    return 0.5 * (lo + hi)


def exposure_needed(target_rate: float, confidence: float = 0.95) -> float:
    """Exposure (e.g. channel-hours) with zero events whose upper bound equals ``target_rate``:
    -ln(1 - confidence) / target (239.7 channel-hours for 0.0125 FA/ch·h; the analysis rounds
    the numerator to 3, MUST-04 AC6 '3 ÷ 목표')."""
    if not target_rate > 0.0 or not math.isfinite(target_rate):
        raise ValueError(f"target rate must be a positive number, got {target_rate!r}")
    return poisson_upper(0, confidence) / target_rate


def percentile(values: Sequence[float], q: float) -> float:
    """``q``-th percentile (0..100), linear interpolation between order statistics."""
    if not values:
        raise ValueError("percentile of no values")
    if not 0.0 <= q <= 100.0:
        raise ValueError(f"q must be within 0..100, got {q!r}")
    xs = sorted(values)
    pos = (len(xs) - 1) * q / 100.0
    i = int(math.floor(pos))
    j = min(i + 1, len(xs) - 1)
    return xs[i] + (xs[j] - xs[i]) * (pos - i)


def required_positives(observed: float = 0.90, lower: float = 0.80, confidence: float = 0.95, *,
                       counts: str = "exact", decimals: int | None = None, max_n: int = 100_000) -> int | None:
    """Smallest number of trials at which the Wilson lower bound of an observed proportion
    reaches ``lower`` (None if not within ``max_n``; never when ``observed`` <= ``lower``).

    ``counts="exact"`` takes the observed proportion as exact: 62 trials for 0.90 / 0.80
    (analysis MUST-04 AC5); the bound then grows with n, so every larger n passes too.
    ``counts="floor"`` uses whole successes k = floor(observed * n), so the observed share is at
    most ``observed``: first reached at 68 for 0.90 / 0.80, and at 67 when the bound is also
    rounded to ``decimals=3``, which is where the planned 67 comes from (60/67 = 0.896 gives
    0.79969, shown as 0.800). These are *first* crossings, not thresholds: the floored share
    dips whenever observed * n is not whole (63/71 = 0.887 gives 0.793; the bound holds for
    every n only from 74).
    """
    if counts not in ("exact", "floor"):
        raise ValueError(f"counts must be 'exact' or 'floor', got {counts!r}")
    if not 0.0 < observed <= 1.0 or not 0.0 <= lower < 1.0:
        raise ValueError(f"need 0 < observed <= 1 and 0 <= lower < 1, got {observed!r}, {lower!r}")
    if observed <= lower:
        return None
    z = z_value(confidence)
    for n in range(1, int(max_n) + 1):
        p = observed if counts == "exact" else math.floor(observed * n + 1e-9) / n
        lb = _wilson(p, n, z)[0]
        if decimals is not None:
            lb = round(lb, decimals)
        if lb >= lower:
            return n
    return None
