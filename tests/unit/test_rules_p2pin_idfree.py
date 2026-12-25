"""P2R-71 (C061): the bookkeeping of the ID-free intrusion window (MUST-04 AC1, "최근 3샘플 중
2샘플 이상").

The ID-free trigger fires on a hit sample when at least ``min_hits`` of the last ``window`` observed
samples are hits, with onset at the first hit of that window (design 14장), and re-arms after
``exit_m`` consecutive observed samples without a hit. The earlier tests never had a pattern in
which a no-hit sample leaves a full window and that changes the outcome, so the window could lose
count of its hits (an intermittently detected person then never alarms) or take a no-hit sample as
the onset without a test failing.

Explicit patterns check (firing sample, onset); a randomized test compares the engine with a direct
reading of the rule (an oracle that recomputes the window from the whole history at every sample)
over random hit / miss / unobserved sequences and several window settings. 5 fps, so 0.2 s per
sample; with the default ``max_gap_s`` 1.0 five or more unobserved samples in a row are a gap.
"""

from __future__ import annotations

import random
import unittest

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry before openvino)
from tests.unit.test_rules_helpers import DT, Driver, dets, foot_box, make_rules

GATE = {"id": "gate", "polygon": [[0.1, 0.5], [0.4, 0.5], [0.4, 0.95], [0.1, 0.95]]}  # x 100..400, y 500..950
IN = foot_box(250, 700)
OUT = foot_box(600, 700)
MAX_GAP_S = 1.0


def engine(pattern: str, window: int = 3, min_hits: int = 2, exit_m: int = 3) -> list[tuple[int, float]]:
    """H: a person in the zone; N: an observed sample without a hit (someone outside the zone); -: a
    sample that was not observed. Returns (seq, onset) of every candidate."""
    d = Driver(make_rules({"zones": [dict(GATE, exit_m=exit_m)], "rules": [
        {"id": "i", "type": "intrusion", "zone": "gate", "window": window, "min_hits": min_hits,
         "max_gap_s": MAX_GAP_S}]}))
    for ch in pattern:
        if ch == "-":
            d.skip()
        else:
            d.step(dets(IN) if ch == "H" else dets(OUT))
    return [(c.seq, round(c.onset_s, 6)) for c in d.candidates]


def oracle(pattern: str, window: int = 3, min_hits: int = 2, exit_m: int = 3) -> list[tuple[int, float]]:
    """The rule as documented, recomputed from the history at every sample: the observed samples
    since the last restart (a re-arm, or a gap longer than max_gap_s between two observed samples)
    form the history; a hit fires outside an episode when at least min_hits of the last ``window``
    of them are hits, with onset at the first hit among those; exit_m consecutive observed misses
    end the episode and restart the history after the last of them."""
    out: list[tuple[int, float]] = []
    hist: list[tuple[int, bool]] = []  # (seq, hit) of the observed samples since the last restart
    episode = False
    misses = 0
    last_t = None
    for k, ch in enumerate(pattern):
        if ch == "-":
            continue
        t = round(k * DT, 6)
        if last_t is not None and t - last_t > MAX_GAP_S + 1e-6:
            hist, episode, misses = [], False, 0
        last_t = t
        if ch == "H":
            misses = 0
            hist.append((k, True))
            recent = hist[-window:]
            hits = [j for j, h in recent if h]
            if not episode and len(hits) >= min_hits:
                out.append((k, round(hits[0] * DT, 6)))
                episode = True
        else:
            misses += 1
            if episode and misses >= exit_m:
                hist, episode = [], False
            else:
                hist.append((k, False))
    return out


class WindowPatternTests(unittest.TestCase):
    def test_a_miss_leaving_the_window_does_not_cost_a_hit(self):
        # HNNHH: the first hit has left the window [N, H, H]; two hits remain, onset at the first
        # of them (0.6), not at the miss that opens the window (0.4).
        self.assertEqual(engine("HNNHH"), [(4, 0.6)])
        # HNNHNH: the window [H, N, H] at seq 5 holds two hits although misses left it before.
        self.assertEqual(engine("HNNHNH"), [(5, 0.6)])
        self.assertEqual(engine("HNHNH"), [(2, 0.0)])

    def test_intermittent_person_alarms_again_after_rearming(self):
        # Fires at 4 (onset 0.6); three misses re-arm; fires again at 12 with onset 2.2.
        self.assertEqual(engine("HNNHHNNNHNNHH"), [(4, 0.6), (12, 2.2)])

    def test_explicit_patterns_agree_with_the_oracle(self):
        for pattern in ("HNNHH", "HNNHNH", "HNHNH", "HNNHHNNNHNNHH", "HNNHNNHNNH", "HH-----HH", "HN----H"):
            with self.subTest(pattern=pattern):
                self.assertEqual(engine(pattern), oracle(pattern))

    def test_random_sequences_agree_with_the_oracle(self):
        rng = random.Random(70421)
        settings = ((3, 2, 3), (3, 2, 1), (4, 2, 2), (5, 3, 3), (2, 2, 1), (1, 1, 3))
        for window, min_hits, exit_m in settings:
            bad = []
            fired = 0
            for _ in range(60):
                p_hit = rng.uniform(0.2, 0.8)
                p_skip = rng.choice((0.0, 0.0, 0.15, 0.4))
                pattern = "".join("-" if rng.random() < p_skip else ("H" if rng.random() < p_hit else "N")
                                  for _ in range(30))
                got = engine(pattern, window, min_hits, exit_m)
                fired += len(got)
                if got != oracle(pattern, window, min_hits, exit_m):
                    bad.append(pattern)
            with self.subTest(window=window, min_hits=min_hits, exit_m=exit_m):
                self.assertEqual(bad[:3], [], f"{len(bad)} of 60 sequences differ from the oracle")
                self.assertGreater(fired, 0)


if __name__ == "__main__":
    unittest.main()
