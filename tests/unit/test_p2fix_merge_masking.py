"""common/masking.py after the integration step (MB2 handoff P2R-16 review R1-2).

* ``mask_text`` masks URL user information in one linear pass. The previous pattern
  ``[A-Za-z][A-Za-z0-9+.-]*://...`` backtracked from every start position of a run of letters or
  digits (about 1.5 s for 40,000 characters), and every log record, ``safe_exc`` and the media
  worker's error texts paid that. The matches are exactly the previous ones: compared here with the
  previous regular expression on targeted and on random texts.
* ``mask_capped`` (moved from media/remote.py, where it stays as ``_mask_capped``) is the bounded
  ``mask_text(text)[:limit]`` that the incident layer now also applies to media error and reason
  texts, so they are the same in both layouts (MUST-13 AC2).
"""

import random
import re
import time
import unittest

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.common import masking
from qsentry.common.masking import MASK, mask_text

# The previous user-information pattern and replacement, kept as the reference.
_OLD_USERINFO_RE = re.compile(r"(?P<scheme>[A-Za-z][A-Za-z0-9+.\-]*://)(?P<userinfo>[^/\s'\"]+)@")


def old_userinfo(text: str) -> str:
    return _OLD_USERINFO_RE.sub(lambda m: f"{m.group('scheme')}{MASK}@", text)


class LinearUserinfoTests(unittest.TestCase):
    CASES = [
        "", "rtsp://admin:pw@cam/s", "1rtsp://admin:pw@cam/s", "err=-rtsp://admin:pw@h/", "x://a@b@c/d",
        "a://x://u@h", "://u@h", "rtsp://@h", "rtsp://u@", "rtsp:/u@h", "RTSP+tcp.v-1://u:p@h:554/x",
        "rtsp://u:p@h rtsp://v:q@k/p", "'rtsp://u:p@h'", '"http://u@h"', "rtsp://u:p\t@h", "a:///u@h",
        "http://u\u00a0p@h", "\u00e9rtsp://u@h", "rtsp://us\u00e9r@h", "1.2://u@h", "-a://u@h", "a1+.-://u@h",
        "see rtsp://a:b@c/d and http://e:f@g/h?password=x", "rtsp://u:p@h@i/j@k", "rtsp://u:p@h:/x@y",
    ]

    def test_same_matches_as_the_previous_pattern(self):
        for text in self.CASES:
            self.assertEqual(masking._mask_userinfo(text), old_userinfo(text), repr(text))

    def test_same_matches_on_random_texts(self):
        rng = random.Random(20261128)
        alphabet = "ab9+.-:/@ \t'\"x\u00a0\u00e9:/@"
        for _ in range(20000):
            text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 40)))
            self.assertEqual(masking._mask_userinfo(text), old_userinfo(text), repr(text))
        for _ in range(2000):  # longer texts made of URL-like pieces
            parts = [rng.choice(["rtsp://", "a", "B1", ":", "/", "@", "u:p@", " ", "'", "x.y", "-", "://"])
                     for _ in range(rng.randint(1, 60))]
            text = "".join(parts)
            self.assertEqual(masking._mask_userinfo(text), old_userinfo(text), repr(text))

    def test_mask_text_masks_as_before(self):
        self.assertEqual(mask_text("open 'rtsp://admin:s3cr@t@10.0.0.5/stream2' failed"),
                         f"open 'rtsp://{MASK}@10.0.0.5/stream2' failed")
        self.assertEqual(mask_text("1rtsp://admin:pw@cam/s"), f"1rtsp://{MASK}@cam/s")
        self.assertEqual(mask_text("err=-rtsp://admin:pw@h/"), f"err=-rtsp://{MASK}@h/")

    def test_long_runs_cost_linear_time(self):
        run = "a" * 60000
        for text, expected in ((run, run), (run + "://u:p@h/", run + f"://{MASK}@h/"),
                               ("ab1" * 20000 + " x", "ab1" * 20000 + " x"), ("a://" * 15000, "a://" * 15000),
                               ("a:" * 30000 + "//u@h", "a:" * 29999 + f"a://{MASK}@h")):
            t0 = time.perf_counter()
            masked = mask_text(text)
            elapsed = time.perf_counter() - t0
            self.assertEqual(masked, expected, text[:20])
            self.assertLess(elapsed, 0.05, (len(text), elapsed))  # the old pattern took seconds


class MaskCappedTests(unittest.TestCase):
    def test_short_texts_are_masked_and_cut(self):
        mask_capped = masking.mask_capped
        self.assertEqual(mask_capped("rtsp://u:p@h/x"), f"rtsp://{MASK}@h/x")
        self.assertEqual(mask_capped("x" * 3000), "x" * 1000)
        self.assertEqual(mask_capped("y" * 300, 100), "y" * 100)

    def test_remote_uses_the_same_function(self):
        from qsentry.media import remote

        self.assertIs(remote._mask_capped, masking.mask_capped)
        text = "e " * 2000 + "rtsp://u:p@h/x"
        self.assertEqual(remote._mask_capped(text), mask_text(text)[:1000])


if __name__ == "__main__":
    unittest.main()
