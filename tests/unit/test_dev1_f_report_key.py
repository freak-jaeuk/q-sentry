"""A rejected worker report's channel key is masked before it is quoted (supervisor, decision P2D-13;
finding D5 of the review of dev batch 1, fix round).

Dev batch 1 made the values a rejection reason shows (a channel's ``status`` and ``analysis_fps``)
masked before they are quoted, because quoting escapes a backslash or a control character and a
registered password holding one then no longer matches the mask. A channel key that is no channel
index was still quoted first (``key[:20]!r``), so such a password in a key reached the consumer's
reason and the warning in its escaped spelling. It is now shown like the values
(``supervisor._shown``: masked, cut to 24 characters, then quoted). RED: failed on the integrated
tree of dev batch 1.
"""

from __future__ import annotations

import json
import unittest

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry first)
from qsentry import supervisor  # noqa: E402
from tests.unit.test_p2d_s_supervisor import Case  # noqa: E402
from tests.unit.test_p2fix2_masking import registered  # noqa: E402

# Registered passwords whose quoted (repr) or JSON spelling differs from the password itself
SECRETS = ("Se\\cr3t-pw", "Tab\tpw99", "nl\npw77", "bell\x07pw", "uni\u2028pw", "plain-Secr3t")


class RejectedChannelKeyTests(Case):
    def spellings(self, secret: str) -> set[str]:
        return {secret, repr(secret)[1:-1], json.dumps(secret)[1:-1], json.dumps(secret, ensure_ascii=False)[1:-1]}

    def test_a_secret_in_a_channel_key_never_shows_in_the_reason_or_the_warning(self):  # RED
        iw, w = self.two_channels()
        with registered(*SECRETS):
            for secret in SECRETS:
                for key in ("x" + secret, secret, secret + "7", "y" * 30 + secret):
                    with self.subTest(secret=secret, key=key):
                        before = len(self.rc.rejected)
                        self.advance(61.0)  # past the warning's rate limit
                        self.report(w, counters={"samples": 5, "packets": 25})  # not stale
                        iw.poll()
                        rep = self.good(w)
                        rep["channels"][key] = {"samples": 1}
                        self.put(w, json.dumps(rep).encode())
                        with self.assertLogs("qsentry.supervisor", level="WARNING") as logs:
                            iw.poll()
                        self.assertEqual(len(self.rc.rejected), before + 1)
                        reason, warning = self.rc.rejected[-1][1], "\n".join(logs.output)
                        self.assertIn("channel key", reason)
                        self.assertIn("is not a channel index", reason)
                        for shown in (reason, warning):
                            for spelling in self.spellings(secret):
                                self.assertNotIn(spelling, shown)

    def test_how_a_rejected_key_is_shown(self):  # RED: quoted before it was masked
        iw, w = self.two_channels()
        cases = (("x", "'x'"), ("Se\\cr3t-pw", "'***'"), ("aSe\\cr3t-pw", "'a***'"), ("z" * 40, repr("z" * 24)))
        with registered("Se\\cr3t-pw"):
            for key, shown in cases:
                with self.subTest(key=key):
                    self.advance(61.0)
                    rep = self.good(w)
                    rep["channels"] = {key: {"samples": 1}}
                    self.put(w, json.dumps(rep).encode())
                    with self.assertLogs("qsentry.supervisor", level="WARNING"):
                        iw.poll()
                    self.assertIn(f"ValueError: channel key {shown} is not a channel index", self.rc.rejected[-1][1])
                    self.assertEqual(supervisor._shown(key), shown)


if __name__ == "__main__":
    unittest.main()
