"""A spelling of the media root inside a URL's user information is left to the URL masking (dev batch
1, seventh round).

Case 1: ``MediaWorker._err`` cut the plain text at every occurrence of the root that the
boundary rules take (rules v2, ``test_dev1_l_root_mask``) and masked each piece alone. An occurrence
of a relative root (library use) inside a URL's user information cut that user information off its
'@'. With the root 'media' in 'cannot open rtsp://admin:pw,media?token=x@cam/s', the piece after the
root was masked alone, where ``password=``-style masking took 'x@cam/s' as token's value and the '@'
went with it; the records mask the text again (``_fail``'s ``mask_text``, the media line's
``mask_capped``), found no '@' either, and kept 'rtsp://admin:pw,<media>?token=***'. The same with '&'
and '#' after the root (new in rules v2) and with ',', ')' and ';' (the fifth round too). The relative root
'p@ss' in 'rtsp://u:pw,p@ss,h/s' holds the user information's last '@': both rounds showed 'pw'.
``safe_exc`` shows 'rtsp://***@cam/s' and 'rtsp://***@ss,h/s'.

Now ``_err`` finds the occurrences with a search loop and does not cut one that starts inside a URL's
user information as masking finds it in the plain text (``masking.userinfo_spans``: from the first
character after '://' to the '@' that masking keeps, that '@' included); the search goes on at the
next character. That URL's user information comes out as ``safe_exc`` shows it. Only spellings that
do not start with '/' can start there (the user information runs up to the first '/'), so an absolute
root's text is the sixth round's (pin: a fixed sample against the sixth round's construction, a split
at every occurrence). The fuzz of ``test_dev1_l_root_mask`` reads the same rule with the regular
expression the masking module documents.

Case 2 (a registered secret holding '<', '>' or '*' that matches text around
'<media>' or a mask) is documented only (design 16장 저장).

Tests marked RED fail on the tree of the sixth round; pins pass there, except the two pins of
``userinfo_spans``, which cannot run there (no such function: AttributeError).

Second pass of the seventh round, after the round's two reviews. The adversarial review (N1) found
that no test pinned where the search goes on after an occurrence left to the URL masking: a copy of
``_err`` that goes on after the occurrence's end (``m.end()``) passed this module and
``test_dev1_l_root_mask``. A self-overlapping relative root now pins the next character
(``test_after_an_occurrence_left_the_search_goes_on_at_the_next_character``: fails on that copy,
passes on the first pass's tree). The other review (N4) found that the index warning
(``MediaWorker._index``: 'media index append failed') wrote ``_err``'s text without masking it again
as a whole, unlike the records, so only the product's logging filter (``setup_logging``) hid a
parameter value cut at the root ('token=<media>/abc'); the warning now masks it with ``mask_text``
(``IndexWarningTests``: RED on the first pass's tree).
"""

from __future__ import annotations

import errno
import os
import random
import re
import time
import unittest
from pathlib import Path
from unittest import mock

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry first)
from tests.unit.test_dev1_h_error_texts import Base, rendered
from tests.unit.test_dev1_j_root_mask import registered
from tests.unit.test_dev1_k_root_mask import in_folder
from tests.unit.test_dev1_l_root_mask import EIO_TEXT, REQUEST, WORKER_LOG, records, worker
from tests.unit import test_p2fix_merge_masking  # its CASES (the module: no TestCase imported here)
from qsentry.common import masking
from qsentry.common.event_types import MediaState
from qsentry.common.masking import MASK, mask_text, safe_exc
from qsentry.media import worker as media_worker
from qsentry.media.config import MediaConfig
from qsentry.media.worker import MediaWorker

KEYS = ("error", "reason", "last_error", "line error", "line reason")
# The user information as the masking module documents it: group 1, up to the last '@' of the run.
USERINFO = re.compile(r"[A-Za-z][A-Za-z0-9+.\-]*://([^/\s'\"]+)@")
TYPES = (RuntimeError, ValueError, OSError, PermissionError, KeyError)


def sixth_round_err(w, exc: BaseException) -> str:
    """``_err`` of the sixth round: the plain text cut at every occurrence of the root (the same
    pattern, ``worker._root_pattern``), each piece masked alone, the pieces joined with '<media>'."""
    pieces = media_worker._root_pattern(w.root, w._root_built).split(str(exc))
    return f"{type(exc).__name__}: " + "<media>".join(mask_text(piece) for piece in pieces)


def masked_at(text: str, spans: list[tuple[int, int]]) -> str:
    """``text`` with ``text[start:at]`` replaced by the mask for each (start, at) of ``spans``."""
    out, pos = [], 0
    for start, at in spans:
        out += (text[pos:start], MASK)
        pos = at
    out.append(text[pos:])
    return "".join(out)


def sample_text(rnd: random.Random, spellings: tuple[str, ...]) -> str:
    """1 to 5 segments: a spelling with an ending, a URL (its user information, host and path may hold
    spellings), a parameter or noise, joined by random separators."""
    def piece() -> str:
        return rnd.choice(spellings + ("u", "pw", "admin", "x", "s3cret!"))

    segments = []
    for _ in range(rnd.randint(1, 5)):
        kind = rnd.random()
        if kind < 0.35:
            spelling = rnd.choice(spellings)
            segments.append(spelling + rnd.choice(("", "/x.jpg", ":", ": x", ".", "?a=1", "&b", "#f", ")", ",")))
        elif kind < 0.75:
            info = rnd.choice(("", f"{piece()}@", f"{piece()}:{piece()}@", f"u,{piece()},x:pw@",
                               f"u:pw,{piece()}{rnd.choice('?&#,);')}token=x@", f"u:pw,{piece()},", f"u:{piece()}@@"))
            path = rnd.choice(("", "/s", "/" + piece(), "?token=hunter2"))
            scheme = rnd.choice(("rtsp", "http", "file", "Rtsp+x"))
            host = rnd.choice(("h", "cam", piece()))
            segments.append(f"{scheme}://{info}{host}{path}")
        elif kind < 0.85:
            key = rnd.choice(("token=", "password=", "pwd="))
            segments.append(key + rnd.choice((piece(), piece() + "/abc", "hunter2")))
        else:
            segments.append(rnd.choice(("cannot open", "failed", "<media>", MASK, "@", "://", "카메라", "'", '"', "\n")))
    return "".join(s + rnd.choice((" ", "", ",", "'", ": ", "\t", ";")) for s in segments)


class UserInformationTests(Base):
    """Case 1: a relative root (library use, the worker built in the test's folder) inside a URL's
    user information; each text through ``_err`` and the records (``_fail``, the media line)."""

    def check(self, root: str, text: str, kept: str) -> None:
        """``_err`` gives what ``safe_exc`` shows, ``kept``, and so does every record."""
        with in_folder(self.base):
            w = worker(Path(root))
            exc = RuntimeError(text)
            self.assertEqual(safe_exc(exc), f"RuntimeError: {kept}")
            self.assertEqual(w._err(exc), safe_exc(exc))
            got = records(self, w, exc)
        for key, shown in got.items():
            self.assertNotIn("pw", shown, key)
        self.assertEqual(got, dict.fromkeys(KEYS, safe_exc(exc)))

    def test_a_root_before_a_parameter_inside_the_user_information(self):  # RED: 'pw' shown (case 1)
        # The piece after the root ('?token=x@cam/s') was masked alone: token's value took the '@'.
        for sep in ("?", "&", "#", ",", ")", ";"):
            with self.subTest(sep=sep):
                self.check("media", f"cannot open rtsp://admin:pw,media{sep}token=x@cam/s",
                           "cannot open rtsp://***@cam/s")

    def test_a_root_that_holds_or_starts_at_the_last_at(self):  # RED: 'pw' shown
        # The root's part after that '@' shows, as in safe_exc ('ss', 'cam').
        for root, text, kept in (("p@ss", "cannot open rtsp://u:pw,p@ss,h/s", "cannot open rtsp://***@ss,h/s"),
                                 ("@cam", "cannot open rtsp://u:pw,@cam/s", "cannot open rtsp://***@cam/s")):
            with self.subTest(root=root):
                self.check(root, text, kept)

    def test_a_root_inside_the_user_information_is_not_cut(self):  # RED: 'rtsp://u,<media>,x:pw@h/s'
        # The sixth round's _err showed 'pw' here; its records hid it (they mask the whole text again).
        with self.subTest(text="cannot open rtsp://u,media,x:pw@h/s"):
            self.check("media", "cannot open rtsp://u,media,x:pw@h/s", "cannot open rtsp://***@h/s")
        with in_folder(self.base):
            w = worker(Path("media"))
            for text, body in (("media/x.jpg: rtsp://u:pw,media,x@h/s", "<media>/x.jpg: rtsp://***@h/s"),
                               ("rtsp://a,media,b@h/s and rtsp://c:pw@media/s",
                                "rtsp://***@h/s and rtsp://***@<media>/s")):
                with self.subTest(text=text):  # an occurrence outside every user information is still cut
                    self.assertEqual(w._err(RuntimeError(text)), f"RuntimeError: {body}")

    def test_after_an_occurrence_left_the_search_goes_on_at_the_next_character(self):  # pin (N1)
        # The relative root 'x@y/x@y' starts at the 'x' (10) of the user information 'qa@x' (7 to 11,
        # its '@' at 11) and again at the '/' after it (14, overlapping the first). The first is left
        # to the URL masking and the search goes on at 11, so the second is cut. Going on after the
        # first's end (17) left the second whole: 'rtsp://***@y/x@y/x@y/x@yba' (a copy of _err).
        text = "rtsp://qa@x@y/x@y/x@y/x@yba"
        with in_folder(self.base):
            w = worker(Path("x@y/x@y"))
            exc = RuntimeError(text)
            self.assertEqual(w._err(exc), "RuntimeError: rtsp://***@y/<media>/x@yba")
            self.assertEqual(records(self, w, exc), dict.fromkeys(KEYS, "RuntimeError: rtsp://***@y/<media>/x@yba"))

    def test_many_occurrences_inside_user_information_cost_linear_time(self):  # RED: '<media>' in each
        # 20,000 URLs, each with the root inside its user information: every occurrence is left, and
        # the spans are looked up by bisection (about 0.06 s here; a scan of all spans per occurrence
        # took about 10 s).
        with in_folder(self.base):
            w = worker(Path("media"))
            exc = RuntimeError("a://u,media,x@" * 20000)
            t0 = time.perf_counter()
            got = w._err(exc)
            elapsed = time.perf_counter() - t0
        self.assertEqual(got, "RuntimeError: " + f"a://{MASK}@" * 20000)
        self.assertEqual(got, safe_exc(exc))
        self.assertLess(elapsed, 1.0)


class SpanTests(unittest.TestCase):
    def test_the_spans_are_what_the_url_masking_masks(self):  # pin (no such function before)
        rnd = random.Random(20261222)
        alphabet = "aZ9+.-:/@ \t\n'\"x\u00a0\u00e9,;?&#=:/@"
        texts = list(test_p2fix_merge_masking.LinearUserinfoTests.CASES)
        texts += ["".join(rnd.choice(alphabet) for _ in range(rnd.randint(0, 40))) for _ in range(20000)]
        pieces = ("rtsp://", "Rtsp+x.1-://", "a", "B1", ":", "/", "@", "u:p@", " ", "'", '"', "x.y", "-", "://",
                  "media", ",", "\t", "?token=", "@@")
        texts += ["".join(rnd.choice(pieces) for _ in range(rnd.randint(1, 60))) for _ in range(5000)]
        mismatches, with_spans = [], 0
        for text in texts:
            spans = masking.userinfo_spans(text)
            with_spans += bool(spans)
            ends = [-1] + [at for _, at in spans]
            for (start, at), before in zip(spans, ends):
                self.assertTrue(before < start < at, (text, spans))  # in order, disjoint, not empty
                self.assertEqual(text[at], "@", (text, spans))
            if masked_at(text, spans) != masking._mask_userinfo(text):
                mismatches.append(text)
            if spans != [m.span(1) for m in USERINFO.finditer(text)]:  # the documented pattern's
                mismatches.append(text)
        self.assertEqual(mismatches[:5], [])
        self.assertGreater(with_spans, 2000)

    def test_the_spans_cost_linear_time(self):  # pin (no such function before)
        run = "a" * 60000
        for text, expected in ((run, []), (run + "://u:p@h/", [(60003, 60006)]), ("ab1" * 20000 + " x", []),
                               ("a://" * 15000, []), ("a:" * 30000 + "//u@h", [(60002, 60003)]),
                               ("x://u@" * 10000, [(4 + 6 * i, 5 + 6 * i) for i in range(10000)])):
            t0 = time.perf_counter()
            spans = masking.userinfo_spans(text)
            elapsed = time.perf_counter() - t0
            self.assertEqual(spans, expected, text[:20])
            self.assertLess(elapsed, 0.05, (len(text), elapsed))  # a backtracking pattern took seconds


class UnchangedTests(Base):
    def test_a_root_outside_the_user_information_is_still_cut(self):  # pin
        with in_folder(self.base):
            w = worker(Path("media"))
            for text, body in (("cannot open rtsp://cam,media/s", "cannot open rtsp://cam,<media>/s"),  # the host
                               ("cannot open rtsp://u:pw@cam,media/s", "cannot open rtsp://***@cam,<media>/s"),
                               ("cannot open rtsp://u:pw@media/s", "cannot open rtsp://***@<media>/s"),
                               ("cannot open rtsp://u:pw@h/media/x", "cannot open rtsp://***@h/<media>/x")):
                with self.subTest(text=text):
                    self.assertEqual(w._err(RuntimeError(text)), f"RuntimeError: {body}")

    def test_only_occurrences_inside_user_information_change(self):  # pin: a fixed sample of 2,000 texts
        # An absolute root's spellings start with '/', which ends a user information: none starts in
        # one, and its text is the sixth round's on every text. A relative root's text is the sixth
        # round's on every text in which no occurrence (as the sixth round cut them) starts inside one.
        rnd = random.Random(20261222)
        roots = ("/srv/media", "/p@ss/m", "//admin", "/srv/m:", "/a b/media", "media", "p@ss", "admin", "m.d")
        counts = {"absolute": 0, "relative": 0, "cut": 0, "with user information": 0, "changed": 0}
        with in_folder(self.base), registered("s3cret!", "hunter2"):
            for i in range(2000):
                root = Path(roots[i % len(roots)])
                w = worker(root)
                text = sample_text(rnd, (str(root), w._root_built, str(root).rsplit("/", 1)[-1]))
                exc = TYPES[i % len(TYPES)](text)
                kind = "absolute" if root.is_absolute() else "relative"
                counts[kind] += 1
                spans = [m.span(1) for m in USERINFO.finditer(str(exc))]
                cut = [m.start() for m in media_worker._root_pattern(root, w._root_built).finditer(str(exc))]
                counts["cut"] += bool(cut)
                counts["with user information"] += bool(spans)
                if any(a <= s <= b for s in cut for a, b in spans):
                    self.assertEqual(kind, "relative", repr(text))
                    counts["changed"] += 1
                    continue
                self.assertEqual(w._err(exc), sixth_round_err(w, exc), repr(text))
        self.assertGreater(counts["cut"], 1000, counts)
        self.assertGreater(counts["with user information"], 700, counts)
        self.assertGreater(counts["changed"], 50, counts)


class IndexWarningTests(Base):
    def test_the_index_warning_masks_the_text_again_as_a_whole(self):  # RED: 'token=<media>/abc' shown
        # A live worker whose index append fails with an OSError naming 'token=<root>/abc': _err masks
        # each piece alone, so its text keeps the value's part after the root; the warning masks that
        # text again as a whole, like the records (the message as logged: no logging filter here).
        root = self.base / "install-q7" / "media"
        w = MediaWorker(MediaConfig(min_free_mb=0.0, fsync=False), root, live=True, wall_ns=lambda: 1)
        name = f"token={root}/abc"
        exc = OSError(errno.EIO, os.strerror(errno.EIO), name)
        self.assertEqual(w._err(exc), f"OSError: {EIO_TEXT}: {rendered(name, 'token=<media>/abc')}")
        with mock.patch.object(w.index, "append", side_effect=exc), self.assertLogs(WORKER_LOG, "WARNING") as logs:
            w._index(REQUEST, MediaState.COMPLETE, 10, "ab")
        (message,) = [r.getMessage() for r in logs.records]
        self.assertEqual(message, f"media index append failed: OSError: {EIO_TEXT}: {rendered(name, 'token=***')}")
        self.assertNotIn("/abc", message)


if __name__ == "__main__":
    unittest.main()
