"""A registered secret that changes a URL's user information no longer lets the media records show what
``safe_exc`` hides (dev batch 1, eighth round).

The cause: ``mask_text`` replaces the registered secrets first (longest first, then by text) and then
finds URL user information in that text. A registered secret that holds '/', white space or a quote can
make the user information longer than the plain text shows. One that holds '@' can make it shorter,
and one that holds ':' or a scheme's characters can take a URL away. The seventh round's ``_err``
looked only at the plain text's user information (``masking.userinfo_spans``). So it cut a relative
root occurrence that ``mask_text`` masks as user information, and masked the piece after the root
alone: ``password=``-style masking took 'x@cam/s' as token's value, and the '@' went with it. The
records mask that text again and found no '@' either. With the relative root 'media' and the registered
secret 'z/q', every record of 'cannot open rtsp://admin:hunter2z/q,media?token=x@cam/s' was
'RuntimeError: cannot open rtsp://admin:hunter2***,<media>?token=***' (admin and hunter2 shown).
``safe_exc`` shows 'RuntimeError: cannot open rtsp://***@cam/s'. The same happened with '&' and '#'
after the root, with the secrets 'a b' (white space) and "q'x" (a quote), and with 'pw/z' (the
password's end: 'admin' shown). The fifth round hid all of these; '?', '&' and '#' became ends of a
root in the sixth round's rules v2. With ',' after the root the records' second pass hid it in every
round.

Now ``masking.masked_userinfo_spans`` gives the user information that ``mask_text`` masks, in the
plain text's coordinates. It replaces the registered secrets with a map back to the text
(``masking._mask_secrets_mapped``: the replacements of ``_mask_secrets``, and for every character of
the result the index in the text where it begins), finds the user information in the result and maps
it back. ``MediaWorker._err`` leaves an occurrence that starts inside a span of either view: the plain
text's or the secret-masked text's, each from its first character to the '@' that masking keeps, that
'@' included. That URL's user information then comes out as ``safe_exc`` shows it (a root in a
parameter's value in its query can still let a part of that value show: class (b) below). An absolute
spelling can start inside the second view only where a registered secret covers its first character
(``UnchangedTests``).

The planted-marker test (``PlantedMarkerTests``) plants unique markers where masking should hide them
(passwords, user names, parameter values) and requires that every marker that ``safe_exc`` hides and a
record shows belongs to a documented class (design 16장 저장). A classifier of its own
(``documented_classes``) names the class of each marker on its own: (a) an occurrence of a registered
secret overlaps an occurrence of the root that ``_err`` cuts, and the marker overlaps such an occurrence
(the secret's own part outside the root shows) or such an occurrence's replacement is what hid it
(``mask_like``: the text masked without the replacements that the cuts break shows the marker); (b) the
marker lies in a parameter's value, read in the plain text, after a cut occurrence in that value; (b')
the same with the value as masking reads it after the registered secrets are replaced (mapped back with
``char_map``): a secret removed what ended the value, so that it runs on to the marker; (c) a registered
secret that holds '<', '>' or '*' replaces something when the records mask ``_err``'s text again, and
without such secrets that masking hides the marker. The cut occurrences come from the rules read alone
(``test_dev1_l_root_mask.occurrences``, which reads both views of the user information with its own
character map), not from ``_err``; the masking of (a) and (c) is the documented rules read alone
(``mask_like``), and the test checks that it gives ``mask_text``'s text on every planted text. The
secrets are 3 to 8 characters cut from ``str(exc)``, now and then one of class (c), which holds no ':'
or space, and every planted text starts with 'cannot open ', 'failed: ' or a scheme, never with a key: a
secret can run across the 'Type: ' join of ``_err``'s text (' rtsps:', ': f'; there it only masks more),
but none reaches a key (from the space of ': ' across a scheme to a key's first character is at least 9
characters; where a secret or the root changed that run in ``_err``'s text, it holds '***' or '<media>',
which no cut secret holds). So this test never makes a secret that starts in the 'Type: ' prefix and
holds all of the text through a key's '=': that third way the records lose a parameter's key is
documented (design 16장 저장, ``MediaWorker._err``) and not covered here.

Second pass of the round (its review and a differential hunt): the review found that no test held the
'@' of the second view's spans (a copy of ``_err`` that left it out passed every test, and its records
showed 'admin:hunter2' for the relative root '@cam'), so ``test_a_root_that_starts_at_the_at_of_the_second_view``
holds it. The first pass's classifier applied (a) and (c) to the whole text (an unrelated secret over a
cut root elsewhere in the text, or a '*' secret that is not in it, excused a leak) and left the variant
of (b') unexplained on wider seeds (7 markers of 220,000 texts); it now reads each marker on its own
(``test_the_classifier_needs_a_cause_for_each_marker``). ``LinearTimeTests`` compares long results
without unittest's difflib message, so a wrong result fails at once.

After the second pass's review, (b) was narrowed as (b') reads it (a cut occurrence in the
value that ends before the marker: with one anywhere in the value, (b) excused six leaks of the seventh
round's kind on wider seeds). The review of those changes found that nothing held the in-value half of
either condition (with a cut anywhere before the marker, (b) and (b') excused 8 and 12 such leaks on
wider seeds); ``test_the_classifier_needs_a_cause_for_each_marker`` now holds four value cases. (a)'s
path for a marker that overlaps a broken secret occurrence had also been removed, as that path alone
decides no marker on the planted texts; the same review showed that a documented class-(a)
leak needs it where a secret is longer than this test makes them, so it is back (``documented_classes``,
``test_the_classifier_names_the_documented_examples``).

Tests marked RED fail on the tree of the seventh round (its source with these test files). Pins pass
there, except those that call one of the two new functions (an AttributeError there).
"""

from __future__ import annotations

import random
import time
import unittest
from pathlib import Path
from unittest import mock

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry first)
from tests.unit.test_dev1_h_error_texts import Base
from tests.unit.test_dev1_j_root_mask import registered
from tests.unit.test_dev1_k_root_mask import in_folder
from tests.unit.test_dev1_l_root_mask import (PARAM, USERINFO, expected_err, final, occurrences, records, spellings_of,
                                              worker)
from tests.unit.test_dev1_m_root_mask import KEYS, TYPES, sample_text
from qsentry.common import masking
from qsentry.common.masking import MASK, mask_text, safe_exc
from qsentry.media import worker as media_worker

HIDDEN = "RuntimeError: cannot open rtsp://***@cam/s"  # what safe_exc shows of the texts below
# The relative root '@cam' at the '@' that masking keeps, in a user information that only the text with the
# registered secret replaced has: the secret, the text, its password and what safe_exc shows of it.
AT_CASES = (("z/q", "cannot open rtsp://admin:hunter2z/q,@cam/s", "hunter2z/q", "cannot open rtsp://***@cam/s"),
            ("pw/z", "cannot open rtsp://admin:pw/z,@cam/s", "pw/z", "cannot open rtsp://***@cam/s"),
            ("a b", "cannot open rtsp://admin:hunter2a b,@cam?token=x", "hunter2a b",
             "cannot open rtsp://***@cam?token=***"))


def char_map(text: str, secrets) -> tuple[str, list[int], list[int | None]]:
    """The test's own reading of ``_mask_secrets`` with a map, on a list of cells (character, where it
    begins in ``text``, the step whose mask it belongs to or None): each secret in the given order
    replaced where it occurs, from left to right, by the three characters of the mask, which begin
    where the replaced cells begin. The masked text, the map (one more entry: ``len(text)``) and, per
    character, the step of its mask (None: a character of ``text``)."""
    cells = [(c, i, None) for i, c in enumerate(text)]
    for step, secret in enumerate(secrets):
        out, j = [], 0
        while j < len(cells):
            if "".join(c for c, _, _ in cells[j:j + len(secret)]) == secret:
                out += [(c, cells[j][1], step) for c in MASK]
                j += len(secret)
            else:
                out.append(cells[j])
                j += 1
        cells = out
    return "".join(c for c, _, _ in cells), [i for _, i, _ in cells] + [len(text)], [s for _, _, s in cells]


def seventh_round_err(w, exc: BaseException) -> str:
    """``_err`` of the seventh round: an occurrence that starts inside the plain text's user
    information (``masking.userinfo_spans``, that '@' included) is left, the search going on at the
    next character; every other occurrence is cut, each piece masked alone, joined with '<media>'."""
    text = str(exc)
    pattern = media_worker._root_pattern(w.root, w._root_built)
    spans = masking.userinfo_spans(text)
    pieces, pos, i = [], 0, 0
    while (m := pattern.search(text, i)) is not None:
        s = m.start()
        if any(a <= s <= b for a, b in spans):
            i = s + 1
            continue
        pieces.append(text[pos:s])
        pos = i = m.end()
    pieces.append(text[pos:])
    return f"{type(exc).__name__}: " + "<media>".join(mask_text(piece) for piece in pieces)


def covers(text: str, secret: str, starts: list[int]) -> bool:
    """An occurrence of ``secret`` in ``text`` (overlapping ones too) covers one of ``starts``."""
    i = text.find(secret)
    while i >= 0:
        if any(i <= s < i + len(secret) for s in starts):
            return True
        i = text.find(secret, i + 1)
    return False


class SecretInTheUserInformationTests(Base):
    """The reproduction: the relative root 'media' (library use: the worker built in the
    test's folder, the folder restored after) inside a URL's user information that only the text with
    the registered secret replaced shows; and (second pass) the relative root '@cam' at its '@'."""

    def check(self, secret: str, text: str) -> None:
        """``_err`` gives what ``safe_exc`` shows, and so does every record; no credential shows."""
        with in_folder(self.base), registered(secret):
            w = worker(Path("media"))
            exc = RuntimeError(text)
            self.assertEqual(safe_exc(exc), HIDDEN)
            self.assertEqual(w._err(exc), safe_exc(exc))
            got = records(self, w, exc)
        for key, shown in got.items():
            for credential in ("admin", "hunter2"):
                self.assertNotIn(credential, shown, key)
        self.assertEqual(got, dict.fromkeys(KEYS, HIDDEN))

    def test_a_secret_holding_a_slash(self):  # RED: 'rtsp://admin:hunter2***,<media>?token=***'
        for sep in "?&#":
            with self.subTest(sep=sep):
                self.check("z/q", f"cannot open rtsp://admin:hunter2z/q,media{sep}token=x@cam/s")

    def test_a_secret_holding_white_space(self):  # RED: 'admin' and 'hunter2' shown
        for sep in "?&#":
            with self.subTest(sep=sep):
                self.check("a b", f"cannot open rtsp://admin:hunter2a b,media{sep}token=x@cam/s")

    def test_a_secret_holding_a_quote(self):  # RED: 'admin' and 'hunter2' shown
        for sep in "?&#":
            with self.subTest(sep=sep):
                self.check("q'x", f"cannot open rtsp://admin:hunter2q'x,media{sep}token=x@cam/s")

    def test_a_secret_that_is_the_end_of_the_password(self):  # RED: 'rtsp://admin:***,<media>?token=***'
        self.check("pw/z", "cannot open rtsp://admin:pw/z,media?token=x@cam/s")

    def test_a_root_that_starts_at_the_at_of_the_second_view(self):  # RED: 'rtsp://admin:hunter2***,<media>/s'
        # Second pass (the round's review, B1). The relative root '@cam' starts at the '@' that masking keeps,
        # and only the text with the secret replaced has that user information: a span of the second view
        # holds its '@' (start <= s <= at), as a span of the first view does. A copy of _err that left that
        # '@' out of the second view only passed every other test; it cut there, and its records were
        # 'RuntimeError: cannot open rtsp://admin:hunter2***,<media>/s' ('rtsp://admin:***,<media>/s' with
        # 'pw/z'), as the seventh round's.
        for secret, text, password, kept in AT_CASES:
            with self.subTest(secret=secret), in_folder(self.base), registered(secret):
                w = worker(Path("@cam"))
                exc = RuntimeError(text)
                self.assertEqual(safe_exc(exc), f"RuntimeError: {kept}")
                self.assertEqual(w._err(exc), safe_exc(exc))
                got = records(self, w, exc)
                for key, shown in got.items():
                    for credential in ("admin", "hunter2", password):
                        self.assertNotIn(credential, shown, key)
                self.assertEqual(got, dict.fromkeys(KEYS, f"RuntimeError: {kept}"))

    def test_an_absolute_root_whose_first_character_a_secret_covers(self):  # RED: '<media>' in the user information
        # The secret ',/srv/' covers the root's first '/', so masking reads 'admin:pw***media,x' as the
        # user information; the occurrence starts inside it and is left. The seventh round cut it:
        # 'rtsp://admin:pw,<media>,x@cam/s' (its records hid the password again: a ',' after the root).
        root = self.base / "srv" / "media"
        text = f"cannot open rtsp://admin:pw,{root},x@cam/s"
        with registered(f",{self.base}/srv/"):
            w = worker(root)
            exc = RuntimeError(text)
            self.assertEqual(seventh_round_err(w, exc), "RuntimeError: cannot open rtsp://admin:pw,<media>,x@cam/s")
            self.assertEqual(w._err(exc), HIDDEN)
            self.assertEqual(records(self, w, exc), dict.fromkeys(KEYS, HIDDEN))


class MappedSecretsTests(unittest.TestCase):
    """``masking._mask_secrets_mapped``: the replacements of ``_mask_secrets`` and the map."""

    ALPHABET = "ab*@/:'\" \t*@x**:/"

    def random_secrets(self, rnd: random.Random, text: str) -> tuple[str, ...]:
        secrets = []
        for _ in range(rnd.randint(0, 5)):
            kind = rnd.random()
            if kind < 0.4 and text:  # a piece of the text: it occurs (or did, before an earlier replacement)
                a = rnd.randrange(len(text))
                secrets.append(text[a:a + rnd.randint(1, 6)])
            elif kind < 0.65:  # it can match where earlier secrets left masks
                secrets.append(rnd.choice(("***", "*", "**", "***x", "x**", "*@*", "**/", "a**", "****")))
            else:
                secrets.append("".join(rnd.choice(self.ALPHABET) for _ in range(rnd.randint(1, 6))))
        if rnd.random() < 0.5:
            return tuple(sorted(set(secrets), key=lambda s: (-len(s), s)))  # the registry's order
        return tuple(secrets)  # any order, repeats allowed

    def test_the_fixed_cases(self):  # pin (no such function before)
        for text, secrets, want in (
                ("", ("abc",), ("", [0])),
                ("abc", (), ("abc", [0, 1, 2, 3])),
                ("pw/z,media", ("pw/z",), ("***,media", [0, 0, 0, 4, 5, 6, 7, 8, 9, 10])),
                ("abcd", ("abc", "bcd"), ("***d", [0, 0, 0, 3, 4])),  # overlapping: the first one wins
                ("aaaa", ("aa",), ("******", [0, 0, 0, 2, 2, 2, 4])),  # left to right, not overlapping
                ("x***y", ("***",), ("x***y", [0, 1, 1, 1, 4, 5])),  # the text's own '***' is replaced too
                ("abcdx", ("abcd", "**x"), ("****", [0, 0, 0, 0, 5])),  # occurs only after the first replacement
                ("ab", ("ab", "***"), ("***", [0, 0, 0, 2])),  # a mask made of a mask begins where the first did
                ("q'x@h", ("q'x",), ("***@h", [0, 0, 0, 3, 4, 5]))):
            with self.subTest(text=text, secrets=secrets):
                self.assertEqual(masking._mask_secrets_mapped(text, secrets), want)
                self.assertEqual(want[0], masking._mask_secrets(text, secrets))

    def test_random_texts_and_secrets(self):  # pin (no such function before)
        rnd = random.Random(20261222)
        counts = {"cases": 0, "replaced": 0, "overlapping secrets": 0, "secret with '*'": 0,
                  "occurs only after an earlier replacement": 0}
        for _ in range(20000):
            text = "".join(rnd.choice(self.ALPHABET) for _ in range(rnd.randint(0, 40)))
            secrets = self.random_secrets(rnd, text)
            got, where = masking._mask_secrets_mapped(text, secrets)
            self.assertEqual(got, masking._mask_secrets(text, secrets), (text, secrets))
            want, want_where, steps = char_map(text, secrets)
            self.assertEqual((got, where), (want, want_where), (text, secrets))
            self.assertEqual(len(where), len(got) + 1)
            self.assertEqual(where[-1], len(text))
            self.assertEqual(where, sorted(where), (text, secrets))  # non-decreasing
            for j, c in enumerate(got):
                if steps[j] is None:  # a character of the text, where it stands there
                    self.assertEqual(text[where[j]], c, (text, secrets, j))
                    continue
                # a mask: where an occurrence of its secret begins, in the text masked by the steps before
                before, before_where = masking._mask_secrets_mapped(text, secrets[:steps[j]])
                secret = secrets[steps[j]]
                self.assertTrue(any(before.startswith(secret, p) and before_where[p] == where[j]
                                    for p in range(len(before))), (text, secrets, j))
            counts["cases"] += 1
            counts["replaced"] += got != text
            counts["secret with '*'"] += any("*" in s for s in secrets)
            counts["overlapping secrets"] += any(
                a != b and covers(text, b, [i + k for i in range(len(text)) if text.startswith(a, i)
                                            for k in range(len(a))])
                for a in secrets for b in secrets)
            counts["occurs only after an earlier replacement"] += any(
                s not in text and s in masking._mask_secrets(text, secrets[:k]) for k, s in enumerate(secrets))
        self.assertGreater(counts["replaced"], 10000, counts)
        self.assertGreater(counts["overlapping secrets"], 1000, counts)
        self.assertGreater(counts["secret with '*'"], 5000, counts)
        self.assertGreater(counts["occurs only after an earlier replacement"], 500, counts)


class MaskedSpansTests(unittest.TestCase):
    """``masking.masked_userinfo_spans``: the user information that ``mask_text`` masks, in the plain
    text's coordinates."""

    PIECES = ("rtsp://", "Rtsp+x.1-://", "a", "B1", ":", "/", "@", "u:p@", " ", "'", '"', "x.y", "-", "://",
              "media", ",", "\t", "?token=", "@@", "z/q", "a b", "q'x", "pw", "*")
    SECRETS = ("z/q", "a b", "q'x", "p@x", "u:p", "tsp:", "://", "@@x", "B1:", "x.y", "a/B1", "dia,",
               "*,m", "a@m", "rtsp", "' a", "/z/", "a\tb")

    def test_the_spans_of_mask_text(self):  # pin (no such function before)
        rnd = random.Random(20261222)
        counts = {"texts": 0, "a secret occurs": 0, "other spans than the plain text's": 0}
        for _ in range(8000):
            text = "".join(rnd.choice(self.PIECES) for _ in range(rnd.randint(1, 30)))
            secrets = rnd.sample(self.SECRETS, rnd.randint(0, 3))
            if text and rnd.random() < 0.3:  # a piece of the text itself
                a = rnd.randrange(len(text))
                secrets.append(text[a:a + rnd.randint(3, 8)])
            with registered(*secrets):
                snapshot = masking._secrets_longest_first
                spans = masking.masked_userinfo_spans(text)
            plain = masking.userinfo_spans(text)
            ends = [-1] + [at for _, at in spans]
            for (start, at), before in zip(spans, ends):
                self.assertTrue(before < start < at, (text, secrets, spans))  # in order, disjoint, not empty
                self.assertEqual(text[at], "@", (text, secrets, spans))
            masked, where, _ = char_map(text, snapshot)
            self.assertEqual(spans, [(where[a], where[b]) for a, b in masking.userinfo_spans(masked)], (text, secrets))
            occurs = any(s in text for s in snapshot)
            if not occurs:
                self.assertEqual(spans, plain, (text, secrets))
            counts["texts"] += 1
            counts["a secret occurs"] += occurs
            counts["other spans than the plain text's"] += spans != plain
        self.assertGreater(counts["a secret occurs"], 3000, counts)
        self.assertGreater(counts["other spans than the plain text's"], 400, counts)

    def test_without_a_secret_in_the_text_no_map_is_built(self):  # pin (no such function before)
        text = "cannot open rtsp://admin:pw,media?token=x@cam/s"
        with registered("z/q", "hunter2"), \
                mock.patch.object(masking, "_mask_secrets_mapped", side_effect=AssertionError):
            self.assertEqual(masking.masked_userinfo_spans(text), masking.userinfo_spans(text))
            self.assertEqual(masking.masked_userinfo_spans(text), [(19, 41)])

    def test_the_reproduced_cases(self):  # pin (no such function before)
        for secret, text, want in (
                ("z/q", "cannot open rtsp://admin:hunter2z/q,media?token=x@cam/s", [(19, 49)]),
                ("pw/z", "cannot open rtsp://admin:pw/z,media?token=x@cam/s", [(19, 43)]),
                ("q'x", "cannot open rtsp://admin:hunter2q'x,media#token=x@cam/s", [(19, 49)]),
                ("media,x@c", "cannot open rtsp://admin:pw,media,x@cam/s", []),  # the last '@' masked away
                ("rtsp:", "cannot open rtsp://admin:pw@cam/s", []),  # the scheme masked away
                ("x@cam", "rtsp://u:p@x@cam/s", [(7, 10)])):  # a shorter user information
            with self.subTest(text=text), registered(secret):
                self.assertEqual(masking.masked_userinfo_spans(text), want)
                for _, at in want:
                    self.assertEqual(text[at], "@")


class LinearTimeTests(Base):
    """The map, the spans and ``_err`` on long texts with many URLs and many secret occurrences. Long
    results are compared by ``same`` (second pass, the round's review NB3): ``assertEqual`` on two lists
    builds unittest's difflib message of the whole lists before it fails, and for two lists of 10,000
    spans that takes long (with a copy of masking that mapped each mask one character too far, the spans
    test of the round's first pass was still running when it was stopped after 100 s; it now fails in
    well under a second)."""

    TEXT = "rtsp://admin:hunter2z/q,media?token=x@cam/s " * 10000  # 440,000 characters

    def same(self, got, want, what: str) -> None:
        """``got == want``; else fail at once with the lengths or the first difference (a short excerpt)."""
        if got == want:
            return
        if len(got) != len(want):
            self.fail(f"{what}: {len(got)} items, want {len(want)}; first {got[:3]!r}, want {want[:3]!r}")
        i = next(i for i, (a, b) in enumerate(zip(got, want)) if a != b)
        self.fail(f"{what}: first difference at {i}: {got[i:i + 3]!r}, want {want[i:i + 3]!r}")

    def test_the_map_costs_linear_time(self):  # pin (no such function before)
        secrets = ("hunter2", "admin", "z/q")  # 30,000 occurrences, in the registry's order
        t0 = time.perf_counter()
        got, where = masking._mask_secrets_mapped(self.TEXT, secrets)
        elapsed = time.perf_counter() - t0
        self.same(got, masking._mask_secrets(self.TEXT, secrets), "text")
        self.assertEqual(len(where), len(got) + 1)
        # About 0.04 s here; a copy of the whole map at each occurrence takes about 100 s (measured on a
        # tenth to an eighth of this text, scaled by the square of the length).
        self.assertLess(elapsed, 1.0)

    def test_the_spans_cost_linear_time(self):  # pin (no such function before)
        with registered("hunter2", "admin", "z/q"):
            t0 = time.perf_counter()
            spans = masking.masked_userinfo_spans(self.TEXT)
            elapsed = time.perf_counter() - t0
        self.same(spans, [(7 + 44 * i, 37 + 44 * i) for i in range(10000)], "spans")
        self.assertLess(elapsed, 1.0)  # about 0.07 s here

    def test_err_costs_linear_time(self):  # RED: '<media>' in each URL
        # 20,000 URLs whose user information only the secret-masked text shows ('z/q' holds its '/'):
        # every occurrence of the root is left, each found by bisection in both views.
        with in_folder(self.base), registered("z/q"):
            w = worker(Path("media"))
            exc = RuntimeError("a://u,z/q,media?t=x@" * 20000)
            t0 = time.perf_counter()
            got = w._err(exc)
            elapsed = time.perf_counter() - t0
            self.same(got, safe_exc(exc), "_err")
        self.same(got, "RuntimeError: " + f"a://{MASK}@" * 20000, "_err")
        self.assertLess(elapsed, 1.0)  # about 0.14 s here (the seventh round's case: about 0.1 s)


class UnchangedTests(Base):
    def test_a_secret_holding_the_last_at(self):  # pin
        # The secret 'media,x@c' takes the user information's last '@' away from masking: safe_exc and
        # the records show 'admin:pw' (a secret that holds the root's spelling, design 16장 저장). The
        # plain text's user information holds the occurrence, so it is left, as in the seventh round.
        kept = "RuntimeError: cannot open rtsp://admin:pw,***am/s"
        with in_folder(self.base), registered("media,x@c"):
            w = worker(Path("media"))
            exc = RuntimeError("cannot open rtsp://admin:pw,media,x@cam/s")
            self.assertEqual(safe_exc(exc), kept)
            self.assertEqual(w._err(exc), kept)
            self.assertEqual(records(self, w, exc), dict.fromkeys(KEYS, kept))

    def test_the_seventh_rounds_user_information_cases(self):  # pin
        cases = [("media", f"cannot open rtsp://admin:pw,media{sep}token=x@cam/s", "cannot open rtsp://***@cam/s")
                 for sep in "?&#,);"]
        cases += [("p@ss", "cannot open rtsp://u:pw,p@ss,h/s", "cannot open rtsp://***@ss,h/s"),
                  ("@cam", "cannot open rtsp://u:pw,@cam/s", "cannot open rtsp://***@cam/s"),
                  ("media", "cannot open rtsp://u,media,x:pw@h/s", "cannot open rtsp://***@h/s")]
        with in_folder(self.base), registered("s3cret!", "hunter2"):  # registered, but in none of the texts
            for root, text, kept in cases:
                with self.subTest(root=root, text=text):
                    w = worker(Path(root))
                    exc = RuntimeError(text)
                    self.assertEqual(safe_exc(exc), f"RuntimeError: {kept}")
                    self.assertEqual(w._err(exc), safe_exc(exc))
            w = worker(Path("x@y/x@y"))  # the search goes on at the next character after a left occurrence
            self.assertEqual(w._err(RuntimeError("rtsp://qa@x@y/x@y/x@y/x@yba")),
                             "RuntimeError: rtsp://***@y/<media>/x@yba")

    def test_absolute_roots_change_only_where_a_secret_covers_a_first_character(self):  # pin: 3,000 texts
        # The seventh round's construction on a fixed sample with registered secrets cut from each text.
        # An absolute spelling starts with '/', which ends the plain text's user information; it can
        # start inside the secret-masked text's only where a registered secret covers that '/'. Every
        # other text gives the seventh round's text byte for byte. This sample: 2,889 texts in which a
        # registered secret occurs, 312 in which one covers a first character, 12 of those changed.
        rnd = random.Random(20261223)
        roots = ("/srv/media", "/p@ss/m", "//admin", "/srv/m:", "/a b/media", "/data/m")
        counts = {"texts": 0, "a secret occurs": 0, "covered": 0, "changed": 0}
        for i in range(3000):
            root = Path(roots[i % len(roots)])
            w = worker(root)
            exc = TYPES[i % len(TYPES)](sample_text(rnd, (str(root), str(root).rsplit("/", 1)[-1])))
            text = str(exc)
            secrets = ["hunter2"]
            for _ in range(rnd.randint(1, 3)):
                a = rnd.randrange(len(text))
                secrets.append(text[a:a + rnd.randint(3, 8)])
            pattern = media_worker._root_pattern(root, w._root_built)
            firsts = [s for s in range(len(text)) if pattern.match(text, s)]
            with registered(*secrets):
                every = masking._secrets_longest_first
                got, before = w._err(exc), seventh_round_err(w, exc)
            counts["texts"] += 1
            counts["a secret occurs"] += any(s in text for s in every)
            if any(covers(text, s, firsts) for s in every):
                counts["covered"] += 1
                counts["changed"] += got != before
                continue
            self.assertEqual(got, before, repr(text))
        self.assertEqual(counts["texts"], 3000)
        self.assertGreater(counts["a secret occurs"], 2000, counts)
        self.assertGreater(counts["covered"], 100, counts)


# ---------------------------------------------------------------------------- planted markers
MARKER_SEEDS = (20261222, 1, 2, 3)
MARKER_TEXTS_PER_SEED = 1500
MARKER_ROOTS = ("media", "m", "/srv/media", "/data/m")
MARKER_SEPARATORS = (",", "?", "&", "#", ")", ";", " ", "/", "@", ":", "=", "'", '"')
ODD_SECRETS = ("=<m", "<me", "a>/", "***", "*@c", "s*")  # class (c): '<', '>' or '*'
CLASSES = ("(a) a secret overlaps a cut root", "(b) the root in a value",
           "(b') the root in a value as masking reads it", "(c) a '<', '>' or '*' secret")


def planted(rnd: random.Random, root: str) -> tuple[str, list[str]]:
    """A text of one or two URLs whose user information, parameters and paths hold the root and unique
    markers (passwords, parameter values, user names), and its markers ('Kv00q', 'Kv01q', ...)."""
    markers: list[str] = []

    def marker() -> str:
        markers.append(f"Kv{len(markers):02d}q")
        return markers[-1]

    parts = [rnd.choice(("cannot open ", "failed: ", ""))]
    for _ in range(rnd.randint(1, 2)):
        parts.append(rnd.choice(("rtsp://", "http://", "file://", "rtsps://")))
        for _ in range(rnd.randint(1, 5)):
            kind = rnd.random()
            if kind < 0.3:
                parts.append(root)
            elif kind < 0.5:
                parts.append(rnd.choice(("token=", "password=", "pwd=")) + marker())
            elif kind < 0.7:
                parts.append(rnd.choice(("admin", "u")) + ":" + marker())
            else:
                parts.append(marker())
            parts.append(rnd.choice(MARKER_SEPARATORS))
        parts.append("@cam" + rnd.choice(("/s", "", f"/{root}/x", ":554/s")))
        parts.append(rnd.choice((" and ", " ", "; ")))
    if rnd.random() < 0.3:
        parts.append(f"{root}/x.jpg")
    return "".join(parts), markers


def secrets_for(rnd: random.Random, text: str) -> list[str]:
    """0 to 3 secrets cut from the text (3 to 8 characters: they may hold '/', white space, quotes, '@',
    ':', a marker's part or the root's), and now and then one of class (c)."""
    secrets = []
    for _ in range(rnd.randint(0, 3)):
        a = rnd.randrange(len(text))
        secret = text[a:a + rnd.randint(3, 8)]
        if len(secret) >= 3:
            secrets.append(secret)
    if rnd.random() < 0.05:
        secrets.append(rnd.choice(ODD_SECRETS))
    return secrets


def finds(text: str, secret: str) -> list[int]:
    """Where ``secret`` occurs in ``text``, overlapping occurrences too."""
    found, i = [], text.find(secret)
    while i >= 0:
        found.append(i)
        i = text.find(secret, i + 1)
    return found


def mask_like(text: str, secrets, cut: list[tuple[int, int]] = ()) -> tuple[str, set[str]]:
    """``text`` masked as the masking module documents it, read on its own (no function of it): the
    registered ``secrets`` first, longest first, then by text, each at every occurrence from left to right
    that overlaps no earlier one (on a list of cells: character, and where its characters begin and end in
    ``text``, so that a later secret can match across a mask); then each URL's user information
    (``USERINFO``) and each parameter's value (``PARAM``). An occurrence whose characters in ``text``
    overlap a span of ``cut`` is left as it is: what masking would show without the replacements that
    those cuts break (in the records no secret matches across a cut occurrence of the root; the other
    replacements stay, also one that such a replacement kept from matching). Also the secrets that
    replaced something."""
    cells, used = [(c, i, i + 1) for i, c in enumerate(text)], set()
    for secret in sorted(set(secrets), key=lambda s: (-len(s), s)):
        out, j = [], 0
        while j < len(cells):
            window = cells[j:j + len(secret)]
            begin, end = window[0][1], window[-1][2]
            if "".join(c for c, _, _ in window) == secret and not any(a < end and begin < b for a, b in cut):
                out += [(c, begin, end) for c in MASK]
                used.add(secret)
                j += len(secret)
            else:
                out.append(cells[j])
                j += 1
        cells = out
    masked = USERINFO.sub(lambda m: m.group()[:m.start(1) - m.start()] + MASK + "@", "".join(c for c, _, _ in cells))
    return PARAM.sub(lambda m: m.group()[:m.start(1) - m.start()] + MASK, masked), used


def documented_classes(text: str, marker: str, secrets, cut: list[tuple[int, int]], err: str) -> list[str]:
    """The documented classes (design 16장 저장) that explain ``marker``, which a record of ``err``
    (``_err``'s text) shows and ``safe_exc`` hides, each read for this marker alone (none: an empty list).
    ``cut``: the occurrences of the root that ``_err`` cuts, as the rules read alone give them;
    ``secrets``: every registered secret.

    (a) The records cannot replace an occurrence of a registered secret that overlaps a cut occurrence of
    the root (it is cut with the text). The marker overlaps such an occurrence (the secret's own part
    outside the root shows), or such a missing replacement is what hid it: the text masked without the
    replacements whose characters overlap a cut occurrence (``mask_like``) shows it (as where the missing
    replacement had kept a shorter secret from matching, which then takes a user information's '@').
    ``mask_like`` alone does not always cover the secret's own part: it masks the whole text, so where the
    cut also splits a URL, its URL masking still sees an '@' that the records' piece before the root lacks
    (the root 'm' and the secrets 'x/y' and 'q,m?pwd=x@' in
    'cannot open rtsp://admin:x/y,Kv00q,m?pwd=x@cam/s': the records show 'Kv00q', ``safe_exc`` hides its
    'q', ``mask_like`` gives 'cannot open rtsp://***@cam/s'). On the planted texts the overlap path alone
    decides no marker (``mask_like`` shows every marker it takes; their secrets are at most 8 characters
    long); it was removed after the second pass's review, the review of that change found this case, and
    the path is back. A secret that overlaps a cut root elsewhere in the text does not explain a
    marker that neither overlaps it nor was hidden by its replacement.
    (b) The marker lies in a parameter's value, read in the plain text, after a cut occurrence in that
    value: the occurrence must lie in the value and end before the marker, as in (b') (the documented
    mechanism: the value's part after the root shows). The round's plan read it anywhere in the value; that
    excused six leaks of the seventh round's kind on wider seeds (seed 182: the value
    'Kv01q#m,pwd=Kv02q,@cam/m/x' holds the marker and, after it, the cut 'm' of '@cam/m/x'), and it was
    narrowed after the second pass's review. A cut occurrence before the value does not
    count (wide seed 149).
    (b') The marker lies in a parameter's value as masking reads it after the registered secrets are
    replaced (the secret-masked text, mapped back with ``char_map``), after a cut occurrence in that value:
    a secret removed what ended the plain value (white space, a quote, ';' or '&'), so that the value runs
    on to the marker. The occurrence must lie in the value and end before the marker (the documented
    mechanism: the value's part after the root shows); with an occurrence anywhere in the value, (b')
    excused one leak of the seventh round's kind on the fixed seeds (seed 2: the rules cut only the 'm' of
    '@cam/m/x', after the marker) and 15 on wider seeds, and one before the value does not count either
    (wide seed 156).
    (c) A registered secret that holds '<', '>' or '*' replaces something when the records mask ``err``
    again (it matches around '<media>' or a mask), and without such secrets that masking hides the marker:
    one that does not occur in that text explains nothing."""
    classes = []
    start = text.index(marker)
    end = start + len(marker)
    broken = [(i, i + len(s)) for s in secrets for i in finds(text, s) if any(i < e and r < i + len(s) for r, e in cut)]
    if any(a < end and start < b for a, b in broken) or marker in mask_like(text, secrets, cut)[0]:
        classes.append(CLASSES[0])
    for m in PARAM.finditer(text):
        a, b = m.span(1)
        if a <= start and end <= b and any(a <= r and e <= start for r, e in cut):
            classes.append(CLASSES[1])
            break
    masked, where, _ = char_map(text, sorted(secrets, key=lambda s: (-len(s), s)))
    for m in PARAM.finditer(masked):
        a, b = where[m.start(1)], where[m.end(1)]
        if a <= start and end <= b and any(a <= r and e <= start for r, e in cut):
            classes.append(CLASSES[2])
            break
    odd = {s for s in mask_like(err, secrets)[1] if any(c in s for c in "<>*")}
    if odd and marker not in mask_like(err, set(secrets) - odd)[0]:
        classes.append(CLASSES[3])
    return classes


def plant(base: Path, seeds=MARKER_SEEDS, n: int = MARKER_TEXTS_PER_SEED) -> dict:
    """Run the planted-marker texts of ``seeds`` with the current folder ``base`` (relative roots are
    built there); the counts, the markers no class explains, the texts whose ``_err`` differs from the
    rules read alone and the texts that ``mask_like`` masks otherwise than ``mask_text``."""
    counts = {"texts": 0, "markers": 0, "hidden by safe_exc": 0, "shown": 0, **dict.fromkeys(CLASSES, 0)}
    unexplained, differs, masked_otherwise = [], [], []
    with in_folder(base):
        for seed in seeds:
            rnd = random.Random(seed)
            for _ in range(n):
                root = Path(rnd.choice(MARKER_ROOTS))
                text, markers = planted(rnd, str(root))
                secrets = secrets_for(rnd, text)
                w = worker(root)
                spellings = spellings_of(root, w._root_built, str(root.absolute()))
                exc = RuntimeError(text)
                with registered(*secrets):
                    every = set(masking._registered_secrets)  # with any that other tests left registered
                    got = w._err(exc)
                    shown_by = (mask_text(got), final(got))  # _fail's records; the media line
                    hidden = safe_exc(exc)
                    if got != expected_err(exc, spellings, every):
                        differs.append(text)
                if f"RuntimeError: {mask_like(text, every)[0]}" != hidden:
                    masked_otherwise.append(text)
                cut = occurrences(text, spellings, secrets=every)
                counts["texts"] += 1
                for marker in markers:
                    counts["markers"] += 1
                    if marker in hidden:
                        continue
                    counts["hidden by safe_exc"] += 1
                    if not any(marker in shown for shown in shown_by):
                        continue
                    counts["shown"] += 1
                    classes = documented_classes(text, marker, every, cut, got)
                    if classes:
                        counts[classes[0]] += 1  # counted under the first that applies
                    else:
                        unexplained.append(f"{marker} shown: {shown_by[0]!r} (text {text!r}, root {str(root)!r}, "
                                           f"secrets {secrets!r}, safe_exc {hidden!r})")
    return {"counts": counts, "unexplained": unexplained, "differs": differs, "masked otherwise": masked_otherwise}


class PlantedMarkerTests(Base):
    """Planted markers (see the module's docstring). The secrets are 3 to 8 characters cut from
    ``str(exc)``, now and then one of class (c) (no ':' or space), and every planted text starts with
    'cannot open ', 'failed: ' or a scheme, so a secret that runs across the 'Type: ' join of ``_err``'s
    text never reaches a key: the third way the records lose a key (a secret that starts in the 'Type: '
    prefix and holds all of the text through a key's '=') is documented (design 16장 저장,
    ``MediaWorker._err``) and not covered here."""

    def test_every_marker_shown_belongs_to_a_documented_class(self):  # RED: markers outside the classes
        out = plant(self.base)
        counts = out["counts"]
        self.assertEqual(out["unexplained"][:5], [], counts)
        self.assertEqual(out["differs"][:5], [], counts)
        self.assertEqual(out["masked otherwise"][:5], [], counts)
        self.assertEqual(counts["texts"], len(MARKER_SEEDS) * MARKER_TEXTS_PER_SEED)
        self.assertGreater(counts["hidden by safe_exc"], 10000, counts)
        # Here 36, 25, 31 and 34 markers are shown per seed, all of class (a); with the seventh round's
        # worker 47, 31, 43 and 46, of which 11, 6, 12 and 12 are in no class. Before a mask in the place of
        # a parameter's name counted as one it was 36, 22, 31 and 35, and 48, 28, 43 and 47 with 12, 6, 12
        # and 12 in no class (the first pass's classifier, which read (a) and (c) on the whole text, left 7,
        # 3, 7 and 12 of them).
        self.assertGreater(counts[CLASSES[0]], 50, counts)

    def test_the_classifier_names_the_documented_examples(self):  # pin
        # Five documented examples, each with a marker that the records show: one per class (design 16장
        # 저장) and a second one of (a) (design 9장). The '=<m' example is a root in a value as well: the
        # secret hides the key from the records. The second (a) example needs (a)'s overlap path: the
        # marker holds a part of the secret 'q,m?pwd=x@' outside the cut root 'm', and mask_like hides it,
        # as its URL masking sees the '@' that the cut takes from the records' piece (found in
        # review; a copy of the classifier without that path fails here).
        for root, secrets, text, kept, label in (
                ("/srv/media", ("Kv00q;/srv/media",), "login Kv00q;/srv/media failed",
                 "login Kv00q;<media> failed", CLASSES[0]),
                ("m", ("x/y", "q,m?pwd=x@"), "cannot open rtsp://admin:x/y,Kv00q,m?pwd=x@cam/s",
                 "cannot open rtsp://admin:***,Kv00q,<media>?pwd=***", CLASSES[0]),
                ("/srv/media", (), "cannot open http://[::1]/srv/media?token=/srv/media,x@Kv00q",
                 "cannot open http://***@Kv00q", CLASSES[1]),
                ("media", (" and ht",),
                 "cannot open http://password=Kv01q/Kv02q@media#@cam:554/s and http://Kv00q'@cam/media/x",
                 "cannot open http://***@cam:554/s***tp://Kv00q'@cam/<media>/x", CLASSES[2]),
                ("/srv/media", ("=<m",), "bad password=/srv/media/Kv00q", "bad password***edia>/Kv00q", CLASSES[3])):
            with self.subTest(label=label, root=root), in_folder(self.base), registered(*secrets):
                w = worker(Path(root))
                exc = RuntimeError(text)
                every = set(masking._registered_secrets)
                got = w._err(exc)
                self.assertNotIn("Kv00q", safe_exc(exc))
                self.assertEqual(mask_text(got), f"RuntimeError: {kept}")
                cut = occurrences(text, spellings_of(Path(root), w._root_built, str(Path(root).absolute())),
                                  secrets=every)
                self.assertIn(label, documented_classes(text, "Kv00q", every, cut, got))

    def test_the_classifier_needs_a_cause_for_each_marker(self):  # pin (second pass; the first pass's classifier fails)
        # The seventh round's leak of the password 'Kv00q' (the relative root 'media' and the secret 'z/q',
        # its records built with that round's _err) is in no documented class, alone or with a secret that
        # overlaps a cut root elsewhere in the text ('Q7x;med') or a '*' secret that is not in the text
        # ('*@c'). The first pass's classifier excused the last two as (a) and (c): it read both classes
        # on the whole text (the round's review, NB1). Four more leaks of that round are in no class
        # either, as (b) and (b') need a cut occurrence in the value that ends before the marker: in two
        # the rules cut the root in the value only after the marker (fixed seed 2 for (b'), wide seed
        # 182 for (b), which was narrowed after the second pass's review), in two only
        # before the value (wide seeds 149 for (b) and 156 for (b')). With a cut anywhere in the value,
        # or anywhere before the marker, (b) or (b') excused its case. The secrets of the two (b) cases now
        # hold the key's '=' too: masking hides the value behind a key that a secret cuts before it.
        leak = "cannot open rtsp://admin:Kv00qz/q,media?token=x@cam/s"
        shown = "RuntimeError: cannot open rtsp://admin:Kv00q***,<media>?token=***"
        for root, text, secrets, marker, record, label in (
                ("media", leak, ("z/q",), "Kv00q", shown, "the leak alone"),
                ("media", f"{leak} and Q7x;media/x.jpg", ("z/q", "Q7x;med"), "Kv00q", shown, "a cut root elsewhere"),
                ("media", leak, ("z/q", "*@c"), "Kv00q", shown, "a '*' secret that is not in the text"),
                ("m", "cannot open file://admin:Kv00q?password=Kv01q/m'm\"Kv02q:@cam/m/x and ", ("v00", "01q/m'm\""),
                 "Kv02q", "password=***'<media>\"Kv02q:@cam/<media>/x", "(b') a cut only after the marker"),
                ("m", "file://m@Kv00q/password=Kv01q#m,pwd=Kv02q,@cam/m/x file://password=Kv03q=@cam/m/x ",
                 ("Kv00q/password=", "v03q"), "Kv01q", "file://***@***Kv01q#<media>,pwd=***",
                 "(b) a cut only after the marker"),
                ("m", "failed: rtsp://u:Kv00q/m'Kv01q)@cam/m/x rtsp://password=Kv02q\"m&@cam:554/s ",
                 ("Kv02q\"m", "word="), "Kv02q", "rtsp://pass***Kv02q\"<media>&@cam:554/s",
                 "(b) a cut only before the value"),
                ("media", "http://Kv00q;token=Kv01q,@cam/media/x and "
                          "rtsps://password=Kv02q'media#Kv03q&Kv04q;@cam:554/s ",
                 ("2q'med", "n=Kv0"), "Kv03q", "rtsps://password=***'<media>#Kv03q&Kv04q;@cam:554/s",
                 "(b') a cut only before the value")):
            with self.subTest(label), in_folder(self.base), registered(*secrets):
                w = worker(Path(root))
                exc = RuntimeError(text)
                every = set(masking._registered_secrets)
                before = seventh_round_err(w, exc)
                self.assertNotIn(marker, safe_exc(exc))
                self.assertIn(record, mask_text(before))
                cut = occurrences(text, spellings_of(Path(root), w._root_built, str(Path(root).absolute())),
                                  secrets=every)
                self.assertEqual(documented_classes(text, marker, every, cut, before), [])


if __name__ == "__main__":
    unittest.main()
