"""Fix round 2, G02 (P2R-16, review points B:B-4 and D2:D2-3): ``mask_capped`` never cuts a credential.

``mask_capped(text, limit)`` cuts a long text before it masks it (bounded cost). Its old check at
the cut masked the 256 characters on each side together and alone and compared: masking from the
window's own left edge can align a registered secret's replacements differently from masking the
whole text, so a secret made of a repeated pattern, written twice in a row across the cut, kept up
to 140 characters unmasked; a registered secret longer than 256 characters was not covered at all.
Now the result is always a prefix of ``mask_text(text)`` (whatever ``mask_text`` hides, it hides):
the cut never splits an occurrence of a registered secret, of any length, nor a URL's user
information, and the patterns run on the masked head of the text.

Registered secrets are process-wide: every test here registers its own secrets inside
``registered()``, which restores the registry afterwards, so other tests never see them. Where the
expected cut depends on every registered secret (the reach of ``*`` secrets), ``only=True`` hides
the secrets other tests registered for the block."""

from __future__ import annotations

import contextlib
import random
import string
import time
import unittest

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.common import masking
from qsentry.common.masking import CUT_GUARD, MASK, mask_capped, mask_text


@contextlib.contextmanager
def registered(*secrets, only=False):
    """Register ``secrets`` for the block only (the registry is restored afterwards); ``only``: and
    no other secret in the block."""
    with masking._secrets_lock:
        saved = (set(masking._registered_secrets), masking._secrets_longest_first)
        if only:
            masking._registered_secrets.clear()
            masking._secrets_longest_first = ()
    try:
        for s in secrets:
            masking.register_secret(s)
        yield
    finally:
        with masking._secrets_lock:
            masking._registered_secrets.clear()
            masking._registered_secrets.update(saved[0])
            masking._secrets_longest_first = saved[1]


class ReviewCaseTests(unittest.TestCase):
    S = "QQZZ" * 50  # 200 characters: its prefix equals its suffix

    def check(self, text, limit=1000):
        out = mask_capped(text, limit)
        self.assertLessEqual(len(out), limit)
        self.assertTrue(mask_text(text).startswith(out), (len(out), out[-40:]))
        return out

    def test_repeated_pattern_secret_twice_across_the_first_cut(self):  # review point B:B-4
        with registered(self.S):
            text = "x" * 857 + self.S + self.S + " tail " + "y" * 2000
            out = self.check(text)
        self.assertNotIn("Q", out)  # before the fix: 70 'Q' kept, a run of 140 secret characters
        self.assertEqual(out, "x" * 857)

    def test_repeated_pattern_secret_twice_in_a_row_at_900(self):  # review point D2:D2-3
        with registered(self.S):
            text = "x" * 900 + self.S + self.S + " tail" + "y" * 400
            out = self.check(text)
        self.assertNotIn("QQZZ", out)  # before the fix: 97 secret characters kept

    def test_a_secret_longer_than_256_characters_across_the_cut(self):
        rng = random.Random(7)
        secret = "".join(rng.choice(string.ascii_letters) for _ in range(700))
        with registered(secret):
            text = "ab " * 300 + secret + " end " + "cd " * 3000  # the cut (1256) falls inside the secret
            self.assertLess(text.index(secret), 1256)
            out = self.check(text)
        self.assertNotIn(secret[:8], out)
        self.assertEqual(out, ("ab " * 300)[:1000])

    def test_a_secret_holding_a_slash_inside_the_user_information(self):
        # the secret hides the '/' that seemed to end the user information: the URL is still masked
        url = "rtsp://user9:p/w0rd"
        with registered("p/w0rd"):
            text = ("x " * 700)[:1256 - len(url) - 1] + " " + url + "@cam/stream " + "y " * 2000
            self.assertEqual(text.index("@cam"), 1256)  # the first cut lies right before the '@'
            out = self.check(text)
        self.assertNotIn("user9", out)
        self.assertNotIn("p/w", out)

    def test_a_secret_ending_with_the_mask_character_before_a_long_one_across_the_cut(self):
        # mask_text masks the 600-character secret first; its mask then completes 'Admin12*', so
        # 'Admin12' is masked too. Cutting at the long secret's start alone would keep 'Admin12':
        # while such a secret is registered the cut keeps the secrets' reach from every occurrence.
        long_secret = "QZ" * 300
        with registered(long_secret, "Admin12*", only=True):
            text = "k" * 893 + "Admin12" + long_secret + " tail " + "y" * 3000
            self.assertEqual(mask_text(text)[890:900], "kkk***** t")
            out = self.check(text)
        self.assertEqual(out, "")  # the reach (1208 characters) runs past the start: dropped

    def test_the_reach_keeps_what_lies_before_it(self):
        long_secret = "QZ" * 150
        with registered(long_secret, "Admin12*", only=True):
            text = "k" * 973 + "Admin12" + long_secret + " tail " + "y" * 3000
            self.assertEqual(mask_text(text)[970:980], "kkk***** t")
            out = self.check(text)
        self.assertNotIn("Admin12", out)
        self.assertEqual(out, "k" * (980 - (300 + 8 + 300)))  # cut at the long secret's start minus the reach

    def test_a_secret_starting_with_the_mask_character_after_a_long_one(self):
        # mask_text masks the 300-character secret first; '*Secret99' then takes the last character of
        # its mask, so 'Secret99' is masked although no '*' precedes it in the text. The first cut
        # (1256) splits 'Secret99' and no secret runs across it: a secret that starts with '*' alone
        # (none ends with '*' or holds '***') makes the cut keep the reach from every occurrence
        long_secret = "QZ" * 150
        with registered(long_secret, "*Secret99", only=True):
            text = "k" * 950 + long_secret + "Secret99" + " tail " + "y" * 3000
            self.assertEqual(mask_text(text)[948:958], "kk***** ta")
            out = self.check(text)
        self.assertNotIn("Secret", out)  # a cut left at 1256 keeps '***Secret'
        self.assertEqual(out, "k" * (950 - (300 + 9 + 300)))  # the long secret's start minus the reach

    def test_a_long_secret_starting_at_the_cut_behind_masked_copies(self):
        # the 300-character secret starts right at the first cut (1256), after 'Admin12': masking it
        # completes 'Admin12*'. Two masked copies at the start shrink the head by 594 characters, so a
        # cut left at 1256 would keep 'Admin12': the reach also covers occurrences that start at or
        # after the cut
        long_secret = "QZ" * 150
        with registered(long_secret, "Admin12*", only=True):
            text = long_secret * 2 + "k" * 649 + "Admin12" + long_secret + " tail " + "y" * 3000
            self.assertEqual(text.index(long_secret, 600), 1256)
            self.assertEqual(mask_text(text)[:8], "******kk")
            self.assertEqual(mask_text(text)[653:663], "kk***** ta")
            out = self.check(text)
        self.assertNotIn("Admin12", out)
        self.assertEqual(out, "")  # the reach from 1256 runs back over the copies at the start: dropped

    def test_short_and_honest_texts_are_unchanged(self):
        self.assertEqual(mask_capped("rtsp://u:p@h/x"), f"rtsp://{MASK}@h/x")
        self.assertEqual(mask_capped("x" * 3000), "x" * 1000)
        honest = "open rtsp://***@10.0.0.5/stream failed: " + "ab " * 9000
        self.assertEqual(mask_capped(honest), honest[:1000])
        self.assertEqual(mask_capped("rtsp://***@cam/s " * 1600), ("rtsp://***@cam/s " * 1600)[:1000])


def random_secret(rng, alphabet):
    n = rng.choice((3, 4, 5, 8, 12, 30, 90, 200, 257, 400, 600))
    if rng.random() < 0.5:  # a repeated pattern
        unit = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 4)))
        return (unit * (n // len(unit) + 1))[:n]
    return "".join(rng.choice(alphabet) for _ in range(n))


def random_text(rng, secrets, tokens):
    """Pieces: filler, registered secrets (sometimes twice in a row), URLs with user information
    and password= values (their parts are fresh tokens), masked bits."""
    parts = []
    while sum(map(len, parts)) < rng.choice((300, 1200, 1500, 3000, 6000)):
        k = rng.random()
        if k < 0.3:
            parts.append("".join(rng.choice("ab xy\t'") for _ in range(rng.randint(1, 300))))
        elif k < 0.5 and secrets:
            s = rng.choice(secrets)
            parts.append(s * rng.choice((1, 1, 2, 3)))
        elif k < 0.75:
            user, pw = f"usr{len(tokens):05d}q", f"pwd{len(tokens):05d}q"
            tokens += [user, pw]
            parts.append(rng.choice(("rtsp://", "http://", " rtsp://", "'rtsp://")) + f"{user}:{pw}"
                         + rng.choice(("@cam", "@h@i", "@10.0.0.5:554")) + rng.choice(("/s ", " ", "'", "/a/b?c ")))
        elif k < 0.85:
            value = f"val{len(tokens):05d}q"
            tokens.append(value)
            parts.append(rng.choice((" password=", " pwd=", "&token=")) + value + rng.choice((" ", "&", ";")))
        else:
            parts.append(rng.choice((MASK, f"rtsp://{MASK}@cam/s ", "://", "@", "/")))
    return "".join(parts)


def completed_word_case(rng, shape):
    """A registered word that ``mask_text`` masks only because a long secret beside it is masked
    first and lends it its ``*``; the first cut (``limit + 256``) falls inside the word or right
    after it, and no registered secret in the text runs across that cut. ``start``: the word's secret starts with ``*`` (and no
    secret ends with ``*`` or holds ``***``); the long secret ends right before the word. ``end``:
    the word's secret ends with ``*``; the long secret starts at or just after the cut, behind one or
    two masked copies of it at the start of the text that shrink the masked head. Returns
    (secrets, text, limit, word)."""
    long_secret = "".join(rng.choice("QZ") for _ in range(rng.randint(260, 420)))
    m = len(long_secret)
    word = "".join(rng.choice("ABCDEFGHJKMNP23456789") for _ in range(rng.randint(4, 12)))
    others = tuple("*" + "".join(rng.choice("abcdefghjkmnp") for _ in range(rng.randint(3, 8)))
                   for _ in range(rng.randint(0, 2)))  # more secrets that start with '*'
    limit = rng.choice((1000, rng.randint(600, 1500)))
    first_cut = limit + CUT_GUARD

    def fill(n):
        parts = []
        while sum(map(len, parts)) < n:
            parts.append(rng.choice([rng.choice("x .-") * rng.randint(1, 40), *others]))
        return "".join(parts)[:n]

    if shape == "start":
        end = first_cut - rng.randint(1, len(word) - 1)  # the long secret ends here
        text = fill(end - m) + long_secret + word + " tail " + fill(2000)
        return (long_secret, "*" + word, *others), text, limit, word
    at = first_cut + rng.randint(0, len(word) - 1)  # the long secret starts here
    copies = 1 if 2 * (m + 10) > at - len(word) else rng.randint(1, 2)
    head = "".join(fill(rng.randint(0, 10)) + long_secret for _ in range(copies))
    text = head + fill(at - len(word) - len(head)) + word + long_secret + " tail " + fill(2000)
    assert text.index(word + long_secret) == at - len(word)
    return (long_secret, word + "*", *others), text, limit, word


class PropertyTests(unittest.TestCase):
    """Random texts, secrets and limits: the result is a prefix of ``mask_text(text)`` of at most
    ``limit`` characters (exactly its first ``limit`` characters when the text is at most
    ``limit + 256`` long), with no registered secret and no unmasked user information."""

    def run_cases(self, seed, alphabet, n, leaks):
        """``leaks``: None (prefix only), "secrets" (no registered secret in the result) or "all"
        (also no part of any URL's user information or password= value: the secrets' alphabet then
        cannot touch a URL, so ``mask_text`` hides every such part)."""
        rng = random.Random(seed)
        hidden = cut = 0
        for i in range(n):
            secrets = [random_secret(rng, alphabet) for _ in range(rng.randint(0, 3))]
            tokens: list[str] = []
            with registered(*secrets):
                text = random_text(rng, secrets, tokens)
                limit = rng.choice((1, 10, 100, 500, 1000, 1000, 2000, rng.randint(1, 3000)))
                out, full = mask_capped(text, limit), mask_text(text)
                live = masking._secrets_longest_first
            ctx = (seed, i, limit, len(text))
            self.assertLessEqual(len(out), limit, ctx)
            self.assertTrue(full.startswith(out), ctx)
            if len(text) <= limit + CUT_GUARD:
                self.assertEqual(out, full[:limit], ctx)
                if len(full) <= limit:
                    self.assertEqual(out, full, ctx)
            else:
                cut += 1
            if leaks is not None:
                for s in live:
                    self.assertNotIn(s, out, ctx)
            if leaks == "all":
                for tok in tokens:
                    self.assertNotIn(tok, full, ctx)  # the premise: mask_text hides it
                    self.assertNotIn(tok, out, ctx)
                    hidden += 1
        return hidden, cut

    def test_secrets_that_cannot_touch_a_url(self):
        hidden, cut = self.run_cases(20261128, "QZz9ab=&x", 1500, "all")
        self.assertGreater(hidden, 3000)
        self.assertGreater(cut, 300)  # many texts are cut before masking

    def test_secrets_with_url_characters(self):
        # '/', '@', ':', quotes and white space inside secrets change what the URL pattern sees
        _, cut = self.run_cases(1128, "QZqz9ab /@:'=&x", 1500, "secrets")
        self.assertGreater(cut, 300)

    def test_secrets_with_the_mask_character(self):
        # '*' in a secret lets it match across a mask: the result is still a prefix of mask_text
        _, cut = self.run_cases(4242, "*Qz9a ", 1000, None)
        self.assertGreater(cut, 200)

    def test_a_long_secret_across_the_cut_among_mask_character_secrets(self):
        # a registered secret of 260-700 characters runs across the first cut; pieces of secrets
        # that start or end with '*' or hold '***' lie right before and after it
        rng = random.Random(5150)
        kept = 0
        for i in range(1500):
            long_secret = "".join(rng.choice("QZ") for _ in range(rng.randint(260, 700)))
            stars = []
            for _ in range(rng.randint(1, 3)):
                core = "".join(rng.choice("ab*") for _ in range(rng.randint(1, 6)))
                stars.append(rng.choice(("*" + core, core + "*", core + MASK + core, "**" + core + "*")))
            limit = rng.choice((100, 500, 1000, 1000, rng.randint(1, 1500)))
            first_cut = limit + CUT_GUARD
            start = rng.randint(max(0, first_cut - len(long_secret) + 1), first_cut - 1)
            before = "".join(rng.choice(["a", "b", "*", "ab", "a*"] + stars) for _ in range(rng.randint(0, 6)))
            after = "".join(rng.choice(["a", "b", "*"] + stars) for _ in range(rng.randint(0, 6)))
            text = ("x" * start)[:max(0, start - len(before))] + before + long_secret + after + " tail " + "y" * 2000
            with registered(long_secret, *stars, only=True):
                out, full = mask_capped(text, limit), mask_text(text)
            ctx = (i, limit, start, stars)
            self.assertLessEqual(len(out), limit, ctx)
            self.assertTrue(full.startswith(out), ctx)
            kept += bool(out)
        self.assertGreater(kept, 300)  # not every case is dropped

    def test_a_secret_completed_by_the_mask_of_a_long_one_next_to_the_cut(self):
        # see completed_word_case: the word is masked only because the long secret beside it is;
        # 800 cases of each shape
        rng = random.Random(2811)
        kept = 0
        for i in range(1600):
            shape = ("start", "end")[i % 2]
            secrets, text, limit, word = completed_word_case(rng, shape)
            with registered(*secrets, only=True):
                out, full = mask_capped(text, limit), mask_text(text)
            ctx = (i, shape, limit, secrets[1:])
            self.assertNotIn(word, full, ctx)  # the premise: mask_text hides the word
            self.assertLessEqual(len(out), limit, ctx)
            self.assertTrue(full.startswith(out), ctx)
            kept += bool(out)
        self.assertGreater(kept, 150)  # not every case is dropped (242 kept)


class CostTests(unittest.TestCase):
    """The cost stays bounded for long texts full of secrets (60 kB, the largest worker result)."""

    def timed(self, text, limit=1000):
        t0 = time.perf_counter()
        out = mask_capped(text, limit)
        return out, time.perf_counter() - t0

    def test_long_texts_of_secrets(self):
        long_secret = "QQZZ" * 150
        many = [f"camPass{i:03d}word" for i in range(64)]
        with registered(long_secret, "aaa", "*x*", *many):
            for text in ("QQZZ" * 15000, "a" * 60000, "*x*" * 20000, "".join(many) * 50,
                         ("rtsp://u:" + long_secret + "@h/ ") * 90, "a://" * 15000):
                with self.subTest(text[:12]):
                    out, elapsed = self.timed(text)
                    self.assertTrue(mask_text(text).startswith(out))
                    self.assertLess(elapsed, 0.2, (len(text), elapsed))


if __name__ == "__main__":
    unittest.main()
