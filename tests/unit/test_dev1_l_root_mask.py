"""What the media records show of an error that names the media root, and where a spelling of the root
counts as a whole path (dev batch 1, sixth round, after the review of the fifth round: findings
X1, X2, X9, NB2 and NB3, and the absolute-root form of N3(a) of the review of
the fourth round).

X1: ``MediaWorker._err`` leaves '<media>' and the exception type's name as they are, but its text is
not what the records keep. ``_fail`` masks the whole text again (``mask_text``: the FAILED result's
``error`` and ``detail.reason``, the worker's ``last_error``), and the incident layer masks it once more
for the media line (``mask_capped``). These later passes stay (defence in depth): a registered secret
that is a part of '<media>' or of the type's name is masked there ('<m***a>', 'OS***': over-masking,
nothing shown), and a parameter value that starts with '<media>' is masked whole ('token=***'). The
fifth round's tests checked ``_err`` alone; here every case is checked in the records too, through the
worker's real failure path (``_fail``) and the incident layer's media line (``EventProcessor``). The
media line's own pass cannot be seen here: ``records`` feeds the incident layer texts that ``_fail``
has masked already, which ``mask_capped`` leaves as they are (the review of the sixth round, R3: a
copy without that pass passed this module). Its pin is
``tests.unit.test_p2fix_merge_wiring.MediaTextCapTests.test_error_and_reason_are_masked_and_cut_like_the_proxy``
(a long text with a password, given to the incident layer unmasked, fails on that copy).

Boundary rules v2 (X2, X9, NB2, N3(a)). Left: at the start of the text or after a character that is
not a letter or digit of any script, '_', '.', '-' or '~'; besides, a spelling that starts with '//'
is not taken right after ':', one that starts with a single '/' not right after ':/' (it would start at
the second '/' of '://'), and a relative one not right after '://': a URL's authority is never the
root. Right: at the end of the text, or before '/', a quote, white space, ')', ',', ';', ']', '>',
'&', '?' or '#', or before ':', '.' or '!' that white space or the end of the text follows; '=' never
ends a spelling; and a spelling that ends with ':' is not taken before '//' (a URL's scheme). The
fifth round took the relative root 'rtsp:' in 'rtsp://admin:pw@...' (the password shown:
'<media>//admin:pw@...'), the roots '/admin', 'admin' and '//admin' in 'rtsp://admin,x:pw@...', and
left the root in 'cannot open /srv/media: Permission denied', '... on /srv/media.',
'?dir=/srv/media&mode=read' and 'file:///srv/media?token=...'.

The fuzz reads the rules on its own (``occurrences``, no regular expression) and requires: ``_err``
cuts exactly there (no whole-path occurrence left, nothing else replaced), a text without one is
``safe_exc(exc)``, and no credential that ``safe_exc`` masks shows in the records, except the
documented residual classes (``RESIDUAL``; design 16장 저장). Tests marked RED fail on the tree of the
fifth round; pins pass there.

Seventh round (``test_dev1_m_root_mask``): an occurrence that starts inside a URL's user information,
as masking finds it in the plain text (from the first character after '://' to the '@' it keeps, that
'@' included), is left to the URL masking: ``_err`` does not cut there and goes on at the next
character. The oracle reads that rule from the pattern the masking module documents (``USERINFO``,
not ``masking.userinfo_spans``), and the fuzz counts the texts where it applies ('left to the URL
masking'). With this oracle the fuzz fails on the sixth round's tree (it cut there); every other test
here is unchanged and passes on both.

Second pass of the seventh round (the adversarial review of the round, N1 and N2): in the fuzz no
occurrence starts at a user information's '@', and none left to the URL masking overlaps a later one
(no fuzz root overlaps itself), so a copy of the oracle that leaves out the '@' (``a <= i < b``) or
goes on after a left occurrence's end (``i += len(s)``) passed the fuzz. ``OracleTests`` reads both
on fixed texts (each fails on its copy; the fuzz and its counts are unchanged).

Eighth round (``test_dev1_n_root_mask``): ``_err`` also leaves an occurrence that starts inside a URL's
user information as ``mask_text`` finds it after it has replaced the registered secrets (a secret that
holds '/', white space or a quote can make it longer than the plain text shows). The oracle reads that
second view on its own: it replaces the registered secrets itself (``masked_with_map``: longest first,
then by text, on a list of characters that keeps where each one begins in the text), runs ``USERINFO``
on the result and maps each span back (``masked_user_information``). The fuzz passes every registered
secret to the oracle and counts the texts where only the second view leaves an occurrence ('left for
the secret-masked text only'). ``OracleTests`` reads the second view on fixed texts. Second pass of
the round (its review, B1): no fuzz text has an occurrence that starts at the '@' of a user information
that only the second view has, so a copy of the oracle that left that '@' out of the second view
(``a <= i < b``) passed the fuzz; ``OracleTests`` reads that bound on three fixed texts (the root
``@cam``; each fails on that copy).
"""

from __future__ import annotations

import contextlib
import errno
import os
import random
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry first)
from tests.unit.test_dev1_h_error_texts import EID, REL, Base, rendered
from tests.unit.test_dev1_j_root_mask import registered
from tests.unit.test_events_p2fix_b_support import Feed, Media
from tests.unit.test_media_helpers import IPPP, FakeChannel, ring_packets, wait_results
from qsentry.common import masking
from qsentry.common.event_types import MediaKind, MediaRequest, MediaState
from qsentry.common.masking import mask_capped, mask_text, safe_exc
from qsentry.media.config import MediaConfig
from qsentry.media.storage import MediaStore
from qsentry.media.worker import MediaWorker

EIO_TEXT = f"[Errno {errno.EIO}] {os.strerror(errno.EIO)}"
WORKER_LOG = "qsentry.media.worker"
REQUEST = MediaRequest("s", MediaKind.SNAPSHOT, "cam01", 0, EID, 3.0, 38400, REL)
TEXT_MAX = 1000  # the incident layer's cap of a media line's error and reason


def worker(root: Path | str) -> MediaWorker:
    """A worker that is never started (its constructor touches no file)."""
    return MediaWorker(MediaConfig(min_free_mb=0.0, fsync=False), root, live=False)


def media_line(error: str, reason: str) -> dict:
    """The media line the incident layer writes for a FAILED snapshot result with ``error`` and
    ``detail.reason`` (a live ``EventProcessor`` with a scripted media service)."""
    with tempfile.TemporaryDirectory() as d:
        media = Media()
        feed = Feed(d, live=True, media=media, snapshot=True, clip=False)
        try:
            feed.step(dict(tid=1), t=10.0)
            (snap,) = media.requests
            media.push(media.result(snap, MediaState.FAILED, size_bytes=0, sha256="", start_t=None, end_t=None,
                                    error=error, detail={"reason": reason}))
            feed.step(active=True)
            (line,) = feed.media_rows()
        finally:
            feed.log.close()
    return line


def records(test: unittest.TestCase, w: MediaWorker, exc: BaseException, line: bool = True) -> dict[str, str]:
    """What the records keep of ``exc``: the worker's failure path (``_fail`` with the text of
    ``_err``, as the snapshot and clip paths call it): the FAILED result's error and detail.reason
    and the worker's last_error; with ``line``, the media line's error and reason as well."""
    w._warned.clear()  # the failure warning is rate-limited per worker: one per call here
    with test.assertLogs(WORKER_LOG, "WARNING"):
        w._fail(REQUEST, w._err(exc))
    (result,) = w.poll_results()
    out = {"error": result.error, "reason": result.detail["reason"], "last_error": w.counters.last_error}
    if line:
        shown = media_line(result.error, result.detail["reason"])
        out |= {"line error": shown["error"], "line reason": shown["reason"]}
    return out


def final(text: str) -> str:
    """The text the records keep of ``_err``'s text: masked by ``_fail``, then by the media line."""
    return mask_capped(mask_text(text), TEXT_MAX)


# ---------------------------------------------------------------------------- the rules, read alone
def spellings_of(root: Path, *absolute: str | None) -> set[str]:
    """The root as given and its absolute paths (when built, at the call), plain and as ``repr``
    escapes them (the inside of the quotes)."""
    plain = {str(root), *(a for a in absolute if a is not None)}
    return plain | {repr(s)[1:-1] for s in plain}


def left_ok(text: str, i: int, s: str) -> bool:
    if i and (text[i - 1].isalnum() or text[i - 1] in "_.~-"):
        return False
    if s.startswith("//"):
        return text[i - 1:i] != ":"
    if s.startswith("/"):
        return text[max(0, i - 2):i] != ":/"
    return text[max(0, i - 3):i] != "://"


def right_ok(text: str, j: int, s: str) -> bool:
    if s.endswith(":") and text.startswith("//", j):
        return False
    if j == len(text):
        return True
    c = text[j]
    if c in "/'\"),;]>&?#" or c.isspace():
        return True
    return c in ":.!" and (j + 1 == len(text) or text[j + 1].isspace())


# A URL's user information as the masking module documents it: group 1, from the first character
# after '://' to the last '@' of the run (up to '/', white space or a quote), which masking keeps.
USERINFO = re.compile(r"[A-Za-z][A-Za-z0-9+.\-]*://([^/\s'\"]+)@")


def user_information(text: str) -> list[tuple[int, int]]:
    """(first character, '@') of each URL user information that masking finds in ``text`` as given."""
    return [m.span(1) for m in USERINFO.finditer(text)]


def masked_with_map(text: str, secrets) -> tuple[str, list[int]]:
    """``text`` with the registered ``secrets`` replaced as masking replaces them (those of three or more
    characters, longest first, then by text; each where it occurs, from left to right, by '***'), on a
    list of (character, where it begins in ``text``): the result and, per character, where it begins
    (each character of a mask: where the characters it replaced began)."""
    cells = [(c, i) for i, c in enumerate(text)]
    for secret in sorted({s for s in secrets if len(s) >= 3}, key=lambda s: (-len(s), s)):
        out, j = [], 0
        while j < len(cells):
            if "".join(c for c, _ in cells[j:j + len(secret)]) == secret:
                out += [("*", cells[j][1])] * 3
                j += len(secret)
            else:
                out.append(cells[j])
                j += 1
        cells = out
    return "".join(c for c, _ in cells), [i for _, i in cells]


def masked_user_information(text: str, secrets) -> list[tuple[int, int]]:
    """(first character, '@') in ``text`` of each URL user information that masking finds in ``text``
    with the registered ``secrets`` replaced first (``masked_with_map``): the first character maps to
    where it (or the occurrence its mask replaced) begins, the '@' to where it stands in ``text``."""
    masked, where = masked_with_map(text, secrets)
    return [(where[a], where[b]) for a, b in user_information(masked)]


def occurrences(text: str, spellings: set[str], in_urls: list | None = None, secrets=(),
                by_secrets: list | None = None) -> list[tuple[int, int]]:
    """(start, end) of each occurrence the rules take, leftmost first and, at one place, the longest
    spelling that the rules allow there (as a regular expression with the alternatives longest first).
    Since the seventh round, one that starts inside a URL's user information (``user_information``,
    from its first character to its '@', that '@' included) is left to the URL masking: not taken, and
    the search goes on at the next character; ``in_urls`` collects those. Since the eighth round, so is
    one that starts inside a user information of the text with the registered ``secrets`` replaced
    (``masked_user_information``); ``by_secrets`` collects those that only this second view leaves."""
    spans = user_information(text)
    second = masked_user_information(text, secrets) if secrets else []
    order = sorted(spellings, key=lambda s: (-len(s), s))
    found, i = [], 0
    while i < len(text):
        for s in order:
            if text.startswith(s, i) and left_ok(text, i, s) and right_ok(text, i + len(s), s):
                plain = any(a <= i <= b for a, b in spans)
                if plain or any(a <= i <= b for a, b in second):
                    if in_urls is not None:
                        in_urls.append((i, i + len(s)))
                    if by_secrets is not None and not plain:
                        by_secrets.append((i, i + len(s)))
                    i += 1
                else:
                    found.append((i, i + len(s)))
                    i += len(s)
                break
        else:
            i += 1
    return found


def expected_err(exc: BaseException, spellings: set[str], secrets=()) -> str:
    text = str(exc)
    pieces, pos = [], 0
    for a, b in occurrences(text, spellings, secrets=secrets):
        pieces.append(text[pos:a])
        pos = b
    pieces.append(text[pos:])
    return f"{type(exc).__name__}: " + "<media>".join(mask_text(p) for p in pieces)


class FinalRecordTests(Base):
    """X1: what the records keep, through the worker's failure path and the incident layer."""

    def snapshot_records(self, root: Path, *patches) -> tuple[str, str, str]:
        """A started video-clock worker on ``root`` whose snapshot fails (the public path: ``request``,
        the media thread, ``_snapshot``, ``_fail``); (error, detail.reason, last_error)."""
        w = MediaWorker(MediaConfig(min_free_mb=0.0, fsync=False), root, live=False)
        ch = FakeChannel(w, channel_id="cam01", keep_s=60)
        ch.segment(IPPP)
        w.start()
        try:
            ch.feed(ring_packets(IPPP))
            with self.assertLogs(WORKER_LOG, "WARNING"), contextlib.ExitStack() as stack:
                for patch in patches:
                    stack.enter_context(patch)
                w.request(REQUEST)
                results = wait_results(w, 1, timeout_s=15.0)
        finally:
            w.close()
        final_results = [r for r in results if r.state is not MediaState.GENERATING]
        self.assertEqual([r.state for r in final_results], [MediaState.FAILED])
        return final_results[0].error, final_results[0].detail.get("reason"), w.counters.last_error

    def failing_write(self, root: Path):
        """The snapshot's write fails with EIO naming the snapshot's path below the root."""
        def write_atomic(store, path, data):
            raise OSError(errno.EIO, os.strerror(errno.EIO), str(path))
        return mock.patch.object(MediaStore, "write_atomic", write_atomic)

    def check_hidden(self, texts, root: Path) -> None:
        for text in texts:
            for part in (str(self.base), repr(str(self.base))[1:-1], "install-q7"):
                self.assertNotIn(part, text)

    def test_the_records_name_media_and_no_part_of_the_root(self):  # pin
        root = self.base / "install-q7" / "media"
        want = f"OSError: {EIO_TEXT}: {rendered(str(root / REL), '<media>/' + REL)}"
        got = self.snapshot_records(root, self.failing_write(root))
        self.assertEqual(got, (want, want, want))
        line = media_line(got[0], got[1])
        self.assertEqual((line["error"], line["reason"]), (want, want))
        self.check_hidden((*got, line["error"], line["reason"]), root)

    def test_registered_secrets_in_media_and_the_type_name_are_over_masked(self):  # pin
        # 'edi' is a part of '<media>', 'Error' of 'OSError': _err leaves both (fifth round), the
        # records mask them ('<m***a>', 'OS***'): nothing is shown, the masking is only wider.
        root = self.base / "install-q7" / "media"
        with registered("edi", "Error"):
            exc = OSError(errno.EIO, os.strerror(errno.EIO), str(root / REL))
            self.assertEqual(worker(root)._err(exc), f"OSError: {EIO_TEXT}: {rendered(str(root / REL), '<media>/' + REL)}")
            want = f"OS***: {EIO_TEXT}: {rendered(str(root / REL), '<m***a>/' + REL)}"
            got = self.snapshot_records(root, self.failing_write(root))
            self.assertEqual(got, (want, want, want))
            line = media_line(got[0], got[1])
            self.assertEqual((line["error"], line["reason"]), (want, want))
            self.assertEqual(records(self, worker(root), exc), dict.fromkeys(
                ("error", "reason", "last_error", "line error", "line reason"), want))
        self.check_hidden((*got, line["error"], line["reason"]), root)
        for secret in ("edi", "Error"):
            self.assertNotIn(secret, want)

    def test_a_parameter_value_that_starts_with_the_root_is_masked_whole(self):  # pin (NB3)
        root = self.base / "install-q7" / "media"
        w = worker(root)
        for text, err, kept in (
                (f"bad token={root}/abc", "bad token=<media>/abc", "bad token=***"),
                (f"bad token=a1,{root}/x&mode=r", "bad token=***<media>/x&mode=r", "bad token=***&mode=r")):
            with self.subTest(text=text):
                exc = RuntimeError(text)
                self.assertEqual(w._err(exc), f"RuntimeError: {err}")  # _err: the rest of the value shows
                self.assertEqual(records(self, w, exc), dict.fromkeys(
                    ("error", "reason", "last_error", "line error", "line reason"), f"RuntimeError: {kept}"))
        with registered("Error"):
            self.assertEqual(records(self, w, RuntimeError(f"bad token={root}/abc"), line=False)["error"],
                             "Runtime***: bad token=***")


class BoundaryTests(Base):
    """Boundary rules v2: each case in ``_err``'s text and in the records."""

    def check(self, root: Path | str, text: str, body: str, kept: str | None = None) -> None:
        w = worker(Path(root))
        exc = RuntimeError(text)
        self.assertEqual(w._err(exc), f"RuntimeError: {body}")
        self.assertEqual(records(self, w, exc), dict.fromkeys(
            ("error", "reason", "last_error", "line error", "line reason"), f"RuntimeError: {kept or body}"))

    def test_a_relative_root_named_like_a_scheme_leaves_the_url_whole(self):  # RED: the password shown (X2)
        self.check("rtsp:", "cannot open rtsp://admin:pw@10.0.0.5/s", "cannot open rtsp://***@10.0.0.5/s")
        self.check("rtsp:", "rtsp:/cam01/x.jpg failed", "<media>/cam01/x.jpg failed")  # no '//': the root

    def test_a_urls_authority_is_never_the_root(self):  # RED: '<media>,x:pw@' (N3(a), absolute form too)
        for root in ("/admin", "admin", "//admin"):
            with self.subTest(root=root):
                self.check(root, "cannot open rtsp://admin,x:pw@10.0.0.5/s", "cannot open rtsp://***@10.0.0.5/s")

    def test_punctuation_and_url_delimiters_end_the_root(self):  # RED: the root left (X9, NB2)
        for text, body in (("cannot open /srv/media: Permission denied", "cannot open <media>: Permission denied"),
                           ("no space left on /srv/media.", "no space left on <media>."),
                           ("gone: /srv/media! retry", "gone: <media>! retry"),
                           ("cannot read /srv/media.\tnext", "cannot read <media>.\tnext"),
                           ("request failed: ?dir=/srv/media&mode=read", "request failed: ?dir=<media>&mode=read"),
                           ("cannot open file:///srv/media?token=hunter2", "cannot open file://<media>?token=***"),
                           ("see /srv/media#cam01", "see <media>#cam01")):
            with self.subTest(text=text):
                self.check("/srv/media", text, body)

    def test_a_file_url_of_a_path_below_the_root(self):  # pin
        self.check("/srv/media", "cannot open file:///srv/media/cam01/x.jpg", "cannot open file://<media>/cam01/x.jpg")

    def test_other_paths_stay_as_they_are(self):  # pin
        for root, exc in (
                ("/srv/media", RuntimeError("cannot read /srv/media.old/x")),
                ("/srv/media", FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), "/srv/media.")),
                ("/srv/media", RuntimeError("cannot read /srv/media:x")),
                ("/srv/media", RuntimeError("cannot read /srv/media-old/x")),
                ("/data/token", OSError(errno.EIO, os.strerror(errno.EIO), "/data/token=hunter2/x.jpg"))):
            with self.subTest(text=str(exc)):
                w = worker(Path(root))
                got = w._err(exc)
                self.assertEqual(got, safe_exc(exc))  # as for any text without the root
                self.assertNotIn("<media>", got)
                self.assertNotIn("hunter2", got)
                self.assertEqual(records(self, w, exc, line=False)["error"], mask_text(safe_exc(exc)))


# ---------------------------------------------------------------------------- the fuzz
ABSOLUTE_ROOTS = ("/srv/media", "/admin", "/data/token", "//admin", "/x", "/a b/media", "/it's/m", '/q"x/m',
                  "/q\\x/m", "/카메라/m", "/srv/m:", "/p@ss/m")
RELATIVE_ROOTS = ("media", "admin", "rtsp:", "token", "p@ss", "x", "m.d")
SEEDS = (20261221, 1, 2, 3)
TEXTS_PER_SEED = 1500
SEPARATORS = (" ", "", "", "\n", "\t", ";", ",", "'", '"', ": ", ". ", "(", ")", "!", " -> ", "&", "?")
NOISE = ("cannot open", "failed", EIO_TEXT, "카메라", "é", "Ω", "\u00a0", "\udcff", "***", "<media>", "\\", "\\\\",
         "x.jpg", "/cam01/x.jpg", "~", ".", ":", "//", "://", "@", "=")
SUFFIXES = ("", "", "/cam01/x.jpg", "/", ".", ". ", ":", ": x", "!", "?q=1", "&a=b", "#f", "=v", "-old", ".old",
            ":x", "//u:p@h", "'", "\n", ",")
# Documented residual classes (design 16장 저장): a credential that ``safe_exc`` masks may show in the
# records only for one of these causes (``residual``).
# 'at in the root': an '@' inside an occurrence of the root (a root such as 'p@ss') ended a URL's user
# information for ``safe_exc``; the records see '<media>' there, so the user information ends
# elsewhere or is not found, and what that masking hid shows (also what it hid by taking away a ';').
# Tested by taking the cause away: with each such '@' made neutral, ``mask_text`` shows it too. Since
# the seventh round an occurrence inside a user information that masking finds in the plain text is
# not cut (``occurrences``), so what is left of this class comes from registered secrets that hold the
# root: masked first, such a secret gives ``safe_exc`` a user information that the plain text does not
# have ('http://Kv00q:/p@ss/m/S01k!@cam/...' with the root '/p@ss/m' and the secret '/p@ss/m/S01k!':
# the plain text's run ends at the root's '/', so the root is cut, and the secret's '@' is made
# neutral with the root's, so the classifier names this class).
# 'parameter in the root': an occurrence of the root holds a parameter's name and '=' (a folder named
# like 'token=blue', as in a TMPDIR of the tests: every absolute spelling of a relative root holds
# it); ``safe_exc`` takes the text after it as that parameter's value and masks it, ``_err`` replaces
# the root first (masking first would change the root's path), so that text is masked by its own
# rules only. Tested by taking the cause away: with each '=' inside an occurrence of the root made
# neutral, ``mask_text`` shows it too.
# 'secret and root': a registered secret that holds or crosses an occurrence of the root is cut there
# (its part outside the root shows), and so is what its replacement hid (a '/' or ';' taken away, so
# that a URL's user information reached its '@' or a parameter's value ran on). Tested by taking the
# cause away: without the secrets the root cuts, ``mask_text`` shows it too.
# 'root in a value': a parameter's value holds the root as a whole path at its start or after a
# separator, before the credential; ``_err`` cuts the value there and masks its part after the root
# without the key, and the records mask the whole text again from the key, unless they no longer see
# the key (a URL's user information before it, which a '/' of the root's spelling ended, runs on
# across '<media>' to a later '@' and takes the key with it): then the value's part after that '@'
# shows. Tested on the text as written (``PARAM``: the value as masking reads it).
# 'several': only the first three causes taken away together explain it.
RESIDUAL = ("at in the root", "parameter in the root", "secret and root", "root in a value", "several")
PARAM = re.compile(  # as masking reads it
    r"(?i)(?:passw(?:(?:or)?d)?|passphrase|passcode|pword|pswd|pwd|psw|pw|(?<!com)(?<!by)pass|loginpas"
    r"|secret|token|jwt|auth(?:basic)?|(?:api|access|auth|pass|private|secret|stream)_?key|\*{3}\w*)\d{0,2}="
    r"([^&\s'\";]+)")


def residual(text: str, token: str, found: list[tuple[int, int]], secrets: list[str], cut: list[str]) -> str | None:
    """The residual class of ``token``, which the records show and ``mask_text(text)`` (with
    ``secrets`` registered) masks; None when no documented cause explains it."""
    def shown_without(at: bool = False, eq: bool = False, secret: bool = False) -> bool:
        chars = list(text)
        neutral = "@" * at + "=" * eq  # these characters inside an occurrence of the root made neutral
        for a, b in found:
            chars[a:b] = ["%" if c in neutral else c for c in chars[a:b]]
        with registered(*[t for t in secrets if not (secret and t in cut)]):
            return token in mask_text("".join(chars))

    if shown_without(at=True):
        return "at in the root"
    if shown_without(eq=True):
        return "parameter in the root"
    if token in cut or shown_without(secret=True):
        return "secret and root"
    start = text.index(token)
    for m in PARAM.finditer(text):
        a, b = m.span(1)
        if a <= start and start + len(token) <= b and any(a <= r and e <= start for r, e in found):
            return "root in a value"
    if shown_without(at=True, eq=True, secret=True):
        return "several"
    return None


def cut_by_the_root(text: str, token: str, found: list[tuple[int, int]]) -> bool:
    """An occurrence of ``token`` in ``text`` overlaps an occurrence of the root."""
    return bool(parts_outside(text, token, found, 0))


def parts_outside(text: str, token: str, found: list[tuple[int, int]], least: int = 3) -> list[str]:
    """The parts (of at least ``least`` characters) outside the root of each occurrence of ``token``
    that an occurrence of the root cuts."""
    parts = []
    i = text.find(token)
    while i >= 0:
        j = i + len(token)
        cuts = sorted((max(a, i), min(b, j)) for a, b in found if a < j and i < b)
        if cuts:
            parts.append("")  # cut: listed even when no part is long enough
            pos = i
            for a, b in cuts:
                parts.append(text[pos:a])
                pos = max(pos, b)
            parts.append(text[pos:j])
        i = text.find(token, i + 1)
    return [part for part in parts if len(part) >= least] if least else parts


class Credentials:
    """Unique credential tokens of one text: unregistered (URL passwords and user names, parameter
    values) and registered secrets (registered for that text only); some registered ones hold one of
    the root's spellings (``spellings``) before or after their own part."""

    def __init__(self, rnd: random.Random, spellings: list[str]) -> None:
        self.rnd = rnd
        self.spellings = spellings
        self.tokens: list[tuple[str, bool]] = []

    def __call__(self) -> str:
        n = len(self.tokens)
        kind = self.rnd.random()
        if kind < 0.6:
            token, secret = f"Kv{n:02d}q", False
        elif kind < 0.9:
            token, secret = f"S{n:02d}k!", True
        else:  # a registered secret that holds the root's spelling
            own = f"S{n:02d}k!"
            spelled = self.rnd.choice(self.spellings)
            token, secret = self.rnd.choice((f"{spelled}/{own}", f"{own};{spelled}", f"{own}{spelled}")), True
        self.tokens.append((token, secret))
        return token


def random_text(rnd: random.Random, spellings: list[str], cred: Credentials) -> str:
    """A text of 1 to 6 segments: the root's spellings with endings, URLs (user information, hosts and
    paths that may be the root's spellings), parameters, credentials, noise; random separators."""
    def spelling() -> str:
        return rnd.choice(spellings)

    def url() -> str:
        scheme = rnd.choice(("rtsp", "http", "file", "rtsps", "Rtsp+x"))
        if scheme == "file" and rnd.random() < 0.6:
            absolute = [s for s in spellings if s.startswith("/")] or ["/x"]
            host = rnd.choice(("", "localhost"))
            tail = rnd.choice(("", "/cam01/x.jpg", f"?token={cred()}", "#f"))
            return f"file://{host}{rnd.choice(absolute)}{tail}"
        user = rnd.choice(("admin", "u", cred(), spelling()))
        info = rnd.choice(("", f"{user}@", f"{user}:{cred()}@", f"{user}:{cred()},{spelling()}@",
                           f"{user}:{spelling()},{cred()}@", f"{user}:{spelling()}@",
                           f"{user}:{cred()},{spelling()},"))  # the last: an '@' of the root may end it
        host = rnd.choice(("10.0.0.5", "cam", "localhost", spelling()))
        path = rnd.choice(("", "/s", f"/s?token={cred()}", f"/s#{cred()}", spelling() if rnd.random() < 0.5 else "/s"))
        if path and not path.startswith(("/", "?", "#")):
            path = "/" + path
        return f"{scheme}://{info}{host}{path}"

    def param() -> str:
        key = rnd.choice(("token=", "password=", "pwd=", "PASS=", "secret="))
        value = rnd.choice((cred(), f"{spelling()}/abc", f"{cred()},{spelling()}", spelling(), f"{spelling()}{rnd.choice(SUFFIXES)}"))
        return rnd.choice(("", "?", "&", " ")) + key + value

    segments = []
    for _ in range(rnd.randint(1, 6)):
        kind = rnd.random()
        if kind < 0.3:
            segments.append(spelling() + rnd.choice(SUFFIXES))
        elif kind < 0.55:
            segments.append(url())
        elif kind < 0.7:
            segments.append(param())
        elif kind < 0.8:
            segments.append(cred())
        else:
            segments.append(rnd.choice(NOISE))
    text = segments[0]
    for s in segments[1:]:
        text += rnd.choice(SEPARATORS) + s
    return text


def fuzz(seed: int, n: int, base: Path) -> dict:
    """Run ``n`` texts of ``seed``; the counts and the failures (texts whose check failed)."""
    rnd = random.Random(seed)
    one, two = base / "one", base / "two"
    one.mkdir(exist_ok=True)
    two.mkdir(exist_ok=True)
    counts = {"texts": 0, "with the root": 0, "without": 0, "left to the URL masking": 0,
              "left for the secret-masked text only": 0, "credentials masked": 0, **{c: 0 for c in RESIDUAL}}
    failures: list[str] = []
    types = (RuntimeError, ValueError, OSError, PermissionError, KeyError)
    cwd = os.getcwd()
    try:
        for i in range(n):
            relative = rnd.random() < 0.4
            root = Path(rnd.choice(RELATIVE_ROOTS if relative else ABSOLUTE_ROOTS))
            moved = relative and rnd.random() < 0.5  # the current folder changed after the worker was built
            os.chdir(one)
            w = worker(root)
            built = str(root.absolute())
            if moved:
                os.chdir(two)
            spellings = spellings_of(root, built, str(root.absolute()))
            cred = Credentials(rnd, sorted(spellings))
            text = random_text(rnd, sorted(spellings), cred)
            exc = types[i % len(types)](text)
            secrets = [t for t, r in cred.tokens if r]
            with registered(*secrets):
                every = set(masking._registered_secrets)  # with any that other tests left registered
                got = w._err(exc)
                want = expected_err(exc, spellings, every)
                plain = safe_exc(exc)
                kept = final(got)
            in_urls: list[tuple[int, int]] = []
            by_secrets: list[tuple[int, int]] = []
            found = occurrences(str(exc), spellings, in_urls, every, by_secrets)
            counts["texts"] += 1
            counts["with the root" if found else "without"] += 1
            counts["left to the URL masking"] += bool(in_urls)
            counts["left for the secret-masked text only"] += bool(by_secrets)
            if got != want:
                failures.append(f"cut: {text!r} -> {got!r}, rules give {want!r}")
                continue
            if not found and got != plain:
                failures.append(f"no root: {text!r} -> {got!r}, safe_exc {plain!r}")
                continue
            shown = str(exc)
            cut = [t for t in secrets if cut_by_the_root(shown, t, found)]
            for token, _ in cred.tokens:
                if token in plain or token not in shown:
                    continue  # safe_exc shows it (not a credential to masking), or not in the text
                counts["credentials masked"] += 1
                if token in kept:
                    label = residual(shown, token, found, secrets, cut)
                    if label is None:
                        failures.append(f"shown: {token!r} in {kept!r} (text {text!r}, root {str(root)!r})")
                    else:
                        counts[label] += 1
                elif token in cut and any(part in kept for part in parts_outside(shown, token, found)):
                    counts["secret and root"] += 1  # cut by the root: its part outside the root shows
    finally:
        os.chdir(cwd)
    counts["failures"] = len(failures)
    return {"counts": counts, "failures": failures}


class FuzzTests(Base):
    def test_rules_v2_on_random_texts(self):  # RED: the fifth round's boundaries differ
        for seed in SEEDS:
            with self.subTest(seed=seed):
                out = fuzz(seed, TEXTS_PER_SEED, self.base)
                counts = out["counts"]
                self.assertEqual(out["failures"][:5], [], counts)
                self.assertEqual(counts["texts"], TEXTS_PER_SEED)
                self.assertGreater(counts["with the root"], TEXTS_PER_SEED // 2, counts)
                self.assertGreater(counts["without"], TEXTS_PER_SEED // 20, counts)
                self.assertGreater(counts["credentials masked"], TEXTS_PER_SEED // 2, counts)
                # 30 to 39 texts here (seventh round: 22 to 28); 6 to 12 of them by the second view only
                self.assertGreater(counts["left to the URL masking"], 10, counts)
                self.assertGreater(counts["left for the secret-masked text only"], 3, counts)


class OracleTests(unittest.TestCase):
    """The oracle's reading of the seventh round's rule on fixed texts (second pass)."""

    def test_an_occurrence_at_the_users_at_is_left_to_the_url_masking(self):  # pin (N2)
        # The user information 'u:pw,' (7 to 12) keeps its '@' (12), where the root '@cam' starts: the
        # bound includes that '@', so the occurrence is left to the URL masking and counted as such.
        text, in_urls = "rtsp://u:pw,@cam/s", []
        self.assertEqual(occurrences(text, {"@cam"}, in_urls), [])
        self.assertEqual(in_urls, [(12, 16)])
        self.assertEqual(expected_err(RuntimeError(text), {"@cam"}), "RuntimeError: rtsp://***@cam/s")

    def test_after_an_occurrence_left_the_search_goes_on_at_the_next_character(self):  # pin (N1)
        # The root 'x@y/x@y' at 10 starts inside the user information 'qa@x' (7 to 11, its '@' at 11)
        # and is left; the search goes on at 11 and takes the overlapping occurrence at 14. Going on
        # at 17 (after the first's end) finds none.
        text, in_urls = "rtsp://qa@x@y/x@y/x@y/x@yba", []
        self.assertEqual(occurrences(text, {"x@y/x@y"}, in_urls), [(14, 21)])
        self.assertEqual(in_urls, [(10, 17)])
        self.assertEqual(expected_err(RuntimeError(text), {"x@y/x@y"}), "RuntimeError: rtsp://***@y/<media>/x@yba")

    def test_the_secrets_are_replaced_as_masking_replaces_them(self):  # pin (eighth round)
        # Three or more characters, longest first, then by text; each from left to right, not
        # overlapping; a mask begins where the characters it replaced began.
        self.assertEqual(masked_with_map("x aaaaaaa", {"aaa", "aa"}), ("x ******a", [0, 1, 2, 2, 2, 5, 5, 5, 8]))
        self.assertEqual(masked_with_map("abcd", {"bcd", "abc"}), ("***d", [0, 0, 0, 3]))
        self.assertEqual(masked_with_map("abcdx", {"abcd", "**x"}), ("****", [0, 0, 0, 0]))

    def test_an_occurrence_in_the_secret_masked_user_information_is_left(self):  # pin (eighth round)
        # The registered secret 'z/q' holds the '/' that ends the plain text's run: masking reads
        # 'admin:hunter2***,media?token=x' as the user information (19 to 49 in the text, its '@' at 49),
        # so the occurrence of 'media' at 36 is left, by the second view only. Without the secret it is cut.
        text, in_urls, by_secrets = "cannot open rtsp://admin:hunter2z/q,media?token=x@cam/s", [], []
        self.assertEqual(user_information(text), [])
        self.assertEqual(masked_user_information(text, {"z/q"}), [(19, 49)])
        self.assertEqual(occurrences(text, {"media"}, in_urls, {"z/q"}, by_secrets), [])
        self.assertEqual((in_urls, by_secrets), ([(36, 41)], [(36, 41)]))
        self.assertEqual(occurrences(text, {"media"}), [(36, 41)])
        with registered("z/q"):
            self.assertEqual(expected_err(RuntimeError(text), {"media"}, {"z/q"}),
                             "RuntimeError: cannot open rtsp://***@cam/s")
        # A secret that holds the last '@' takes the user information away: the plain view still leaves it.
        text, in_urls, by_secrets = "cannot open rtsp://admin:pw,media,x@cam/s", [], []
        self.assertEqual(masked_user_information(text, {"media,x@c"}), [])
        self.assertEqual(occurrences(text, {"media"}, in_urls, {"media,x@c"}, by_secrets), [])
        self.assertEqual((in_urls, by_secrets), ([(28, 33)], []))

    def test_an_occurrence_at_the_at_of_the_secret_masked_user_information_is_left(self):  # pin (round 8, pass 2)
        # The root '@cam' starts at the '@' that masking keeps, in a user information that only the text with
        # the secret replaced has (from 19 to that '@'). The second view's bound includes that '@', as the
        # first view's does: the occurrence is left to the URL masking, and both counts take it ('left to
        # the URL masking', 'left for the secret-masked text only'). Without the secret it is cut. A copy of
        # the oracle that left that '@' out of the second view only ('a <= i < b') passed the fuzz.
        for secret, text in (("z/q", "cannot open rtsp://admin:hunter2z/q,@cam/s"),
                             ("pw/z", "cannot open rtsp://admin:pw/z,@cam/s"),
                             ("a b", "cannot open rtsp://admin:hunter2a b,@cam?token=x")):
            with self.subTest(secret=secret):
                at, in_urls, by_secrets = text.index("@"), [], []
                self.assertEqual(user_information(text), [])
                self.assertEqual(masked_user_information(text, {secret}), [(19, at)])
                self.assertEqual(occurrences(text, {"@cam"}, in_urls, {secret}, by_secrets), [])
                self.assertEqual((in_urls, by_secrets), ([(at, at + 4)], [(at, at + 4)]))
                self.assertEqual(occurrences(text, {"@cam"}), [(at, at + 4)])
                with registered(secret):
                    self.assertEqual(expected_err(RuntimeError(text), {"@cam"}, {secret}), safe_exc(RuntimeError(text)))


if __name__ == "__main__":
    unittest.main()
