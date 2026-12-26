"""Credential masking for URLs, log records and exception text (MUST-01 AC6).

FFmpeg and PyAV put the full input URL, including ``user:password@``, into exception messages
(for example ``Invalid data found when processing input: 'rtsp://user:pw@host/...'``) and into
some log lines. Error texts and URLs therefore go through ``mask_text`` before they are logged, printed
or written to a result or status file. It hides:

* the passwords in the user information of the configured URLs (registered when the configuration is
  read; those of three or more characters), wherever they appear;
* the user information of a URL (``scheme://user:password@``);
* the value of a password-like parameter (``password=``, ``pwd=``, ``token=`` ..., ``_PARAM_RE``) in a
  query, an option dump or a camera path such as ``/user=admin_password=..._channel=1``.

A password in any other form is not recognised.

Passwords may contain ``@`` (FFmpeg splits the user information at the last ``@`` of the
authority). ``mask_text`` therefore replaces the registered secrets first, longest first, and the
user-information pattern runs to the last ``@`` before the path.

The user information is found in one linear pass (``_mask_userinfo``), with exactly the matches
of the pattern ``[A-Za-z][A-Za-z0-9+.-]*://[^/\\s'"]+@`` (leftmost first, the user information to
its last ``@``); the pattern itself backtracked from every start position of a long run of letters
or digits (O(n^2): about 1.5 s for 40,000 characters). ``mask_capped`` gives a prefix of
``mask_text(text)`` of at most ``limit`` characters at a bounded cost for texts of any length (media
results from another process, media lines).
"""

from __future__ import annotations

import ipaddress
import json
import logging
import re
import threading
from urllib.parse import urlsplit, urlunsplit

MASK = "***"

# scheme://user[:password]@host  ->  scheme://***@host. The user information runs to the last '@'
# before the first '/', whitespace or quote, because a password may itself contain '@'. Matched by
# _mask_userinfo in one pass, like re.sub with r"[A-Za-z][A-Za-z0-9+.\-]*://[^/\s'\"]+@".
_SCHEME_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+.-")
_LETTERS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")
_USERINFO_RUN_RE = re.compile(r"[^/\s'\"]*")  # the user information runs up to /, white space or a quote
_SEPARATOR_RE = re.compile(r"[/?#]")  # what ends the address part of a URL
# password=..., pwd=..., token=... in query strings, option dumps and camera paths, with anything before
# the name (admin_password=, userpw=, access_token=) and up to two digits after it (password1=); compass=
# and bypass= stay readable. A mask in the place of a name counts as one: once a camera's password 'pass'
# is registered, another camera's 'password=...' reads '***word=...'. The value runs to '&', ';', white
# space or a quote: in the path form (.../user=admin_password=PW_channel=1_stream=0.sdp) the parameters
# after the password are hidden with it, because '_' may belong to the password.
_PARAM_RE = re.compile(
    r"(?i)(?P<key>(?:passw(?:(?:or)?d)?|passphrase|passcode|pword|pswd|pwd|psw|pw|(?<!com)(?<!by)pass|loginpas"
    r"|secret|token|jwt|auth(?:basic)?|(?:api|access|auth|pass|private|secret|stream)_?key|\*{3}\w*)\d{0,2}=)"
    r"(?P<val>[^&\s'\";]+)")

_registered_secrets: set[str] = set()
_secrets_longest_first: tuple[str, ...] = ()
_secrets_lock = threading.Lock()


def register_secret(secret: str | None) -> None:
    """Remember a secret so that it is masked even where it appears outside a URL."""
    global _secrets_longest_first
    if secret and len(secret) >= 3:
        with _secrets_lock:
            if secret not in _registered_secrets:
                _registered_secrets.add(secret)
                # A tuple snapshot: readers never iterate the set while another thread adds to it.
                _secrets_longest_first = tuple(sorted(_registered_secrets, key=lambda s: (-len(s), s)))


def host_is_address(text: str) -> bool:
    """Whether the host in ``[user[:password]@]host[:port][/path]`` is an IP address or localhost. Four numbers
    of up to three digits count as an address even where it is mistyped (192.168.1.500, 192.168.010.5)."""
    host = _SEPARATOR_RE.split(text, maxsplit=1)[0].rpartition("@")[2]
    host = host[1:].partition("]")[0] if host.startswith("[") else host.partition(":")[0]
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return host.lower() == "localhost" or re.fullmatch(r"(?:\d{1,3}\.){3}\d{1,3}", host) is not None
    return True


def _blank_values(url: str) -> str:
    """The same text, as long as before, with blanks for the values of password-like parameters."""
    return _PARAM_RE.sub(lambda m: m["key"] + " " * len(m["val"]), url)


def cut_credential(url: str) -> tuple[int, int, bool] | None:
    """The user name and password of a URL in which a raw '/', '?' or '#' cuts them, as (start, end, certain):
    ``url[start:end]``, from the login through the real address, is to be hidden. None for other URLs.

    Such a character ends the address part early: ``rtsp://admin:12/ab@cam/s`` reads as the host 'admin'
    with port 12, ``rtsp://admin:p@ss/ab@cam/s`` as the host 'ss', and what follows as a path. The sign of it
    is an '@' after the address part. A path or a query may hold an '@' too, so the URL is left alone when

    * the host read is an IP address or localhost;
    * nothing before that '@' looks like a password (no ':' outside the value of a password-like parameter, no '@'
      in the address part) and neither an IP address nor localhost follows it;
    * the '@' lies in the value of a password-like parameter, which ``mask_text`` hides, and neither an IP
      address nor localhost follows it.

    Otherwise the text up to the last '@' is taken for the credential, although a valid URL such as
    ``rtsp://cam1:554/stream@1`` looks the same: a hidden host name costs less than a visible password.
    So it is, whatever the host, where an '@' stands in the value of a password-like parameter before any '/' after
    a '://': in ``http://cam1?token=P@SS`` the pattern for the user information would end at that '@' and leave 'SS'.

    The hidden text is registered too. It ends at the first '/', '?' or '#' after the last '@' of the URL, outside
    the value of a password-like parameter. Ended at the '@', it would leave the end of a password in clear:

    * of the value in ``http://cam1:80/v?user=ann@corp&password=x@y``;
    * of 'x@y' in ``http://cam1:80/v?user=ann&p=x@y``, where only another camera's login tells that it is a password;
    * of another camera of the same server, ``rtsp://cam1:554/stream2?pass=x@y``: ``cam1:554/stream``, registered for
      ``rtsp://cam1:554/stream@1``, takes the '/' with it, and the user information then runs to the '@'.

    ``certain`` tells that something before the '@' looks like a password and that an IP address or localhost
    follows it, the last '@' outside such a value. Of a URL inside another one both are examined, and the hidden
    text begins at the outermost such login: ``rtsp://admin:12/ab@relay/rtsp://op:12/cd@cam/s``."""
    if url.lower().startswith("file://"):
        return None
    bare = _blank_values(url)
    last, stop, found, certain = url.rfind("@"), len(url), None, False
    while True:
        at = url.rfind("@", 0, stop)
        if not host_is_address(url[at + 1:stop]):
            at = bare.rfind("@", 0, stop)
        start = url.rfind("://", 0, max(at, 0)) + 3
        if start < 3:
            break
        address = _SEPARATOR_RE.split(url[start:stop], maxsplit=1)[0]
        login, to_address = ":" in bare[start:at] or "@" in address, host_is_address(url[at + 1:stop])
        if at >= start + len(address) and not host_is_address(address) and (login or to_address):
            found, certain = start, certain or login and to_address and bare[at] == "@"
        stop = start - 3  # the URL around this one
    for m in re.finditer(r"(?<=://)[^/]+", url[:found]):
        # not where the URL is itself such a value: that is hidden to its end
        if url.count("@", *m.span()) > bare.count("@", *m.span()) and bare[m.start() - 1] == "/":
            found = m.start()
            break
    if found is None:
        return None
    end = last + 1 + len(_SEPARATOR_RE.split(bare[last + 1:], maxsplit=1)[0])
    return found, end, certain


def register_url_secrets(url: str) -> None:
    """Register the passwords of the logins in a URL. Also of a URL inside a relay's one or with a mistyped scheme
    (``rtsp:/user:password@...``), if no '=' or '%3D' stands in such a login. Where a raw separator may cut a login,
    the login and the address behind it are registered too; after a '://' also the whole login, where white space or
    a quote, at which the pattern stops, stands in it. Each also as ``repr`` and JSON write it: PyAV quotes the URL
    as ``repr`` does in its error texts, with a backslash before a backslash and, if the URL holds both kinds of
    quotes, before a "'"."""
    secrets = [url[cut[0]:cut[1]]] if (cut := cut_credential(url)) else []
    own = url.find("://") + 3
    for m in re.finditer(r"(?<=[:/]/)[^/?#]+", url):  # not with urlsplit, which refuses a raw '[' in a password
        run = m[0]
        if m.start() != own:  # elsewhere a '=' belongs to a parameter, and an '@' behind it to the value:
            # http://nvr/get?url=http://192.0.2.10:8080&user=admin&p=x@y, http://cam1/v?t=10:/20:30&password=x@y
            run = re.split("=|%3[Dd]", run, maxsplit=1)[0]
        login = run.rpartition("@")[0]
        secrets.append(login.partition(":")[2])
        if url.startswith("://", m.start() - 3) and re.search(r"[\s'\"]", login):
            secrets.append(login)
    for secret in filter(None, secrets):
        for form in (secret, repr(secret)[1:-1], repr(secret + '"')[1:-2], json.dumps(secret)[1:-1],
                     json.dumps(secret, ensure_ascii=False)[1:-1]):
            register_secret(form)


def mask_text(text: str) -> str:
    if not text:
        return text
    # Registered secrets first and longest first: a pattern pass that cut a password at an inner
    # '@' would leave a remainder that no longer contains the full registered secret.
    return _mask_patterns(_mask_secrets(text, _secrets_longest_first))


def _mask_secrets(text: str, secrets: tuple[str, ...]) -> str:
    """The first stage of ``mask_text``: each of ``secrets`` (longest first) replaced by the mask."""
    for secret in secrets:
        if secret in text:
            text = text.replace(secret, MASK)
    return text


def _mask_secrets_mapped(text: str, secrets: tuple[str, ...]) -> tuple[str, list[int]]:
    """``_mask_secrets`` with a map back to ``text``: the same replacements (each of ``secrets`` in the
    given order, if it occurs, at every occurrence from left to right that does not overlap an earlier
    one, as ``str.replace``) and, for every character of the result, the index in ``text`` where it
    begins: a kept character's own index; each of the three characters of a mask the index where the
    occurrence it replaced begins (an occurrence that starts with an earlier mask begins where that
    mask's occurrence began). One more entry, ``len(text)``, ends the map, so it is non-decreasing and
    has ``len(result) + 1`` entries. The secrets are not empty (the registry keeps secrets of three or
    more characters); ``str.split`` finds the same occurrences as ``str.replace``."""
    starts = list(range(len(text) + 1))
    for secret in secrets:
        if secret not in text:
            continue
        parts = text.split(secret)
        mapped: list[int] = []
        pos = 0  # where the current part begins in the text before this secret
        for part in parts[:-1]:
            end = pos + len(part)
            mapped += starts[pos:end]
            mapped += [starts[end]] * len(MASK)
            pos = end + len(secret)
        mapped += starts[pos:]
        text, starts = MASK.join(parts), mapped
    return text, starts


def _mask_patterns(text: str) -> str:
    """The second stage of ``mask_text``: URL user information, then ``password=``-style values."""
    return _PARAM_RE.sub(lambda m: f"{m.group('key')}{MASK}", _mask_userinfo(text))


def _mask_userinfo(text: str) -> str:
    """``scheme://user[:password]@`` -> ``scheme://***@`` in one linear pass, with the matches (and
    their order) of ``re.sub`` with the pattern in the comment above: per ``://``, the scheme is the
    run of scheme characters before it, from its first letter on and not reaching back into an
    earlier match; the user information runs from the ``://`` to its last ``@`` before ``/``, white
    space or a quote and holds at least one character. A ``://`` without such an ``@`` is left alone."""
    k = text.find("://")
    if k < 0:
        return text
    out: list[str] = []
    pos = 0  # end of the previous match: no match starts before it
    while k >= 0:
        s = k
        while s > pos and text[s - 1] in _SCHEME_CHARS:
            s -= 1
        while s < k and text[s] not in _LETTERS:
            s += 1
        if s < k:
            run_end = _USERINFO_RUN_RE.match(text, k + 3).end()
            at = text.rfind("@", k + 4, run_end)
            if at >= 0:
                out += (text[pos:k + 3], MASK, "@")
                pos = at + 1
                k = text.find("://", pos)
                continue
        k = text.find("://", k + 1)
    if not out:
        return text
    out.append(text[pos:])
    return "".join(out)


def userinfo_spans(text: str) -> list[tuple[int, int]]:
    """The URL user information that ``_mask_userinfo`` masks in ``text``, as (start, at) pairs in
    order (disjoint): ``text[start:at]`` is exactly what it replaces with the mask (from the first
    character after ``://``, at least one character) and ``text[at]`` is the '@' it keeps. Found with
    the same single linear pass and the same rules: per ``://``, the scheme from its first letter on
    and not reaching back into an earlier match; the run up to ``/``, white space or a quote; its last
    '@'. The spans are found in ``text`` as given: registered secrets are not replaced first, as
    ``mask_text`` does, so where a registered secret changes a scheme, a ``://``, or what ends a run
    or its last '@', ``mask_text`` masks other user information than these spans."""
    spans: list[tuple[int, int]] = []
    k = text.find("://")
    pos = 0  # end of the previous match: no match starts before it
    while k >= 0:
        s = k
        while s > pos and text[s - 1] in _SCHEME_CHARS:
            s -= 1
        while s < k and text[s] not in _LETTERS:
            s += 1
        if s < k:
            run_end = _USERINFO_RUN_RE.match(text, k + 3).end()
            at = text.rfind("@", k + 4, run_end)
            if at >= 0:
                spans.append((k + 3, at))
                pos = at + 1
                k = text.find("://", pos)
                continue
        k = text.find("://", k + 1)
    return spans


def masked_userinfo_spans(text: str) -> list[tuple[int, int]]:
    """The URL user information that ``mask_text`` masks, as (start, at) pairs in ``text``'s coordinates,
    in order and disjoint. ``mask_text`` replaces the registered secrets first and finds the user
    information in that text; here the same snapshot of the registered secrets (one read) is replaced
    with a map back to ``text`` (``_mask_secrets_mapped``), ``userinfo_spans`` runs on the result, and
    each span is mapped back: ``start`` is where the result's first character after '://' begins in
    ``text`` (for a mask: where the occurrence it replaced begins), ``at`` the index in ``text`` of the
    '@' that masking keeps (always an '@' of ``text``: a mask holds none).

    ``userinfo_spans(text)`` finds the user information in ``text`` as given. The two differ only where
    a registered secret occurs in ``text``: one that holds '/', white space or a quote can make a user
    information longer (or make one where the text as given has none), one that holds '@' shorter, and
    one that holds ':' or a scheme's characters can take a URL away. When no registered secret occurs in
    ``text``, this is ``userinfo_spans(text)``, without a map."""
    secrets = _secrets_longest_first  # one read: the snapshot that mask_text uses
    if not any(secret in text for secret in secrets):
        return userinfo_spans(text)
    masked, starts = _mask_secrets_mapped(text, secrets)
    return [(starts[start], starts[at]) for start, at in userinfo_spans(masked)]


# mask_capped: characters masked beyond the kept ones (where the first cut lies); what ends a URL's
# user information (_USERINFO_RUN_RE); moves of the cut before the text is dropped.
CUT_GUARD = 256
_AUTH_END_RE = re.compile(r"[/\s'\"]")
_CUT_MOVES = 64


def mask_capped(text: str, limit: int = 1000) -> str:
    """A prefix of ``mask_text(text)`` of at most ``limit`` characters, at a bounded cost for texts
    of any length (moved here from ``media.remote``, which applies it to text from an ingest worker;
    the incident layer applies it to the error and reason texts of media lines, so both layouts
    write the same lines). What masking the whole text hides, the result never shows.

    A text of at most ``limit + 256`` characters gives ``mask_text(text)[:limit]``. A longer one is
    cut before it is masked, first after ``limit + 256`` characters, and the cut is moved left
    until masking the part before it gives the start of ``mask_text(text)``:

    1. on the text: to the start of the leftmost occurrence of a registered secret, of any length,
       that runs across the cut. While a secret is registered that starts or ends with ``*`` or
       holds the mask ``***`` (such a secret may match across a mask), the cut keeps a distance
       of the secrets' total length plus the longest one from every occurrence of any secret;
    2. then on that part with its secrets masked (``mask_text``'s first stage): before the last
       ``://`` whose user information may run past the cut (it has not ended at ``/``, white
       space or a quote before the cut, and an ``@`` follows the cut before it ends, or it does
       not end within that part). A ``password=`` value cut in two is masked either way.

    The URL and ``password=`` patterns then run on what is left of that part, cut to ``limit``.
    At most ``limit + 256`` characters are masked (the search for registered secrets around the
    cut also reads characters beyond it). The text is dropped ("") after 64 moves, or when step 1
    moves the cut to the start of the text (with such a ``*`` secret registered, one move can).
    So a text that masking leaves as it is (one masked already) comes out as a prefix of itself."""
    if len(text) <= limit + CUT_GUARD:
        return mask_text(text)[:limit]
    secrets = _secrets_longest_first
    reach = 0
    if any(s[0] == "*" or s[-1] == "*" or MASK in s for s in secrets):
        reach = sum(map(len, secrets)) + max(map(len, secrets))
    cut, moves = limit + CUT_GUARD, 0
    while True:  # 1.
        start = _secret_near(text, cut, secrets, reach)
        if start is None:
            break
        if moves >= _CUT_MOVES:
            return ""
        moves += 1
        cut = max(0, start - reach)
        if cut == 0:
            return ""
    head = _mask_secrets(text[:cut], secrets)
    h = len(head)
    while True:  # 2.
        j = head.rfind("://", 0, h)
        if j < 0:
            break
        m = _AUTH_END_RE.search(head, j + 3)
        if m is not None and (m.start() <= h or "@" not in head[h:m.start()]):
            break
        if moves >= _CUT_MOVES:
            return ""
        moves += 1
        h = j
    return _mask_patterns(head[:h])[:limit]


def _secret_near(text: str, cut: int, secrets: tuple[str, ...], reach: int) -> int | None:
    """Start of the leftmost occurrence of one of ``secrets`` in ``text`` that runs across ``cut``
    (``reach`` 0) or overlaps the ``reach`` characters on either side of it; None when there is none."""
    first = None
    for s in secrets:
        n = len(s)
        i = text.find(s, max(0, cut - reach - n + 1), cut + reach + n - 1)
        if i >= 0 and (first is None or i < first):
            first = i
    return first


def mask_url(url: str) -> str:
    """Return the URL without credentials, suitable for logs and status output."""
    if cut := cut_credential(url):
        return mask_text(f"{url[:cut[0]]}{MASK}{url[cut[1]:]}")
    try:
        parts = urlsplit(url)
        has_userinfo = parts.username is not None or parts.password is not None
        hostname = parts.hostname or ""
    except ValueError:
        return mask_text(url)
    if not has_userinfo:
        return mask_text(url)
    try:
        port = parts.port
    except ValueError:  # malformed port (e.g. ':99999' or ':abc'): keep the host, drop the port
        port = None
    host = f"{hostname}:{port}" if port else hostname
    return mask_text(urlunsplit((parts.scheme, f"{MASK}@{host}", parts.path, parts.query, parts.fragment)))


def safe_exc(exc: BaseException) -> str:
    """Exception type and message with credentials removed."""
    return f"{type(exc).__name__}: {mask_text(str(exc))}"


class MaskingFilter(logging.Filter):
    """Logging filter that masks credentials in the formatted message and exception text.

    Attach it to handlers (not loggers) so it also covers records propagated from child loggers
    such as PyAV's ``libav.*`` loggers.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:  # pragma: no cover - malformed record; leave it alone
            return True
        record.msg = mask_text(message)
        record.args = ()
        if record.exc_info and record.exc_info[1] is not None:
            # Render the traceback now and mask it; the formatter reuses exc_text.
            formatter = logging.Formatter()
            record.exc_text = mask_text(formatter.formatException(record.exc_info))
            record.exc_info = None
        if record.exc_text:
            record.exc_text = mask_text(record.exc_text)
        return True
