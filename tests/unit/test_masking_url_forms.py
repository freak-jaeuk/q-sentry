"""Camera passwords outside a plain ``user:password@`` (MUST-01 AC6; analysis R-S3).

What these tests hold, each with examples that failed before (RED; all but the last showed a password):

* Some cameras take the login as parameters of the path or the query, for example
  ``rtsp://HOST:554/user=admin_password=PW_channel=1_stream=0.sdp?real_stream``. ``password=`` was masked
  only after a character that is neither a letter, a digit nor '_', and names such as ``pw=`` and
  ``access_token=`` were not known at all.
* Registered passwords are masked first. A camera whose password is 'pass' or 'password' took the name
  ``password=`` out of another camera's URL, whose password then stayed in clear.
* A raw '/', '?' or '#' in a user name or password ends the address part of the URL early. Where what comes
  before it still reads as an address (``rtsp://admin:1234/pw@192.0.2.10/s``: host 'admin', port 1234), the
  configuration was accepted and the rest of the password stayed in clear.
* ``rtsp:/user:pw@cam1/s``, ``rtsp;//user:pw@cam1/s`` and ``user:pw@cam1/s`` were taken for file names and
  shown whole.
* Another key typed for the ':' or the '@' of a login (``rtsp://admin/pw@192.0.2.10/s``,
  ``http://admin:pw2192.0.2.10/s``) left a URL that was accepted and shown whole.
* A usage error of the command line quotes a URL typed in the wrong place.
* PyAV quotes the URL in its error texts as ``repr`` does: with a backslash before a backslash or a quote.
* Whether a stream is live was read from the masked URL, whose scheme a password 'rtsp' masks too.
"""

import io
import json
import logging
import re
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import av

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.cli import main as cli_main
from qsentry.common import masking
from qsentry.common.clock import LiveClock
from qsentry.common.config import ConfigError, parse_config
from qsentry.common.masking import (MaskingFilter, cut_credential, mask_capped, mask_text, mask_url,
                                    register_url_secrets, safe_exc)
from qsentry.ingest import source
from qsentry.ingest.source import Segment, SourceError, iter_packets, open_segment

PW = "Kv77zQ"
PATH_FORM = f"rtsp://192.0.2.10:554/user=admin_password={PW}_channel=1_stream=0.sdp?real_stream"
CONFIG_LOG = "qsentry.common.config"

# In the forms below '<...>' marks what is hidden: the URL is the form without the marks, and '<...>' shows as '***'.
# A raw separator in the login, an IP address or localhost after the last '@': refused by the configuration.
MISTYPED = ("rtsp://<admin:1234/{pw}>@192.0.2.10/s", "rtsp://<admin:/{pw}>@192.0.2.10/s",
            "rtsp://<admin:1234?{pw}>@192.0.2.10/s", "rtsp://<admin:1234#{pw}>@192.0.2.10/s",
            "rtsp://<admin:12{pw}/34>@localhost:8554/s", "RTSP://<admin:1234/a@{pw}>@192.0.2.10/s",
            "rtsp://<admin:1234@{pw}/a>@192.0.2.10/s", "rtsp://<admin:P@ss/{pw}>@192.0.2.10:554/s",
            "rtsp://<admin:1234/a@b/{pw}>@192.0.2.10/s", "rtsp://<admin:12[34/{pw}>@192.0.2.10/s",
            "rtsp://<admin:1234/{pw}>@[2001:db8::1]:554/s", "rtsp://<corp/ann:{pw}>@192.0.2.10/s",
            "rtsp://<corp.example/ann:{pw}>@192.0.2.10/s", "rtsp://<ann.lee:1234/{pw}>@192.0.2.10/s",
            "rtsp://<ann@corp.example:1234/{pw}>@192.0.2.10/s", "rtsp://</admin:{pw}>@192.0.2.10/s",
            "rtsp://<{pw}@ss/word>@192.0.2.10/s",
            "http://<admin:1234/{pw}>@192.0.2.10/video", "rtsp://<admin:1234/{pw}>@192.0.2.10/s?password=<x@y>",
            "rtsp://192.0.2.1:8554/rtsp://<admin:12/{pw}>@192.0.2.10/s")
# The same with a name after the '@', and valid URLs that look the same: accepted with a warning.
UNCLEAR = ("rtsp://<admin:1234/{pw}>@cam1/s", "rtsp://<admin:P@ss/{pw}>@cam.example.com:554/s",
           "rtsp://<corp/ann:{pw}>@cam1/s", "rtsp://<cam1:554/stream>@1", "rtsp://<cam.example.com:554/x>@y",
           "rtsp://<nvr-01:8554/live?mail=a>@b", "rtsp://<cam.example.com/live?from=10:20&who=a>@b",
           "rtsp://<op:{pw}@cam.example.com/x>@y", "http://<cam1:80/mjpg>@1",
           "http://<cam1:80/video.cgi?pwd={pw}&mail=a>@b", "rtsp://<admin:1234#{pw}>@cam1/s",
           # an address follows the '@', but no ':' stands before it (a '/' typed for the ':')
           "rtsp://<admin/{pw}>@192.0.2.10/s", "rtsp://</{pw}>@192.0.2.10/s",
           "http://<relay/get?auth={pw}>@192.0.2.10/s",
           # an address follows the '@', but what stands before it reads as a parameter's value
           "http://<relay:8080/get?auth=op:{pw}>@192.0.2.10/s", "rtsp://<admin:12/{pw}&pass=x>@192.0.2.10/s",
           "rtsp://<admin:12/{pw}pw=>@192.0.2.10/s", "rtsp://<admin:12?{pw}token=a@b>@localhost/s")
# No sign of a raw separator: accepted as they are.
PLAIN = ("rtsp://192.0.2.10:554/stream@1", "rtsp://[2001:db8::1]:554/x@y", "rtsp://192.0.2.10/live?from=10:20&who=a@b",
         "rtsp://LOCALHOST:8554/x@y", "rtsp://cam1/x@y", "rtsp://cam.example.com/x@y",
         "rtsp://<op:{pw}>@192.0.2.10:554/x@y", "rtsp://<op:P@{pw}>@cam1/x", "http://<op:a[{pw}>@192.0.2.10/video",
         "rtsp://cam1/live#main", "rtsp://relay:8554/live?jwt=<{pw}>",
         "rtsp://cam.example.com:554/live?user=admin&password=<P@{pw}>",
         "rtsp://cam1:554/user=admin_password=<P@{pw}_channel=1_stream=0.sdp?real_stream>",
         "http://cam1:80/video.cgi?user=admin&pwd=<P@{pw}>&res=1", "rtsp://relay:8554/rtsp://<admin:{pw}>@192.0.2.10/s",
         "http://relay:8080/get?auth=<rtsp://op:{pw}@192.0.2.10/s>", "rtsp://cam1/live?pwd=<a:{pw}>&who=x@y")


def read(form: str) -> tuple[str, str]:
    """The URL of a form and what may be shown of it."""
    form = form.format(pw=PW)
    return form.replace("<", "").replace(">", ""), re.sub("<.*?>", "***", form)


def channel(url: str):
    return parse_config({"channels": [{"id": "c", "url": url}]}).channels[0]


def command(*args: str) -> tuple[int, str]:
    """The exit code of a command line and all that it prints."""
    out = io.StringIO()
    with redirect_stdout(out), redirect_stderr(out):
        try:
            code = cli_main(list(args))
        except SystemExit as exc:  # a usage error
            code = exc.code
    return code, out.getvalue()


def error_text(url: str) -> str:
    return f"Immediate exit requested: '{url}'"


class Base(unittest.TestCase):
    def setUp(self):
        self.forget()

    def forget(self):
        """No registered secret: one of another test or example would hide a gap of the patterns."""
        for name, value in (("_registered_secrets", set()), ("_secrets_longest_first", ())):
            p = mock.patch.object(masking, name, value)
            p.start()
            self.addCleanup(p.stop)


class ParameterNameTests(Base):
    def test_path_form(self):  # RED
        shown = "rtsp://192.0.2.10:554/user=admin_password=***"
        self.assertEqual(mask_url(PATH_FORM), shown)
        self.assertEqual(mask_text(error_text(PATH_FORM)), error_text(shown))
        self.assertEqual(mask_capped(error_text(PATH_FORM) + " " * 3000)[:len(error_text(shown))], error_text(shown))

    def test_names(self):  # RED: only the last eight were known, and only after a separator other than '_'
        for name in ("pw", "psw", "pswd", "pword", "passw", "passphrase", "passcode", "passkey", "loginpas", "auth",
                     "authbasic", "access_token", "api_key", "apikey", "secret_key", "authkey", "streamkey", "jwt",
                     "access_key", "private_key",
                     "userpassword", "userPwd", "client_secret", "user_pass", "userpass", "loginpass", "adminpass",
                     "userpw", "userpsw", "password1", "pass2", "pw01",
                     "password", "passwd", "pwd", "pass", "secret", "token", "PASSWORD", "Token"):
            for sep in ("?", "&", "/", "_", ";", " ", ""):
                with self.subTest(name=name, sep=sep):
                    self.assertEqual(mask_text(f"rtsp://192.0.2.10/live{sep}{name}={PW}&x=1"),
                                     f"rtsp://192.0.2.10/live{sep}{name}=***&x=1")

    def test_ordinary_words_stay_readable(self):  # pin
        for text in ("compass=12", "bypass=1", "passed=4", "passes=2", "n_drop=3 state=ok", "rtsp_transport=tcp",
                     "author=ann", "monkey=3", "keyframes=2", "tokens=5", "secrets: 2", "password=",
                     "user=admin&password=&channel=1", "the password is wrong", "*** x=1", "****", "***"):
            with self.subTest(text=text):
                self.assertEqual(mask_text(text), text)

    def test_a_name_cut_by_the_password_of_another_camera(self):  # RED
        query = f"rtsp://192.0.2.10/live?user=admin&password={PW}&channel=1"
        for other, in_path, in_query in (("pass", "user=admin_***word=***", "user=admin&***word=***"),
                                         ("password", "user=admin_***=***", "user=admin&***=***"),
                                         ("word", "user=admin_pass***=***", "user=admin&pass***=***"),
                                         ("ssw", "user=admin_pa***ord=***", "user=admin&pa***ord=***"),
                                         ("admin_pass", "user=***word=***", "user=admin&password=***")):
            self.forget()
            register_url_secrets(f"rtsp://root:{other}@192.0.2.5/s")
            with self.subTest(other=other):
                self.assertEqual(mask_url(PATH_FORM), f"rtsp://192.0.2.10:554/{in_path}")
                self.assertEqual(mask_text(error_text(query)),
                                 error_text(f"rtsp://192.0.2.10/live?{in_query}&channel=1"))

    def test_log_records(self):  # RED
        records = []

        class ListHandler(logging.Handler):
            def emit(self, record):
                records.append(self.format(record))

        logger = logging.getLogger("test-masking-url-forms")
        logger.propagate = False
        handler = ListHandler()
        handler.addFilter(MaskingFilter())
        logger.addHandler(handler)
        self.addCleanup(logger.removeHandler, handler)
        logger.error("open failed: %s", PATH_FORM)
        self.assertEqual(records, ["open failed: rtsp://192.0.2.10:554/user=admin_password=***"])

    def test_linear_time(self):
        for unit in ("password", "pass", "_pass", "a", "api_", "pwd=", "x_password=y&", "*", "***a", "key"):
            text = unit * (400_000 // len(unit))
            with self.subTest(unit=unit):
                t = time.process_time()
                mask_text(text)
                mask_url(f"rtsp://admin:1/{text}@192.0.2.10/s")
                self.assertLess(time.process_time() - t, 4.0)
        t = time.process_time()
        mask_text("***" + "a1_" * 130_000)
        self.assertLess(time.process_time() - t, 2.0)


class CutCredentialTests(Base):
    def test_where_the_credential_lies(self):
        for forms, certain in ((MISTYPED, True), (UNCLEAR, False)):
            for form in forms:
                marked = form.format(pw=PW)
                with self.subTest(form=form):
                    self.assertEqual(cut_credential(read(form)[0]), (marked.index("<"), marked.index(">") - 1, certain))
        for url in [read(form)[0] for form in PLAIN] + ["file:///srv/a:b@192.0.2.10/clip.mp4", "admin:1234/pw@cam", "",
                                                        "@", "://", "rtsp://", "rtsp://@", "udp://@239.0.0.1:5004",
                                                        "FILE:///srv/a:b@192.0.2.10/clip.mp4"]:
            with self.subTest(url=url):
                self.assertIsNone(cut_credential(url))

    def test_shown_without_the_credential(self):  # RED: mask_url, and any text once the URL is registered
        for form in MISTYPED + UNCLEAR + PLAIN:
            url, shown = read(form)
            self.forget()
            with self.subTest(form=form):
                self.assertEqual(mask_url(url), shown)
                register_url_secrets(url)
                self.assertEqual(mask_text(error_text(url)), error_text(shown))
        for url in (f"rtsp://op:{PW}@192.0.2.10/s", f"rtsp://op:{PW}@cam.example.com/x@y"):  # pin: the password alone
            self.forget()
            register_url_secrets(url)
            with self.subTest(url=url):
                self.assertEqual(mask_text(f"login with {PW} failed"), "login with *** failed")

    def test_the_configuration_refuses_a_certain_mistake(self):  # RED
        for form in MISTYPED:
            with self.subTest(form=form):
                with self.assertRaises(ConfigError) as ctx:
                    channel(read(form)[0])
                self.assertRegex(str(ctx.exception), r"^channels\[0\]\.url: the user name or password holds .*%2F")
                for piece in (PW, "1234", "admin", "192.0.2.10"):
                    self.assertNotIn(piece, str(ctx.exception))
        # a name after the '@', but what stands for the port is no number: a mistake as well
        for url in (f"rtsp://ann.lee:ab/{PW}@cam1/s", f"rtsp://admin:P@ss:ab/{PW}@cam.example.com/s",
                    f"rtsp://op:pwd=ab/cd&{PW}@cam1/s", f"rtsp://op:pwd=ab/{PW}@192.0.2.10/s"):
            with self.subTest(url=url), self.assertRaisesRegex(ConfigError, "holds a raw"):
                channel(url)
        for url in ("rtsp://cam1:ab/s", "rtsp://op:pw1234@cam1:99999/s", f"RTSPS://admin:{PW}2192.0.2.10/s",  # pin
                    f"http://admin:{PW}2192.0.2.10/video", f"https://admin:{PW}192.0.2.10/video",  # RED: no '@'
                    "rtsp://admin:4321#192.0.2.10/s", "http://admin:4321#192.0.2.10/video"):  # RED: '#' for '@'
            with self.subTest(url=url), self.assertRaisesRegex(ConfigError, r"^channels\[0\]\.url: invalid port$"):
                channel(url)

    def test_the_configuration_accepts_an_unclear_url_with_a_warning(self):  # RED
        for form in UNCLEAR:
            url, shown = read(form)
            self.forget()
            with self.subTest(form=form):
                with self.assertLogs(CONFIG_LOG, "WARNING") as logs:
                    ch = channel(url)
                self.assertEqual((ch.url, ch.safe_url), (url, shown))
                self.assertEqual(len(logs.output), 1)
                self.assertRegex(logs.output[0], r"channels\[0\]\.url: an '@' follows the address, .*%2F")
                for piece in (PW, "1234", "cam1", "cam.example", "nvr"):
                    self.assertNotIn(piece, logs.output[0])

    def test_the_configuration_accepts_a_plain_url(self):  # pin (RED for the path form)
        written = tuple(f"rtsp://<admin:{typed}>@192.0.2.10/s" for typed in (
            "12%2F{pw}", "P%40ss%2F{pw}", "P@ss{pw}", "a\\{pw}", "a;{pw}", "a {pw}"))
        for form in PLAIN + written:
            url, shown = read(form)
            self.forget()
            with self.subTest(form=form), self.assertNoLogs(CONFIG_LOG, "WARNING"):
                ch = channel(url)
                self.assertEqual((ch.url, ch.safe_url), (url, shown))

    def test_a_piece_of_an_address_is_no_secret(self):  # what one camera's URL registers hides nothing of another's
        for first in ("rtsp://cam.example.com:554/@y", "http://cam1:80/@live", "rtsp://cam1:554/ch1@x",
                      f"rtsp://cam.example.com:554/live?user=admin&password=@{PW}"):
            self.forget()
            register_url_secrets(first)
            with self.subTest(first=first):
                self.assertEqual(mask_text("rtsp://192.0.2.80:554/ch10 and rtsp://192.0.2.80/s"),
                                 "rtsp://192.0.2.80:554/ch10 and rtsp://192.0.2.80/s")
                self.assertEqual(mask_url("rtsp://192.0.2.7:554/live?user=admin&password=Zx81wP"),
                                 "rtsp://192.0.2.7:554/live?user=admin&password=***")


class MissingSchemeTests(Base):
    def test_a_camera_url_taken_for_a_file_name_is_refused(self):  # RED
        for form in ("rtsp:/admin:{pw}@192.0.2.10/s", "rtsp:admin:{pw}@cam1/s", "RTSPS:/admin:{pw}@cam1/s",
                     "RTSP//admin:{pw}@cam1/s", "HTTP;/192.0.2.10/video?pw={pw}",
                     "rtsp//admin:{pw}@cam1/s", " rtsp:/admin:{pw}@cam1/s", "rtsp:/192.0.2.10/user=a_password={pw}",
                     "admin:{pw}@192.0.2.10/s", "admin:12/{pw}@192.0.2.10:554/s", "admin:{pw}@localhost/s",
                     "admin:a@{pw}@[2001:db8::1]/s", "http:/admin:{pw}@192.0.2.10/video", "rtsp;//admin:{pw}@cam1/s",
                     "rtsps ;//admin:{pw}@cam1/s", "https//admin:{pw}@cam1/s", "http;//cam1/video?pwd={pw}",
                     "rtsp ://admin:{pw}@cam1/s", " rtsp://admin:{pw}@cam1/s", "://admin:{pw}@cam1/s",
                     "admin:{pw}@cam1/s", "admin:12/{pw}@cam1:554/s", "//admin:{pw}@cam1/s", "admin:{pw}@cam1",
                     "/admin:{pw}@cam1/s", 'rtsp"//admin:{pw}@cam1/s', "rtsp.//admin:{pw}@cam1/s", "rts/://admin:{pw}@cam1/s",
                     "http//cam1/video?pwd={pw}", "rtsp/:/admin:{pw}@cam1/s",
                     "admin:{pw}@" + "n" * 300):
            with self.subTest(form=form):
                with self.assertRaises(ConfigError) as ctx:
                    channel(form.format(pw=PW))
                self.assertEqual(str(ctx.exception),
                                 "channels[0].url: a camera URL starts with rtsp://, rtsps:// or http://")

    def test_file_names_are_accepted(self):  # pin
        for name, path in (("/srv/a:b@c/clip.mp4", "/srv/a:b@c/clip.mp4"), ("./a:b@c.mp4", "/etc/a:b@c.mp4"),
                           ("/srv/12:30/cam@192.0.2.10/clip.mp4", "/srv/12:30/cam@192.0.2.10/clip.mp4"),
                           ("clips/12:30@192.0.2.10/x.mp4", "/etc/clips/12:30@192.0.2.10/x.mp4"),
                           ("cam@192.0.2.10.mp4", "/etc/cam@192.0.2.10.mp4"), ("rtsp.mp4", "/etc/rtsp.mp4"),
                           ("rtsp/x.mp4", "/etc/rtsp/x.mp4"), ("http2:x.mp4", "/etc/http2:x.mp4"),
                           ("file:///srv/a:b@192.0.2.10/clip.mp4", "/srv/a:b@192.0.2.10/clip.mp4")):
            with self.subTest(name=name), self.assertNoLogs(CONFIG_LOG, "WARNING"):
                ch = parse_config({"channels": [{"id": "c", "url": name}]}, base_dir="/etc").channels[0]
                self.assertEqual((ch.url, ch.safe_url), (path, path))

    def test_a_file_whose_name_looks_like_a_camera_url_is_accepted_when_it_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            (folder / "12:30@cam1").mkdir()
            for name in ("12:30@cam1.mp4", "12:30@192.0.2.10.mp4", "12:30@cam1/x.mp4", "rtsp:cam1.mp4", "http;x.mp4"):
                raw = {"channels": [{"id": "c", "url": name}]}
                with self.subTest(name=name):
                    with self.assertRaisesRegex(ConfigError, "a camera URL starts with"):
                        parse_config(raw, base_dir=folder)
                    (folder / name).touch()
                    self.assertEqual(parse_config(raw, base_dir=folder).channels[0].url, str(folder / name))


class OutputTests(Base):
    def test_open_failure(self):  # RED
        with self.assertRaises(SourceError) as ctx:
            open_segment(PATH_FORM.replace("192.0.2.10:554", "127.0.0.1:9"), 0, 1.0)
        self.assertRegex(str(ctx.exception),
                         r"^open failed for rtsp://127\.0\.0\.1:9/user=admin_password=\*\*\*: \w+$")

    def test_probe(self):  # RED
        for url, shown in ((PATH_FORM.replace("192.0.2.10:554", "127.0.0.1:9"), "/user=admin_password=***"),
                           (f"rtsp://127.0.0.1:9/a?pw={PW}", "/a?pw=***"),
                           (f"rtsp://127.1:9/{PW}@cam1/s", "rtsp://***@cam1/s")):  # '127.1' reads as a name
            with self.subTest(url=url):
                code, text = command("probe", url, "--timeout", "1")
                self.assertEqual(code, 1)
                self.assertIn(shown, text)
                self.assertNotIn(PW, text)

    def test_probe_refuses_what_the_configuration_refuses(self):  # RED: opened, and shown with the password
        slashes = "url: a camera URL starts with rtsp://, rtsps:// or http://"
        for url, reason in ((f"rtsp:/admin:{PW}@127.0.0.1:9/s", slashes), (f"rtsp:admin:{PW}@127.0.0.1:9/s", slashes),
                            (f"admin:{PW}@127.0.0.1:9/s", slashes),
                            (f"rtsp://admin:12/{PW}@127.0.0.1:9/s", "url: the user name or password holds a raw '/'")):
            with self.subTest(url=url):
                code, text = command("probe", url, "--timeout", "1")
                self.assertEqual(code, 2)
                self.assertTrue(text.startswith(reason), text)
                self.assertNotIn(PW, text)

    def test_usage_errors(self):  # RED
        for login in (f"admin:{PW}", f"admin:12/{PW}"):
            url = f"rtsp://{login}@cam1/s"
            for args in ((url,), ("run", "-c", "x.yaml", url), ("probe", "rtsp://cam1/s", url),
                         ("probe", "rtsp://cam1/s", "--timeout", url), ("run", "--config=x.yaml", f"--url={url}"),
                         ("probe", "rtsp://cam1/s", url, "--timeout", "1"),
                         ("eval", "--gt", "a", "--events", "b", "--iou", url)):
                self.forget()
                with self.subTest(args=args):
                    code, text = command(*args)
                    self.assertEqual(code, 2)
                    self.assertIn("rtsp://***@cam1/s", text)
                    self.assertNotIn(PW, text)

    def test_error_texts_quote_the_url_as_repr_does(self):  # RED
        url = f"rtsp://admin:a'b\"{PW}@127.0.0.1:9/s"
        register_url_secrets(url)
        with self.assertRaises(av.error.FFmpegError) as ctx:
            av.open(url, options={"rtsp_transport": "tcp"}, timeout=2)
        self.assertIn(repr(url), str(ctx.exception))  # precondition: PyAV's text holds the URL in this form
        self.assertTrue(safe_exc(ctx.exception).endswith("'rtsp://***@127.0.0.1:9/s'"), safe_exc(ctx.exception))
        for url in (f"rtsp://ann:a\\b/{PW}@cam1/s", f"rtsp://ann:a'\\{PW}@cam1/s", f"rtsp://ann:a'b\"{PW}@cam1/s",
                    f"rtsp://ann:\"'/{PW}@cam1/s", f"rtsp://ann:a'{PW}@cam1/\"s\"", f"rtsp://ann:a\"{PW}@cam1/'s'",
                    f'rtsp://ann"{PW}@cam1/s', f"rtsp://ann {PW}@cam1/s"):  # no ':' in the login
            self.forget()
            register_url_secrets(url)
            with self.subTest(url=url):
                for text in (repr(url), f"'{url}'"):  # as PyAV writes it, as FFmpeg does
                    shown = mask_text(f"Immediate exit requested: {text}")
                    self.assertRegex(shown, r"^Immediate exit requested: ['\"]rtsp://\*\*\*@cam1/")
                    self.assertNotIn(PW, shown)

    def test_status_url(self):  # RED
        self.assertNotIn(PW, json.dumps({"url": channel(PATH_FORM).safe_url}))


class LiveStreamTests(Base):
    def test_a_password_equal_to_the_scheme(self):  # RED: the stream was paced like a file, its lag not measured
        url = "rtsp://admin:rtsp@192.0.2.10/s"
        register_url_secrets(url)
        packets = [SimpleNamespace(size=1, dts=ms, pts=ms) for ms in (0, 40)]
        segment = Segment(SimpleNamespace(demux=lambda stream: iter(packets)),
                          SimpleNamespace(time_base=Fraction(1, 1000)), SimpleNamespace(has_b_frames=False), url, 0)
        self.assertEqual((segment.rtsp, segment.safe_url), (True, "***://***@192.0.2.10/s"))
        with mock.patch.object(source, "PacketPacer", side_effect=AssertionError("paced like a file")), \
                mock.patch.object(source.LagEstimator, "update", return_value=7) as update:
            items = list(iter_packets(segment, LiveClock(), threading.Event(), "realtime"))
        self.assertEqual([item.lag_ns for item in items], [7, 7])
        self.assertEqual(update.call_count, 2)


if __name__ == "__main__":
    unittest.main()
