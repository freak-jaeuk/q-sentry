"""``qsentry probe``: how a camera address gets to it without showing its password.

Every user of a computer can read the command line of a running program, so an address with a user
name, a password or a key is refused there. It comes from standard input (``-``) or from a config.
"""

from __future__ import annotations

import io
import itertools
import json
import logging
import os
import pty
import signal
import subprocess
import sys
import tempfile
import termios
import threading
import time
import unittest
import warnings
from contextlib import redirect_stderr, redirect_stdout
from fractions import Fraction
from getpass import GetPassWarning
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import av

from tests import ROOT
from qsentry.cli import build_parser, main
from qsentry.common import masking
from qsentry.common.masking import mask_url
from qsentry.ingest import source
from http_sim_camera import HttpCamera

CLIP = ROOT / "tests/data/clips/people_720p25_ippp.mp4"
PW = "Pr0be-Pa55-77"


class Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


class ProbeCase(unittest.TestCase):
    def setUp(self) -> None:
        for name, value in (("_registered_secrets", set()), ("_secrets_longest_first", ())):  # none of another test
            p = mock.patch.object(masking, name, value)
            p.start()
            self.addCleanup(p.stop)
        root = logging.getLogger()  # the command sets the logging up
        handlers, level = root.handlers[:], root.level
        self.addCleanup(lambda: (root.handlers.__setitem__(slice(None), handlers), root.setLevel(level)))
        self.addCleanup(av.logging.set_level, av.logging.get_level())  # and FFmpeg's
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def config(self, *channels: dict, **sections) -> str:
        path = self.dir / "site.yaml"
        path.write_text(json.dumps({"channels": list(channels), **sections}))  # JSON is YAML
        return str(path)

    def probe(self, *args: str, stdin=None) -> SimpleNamespace:
        """The exit code and the output of ``qsentry probe`` and the arguments of the open, which fails."""
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err), mock.patch("sys.stdin", stdin), \
                mock.patch.object(source, "open_segment", side_effect=source.SourceError("not opened here")) as opened:
            code = main(["probe", *args])
        return SimpleNamespace(code=code, out=out.getvalue(), err=err.getvalue(),
                               opened=[(c.args[0], c.args[2], c.kwargs["camera"]) for c in opened.call_args_list],
                               ended_ok=[c.kwargs["ended_ok"] for c in opened.call_args_list])


class AddressTests(ProbeCase):
    def test_an_address_with_a_password_is_refused_on_the_command_line(self):
        for url in (f"rtsp://admin:{PW}@192.0.2.10/s", f"http://admin:{PW}@192.0.2.10/v.mjpg", "rtsp://admin@192.0.2.10/s",
                    f"rtsp://192.0.2.10/user=admin_password={PW}_channel=1", f"http://192.0.2.10/v?user=admin&pwd={PW}",
                    f"http://192.0.2.10/v?access_token={PW}", f"RTSP://admin:{PW}@192.0.2.10/s"):
            with self.subTest(url=url):
                r = self.probe(url, stdin=io.StringIO())
                self.assertEqual((r.code, r.opened, r.out), (2, [], ""))
                self.assertIn("this address holds, or looks as if it holds, a user name, a password or a key", r.err)
                self.assertIn("every user of this computer can read the command line", r.err)
                self.assertIn("qsentry probe -  ", r.err)
                self.assertIn("qsentry probe -c CONFIG --channel ID", r.err)
                self.assertIn("option -t", r.err)  # without it ssh gives no terminal, and the local one shows what is typed
                self.assertNotIn(PW, r.err)
                self.assertNotIn("192.0.2.10", r.err)

    def test_other_addresses_are_opened(self):
        for url, camera in (("rtsp://192.0.2.10:554/cam/realmonitor?channel=1&subtype=1", True), ("RTSP://Cam1/Live", True),
                            ("http://192.0.2.10/axis-cgi/mjpg/video.cgi?resolution=640x480", True),
                            ("https://cam1.example/hls/live.m3u8?session=5", True), ("rtsp://[2001:db8::1]:554/s", True),
                            ("rtsp://192.0.2.10/a@b/c", True), (str(CLIP), False), (f"file://{CLIP}", False)):
            with self.subTest(url=url):
                self.assertEqual(mask_url(url), url)
                self.assertEqual(self.probe(url).opened, [(url, 5.0, camera)])

    def test_the_selftest_refuses_it_too(self):  # it opens an address as well, and no check may come before
        why, odd = "every user of this computer can read the command line", "a camera URL starts with rtsp://"  # FFmpeg opens all of these
        for option, (url, text) in itertools.product(("--clip", "--image"), (
                (f"rtsp://admin:{PW}@192.0.2.10/s", why), (f"http://192.0.2.10/v?pwd={PW}", why),
                (f"rtsp:/admin:{PW}@192.0.2.10/s", why), (f"http:admin:{PW}@192.0.2.10/s", why),
                (f"rtmp:192.0.2.10/live?token={PW}", why), (f"cache:http:/192.0.2.10/v?pwd={PW}", why), ("http:/192.0.2.10/v", odd))):
            with self.subTest(option=option, url=url), mock.patch("av.open", side_effect=AssertionError("opened")), \
                    redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
                self.assertEqual(main(["selftest", "--manifest", "missing", option, url]), 2)
                self.assertEqual(out.getvalue(), "")
                self.assertIn(text, err.getvalue())
                self.assertNotIn(PW, err.getvalue())
                self.assertNotIn("192.0.2.10", err.getvalue())  # nor any other part of it: not every form is masked
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.dir)
        for name in ("clip?pwd=1.mp4", "cam:1@night.mp4"):  # files may be called that
            Path(name).touch()
            with self.subTest(name=name), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as err:
                self.assertEqual(main(["selftest", "--manifest", "missing", "--clip", name]), 1)
                self.assertNotIn("command line", err.getvalue())

    def test_standard_input(self):
        url = f"rtsp://admin:{PW}@192.0.2.10/s"
        for text in (url, url + "\n", f"  {url} \r\nrtsp://second.example/s\n", f"\ufeff{url}\r\n"):  # (from a Windows editor)
            r = self.probe("-", "--timeout", "2", stdin=io.StringIO(text))
            self.assertEqual((r.code, r.opened), (1, [(url, 2.0, True)]))
            self.assertNotIn(PW, r.out + r.err)
        self.assertNotIn(PW, masking.mask_text(f"later text: {PW}"))  # registered before anything could show it
        for stdin in (io.StringIO(""), io.StringIO("\n"), None):  # None: a closed standard input
            r = self.probe("-", stdin=stdin)
            self.assertEqual((r.code, r.opened, r.err), (2, [], "no address on standard input\n"))

    def test_what_is_typed_on_a_terminal_is_not_shown(self):
        url = f"http://admin:{PW}@192.0.2.10/v.mjpg"
        with mock.patch("getpass.getpass", return_value=url + " ") as typed:
            self.assertEqual(self.probe("-", stdin=Terminal()).opened, [(url, 5.0, True)])
        typed.assert_called_once()
        with mock.patch("getpass.getpass", side_effect=EOFError):
            self.assertEqual(self.probe("-", stdin=Terminal()).code, 2)
        with mock.patch("getpass.getpass", side_effect=KeyboardInterrupt):
            self.assertEqual(self.probe("-", stdin=Terminal()).code, 130)

    def test_a_terminal_that_cannot_hide_the_typing(self):
        def getpass(prompt):  # the real one warns there, and then reads the address with the echo on
            warnings.warn("Can not control echo on the terminal.", GetPassWarning)
            return f"rtsp://admin:{PW}@192.0.2.10/s"

        with mock.patch("getpass.getpass", getpass):
            r = self.probe("-", stdin=Terminal())
        self.assertEqual((r.code, r.opened), (2, []))
        self.assertIn("this terminal would show the address", r.err)

    def test_a_channel_of_a_config(self):
        cam1, cam2 = f"rtsp://admin:{PW}@192.0.2.10/s", f"http://admin:{PW}@192.0.2.11/v.mjpg"
        two = self.config({"id": "cam1", "url": cam1}, {"id": "cam2", "url": cam2}, rtsp={"timeout_s": 7})
        self.assertEqual(self.probe("-c", two, "--channel", "cam2").opened, [(cam2, 7.0, True)])
        self.assertEqual(self.probe("-c", two, "--channel", "cam1", "--timeout", "3").opened, [(cam1, 3.0, True)])
        for args in (("-c", two), ("-c", two, "--channel", "cam3")):
            r = self.probe(*args)
            self.assertEqual((r.code, r.opened, r.err), (2, [], "--channel: choose one of cam1, cam2\n"))
        one = self.config({"id": "cam1", "url": cam1, "enabled": False}, {"id": "cam2", "url": cam2})
        self.assertEqual(self.probe("-c", one).opened, [(cam2, 5.0, True)])  # the only enabled one
        self.assertEqual(self.probe("-c", one, "--channel", "cam1").opened, [(cam1, 5.0, True)])  # named: also a disabled one
        # A file is named as the config names it
        clip = self.config({"id": "clip", "url": str(CLIP)})
        self.assertEqual(self.probe("-c", clip).opened, [(str(CLIP), 5.0, False)])

    def test_an_address_where_the_config_belongs(self):  # the error text of the open names the file
        r = self.probe("-c", f"rtsp://admin:{PW}@192.0.2.10/s")
        self.assertEqual((r.code, r.opened), (2, []))
        self.assertIn("No such file", r.err)
        self.assertNotIn(PW, r.err)

    def test_a_recording_that_the_config_plays_like_a_file(self):
        # Then an HLS playlist that has ended is no reason to refuse the address
        url = "http://192.0.2.10/rec.m3u8"
        for channel, mode, ended_ok in (({}, "live", False), ({"loop": True}, "live", True), ({}, "video", True)):
            with self.subTest(channel=channel, mode=mode):
                path = self.config({"id": "rec", "url": url, **channel}, pipeline={"mode": mode})
                r = self.probe("-c", path)
                self.assertEqual((r.opened, r.ended_ok), ([(url, 5.0, True)], [ended_ok]))
        self.assertEqual(self.probe(url).ended_ok, [False])

    def test_the_seconds_to_wait(self):
        url = "http://192.0.2.10/v"
        for given, seconds in (("0.5", 0.5), ("2000", 2000.0)):
            self.assertEqual(self.probe(url, "--timeout", given).opened, [(url, seconds, True)])
        for given in ("0", "-1", "nan", "inf", "2000.1", "1e13"):  # 0: no limit at all; too long: FFmpeg refuses it or wraps
            with self.subTest(given=given):
                r = self.probe(url, f"--timeout={given}")
                self.assertEqual((r.code, r.opened, r.err), (2, [], "--timeout: seconds above 0, at most 2000\n"))

    def test_a_config_that_is_no_text_or_no_yaml(self):
        path = self.dir / "site.yaml"
        for data in (b"channels: [", b"\tchannels:\n", b"channels: \xff\xfe", b"\x00", b"holidays: [2027-02-30]", b"a: !!float b",
                     b"a: !!bool b", b"a: !!int ''", b"a: !!timestamp b", b"[" * 100_000):
            path.write_bytes(data)
            r = self.probe("-c", str(path))
            self.assertEqual((r.code, r.opened), (2, []), data[:30])
            self.assertIn(f"{path} is not a valid YAML text: ", r.err)
            err = io.StringIO()
            with redirect_stderr(err):
                self.assertEqual(main(["run", "-c", str(path)]), 2, data[:30])
            self.assertIn("is not a valid YAML text", err.getvalue())

    def test_unknown_keys_that_are_not_all_text(self):  # YAML reads '1:' as a number and 'on:' as true
        path = self.dir / "site.yaml"
        for section in ("rtsp: {1: a, typo: b}", "1: a\ntypo: b", "tracker: {on: true, typo: b}"):
            path.write_text(f"{section}\nchannels: [{{id: cam1, url: 'rtsp://192.0.2.10/s'}}]\n")
            with self.subTest(section=section):
                r = self.probe("-c", str(path))
                self.assertEqual((r.code, r.opened), (2, []))
                self.assertIn("unknown ", r.err)
                self.assertIn("'typo'", r.err)

    def test_standard_input_that_is_no_text(self):
        r = self.probe("-", stdin=io.TextIOWrapper(io.BytesIO(b"rtsp://admin:\xff@192.0.2.10/s\n"), encoding="utf-8"))
        self.assertEqual((r.code, r.opened), (2, []))
        self.assertIn("the address on standard input is not valid text", r.err)

    def test_wrong_use(self):
        good = self.config({"id": "cam1", "url": "rtsp://192.0.2.10/s"})
        for args in ((), ("rtsp://192.0.2.10/s", "-c", good), ("-", "-c", good), ("rtsp://192.0.2.10/s", "--channel", "cam1"),
                     ("--channel", "cam1")):
            with self.subTest(args=args):
                r = self.probe(*args, stdin=io.StringIO("rtsp://192.0.2.10/s\n"))
                self.assertEqual((r.code, r.opened), (2, []))
                self.assertIn("give either an address", r.err)
        for args in (("-c", str(self.dir / "missing.yaml")), ("htp://192.0.2.10/s",)):
            with self.subTest(args=args):
                r = self.probe(*args)
                self.assertEqual((r.code, r.opened), (2, []))
                self.assertNotIn("YAML", r.err)  # a missing file is no text that is wrong
        r = self.probe("-", stdin=io.StringIO(f"rtsp://admin:12/{PW}@192.0.2.10/s\n"))  # refused as in a config
        self.assertEqual((r.code, r.opened), (2, []))
        self.assertNotIn(PW, r.err)

    def test_the_help_names_the_ways(self):
        with redirect_stdout(io.StringIO()) as out, self.assertRaises(SystemExit):
            build_parser().parse_args(["probe", "--help"])
        for text in ("standard input", "--config", "--channel", "password", "ssh only with -t", "docker exec only with -it"):
            self.assertIn(text, " ".join(out.getvalue().split()))

    def test_ctrl_c_is_its_own_only_while_it_reads(self):
        # PyAV drops what a signal handler raises while FFmpeg waits: see RunningProbeTests
        self.addCleanup(signal.signal, signal.SIGINT, signal.signal(signal.SIGINT, signal.default_int_handler))
        url, seen = "http://192.0.2.10/v", []

        def look(*args, **kw):
            seen.append(signal.getsignal(signal.SIGINT))
            raise source.SourceError("not opened here")

        def another(*_):
            pass

        with mock.patch.object(source, "open_segment", side_effect=look), redirect_stderr(io.StringIO()), \
                mock.patch("getpass.getpass", side_effect=lambda _: seen.append(signal.getsignal(signal.SIGINT)) or url):
            with mock.patch("sys.stdin", Terminal()):
                self.assertEqual(main(["probe", "-"]), 1)
            self.assertIs(seen[0], signal.default_int_handler)  # at the prompt: getpass shows the typing again
            with mock.patch("os._exit", side_effect=InterruptedError) as left, self.assertRaises(InterruptedError):
                seen[1](signal.SIGINT, None)
            left.assert_called_once_with(130)
            self.assertIs(signal.getsignal(signal.SIGINT), signal.default_int_handler)
            signal.signal(signal.SIGINT, another)  # somebody else's stays
            self.assertEqual((main(["probe", url]), seen[2], signal.getsignal(signal.SIGINT)), (1, another, another))
            signal.signal(signal.SIGINT, signal.default_int_handler)
            thread = threading.Thread(target=lambda: seen.append(main(["probe", url])))  # there Python allows none
            thread.start()
            thread.join()
            self.assertEqual(seen[3:], [signal.default_int_handler, 1])


class ReadingTests(ProbeCase):
    """What ``probe`` makes of the packets."""

    def report(self, *args: str) -> dict:
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(io.StringIO()):
            self.assertEqual(main(["probe", *args]), 0)
        return json.loads(out.getvalue())["probe"]

    def test_a_camera_that_stops_while_the_gop_is_read(self):
        url = f"http://admin:{PW}@192.0.2.10/v"

        def packets():
            raise av.error.TimeoutError(110, "Connection timed out", url)
            yield

        segment = SimpleNamespace(time_base=Fraction(1, 90_000), untimed=False, packets=packets, stream=None, close=lambda: None,
                                  safe_url="http://***@192.0.2.10/v", probe=SimpleNamespace(as_dict=dict))
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err), mock.patch("sys.stdin", io.StringIO(url + "\n")), \
                mock.patch("qsentry.ingest.decoder.SoftwareDecoder"), mock.patch.object(source, "open_segment", return_value=segment):
            self.assertEqual(main(["probe", "-"]), 0)
        self.assertIn("reading for the GOP failed: TimeoutError", err.getvalue())
        self.assertNotIn(PW, out.getvalue() + err.getvalue())

    def test_a_camera_that_sends_few_pictures(self):
        # It is opened twice for that. One that serves only one client refuses the second connection until it has noticed that
        # the first is gone: every ``probe`` ended there
        url = "http://192.0.2.10/v"
        segment = SimpleNamespace(time_base=Fraction(1, 90_000), untimed=False, packets=lambda: iter(()), stream=None,
                                  close=lambda: None, safe_url=url, probe=SimpleNamespace(as_dict=dict))
        for few, refusals, timeout, code, waits in ((True, 1, "5", 0, [5.0]), (True, 2, "3", 1, [3.0]), (True, 0, "5", 0, []),
                                                    (False, 1, "5", 1, [])):
            seen, asked, slept, out, err = [], [], [], io.StringIO(), io.StringIO()

            def opening(*args, quiet, **kw):
                seen.append(quiet)
                asked.append((args, kw))
                if few:
                    quiet.set()
                if len(seen) <= refusals:
                    raise source.SourceError(f"refused {len(seen)}")
                return segment

            clock = SimpleNamespace(monotonic=time.monotonic, monotonic_ns=time.monotonic_ns, sleep=slept.append)
            with self.subTest(few=few, refusals=refusals), mock.patch("qsentry.cli.time", clock), redirect_stdout(out), \
                    redirect_stderr(err), mock.patch("qsentry.ingest.decoder.SoftwareDecoder"), \
                    mock.patch.object(source, "open_segment", side_effect=opening):
                self.assertEqual((main(["probe", url, "--timeout", timeout]), slept), (code, waits))
                self.assertTrue(len(seen) == 1 + len(waits) and all(q is seen[0] for q in seen))
                self.assertEqual(asked, len(seen) * [((url, 0, float(timeout)), {"camera": True, "ended_ok": False})])
                self.assertEqual((err.getvalue(), bool(out.getvalue())), (f"refused {len(seen)}\n" if code else "", not code))

    def test_when_it_has_read_enough(self):
        # Two keyframes tell the time between them; three if their times are those of their arrival, of which one may be
        # wrong. Without them it ends after --gop-seconds
        for untimed, gop, seconds, wanted in ((False, 50, "60", 51), (True, 50, "60", 101), (False, 10_000, "3", 75),
                                              (True, 10_000, "3", 75), (False, 10_000, "20", 500), (False, 400, "20", 401)):
            now, n = [100.0], itertools.count(1)

            def packets():
                for i in range(2000):
                    segment.t_wait = int(now[0] * 1e9)
                    now[0] += 0.04
                    self.read = next(n)
                    packet = av.Packet(b"picture")
                    packet.pts, packet.is_keyframe = round(now[0] * 90_000), i % gop == 0
                    yield packet

            segment = SimpleNamespace(time_base=Fraction(1, 90_000), untimed=untimed, packets=packets, stream=None, close=lambda: None,
                                      safe_url="http://192.0.2.10/v", probe=SimpleNamespace(as_dict=dict, width=640))
            clock = SimpleNamespace(monotonic=lambda: now[0], monotonic_ns=lambda: int(now[0] * 1e9))
            with self.subTest(untimed=untimed, gop=gop, seconds=seconds), mock.patch("qsentry.cli.time", clock), \
                    mock.patch("qsentry.ingest.decoder.SoftwareDecoder"), mock.patch.object(source, "open_segment", return_value=segment):
                found = self.report("http://192.0.2.10/v", "--gop-seconds", seconds)
                self.assertAlmostEqual(self.read, wanted, delta=1)
                self.assertEqual(found, {"gop_frames": gop, "gop_s": gop / 25} if gop < 1000 else {"gop_frames": None, "gop_s": None})

    def test_a_file(self):
        found = self.report(str(CLIP))
        self.assertEqual({k: found[k] for k in ("width", "fps", "gop_frames", "gop_s")},
                         {"width": 1280, "fps": 25.0, "gop_frames": 50, "gop_s": 2.0})

    def test_the_gop_time_of_cameras_without_timestamps(self):
        # The pictures that FFmpeg read while it opened the stream come at once: their intervals are not the camera's
        for form, lead_s, gop_s, delta in (("h264", 0.0, 2.0, 0.3), ("h264", 3.0, 2.0, 0.3), ("mjpeg", 1.0, 0.1, 0.06)):
            with self.subTest(form=form, lead_s=lead_s):
                cam = HttpCamera(str(CLIP), form, lead_s=lead_s).start()
                self.addCleanup(cam.stop)
                self.assertAlmostEqual(self.report(cam.url())["gop_s"], gop_s, delta=delta)

    def test_pictures_that_were_there_at_once_take_no_time(self):
        # 60 of them, read with the opening, each of which takes a millisecond to hand out; then 25 a second. Before one of
        # the first, a keyframe, another program may have the CPU for a while: that looks like a wait for the camera. Or this
        # one works for as long before it reads on, which does not
        for held_s, own_s in ((0.0, 0.0), (0.03, 0.0), (0.0, 0.03)):
            now = [100.0]

            def packets():
                for i in range(250):
                    now[0] += own_s
                    segment.t_wait = None if i % 2 and i < 60 else int(now[0] * 1e9)
                    now[0] += held_s if i == 50 else 0.001 if i < 60 else 0.04 - own_s
                    packet = av.Packet(b"picture")
                    packet.pts, packet.is_keyframe = round(now[0] * 90_000), i % 50 == 0
                    yield packet

            segment = SimpleNamespace(time_base=Fraction(1, 90_000), untimed=True, packets=packets, stream=None, close=lambda: None,
                                      safe_url="http://192.0.2.10/v", probe=SimpleNamespace(as_dict=dict, width=640))
            clock = SimpleNamespace(monotonic=lambda: now[0], monotonic_ns=lambda: int(now[0] * 1e9))
            with self.subTest(held_s=held_s, own_s=own_s), mock.patch("qsentry.cli.time", clock), \
                    mock.patch("qsentry.ingest.decoder.SoftwareDecoder"), mock.patch.object(source, "open_segment", return_value=segment):
                self.assertEqual(self.report("http://192.0.2.10/v"), {"gop_frames": 50, "gop_s": 2.0})

    def test_the_picture_size_of_a_stream_joined_between_two_keyframes(self):
        # The next keyframe comes after FFmpeg has stopped looking: it opens with the size 0 x 0
        cam = HttpCamera(str(CLIP), "ts", join_s=0.3).start()
        self.addCleanup(cam.stop)
        found = self.report(cam.url(), "--timeout", "1")
        self.assertEqual({k: found[k] for k in ("width", "height", "gop_frames")}, {"width": 1280, "height": 720, "gop_frames": 50})


class RunningProbeTests(ProbeCase):
    def start(self, *args: str, **kw) -> subprocess.Popen:
        # A program that was started in the background may ignore Ctrl-C, and then so would this one
        self.addCleanup(signal.signal, signal.SIGINT, signal.signal(signal.SIGINT, signal.default_int_handler))
        env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
        proc = subprocess.Popen([sys.executable, "-m", "qsentry", "probe", *args], cwd=ROOT, env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, **kw)
        self.addCleanup(lambda: (proc.kill(), proc.communicate()))
        return proc

    def wait_until(self, condition, what: str) -> None:
        end = time.monotonic() + 40
        while not condition() and time.monotonic() < end:
            time.sleep(0.02)
        self.assertTrue(condition(), what)

    def test_ctrl_c_ends_it_at_once(self):
        # PyAV drops what a signal handler raises while FFmpeg waits for a camera: it went on until the time limit
        asked, sending = (HttpCamera(str(CLIP), "ts").start() for _ in range(2))
        asked.hold()  # one does not answer
        for cam in (asked, sending):
            self.addCleanup(cam.stop)
            with self.subTest(answers=cam is sending):
                proc = self.start(cam.url(), "--timeout", "30", "--gop-seconds", "1000")
                self.wait_until(lambda: cam.requests, "the camera was not asked")
                if cam is sending:  # the other stops in the middle: a second keyframe never comes
                    time.sleep(1.0)
                    cam.hold()
                    time.sleep(0.2)
                sent = time.monotonic()
                proc.send_signal(signal.SIGINT)
                self.assertEqual(proc.wait(20), 130)
                self.assertLess(time.monotonic() - sent, 5.0)
                self.assertEqual(proc.communicate(), (b"", b""))

    def test_ctrl_c_at_the_prompt_shows_the_typing_again(self):
        ours, its = pty.openpty()
        self.addCleanup(os.close, ours)
        self.addCleanup(os.close, its)

        def shown() -> bool:
            return bool(termios.tcgetattr(its)[3] & termios.ECHO)

        self.assertTrue(shown())
        proc = self.start("-", stdin=its, start_new_session=True)
        self.wait_until(lambda: not shown(), "the address would be shown")
        proc.send_signal(signal.SIGINT)
        self.assertEqual(proc.wait(20), 130)
        self.assertTrue(shown())

    def test_no_process_shows_the_password(self):
        cam = HttpCamera(str(CLIP), "mjpeg", user="operator", password=PW).start()
        self.addCleanup(cam.stop)
        cam.hold()  # the camera is slow to answer: time to look at the process
        proc = self.start("-", "--timeout", "20", stdin=subprocess.PIPE, text=True)
        release = threading.Timer(60, cam.release)  # a failure below must not leave the process waiting
        release.start()
        self.addCleanup(release.cancel)
        try:
            proc.stdin.write(cam.url() + "\n")
            proc.stdin.flush()
            self.wait_until(lambda: cam.requests, "the camera was not asked")
            for name in ("cmdline", "environ"):
                self.assertNotIn(PW.encode(), Path(f"/proc/{proc.pid}/{name}").read_bytes())
        finally:
            cam.release()
            out, err = proc.communicate(timeout=60)
        self.assertEqual(proc.returncode, 0, err)
        report = json.loads(out)
        self.assertEqual(report["url"], f"http://***@127.0.0.1:{cam.port}/video.mjpg")
        found = {k: report["probe"][k] for k in ("codec", "width", "height", "fps", "gop_frames")}
        self.assertEqual(found, {"codec": "mjpeg", "width": 640, "height": 360, "fps": None, "gop_frames": 1})
        self.assertNotIn(PW, out + err)


if __name__ == "__main__":
    unittest.main()
