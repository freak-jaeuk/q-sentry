"""P2D-13 on the shared-memory transport, one process.

* Modes: ``ShmConsumer(mode=...)`` sets its socket's and its lock file's mode, ``ShmProducer(mode=...)``
  its segment's and its lock file's mode (the built-in layout passes 0600). The module defaults
  stay 0660 (a future separate-service layout).
* Channel ownership: with a channel map set (``set_channel_owners``), a PUBLISH record for a channel another
  worker owns is a protocol violation: the connection is quarantined and the record counted in
  ``foreign_channel_frames``; it never comes out of ``receive()``. Without a map nothing is checked.
* Report parsing: any exception while handling a REPORT or REPORT_PART record quarantines the connection and
  counts ``bad_reports``; it never leaves ``receive()``. ``reject_report`` lets the supervisor do
  the same for a report it cannot parse.
* Run folder: ``app._private_run_dir`` creates missing ancestors (default mode) and the run
  folder itself 0700; a refusal is a ``RunDirError``, both a ``ShmTransportError`` and a
  ``ConfigError`` (so ``qsentry run`` exits 2).
"""

from __future__ import annotations

import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import tests  # noqa: F401  (sys.path, environment)
from qsentry.transport import shm as shm_mod
from qsentry.common.config import ConfigError
from qsentry.transport.shm import SEGMENT_MODE, SHM_DIR, SOCKET_MODE, ShmConsumerStats, ShmTransportError
from tests.unit.test_shm import ShmCase, make_meta, wait_until
from tests.unit.test_shm_p2fix_reports import quarantined, send_raw


def mode(path) -> int:
    return stat.S_IMODE(os.stat(path).st_mode)


class OwnerOnlyModeTests(ShmCase):
    def test_mode_0600_reaches_socket_segment_and_both_lock_files(self):
        c = self.consumer(mode=0o600)
        p = self.producer(mode=0o600)
        self.connect(c, p)
        self.assertEqual(oct(mode(self.sock)), oct(0o600))
        self.assertEqual(oct(mode(self.sock + ".lock")), oct(0o600))
        self.assertEqual(oct(mode(SHM_DIR / p.segment_name)), oct(0o600))
        self.assertEqual(oct(mode(p.lock_path)), oct(0o600))

    def test_module_defaults_stay_0660(self):
        self.assertEqual((SEGMENT_MODE, SOCKET_MODE), (0o660, 0o660))
        c = self.consumer()
        p = self.producer()
        self.connect(c, p)
        self.assertEqual(oct(mode(self.sock + ".lock")), oct(0o660))
        self.assertEqual(oct(mode(p.lock_path)), oct(0o660))

    def test_a_lock_file_left_0660_is_narrowed_when_taken(self):
        lock = os.path.join(self.tmp.name, f"qs_{self.instance}_w0.lock")
        fd = os.open(lock, os.O_CREAT | os.O_WRONLY, 0o660)
        os.close(fd)
        os.chmod(lock, 0o660)
        c = self.consumer(mode=0o600)
        p = self.producer(mode=0o600)
        self.connect(c, p)
        self.assertEqual(oct(mode(lock)), oct(0o600))


class ChannelOwnerTests(ShmCase):
    def test_a_frame_for_another_workers_channel_quarantines_the_connection(self):
        events = []
        c = self.consumer(on_event=events.append)
        c.set_channel_owners({0: 0, 1: 1})
        p = self.producer(worker=0)
        self.connect(c, p)
        self.send(p, 0, 0)  # its own channel: accepted
        got = []
        self.assertTrue(wait_until(lambda: (got.append(c.receive(0.005)), any(got))[1]))
        frame = next(g for g in got if g is not None)
        self.assertEqual((frame.meta.channel_idx, frame.meta.seq), (0, 0))
        c.release(frame.slot)
        self.send(p, 1, 7)  # worker 1's channel
        self.assertTrue(wait_until(lambda: (got.append(c.receive(0.005)), quarantined(events))[1]))
        self.assertEqual([g.meta.channel_idx for g in got if g is not None], [0])  # never handed out
        self.assertEqual((c.stats.foreign_channel_frames, c.stats.protocol_errors), (1, 1))
        (info,) = quarantined(events)
        self.assertEqual((info.worker_id, info.state), (0, "quarantined"))
        self.assertNotIn(1, info.last_seq)  # no counter of the foreign channel changed

    def test_a_drop_record_for_another_workers_channel_is_refused_too(self):
        events = []
        c = self.consumer(on_event=events.append)
        c.set_channel_owners({0: 1, 1: 0})
        p = self.producer(worker=0)
        self.connect(c, p)
        self.assertTrue(p.publish_drop(make_meta(0, 3)))
        self.assertTrue(wait_until(lambda: (c.receive(0.005), quarantined(events))[1]))
        self.assertEqual(c.stats.foreign_channel_frames, 1)
        self.assertEqual(c.stats.drop_records, 0)

    def test_an_unknown_channel_is_foreign(self):
        events = []
        c = self.consumer(on_event=events.append)
        c.set_channel_owners({0: 0})
        p = self.producer(worker=0)
        self.connect(c, p)
        self.send(p, 5, 0)
        self.assertTrue(wait_until(lambda: (c.receive(0.005), quarantined(events))[1]))
        self.assertEqual(c.stats.foreign_channel_frames, 1)

    def test_without_a_map_every_channel_is_accepted(self):
        c = self.consumer()
        p = self.producer(worker=0)
        self.connect(c, p)
        self.send(p, 3, 0)
        got = []
        self.assertTrue(wait_until(lambda: (got.append(c.receive(0.005)), any(got))[1]))
        frame = next(g for g in got if g is not None)
        c.release(frame.slot)
        self.assertEqual(frame.meta.channel_idx, 3)
        self.assertEqual(c.stats.foreign_channel_frames, 0)

    def test_the_map_can_be_replaced(self):
        c = self.consumer()
        owners = {0: 0}
        c.set_channel_owners(owners)
        owners[1] = 0  # a copy is kept: the caller's dict is not shared
        events = []
        c._on_event = events.append
        p = self.producer(worker=0)
        self.connect(c, p)
        self.send(p, 1, 0)
        self.assertTrue(wait_until(lambda: (c.receive(0.005), quarantined(events))[1]))
        self.assertEqual(c.stats.foreign_channel_frames, 1)


class BadReportTests(ShmCase):
    def test_a_part_stream_that_is_not_zlib_counts_a_bad_report(self):
        events = []
        c = self.consumer(on_event=events.append)
        p = self.producer()
        self.connect(c, p)
        send_raw(p, shm_mod._REPORT_PART_FMT.pack(shm_mod._T_REPORT_PART, 1, 0, 1) + b"not zlib")
        self.assertTrue(wait_until(lambda: (c.receive(0.005), quarantined(events))[1]))
        self.assertEqual((c.stats.bad_reports, c.stats.protocol_errors), (1, 1))
        self.assertIsNone(quarantined(events)[0].report)

    def test_any_exception_while_handling_a_report_stays_inside_receive(self):
        for exc in (MemoryError("boom"), RecursionError("deep"), RuntimeError("bug")):
            with self.subTest(type(exc).__name__):
                events = []
                c = self.consumer(on_event=events.append)
                p = self.producer()
                try:
                    self.connect(c, p)
                    self.assertTrue(p.send_report(os.urandom(100_000)))  # sent compressed in parts
                    with mock.patch.object(shm_mod, "_inflate_report", side_effect=exc):
                        self.assertTrue(wait_until(lambda: (c.receive(0.005), quarantined(events))[1]))  # never raises
                    self.assertEqual(len(quarantined(events)), 1)
                    self.assertEqual((c.stats.bad_reports, c.stats.protocol_errors), (1, 1))
                finally:  # the next case starts a consumer on the same socket
                    for obj in (p, c):
                        obj.close()
                        self._objs.remove(obj)

    def test_reject_report_quarantines_once_and_counts_every_call(self):
        events = []
        c = self.consumer(on_event=events.append)
        p = self.producer()
        self.connect(c, p)
        self.assertTrue(p.send_report(b'{"pid": 1}'))
        self.assertTrue(wait_until(lambda: (c.receive(0.005), c.producers()[0].report is not None)[1]))
        info = c.producers()[0]
        self.assertTrue(c.reject_report(info.conn_id, "not a JSON object"))
        self.assertEqual(c.producers()[0].state, "quarantined")
        self.assertFalse(c.reject_report(info.conn_id, "again"))  # already quarantined: counted only
        self.assertFalse(c.reject_report(9999, "unknown connection"))
        self.assertEqual((c.stats.bad_reports, c.stats.protocol_errors), (3, 1))
        c.receive(0.005)
        self.assertEqual(len(quarantined(events)), 1)


class RunDirTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="qsrun")
        self.addCleanup(self._tmp.cleanup)
        self.d = Path(self._tmp.name)

    def test_missing_ancestors_are_made_and_the_run_folder_is_0700(self):
        from qsentry.app import _private_run_dir

        path = self.d / "a" / "b" / "run"
        old = os.umask(0o022)
        try:
            _private_run_dir(path)
        finally:
            os.umask(old)
        self.assertEqual(oct(stat.S_IMODE(os.lstat(path).st_mode)), oct(0o700))
        self.assertEqual(oct(stat.S_IMODE(os.lstat(path.parent).st_mode)), oct(0o755))  # the default mode
        _private_run_dir(path)  # our own private folder is used again

    def test_a_refusal_is_a_transport_and_a_config_error(self):
        from qsentry import app

        shared = self.d / "shared"
        shared.mkdir()
        shared.chmod(0o770)
        with self.assertRaises(app.RunDirError) as cm:
            app._private_run_dir(shared)
        self.assertIsInstance(cm.exception, ShmTransportError)
        self.assertIsInstance(cm.exception, ConfigError)
        self.assertEqual(str(cm.exception), f"run directory {shared} is writable by group or others (mode 0770); "
                                            "set pipeline.run_dir to a private directory")
        link = self.d / "link"
        link.symlink_to(self.d / "nowhere")  # a dangling link is no directory either
        with self.assertRaisesRegex(app.RunDirError, "not a directory"):
            app._private_run_dir(link)
        self.assertFalse((self.d / "nowhere").exists())

    def test_a_parent_that_is_a_file_or_a_dangling_link_is_a_run_dir_error(self):
        # P2D-13: an unusable ancestor is a refusal like any other ("config error:", exit 2), never a
        # plain OSError (exit 1); nothing is created through the link.
        from qsentry import app

        blocker = self.d / "blocker"
        blocker.write_text("x")
        dangling = self.d / "dangling"
        dangling.symlink_to(self.d / "nowhere")
        for parent in (blocker, dangling, blocker / "deeper"):
            with self.subTest(parent=parent.name):
                with self.assertRaises(app.RunDirError) as cm:
                    app._private_run_dir(parent / "run")
                self.assertIsInstance(cm.exception, ConfigError)
                msg = str(cm.exception)
                self.assertTrue(msg.startswith(f"run directory {parent / 'run'} cannot be created ("), msg)
                self.assertTrue(msg.endswith("); set pipeline.run_dir to a private directory"), msg)
        self.assertEqual(blocker.read_text(), "x")
        self.assertFalse(os.path.lexists(self.d / "nowhere"))

    def test_a_parent_this_user_cannot_write_is_a_run_dir_error(self):
        # P2D-13: a run folder that cannot be made because its parent is not writable for this user is
        # a refusal like any other, never a plain PermissionError (exit 1 with a traceback).
        if os.geteuid() == 0:
            self.skipTest("root can write into any folder")
        from qsentry import app

        ro = self.d / "ro"
        ro.mkdir()
        ro.chmod(0o500)
        self.addCleanup(ro.chmod, 0o700)
        with self.assertRaises(app.RunDirError) as cm:
            app._private_run_dir(ro / "run")
        self.assertIsInstance(cm.exception, ConfigError)
        self.assertEqual(str(cm.exception), f"run directory {ro / 'run'} cannot be created (Permission denied); "
                                            "set pipeline.run_dir to a private directory")
        self.assertFalse(os.path.lexists(ro / "run"))


class StatusKeyTests(unittest.TestCase):
    def test_new_transport_counters_are_in_the_status(self):
        stats = ShmConsumerStats().as_dict()
        self.assertEqual((stats["foreign_channel_frames"], stats["bad_reports"]), (0, 0))


if __name__ == "__main__":
    unittest.main()
