"""Reports larger than one record, and the bound on non-final command results (P2R-09, P2R-16).

P2R-09 (C020): an ingest worker with many channels (about 70-90 and more) has a counters-only
REPORT over ``MAX_REPORT_BYTES``. ``send_report`` refused it and the worker then sent nothing at
all, so the supervisor never saw the worker run. Now such a report travels zlib-compressed in
REPORT_PART records; the consumer keeps it once every part arrived. A report that does not fit
even so is counted (``reports_too_big``) and logged, never dropped silently. The socket holds
only about 7 parts of the maximum size (416 KiB on this host), so a part that finds it full
waits for the consumer to read, at most 0.5 s for the whole report (review R1-6).

P2R-16 (C031, shm part): a producer may send several non-final results for a command (a clip's
GENERATING), but not an unlimited number: one more than ``max_partial_results`` is a protocol
violation and quarantines the producer.
"""

import json
import logging
import os
import socket
import threading
import time
import unittest
from unittest import mock

import tests  # noqa: F401  (sys.path, environment)
from qsentry.metrics.counters import CounterRegistry
from qsentry.transport import shm as shm_mod
from qsentry.transport.shm import MAX_REPORT_BYTES
from tests.unit.test_shm import ShmCase, wait_until


def big_report(channels: int) -> bytes:
    """A worker REPORT of ``channels`` channels as ``qsentry.ingest.worker`` builds it (about 1 KB
    per channel: ``ChannelCounters.ingest_report`` with a probe and a decoder self-test)."""
    registry = CounterRegistry()
    chans = {}
    for i in range(channels):
        cc = registry.channel(f"cam{i:03d}")
        cc.packets, cc.frames_decoded, cc.samples, cc.dropped_no_slot = 2_160_000 + i, 2_159_990 + i, 432_000 + i, i % 5
        cc.status = "streaming"
        cc.last_error = f"SourceError: read timeout on rtsp://user:***@10.0.{i // 250}.{i % 250}/stream"
        cc.probe = {"codec": "h264", "profile": "High", "width": 1920, "height": 1080, "fps": 25.0,
                    "time_base": "1/90000", "gop": 50, "url": f"rtsp://user:***@10.0.0.{i % 250}:554/ch{i}"}
        cc.decoder_selftest = {"passed": True, "max_lag_frames": 2, "reorder_depth": 2, "packets": 100}
        chans[str(i)] = cc.ingest_report()
    return json.dumps({"worker": 0, "pid": os.getpid(), "final": False, "next_seq": {str(i): 1000 + i for i in
                       range(channels)}, "channels": chans}, separators=(",", ":")).encode()


def send_raw(producer, record: bytes) -> None:
    """Put one record on the producer's connection as it is (a misbehaving producer)."""
    with producer._lock:
        producer._sock.send(record, shm_mod._SEND_FLAGS)


def quarantined(events) -> list:
    """Infos of the quarantine events seen so far. A quarantined producer reconnects at once, so
    ``producers()`` soon shows its new connection instead."""
    return [e.info for e in events if e.kind == "quarantined"]


class LargeReportTests(ShmCase):
    def test_report_of_128_channels_reaches_the_consumer_whole(self):
        c = self.consumer()
        p = self.producer()
        self.connect(c, p)
        payload = big_report(128)
        self.assertGreater(len(payload), 2 * MAX_REPORT_BYTES, len(payload))
        self.assertTrue(p.send_report(payload))
        self.assertTrue(wait_until(lambda: (c.receive(0.005), c.producers()[0].report)[1] is not None))
        (info,) = c.producers()
        self.assertEqual(info.report, payload)
        self.assertEqual((p.stats.reports_sent, p.stats.reports_split, p.stats.reports_dropped), (1, 1, 0))
        self.assertEqual((c.stats.reports_joined, c.stats.protocol_errors, info.state), (1, 0, "active"))

    def test_report_in_several_parts(self):
        c = self.consumer()
        p = self.producer()
        self.connect(c, p)
        payload = os.urandom(150_000)  # hardly compressible: three parts
        self.assertTrue(p.send_report(payload))
        self.assertTrue(wait_until(lambda: (c.receive(0.005), c.producers()[0].report)[1] == payload))
        self.assertEqual((c.stats.reports_joined, c.stats.protocol_errors), (1, 0))

    def largest_report(self, p) -> bytes:
        """A hardly compressible report of MAX_REPORT_PARTS parts (about 900 KB), more than the
        producer's socket holds while nobody reads."""
        payload = os.urandom(15 * MAX_REPORT_BYTES)
        self.assertEqual(len(shm_mod._report_parts(payload, 1)), shm_mod.MAX_REPORT_PARTS)
        sndbuf = p._sock.getsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF)
        if sndbuf >= len(payload):  # a host with a large net.core.wmem_max: nothing would wait
            self.skipTest(f"the socket buffer ({sndbuf} bytes) holds the whole report")
        return payload

    def test_parts_wait_for_room_while_the_consumer_does_not_read(self):
        c = self.consumer()
        p = self.producer()
        self.connect(c, p)
        payload = self.largest_report(p)
        sent = []
        with mock.patch.object(shm_mod, "_REPORT_WAIT_S", 10.0, create=True):
            sender = threading.Thread(target=lambda: sent.append(p.send_report(payload)))
            sender.start()
            time.sleep(0.3)  # nobody reads meanwhile: the socket is full after about 7 parts
            arrived = wait_until(lambda: (c.receive(0.005), c.producers()[0].report)[1] == payload, 10.0)
            sender.join(10.0)
        self.assertTrue(arrived, f"the report did not arrive whole; send_report gave {sent}")
        self.assertEqual(sent, [True])
        self.assertEqual((p.stats.reports_split, p.stats.reports_dropped, p.stats.reports_too_big), (1, 0, 0))
        self.assertEqual((c.stats.reports_joined, c.stats.reports_incomplete, c.stats.protocol_errors), (1, 0, 0))

    def test_parts_without_room_in_time_give_way_to_the_next_report(self):
        c = self.consumer()
        p = self.producer()
        self.connect(c, p)
        payload = self.largest_report(p)
        with mock.patch.object(shm_mod, "_REPORT_WAIT_S", 0.2, create=True):
            t0 = time.monotonic()
            self.assertFalse(p.send_report(payload))  # nobody reads
            waited = time.monotonic() - t0
        self.assertGreaterEqual(waited, 0.2)
        self.assertEqual((p.stats.reports_dropped, p.stats.reports_too_big, p.stats.reports_sent), (1, 0, 0))
        c.receive(0.05)  # the parts that got through: an unfinished report
        self.assertTrue(p.send_report(b"small"))
        self.assertTrue(wait_until(lambda: (c.receive(0.005), c.producers()[0].report)[1] == b"small"))
        self.assertEqual((c.stats.reports_incomplete, c.stats.reports_joined, c.stats.protocol_errors), (1, 0, 0))
        self.assertEqual(c.producers()[0].state, "active")

    def test_parts_never_continue_after_the_connection_changed(self):
        """The connection ends and the next one begins while a report waits for room between two
        parts (review round 1, R1-3 mutant O): the rest of that report is dropped, never sent
        on the old socket after its end nor on the new one (the new connection would see parts
        without their beginning)."""
        c = self.consumer()
        p = self.producer()
        self.connect(c, p)
        payload = self.largest_report(p)
        old = p._sock
        new_end, peer = socket.socketpair(old.family, old.type)
        self.addCleanup(new_end.close)
        self.addCleanup(peer.close)
        sent = []
        with mock.patch.object(shm_mod, "_REPORT_WAIT_S", 10.0, create=True):
            sender = threading.Thread(target=lambda: sent.append(p.send_report(payload)))
            sender.start()
            time.sleep(0.3)  # nobody reads: the socket is full after about 7 parts, the sender waits
            with p._lock:
                p._sock = new_end  # as the connection thread does on a reconnect
            try:
                wait_until(lambda: (c.receive(0.005), not sender.is_alive())[1], 10.0)  # room again
                sender.join(10.0)
            finally:
                with p._lock:
                    p._sock = old
        self.assertEqual(sent, [False])
        self.assertEqual((p.stats.reports_dropped, p.stats.reports_split, p.stats.reports_sent), (1, 0, 0))
        with self.assertRaises(BlockingIOError):
            peer.recv(MAX_REPORT_BYTES + 64, socket.MSG_DONTWAIT)  # nothing reached the new connection
        c.receive(0.05)
        self.assertIsNone(c.producers()[0].report)  # what got through before is an unfinished report
        self.assertTrue(p.send_report(b"small"))
        self.assertTrue(wait_until(lambda: (c.receive(0.005), c.producers()[0].report)[1] == b"small"))
        self.assertEqual((c.stats.reports_incomplete, c.stats.reports_joined, c.stats.protocol_errors), (1, 0, 0))

    def test_a_report_waits_while_another_one_is_between_two_parts(self):
        """One send_report at a time (review round 1, R1-3 mutant P): while a report of 16 parts
        waits for room, a second report from another thread waits for it to finish. Sent at
        once, the second (here a plain REPORT) would either find no room and be dropped, or
        land between two parts of the first and make the consumer drop that one."""
        c = self.consumer()
        p = self.producer()
        self.connect(c, p)
        payload = self.largest_report(p)
        sent: list[tuple[str, bool]] = []
        with mock.patch.object(shm_mod, "_REPORT_WAIT_S", 10.0, create=True):
            first = threading.Thread(target=lambda: sent.append(("big", p.send_report(payload))))
            first.start()
            time.sleep(0.3)  # nobody reads: the first waits for room after about 7 parts
            second = threading.Thread(target=lambda: sent.append(("small", p.send_report(b"small"))))
            second.start()
            second.join(0.3)
            waited = second.is_alive()
            wait_until(lambda: (c.receive(0.005), c.producers()[0].report == b"small")[1], 15.0)
            first.join(10.0)
            second.join(10.0)
        self.assertTrue(waited, f"the second report did not wait for the first: {sent}")
        self.assertEqual(sent, [("big", True), ("small", True)])
        self.assertEqual(c.producers()[0].report, b"small")
        self.assertEqual((p.stats.reports_sent, p.stats.reports_split, p.stats.reports_dropped), (2, 1, 0))
        self.assertEqual((c.stats.reports_joined, c.stats.reports_incomplete, c.stats.protocol_errors), (1, 0, 0))
        self.assertEqual(c.producers()[0].state, "active")

    def test_report_too_large_even_compressed_is_counted_and_logged(self):
        c = self.consumer()
        p = self.producer()
        self.connect(c, p)
        with self.assertLogs(shm_mod.log, logging.ERROR) as logs:
            self.assertFalse(p.send_report(b" " * (shm_mod.MAX_REPORT_TOTAL_BYTES + 1)))
            self.assertFalse(p.send_report(os.urandom(shm_mod.MAX_REPORT_PARTS * MAX_REPORT_BYTES + 1000)))
        self.assertIn("too large to send", logs.output[0])
        self.assertEqual((p.stats.reports_too_big, p.stats.reports_sent, p.stats.reports_dropped), (2, 0, 0))
        self.assertTrue(p.send_report(b"small"))  # the connection is fine
        self.assertTrue(wait_until(lambda: (c.receive(0.005), c.producers()[0].report)[1] == b"small"))

    def test_unfinished_report_gives_way_to_the_next_one(self):
        c = self.consumer()
        p = self.producer()
        self.connect(c, p)
        first = shm_mod._report_parts(os.urandom(100_000), 7)
        self.assertEqual(len(first), 2)
        send_raw(p, first[0])  # its last part never comes (the socket was full)
        self.assertTrue(p.send_report(b"newer"))
        self.assertTrue(wait_until(lambda: (c.receive(0.005), c.producers()[0].report)[1] == b"newer"))
        second = shm_mod._report_parts(os.urandom(100_000), 8)
        send_raw(p, second[0])
        payload = big_report(100)
        self.assertGreater(len(payload), MAX_REPORT_BYTES)
        self.assertTrue(p.send_report(payload))  # parts again: starts over at part 0
        self.assertTrue(wait_until(lambda: (c.receive(0.005), c.producers()[0].report)[1] == payload))
        self.assertEqual((c.stats.reports_incomplete, c.stats.reports_joined, c.stats.protocol_errors), (2, 1, 0))

    def test_malformed_parts_quarantine_the_producer(self):
        parts = shm_mod._report_parts(os.urandom(100_000), 3)
        fmt = shm_mod._REPORT_PART_FMT
        cases = {
            "a later part first": parts[1],
            "not a zlib stream": fmt.pack(shm_mod._T_REPORT_PART, 1, 0, 1) + b"not zlib",
            "too many parts": fmt.pack(shm_mod._T_REPORT_PART, 1, 0, shm_mod.MAX_REPORT_PARTS + 1) + b"x",
            "index beyond count": fmt.pack(shm_mod._T_REPORT_PART, 1, 2, 2) + b"x",
            "no data": fmt.pack(shm_mod._T_REPORT_PART, 1, 0, 1),
            "another report's part": parts[0] + b"",
            # fix round 2, G07 (review point B:B-1): part 0 then part 2 of the same 3-part report: the
            # missing index 1 is a protocol error at once (the report is never joined)
            "a skipped index of the same report": b"",
        }
        three = shm_mod._report_parts(os.urandom(150_000), 9)
        self.assertEqual(len(three), 3)
        for name, record in cases.items():
            with self.subTest(name):
                events = []
                c = self.consumer(on_event=events.append)
                p = self.producer()
                self.connect(c, p)
                if name == "another report's part":
                    send_raw(p, record)
                    record = shm_mod._report_parts(os.urandom(100_000), 4)[1]
                if name == "a skipped index of the same report":
                    send_raw(p, three[0])
                    record = three[2]
                send_raw(p, record)
                self.assertTrue(wait_until(lambda: (c.receive(0.005), quarantined(events))[1]))
                (info,) = quarantined(events)
                self.assertEqual((c.stats.protocol_errors, info.report), (1, None))
                for obj in (p, c):
                    obj.close()
                    self._objs.remove(obj)


class PartialResultTests(ShmCase):
    def run_command(self, partials: int, **consumer_kw):
        self.events = []
        c = self.consumer(on_event=self.events.append, **consumer_kw)
        p = self.producer()
        self.connect(c, p)
        cmd_id = c.send_command(0, b"clip")
        got = []
        self.assertTrue(wait_until(lambda: (got.extend(p.poll_commands()), len(got) == 1)[1]))
        (cmd,) = got
        for i in range(partials):
            p.send_command_result(cmd.cmd_id, b"GENERATING %d" % i, False)
        p.send_command_result(cmd.cmd_id, b"COMPLETE", True)
        results = []
        end = time.monotonic() + 5.0
        while not any(r.final for r in results) and time.monotonic() < end:
            c.receive(0.005)
            results += c.poll_command_results()
        self.assertTrue(all(r.cmd_id == cmd_id for r in results))
        return c, results

    def test_up_to_the_bound_every_result_arrives(self):
        c, results = self.run_command(16)
        self.assertEqual([r.payload for r in results], [b"GENERATING %d" % i for i in range(16)] + [b"COMPLETE"])
        self.assertEqual((c.stats.protocol_errors, quarantined(self.events)), (0, []))

    def test_one_more_non_final_result_quarantines_the_producer(self):
        c, results = self.run_command(17)
        self.assertEqual([r.payload for r in results[:16]], [b"GENERATING %d" % i for i in range(16)])
        self.assertEqual(len(results), 17)  # 16 non-final results, then the made-up final error
        last = results[-1]
        self.assertTrue(last.final)
        self.assertIn("more than 16 non-final results", last.error)
        self.assertEqual(c.stats.protocol_errors, 1)
        self.assertTrue(wait_until(lambda: (c.receive(0.005), quarantined(self.events))[1]))

    def test_the_bound_is_a_consumer_setting(self):
        c, results = self.run_command(3, max_partial_results=2)
        self.assertEqual((len(results), results[-1].final, c.stats.protocol_errors), (3, True, 1))
        with self.assertRaises(ValueError):
            shm_mod.ShmConsumer(self.sock + "x", self.instance, (8, 8, 3), max_partial_results=-1)


if __name__ == "__main__":
    unittest.main()
