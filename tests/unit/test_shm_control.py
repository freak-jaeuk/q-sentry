"""Command channel of the shared-memory transport (protocol 3): COMMAND and COMMAND_RESULT.

The consumer (inference process) sends commands to the producer of one ingest worker and gets
results back (analysis 6.1: qs-event asks the qs-ingest worker that owns a channel to cut a clip).
Covered over real sockets and segments, in one process and with the producer or the consumer in
a separate process:

* Order, payloads at the limit, over it and empty, several results per command, the callback and
  the polling style on the producer side, a callback that raises or blocks.
* Full queues on both sides: first the socket, then the bounded queue, then refusals; everything
  accepted arrives exactly once and in order once the peer reads again, also while the
  consumer's ``receive`` is not running.
* Connection ends with commands pending (clean close, SIGKILL, quarantine, consumer close and
  SIGKILL): one error result per pending command, and never a command or a result on a later
  connection.
* Commands among heavy PUBLISH traffic (frames and drop records): frames stay byte-exact and in
  order, no deadlock.
* 10,000 commands: throughput and round trip (p50, p95), and the producer's cost per command.
* Hostile records: results for unknown, unsent, finished or another worker's commands, malformed
  results, a COMMAND sent by a producer, malformed or oversize COMMANDs sent to a producer, a
  HELLO of protocol 2 or 3 (the consumer speaks 4 since REPORT_PART).

Multi-process cases run children with ``python -m tests.unit.test_shm_control <role> <json>``
through the helpers of tests/integration/test_shm_multiproc.py.
"""

from __future__ import annotations

import os
import queue
import socket
import struct
import sys
import threading
import time
from unittest import mock

import numpy as np

import tests  # noqa: F401  (sys.path, environment)
from qsentry.common.event_types import MediaKind, MediaRequest
from qsentry.transport import shm as shm_mod
from qsentry.transport.shm import MAX_COMMAND_BYTES, Command, CommandResult, ShmConsumer, ShmProducer
from tests.integration.test_shm_multiproc import MultiProcessCase, _child_main
from tests.unit.test_shm import SHAPE, ShmCase, fill, intact, make_meta, wait_until
from tests.unit.test_shm_adversarial import FakeConsumer, FakeProducer, hello_bytes, pump_for

_MODULE = "tests.unit.test_shm_control"
SHAPE_MP = (48, 64, 3)  # the frame shape of MultiProcessCase
WELCOME = bytes((shm_mod._T_WELCOME,))
BIG = MAX_COMMAND_BYTES  # the largest payload


def clip_request(n: int, channel_idx: int = 0) -> bytes:
    """A realistic payload: the JSON of a clip request (about 330 bytes)."""
    return MediaRequest(
        request_id=f"req-{n:06d}", kind=MediaKind.CLIP, channel_id=f"cam{channel_idx:02d}", channel_idx=channel_idx,
        event_id=f"00000000-0000-4000-8000-{n:012d}", t_s=12.5 + n, pts=1_125_000 + 3600 * n,
        rel_path=f"clips/cam{channel_idx:02d}/{n:06d}.mp4", boxes=((100.0, 200.0, 180.0, 400.0),), labels=("person",),
    ).to_json()


def result_record(cmd_id: int, payload: bytes = b"", flags: int = shm_mod._RESULT_FINAL) -> bytes:
    return shm_mod._RESULT_FMT.pack(shm_mod._T_COMMAND_RESULT, flags, cmd_id) + payload


def command_record(cmd_id: int, payload: bytes = b"") -> bytes:
    return shm_mod._COMMAND_FMT.pack(shm_mod._T_COMMAND, cmd_id) + payload


def gather(consumer: ShmConsumer, until, timeout: float = 10.0, on_frame=None) -> list[CommandResult]:
    """Run the consumer's loop and collect command results until ``until(results)`` holds."""
    got: list[CommandResult] = []
    end = time.monotonic() + timeout
    while True:
        got += consumer.poll_command_results()
        if until(got):
            return got
        if time.monotonic() > end:
            raise AssertionError(f"condition not reached; {len(got)} result(s), the last: {got[-3:]}")
        f = consumer.receive(0.002)
        if f is not None:
            if on_frame is not None:
                on_frame(f)
            elif f.slot is not None:
                consumer.release(f.slot)
            f = None


def drain_socket(raw: socket.socket) -> list[bytes]:
    """Everything a fake peer's socket holds now."""
    raw.setblocking(False)
    out = []
    while True:
        try:
            data = raw.recv(70_000)
        except BlockingIOError:
            return out
        if not data:
            return out
        out.append(data)


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


class FrameCheck:
    """Checks every frame and drop record against what the producer wrote, then releases it."""

    def __init__(self, consumer: ShmConsumer, shape) -> None:
        self.consumer, self.shape = consumer, shape
        self.frames = self.drops = 0
        self.bad: list[tuple] = []
        self.last: dict[int, int] = {}

    def __call__(self, f) -> None:
        m = f.meta
        if m != make_meta(m.channel_idx, m.seq, m.channel_id, self.shape):
            self.bad.append(("metadata", m.channel_idx, m.seq))
        if self.last.get(m.channel_idx, -1) >= m.seq:
            self.bad.append(("order", m.channel_idx, m.seq))
        self.last[m.channel_idx] = m.seq
        if f.slot is None:
            self.drops += 1
            return
        if not intact(f.array, m.channel_idx, m.seq):
            self.bad.append(("content", m.channel_idx, m.seq))
        self.frames += 1
        self.consumer.release(f.slot)


def run_storm(case, consumer: ShmConsumer, check: FrameCheck, window: int = 32) -> tuple[dict, list]:
    """Commands to worker 0 (at most ``window`` without a result) while its channels publish:
    1 s of normal traffic; then the consumer stalls, the producer's socket fills up with drop
    records, and a window of commands is sent whose results find the socket full; then 1 s more.
    Returns the commands sent (cmd_id -> payload) and every result."""
    sent: dict[int, bytes] = {}
    results: list[CommandResult] = []
    count = {"sent": 0, "finals": 0}

    def take(got: list[CommandResult]) -> None:
        results.extend(got)
        count["finals"] += sum(r.final for r in got)

    def send_window() -> None:
        while len(sent) - count["finals"] < window:
            payload = clip_request(count["sent"])
            cmd_id = consumer.send_command(0, payload)
            case.assertIsNotNone(cmd_id)
            sent[cmd_id] = payload
            count["sent"] += 1

    def run(seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            send_window()
            f = consumer.receive(0.001)
            while f is not None:  # every record that is ready, so the frame check keeps up with the storm
                check(f)
                f = consumer.receive(0.0)
            take(consumer.poll_command_results())

    def settle() -> None:  # until every command sent so far has its final result
        take(gather(consumer, lambda got: count["finals"] + sum(r.final for r in got) == len(sent), on_frame=check))

    run(1.0)
    settle()
    time.sleep(0.3)  # the consumer stalls: the ring fills, then the socket with drop records
    send_window()  # their results find the producer's socket full
    time.sleep(0.2)
    run(1.0)
    settle()
    return sent, results


class ControlCase(ShmCase):
    def commands_of(self, producer: ShmProducer, n: int, timeout: float = 5.0) -> list[Command]:
        got: list[Command] = []
        self.assertTrue(wait_until(lambda: (got.extend(producer.poll_commands()), len(got) >= n)[1], timeout),
                        f"producer got {len(got)} of {n} commands")
        self.assertEqual(len(got), n)
        return got

    def fill_until_queued(self, consumer: ShmConsumer, worker: int, queued: int) -> list[int]:
        """Send maximum-size commands until ``queued`` of them wait in the consumer's queue."""
        ids = []
        while consumer.stats.commands_queued < queued:
            cmd_id = consumer.send_command(worker, bytes([len(ids) % 256]) * BIG)
            self.assertIsNotNone(cmd_id)
            ids.append(cmd_id)
            self.assertLess(len(ids), 200, "the producer's socket never filled up")
        return ids


# ---------------------------------------------------------------------------------- round trips
class RoundTripTests(ControlCase):
    def test_commands_and_results_keep_their_order(self):
        c = self.consumer()
        p = self.producer()
        self.connect(c, p)
        payloads = [clip_request(i) for i in range(50)]
        ids = [c.send_command(0, payload) for payload in payloads]
        self.assertEqual(ids, list(range(1, 51)))  # deterministic ids, counted per consumer
        cmds = self.commands_of(p, 50)
        self.assertEqual([x.payload for x in cmds], payloads)
        self.assertEqual([x.remote_id for x in cmds], ids)
        self.assertEqual(len({x.cmd_id for x in cmds}), 50)
        self.assertEqual((c.pending_commands(), c.pending_commands(0), p.open_commands()), (50, 50, 50))
        for x in cmds:
            self.assertTrue(p.send_command_result(x.cmd_id, b"done:" + x.payload[:16], True))
        results = gather(c, lambda got: len(got) == 50)
        self.assertEqual([r.cmd_id for r in results], ids)
        self.assertEqual([r.payload for r in results], [b"done:" + x[:16] for x in payloads])
        self.assertTrue(all(r.final and r.error is None and r.worker_id == 0 for r in results))
        self.assertEqual((c.pending_commands(), p.open_commands()), (0, 0))
        self.assertFalse(p.send_command_result(cmds[0].cmd_id, b"a second final result", True))
        pump_for(c, 0.05)
        self.assertEqual(c.poll_command_results(), [])
        self.assertEqual((c.stats.commands_sent, c.stats.command_results, c.stats.commands_failed,
                          c.stats.commands_refused, c.stats.commands_queued), (50, 50, 0, 0, 0))
        self.assertEqual((p.stats.commands_received, p.stats.results_sent, p.stats.results_refused), (50, 50, 1))

    def test_several_results_per_command_in_callback_style(self):
        c = self.consumer()
        jobs: list[Command] = []
        p = self.producer(on_command=jobs.append)  # the callback hands each job to this thread
        self.connect(c, p)
        clip, snapshot = c.send_command(0, b"clip"), c.send_command(0, b"snapshot")
        self.assertTrue(wait_until(lambda: len(jobs) == 2))
        self.assertEqual(p.poll_commands(), [])  # with a callback nothing waits for poll_commands
        a, b = jobs
        self.assertTrue(p.send_command_result(a.cmd_id, b"generating", False))
        self.assertTrue(p.send_command_result(b.cmd_id, b"complete", True))
        self.assertTrue(p.send_command_result(a.cmd_id, b"still generating", False))
        self.assertTrue(p.send_command_result(a.cmd_id, b"complete", True))
        self.assertFalse(p.send_command_result(a.cmd_id, b"after the final one", False))
        results = gather(c, lambda got: len(got) == 4)
        self.assertEqual([(r.cmd_id, r.payload, r.final) for r in results],
                         [(clip, b"generating", False), (snapshot, b"complete", True),
                          (clip, b"still generating", False), (clip, b"complete", True)])
        self.assertEqual((c.pending_commands(0), c.stats.command_results), (0, 4))

    def test_callback_that_answers_at_once_or_raises(self):
        c = self.consumer()
        box: list[ShmProducer] = []

        def handler(cmd: Command) -> None:
            if cmd.payload == b"boom":
                raise RuntimeError("cannot open rtsp://admin:s3cret@10.0.0.1/stream")
            box[0].send_command_result(cmd.cmd_id, cmd.payload.upper(), True)  # on the connection thread

        p = self.producer(on_command=handler)
        box.append(p)
        self.connect(c, p)
        with self.assertLogs(shm_mod.log, "ERROR"):
            ids = [c.send_command(0, x) for x in (b"one", b"boom", b"two")]
            results = gather(c, lambda got: len(got) == 3)
        self.assertEqual([(r.cmd_id, r.payload, r.final) for r in results],
                         [(ids[0], b"ONE", True), (ids[1], b"", True), (ids[2], b"TWO", True)])
        self.assertEqual([r.error is None for r in results], [True, False, True])
        self.assertIn("command handler failed: RuntimeError: cannot open rtsp://***@10.0.0.1", results[1].error)
        self.assertNotIn("s3cret", results[1].error)
        self.assertEqual((p.stats.command_errors, p.stats.commands_received, p.open_commands()), (1, 3, 0))
        self.assertTrue(p.connected)  # the handler's exception did not end the connection

    def test_payload_limits_and_empty_payloads(self):
        c = self.consumer()
        p = self.producer()
        self.connect(c, p)
        big = bytes(range(256)) * (BIG // 256) + b"x" * (BIG % 256)
        self.assertEqual(len(big), BIG)
        with self.assertRaises(ValueError):
            c.send_command(0, big + b"!")
        first, empty = c.send_command(0, big), c.send_command(0, b"")
        cmds = self.commands_of(p, 2)
        self.assertEqual([x.payload for x in cmds], [big, b""])
        with self.assertRaises(ValueError):
            p.send_command_result(cmds[0].cmd_id, big + b"!", True)
        self.assertEqual(p.open_commands(), 2)  # the oversize result left the command open
        self.assertTrue(p.send_command_result(cmds[0].cmd_id, big, True))
        self.assertTrue(p.send_command_result(cmds[1].cmd_id, b"", True))
        results = gather(c, lambda got: len(got) == 2)
        self.assertEqual([(r.cmd_id, r.payload, r.final, r.error) for r in results],
                         [(first, big, True, None), (empty, b"", True, None)])
        self.assertEqual((c.stats.commands_refused, c.stats.protocol_errors, p.stats.protocol_errors), (0, 0, 0))

    def test_unknown_workers_and_command_ids_are_refused(self):
        c = self.consumer()
        p = self.producer(worker=0)
        self.assertFalse(p.send_command_result(1, b"x", True))  # not connected, nothing open
        self.assertIsNone(c.send_command(0, b"x"))  # not connected yet
        self.connect(c, p)
        self.assertIsNone(c.send_command(5, b"x"))  # no such worker
        self.assertIsNone(c.send_command("0", b"x"))
        self.assertFalse(p.send_command_result("1", b"x", True))
        self.assertFalse(p.send_command_result([1], b"x", True))  # unhashable
        self.assertEqual((c.stats.commands_refused, p.stats.results_refused), (3, 3))
        self.assertEqual(c.stats.commands_sent, 0)

    def test_constructor_bounds_are_checked(self):
        for kw in ({"max_pending_commands": 0}, {"command_queue_bytes": BIG}, {"result_inbox_bytes": BIG - 1}):
            with self.subTest(**kw), self.assertRaises(ValueError):
                ShmConsumer(self.sock, self.instance, SHAPE, **kw)
        for kw in ({"max_open_commands": 0}, {"command_inbox_bytes": BIG - 1}, {"result_queue_bytes": BIG}):
            with self.subTest(**kw), self.assertRaises(ValueError):
                ShmProducer(self.sock, self.instance, 0, SHAPE, 2, **kw)
        self.assertEqual(os.listdir(self.tmp.name), [])  # nothing taken before the check


# ---------------------------------------------------------------------------------- connection ends
class ConnectionEndTests(ControlCase):
    def test_clean_producer_close_fails_each_pending_command_once(self):
        c = self.consumer()
        p = self.producer()
        self.connect(c, p)
        ids = [c.send_command(0, b"c%d" % i) for i in range(4)]
        cmds = self.commands_of(p, 4)
        self.assertTrue(p.send_command_result(cmds[0].cmd_id, b"done", True))
        self.assertTrue(p.send_command_result(cmds[1].cmd_id, b"generating", False))
        before = gather(c, lambda got: len(got) == 2)
        self.assertEqual([(r.cmd_id, r.final) for r in before], [(ids[0], True), (ids[1], False)])
        p.close()
        after = gather(c, lambda got: len(got) == 3)
        self.assertEqual([(r.cmd_id, r.payload, r.final, r.error) for r in after],
                         [(i, b"", True, "worker closed") for i in ids[1:]])
        self.assertEqual((c.stats.commands_failed, c.pending_commands()), (3, 0))
        self.assertIsNone(c.send_command(0, b"after the close"))
        pump_for(c, 0.05)
        self.assertEqual(c.poll_command_results(), [])

    def test_restarted_worker_never_sees_the_old_commands(self):
        c = self.consumer()
        p1 = self.producer(worker=0)
        self.connect(c, p1)
        old = [c.send_command(0, b"old%d" % i) for i in range(3)]
        self.assertTrue(wait_until(lambda: p1.open_commands() == 3))
        p1.close()
        failed = gather(c, lambda got: len(got) == 3)
        self.assertEqual([r.cmd_id for r in failed], old)
        p2 = self.producer(worker=0)
        self.connect(c, p2)
        new = c.send_command(0, b"new")
        self.assertGreater(new, max(old))  # ids go on counting per consumer
        (cmd,) = self.commands_of(p2, 1)
        self.assertEqual((cmd.remote_id, cmd.payload), (new, b"new"))
        time.sleep(0.05)
        self.assertEqual(p2.poll_commands(), [])

    def test_queued_commands_never_move_to_a_new_connection(self):
        c = self.consumer()
        fake = FakeProducer(self, worker=2)  # reads nothing: its socket fills up
        self.assertEqual(fake.connect(c)[:1], WELCOME)
        ids = self.fill_until_queued(c, 2, 2)
        self.assertEqual(c.pending_commands(2), len(ids))
        fake.raw.close()  # the worker dies with commands in its socket and in the consumer's queue
        fake.raw = None
        failed = gather(c, lambda got: len(got) == len(ids))
        self.assertEqual([r.cmd_id for r in failed], ids)
        self.assertTrue(all(r.final and r.payload == b"" and r.error.startswith("worker lost: ") for r in failed))
        self.assertEqual((c.pending_commands(), c.stats.commands_failed), (0, len(ids)))
        self.assertEqual(fake.connect(c)[:1], WELCOME)  # the same worker, a new connection
        new = c.send_command(2, b"new")
        fake.raw.settimeout(2.0)
        self.assertEqual(fake.raw.recv(70_000), command_record(new, b"new"))
        time.sleep(0.05)
        self.assertEqual(drain_socket(fake.raw), [])  # nothing of the old connection follows

    def test_consumer_restart_never_lets_an_old_result_answer_a_new_command(self):
        c1 = self.consumer()
        p = self.producer()
        self.connect(c1, p)
        old_ids = [c1.send_command(0, b"old%d" % i) for i in range(3)]
        old = self.commands_of(p, 3)
        c1.close()
        self.assertEqual([(r.cmd_id, r.final, r.error) for r in c1.poll_command_results()],
                         [(i, True, "consumer closed") for i in old_ids])
        self.assertEqual(c1.stats.commands_failed, 3)
        self.assertIsNone(c1.send_command(0, b"after close"))
        self.assertTrue(wait_until(lambda: not p.connected))
        self.assertEqual((p.open_commands(), p.stats.commands_abandoned), (0, 3))
        self.assertFalse(p.send_command_result(old[0].cmd_id, b"late", True))
        self.assertFalse(p.command_open(old[0].cmd_id))  # not a full queue: the caller gives up
        self.assertFalse(p.command_open([1]))
        c2 = self.consumer()
        self.connect(c2, p)
        new_id = c2.send_command(0, b"new")
        self.assertEqual(new_id, old_ids[0])  # a restarted consumer counts from 1 again ...
        (new,) = self.commands_of(p, 1)
        self.assertNotIn(new.cmd_id, [x.cmd_id for x in old])  # ... but the producer's ids never repeat
        self.assertFalse(p.send_command_result(old[0].cmd_id, b"late answer to the old command 1", True))
        self.assertTrue(p.send_command_result(new.cmd_id, b"fresh", True))
        results = gather(c2, lambda got: len(got) == 1)
        self.assertEqual([(r.cmd_id, r.payload, r.error) for r in results], [(new_id, b"fresh", None)])
        pump_for(c2, 0.05)
        self.assertEqual((c2.poll_command_results(), c2.stats.command_results_unknown), ([], 0))
        self.assertEqual(p.stats.results_refused, 2)


# ---------------------------------------------------------------------------------- full queues
class QueueTests(ControlCase):
    def test_consumer_queue_while_the_producer_reads_nothing(self):
        record = shm_mod._COMMAND_FMT.size + BIG
        c = self.consumer(command_queue_bytes=3 * record)
        fake = FakeProducer(self, worker=2)
        self.assertEqual(fake.connect(c)[:1], WELCOME)
        payloads, ids = [], []
        while True:
            payload = bytes([len(payloads) % 256]) * BIG
            cmd_id = c.send_command(2, payload)
            if cmd_id is None:
                break
            payloads.append(payload)
            ids.append(cmd_id)
            self.assertLess(len(ids), 200, "the socket never filled up")
        in_socket = c.stats.commands_sent
        self.assertGreater(in_socket, 0)
        self.assertEqual((c.stats.commands_queued, len(ids), c.stats.commands_refused), (3, in_socket + 3, 1))
        self.assertIsNone(c.send_command(2, b"small"))  # it would have to wait behind the full queue
        self.assertEqual(c.pending_commands(2), len(ids))
        got = drain_socket(fake.raw)
        self.assertEqual(len(got), in_socket)
        self.assertEqual(c.poll_command_results(), [])  # retries the queue: no receive() needed
        got += drain_socket(fake.raw)
        self.assertEqual(got, [command_record(i, x) for i, x in zip(ids, payloads)])  # all, in order
        self.assertEqual(c.stats.commands_sent, len(ids))

        # Again; this time receive() (its housekeeping) and then a new send_command retry the queue.
        more = self.fill_until_queued(c, 2, 4)  # 3 queued before + this round's
        got = drain_socket(fake.raw)
        pump_for(c, 0.08)
        got += drain_socket(fake.raw)
        extra = c.send_command(2, b"after")
        got += drain_socket(fake.raw)
        self.assertEqual([struct.unpack_from("<BQ", d)[1] for d in got], more + [extra])
        for cmd_id in ids + more + [extra]:
            fake.raw.send(result_record(cmd_id, b"r%d" % cmd_id))
        results = gather(c, lambda got: len(got) == len(ids + more) + 1)
        self.assertEqual([(r.cmd_id, r.payload) for r in results], [(i, b"r%d" % i) for i in ids + more + [extra]])
        self.assertEqual((c.pending_commands(), c.stats.command_results_unknown), (0, 0))

    def test_producer_queue_while_the_consumer_reads_nothing(self):
        record = shm_mod._RESULT_FMT.size + BIG
        c = self.consumer()
        p = self.producer(result_queue_bytes=2 * record)
        self.connect(c, p)
        cmd_id = c.send_command(0, b"clip")
        (cmd,) = self.commands_of(p, 1)
        accepted = []
        for i in range(200):  # nobody runs receive(): the socket fills, then the producer's queue
            if not p.send_command_result(cmd.cmd_id, bytes([i]) * BIG, False):
                break
            accepted.append(i)
        self.assertEqual((p.stats.result_retries, p.stats.results_refused), (2, 1))
        self.assertEqual(len(accepted), p.stats.results_sent + 2)
        self.assertFalse(p.send_command_result(cmd.cmd_id, b"complete", True))  # no room for the final one ...
        self.assertTrue(p.command_open(cmd.cmd_id))  # ... so the command stays open and the caller tries again
        self.assertEqual(p.open_commands(), 1)
        # The consumer reads again. The producer's connection thread sends its two queued results by
        # itself (receive timeout); nothing else happens on the producer side meanwhile.
        results = gather(c, lambda got: len(got) == len(accepted))
        self.assertEqual([r.payload for r in results], [bytes([i]) * BIG for i in accepted])
        self.assertTrue(all(r.cmd_id == cmd_id and not r.final for r in results))
        self.assertTrue(p.send_command_result(cmd.cmd_id, b"complete", True))
        self.assertFalse(p.command_open(cmd.cmd_id))
        (last,) = gather(c, lambda got: len(got) == 1)
        self.assertEqual((last.payload, last.final), (b"complete", True))
        self.assertEqual((p.stats.results_sent, p.stats.results_refused, c.stats.command_results),
                         (len(accepted) + 1, 2, len(accepted) + 1))

    def test_blocked_command_handler_stalls_only_until_it_returns(self):
        gate = threading.Event()
        seen: list[Command] = []

        def handler(cmd: Command) -> None:
            seen.append(cmd)
            if len(seen) == 1:
                gate.wait(10)  # a handler bug: it blocks the producer's connection thread

        c = self.consumer()
        p = self.producer(n_slots=2, on_command=handler)
        self.connect(c, p)
        first = c.send_command(0, b"blocks")
        try:
            self.assertTrue(wait_until(lambda: len(seen) == 1))
            self.send(p, 0, 0)
            self.send(p, 0, 1)
            for _ in range(2):
                f = c.receive(1.0)
                c.release(f.slot)
            del f
            time.sleep(0.1)
            self.assertEqual(p.free_slots(), 0)  # the RELEASE records wait behind the blocked handler
            ids = self.fill_until_queued(c, 0, 2)  # commands still go into the socket, then the queue
        finally:
            gate.set()
        self.assertTrue(wait_until(lambda: (c.receive(0.005), len(seen) == 1 + len(ids))[1]))
        self.assertEqual([x.remote_id for x in seen], [first] + ids)
        self.assertEqual([x.payload[:1] for x in seen[1:]], [bytes([i % 256]) for i in range(len(ids))])
        self.assertTrue(wait_until(lambda: p.free_slots() == 2))
        self.assertEqual((p.stats.released, c.stats.commands_refused), (2, 0))

    def test_bounds_on_both_sides(self):
        c = self.consumer(max_pending_commands=4, result_inbox_bytes=BIG + 1000)
        p = self.producer(max_open_commands=3, command_inbox_bytes=BIG)
        self.connect(c, p)
        ids = [c.send_command(0, x) for x in (b"a", b"b", b"c", b"d")]
        self.assertIsNone(c.send_command(0, b"e"))  # the consumer: at most 4 pending per producer
        (refused,) = gather(c, lambda got: len(got) == 1)  # the producer: at most 3 open
        self.assertEqual((refused.cmd_id, refused.final, refused.payload), (ids[3], True, b""))
        self.assertIn("has 3 commands open", refused.error)
        cmds = p.poll_commands()
        self.assertEqual([x.payload for x in cmds], [b"a", b"b", b"c"])
        self.assertEqual((p.stats.commands_received, p.stats.commands_refused, c.stats.commands_refused), (3, 1, 1))
        for x in cmds:
            p.send_command_result(x.cmd_id, b"", True)
        gather(c, lambda got: len(got) == 3)
        # The producer's inbox: payloads waiting for poll_commands take at most BIG bytes.
        first, second = c.send_command(0, b"1" * 40_000), c.send_command(0, b"2" * 40_000)
        (full,) = gather(c, lambda got: len(got) == 1)
        self.assertEqual(full.cmd_id, second)
        self.assertIn("command inbox full", full.error)
        (one,) = self.commands_of(p, 1)
        third = c.send_command(0, b"3" * 40_000)  # room again after poll_commands
        (three,) = self.commands_of(p, 1)
        self.assertEqual((one.remote_id, three.remote_id), (first, third))
        # The consumer's inbox: result payloads not yet polled take at most BIG + 1000 bytes.
        done = c.stats.command_results
        self.assertTrue(p.send_command_result(one.cmd_id, b"x" * 40_000, False))
        self.assertTrue(p.send_command_result(one.cmd_id, b"y" * 40_000, False))  # dropped
        self.assertTrue(p.send_command_result(one.cmd_id, b"z" * 40_000, True))  # becomes an error
        self.assertTrue(p.send_command_result(three.cmd_id, b"", True))  # empty: always fits
        self.assertTrue(wait_until(lambda: (c.receive(0.005), c.stats.command_results == done + 4)[1]))
        self.assertEqual([(r.cmd_id, r.payload[:1], r.final, r.error) for r in c.poll_command_results()],
                         [(first, b"x", False, None),
                          (first, b"", True, "result dropped: the consumer's result inbox is full"),
                          (third, b"", True, None)])
        self.assertEqual((c.stats.command_results_dropped, c.pending_commands(), p.open_commands()), (2, 0, 0))


# ---------------------------------------------------------------------------------- traffic
class TrafficTests(ControlCase):
    def test_commands_among_a_publish_storm(self):
        """Four channel threads publish as fast as the ring allows and send a drop record whenever
        it is full (live mode), so frames, drop records, RELEASEs, commands and results share the
        sockets; the producer's handler echoes every command at once."""
        c = self.consumer()
        box: list[ShmProducer] = []
        p = self.producer(n_slots=8, on_command=lambda cmd: box[0].send_command_result(cmd.cmd_id, cmd.payload, True))
        box.append(p)
        self.connect(c, p)
        stop = threading.Event()
        errors: list[str] = []

        def channel(idx: int) -> None:
            seq = 0
            try:
                while not stop.is_set():
                    lease = p.acquire()
                    if lease is None:
                        p.publish_drop(make_meta(idx, seq))  # the sample keeps its number
                    else:
                        fill(lease.array, idx, seq)
                        p.publish(lease, make_meta(idx, seq))
                    seq += 1
                    time.sleep(0.0001)
            except Exception as exc:  # pragma: no cover - reported below
                errors.append(repr(exc))

        threads = [threading.Thread(target=channel, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        check = FrameCheck(c, SHAPE)
        try:
            sent, results = run_storm(self, c, check)
        finally:
            stop.set()
            for t in threads:
                t.join(5)
        pump_for(c, 0.05, check)
        self.assertEqual((errors, check.bad), ([], []))
        self.assertEqual([r.cmd_id for r in results], sorted(sent))  # one final result each, in order
        self.assertTrue(all(r.final and r.error is None and r.payload == sent[r.cmd_id] for r in results))
        self.assertGreater(check.frames, 500)
        self.assertGreater(len(sent), 500)
        st = p.stats
        self.assertGreater(st.drop_records_lost + st.dropped_socket_full, 0)  # the socket was full ...
        self.assertGreater(st.result_retries, 0)  # ... and results waited in the producer's queue
        self.assertEqual((c.stats.protocol_errors, c.stats.publish_gaps, c.stats.command_results_unknown,
                          c.stats.commands_failed, c.stats.commands_refused, st.results_refused), (0, 0, 0, 0, 0, 0))
        print(f"\nshm commands among a publish storm (1 process): {len(sent)} commands, {check.frames} frames, "
              f"{check.drops} drop records in 2.5 s; producer: socket full {st.dropped_socket_full}, drop records "
              f"lost {st.drop_records_lost}, results queued {st.result_retries}; consumer: commands queued "
              f"{c.stats.commands_queued}", file=sys.stderr)


# ---------------------------------------------------------------------------------- hostile peers
class HostileTests(ControlCase):
    def test_results_for_commands_the_connection_does_not_have_open(self):
        c = self.consumer()
        fake = FakeProducer(self, worker=3)
        real = self.producer(worker=4)
        self.assertEqual(fake.connect(c)[:1], WELCOME)
        self.connect(c, real)
        mine = c.send_command(3, b"for the fake worker")
        theirs = c.send_command(4, b"for the real worker")
        self.assertTrue(wait_until(lambda: real.open_commands() == 1))
        for record in (result_record(999), result_record(0), result_record(theirs, b"forged"),
                       result_record(mine + 100), result_record(mine, b"genuine", 0), result_record(mine, b"done"),
                       result_record(mine, b"a second final"), result_record(mine, b"after the final", 0)):
            fake.raw.send(record)
        got = gather(c, lambda got: len(got) == 2)
        pump_for(c, 0.05)
        got += c.poll_command_results()
        self.assertEqual([(r.worker_id, r.cmd_id, r.payload, r.final) for r in got],
                         [(3, mine, b"genuine", False), (3, mine, b"done", True)])
        self.assertEqual((c.stats.command_results_unknown, c.stats.protocol_errors), (6, 0))
        self.assertEqual(c.pending_commands(4), 1)  # the forged result did not end the other worker's command
        (cmd,) = real.poll_commands()
        self.assertTrue(real.send_command_result(cmd.cmd_id, b"real answer", True))
        (answer,) = gather(c, lambda got: len(got) == 1)
        self.assertEqual((answer.worker_id, answer.cmd_id, answer.payload), (4, theirs, b"real answer"))
        self.assertEqual(sorted(i.state for i in c.producers()), ["active", "active"])

    def test_result_for_a_command_not_sent_yet_is_ignored(self):
        c = self.consumer()
        fake = FakeProducer(self, worker=2)
        self.assertEqual(fake.connect(c)[:1], WELCOME)
        ids = self.fill_until_queued(c, 2, 1)
        queued = ids[-1]  # still in the consumer's queue: the producer cannot know it yet
        fake.raw.send(result_record(queued, b"guessed"))
        pump_for(c, 0.05)
        self.assertEqual((c.poll_command_results(), c.stats.command_results_unknown), ([], 1))
        got = drain_socket(fake.raw)
        c.poll_command_results()  # sends the queued one
        got += drain_socket(fake.raw)
        self.assertEqual([struct.unpack_from("<BQ", d)[1] for d in got], ids)
        fake.raw.send(result_record(queued, b"now it may"))
        (r,) = gather(c, lambda got: len(got) == 1)
        self.assertEqual((r.cmd_id, r.payload), (queued, b"now it may"))

    def test_malformed_results_and_a_command_from_a_producer_quarantine(self):
        events = []
        c = self.consumer(on_event=events.append)
        p = self.producer(n_slots=4, reconnect_max_s=0.05)
        bad_records = {
            "COMMAND from a producer": command_record(1, b"cut a clip"),
            "result too short": bytes((shm_mod._T_COMMAND_RESULT, shm_mod._RESULT_FINAL)),
            "unknown result flag": result_record(1, flags=0x05),
            "error without final": result_record(1, b"reason", flags=shm_mod._RESULT_ERROR),
            "result larger than a record": result_record(1, b"r" * 70_000),
        }
        seq = 0
        for what, bad in bad_records.items():
            with self.subTest(what=what):
                self.connect(c, p)
                n_events = len(events)
                self.send(p, 0, seq)
                held = c.receive(1.0)
                cmd_id = c.send_command(0, b"pending")
                (cmd,) = self.commands_of(p, 1)
                p._sock.send(bad)
                (failed,) = gather(c, lambda got: len(got) == 1)
                self.assertEqual([e.kind for e in events[n_events:]], ["quarantined"])
                self.assertEqual((failed.cmd_id, failed.final, failed.payload), (cmd_id, True, b""))
                self.assertTrue(failed.error.startswith("worker quarantined: "), failed.error)
                # The socket stays open while `held` is out; a late result goes into a socket nobody reads.
                self.assertTrue(p.connected)
                self.assertTrue(p.send_command_result(cmd.cmd_id, b"late", True))
                self.assertTrue(intact(held.array, 0, seq))
                disconnects = p.stats.disconnects
                c.release(held.slot)
                del held
                self.assertTrue(wait_until(lambda: (c.receive(0.005), p.stats.disconnects > disconnects)[1]))
                self.assertEqual(c.poll_command_results(), [])  # exactly one final result: the error
                seq += 1
        self.connect(c, p)
        cmd_id = c.send_command(0, b"fresh")
        (cmd,) = self.commands_of(p, 1)
        self.assertEqual(cmd.remote_id, cmd_id)
        p.send_command_result(cmd.cmd_id, b"ok", True)
        (r,) = gather(c, lambda got: len(got) == 1)
        self.assertEqual((r.cmd_id, r.payload), (cmd_id, b"ok"))
        self.assertEqual((c.stats.protocol_errors, c.stats.command_results_unknown), (len(bad_records), 0))

    def test_malformed_records_from_a_consumer_reach_no_handler(self):
        fake = FakeConsumer(self)
        got: list[Command] = []
        p = self.producer(n_slots=2, on_command=got.append)
        conn, hello = fake.accept()
        self.assertEqual(hello, p._hello)
        fake.welcome(conn)
        self.assertTrue(p.wait_connected(2))
        for record in (bytes((shm_mod._T_COMMAND, 1, 2)),  # too short for a command id
                       result_record(7, b"a result sent by a consumer"),
                       command_record(8, b"x" * 70_000)):  # larger than a record
            conn.send(record)
        conn.send(command_record(9))  # an empty payload is valid
        self.assertTrue(wait_until(lambda: len(got) == 1))
        self.assertEqual((got[0].remote_id, got[0].payload), (9, b""))
        self.assertEqual((p.stats.protocol_errors, p.stats.commands_received), (3, 1))
        self.assertTrue(p.connected)
        self.assertTrue(p.send_command_result(got[0].cmd_id, b"", True))
        self.assertEqual(conn.recv(100), result_record(9))

    def test_hello_of_protocol_2_is_rejected_with_a_reason(self):
        speaks = f"consumer speaks {shm_mod.PROTOCOL_VERSION}"
        c = self.consumer()
        fake = FakeProducer(self, worker=1)
        reply = fake.connect(c, hello_bytes(**fake.fields(version=2)))
        self.assertEqual(reply[:1], bytes((shm_mod._T_REJECT,)))
        self.assertIn(f"protocol version 2, {speaks}".encode(), reply)
        with mock.patch.object(shm_mod, "PROTOCOL_VERSION", 2):  # an ingest worker of an older release
            old = self.producer(worker=5)
        self.assertTrue(wait_until(lambda: (c.receive(0.005), "protocol version 2" in (old.last_error or ""))[1]))
        self.assertFalse(old.connected)
        self.assertIn(f"rejected by consumer: protocol version 2, {speaks}", old.last_error)
        self.assertIn("same release", old.last_error)
        self.assertGreaterEqual(old.stats.rejects, 1)
        self.assertEqual((c.stats.rejected >= 2, c.stats.producers_connected), (True, 0))

    def test_hello_of_protocol_3_is_rejected_with_a_reason(self):
        """Protocol 4 added REPORT_PART (large reports in parts, P2R-09). A worker of the release
        before speaks protocol 3: it would send what a newer consumer does not expect, and a
        newer worker's REPORT_PART would make an older consumer quarantine it."""
        c = self.consumer()
        fake = FakeProducer(self, worker=1)
        reply = fake.connect(c, hello_bytes(**fake.fields(version=3)))
        self.assertEqual(reply[:1], bytes((shm_mod._T_REJECT,)), "a protocol 3 HELLO was accepted")
        self.assertIn(f"protocol version 3, consumer speaks {shm_mod.PROTOCOL_VERSION}".encode(), reply)
        self.assertEqual((c.stats.rejected, c.stats.producers_connected), (1, 0))


# ---------------------------------------------------------------------------------- child roles
def _role_cmd_producer(cfg, commands, emit):
    """A producer process. ``answer`` "echo": its handler answers every command at once with the
    payload; "hold": it keeps them until the test says how to answer. On "go" channel threads
    publish frames, and drop records whenever the ring is full, until "close"."""
    shape = tuple(cfg["shape"])
    echo = cfg.get("answer", "echo") == "echo"
    lock = threading.Lock()
    held: dict[int, Command] = {}
    received: list = []
    box: list[ShmProducer] = []

    def on_command(cmd: Command) -> None:
        if echo:
            box[0].send_command_result(cmd.cmd_id, cmd.payload, True)
            return
        with lock:
            held[cmd.remote_id] = cmd
            received.append([cmd.remote_id, cmd.cmd_id, cmd.payload.decode("latin-1")])

    producer = ShmProducer(cfg["socket"], cfg["instance"], cfg["worker"], shape, cfg["n_slots"], reconnect_max_s=0.1,
                           on_command=on_command)
    box.append(producer)
    clock = time.pthread_getcpuclockid(producer._thread.ident)
    emit({"ready": True, "pid": os.getpid(), "segment": producer.segment_name, "generation": producer.generation,
          "stale_unlinked": producer.stale_unlinked})
    stop = threading.Event()
    threads: list[threading.Thread] = []

    def run(idx: int, cid: str) -> None:
        seq = 0
        while not stop.is_set():
            lease = producer.acquire()
            if lease is None:
                producer.publish_drop(make_meta(idx, seq, cid, shape))
            else:
                fill(lease.array, idx, seq)
                producer.publish(lease, make_meta(idx, seq, cid, shape))
            seq += 1
            time.sleep(cfg.get("interval_s", 0.0005))

    try:
        while True:
            cmd = commands.get()
            op = cmd["op"]
            if op == "go":
                threads = [threading.Thread(target=run, args=(int(i), str(c)), daemon=True) for i, c in cfg["channels"]]
                for t in threads:
                    t.start()
                emit({"started": True})
            elif op == "received":
                with lock:
                    emit({"received": list(received)})
            elif op == "answer":
                answered = []
                for remote, payload, final in cmd["answers"]:
                    with lock:
                        c = held.get(remote)
                    answered.append(c is not None and producer.send_command_result(c.cmd_id, payload.encode(), final))
                emit({"answered": answered})
            elif op == "cpu":
                emit({"conn_thread_ns": time.clock_gettime_ns(clock), "stats": producer.stats.as_dict()})
            elif op in ("close", "eof"):
                stop.set()
                for t in threads:
                    t.join(5)
                producer.close()
                emit({"closed": True, "stats": producer.stats.as_dict()})
                return
    finally:
        stop.set()
        producer.close()


def _role_cmd_consumer(cfg, commands, emit):
    """A consumer process: sends the commands the test gives it and reports the results."""
    consumer = ShmConsumer(cfg["socket"], cfg["instance"], tuple(cfg["shape"]))
    results: list[CommandResult] = []
    emit({"ready": True, "pid": os.getpid()})
    try:
        while True:
            try:
                cmd = commands.get_nowait()
            except queue.Empty:
                cmd = None
            if cmd is not None:
                op = cmd["op"]
                if op == "send":
                    emit({"ids": [consumer.send_command(int(cmd["worker"]), x.encode()) for x in cmd["payloads"]]})
                elif op == "results":
                    emit({"results": [[r.worker_id, r.cmd_id, r.payload.decode("latin-1"), r.final, r.error]
                                      for r in results], "stats": consumer.stats.as_dict(),
                          "active": [i.worker_id for i in consumer.producers() if i.state == "active"]})
                    results = []
                elif op in ("close", "eof"):
                    consumer.close()
                    emit({"closed": True, "stats": consumer.stats.as_dict()})
                    return
            f = consumer.receive(0.005)
            if f is not None and f.slot is not None:
                consumer.release(f.slot)
            f = None
            results += consumer.poll_command_results()
    finally:
        consumer.close()


_ROLES = {"cmd_producer": _role_cmd_producer, "cmd_consumer": _role_cmd_consumer}


# ---------------------------------------------------------------------------------- multi-process
class MultiProcessControlTests(MultiProcessCase):
    def received(self, child, n: int, timeout: float = 5.0) -> list:
        end = time.monotonic() + timeout
        while True:
            got = child.call("received")["received"]
            if len(got) >= n or time.monotonic() > end:
                self.assertEqual(len(got), n, got)
                return got
            time.sleep(0.01)

    def test_producer_killed_with_commands_pending(self):
        c = self.consumer()
        check = FrameCheck(c, SHAPE_MP)
        child = self.start("cmd_producer", module=_MODULE, worker=0, n_slots=8, answer="hold",
                           channels=[[0, "cam00"], [1, "cam01"]], interval_s=0.0005)
        first = child.message(15)
        self.pump_until(c, lambda: c.n_slots == 8, 10)
        child.call("go")  # frames flow throughout
        ids = [c.send_command(0, clip_request(i)) for i in range(5)]
        self.assertEqual([r[0] for r in self.received(child, 5)], ids)
        answered = child.call("answer", answers=[[ids[0], "complete 0", True], [ids[1], "complete 1", True],
                                                  [ids[2], "generating 2", False]])["answered"]
        self.assertEqual(answered, [True, True, True])
        before = gather(c, lambda got: len(got) == 3, on_frame=check)
        self.assertEqual([(r.cmd_id, r.payload, r.final) for r in before],
                         [(ids[0], b"complete 0", True), (ids[1], b"complete 1", True),
                          (ids[2], b"generating 2", False)])
        pump_for(c, 0.2, check)
        child.kill()  # SIGKILL while its channel threads publish
        after = gather(c, lambda got: len(got) == 3, on_frame=check)
        self.assertEqual([r.cmd_id for r in after], ids[2:])
        self.assertTrue(all(r.final and r.payload == b"" and r.error.startswith("worker lost: ") for r in after))
        pump_for(c, 0.1, check)
        self.assertEqual(c.poll_command_results(), [])
        self.assertEqual((c.stats.commands_failed, c.pending_commands(), check.bad), (3, 0, []))
        self.assertGreater(check.frames, 20)

        child2 = self.start("cmd_producer", module=_MODULE, worker=0, n_slots=8, answer="hold", channels=[])
        second = child2.message(15)
        self.assertEqual(second["stale_unlinked"], [first["segment"]])
        self.pump_until(c, lambda: c.n_slots == 8, 10, check)
        new = c.send_command(0, b"after the restart")
        self.assertEqual(self.received(child2, 1), [[new, 1, "after the restart"]])  # no old command
        self.assertEqual(child2.call("answer", answers=[[new, "done", True]])["answered"], [True])
        (r,) = gather(c, lambda got: len(got) == 1, on_frame=check)
        self.assertEqual((r.cmd_id, r.payload, r.final, r.error), (new, b"done", True, None))
        self.assertTrue(child2.call("close", pump=lambda: c.receive(0.002))["closed"])
        self.assertEqual((c.stats.protocol_errors, c.stats.command_results_unknown, check.bad), (0, 0, []))

    def test_consumer_killed_and_restarted(self):
        c1 = self.start("cmd_consumer", module=_MODULE)
        c1.message(15)
        got: list[Command] = []
        p = self.producer(on_command=got.append)
        self.assertTrue(p.wait_connected(10))
        self.assertEqual(c1.call("send", worker=0, payloads=["a", "b", "c"])["ids"], [1, 2, 3])
        self.assertTrue(wait_until(lambda: len(got) == 3))
        self.assertTrue(p.send_command_result(got[0].cmd_id, b"A", True))
        self.assertTrue(wait_until(lambda: c1.call("results")["stats"]["command_results"] == 1))
        c1.kill()
        self.assertTrue(wait_until(lambda: not p.connected, 5))
        self.assertEqual((p.open_commands(), p.stats.commands_abandoned), (0, 2))
        self.assertFalse(p.send_command_result(got[1].cmd_id, b"B", True))  # its consumer is gone

        c2 = self.start("cmd_consumer", module=_MODULE)
        c2.message(15)
        self.assertTrue(p.wait_connected(10))
        self.assertEqual(c2.call("send", worker=0, payloads=["d", "e"])["ids"], [1, 2])  # counts from 1 again
        self.assertTrue(wait_until(lambda: len(got) == 5))
        old, new = got[:3], got[3:]
        self.assertEqual([x.remote_id for x in new], [1, 2])
        self.assertTrue({x.cmd_id for x in new}.isdisjoint(x.cmd_id for x in old))
        self.assertFalse(p.send_command_result(old[1].cmd_id, b"late B", True))  # would look like an answer to d
        self.assertFalse(p.send_command_result(old[2].cmd_id, b"late C", False))
        for x in new:
            self.assertTrue(p.send_command_result(x.cmd_id, x.payload.upper(), True))
        results: list = []
        end = time.monotonic() + 5
        while len(results) < 2 and time.monotonic() < end:
            reply = c2.call("results")
            results += reply["results"]
        self.assertEqual(results, [[0, 1, "D", True, None], [0, 2, "E", True, None]])
        self.assertEqual(reply["stats"]["command_results_unknown"], 0)
        self.assertEqual(p.stats.results_refused, 3)
        p.close()
        c2.call("close")

    def test_commands_among_a_publish_storm_across_processes(self):
        c = self.consumer()
        check = FrameCheck(c, SHAPE_MP)
        child = self.start("cmd_producer", module=_MODULE, worker=0, n_slots=8, answer="echo",
                           channels=[[i, f"cam{i:02d}"] for i in range(4)], interval_s=0.0005)
        child.message(15)
        self.pump_until(c, lambda: c.n_slots == 8, 10)
        child.call("go")
        sent, results = run_storm(self, c, check)
        closed = child.call("close", pump=lambda: pump_for(c, 0.002, check))
        self.assertEqual(check.bad, [])
        self.assertEqual([r.cmd_id for r in results], sorted(sent))  # one final result each, in order
        self.assertTrue(all(r.final and r.error is None and r.payload == sent[r.cmd_id] for r in results))
        self.assertGreater(check.frames, 1000)
        self.assertGreater(len(sent), 1000)
        st = closed["stats"]
        self.assertEqual((st["commands_received"], st["results_sent"], st["results_refused"]),
                         (len(sent), len(sent), 0))
        self.assertGreater(st["drop_records_lost"] + st["dropped_socket_full"], 0)  # the socket was full ...
        self.assertGreater(st["result_retries"], 0)  # ... and results waited in the producer's queue
        self.assertEqual((c.stats.protocol_errors, c.stats.publish_gaps, c.stats.command_results_unknown,
                          c.stats.commands_failed, c.stats.commands_refused), (0, 0, 0, 0, 0))
        print(f"\nshm commands among a publish storm (2 processes): {len(sent)} commands, {check.frames} frames, "
              f"{check.drops} drop records in 2.5 s; producer: socket full {st['dropped_socket_full']}, drop records "
              f"lost {st['drop_records_lost']}, results queued {st['result_retries']}; consumer: commands queued "
              f"{c.stats.commands_queued}", file=sys.stderr)

    def test_ten_thousand_commands(self):
        """Round trip one at a time and throughput with 64 in flight, across processes; the consumer
        spins on receive(0) so that the numbers are the transport's, not a polling period's.

        On a single allowed CPU a consumer that only spins keeps the producer process off that CPU
        until the scheduler preempts it, so every round trip took one time slice (p50 about
        11,000 us, the same on the base tree) and measured the scheduler, not the transport. There
        the consumer gives the CPU up after each empty poll (``os.sched_yield``), so the producer's
        connection thread answers at once; with two or more CPUs it spins as before."""
        n = 10_000
        give_up_cpu = len(os.sched_getaffinity(0)) < 2
        c = self.consumer()
        child = self.start("cmd_producer", module=_MODULE, worker=0, n_slots=4, answer="echo", channels=[])
        child.message(15)
        self.pump_until(c, lambda: c.n_slots == 4, 10)
        payload = clip_request(1)
        cpu0 = child.call("cpu")["conn_thread_ns"]
        rtt_us = []
        for _ in range(n):
            t0 = time.perf_counter_ns()
            cmd_id = c.send_command(0, payload)
            got: list[CommandResult] = []
            while not got:
                c.receive(0.0)
                got = c.poll_command_results()
                if not got and give_up_cpu:
                    os.sched_yield()
            rtt_us.append((time.perf_counter_ns() - t0) / 1e3)
            self.assertEqual(got, [CommandResult(0, cmd_id, payload, True, None)])
        cpu1 = child.call("cpu")["conn_thread_ns"]
        window, sent, done = 64, 0, 0
        expected: list[int] = []
        send_ns = read_ns = 0  # consumer thread CPU in send_command, and in the calls that took results in
        t0 = time.perf_counter()
        while done < n:
            a = time.thread_time_ns()
            while sent < n and sent - done < window:
                expected.append(c.send_command(0, payload))
                sent += 1
            b = time.thread_time_ns()
            c.receive(0.0)
            results = c.poll_command_results()
            send_ns += b - a
            if results:
                read_ns += time.thread_time_ns() - b
            elif give_up_cpu:
                os.sched_yield()
            for r in results:
                self.assertEqual((r.cmd_id, r.final, r.payload), (expected[done], True, payload))
                done += 1
        elapsed = time.perf_counter() - t0
        cpu2 = child.call("cpu")
        time.sleep(3.0)  # idle: the producer's connection thread only wakes for its receive timeout
        cpu3 = child.call("cpu")["conn_thread_ns"]
        self.assertEqual((c.stats.commands_sent, c.stats.command_results), (2 * n, 2 * n))
        self.assertEqual((c.stats.commands_refused, c.stats.commands_queued, c.stats.commands_failed), (0, 0, 0))
        self.assertEqual(cpu2["stats"]["results_sent"], 2 * n)
        p50, p95, p99 = (percentile(rtt_us, q) for q in (50, 95, 99))
        rate = n / elapsed
        idle_us_per_s = (cpu3 - cpu2["conn_thread_ns"]) / 3e3  # over about 3 s
        print(f"\nshm commands, 2 processes, {len(payload)}-byte payload, echo in the producer's handler: "
              f"round trip one at a time p50 {p50:.0f} us, p95 {p95:.0f} us, p99 {p99:.0f} us, max "
              f"{max(rtt_us):.0f} us (command #{int(np.argmax(rtt_us))} of {n}); {rate:,.0f} commands/s with "
              f"{window} in flight "
              f"({n} commands); CPU per command: consumer send_command {send_ns / n / 1e3:.1f} us, taking the "
              f"result in {read_ns / n / 1e3:.1f} us, producer connection thread {(cpu1 - cpu0) / n / 1e3:.1f} us "
              f"(with the echo); producer idle {idle_us_per_s:.0f} us CPU per second", file=sys.stderr)
        # Generous ceilings that catch a pathological regression, not noise on a shared host.
        self.assertLess(p50, 2000)
        self.assertGreater(rate, 1000)
        self.assertLess(idle_us_per_s, 20_000)
        child.call("close")


if __name__ == "__main__":
    _child_main(sys.argv[1:], _ROLES)
