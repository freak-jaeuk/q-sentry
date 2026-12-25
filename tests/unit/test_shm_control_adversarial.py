"""Hostile tests of the command channel of the shared-memory transport (protocol 3).

Each test reproduces a way the command channel could break its own promises (bounded memory,
exactly one final result per accepted command, commands retried while ``receive`` waits) and
checks the fixed behaviour:

* Results: a flood of empty progress results against a small result inbox; a full inbox keeps
  every final result and its reason, and refuses new commands until it is polled; an error result
  without a reason still reads as an error.
* Socket buffers smaller than a record (hosts with a small ``net.core.wmem_max``): a result that
  can never be sent ends its command with an error instead of keeping it open, also when it waited
  in the producer's queue in front of other results; a command that can never be sent likewise.
* The consumer's I/O: a queued command goes out while ``receive`` waits with a long timeout; the
  results read of ``poll_command_results`` while the engine is stalled cannot pile up drop records.
* Payloads that are not bytes-like (an int would become zero bytes).
* close() called a second time while the first call still runs (on another thread) must not
  return before the segment, socket and lock files are gone (a flaky tearDown in test_shm).
* Coverage of cases that already held: close() racing with three sender threads (every accepted
  command ends exactly once), and a producer process stopped with SIGSTOP while commands fill its
  socket and the consumer's queue, then resumed (all arrive once, in order, echoed byte for byte)
  and stopped again and killed (every sent and queued command fails once, in order).
"""

from __future__ import annotations

import os
import signal
import socket
import threading
import time
from unittest import mock

import tests  # noqa: F401  (sys.path, environment)
from qsentry.transport import shm as shm_mod
from tests.integration.test_shm_multiproc import MultiProcessCase
from tests.unit.test_shm import SHAPE, fill, make_meta, wait_until
from tests.unit.test_shm_adversarial import FakeProducer, pump_for
from tests.unit.test_shm_control import (
    BIG, SHAPE_MP, WELCOME, ControlCase, FrameCheck, command_record, drain_socket, gather, result_record,
)

_CONTROL = "tests.unit.test_shm_control"  # its cmd_producer role runs the producer processes
FINAL, ERROR = shm_mod._RESULT_FINAL, shm_mod._RESULT_ERROR


def small_send_buffers(thread_prefix: str, sndbuf: int = 16384):
    """Patch ``_grow_buffers`` so that sockets set up on threads named ``thread_prefix...`` get a
    small send buffer (Linux doubles it), as on a host with a small ``net.core.wmem_max``. The
    producer sets up its socket on its connection thread, the consumer on the thread in receive()."""
    original = shm_mod._grow_buffers

    def grow(sock: socket.socket) -> None:
        if threading.current_thread().name.startswith(thread_prefix):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, sndbuf)
        else:
            original(sock)

    return mock.patch.object(shm_mod, "_grow_buffers", grow)


def send_all(consumer, raw: socket.socket, records: list[bytes]) -> None:
    """Send records from a fake producer; when its socket is full, let the consumer read."""
    timeout = raw.gettimeout()
    raw.setblocking(False)
    try:
        for record in records:
            while True:
                try:
                    raw.send(record)
                    break
                except BlockingIOError:
                    consumer.receive(0.0)
    finally:
        raw.settimeout(timeout)


class InboxTests(ControlCase):
    def connected_fake(self, consumer, worker: int = 3) -> FakeProducer:
        fake = FakeProducer(self, worker=worker)
        self.assertEqual(fake.connect(consumer)[:1], WELCOME)
        fake.raw.settimeout(2.0)
        return fake

    def test_empty_results_cannot_grow_the_inbox_without_bound(self):
        """A producer (buggy or hostile) answers one command with thousands of empty progress
        results while nobody polls. Empty results cost memory too: the inbox must stay bounded.
        (The consumer's default cap of 16 non-final results per command would quarantine this
        producer at once, P2R-16; it is lifted here so that the inbox bound itself is tested.
        Many commands of up to 16 results each fill an inbox just as well.)"""
        n = 3000
        c = self.consumer(result_inbox_bytes=BIG, max_partial_results=n)
        fake = self.connected_fake(c)
        cmd = c.send_command(3, b"clip")
        self.assertEqual(fake.raw.recv(100), command_record(cmd, b"clip"))
        send_all(c, fake.raw, [result_record(cmd, b"", 0)] * n)
        self.assertTrue(wait_until(lambda: (c.receive(0.002), c.stats.command_results == n)[1]))
        kept = n - c.stats.command_results_dropped
        self.assertLessEqual(kept, BIG // shm_mod._RESULT_OVERHEAD)  # bounded, whatever the payload size
        self.assertGreater(c.stats.command_results_dropped, 0)
        # While the inbox is full new commands are refused: their final results would have to be
        # kept beyond the limit. The pending command still gets its final result.
        refused = c.stats.commands_refused
        self.assertIsNone(c.send_command(3, b"another clip"))
        self.assertEqual(c.stats.commands_refused, refused + 1)
        fake.raw.send(result_record(cmd, b"", FINAL))
        self.assertTrue(wait_until(lambda: (c.receive(0.002), c.stats.command_results == n + 1)[1]))
        results = c.poll_command_results()
        self.assertEqual(len(results), kept + 1)
        self.assertEqual([(r.cmd_id, r.final, r.error) for r in results if r.final], [(cmd, True, None)])
        self.assertEqual(c.pending_commands(), 0)
        again = c.send_command(3, b"after polling")  # polled: room again
        self.assertIsNotNone(again)
        self.assertEqual(fake.raw.recv(100), command_record(again, b"after polling"))

    def test_full_inbox_keeps_every_final_result_and_its_reason(self):
        """Over the limit, a final result with a payload becomes an inbox-full error, but error
        results keep their reason: the producer's own, and the consumer's 'worker lost'. (80
        progress results for one command: the cap of 16 non-final results is lifted, see above.)"""
        c = self.consumer(result_inbox_bytes=BIG, max_partial_results=1000)
        fake = self.connected_fake(c)
        ids = [c.send_command(3, b"c%d" % i) for i in range(3)]
        self.assertEqual(len(drain_socket(fake.raw)), 3)
        progress = [result_record(ids[0], bytes([i]) * 1000, 0) for i in range(80)]  # 80 kB > the inbox
        send_all(c, fake.raw, progress + [result_record(ids[0], b"complete" * 100, FINAL),
                                          result_record(ids[1], b"disk full", FINAL | ERROR)])
        fake.raw.close()  # the worker dies with ids[2] pending
        fake.raw = None
        results = gather(c, lambda got: sum(r.final for r in got) == 3)
        finals = {r.cmd_id: r for r in results if r.final}
        self.assertEqual(sorted(finals), ids)
        self.assertEqual((finals[ids[0]].payload, finals[ids[0]].error),
                         (b"", "result dropped: the consumer's result inbox is full"))
        self.assertEqual(finals[ids[1]].error, "disk full")
        self.assertTrue(finals[ids[2]].error.startswith("worker lost: "), finals[ids[2]].error)
        kept = [r for r in results if not r.final]
        self.assertEqual([r.payload[:1] for r in kept], [bytes([i]) for i in range(len(kept))])  # a prefix, in order
        self.assertEqual(c.stats.command_results_dropped, 80 - len(kept) + 1)
        self.assertEqual(c.pending_commands(), 0)

    def test_error_result_without_a_reason_still_reads_as_an_error(self):
        c = self.consumer()
        fake = self.connected_fake(c, worker=1)
        cmd = c.send_command(1, b"clip")
        fake.raw.send(result_record(cmd, b"", FINAL | ERROR))
        (r,) = gather(c, lambda got: len(got) == 1)
        self.assertEqual((r.cmd_id, r.final, r.payload), (cmd, True, b""))
        self.assertTrue(r.error, "an empty reason reads as a success with `if r.error:`")
        self.assertEqual(r.error, "error result without a reason")


class SocketBufferTests(ControlCase):
    def small_producer(self, consumer):
        with small_send_buffers("shm-producer"):
            p = self.producer()
            self.connect(consumer, p)
        self.assertLess(p._sock.getsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF), 40_000)
        return p

    def test_result_larger_than_the_socket_buffer_ends_its_command(self):
        """The integration notes tell the worker to retry a final result while ``command_open``
        is True. A record the socket can never take must not keep the command open forever."""
        c = self.consumer()
        p = self.small_producer(c)
        clip, snap = c.send_command(0, b"clip"), c.send_command(0, b"snap")
        a, b = self.commands_of(p, 2)
        with self.assertLogs(shm_mod.log, "WARNING") as logs:
            self.assertFalse(p.send_command_result(a.cmd_id, b"p" * 40_000, False))  # dropped ...
            self.assertTrue(p.command_open(a.cmd_id))  # ... and the command stays open
            self.assertFalse(p.send_command_result(a.cmd_id, b"r" * 40_000, True))
        self.assertIn("does not fit into the socket buffer", logs.output[0])
        self.assertFalse(p.command_open(a.cmd_id))  # the caller gives up instead of retrying forever
        self.assertTrue(p.send_command_result(b.cmd_id, b"small", True))
        results = gather(c, lambda got: len(got) == 2)
        self.assertEqual([(r.cmd_id, r.final, r.payload) for r in results], [(clip, True, b""), (snap, True, b"small")])
        self.assertIn("result of 40000 bytes does not fit into the socket buffer", results[0].error)
        self.assertIsNone(results[1].error)
        self.assertEqual((p.stats.results_too_big, p.stats.results_refused), (2, 2))
        self.assertEqual((c.pending_commands(), p.open_commands(), c.stats.protocol_errors), (0, 0, 0))

    def test_oversize_result_in_the_queue_does_not_block_the_results_behind_it(self):
        # As many progress results as the socket takes, all for one command: lift the consumer's
        # cap on non-final results per command (16; one more quarantines the producer, P2R-16).
        c = self.consumer(max_partial_results=1000)
        p = self.small_producer(c)
        clip, snap = c.send_command(0, b"clip"), c.send_command(0, b"snap")
        a, b = self.commands_of(p, 2)
        n = 0  # nobody runs receive(): progress results fill the socket, the last one waits in the queue
        while p.stats.result_retries == 0:
            self.assertTrue(p.send_command_result(a.cmd_id, b"g" * 1000, False))
            n += 1
            self.assertLess(n, 1000, "the socket never filled up")
        with self.assertLogs(shm_mod.log, "WARNING"):
            self.assertTrue(p.send_command_result(a.cmd_id, b"R" * 40_000, True))  # queued: too big, found out later
            self.assertTrue(p.send_command_result(b.cmd_id, b"done", True))
            results = gather(c, lambda got: sum(r.final for r in got) == 2)
        self.assertEqual(len(results), n + 2)  # every progress result, then both final results, in order
        self.assertTrue(all(r.cmd_id == clip and not r.final for r in results[:n]))
        self.assertEqual([(r.cmd_id, r.payload, r.error is None) for r in results[n:]],
                         [(clip, b"", False), (snap, b"done", True)])
        self.assertIn("result of 40000 bytes does not fit", results[n].error)
        self.assertTrue(wait_until(lambda: p.stats.results_sent == n + 2))
        self.assertEqual((p.stats.results_too_big, c.pending_commands(), p.open_commands()), (1, 0, 0))

    def test_command_larger_than_the_socket_buffer_gets_an_error_result(self):
        """The consumer's side of the same problem (already handled): EMSGSIZE ends the command
        at once, and the commands queued behind it still go out in order."""
        with small_send_buffers("MainThread"):  # the consumer accepts on the thread in receive()
            c = self.consumer()
            p = self.producer()
            self.connect(c, p)
        big, small = c.send_command(0, b"b" * 40_000), c.send_command(0, b"small")
        (cmd,) = self.commands_of(p, 1)
        self.assertEqual((cmd.remote_id, cmd.payload), (small, b"small"))
        self.assertTrue(p.send_command_result(cmd.cmd_id, b"ok", True))
        results = gather(c, lambda got: len(got) == 2)
        self.assertEqual([(r.cmd_id, r.final, r.error) for r in results],
                         [(big, True, "command does not fit into the socket buffer"), (small, True, None)])
        self.assertEqual((c.stats.commands_failed, c.stats.commands_sent, c.pending_commands()), (1, 1, 0))


class ConsumerIoTests(ControlCase):
    def test_queued_command_goes_out_while_receive_waits_long(self):
        """The class documentation promises a retry at least every 50 ms while receive() runs.
        Nothing wakes its select when the producer's socket gets room again, so a long timeout
        must not hold a queued command back."""
        c = self.consumer()
        fake = FakeProducer(self, worker=2)  # reads nothing until the test drains its socket
        self.assertEqual(fake.connect(c)[:1], WELCOME)
        ids = self.fill_until_queued(c, 2, 1)
        waiter = threading.Thread(target=c.receive, args=(3.0,), name="engine")
        waiter.start()
        try:
            time.sleep(0.15)  # receive() waits in select now; nothing will arrive for it
            t0 = time.monotonic()
            got = drain_socket(fake.raw)  # the producer reads: room in the socket again
            while len(got) < len(ids) and time.monotonic() - t0 < 1.0:
                time.sleep(0.002)
                got += drain_socket(fake.raw)
            arrived = time.monotonic() - t0
            self.assertEqual(len(got), len(ids), "the queued command waited for the end of receive(3.0)")
            self.assertLess(arrived, 0.5)
            self.assertTrue(waiter.is_alive())  # still inside the same receive() call
        finally:
            waiter.join(5)
        self.assertEqual([d[1:9] for d in got], [i.to_bytes(8, "little") for i in ids])

    def test_results_read_while_the_engine_is_stalled_cannot_pile_up_samples(self):
        """The engine stops calling receive() (stalled) while the media side keeps polling
        results, so poll_command_results reads the sockets itself. In live mode a full ring turns
        every sample into a drop record; reading them all into the ready queue would grow it
        without bound, where without this read the producer's socket fills and it counts drops."""
        c = self.consumer()
        p = self.producer(n_slots=2)
        self.connect(c, p)
        stop = threading.Event()

        def channel() -> None:
            seq = 0
            while not stop.is_set():
                lease = p.acquire()
                if lease is None:
                    p.publish_drop(make_meta(0, seq))
                else:
                    fill(lease.array, 0, seq)
                    p.publish(lease, make_meta(0, seq))
                seq += 1
                time.sleep(0.0005)

        cap = 300
        most = 0
        t = threading.Thread(target=channel)
        with mock.patch.object(shm_mod, "_IDLE_READY_MAX", cap, create=True):
            t.start()
            try:
                end = time.monotonic() + 2.0
                while time.monotonic() < end:
                    c.poll_command_results()
                    most = max(most, c.pending())
                    time.sleep(0.005)
            finally:
                stop.set()
                t.join(5)
        self.assertGreater(most, 0)  # the idle read did take records in
        self.assertLess(most, cap + 1000, "the ready queue grew past the cap and one socket's worth")
        self.assertGreater(p.stats.drop_records_lost, 0)  # the socket filled up and the producer counted it
        check = FrameCheck(c, SHAPE)
        pump_for(c, 0.3, check)  # the engine comes back: what was taken in is intact and in order
        self.assertEqual(check.bad, [])
        self.assertGreater(check.drops, 0)
        self.assertEqual((c.stats.protocol_errors, c.stats.publish_gaps), (0, 0))


class RaceTests(ControlCase):
    def test_close_racing_with_sender_threads_ends_every_command_exactly_once(self):
        """Three threads send commands as fast as the consumer accepts them while the test thread
        pumps receive() and then closes the consumer: every accepted command id gets exactly one
        final result (the producer's echo or 'consumer closed'), and nothing else comes out."""
        c = self.consumer()
        box: list = []
        p = self.producer(on_command=lambda cmd: box[0].send_command_result(cmd.cmd_id, cmd.payload, True))
        box.append(p)
        self.connect(c, p)
        accepted: list[list[int]] = [[], [], []]

        def sender(mine: list[int], tag: bytes) -> None:
            while not c.closed:
                cmd_id = c.send_command(0, tag)
                if cmd_id is not None:
                    mine.append(cmd_id)
                time.sleep(0.0002)

        threads = [threading.Thread(target=sender, args=(accepted[i], b"t%d" % i)) for i in range(3)]
        for t in threads:
            t.start()
        results = []
        try:
            end = time.monotonic() + 0.5
            while time.monotonic() < end:
                c.receive(0.002)
                results += c.poll_command_results()
            c.close()
        finally:
            for t in threads:
                t.join(5)
        results += c.poll_command_results()
        ids = sorted(i for mine in accepted for i in mine)
        self.assertEqual(len(ids), len(set(ids)))
        self.assertGreater(len(ids), 100)
        self.assertEqual(sorted(r.cmd_id for r in results), ids)  # one result each, all of them final
        self.assertTrue(all(r.final for r in results))
        closed = [r for r in results if r.error is not None]
        self.assertTrue(all(r.error == "consumer closed" for r in closed))
        self.assertEqual(c.stats.commands_failed, len(closed))
        self.assertTrue(all(r.payload == b"t%d" % i for i, mine in enumerate(accepted) for r in results
                            if r.error is None and r.cmd_id in mine))


def slowed(name: str, seconds: float = 0.3):
    """Patch the module function ``name`` to sleep first: a busy host where close() takes long."""
    original = getattr(shm_mod, name)

    def slow(*args, **kw):
        time.sleep(seconds)
        return original(*args, **kw)

    return mock.patch.object(shm_mod, name, slow)


class CloseTests(ControlCase):
    def test_second_close_returns_only_after_the_first_has_finished(self):
        """A close() from a second thread (a timer, tearDown, a signal handler's thread) while the
        first is still running returned at once, before the segment, the socket file and the lock
        files were gone: test_shm.ContractTests.test_close_wakes_a_timed_acquire failed once in
        tearDown because the timer thread unlinked the segment between its listdir and unlink."""
        c = self.consumer()
        p = self.producer()
        self.connect(c, p)
        segment = shm_mod.SHM_DIR / p.segment_name
        with slowed("_unlink_own_segment"):
            first = threading.Thread(target=p.close)
            first.start()
            try:
                self.assertTrue(wait_until(lambda: p.closed))
                p.close()
                self.assertFalse(segment.exists(), "the second close() returned before the segment was unlinked")
                self.assertFalse(p.lock_path.exists())
            finally:
                first.join(5)
        lock_file = c.socket_path + ".lock"
        with slowed("_drop_lock"):
            first = threading.Thread(target=c.close)
            first.start()
            try:
                self.assertTrue(wait_until(lambda: c.closed))
                c.close()
                self.assertFalse(os.path.exists(lock_file), "the second close() returned before the lock was dropped")
                self.assertFalse(os.path.exists(c.socket_path))
            finally:
                first.join(5)


class PayloadTypeTests(ControlCase):
    def test_payloads_must_be_bytes_like(self):
        c = self.consumer()
        p = self.producer()
        self.connect(c, p)
        for bad in (5, "text", None, 3.5):
            with self.subTest(payload=bad), self.assertRaises(TypeError):
                c.send_command(0, bad)  # bytes(5) would send five zero bytes
        self.assertEqual((c.stats.commands_sent, c.stats.commands_refused, c.pending_commands()), (0, 0, 0))
        ids = [c.send_command(0, bytearray(b"ba")), c.send_command(0, memoryview(b"mv"))]
        cmds = self.commands_of(p, 2)
        self.assertEqual([x.payload for x in cmds], [b"ba", b"mv"])
        with self.assertRaises(TypeError):
            p.send_command_result(cmds[0].cmd_id, 7, True)
        self.assertTrue(p.command_open(cmds[0].cmd_id))  # nothing was sent
        self.assertTrue(p.send_command_result(cmds[0].cmd_id, bytearray(b"ok"), True))
        self.assertTrue(p.send_command_result(cmds[1].cmd_id, memoryview(b"fine"), True))
        results = gather(c, lambda got: len(got) == 2)
        self.assertEqual([(r.cmd_id, r.payload) for r in results], [(ids[0], b"ok"), (ids[1], b"fine")])
        self.assertTrue(all(type(r.payload) is bytes for r in results))


# ---------------------------------------------------------------------------------- multi-process
class StoppedWorkerTests(MultiProcessCase):
    """A producer process stopped with SIGSTOP (swapped out, debugger, overloaded host): its socket
    fills with commands, the rest wait in the consumer's queue and the surplus is refused. After
    SIGCONT everything accepted arrives once and in order; after SIGKILL everything pending fails."""

    @staticmethod
    def sigstop(pid: int, timeout: float = 5.0) -> None:
        """SIGSTOP, then wait until every thread has stopped: kill() returns before they have, and
        a connection thread still running could answer the first commands."""
        os.kill(pid, signal.SIGSTOP)

        def stopped() -> bool:
            states = []
            for task in os.listdir(f"/proc/{pid}/task"):
                try:
                    with open(f"/proc/{pid}/task/{task}/stat") as f:
                        states.append(f.read().rsplit(")", 1)[1].split()[0])
                except FileNotFoundError:  # a thread that just ended
                    pass
            return bool(states) and all(state in ("T", "t") for state in states)

        if not wait_until(stopped, timeout):
            os.kill(pid, signal.SIGCONT)
            raise AssertionError(f"process {pid} did not stop")

    def stopped_with_commands(self, c, child, check, size: int) -> tuple[list[int], list[bytes]]:
        self.sigstop(child.proc.pid)
        ids: list[int] = []
        payloads: list[bytes] = []
        try:
            while True:
                payload = len(ids).to_bytes(4, "little") * (size // 4)
                cmd_id = c.send_command(0, payload)
                if cmd_id is None:
                    break
                ids.append(cmd_id)
                payloads.append(payload)
                self.assertLess(len(ids), 256, "nothing was ever refused")
            pump_for(c, 0.3, check)  # receive() keeps retrying the queue; the stopped worker reads nothing
            self.assertGreater(c.stats.commands_queued, 0)
            self.assertGreater(c.stats.commands_refused, 0)
            self.assertEqual(c.pending_commands(0), len(ids))
        except BaseException:  # never leave the child stopped: tearDown would wait for it, then leak its segment
            os.kill(child.proc.pid, signal.SIGCONT)
            raise
        return ids, payloads

    def test_stopped_worker_resumes_and_then_dies_with_commands_queued(self):
        c = self.consumer(command_queue_bytes=200_000)
        check = FrameCheck(c, SHAPE_MP)
        child = self.start("cmd_producer", module=_CONTROL, worker=0, n_slots=8, answer="echo",
                           channels=[[0, "cam00"], [1, "cam01"]], interval_s=0.002)
        child.message(15)
        self.pump_until(c, lambda: c.n_slots == 8, 10)
        child.call("go")
        pump_for(c, 0.3, check)
        ids, payloads = self.stopped_with_commands(c, child, check, 10_000)
        os.kill(child.proc.pid, signal.SIGCONT)
        results = gather(c, lambda got: len(got) == len(ids), timeout=15, on_frame=check)
        self.assertEqual([(r.cmd_id, r.final, r.error) for r in results], [(i, True, None) for i in ids])
        self.assertEqual([r.payload for r in results], payloads)  # echoed byte for byte, in order
        frames = check.frames
        pump_for(c, 0.3, check)
        self.assertGreater(check.frames, frames)  # the channels publish again

        ids, _ = self.stopped_with_commands(c, child, check, 10_000)
        child.kill()  # SIGKILL works on a stopped process
        failed = gather(c, lambda got: len(got) == len(ids), on_frame=check)
        self.assertEqual([r.cmd_id for r in failed], ids)  # sent and queued ones alike, in order
        self.assertTrue(all(r.final and r.error.startswith("worker lost: ") for r in failed))
        pump_for(c, 0.1, check)
        self.assertEqual((c.poll_command_results(), c.pending_commands(), check.bad), ([], 0, []))
        self.assertEqual((c.stats.protocol_errors, c.stats.command_results_unknown), (0, 0))
        # The supervisor's clean-up after a worker that is not restarted (it removes the lock file too).
        self.assertEqual(len(shm_mod.sweep_segments(self.instance, self.tmp.name)), 1)
