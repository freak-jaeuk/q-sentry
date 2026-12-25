"""Shared-memory transport across processes (analysis 6.1, 6.2 프레임 전달).

Covers two and three processes, per-channel order, a full ring, a producer killed with SIGKILL,
the consumer killed with SIGKILL, and an empty /dev/shm after every test.

Children are separate interpreters started with subprocess, as separate services would be. They
run this module (``python -m tests.integration.test_shm_multiproc <role> <json config>``), take
JSON commands on stdin and answer with one JSON line per command on stdout. A test only kills
children it started itself.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import queue
import resource
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import unittest
import uuid
from collections import defaultdict

import numpy as np

from tests import ROOT
from tests.unit.test_shm import fill, intact, make_meta, wait_until
from qsentry.transport.shm import SHM_DIR, ShmConsumer, ShmProducer

SHAPE = (48, 64, 3)
_MODULE = "tests.integration.test_shm_multiproc"


# ---------------------------------------------------------------------------------- child side
def _role_producer(cfg, commands, emit):
    shape = tuple(cfg["shape"])
    producer = ShmProducer(cfg["socket"], cfg["instance"], cfg["worker"], shape, cfg["n_slots"],
                           reconnect_max_s=cfg.get("reconnect_max_s", 0.1))
    channels = [(int(idx), str(cid)) for idx, cid in cfg["channels"]]
    next_seq = {idx: 0 for idx, _ in channels}
    emit({"ready": True, "pid": os.getpid(), "segment": producer.segment_name, "generation": producer.generation,
          "stale_unlinked": producer.stale_unlinked})
    try:
        while True:
            cmd = commands.get()
            op = cmd["op"]
            if op == "publish":
                published, dropped = {}, {}

                def run(idx, cid):
                    ok = drop = 0
                    for _ in range(int(cmd["count"])):
                        lease = producer.acquire()
                        if lease is None:
                            drop += 1  # no sequence number here (ChannelRunner keeps it and sends publish_drop)
                        else:
                            seq = next_seq[idx]
                            fill(lease.array, idx, seq)
                            producer.publish(lease, make_meta(idx, seq, cid, shape))
                            next_seq[idx] = seq + 1
                            ok += 1
                        if cmd.get("interval_s"):
                            time.sleep(cmd["interval_s"])
                    published[str(idx)], dropped[str(idx)] = ok, drop

                threads = [threading.Thread(target=run, args=ch) for ch in channels]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
                emit({"published": published, "dropped": dropped, "stats": producer.stats.as_dict()})
            elif op == "stats":
                emit({"stats": producer.stats.as_dict(), "free": producer.free_slots(),
                      "in_flight": producer.in_flight(), "connected": producer.connected})
            elif op in ("close", "eof"):
                drained = producer.drain(float(cmd.get("drain_s", 0.0)))
                producer.close()
                emit({"closed": True, "drained": drained, "stats": producer.stats.as_dict()})
                return
    finally:
        producer.close()


def _role_consumer(cfg, commands, emit):
    shape = tuple(cfg["shape"])
    consumer = ShmConsumer(cfg["socket"], cfg["instance"], shape)
    auto_release = bool(cfg.get("auto_release", True))
    frames, held = [], []
    emit({"ready": True, "pid": os.getpid()})
    try:
        while True:
            try:
                cmd = commands.get_nowait()
            except queue.Empty:
                cmd = None
            if cmd is not None:
                op = cmd["op"]
                if op == "collect":
                    emit({"frames": frames, "held": len(held), "stats": consumer.stats.as_dict()})
                    frames = []
                elif op in ("close", "eof"):
                    held.clear()
                    consumer.close()
                    emit({"closed": True, "stats": consumer.stats.as_dict()})
                    return
            f = consumer.receive(0.01)
            if f is not None:
                m = f.meta
                ok = m == make_meta(m.channel_idx, m.seq, m.channel_id, shape) and intact(f.array, m.channel_idx, m.seq)
                frames.append([m.channel_idx, m.seq, ok])
                if auto_release:
                    consumer.release(f.slot)
                else:
                    held.append(f)
    finally:
        consumer.close()


def _stamp(arr: np.ndarray, channel_idx: int, seq: int) -> None:
    arr.reshape(-1)[:16] = np.frombuffer(struct.pack("<qq", channel_idx, seq), np.uint8)


def _cpu() -> tuple[float, float]:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return ru.ru_utime, ru.ru_stime


def _role_bench_producer(cfg, commands, emit):
    shape = tuple(cfg["shape"])
    producer = ShmProducer(cfg["socket"], cfg["instance"], cfg["worker"], shape, cfg["n_slots"])
    try:
        if not producer.wait_connected(20):
            raise RuntimeError(f"not connected: {producer.last_error}")
        channels = [(int(idx), str(cid)) for idx, cid in cfg["channels"]]
        templates = {idx: make_meta(idx, 0, cid, shape) for idx, cid in channels}
        seqs = {idx: 0 for idx, _ in channels}
        copy = cfg["variant"] == "copy"
        source = np.random.default_rng(cfg["worker"]).integers(0, 256, size=shape, dtype=np.uint8)
        # CPU clock of the producer's connection thread (it handles the RELEASE messages).
        conn_clock = time.pthread_getcpuclockid(producer._thread.ident)
        emit({"ready": True})
        go = commands.get()
        t_mark = go["t_start_ns"] / 1e9 + cfg["warmup_s"]
        t_end = t_mark + cfg["duration_s"]
        period = 1.0 / float(cfg["rate"])
        t_start = go["t_start_ns"] / 1e9 + cfg.get("phase", 0.0) * period  # cameras are not phase-locked
        n = frames = drops = 0
        call_ns = write_ns = 0
        cpu0 = None
        while True:
            t_next = t_start + n * period
            if t_next >= t_end:
                break
            delay = t_next - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            if cpu0 is None and t_next >= t_mark:
                cpu0, w0, conn0 = _cpu(), time.monotonic(), time.clock_gettime_ns(conn_clock)
            idx, _cid = channels[n % len(channels)]
            n += 1
            a = time.thread_time_ns()
            lease = producer.acquire()
            b = time.thread_time_ns()
            if lease is None:
                drops += cpu0 is not None
                continue
            if copy:
                np.copyto(lease.array, source)  # what the resizer does with every sample
            _stamp(lease.array, idx, seqs[idx])
            meta = dataclasses.replace(templates[idx], seq=seqs[idx], t_sampled_ns=time.monotonic_ns())
            c = time.thread_time_ns()
            producer.publish(lease, meta)
            d = time.thread_time_ns()
            seqs[idx] += 1
            if cpu0 is not None:
                frames += 1
                call_ns += (b - a) + (d - c)
                write_ns += c - b
        cpu1, w1, conn1 = _cpu(), time.monotonic(), time.clock_gettime_ns(conn_clock)
        emit({"report": {
            "frames": frames, "drops": drops, "window_s": w1 - w0,
            "user_s": cpu1[0] - cpu0[0], "sys_s": cpu1[1] - cpu0[1],
            "call_ns": call_ns, "write_ns": write_ns, "conn_thread_ns": conn1 - conn0,
            "stats": producer.stats.as_dict(),
        }})
        cmd = commands.get()
        producer.drain(float(cmd.get("drain_s", 0.0)))
    finally:
        producer.close()
    emit({"closed": True})


def _role_bench_consumer(cfg, commands, emit):
    shape = tuple(cfg["shape"])
    consumer = ShmConsumer(cfg["socket"], cfg["instance"], shape)
    copy = cfg["variant"] == "copy"
    out = np.empty(shape, np.uint8)
    emit({"ready": True})
    t_mark = t_end = None
    cpu0 = cpu1 = None
    frames = bad = 0
    recv_ns = release_ns = read_ns = idle_ns = 0
    latencies: list[int] = []
    reported = False
    try:
        while True:
            try:
                cmd = commands.get_nowait()
            except queue.Empty:
                cmd = None
            if cmd is not None:
                if cmd["op"] == "go":
                    t_mark = cmd["t_start_ns"] / 1e9 + cfg["warmup_s"]
                    t_end = t_mark + cfg["duration_s"]
                elif cmd["op"] in ("close", "eof"):
                    break
            a = time.thread_time_ns()
            f = consumer.receive(0.005)
            b = time.thread_time_ns()
            now = time.monotonic()
            if t_mark is not None:
                if cpu0 is None and now >= t_mark:
                    cpu0, w0 = _cpu(), now
                if cpu0 is not None and cpu1 is None and now >= t_end:
                    cpu1, w1 = _cpu(), now
            in_window = cpu0 is not None and cpu1 is None
            if f is None:
                if in_window:
                    idle_ns += b - a
            else:
                t_got = time.monotonic_ns()
                m = f.meta
                if copy:
                    np.copyto(out, f.array)  # what OpenVINO does with the input of every request
                ok = bytes(f.array.reshape(-1)[:16]) == struct.pack("<qq", m.channel_idx, m.seq)
                c = time.thread_time_ns()
                consumer.release(f.slot)
                d = time.thread_time_ns()
                del f
                if in_window:
                    frames += 1
                    bad += not ok
                    recv_ns += b - a
                    read_ns += c - b
                    release_ns += d - c
                    latencies.append(t_got - m.t_sampled_ns)
            if cpu1 is not None and not reported and now >= t_end + 0.5:
                lat = np.array(latencies, dtype=np.float64) / 1e3
                emit({"report": {
                    "frames": frames, "bad": bad, "window_s": w1 - w0,
                    "user_s": cpu1[0] - cpu0[0], "sys_s": cpu1[1] - cpu0[1],
                    "recv_ns": recv_ns, "read_ns": read_ns, "release_ns": release_ns, "idle_ns": idle_ns,
                    "lat_us": {k: round(float(np.percentile(lat, q)), 1) for k, q in (("p50", 50), ("p99", 99), ("max", 100))}
                    if lat.size else {},
                    "stats": consumer.stats.as_dict(),
                }})
                reported = True
    finally:
        consumer.close()
    emit({"closed": True})


_ROLES = {"producer": _role_producer, "consumer": _role_consumer,
          "bench_producer": _role_bench_producer, "bench_consumer": _role_bench_consumer}


def _child_main(argv: list[str], roles: dict | None = None) -> None:
    role, cfg = argv[0], json.loads(argv[1])
    roles = _ROLES if roles is None else roles
    logging.basicConfig(level=logging.WARNING, format=f"[shm {role} pid %(process)d] %(levelname)s %(message)s")
    commands: queue.Queue = queue.Queue()

    def read_stdin():
        for line in sys.stdin:
            if line.strip():
                commands.put(json.loads(line))
        commands.put({"op": "eof"})  # the test process went away: close cleanly

    threading.Thread(target=read_stdin, name="stdin", daemon=True).start()
    out_lock = threading.Lock()

    def emit(obj):
        with out_lock:
            try:
                sys.stdout.write(json.dumps(obj) + "\n")
                sys.stdout.flush()
            except (BrokenPipeError, ValueError):
                pass

    try:
        roles[role](cfg, commands, emit)
    except BaseException as exc:
        emit({"error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()})
        raise SystemExit(1)


# ---------------------------------------------------------------------------------- test side
class Child:
    """A child process running one role; JSON lines in both directions."""

    def __init__(self, role: str, cfg: dict, module: str = _MODULE) -> None:
        self.role = role
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", NUMPY_MADVISE_HUGEPAGE="0")
        self.proc = subprocess.Popen([sys.executable, "-m", module, role, json.dumps(cfg)], cwd=str(ROOT), env=env,
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self._lines: queue.Queue = queue.Queue()
        threading.Thread(target=self._read, name=f"child-{role}", daemon=True).start()

    def _read(self) -> None:
        try:
            for line in self.proc.stdout:
                self._lines.put(line)
        except ValueError:
            pass
        self._lines.put(None)

    def send(self, op: str, **kw) -> None:
        self.proc.stdin.write(json.dumps({"op": op, **kw}) + "\n")
        self.proc.stdin.flush()

    def message(self, timeout: float, pump=None) -> dict:
        """Next answer; while waiting, call ``pump()`` (the test process may be the consumer)."""
        end = time.monotonic() + timeout
        while True:
            try:
                line = self._lines.get(timeout=0.002 if pump else max(0.001, end - time.monotonic()))
            except queue.Empty:
                if time.monotonic() > end:
                    raise AssertionError(f"{self.role} child gave no answer within {timeout} s") from None
                if pump is not None:
                    pump()
                continue
            if line is None:
                raise AssertionError(f"{self.role} child exited with code {self.proc.wait()}")
            msg = json.loads(line)
            if "error" in msg:
                raise AssertionError(f"{self.role} child failed: {msg['error']}\n{msg.get('trace', '')}")
            return msg

    def call(self, op: str, timeout: float = 15.0, pump=None, **kw) -> dict:
        self.send(op, **kw)
        return self.message(timeout, pump)

    def kill(self) -> None:
        self.proc.kill()  # SIGKILL
        self.proc.wait(10)

    def stop(self) -> None:
        if self.proc.poll() is None:
            try:
                self.send("close", drain_s=0)
                self.proc.wait(10)
            except (OSError, ValueError, subprocess.TimeoutExpired):
                self.proc.kill()
                self.proc.wait(10)
        for stream in (self.proc.stdin, self.proc.stdout):
            try:
                stream.close()
            except (OSError, ValueError):
                pass


class MultiProcessCase(unittest.TestCase):
    def setUp(self):
        self.instance = "m" + uuid.uuid4().hex[:12]
        self.tmp = tempfile.TemporaryDirectory(prefix="qsshm")
        self.sock = os.path.join(self.tmp.name, "infer.sock")
        self.children: list[Child] = []
        self._objs = []

    def tearDown(self):
        for child in self.children:
            child.stop()
        for obj in reversed(self._objs):
            obj.close()
        running = [c.role for c in self.children if c.proc.poll() is None]
        leftovers = sorted(n for n in os.listdir(SHM_DIR) if n.startswith(f"qs_{self.instance}_"))
        for name in leftovers:
            os.unlink(SHM_DIR / name)
        run_dir = sorted(os.listdir(self.tmp.name))
        self.tmp.cleanup()
        self.assertEqual(running, [], "child processes still running")
        self.assertEqual(leftovers, [], "segments left in /dev/shm")
        # Killed processes leave a socket or lock file; their successors take it over and remove it.
        self.assertEqual(run_dir, [], "socket or lock files left after the final clean shutdown")

    def start(self, role: str, module: str = _MODULE, **cfg) -> Child:
        cfg.setdefault("socket", self.sock)
        cfg.setdefault("instance", self.instance)
        cfg.setdefault("shape", list(SHAPE))
        child = Child(role, cfg, module)
        self.children.append(child)
        return child

    def consumer(self, **kw) -> ShmConsumer:
        c = ShmConsumer(self.sock, self.instance, SHAPE, **kw)
        self._objs.append(c)
        return c

    def producer(self, worker=0, n_slots=4, **kw) -> ShmProducer:
        kw.setdefault("reconnect_max_s", 0.1)
        p = ShmProducer(self.sock, self.instance, worker, SHAPE, n_slots, **kw)
        self._objs.append(p)
        return p

    @staticmethod
    def pump(consumer, on_frame) -> None:
        f = consumer.receive(0.002)
        if f is not None:
            on_frame(f)

    def pump_until(self, consumer, pred, timeout, on_frame=None) -> None:
        end = time.monotonic() + timeout
        while not pred():
            f = consumer.receive(0.005)
            if f is not None:
                if on_frame is None:
                    self.fail(f"unexpected frame {f.meta.channel_id}/{f.meta.seq}")
                on_frame(f)
                f = None  # do not keep a view of the slot alive across the next receive()
            self.assertLess(time.monotonic(), end, "condition not reached")

    def collect(self, child: Child, n: int, timeout: float = 10.0) -> list:
        """Frames a consumer child has received, until there are ``n``."""
        frames: list = []
        end = time.monotonic() + timeout
        while len(frames) < n:
            frames += child.call("collect")["frames"]
            if len(frames) < n:
                self.assertLess(time.monotonic(), end, f"consumer child received {len(frames)} of {n} frames")
                time.sleep(0.01)
        return frames


class Verifier:
    """Checks every received frame against what the producer wrote, then releases it."""

    def __init__(self, consumer, delay_s: float = 0.0) -> None:
        self.consumer = consumer
        self.delay_s = delay_s
        self.seen: dict[int, list[int]] = defaultdict(list)
        self.bad: list[tuple] = []

    def __call__(self, f) -> None:
        m = f.meta
        if m != make_meta(m.channel_idx, m.seq, m.channel_id, SHAPE) or not intact(f.array, m.channel_idx, m.seq):
            self.bad.append((m.channel_id, m.seq))
        self.seen[m.channel_idx].append(m.seq)
        if self.delay_s:
            time.sleep(self.delay_s)
        self.consumer.release(f.slot)

    def total(self) -> int:
        return sum(len(v) for v in self.seen.values())


def _sum_by_channel(*replies) -> dict[int, int]:
    out: dict[int, int] = defaultdict(int)
    for reply in replies:
        for ch, n in reply["published"].items():
            out[int(ch)] += n
    return dict(out)


class ShmMultiProcessTests(MultiProcessCase):
    def test_two_processes_order_metadata_and_content(self):
        events = []
        c = self.consumer(on_event=events.append)
        child = self.start("producer", worker=0, n_slots=16, channels=[[0, "cam00"], [1, "cam01"], [2, "cam02"]])
        child.message(15)
        self.pump_until(c, lambda: c.n_slots == 16, 10)
        check = Verifier(c)
        child.send("publish", count=300, interval_s=0.0002)
        reply = child.message(60, pump=lambda: self.pump(c, check))
        published = _sum_by_channel(reply)
        self.pump_until(c, lambda: check.total() == sum(published.values()), 10, check)
        self.assertEqual(check.bad, [])
        for ch, n in published.items():
            self.assertEqual(check.seen[ch], list(range(n)), f"channel {ch} out of order or incomplete")
        self.assertEqual(sum(published.values()) + sum(reply["dropped"].values()), 900)
        self.assertGreater(sum(published.values()), 0)
        closed = child.call("close", drain_s=5.0, pump=lambda: self.pump(c, check))
        self.assertTrue(closed["drained"])
        self.assertEqual(closed["stats"]["released"], sum(published.values()))
        self.pump_until(c, lambda: events[-1].kind == "closed", 5)
        self.assertEqual((c.stats.received, c.stats.discarded, c.stats.publish_gaps), (sum(published.values()), 0, 0))
        self.pump_until(c, lambda: c.mapped_segments() == 0, 2)

    def test_three_processes_full_rings_and_slow_consumer(self):
        events = []
        c = self.consumer(on_event=events.append)
        p0 = self.start("producer", worker=0, n_slots=4, channels=[[0, "cam00"], [2, "cam02"]])
        p1 = self.start("producer", worker=1, n_slots=4, channels=[[1, "cam01"], [3, "cam03"]])
        p0.message(15)
        p1.message(15)
        self.pump_until(c, lambda: c.n_slots == 8, 10)
        # Phase 1: nothing is consumed, so each ring takes exactly 4 samples and drops the rest.
        first = [p0.call("publish", count=20), p1.call("publish", count=20)]
        for reply in first:
            self.assertEqual(sum(reply["published"].values()), 4)
            self.assertEqual(sum(reply["dropped"].values()), 36)
            self.assertEqual(reply["stats"]["dropped_no_slot"], 36)
        check = Verifier(c)
        self.pump_until(c, lambda: check.total() == 8, 10, check)
        # Phase 2: both producers publish concurrently into a slow consumer.
        slow = Verifier(c, delay_s=0.0003)
        slow.seen, slow.bad = check.seen, check.bad
        p0.send("publish", count=100, interval_s=0.0003)
        p1.send("publish", count=100, interval_s=0.0003)
        second = [p0.message(60, pump=lambda: self.pump(c, slow)), p1.message(60, pump=lambda: self.pump(c, slow))]
        published = _sum_by_channel(*first, *second)
        self.pump_until(c, lambda: slow.total() == sum(published.values()), 10, slow)
        self.assertEqual(slow.bad, [])
        self.assertEqual(sorted(published), [0, 1, 2, 3])
        for ch, n in published.items():
            self.assertEqual(slow.seen[ch], list(range(n)), f"channel {ch} out of order or incomplete")
        for child in (p0, p1):  # every slot went back to the producer that owns it
            self.assertTrue(wait_until(lambda: child.call("stats")["free"] == 4, 5))
            st = child.call("stats")
            self.assertEqual((st["in_flight"], st["stats"]["bad_releases"]), (0, 0))
            self.assertEqual(st["stats"]["released"], st["stats"]["published"])
        self.assertEqual((c.stats.published, c.stats.received), (sum(published.values()), sum(published.values())))
        for child in (p0, p1):
            self.assertTrue(child.call("close", drain_s=5.0, pump=lambda: self.pump(c, slow))["drained"])
        self.pump_until(c, lambda: [e.kind for e in events].count("closed") == 2, 5)
        self.assertEqual((c.stats.producers_closed, c.stats.producers_lost, c.stats.discarded), (2, 0, 0))

    def test_producer_killed_with_sigkill(self):
        events = []
        c = self.consumer(on_event=events.append)
        child = self.start("producer", worker=0, n_slots=16, channels=[[0, "cam00"]])
        first = child.message(15)
        self.pump_until(c, lambda: c.n_slots == 16, 10)
        self.assertEqual(child.call("publish", count=10)["published"], {"0": 10})
        got = [c.receive(2.0) for _ in range(3)]
        self.assertEqual([f.meta.seq for f in got], [0, 1, 2])
        c.release(got[0].slot)
        c.release(got[1].slot)
        held = got[2]
        del got
        self.assertEqual(c.pending(), 7)  # read from the socket, not yet handed out

        child.kill()
        self.assertIsNone(c.receive(0.2))
        self.assertEqual([e.kind for e in events], ["connected", "lost"])
        info = events[-1].info
        self.assertEqual((info.state, info.discarded, info.last_seq, info.pid), ("lost", 7, {0: 9}, first["pid"]))
        self.assertEqual((c.pending(), c.stats.discarded, c.stats.producers_lost), (0, 7, 1))
        self.assertTrue(intact(held.array, 0, 2))  # a frame handed out before the crash stays valid
        self.assertEqual(c.mapped_segments(), 1)
        self.assertTrue((SHM_DIR / first["segment"]).exists())  # the dead producer could not unlink it
        c.release(held.slot)
        del held
        self.pump_until(c, lambda: c.mapped_segments() == 0, 2)  # stopped using the segment

        # Restart worker 0: it removes the stale segment and takes the next generation.
        child2 = self.start("producer", worker=0, n_slots=16, channels=[[0, "cam00"]])
        second = child2.message(15)
        self.assertEqual(second["stale_unlinked"], [first["segment"]])
        self.assertEqual(second["generation"], first["generation"] + 1)
        self.assertFalse((SHM_DIR / first["segment"]).exists())
        self.pump_until(c, lambda: c.n_slots == 16, 10)
        self.assertEqual(child2.call("publish", count=5)["published"], {"0": 5})
        check = Verifier(c)
        self.pump_until(c, lambda: check.total() == 5, 5, check)
        self.assertEqual((check.seen[0], check.bad), ([0, 1, 2, 3, 4], []))
        self.assertTrue(child2.call("close", drain_s=5.0, pump=lambda: self.pump(c, check))["drained"])
        self.pump_until(c, lambda: events[-1].kind == "closed", 5)
        self.assertEqual([e.kind for e in events], ["connected", "lost", "connected", "closed"])

    def test_consumer_killed_with_sigkill(self):
        c1 = self.start("consumer", auto_release=False)
        c1.message(15)
        p = self.producer(n_slots=6)
        self.assertTrue(p.wait_connected(10))
        for seq in range(4):
            lease = p.acquire()
            fill(lease.array, 0, seq)
            p.publish(lease, make_meta(0, seq, "cam00", SHAPE))
        self.assertEqual(self.collect(c1, 4), [[0, s, True] for s in range(4)])
        self.assertEqual((p.in_flight(), p.free_slots()), (4, 2))  # all four held by the consumer

        c1.kill()
        self.assertTrue(wait_until(lambda: not p.connected and p.free_slots() == 6, 5))
        self.assertEqual((p.stats.reclaimed, p.in_flight()), (4, 0))
        self.assertIsNone(p.acquire())
        self.assertEqual(p.stats.dropped_no_consumer, 1)
        self.assertTrue(os.path.exists(self.sock))  # the killed consumer left its socket file

        c2 = self.start("consumer", auto_release=True)
        c2.message(15)
        self.assertTrue(p.wait_connected(10))
        for seq in range(4, 7):
            lease = p.acquire()
            fill(lease.array, 0, seq)
            p.publish(lease, make_meta(0, seq, "cam00", SHAPE))
        self.assertEqual(self.collect(c2, 3), [[0, s, True] for s in range(4, 7)])
        self.assertTrue(p.drain(5.0))
        self.assertEqual(p.stats.connects, 2)
        p.close()
        self.assertTrue(wait_until(lambda: c2.call("collect")["stats"]["producers_closed"] == 1, 5))
        c2.call("close")
        self.assertFalse(os.path.exists(self.sock))


if __name__ == "__main__":
    _child_main(sys.argv[1:])
