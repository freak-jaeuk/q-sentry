"""Shared-memory transport micro-benchmark: 640 frames/s of 640x640x3 frames across processes.

Four producer processes (8 channels each, round robin) publish 160 frames/s each; one consumer
process receives and releases every frame. Each side reports, over a measurement window after a
1 s warm-up, the CPU time of its whole process (getrusage user + sys, all threads, so the
producer's connection thread and the pacing sleeps are included) and the CPU time spent inside
the transport calls (acquire + publish, receive + release).

Variants:
* touch: only a 16-byte stamp is written and read, so the numbers are the transport alone.
* copy: the producer writes the whole frame (as the resizer does) and the consumer copies it out
  (as OpenVINO does with each request input). Both copies exist with any transport.

QSENTRY_SHM_BENCH_S sets the window in seconds (default 4). The result table goes to stderr.
"""

from __future__ import annotations

import os
import sys
import time
import unittest

from tests.integration.test_shm_multiproc import MultiProcessCase

FRAME = (640, 640, 3)
RATE = 640.0
PRODUCERS = 4
CHANNELS_PER_PRODUCER = 8
SLOTS_PER_PRODUCER = 16
WARMUP_S = 1.0


class ShmThroughputBenchmark(MultiProcessCase):
    def run_variant(self, variant: str, seconds: float) -> dict:
        common = {"shape": list(FRAME), "variant": variant, "warmup_s": WARMUP_S, "duration_s": seconds}
        consumer = self.start("bench_consumer", **common)
        consumer.message(20)
        producers = []
        for w in range(PRODUCERS):
            channels = [[w * CHANNELS_PER_PRODUCER + k, f"cam{w * CHANNELS_PER_PRODUCER + k:03d}"]
                        for k in range(CHANNELS_PER_PRODUCER)]
            producers.append(self.start("bench_producer", worker=w, n_slots=SLOTS_PER_PRODUCER,
                                        rate=RATE / PRODUCERS, phase=w / PRODUCERS, channels=channels, **common))
        for p in producers:
            p.message(30)
        t_start_ns = time.monotonic_ns() + 300_000_000
        consumer.send("go", t_start_ns=t_start_ns)
        for p in producers:
            p.send("go", t_start_ns=t_start_ns)
        prod = [p.message(WARMUP_S + seconds + 30)["report"] for p in producers]
        cons = consumer.message(WARMUP_S + seconds + 30)["report"]
        for p in producers:
            p.call("close", drain_s=5.0)
        consumer.call("close")
        return {"variant": variant, "producers": prod, "consumer": cons}

    def test_640_fps_of_640x640_frames(self):
        seconds = float(os.environ.get("QSENTRY_SHM_BENCH_S", "4"))
        results = [self.run_variant(v, seconds) for v in ("touch", "copy")]
        print(_table(results, seconds), file=sys.stderr)
        for r in results:
            prod, cons = r["producers"], r["consumer"]
            frames_p = sum(p["frames"] for p in prod)
            drops = sum(p["drops"] for p in prod)
            self.assertEqual(cons["bad"], 0, "frame content did not match its metadata")
            self.assertGreaterEqual(cons["frames"], 0.9 * RATE * seconds, f"{r['variant']}: rate not reached")
            self.assertLessEqual(drops, 0.01 * frames_p, f"{r['variant']}: {drops} samples dropped")
            self.assertEqual(sum(p["stats"]["dropped_no_consumer"] for p in prod), 0)
            # Generous ceilings: they catch a pathological regression (e.g. pickling frames), not noise.
            self.assertLess((cons["user_s"] + cons["sys_s"]) / cons["frames"] * 1e3, 1.0)
            for p in prod:
                self.assertLess((p["user_s"] + p["sys_s"]) / p["frames"] * 1e3, 1.0)


def _table(results: list[dict], seconds: float) -> str:
    lines = [
        "",
        f"shm transport: {RATE:.0f} frames/s of {FRAME[0]}x{FRAME[1]}x{FRAME[2]}, {PRODUCERS} producer processes "
        f"x {RATE / PRODUCERS:.0f} fps ({CHANNELS_PER_PRODUCER} channels, {SLOTS_PER_PRODUCER} slots each), "
        f"1 consumer process, window {seconds:.1f} s",
        f"{'variant':<8}{'side':<11}{'frames':>8}{'fps':>8}{'CPU/frame':>11}{'user':>9}{'sys':>9}"
        f"{'in-call':>10}{'cores':>8}   ms per frame; CPU = whole processes; in-call = transport only "
        "(producer: acquire + publish + connection thread; consumer: receive + release)",
    ]
    for r in results:
        prod, cons = r["producers"], r["consumer"]
        pf = sum(p["frames"] for p in prod)
        pw = max(p["window_s"] for p in prod)
        pu = sum(p["user_s"] for p in prod)
        ps = sum(p["sys_s"] for p in prod)
        pcall = sum(p["call_ns"] + p["conn_thread_ns"] for p in prod) / 1e6
        cf, cw = cons["frames"], cons["window_s"]
        cu, cs = cons["user_s"], cons["sys_s"]
        ccall = (cons["recv_ns"] + cons["release_ns"]) / 1e6
        lines.append(f"{r['variant']:<8}{'producers':<11}{pf:>8}{pf / pw:>8.1f}{(pu + ps) / pf * 1e3:>11.4f}"
                     f"{pu / pf * 1e3:>9.4f}{ps / pf * 1e3:>9.4f}{pcall / pf:>10.4f}{(pu + ps) / pw:>8.3f}")
        lines.append(f"{'':<8}{'consumer':<11}{cf:>8}{cf / cw:>8.1f}{(cu + cs) / cf * 1e3:>11.4f}"
                     f"{cu / cf * 1e3:>9.4f}{cs / cf * 1e3:>9.4f}{ccall / cf:>10.4f}{(cu + cs) / cw:>8.3f}")
        pw_ms = sum(p["write_ns"] for p in prod) / 1e6 / pf
        rd_ms = cons["read_ns"] / 1e6 / cf
        lat = cons["lat_us"]
        lines.append(f"{'':<8}frame write {pw_ms:.4f} ms, frame read {rd_ms:.4f} ms, consumer idle polling "
                     f"{cons['idle_ns'] / 1e6 / cw:.2f} ms/s, publish->receive p50 {lat.get('p50')} us, "
                     f"p99 {lat.get('p99')} us, max {lat.get('max')} us, drops {sum(p['drops'] for p in prod)}")
    return "\n".join(lines)


if __name__ == "__main__":
    unittest.main()
