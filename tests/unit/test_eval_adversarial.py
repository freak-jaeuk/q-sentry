"""Adversarial tests of the evaluation harness (qsentry.eval): inputs the builder's tests did not try.

Each class names the defect it reproduces. Expectations are computed by hand, or by a brute-force
reference written from the matching rules (analysis 8.3) and compared on seeded random clips.
"""

import builtins
import dataclasses
import hashlib
import json
import math
import random
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from tests import ROOT
from qsentry.common.event_types import Candidate, RuleOutput, RuleState, RuleType, Trigger
from qsentry.eval import (EvalConfig, GtError, InputError, build_report, evaluate, format_text, iou, match_clip,
                          parse_gt, parse_mapping, read_run)
from qsentry.eval import inputs as eval_inputs
from qsentry.eval.inputs import AlarmRecord, RunData, SuppressedRecord
from qsentry.eval.report import _units
from tests.unit.test_eval_support import (FAR, P1, P2, P3, alarm, cand, clip, ev, evaluate_one, gt, match_one,
                                          person, write_jsonl)

try:
    from qsentry.events import EventLog, EventProcessor, EventsConfig
except ImportError:  # pragma: no cover - only without the incident layer
    EventProcessor = None

BIG = int("1" + "0" * 400)  # a JSON integer beyond the float range


def counts(res):
    return len(res.matches), len(res.false_alarms), len(res.misses), len(res.duplicates)


# ---------------------------------------------------------------------- D1: ids with a trailing newline
class TrailingNewlineIdTests(unittest.TestCase):
    """re.match with '^...$' accepts 'fence\\n' ('$' matches before a final newline). A GT zone
    'fence\\n' then never equals the alarms' 'fence': every event silently becomes an FN."""

    def test_gt_ids_must_match_whole(self):
        for key, value, where in (("zone", "z1\n", "events[0].zone"), ("type", "intrusion\n", "events[0].type"),
                                  ("id", "e1\n", "events[0].id")):
            e = ev("e1", 10.0)
            e[key] = value
            with self.assertRaises(GtError, msg=key) as cm:
                parse_gt({"clips": [clip("c1", [e])]})
            self.assertIn(where, str(cm.exception))
        with self.assertRaises(GtError) as cm:
            parse_gt({"clips": [clip("c1\n", [ev("e1", 10.0)])]})
        self.assertIn("clips[0].channel", str(cm.exception))

    def test_mapping_and_zone_only_ids_must_match_whole(self):
        for bad in ("cam01\n=A", "cam01=A\n", "1:cam01\n=A", "²:cam01=A"):
            with self.assertRaises(InputError, msg=repr(bad)):
                parse_mapping([bad])
        with self.assertRaises(ValueError):
            EvalConfig(zone_only_types={"crowd\n"})


# ---------------------------------------------------------------------- D2: integers beyond the float range
class HugeIntegerTests(unittest.TestCase):
    """JSON integers have no size limit; math.isfinite(10**400) raises OverflowError, which escaped
    as a traceback (exit status 1, the --gate failure code) instead of exit 2 with a message."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.d = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_gt_number_fields(self):
        for mutate, where in ((lambda c: c.update(duration_s=BIG), "clips[0].duration_s"),
                              (lambda c: c["events"][0].update(t_on=BIG), "events[0].t_on"),
                              (lambda c: c["events"][0]["boxes"][0].update(box=[0, 0, BIG, 10]), "boxes[0].box")):
            c = clip("c1", [ev("e1", 10.0)])
            mutate(c)
            with self.assertRaises(GtError, msg=where) as cm:
                parse_gt({"clips": [c]})
            self.assertIn(where, str(cm.exception))

    def test_events_lines(self):
        path = self.d / "events.jsonl"
        for key in ("t", "evidence_t", "onset_t", "dwell_s"):
            line = '{"kind": "alarm", "ch": "c1", "type": "intrusion", "zone": "z1", "t": 1.0, "boxes": []}'
            obj = json.loads(line)
            obj[key] = 0
            text = json.dumps(obj).replace(f'"{key}": 0', f'"{key}": {BIG}')
            path.write_text('{"kind": "update", "ch": "c1", "t": 0.5}\n' + text + "\n", encoding="utf-8")
            with self.assertRaises(InputError, msg=key) as cm:
                read_run(path)
            self.assertIn(f"{path}:2: '{key}' must be a finite number", str(cm.exception))
            run = read_run(path, skip_bad_lines=True)
            self.assertEqual((run.alarms, len(run.bad_lines)), ([], 1))
        cands = self.d / "candidates.jsonl"
        cands.write_text('{"suppressed": true, "ch": "c1", "type": "intrusion", "zone": "z1", "t": ' + str(BIG)
                         + ', "boxes": []}\n', encoding="utf-8")
        path.write_text("", encoding="utf-8")
        with self.assertRaises(InputError) as cm:
            read_run(path, cands)
        self.assertIn("candidates.jsonl:1: 't' must be a finite number", str(cm.exception))

    def test_box_coordinate_is_unusable_like_infinity(self):
        path = self.d / "events.jsonl"
        path.write_text('{"kind": "alarm", "ch": "c1", "type": "intrusion", "zone": "z1", "t": 1.0, "boxes": '
                        f'[[0, 0, {BIG}, 5], [0, 0, 1e400, 5], [0, 0, 10, 10]]}}\n', encoding="utf-8")
        (a,) = read_run(path).alarms
        self.assertEqual((a.boxes, a.bad_boxes), (((0.0, 0.0, 10.0, 10.0),), 2))

    def test_config_values(self):
        for bad in (dict(confidence=BIG), dict(window_s=(BIG, 1.0)), dict(fa_target=BIG), dict(iou=BIG),
                    dict(unit_s=BIG), dict(confidence="0.9")):
            with self.assertRaises(ValueError, msg=str(bad)[:40]):
                EvalConfig(**bad)


# ---------------------------------------------------------------------- D6: bounds that keep the report finite
class BoundsTests(unittest.TestCase):
    def test_duration_and_window_bounds(self):
        with self.assertRaises(GtError) as cm:
            parse_gt({"clips": [clip("n1", duration_s=2e9)]})
        self.assertIn("at most", str(cm.exception))
        self.assertEqual(parse_gt({"clips": [clip("n1", duration_s=1e9)]}).clips[0].duration_s, 1e9)
        for w in ((-1e5, 10.0), (-2.0, 1e300), (-2.0, 86400.5)):
            with self.assertRaises(ValueError, msg=str(w)):
                EvalConfig(window_s=w)
        self.assertEqual(EvalConfig(window_s=(-86400, 86400)).window_s, (-86400.0, 86400.0))

    def test_sub_second_units_are_rejected(self):
        for bad in (1e-9, 0.5, 0.999):
            with self.assertRaises(ValueError, msg=str(bad)):
                EvalConfig(unit_s=bad)
        for ok in (0.0, 1.0, 60.0):
            self.assertEqual(EvalConfig(unit_s=ok).unit_s, ok)


# ---------------------------------------------------------------------- D6: units without per-unit lists
def units_reference(c, unit_s, times):
    """The per-unit loop (the builder's algorithm), as the oracle for small clips."""
    d, s = c.duration_s, c.start_s
    n = 1 if unit_s <= 0.0 else max(1, int(math.floor(d / unit_s + 1e-9)))
    step = d if unit_s <= 0.0 else unit_s
    hit = [False] * n
    for t in times:
        i = 0 if unit_s <= 0.0 else int(math.floor((t - s) / unit_s))
        hit[min(max(i, 0), n - 1)] = True
    counted = with_alarm = 0
    for i in range(n):
        u0 = s + i * step
        u1 = s + d if i == n - 1 else s + (i + 1) * step
        if any(sp.t0 < u1 and sp.t1 > u0 for sp in c.ignore):
            continue
        counted += 1
        with_alarm += hit[i]
    return counted, with_alarm


class UnitCountTests(unittest.TestCase):
    """Specificity units were materialised one by one ([False] * n and a loop over n units): a
    31-year clip or a tiny unit_s allocated gigabytes on a shared server and a non-finite unit
    index raised OverflowError. The counts must stay exactly those of the per-unit definition."""

    def test_same_counts_as_the_per_unit_definition(self):
        rng = random.Random(20261126)
        for case in range(400):
            unit_s = rng.choice([0.0, 1.0, 7.5, 60.0, 61.3])
            duration = rng.choice([rng.uniform(0.5, 600.0), round(rng.uniform(1, 600)), 180.0, 179.999999999])
            start = rng.choice([0.0, 0.0, rng.uniform(-50.0, 50.0), 7.5])
            grid = [start + k * (unit_s or 60.0) for k in range(12)]
            spans = []
            for _ in range(rng.randint(0, 3)):
                t0 = rng.choice(grid + [rng.uniform(start - 30, start + duration + 30)])
                t1 = t0 + rng.choice([0.0, 0.5, unit_s, 2 * unit_s, rng.uniform(0, 200)])
                spans.append({"t0": t0, "t1": t1, "note": "review"})
            c = parse_gt({"clips": [clip("n1", duration_s=duration, start_s=start, ignore=spans)]}).clips[0]
            times = [rng.choice(grid + [start + duration, start - 1.0, start + duration + 5.0,
                                        rng.uniform(start - 10, start + duration + 10)]) for _ in range(rng.randint(0, 6))]
            self.assertEqual(_units(c, unit_s, times), units_reference(c, unit_s, times), (case, unit_s, duration))

    def test_hand_computed(self):
        c = parse_gt({"clips": [clip("n1", duration_s=150.0, ignore=[{"t0": 60.0, "t1": 60.0, "note": "r"},
                                                                     {"t0": 119.0, "t1": 121.0, "note": "r"}])]})
        # units [0, 60) and [60, 150]; the zero-length span at 60 overlaps neither (t1 > u0 is strict),
        # [119, 121] overlaps the second one -> 1 unit counted, the alarm at 30 hits it
        self.assertEqual(_units(c.clips[0], 60.0, [30.0, 130.0]), (1, 1))

    def test_non_finite_unit_index(self):
        c = parse_gt({"clips": [clip("n1", duration_s=60.0, start_s=-1e308)]}).clips[0]
        self.assertEqual(_units(c, 1.0, [1.7e308, -1.7e308]), (60, 2))  # t - start_s overflows to inf

    def test_a_31_year_clip_in_bounded_memory(self):
        # Run in a child with a 2 GiB address-space limit: the per-unit list of 1e9 units needs 8 GB
        code = (
            "import resource, sys, time\n"
            "soft, hard = resource.getrlimit(resource.RLIMIT_AS)\n"
            "cap = 2 << 30 if hard == resource.RLIM_INFINITY else min(2 << 30, hard)\n"
            "resource.setrlimit(resource.RLIMIT_AS, (cap, hard))\n"
            f"sys.path.insert(0, {str(ROOT / 'src')!r})\n"
            "import qsentry\n"
            "from qsentry.eval import EvalConfig, build_report, evaluate, parse_gt\n"
            "from qsentry.eval.inputs import AlarmRecord, RunData\n"
            "g = parse_gt({'clips': [{'channel': 'n1', 'duration_s': 1e9, 'normal': True,\n"
            "                         'ignore': [{'t0': 100.0, 't1': 200.0, 'note': 'review'}]}]})\n"
            "alarms = [AlarmRecord(1, i + 1, 'n1', 'intrusion', 'z1', t, t) for i, t in\n"
            "          enumerate((5.5, 150.0, 200.0, 1e8 + 0.5, 9.99e8))]\n"
            "t0 = time.process_time()\n"
            "n = build_report(evaluate(g, [RunData(1, 'x', alarms=alarms)], EvalConfig(unit_s=1.0)))['summary']['normal']\n"
            "print(n['units'], n['units_with_alarm'], n['fp'], round(time.process_time() - t0, 3))\n"
        )
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
        self.assertEqual(res.returncode, 0, res.stderr[-2000:])
        units, with_alarm, fp, cpu = res.stdout.split()
        # units [100, 101) ... [199, 200) overlap [100, 200]: 100 dropped; alarms at 150 and 200 are ignored
        self.assertEqual((int(units), int(with_alarm), int(fp)), (10**9 - 100, 3, 3))
        self.assertLess(float(cpu), 5.0)


# ---------------------------------------------------------------------- D13: over-long lines
class LongLineTests(unittest.TestCase):
    """readline() without a limit read a file without newlines (a wrong file, a raw dump) into
    memory whole."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.d = Path(self._tmp.name)
        self._saved = (eval_inputs.MAX_LINE_BYTES, eval_inputs._CHUNK)
        eval_inputs.MAX_LINE_BYTES, eval_inputs._CHUNK = 200, 16

    def tearDown(self):
        eval_inputs.MAX_LINE_BYTES, eval_inputs._CHUNK = self._saved
        self._tmp.cleanup()

    def test_long_line_is_malformed_and_skipped_in_chunks(self):
        ok = json.dumps({"kind": "alarm", "ch": "c1", "type": "intrusion", "zone": "z1", "t": 1.0, "boxes": []})
        long_line = json.dumps({"kind": "update", "pad": "x" * 1000})
        exact = json.dumps({"kind": "update", "pad": "y" * 300})[:200] + "\n"  # 201 bytes with the newline
        path = self.d / "events.jsonl"
        path.write_text(ok + "\n" + long_line + "\n" + exact + ok.replace("1.0", "2.0") + "\n", encoding="utf-8")
        with self.assertRaises(InputError) as cm:
            read_run(path)
        self.assertIn(":2: line longer than 200 bytes", str(cm.exception))
        sizes: list[int] = []

        class Recorder:  # records how much each readline returned
            def __init__(self, f):
                self.f = f

            def readline(self, *args):
                raw = self.f.readline(*args)
                sizes.append(len(raw))
                return raw

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                self.f.close()

        with mock.patch.object(eval_inputs, "open", lambda p, mode="r": Recorder(builtins.open(p, mode)), create=True):
            run = read_run(path, skip_bad_lines=True)
        self.assertLessEqual(max(sizes), 201)  # never more than the limit + 1 byte in memory
        self.assertEqual([(a.line, a.t) for a in run.alarms], [(1, 1.0), (4, 2.0)])
        self.assertEqual([b.split(": ", 1)[1] for b in run.bad_lines], ["line longer than 200 bytes"] * 2)
        self.assertEqual(run.events_sha256, hashlib.sha256(path.read_bytes()).hexdigest())
        path.write_text(ok + "\n" + "z" * 1000, encoding="utf-8")  # no final newline
        run = read_run(path, skip_bad_lines=True)
        self.assertEqual((len(run.alarms), len(run.bad_lines)), (1, 1))
        self.assertEqual(run.events_sha256, hashlib.sha256(path.read_bytes()).hexdigest())


# ---------------------------------------------------------------------- D4: ignore spans on clips with events
class IgnoreSpanOnPositiveClipTests(unittest.TestCase):
    """Ignore spans were applied before matching: on a clip with events, a reviewed span over an
    event's window removed the alarm that matched it and turned the TP into an FN."""

    def test_a_tp_is_never_ignored(self):
        c = clip("c1", [ev("e1", 10.0, 15.0, boxes=person(P1))], duration_s=60.0,
                 ignore=[{"t0": 9.0, "t1": 30.0, "note": "review: an unlabelled second person"}])
        res = match_one(c, [alarm(10.5, boxes=[P1]), alarm(11.0, boxes=[FAR]), alarm(28.0, boxes=[FAR]),
                            alarm(40.0, boxes=[FAR])])
        self.assertEqual(counts(res), (1, 1, 0, 0))
        self.assertEqual(res.matches[0].alarm.t, 10.5)
        self.assertEqual([x.alarm.t for x in res.ignored], [11.0, 28.0])  # would be duplicates / FP otherwise
        self.assertEqual([(f.alarm.t, f.reason) for f in res.false_alarms], [(40.0, "window")])

    def test_normal_clips_unchanged(self):
        c = clip("n1", duration_s=120.0, ignore=[{"t0": 10.0, "t1": 20.0, "note": "review"}])
        res = match_one(c, [alarm(15.0), alarm(30.0)])
        self.assertEqual(([x.alarm.t for x in res.ignored], [f.alarm.t for f in res.false_alarms]), ([15.0], [30.0]))


# ---------------------------------------------------------------------- the matching rules against a brute force
def reference_match(c, alarms, suppressed, cfg):
    """Analysis 8.3 written out literally (quadratic loops), for comparison."""
    w0, w1 = cfg.window_s
    e = 1e-6
    al = sorted(alarms, key=lambda a: (a.t, a.run, a.line))
    evs = sorted(c.events, key=lambda x: (x.t_on, x.id))

    def box_ok(event, boxes, bt):
        if event.type in cfg.zone_only_types:
            return True, None
        gts = event.boxes_at(bt, cfg.box_hold_s)
        if not gts or not boxes:
            return False, None
        best = max(iou(g, b) for g in gts for b in boxes)
        return best >= cfg.iou - 1e-9, best

    def in_window(t, event):
        return event.t_on + w0 - e <= t <= event.t_on + w1 + e

    taken, tps = set(), {}
    for event in evs:
        for i, a in enumerate(al):
            if i in taken or (a.type, a.zone) != (event.type, event.zone) or not in_window(a.t, event):
                continue
            ok, best = box_ok(event, a.boxes, a.box_t)
            if ok:
                taken.add(i)
                tps[event.id] = (a.line, best)
                break
    misses, used = {}, set()
    ss = sorted(suppressed, key=lambda s: (s.t, s.run, s.line))
    for event in evs:
        if event.id in tps:
            continue
        misses[event.id] = None
        for j, s in enumerate(ss):
            if j in used or (s.type, s.zone) != (event.type, event.zone) or not in_window(s.t, event):
                continue
            if box_ok(event, s.boxes, s.t)[0]:
                used.add(j)
                misses[event.id] = s.line
                break
    ignored, dups, fps = [], {}, {}
    for i, a in enumerate(al):
        if i in taken:
            continue
        if any(sp.t0 - e <= a.t <= sp.t1 + e for sp in c.ignore):
            ignored.append(a.line)
            continue
        of = next((x.id for x in evs if x.id in tps and (x.type, x.zone) == (a.type, a.zone)
                   and x.t_on + w0 - e <= a.t <= max(x.t_off, x.t_on) + w1 + e), None)
        if of is not None:
            dups[a.line] = of
            continue
        same = [x for x in evs if (x.type, x.zone) == (a.type, a.zone)]
        inside = [x for x in same if in_window(a.t, x)]
        if not same:
            fps[a.line] = ("no_gt", None)
        elif not inside:
            fps[a.line] = ("window", None)
        elif not a.boxes:
            fps[a.line] = ("no_alarm_box", None)
        else:
            bests = [b for b in (box_ok(x, a.boxes, a.box_t)[1] for x in inside) if b is not None]
            fps[a.line] = ("iou", max(bests)) if bests else ("no_gt_box", None)
    return tps, misses, dups, fps, ignored


HALF = [125.0, 100.0, 225.0, 300.0]  # IoU with P1 = 75 / 125 = 0.6
EDGE = [130.0, 100.0, 230.0, 300.0]  # IoU with P1 = 70 / 130 = 0.538
LOW = [180.0, 100.0, 280.0, 300.0]  # IoU with P1 = 20 / 180 = 0.111
BOXES = [P1, P2, P3, FAR, HALF, EDGE, LOW]


def random_clip(rng):
    events = []
    for k in range(rng.randint(0, 7)):
        typ = rng.choice(["intrusion", "intrusion", "loitering", "crowd"])
        t_on = rng.randrange(0, 200) * 0.2
        people = []
        for p in range(rng.randint(1, 2)):
            b0, b1 = rng.choice(BOXES), rng.choice(BOXES)
            s0 = t_on + rng.choice([-3.0, -1.0, 0.0, 2.0])
            people += [{"t": s0, "box": b0, "person": f"p{p}"},
                       {"t": s0 + rng.choice([0.0, 4.0, 15.0]) + 0.2, "box": b1, "person": f"p{p}"}]
        events.append({"id": f"e{k}", "type": typ, "zone": rng.choice(["z1", "z2"]), "t_on": t_on,
                       "t_off": t_on + rng.choice([0.0, 0.4, 3.0, 12.0, 25.0]),
                       "boxes": [] if typ == "crowd" else people})
    spans = []
    for _ in range(rng.randint(0, 2)):
        t0 = rng.randrange(0, 250) * 0.2
        spans.append({"t0": t0, "t1": t0 + rng.choice([0.0, 1.0, 6.0]), "note": "review"})
    c = {"channel": "c1", "duration_s": 60.0, "events": events} if events else \
        {"channel": "c1", "duration_s": 60.0, "normal": True}
    c["ignore"] = spans
    alarms = []
    for i in range(rng.randint(0, 18)):
        t = rng.randrange(-15, 260) * 0.2
        boxes = tuple(tuple(rng.choice(BOXES)) for _ in range(rng.choice([0, 1, 1, 2])))
        alarms.append(AlarmRecord(run=1, line=i + 1, channel="c1", type=rng.choice(["intrusion", "loitering", "crowd"]),
                                  zone=rng.choice(["z1", "z2"]), t=t, box_t=t - rng.choice([0.0, 0.0, 0.4, 1.0]),
                                  boxes=boxes))
    suppressed = []
    for j in range(rng.randint(0, 6)):
        t = rng.randrange(0, 250) * 0.2
        suppressed.append(SuppressedRecord(run=1, line=j + 1, channel="c1", type=rng.choice(["intrusion", "loitering"]),
                                           zone=rng.choice(["z1", "z2"]), t=t,
                                           boxes=(tuple(rng.choice(BOXES)),), reason="merged"))
    return parse_gt({"clips": [c]}).clips[0], alarms, suppressed


class ReferenceMatchingTests(unittest.TestCase):
    def test_random_clips_match_the_brute_force(self):
        rng = random.Random(8300)
        configs = [EvalConfig(), EvalConfig(window_s=(-1.0, 4.0), iou=0.5), EvalConfig(window_s=(0.0, 0.0))]
        tried = {"tp": 0, "dup": 0, "ignored": 0}
        for case in range(600):
            c, alarms, suppressed = random_clip(rng)
            cfg = configs[case % len(configs)]
            res = match_clip(c, alarms, suppressed, cfg)
            got = ({m.event.id: (m.alarm.line, m.iou) for m in res.matches},
                   {x.event.id: (None if x.suppressed is None else x.suppressed.line) for x in res.misses},
                   {d.alarm.line: d.event.id for d in res.duplicates},
                   {f.alarm.line: (f.reason, f.best_iou) for f in res.false_alarms},
                   [x.alarm.line for x in res.ignored])
            self.assertEqual(got, reference_match(c, alarms, suppressed, cfg), case)
            tried["tp"] += len(res.matches)
            tried["dup"] += len(res.duplicates)
            tried["ignored"] += len(res.ignored)
        self.assertTrue(all(v > 20 for v in tried.values()), tried)  # the random clips exercise every outcome


# ---------------------------------------------------------------------- D7 / D8: cost of long clips and many clips
class ScalingTests(unittest.TestCase):
    """Duplicates and FP reasons scanned every GT event of the clip for each alarm, and evaluate()
    scanned every alarm of a run for each channel: one day-long annotated clip, or a run
    of thousands of clips, took seconds to minutes (quadratic)."""

    def test_one_long_clip(self):
        events, alarms, line = [], [], 0
        for i in range(5000):
            t_on = 10.0 + 20.0 * i
            events.append({"id": f"e{i:05d}", "type": "intrusion", "zone": "z1", "t_on": t_on, "t_off": t_on + 5.0,
                           "boxes": [{"t": t_on - 3.0, "box": P1}, {"t": t_on + 16.0, "box": P1}]})
            for j, box in enumerate((P1, FAR, FAR, FAR)):  # a TP and three duplicates
                line += 1
                alarms.append(AlarmRecord(1, line, "c1", "intrusion", "z1", t_on + 0.5 + j, t_on + 0.5 + j, (tuple(box),)))
            line += 1  # an FP 17 s after t_on: past the duplicate interval, before the next window
            alarms.append(AlarmRecord(1, line, "c1", "intrusion", "z1", t_on + 16.0, t_on + 16.0, (tuple(FAR),)))
        g = parse_gt({"clips": [{"channel": "c1", "duration_s": 100100.0, "events": events}]})
        t0 = time.process_time()
        b = build_report(evaluate(g, [RunData(1, "x", alarms=alarms)]))["summary"]["types"]["intrusion"]
        cpu = time.process_time() - t0
        self.assertEqual((b["tp"], b["fp"], b["fn"], b["duplicates"]), (5000, 5000, 0, 15000))
        self.assertEqual(b["fp_reasons"], {"window": 5000})
        self.assertLess(cpu, 3.0)  # quadratic: about 9 s on this server

    def test_many_clips_in_one_run(self):
        clips, alarms = [], []
        for i in range(8000):
            ch = f"c{i:05d}"
            clips.append({"channel": ch, "duration_s": 60.0, "events": [
                {"id": f"{ch}-e", "type": "intrusion", "zone": "z1", "t_on": 10.0, "t_off": 12.0,
                 "boxes": [{"t": 0.0, "box": P1}, {"t": 60.0, "box": P1}]}]})
            alarms += [AlarmRecord(1, 4 * i + j + 1, ch, "intrusion", "z1", 10.5 + j, 10.5 + j, (tuple(P1),))
                       for j in range(4)]
        g = parse_gt({"clips": clips})
        t0 = time.process_time()
        ev_ = evaluate(g, [RunData(1, "x", alarms=alarms)])
        cpu = time.process_time() - t0
        self.assertEqual(sum(len(r.matches) for r in ev_.clips), 8000)
        self.assertEqual(sum(len(r.duplicates) for r in ev_.clips), 24000)
        self.assertLess(cpu, 2.0)  # quadratic: about 7 s on this server


# ---------------------------------------------------------------------- D5: the entry (dwell) error
class EntryErrorTests(unittest.TestCase):
    """An alarm's onset_t is its incident's onset. A re-notification for a new person carries the
    first person's onset, so |alarm onset - GT onset| reported a dwell error of seconds for a
    perfect alarm. The error must come from the alarm's own person: t - dwell_s."""

    def report(self, alarms):
        c = clip("c1", [ev("e1", 20.0, 40.0, type="loitering", zone="g", onset_t=10.0, boxes=person(P1)),
                        ev("e2", 25.0, 40.0, type="loitering", zone="g", onset_t=15.0, boxes=person(P2))])
        return build_report(evaluate_one([c], alarms))["summary"]["types"]["loitering"]

    def test_renotification_uses_its_own_dwell(self):
        first = alarm(20.0, type="loitering", zone="g", boxes=[P1], onset_t=10.0)
        renotify = alarm(25.0, type="loitering", zone="g", boxes=[P2], onset_t=10.0, notify="renotify")
        b = self.report([first, dataclasses.replace(renotify, dwell_s=10.0)])
        self.assertEqual(b["tp"], 2)
        self.assertEqual((b["onset_error_s"]["n"], b["onset_error_s"]["max"]), (2, 0.0))

    def test_renotification_without_dwell_is_left_out(self):
        b = self.report([alarm(20.0, type="loitering", zone="g", boxes=[P1], onset_t=10.3),
                         alarm(25.0, type="loitering", zone="g", boxes=[P2], onset_t=10.0, notify="renotify")])
        self.assertEqual(b["tp"], 2)
        self.assertEqual((b["onset_error_s"]["n"], b["onset_error_s"]["max"]), (1, 0.3))

    def test_dwell_error_is_the_must03_ac4_error(self):
        a = alarm(20.6, type="loitering", zone="g", boxes=[P1], onset_t=10.0)
        b = self.report([dataclasses.replace(a, dwell_s=9.8)])  # the alarm saw the entry at 10.8
        self.assertAlmostEqual(b["onset_error_s"]["max"], 0.8, places=6)  # |9.8 - (20.6 - 10.0)|

    def test_absurd_dwell_values_keep_the_report_finite(self):
        a = alarm(20.6, type="loitering", zone="g", boxes=[P1], onset_t=10.0)
        b2 = alarm(25.0, type="loitering", zone="g", boxes=[P2], onset_t=10.0)
        b = self.report([dataclasses.replace(x, dwell_s=-1.7e308) for x in (a, b2)])
        json.dumps(b, allow_nan=False)
        self.assertEqual(b["onset_error_s"]["n"], 2)


@unittest.skipIf(EventProcessor is None, "qsentry.events not available")
class IncidentLayerRenotifyTests(unittest.TestCase):
    """The real incident layer (video-clock mode) with renotify_new_person: P1 enters the zone at
    10 s, P2 at 15 s, T = 10 s. The re-notification for P2 carries onset_t 10.0 (the incident's)
    and dwell_s 10.0 (P2's own)."""

    def test_dwell_error_of_a_new_person_renotification(self):
        def cand_(seq, t, track, box, entry):
            return Candidate(channel_id="cam01", channel_idx=0, seq=seq, pts=int(round(t * 90000)), t_s=t,
                             rule_id="r1", rule_type=RuleType.LOITERING, zone_id="g", trigger=Trigger.TRACK,
                             subject=f"track:{track}", onset_s=entry, severity=2, ruleset_id="0123456789abcdef",
                             track_ids=(track,), boxes=(tuple(box),), classes=(0,), count=1, dwell_s=t - entry)

        with tempfile.TemporaryDirectory() as d:
            log = EventLog(Path(d), live=False)
            proc = EventProcessor(["cam01"], EventsConfig(snapshot=False, clip=False, renotify_new_person=True), log,
                                  live=False)
            cands = {100: [(1, P1, 10.0)], 125: [(2, P2, 15.0)]}
            for seq in range(0, 301):
                t = round(seq * 0.2, 6)
                cs = tuple(cand_(seq, t, tr, box, entry) for tr, box, entry in cands.get(seq, ()))
                ids = tuple(i for i, (a, b) in ((1, (10.0, 40.0)), (2, (15.0, 40.0))) if a <= t <= b)
                st = RuleState("r1", active=bool(ids), count=len(ids), track_ids=ids)
                proc.process(RuleOutput("cam01", 0, seq, t, wall_s=t, observed=True, candidates=cs, states=(st,)))
            proc.stop()
            log.close()
            run = read_run(Path(d) / "events.jsonl", Path(d) / "candidates.jsonl")
        self.assertEqual([(a.notify, a.t, a.onset_t, a.dwell_s) for a in run.alarms],
                         [("first", 20.0, 10.0, 10.0), ("renotify", 25.0, 10.0, 10.0)])
        g = gt(clip("cam01", [ev("e1", 20.0, 40.0, type="loitering", zone="g", onset_t=10.0, boxes=person(P1)),
                              ev("e2", 25.0, 40.0, type="loitering", zone="g", onset_t=15.0, boxes=person(P2))]))
        b = build_report(evaluate(g, [run]))["summary"]["types"]["loitering"]
        self.assertEqual((b["tp"], b["fp"], b["fn"]), (2, 0, 0))
        self.assertEqual(b["onset_error_s"]["n"], 2)
        self.assertLessEqual(b["onset_error_s"]["max"], 1e-3)  # was 5.0 (|10 - 15|)


# ---------------------------------------------------------------------- D10 / D11: sample-size claims
class SampleSizeClaimTests(unittest.TestCase):
    def positives(self, n, night_ir: int = 0):
        clips = [clip(f"p{i:03d}", [ev(f"p{i:03d}-e", 10.0, 12.0)],
                      **({"conditions": {"time": "night_ir"}} if i < night_ir else {})) for i in range(n)]
        return build_report(evaluate_one(clips, [alarm(10.5, ch=f"p{i:03d}") for i in range(n)]))

    def test_whole_count_values_are_first_crossings(self):
        # 61/68 passes, yet 63/71 (floor(0.9 x 71) = 63) has a lower bound of 0.793: '68' is where the
        # bound is first reached with whole detections, not a size from which every set passes
        from qsentry.eval import wilson_interval
        self.assertGreaterEqual(wilson_interval(61, 68)[0], 0.80)
        self.assertLess(wilson_interval(63, 71)[0], 0.80)
        text = format_text(self.positives(3))
        self.assertIn("first reached at 68", text)
        self.assertIn("at 67 when the bound is rounded to 3 decimals", text)
        self.assertNotIn("from 68", text)
        self.assertNotIn("from 67", text)

    def test_ac5_asks_for_67_positives(self):
        r = self.positives(64)
        b = r["summary"]["types"]["intrusion"]
        self.assertEqual((b["gt_events"], b["positives_enough"], b["positives_ac5"]), (64, True, False))
        self.assertEqual(r["sample_size"]["ac5_positives"], 67)
        # P2D-07: counted in positive clips, with at least one night IR clip
        self.assertIn("MUST-04 AC5 asks for at least 67 positive clips per rule (at least 1 night IR); fewer: "
                      "intrusion 64 clip(s) (night IR 0)", format_text(r))
        b = self.positives(67)["summary"]["types"]["intrusion"]
        self.assertTrue(b["positives_ac5"])
        self.assertIn("fewer: intrusion 67 clip(s) (night IR 0)", format_text(self.positives(67)))
        self.assertNotIn("AC5 asks", format_text(self.positives(67, night_ir=1)))
        with self.assertRaises(ValueError):
            EvalConfig(ac5_positives=0)


# ---------------------------------------------------------------------- D12: alarms outside the clip span
class OutsideSpanTests(unittest.TestCase):
    """duration_s and start_s set the hours and units of normal footage. An alarm at 300 s on a clip
    declared 60 s long was clamped into the last unit and counted against 60 s: FA/ch·h 60x too
    high with no word in the report."""

    def test_alarms_outside_the_declared_span_are_noted(self):
        clips = [clip("n1", duration_s=60.0), clip("n2", duration_s=60.0, start_s=100.0)]
        alarms = [alarm(300.0, ch="n1"), alarm(60.9, ch="n1"), alarm(98.5, ch="n2"), alarm(99.5, ch="n2")]
        r = build_report(evaluate_one(clips, alarms))
        self.assertEqual(r["inputs"]["alarms_outside_span"], [{"clip": "n1", "alarms": 1}, {"clip": "n2", "alarms": 1}])
        self.assertEqual([c["alarms_outside_span"] for c in r["clips"]], [1, 1])
        self.assertIn("2 alarm(s) lie outside their clip's span", format_text(r))
        self.assertEqual(r["summary"]["normal"]["fp"], 4)  # still counted: the note tells to check the GT
        clean = build_report(evaluate_one([clip("n1", duration_s=60.0)], [alarm(59.0, ch="n1")]))
        self.assertEqual(clean["inputs"]["alarms_outside_span"], [])
        self.assertNotIn("outside their clip's span", format_text(clean))


if __name__ == "__main__":
    unittest.main()
