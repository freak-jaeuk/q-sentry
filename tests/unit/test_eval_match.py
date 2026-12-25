"""Event matching of the evaluation (analysis 8.3): window edges, IoU at the threshold, chronological
1:1 matching, duplicates against FPs, 'missed because of merging' (MUST-05 AC2), the loitering
t_on convention, zone-only types and ignore spans. Expectations are computed by hand."""

import unittest

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.eval import EvalConfig, GtError, iou
from tests.unit.test_eval_support import (FAR, P1, P2, P3, alarm, cand, clip, ev, evaluate_one, match_one,
                                          person)


def counts(res):
    return len(res.matches), len(res.false_alarms), len(res.misses), len(res.duplicates)


class IouTests(unittest.TestCase):
    def test_values(self):
        self.assertEqual(iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)
        self.assertEqual(iou((0, 0, 10, 10), (10, 0, 20, 10)), 0.0)  # touching
        self.assertEqual(iou((0, 0, 100, 100), (0, 0, 100, 30)), 0.3)  # nested: 3000 / 10000
        self.assertEqual(iou((0, 0, 130, 100), (70, 0, 200, 100)), 0.3)  # shifted: 6000 / 20000
        self.assertAlmostEqual(iou((0, 0, 10, 10), (5, 5, 15, 15)), 25 / 175)


class WindowTests(unittest.TestCase):
    def one(self, t, t_on=10.0, config=None):
        return match_one(clip("c1", [ev("e1", t_on, t_on + 5)]), [alarm(t)], config=config)

    def test_edges_match(self):
        for t in (8.0, 20.0):  # exactly t_on - 2 and t_on + 10
            res = self.one(t)
            self.assertEqual(counts(res), (1, 0, 0, 0), t)
            self.assertAlmostEqual(res.matches[0].latency_s, t - 10.0)

    def test_just_outside_is_a_miss_and_a_false_alarm(self):
        for t in (7.999, 20.001):
            res = self.one(t)
            self.assertEqual(counts(res), (0, 1, 1, 0), t)
            self.assertEqual(res.false_alarms[0].reason, "window")

    def test_float_rounding_at_the_edge(self):
        # 0.1 + 10 is not exactly 10.1 in binary; the 6-decimal times of the files still match
        self.assertEqual(counts(self.one(10.1, t_on=0.1)), (1, 0, 0, 0))
        c = clip("c1", [ev("e1", 0.1, 5.0, boxes=person(P1, -5.0, 30.0))])
        self.assertEqual(counts(match_one(c, [alarm(-1.9)])), (1, 0, 0, 0))
        self.assertEqual(counts(match_one(c, [alarm(-1.901)])), (0, 1, 1, 0))

    def test_window_is_configurable(self):
        cfg = EvalConfig(window_s=(-1.0, 5.0))
        self.assertEqual(counts(self.one(8.5, config=cfg)), (0, 1, 1, 0))
        self.assertEqual(counts(self.one(9.0, config=cfg)), (1, 0, 0, 0))
        self.assertEqual(counts(self.one(15.0, config=cfg)), (1, 0, 0, 0))
        self.assertEqual(counts(self.one(15.5, config=cfg)), (0, 1, 1, 0))


class BoxTests(unittest.TestCase):
    def one(self, gt_box, alarm_boxes, config=None, **kw):
        c = clip("c1", [ev("e1", 10.0, 15.0, boxes=person(gt_box))])
        return match_one(c, [alarm(10.5, boxes=alarm_boxes, **kw)], config=config)

    def test_iou_exactly_at_the_threshold_matches(self):
        for gt_box, box in (([0, 0, 130, 100], [70, 0, 200, 100]), ([0, 0, 100, 100], [0, 0, 100, 30])):
            res = self.one(gt_box, [box])
            self.assertEqual(counts(res), (1, 0, 0, 0))
            self.assertEqual(res.matches[0].iou, 0.3)

    def test_iou_just_below_the_threshold(self):
        res = self.one([0, 0, 130, 100], [[70.1, 0, 200.1, 100]])  # 5990 / 20010
        self.assertEqual(counts(res), (0, 1, 1, 0))
        self.assertEqual(res.false_alarms[0].reason, "iou")
        self.assertAlmostEqual(res.false_alarms[0].best_iou, 5990 / 20010)

    def test_threshold_is_configurable(self):
        self.assertEqual(counts(self.one([0, 0, 130, 100], [[70, 0, 200, 100]], EvalConfig(iou=0.5))), (0, 1, 1, 0))

    def test_any_alarm_box_may_overlap(self):
        self.assertEqual(counts(self.one(P1, [FAR, P1])), (1, 0, 0, 0))

    def test_alarm_without_usable_box(self):
        res = self.one(P1, [])
        self.assertEqual(res.false_alarms[0].reason, "no_alarm_box")

    def test_interpolated_and_held_gt_boxes(self):
        moving = [{"t": 10.0, "box": [0, 0, 100, 100]}, {"t": 20.0, "box": [100, 0, 200, 100]}]
        c = clip("c1", [ev("e1", 12.0, 18.0, boxes=moving)])
        res = match_one(c, [alarm(15.0, boxes=[[50, 0, 150, 100]])])
        self.assertEqual(res.matches[0].iou, 1.0)
        # after the last sample the box is held for 0.5 s, then the person has no box
        self.assertEqual(counts(match_one(c, [alarm(20.5, boxes=[[100, 0, 200, 100]])])), (1, 0, 0, 0))
        res = match_one(c, [alarm(20.6, boxes=[[100, 0, 200, 100]])])
        self.assertEqual(counts(res), (0, 1, 1, 0))
        self.assertEqual(res.false_alarms[0].reason, "no_gt_box")

    def test_boxes_are_compared_at_the_evidence_time(self):
        # the person runs: at 19 s at x 0..100, at 20 s at x 300..400; an alarm raised at 20 s by
        # confirmation carries the boxes of its evidence seen at 19 s
        runner = [{"t": 19.0, "box": [0, 0, 100, 100]}, {"t": 20.0, "box": [300, 0, 400, 100]}]
        c = clip("c1", [ev("e1", 18.0, 25.0, boxes=runner)])
        self.assertEqual(counts(match_one(c, [alarm(20.0, boxes=[[0, 0, 100, 100]], box_t=19.0)])), (1, 0, 0, 0))
        self.assertEqual(counts(match_one(c, [alarm(20.0, boxes=[[0, 0, 100, 100]])])), (0, 1, 1, 0))

    def test_several_people_in_one_event(self):
        c = clip("c1", [ev("e1", 10.0, 15.0, boxes=person(P1, name="a") + person(P2, name="b"))])
        self.assertEqual(counts(match_one(c, [alarm(10.5, boxes=[P2])])), (1, 0, 0, 0))


class ChronologicalTests(unittest.TestCase):
    def test_two_close_events_each_take_one_alarm(self):
        c = clip("c1", [ev("e1", 10.0, 20.0, boxes=person(P1)), ev("e2", 11.0, 20.0, boxes=person(P2))])
        res = match_one(c, [alarm(10.4, boxes=[P1, P2]), alarm(11.4, boxes=[P1, P2])])
        self.assertEqual(counts(res), (2, 0, 0, 0))
        self.assertEqual({m.event.id: m.alarm.t for m in res.matches}, {"e1": 10.4, "e2": 11.4})

    def test_one_alarm_never_matches_two_events(self):
        c = clip("c1", [ev("e1", 10.0, 20.0, boxes=person(P1)), ev("e2", 11.0, 20.0, boxes=person(P2))])
        res = match_one(c, [alarm(10.4, boxes=[P1, P2])])
        self.assertEqual(counts(res), (1, 0, 1, 0))
        self.assertEqual(res.matches[0].event.id, "e1")
        self.assertEqual(res.misses[0].event.id, "e2")

    def test_events_go_in_t_on_order_not_file_order(self):
        # e1 (t_on 10) can only use the first alarm; e2 (t_on 10.5) could use either. Taking e2 first
        # would leave e1 without an alarm.
        c = clip("c1", [ev("e2", 10.5, 20.0, boxes=person(P2)), ev("e1", 10.0, 20.0, boxes=person(P1))])
        res = match_one(c, [alarm(10.8, boxes=[P2]), alarm(10.6, boxes=[P1, P2])])
        self.assertEqual(counts(res), (2, 0, 0, 0))
        self.assertEqual({m.event.id: m.alarm.t for m in res.matches}, {"e1": 10.6, "e2": 10.8})

    def test_earliest_valid_alarm_wins(self):
        res = match_one(clip("c1", [ev("e1", 10.0, 11.0)]), [alarm(12.0), alarm(9.5, boxes=[FAR]), alarm(10.5)])
        self.assertEqual(res.matches[0].alarm.t, 10.5)
        self.assertEqual(sorted(d.alarm.t for d in res.duplicates), [9.5, 12.0])

    def test_type_and_zone_must_be_equal(self):
        res = match_one(clip("c1", [ev("e1", 10.0, 15.0)]), [alarm(10.5, type="loitering"), alarm(10.5, zone="z2")])
        self.assertEqual(counts(res), (0, 2, 1, 0))
        self.assertEqual([f.reason for f in res.false_alarms], ["no_gt", "no_gt"])


class DuplicateTests(unittest.TestCase):
    def test_exact_counts(self):
        c = clip("c1", [ev("e1", 10.0, 40.0, boxes=person(P1)), ev("e2", 100.0, 105.0, boxes=person(P2))],
                 duration_s=200.0)
        alarms = [
            alarm(10.5, boxes=[P1]),  # TP e1
            alarm(25.0, boxes=[], notify="renotify"),  # duplicate of e1 (interval [8, 50])
            alarm(49.9, boxes=[P1]),  # duplicate
            alarm(50.1, boxes=[P1]),  # FP: after the interval, outside e2's window [98, 110]
            alarm(9.0, boxes=[FAR]),  # duplicate: in the interval, before the TP
            alarm(101.0, boxes=[FAR]),  # FP: in e2's window, no overlap -> e2 is FN
            alarm(30.0, type="loitering"),  # FP: no loitering GT
            alarm(30.0, zone="z2"),  # FP: no GT in zone z2
        ]
        r = evaluate_one([c], alarms)
        res = r.clips[0]
        self.assertEqual(counts(res), (1, 4, 1, 3))
        self.assertEqual(sorted(d.alarm.t for d in res.duplicates), [9.0, 25.0, 49.9])
        self.assertEqual(sorted((f.alarm.t, f.alarm.type, f.reason) for f in res.false_alarms),
                         [(30.0, "intrusion", "no_gt"), (30.0, "loitering", "no_gt"), (50.1, "intrusion", "window"),
                          (101.0, "intrusion", "iou")])
        from qsentry.eval import build_report
        types = build_report(r)["summary"]["types"]
        it = types["intrusion"]
        self.assertEqual((it["tp"], it["fp"], it["fn"], it["duplicates"], it["alarms"], it["gt_events"]),
                         (1, 3, 1, 3, 7, 2))
        self.assertEqual((it["recall"], it["precision"]), (0.5, 0.25))
        self.assertAlmostEqual(it["f1"], 2 / 6, places=6)  # 2 TP / (2 TP + FP + FN)
        self.assertAlmostEqual(it["duplicate_ratio"], 3 / 7, places=6)
        self.assertEqual(it["duplicates_per_tp"], 3.0)
        self.assertEqual(it["fp_reasons"], {"iou": 1, "no_gt": 1, "window": 1})
        self.assertEqual((types["loitering"]["fp"], types["loitering"]["gt_events"]), (1, 0))

    def test_duplicates_need_a_matched_event(self):
        res = match_one(clip("c1", [ev("e1", 10.0, 40.0)]), [alarm(10.5, boxes=[FAR]), alarm(30.0)])
        self.assertEqual(counts(res), (0, 2, 1, 0))
        self.assertEqual([f.reason for f in res.false_alarms], ["iou", "window"])

    def test_interval_of_an_instantaneous_event(self):
        c = clip("c1", [ev("e1", 10.0, 10.0, type="line_crossing", zone="l1")])
        res = match_one(c, [alarm(t, type="line_crossing", zone="l1") for t in (10.2, 19.9, 20.1)])
        self.assertEqual([m.alarm.t for m in res.matches], [10.2])
        self.assertEqual([d.alarm.t for d in res.duplicates], [19.9])
        self.assertEqual([f.alarm.t for f in res.false_alarms], [20.1])

    def test_a_duplicate_goes_to_the_earliest_matched_event(self):
        c = clip("c1", [ev("e1", 10.0, 30.0, boxes=person(P1)), ev("e2", 12.0, 30.0, boxes=person(P2))])
        res = match_one(c, [alarm(10.5, boxes=[P1]), alarm(12.5, boxes=[P2]), alarm(20.0, boxes=[P3])])
        self.assertEqual(counts(res), (2, 0, 0, 1))
        self.assertEqual(res.duplicates[0].event.id, "e1")

    def test_a_later_event_takes_an_alarm_before_it_becomes_a_duplicate(self):
        c = clip("c1", [ev("e1", 10.0, 30.0, boxes=person(P1)), ev("e2", 20.0, 30.0, boxes=person(P2))])
        res = match_one(c, [alarm(10.5, boxes=[P1]), alarm(20.5, boxes=[P2])])
        self.assertEqual(counts(res), (2, 0, 0, 0))


class MergingTests(unittest.TestCase):
    def test_missed_because_of_merging(self):
        c = clip("c1", [ev("e1", 10.0, 30.0, boxes=person(P1)), ev("e2", 12.0, 30.0, boxes=person(P2)),
                        ev("e3", 14.0, 30.0, boxes=person(P3))])
        res = match_one(c, [alarm(10.2, boxes=[P1])],
                        [cand(12.2, boxes=[P2], reason="merged"), cand(14.2, boxes=[FAR], reason="merged")])
        self.assertEqual(counts(res), (1, 0, 2, 0))
        by_id = {m.event.id: m for m in res.misses}
        self.assertEqual(by_id["e2"].suppressed.reason, "merged")
        self.assertEqual(by_id["e2"].suppressed.t, 12.2)
        self.assertIsNone(by_id["e3"].suppressed)  # its only candidate does not overlap e3's person

    def test_a_suppressed_candidate_explains_one_miss_only(self):
        c = clip("c1", [ev("e1", 10.0, 30.0, boxes=person(P1)), ev("e2", 12.0, 30.0, boxes=person(P2)),
                        ev("e3", 13.0, 30.0, boxes=person(P2))])
        res = match_one(c, [alarm(10.2, boxes=[P1])], [cand(13.5, boxes=[P2])])
        self.assertEqual([(m.event.id, m.suppressed is not None) for m in res.misses], [("e2", True), ("e3", False)])

    def test_window_and_reasons_in_the_report(self):
        c = clip("c1", [ev("e1", 10.0, 30.0, boxes=person(P1)), ev("e2", 12.0, 30.0, boxes=person(P2)),
                        ev("e3", 40.0, 45.0, boxes=person(P1)), ev("e4", 60.0, 65.0, boxes=person(P2))],
                 duration_s=120.0)
        r = evaluate_one([c], [alarm(10.2, boxes=[P1])],
                         [cand(12.2, boxes=[P2], reason="merged"), cand(40.0, boxes=[P1], reason="cooldown"),
                          cand(72.1, boxes=[P2], reason="rate_cap")])  # 72.1 > 60 + 10: too late for e4
        from qsentry.eval import build_report
        it = build_report(r)["summary"]["types"]["intrusion"]
        self.assertEqual((it["tp"], it["fn"], it["missed_suppressed"]), (1, 3, 2))
        self.assertEqual(it["missed_suppressed_by_reason"], {"cooldown": 1, "merged": 1})


class LoiteringExampleTests(unittest.TestCase):
    """Analysis 8.3: with T = 10 s an alarm comes 10.6-11.45 s after the zone
    entry; t_on = entry + T puts it inside the window, t_on = entry would put it outside."""

    def test_t_on_is_entry_plus_t(self):
        entry = 100.0
        for offset in (10.6, 11.45):
            c = clip("c1", [ev("e1", entry + 10.0, entry + 30.0, type="loitering", zone="g", onset_t=entry)],
                     duration_s=200.0)
            res = match_one(c, [alarm(entry + offset, type="loitering", zone="g", onset_t=entry + 0.2)])
            self.assertEqual(counts(res), (1, 0, 0, 0))
            self.assertAlmostEqual(res.matches[0].latency_s, offset - 10.0)

    def test_t_on_at_the_entry_would_miss(self):
        c = clip("c1", [ev("e1", 100.0, 130.0, type="loitering", zone="g")], duration_s=200.0)
        res = match_one(c, [alarm(110.6, type="loitering", zone="g")])
        self.assertEqual(counts(res), (0, 1, 1, 0))
        self.assertEqual(res.false_alarms[0].reason, "window")

    def test_onset_error_and_latency_in_the_report(self):
        c = clip("c1", [ev("e1", 110.0, 130.0, type="loitering", zone="g", onset_t=100.0)], duration_s=200.0)
        from qsentry.eval import build_report
        lo = build_report(evaluate_one([c], [alarm(110.6, type="loitering", zone="g", onset_t=100.4)]))
        b = lo["summary"]["types"]["loitering"]
        self.assertAlmostEqual(b["latency_s"]["p50"], 0.6)
        self.assertAlmostEqual(b["onset_error_s"]["max"], 0.4)


class ZoneOnlyAndIgnoreTests(unittest.TestCase):
    def test_zone_only_types_skip_the_box_test(self):
        c = clip("c1", [ev("e1", 10.0, 20.0, type="crowd", boxes=[])])
        res = match_one(c, [alarm(11.0, type="crowd", boxes=[])])
        self.assertEqual(counts(res), (1, 0, 0, 0))
        self.assertIsNone(res.matches[0].iou)

    def test_box_matched_type_without_boxes_is_rejected(self):
        c = clip("c1", [ev("e1", 10.0, 20.0, boxes=[])])
        with self.assertRaises(GtError):
            evaluate_one([c], [alarm(11.0)])
        cfg = EvalConfig(zone_only_types={"intrusion"})
        self.assertEqual(len(evaluate_one([c], [alarm(11.0, boxes=[])], config=cfg).clips[0].matches), 1)

    def test_alarms_in_ignore_spans_are_not_counted(self):
        c = clip("c1", duration_s=600.0, ignore=[{"t0": 100.0, "t1": 160.0, "note": "review: real event"}])
        res = match_one(c, [alarm(100.0), alarm(120.0), alarm(160.0), alarm(170.0)])
        self.assertEqual([x.alarm.t for x in res.ignored], [100.0, 120.0, 160.0])
        self.assertEqual([(f.alarm.t, f.reason) for f in res.false_alarms], [(170.0, "no_gt")])


if __name__ == "__main__":
    unittest.main()
