"""Ground-truth format of the evaluation: parsing, strict validation (malformed files rejected with
the JSON path in the message), person-box interpolation and the nearest-sample hold."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.eval import GtError, check_boxes, load_gt, parse_gt
from tests.unit.test_eval_support import P1, P2, clip, ev, person

VALID = {
    "version": 1,
    "clips": [
        {"channel": "cam01", "duration_s": 60.0, "source": "a.mp4",
         "conditions": {"time": "night_ir", "weather": "fog", "distance": "mid"},
         "events": [
             {"id": "e1", "type": "intrusion", "zone": "fence", "t_on": 12.0, "t_off": 18.0,
              "boxes": [{"t": 10.0, "box": [0, 0, 10, 10]}, {"t": 20.0, "box": [10, 0, 20, 10]}]},
             {"id": "e2", "type": "loitering", "zone": "gate", "onset_t": 20.0, "t_on": 30.0, "t_off": 40.0,
              "boxes": [{"t": 20.0, "box": [0, 0, 10, 10], "person": "a"},
                        {"t": 20.0, "box": [50, 0, 60, 10], "person": "b"}]},
         ]},
        {"channel": "cam02", "duration_s": 3600, "normal": True, "start_s": 5,
         "ignore": [{"t0": 100, "t1": 160, "note": "reviewed: real event"}], "x_site": "north gate"},
    ],
}


class ParseTests(unittest.TestCase):
    def test_valid_file(self):
        g = parse_gt(VALID)
        self.assertEqual([c.channel for c in g.clips], ["cam01", "cam02"])
        c1, c2 = g.clips
        self.assertFalse(c1.normal)
        self.assertEqual(c1.conditions, (("time", "night_ir"), ("weather", "fog"), ("distance", "mid")))
        self.assertEqual(c1.condition("weather"), "fog")
        self.assertIsNone(c2.condition("weather"))
        self.assertEqual(c1.source, "a.mp4")
        e1, e2 = c1.events
        self.assertEqual((e1.id, e1.type, e1.zone, e1.t_on, e1.t_off, e1.onset_t),
                         ("e1", "intrusion", "fence", 12.0, 18.0, None))
        self.assertEqual(e2.onset_t, 20.0)
        self.assertEqual([p.name for p in e2.persons], ["a", "b"])
        self.assertTrue(c2.normal)
        self.assertEqual(c2.start_s, 5.0)
        self.assertEqual(c2.ignore[0].note, "reviewed: real event")
        self.assertEqual(g.event_count, 2)

    def test_load_from_file_records_provenance(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "gt.json"
            path.write_text(json.dumps(VALID), encoding="utf-8")
            g = load_gt(path)
            self.assertEqual(g.path, str(path))
            self.assertEqual(len(g.sha256), 64)
            for text, needle in (('{"clips": [', "not valid JSON"), ('{"clips": [], "clips": []}', "repeated key"),
                                 ('{"clips": [{"channel": "a", "duration_s": NaN, "normal": true}]}', "NaN")):
                path.write_text(text, encoding="utf-8")
                with self.assertRaises(GtError) as cm:
                    load_gt(path)
                self.assertIn(needle, str(cm.exception))
            path.write_bytes(b"\xff\xfe")
            with self.assertRaises(GtError):
                load_gt(path)
            with self.assertRaises(GtError) as cm:
                load_gt(Path(d) / "missing.json")
            self.assertIn("cannot read", str(cm.exception))

    def test_malformed_files_are_rejected_with_the_path(self):
        def bad(mutate, needle):
            data = copy.deepcopy(VALID)
            mutate(data)
            with self.assertRaises(GtError, msg=needle) as cm:
                parse_gt(data)
            self.assertIn(needle, str(cm.exception))

        e = lambda d: d["clips"][0]["events"][0]  # noqa: E731
        c = lambda d: d["clips"][0]  # noqa: E731
        bad(lambda d: d.update(version=2), "version")
        bad(lambda d: d.update(clips=[]), "clips")
        bad(lambda d: d.update(extra=1), "unknown key 'extra'")
        bad(lambda d: c(d).pop("channel"), "clips[0]: missing 'channel'")
        bad(lambda d: c(d).update(channel="cam 01"), "clips[0].channel")
        bad(lambda d: d["clips"][1].update(channel="cam01"), "used by another clip")
        bad(lambda d: c(d).update(duration_s=0), "clips[0].duration_s: must be > 0")
        bad(lambda d: c(d).update(duration_s="60"), "clips[0].duration_s: expected a finite number")
        bad(lambda d: c(d).update(duration_s=True), "clips[0].duration_s")
        bad(lambda d: c(d).update(normal="false"), "clips[0].normal")
        bad(lambda d: c(d).update(normal=True), "normal (event-free) clip cannot have events")
        bad(lambda d: d["clips"][1].update(normal=False), "no events")
        bad(lambda d: c(d).update(conditions={"time": "dusk"}), "clips[0].conditions.time")
        bad(lambda d: c(d).update(conditions={"light": "day"}), "unknown key 'light'")
        bad(lambda d: c(d).update(evnets=[]), "unknown key 'evnets'")
        bad(lambda d: e(d).pop("t_on"), "clips[0].events[0]: missing 't_on'")
        bad(lambda d: e(d).update(t_off=11.0), "clips[0].events[0].t_off: must be >= t_on")
        bad(lambda d: e(d).update(onset_t=13.0), "onset_t: must be <= t_on")
        bad(lambda d: c(d)["events"][1].update(id="e1"), "used by another event")
        bad(lambda d: e(d).update(id="a\nb"), "events[0].id")
        bad(lambda d: e(d).update(type="Intrusion"), "events[0].type")
        bad(lambda d: e(d).update(zone=""), "events[0].zone")
        bad(lambda d: e(d)["boxes"][0].update(box=[10, 0, 10, 10]), "boxes[0].box: need x2 > x1")
        bad(lambda d: e(d)["boxes"][0].update(box=[0, 0, 10]), "boxes[0].box: expected [x1, y1, x2, y2]")
        bad(lambda d: e(d)["boxes"][0].update(box=[0, 0, "10", 10]), "boxes[0].box")
        bad(lambda d: e(d)["boxes"][1].update(t=10.0), "a second sample at t=10")
        bad(lambda d: e(d).update(boxes={"t": 1}), "events[0].boxes")
        bad(lambda d: e(d)["boxes"][0].update(person=3), "person")
        bad(lambda d: d["clips"][1]["ignore"][0].pop("note"), "missing 'note'")
        bad(lambda d: d["clips"][1]["ignore"][0].update(note=" "), "review record")
        bad(lambda d: d["clips"][1]["ignore"][0].update(t1=50), "t1: must be >= t0")
        with self.assertRaises(GtError):
            parse_gt([VALID])

    def test_annotation_keys_and_null_boxes_are_allowed(self):
        data = copy.deepcopy(VALID)
        data["clips"][0]["events"][0]["x_comment"] = "annotator A"
        data["clips"][0]["x_camera"] = {"model": "any"}
        data["clips"][0]["events"][1]["boxes"] = None
        self.assertFalse(parse_gt(data).clips[0].events[1].has_boxes)

    def test_box_check_depends_on_zone_only_types(self):
        g = parse_gt({"clips": [clip("c1", [ev("e1", 10.0, boxes=[]), ev("e2", 20.0, type="crowd", boxes=[])])]})
        with self.assertRaises(GtError) as cm:
            check_boxes(g, {"crowd"})
        self.assertIn("e1", str(cm.exception))
        check_boxes(g, {"crowd", "intrusion"})


class InterpolationTests(unittest.TestCase):
    def event(self, samples):
        return parse_gt({"clips": [clip("c1", [ev("e1", 10.0, boxes=samples)])]}).clips[0].events[0]

    def test_linear_between_samples(self):
        e = self.event([{"t": 10.0, "box": [0, 0, 10, 10]}, {"t": 20.0, "box": [10, 0, 30, 20]}])
        self.assertEqual(e.boxes_at(15.0), [(5.0, 0.0, 20.0, 15.0)])
        self.assertEqual(e.boxes_at(10.0), [(0.0, 0.0, 10.0, 10.0)])
        self.assertEqual(e.boxes_at(20.0), [(10.0, 0.0, 30.0, 20.0)])
        self.assertEqual(e.boxes_at(12.5), [(2.5, 0.0, 15.0, 12.5)])

    def test_samples_in_any_order(self):
        e = self.event([{"t": 20.0, "box": [10, 0, 30, 20]}, {"t": 10.0, "box": [0, 0, 10, 10]}])
        self.assertEqual(e.boxes_at(15.0), [(5.0, 0.0, 20.0, 15.0)])

    def test_nearest_sample_within_half_a_second(self):
        e = self.event([{"t": 10.0, "box": [0, 0, 10, 10]}, {"t": 20.0, "box": [10, 0, 30, 20]}])
        self.assertEqual(e.boxes_at(9.5), [(0.0, 0.0, 10.0, 10.0)])  # exactly 0.5 s before
        self.assertEqual(e.boxes_at(9.49), [])
        self.assertEqual(e.boxes_at(20.5), [(10.0, 0.0, 30.0, 20.0)])
        self.assertEqual(e.boxes_at(20.51), [])
        self.assertEqual(e.boxes_at(21.0, hold_s=1.0), [(10.0, 0.0, 30.0, 20.0)])

    def test_single_sample(self):
        e = self.event([{"t": 10.0, "box": [0, 0, 10, 10]}])
        self.assertEqual(e.boxes_at(10.3), [(0.0, 0.0, 10.0, 10.0)])
        self.assertEqual(e.boxes_at(10.6), [])

    def test_several_people(self):
        e = self.event(person(P1, 0.0, 30.0, "a") + person(P2, 5.0, 8.0, "b"))
        self.assertEqual(e.boxes_at(6.0), [tuple(P1), tuple(P2)])
        self.assertEqual(e.boxes_at(20.0), [tuple(P1)])


if __name__ == "__main__":
    unittest.main()
