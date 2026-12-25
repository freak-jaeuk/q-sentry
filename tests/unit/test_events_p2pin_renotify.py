"""Pins of the re-notification guards (fix round P2, P2R-64, review cluster C046): only a notified
incident re-notifies (processor docstring rules 1, 2, 5 and 6). A pending incident (confirm_s > 0)
counts a new person without any line until its confirmed alarm; a silent incident (its first alarm
was held back by the hourly cap) never alarms, also once the cap has room again an hour later.

Mutants they kill (src/qsentry/events/processor.py; ids of the review): P11 drops ``inc.notified``
from the new-person re-notification in ``_on_candidate``, P37 drops it from the periodic one in
``_observe``. Before these tests both kept every unit test green. (The rule-state newcomers of an
ID-free incident have the same guard in ``_state_newcomers``; test_events_p2fix_a_newcomers pins it.)"""

import tempfile
import unittest

from tests import ROOT  # noqa: F401  (sets sys.path)
from tests.unit.test_events import FAR_RIGHT, Harness, kinds

LONG_DT = 1.0  # the hour-long stretches run at 1 fps (steps below 5 s keep the timeline continuous)


class Case(unittest.TestCase):
    def harness(self, d, **cfg) -> Harness:
        h = Harness(d, snapshot=False, clip=False, **cfg)  # media off: no media lines
        self.addCleanup(h.log.close)
        return h

    def silent_incident(self, h):
        """t=0: an incident alarms, the one alarm of the hour (max_alarms_per_hour 1), and ends at 0.2
        (release_s 0, merge_window_s 0: no cooldown). t=0.4: the same zone and rule fire again: a new
        incident whose first alarm is capped, a silent incident. One key, so this holds whether the cap
        counts per channel (now) or per zone and rule (an open question). Returns its event_id."""
        h.step(dict(tid=1))
        h.step(active=False)  # 0.2: released
        h.step(dict(tid=2))  # 0.4: capped -> silent, channel noisy
        c = h.candidates()[-1]
        self.assertEqual((c["t"], c["reason"]), (0.4, "rate_cap"))
        return c["event_id"]


class PendingIncidentTests(Case):
    """P11: with confirm_s 1 and renotify_new_person, a second person at 0.4 s raised 'alarm
    renotify' before the incident's first (confirmed) alarm at 1.0 s."""

    def test_a_new_person_while_pending_is_counted_but_never_renotified(self):
        with tempfile.TemporaryDirectory() as d:
            h = self.harness(d, confirm_s=1.0, renotify_new_person=True)
            h.step(dict(tid=1))  # t=0: opens, pending
            h.step(dict(tid=1), active=True, ids=(1,))  # 0.2
            h.step(dict(tid=2, box=FAR_RIGHT), active=True, ids=(1, 2))  # 0.4: a new person while pending
            h.run(6, active=True, ids=(1, 2))  # 0.6 .. 1.6: confirmed at 1.0
            ev, ca = h.events(), h.candidates()
            s = h.proc.stats(0)
        self.assertEqual(kinds(ev), [("alarm", "first")])
        alarm = ev[0]
        self.assertEqual((alarm["cause"], alarm["t"], alarm["persons"], alarm["count"]), ("confirmed", 1.0, 2, 2))
        self.assertEqual([(c["seq"], c["reason"]) for c in ca[:3]], [(0, "pending"), (1, "pending"), (2, "pending")])
        self.assertEqual((s["alarms_renotify"], s["updates"]), (0, 0))


class SilentIncidentTests(Case):
    """P37: with renotify_s 600, the silent incident attempted a periodic alarm every 600 s (capped,
    so the channel stayed noisy) and emitted one once the hour had passed. P11: with
    renotify_new_person, a new person joining the silent incident after the cap had room again
    (3600 s later) raised 'alarm renotify' for an incident that never alarmed."""

    CAP = dict(max_alarms_per_hour=1, merge_window_s=0.0, release_s=0.0)

    def test_a_silent_incident_never_renotifies_periodically(self):
        with tempfile.TemporaryDirectory() as d:
            h = self.harness(d, renotify_s=600.0, **self.CAP)
            silent = self.silent_incident(h)
            h.run(3700, active=True, ids=(2,), dt=LONG_DT)  # 0.6 .. 3699.6: the condition holds
            ev = h.events()
            s = h.proc.stats(0)
        self.assertEqual([e for e in ev if e.get("event_id") == silent], [])
        self.assertEqual([(e["kind"], e.get("notify") or e.get("reason") or e.get("state"), e["t"]) for e in ev],
                         [("alarm", "first", 0.0), ("end", "released", 0.2), ("channel", "noisy", 0.4),
                          ("channel", "normal", 3600.6)])  # the attempts at 0 and 0.4 left the hour
        self.assertEqual((s["alarms"], s["rate_capped"], s["noisy"], s["incidents_open"]), (1, 1, False, 1))

    def test_a_silent_incident_never_renotifies_a_new_person_after_the_hour(self):
        with tempfile.TemporaryDirectory() as d:
            h = self.harness(d, renotify_new_person=True, **self.CAP)
            silent = self.silent_incident(h)
            h.run(3605, active=True, ids=(2,), dt=LONG_DT)  # 0.6 .. 3604.6
            h.step(dict(tid=3, box=FAR_RIGHT), active=True, ids=(2, 3))  # 3605.6: a new person, far from 2
            h.run(5, active=True, ids=(2, 3))
            ev, ca = h.events(), h.candidates()
            s = h.proc.stats(0)
        self.assertEqual([e for e in ev if e.get("event_id") == silent], [])
        self.assertEqual(kinds(ev), [("alarm", "first"), ("end", "released"), ("channel", "noisy"),
                                     ("channel", "normal")])
        late = ca[-1]  # suppressed and counted in the silent incident
        self.assertEqual((late["t"], late["suppressed"], late["event_id"]), (3605.6, True, silent))
        self.assertEqual((s["alarms"], s["alarms_renotify"], s["updates"]), (1, 0, 0))


if __name__ == "__main__":
    unittest.main()
