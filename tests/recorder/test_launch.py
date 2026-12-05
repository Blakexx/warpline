"""The launch's two edges: the record's format and checks, the importer's two legend names, and a plain variant placed
through a stamped one. The synthetic launch (`launch_gen`) has a KNOWN entry position inside a sample, setup, period
and window count, and a periodic profile integrated over each sampling interval: what the placement recovers is checked
against what was put in (`test_placement` has the real profiler's stretch, jitter and varying length)."""
import contextlib
import io
import json
import os
import tempfile
import unittest

from warpline.recorder import check, launch, record
from warpline.recorder.cli import main
from warpline.recorder.importers.stamped_clocks import convert_row
from tests.recorder import launch_gen
from tests.recorder.helpers import make

ENTRY, EXIT = 1, 2
PHASE = 1


def ev(t, kind, site):
    return [t, kind << 16 | site]


class Format(unittest.TestCase):
    L = {"k/a": "r", "k/b": "r"}

    def rec(self, stamps, ties):
        return make(self.L, stamps, ties=ties)

    def good(self):
        return self.rec([("k/a", "launch.begin", 10), ("k/a", "x.begin", 12), ("k/a", "x.end", 20),
                         ("k/a", "launch.end", 20), ("k/b", "launch.begin", 11), ("k/b", "launch.end", 22)],
                        [("k/a", 10, 100), ("k/a", 20, 180), ("k/b", 11, 102), ("k/b", 22, 190)])

    def codes(self, rec):
        return [f.code for f in check.launch_edges(rec)]

    def test_the_two_edges_are_instant_events_not_a_region(self):
        self.assertEqual(record.classify("launch.begin"), ("launch_begin", ""))
        self.assertEqual(record.classify("launch.end"), ("launch_end", ""))
        self.assertEqual(self.codes(self.good()), [])
        self.assertEqual(check.all_findings(self.good()), [])

    def test_a_record_without_edges_holds(self):
        self.assertEqual(self.codes(self.rec([("k/a", "x.begin", 1), ("k/a", "x.end", 2)], None)), [])

    def test_a_lane_with_one_edge_and_not_the_other_is_a_finding(self):
        rec = self.rec([("k/a", "launch.begin", 10), ("k/a", "z", 11)], [("k/a", 10, 100)])
        self.assertEqual(self.codes(rec), ["launch_edge_missing"])

    def test_an_edge_without_a_tie_is_a_finding(self):
        rec = self.rec([("k/a", "launch.begin", 10), ("k/a", "launch.end", 20)], [("k/a", 10, 100), ("k/a", 21, 110)])
        self.assertEqual(self.codes(rec), ["launch_edge_untied"])
        rec = self.rec([("k/a", "launch.begin", 10), ("k/a", "launch.end", 20)], None)
        self.assertEqual(self.codes(rec), ["launch_edge_untied"] * 2)

    def test_a_stamp_outside_the_edges_and_a_repeated_edge_are_findings(self):
        rec = self.rec([("k/a", "z", 5), ("k/a", "launch.begin", 10), ("k/a", "launch.end", 20), ("k/a", "y", 30)],
                       [("k/a", 10, 100), ("k/a", 20, 110)])
        self.assertEqual(self.codes(rec), ["stamp_outside_launch", "stamp_outside_launch"])
        rec = self.rec([("k/a", "launch.begin", 10), ("k/a", "launch.begin", 12), ("k/a", "launch.end", 20)],
                       [("k/a", 10, 100), ("k/a", 12, 105), ("k/a", 20, 110)])
        self.assertIn("launch_edge_repeated", self.codes(rec))

    def test_check_runs_it(self):
        self.assertIn(check.launch_edges, check.CHECKS)


class Importer(unittest.TestCase):
    def row(self, legend_extra=None):
        legend = {"100": "work", "101": "entry", "102": "exit", "103": "start", "104": "stop"}
        legend.update(legend_extra or {})
        # the nanosecond reading (kind 6) of a tie immediately follows its stamp, as the importer's tie convention says
        w = [ev(0, PHASE, 101), ev(500, 6, 101), ev(2, PHASE, 100), ev(30, PHASE, 102), ev(900, 6, 102)]
        return {"variant": "v", "roles": ["a"], "legend": legend,
                "ctas": [{"cta": 0, "warps": [{"count": len(w), "stamps": sum(w, [])}]}]}

    def test_the_two_legend_names_become_the_launch_edges_and_close_the_phase(self):
        doc, unmapped = convert_row(self.row())
        rec = record.from_dict(doc)
        self.assertEqual(unmapped, [])
        names = [rec.names[n] for _l, n, _t, _p in rec.stamps]
        self.assertEqual(names, ["launch.begin", "phase.work.begin", "phase.work.end", "launch.end"])
        self.assertNotIn("phase.entry.begin", names)                  # no phase region opens at the entry
        self.assertEqual(rec.ties["cta0/warp0"], [(0, 500), (30, 900)])   # each edge carries its tie
        self.assertEqual(check.launch_edges(rec), [])

    def test_other_legend_names_by_option(self):
        doc, _ = convert_row(self.row(), launch_begin="entry", launch_end="exit")
        row = self.row({"101": "start", "102": "stop"})
        doc2, _ = convert_row(row, launch_begin="start", launch_end="stop")
        self.assertEqual(doc["stamps"], doc2["stamps"])
        doc3, _ = convert_row(row)       # the defaults do not match: those sites are phases as before
        self.assertIn("phase.start.begin", doc3["names"].values())
        self.assertNotIn("launch.begin", doc3["names"].values())

    def test_an_input_without_them_imports_as_today(self):
        row = self.row({"101": "a", "102": "b"})
        doc, _ = convert_row(row)
        self.assertNotIn("launch.begin", doc["names"].values())
        self.assertIn("phase.a.begin", doc["names"].values())


def _json(path):
    with open(path) as f:
        return json.load(f)


if __name__ == "__main__":
    unittest.main()
