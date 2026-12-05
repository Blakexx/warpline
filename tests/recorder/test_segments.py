"""THE SEGMENT OVERLAY (`warpline.recorder.segments`, docs/specs/record/sampling.md#the-segment-overlay): a kernel's sampled series
folded over the segments it stamps (`segment.begin`, `segment.end`), every segment of every launch into one, beside its roles'
phases placed within their segment; a kernel that stamps no segment gets none."""
import unittest

from warpline.recorder import sampling, segments
from tests.recorder.helpers import rec


def export(values: list[float], name: str = "smsp__warps_issue_stalled_barrier.avg") -> sampling.Export:
    s = sampling.Series(name, "warp", "x", values, 0)
    live = [i for i, v in enumerate(values) if v]
    s.start, s.end = live[0], live[-1] + 1
    return sampling.Export("e.csv", [1.5], [s])


class Segments(unittest.TestCase):
    def test_a_call_that_stamps_no_segment_is_one_segment(self):
        r = rec({"k/w0": ("search", [("launch.begin", 0), ("phase.a.begin", 0), ("phase.a.end", 100), ("launch.end", 100)])})
        seg = segments.segments(r)
        self.assertEqual((seg.spans, seg.declared), ([(0.0, 1.0)], False))

    def test_a_kernel_without_segment_stamps_is_its_whole_call_and_must_line_up_with_the_others(self):
        # one kernel's whole call (100) against another's four windows (25 each): they do not line up, and the overlay says so
        whole = segments.whole()
        lines = segments.table(segments.profile([([export([1, 2, 3, 4])], whole)]), [], whole, lengths=[100.0] + [25.0] * 4)
        self.assertIn("SEGMENTS DIFFER", lines[0])
        lines = segments.table(segments.profile([([export([1, 2, 3, 4])], whole)]), [], whole, lengths=[100.0, 102.0])
        self.assertNotIn("SEGMENTS DIFFER", lines[0])

    def test_segments_of_unlike_lengths_are_named(self):
        r = rec({"k/w0": ("fold", [("launch.begin", 0), ("segment.begin", 0), ("segment.end", 20), ("segment.begin", 20),
                                   ("segment.end", 40), ("segment.begin", 40), ("segment.end", 100), ("launch.end", 100)])})
        seg = segments.segments(r)
        self.assertGreater(seg.spread(), segments.TOLERANCE)
        lines = segments.table(segments.profile([export([1, 2, 3, 4])], seg, bins=2), [], seg)
        self.assertIn("SEGMENTS DIFFER", lines[0])

    def test_a_one_shot_kernels_segment_is_its_launch_and_its_phases_fall_within_it(self):
        r = rec({"k/w0": ("search", [("launch.begin", 0), ("segment.begin", 0), ("phase.a.begin", 0), ("phase.a.end", 25),
                                     ("phase.b.begin", 25), ("phase.b.end", 100), ("segment.end", 100), ("launch.end", 100)]),
                 "k/w1": ("writers", [("launch.begin", 0), ("phase.wait.begin", 10), ("phase.wait.end", 80),
                                      ("launch.end", 100)])})
        seg = segments.segments(r)
        self.assertEqual((seg.spans, seg.scope), ([(0.0, 1.0)], "k"))
        got = {(p.role, p.name): (round(p.begin, 2), round(p.end, 2)) for p in segments.phases(r, seg)}
        self.assertEqual(got, {("search", "phase.a"): (0.0, 0.25), ("search", "phase.b"): (0.25, 1.0),
                               ("writers", "phase.wait"): (0.1, 0.8)})
        # two launches, their samples a ramp over the launch: the fold is the ramp, each bin the mean of both
        prof = segments.profile([export([0, 1, 2, 3, 4, 0][1:] + [0]), export([1, 2, 3, 4])], seg, bins=4)
        self.assertEqual((prof.launches, prof.samples["smsp__warps_issue_stalled_barrier.avg"]), (2, 8))
        self.assertEqual(prof.series["smsp__warps_issue_stalled_barrier.avg"], [1.0, 2.0, 3.0, 4.0])
        lines = segments.table(prof, segments.phases(r, seg), seg)
        self.assertIn("1 segment(s) a call (from k), folded over 2 launch(es), 4 bins", lines[0])
        self.assertTrue(lines[2].split()[1:3] == ["a", "wait"])

    def test_every_ctas_phases_share_the_launchs_one_axis(self):
        # the search CTA lives 0-80, the writers' 0-100: the search's phase ends at 0.8 of the launch, never at its own end
        r = rec({"cta0/w0": ("search", [("launch.begin", 0), ("phase.least.begin", 40), ("phase.least.end", 80),
                                        ("launch.end", 80)]),
                 "cta1/w0": ("writers", [("launch.begin", 0), ("phase.write.begin", 80), ("phase.write.end", 100),
                                         ("launch.end", 100)])})
        got = {p.name: (round(p.begin, 2), round(p.end, 2)) for p in segments.phases(r)}
        self.assertEqual(got, {"phase.least": (0.4, 0.8), "phase.write": (0.8, 1.0)})

    def test_a_windowed_kernels_segments_are_its_windows_and_every_window_folds_into_one(self):
        stamps = [("launch.begin", 0)] + [m for w in range(4) for m in (("segment.begin", 25 * w), ("segment.end", 25 * w + 25))]
        r = rec({"k/w0": ("fold", stamps + [("launch.end", 100)])})
        seg = segments.segments(r)
        self.assertEqual(seg.spans, [(0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0)])
        # each window's first half high, second half low: every window folds onto that one shape
        prof = segments.profile([export([2, 1] * 4)], seg, bins=2)
        self.assertEqual(prof.series["smsp__warps_issue_stalled_barrier.avg"], [2.0, 1.0])


if __name__ == "__main__":
    unittest.main()
