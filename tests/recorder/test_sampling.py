import os
import tempfile
import unittest

from warpline.recorder import sampling
from tests.recorder.helpers import BARRIER, hump, synth, write_csv

P = 2.62


class Setup(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def csv(self, name, series, **kw):
        return write_csv(os.path.join(self.dir.name, name), series, **kw)



class Reading(Setup):
    def test_series_interval_passes_and_starts(self):
        a = synth(hump(), P, 100, start=40, tail=20)
        b = synth(hump(0.6), P, 100, start=40, tail=20, seed=2)
        c = [0.0] * 30 + [1.0] * 5 + [0.0] * 45          # a different sample count: its own pass
        exp = sampling.read_export(self.csv("a.csv", {"barrier": a, "wait": b, "drain": c}, interval=2.0))
        self.assertEqual(exp.interval, 2.0)
        self.assertEqual([s.short for s in exp.series], ["barrier", "wait", "drain"])
        self.assertEqual([s.group for s in exp.series], [0, 0, 1])
        self.assertEqual((exp.series[0].start, exp.series[0].end), (40, 140))
        self.assertEqual((exp.series[2].start, exp.series[2].end), (30, 35))

    def test_a_sparse_series_starts_with_its_pass(self):
        full = synth(hump(), P, 100, start=40, tail=20)
        sparse = [0.0] * len(full)
        sparse[120] = 3.0                                   # its own first nonzero sample is far from the start
        exp = sampling.read_export(self.csv("a.csv", {"barrier": full, "drain": sparse}))
        self.assertEqual(exp.series[1].start, 40)

    def test_a_pass_runs_where_its_sms_work_not_where_its_memory_does(self):
        # the profiler restores memory before each replayed pass: L2 reads traffic 25 samples before the SMs start, and a trace
        # after they stop; the pass's live span, and so the launch's length, is the SMs' own
        sm = [0.0] * 50 + [0.9] * 16 + [0.0] * 34
        l2 = [0.0] * 25 + [4.0] * 25 + [30.0] * 16 + [0.01] * 34
        exp = sampling.read_export(self.csv("a.csv", {"pmsampling:sm__cycles_active.avg.per_cycle_elapsed": sm,
                                                      "pmsampling:lts__throughput.avg.pct_of_peak_sustained_elapsed": l2}))
        self.assertEqual([(s.start, s.end) for s in exp.series], [(50, 66), (50, 66)])

    def test_nsight_compute_2026s_names_are_read_as_the_earlier_ones(self):
        # 2026 names the warp states `warpsampling:smsp__pcsamp_warps_issue_stalled_<r>` (and a `_not_issued` twin, not a
        # series of its own) and a unit's throughput `<UNIT>.TriageCompute.<metric>`; the readers' names are the earlier ones
        a = synth(hump(), P, 100, start=40, tail=20)
        row = lambda vs: f"{sum(vs) / len(vs)} (" + "; ".join(str(v) for v in vs) + ")"
        names = ["warpsampling:smsp__pcsamp_warps_issue_stalled_barrier",
                 "warpsampling:smsp__pcsamp_warps_issue_stalled_barrier_not_issued",
                 "TPC.TriageCompute.sm__inst_executed_realtime.avg.per_cycle_active", "profiler__pmsampler_interval_time",
                 "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio"]
        cells = [row(a), row(a), row(a), "1.5 (1.5; 1.5)", "19.8"]
        p = os.path.join(self.dir.name, "n.csv")
        with open(p, "w") as f:
            f.write(",".join(f'"{n}"' for n in names) + "\n" + ",".join('"u"' for _ in names) + "\n"
                    + ",".join(f'"{c}"' for c in cells) + "\n")
        exp = sampling.read_export(p)
        self.assertEqual([s.name for s in exp.series],
                         ["smsp__warps_issue_stalled_barrier.avg", "sm__inst_executed_realtime.avg.per_cycle_active"])
        self.assertEqual(exp.series[0].short, "barrier")
        self.assertEqual(sampling.sampled_name(BARRIER), "smsp__warps_issue_stalled_barrier.avg")

    def test_a_file_without_samples_or_interval_is_refused(self):
        p = os.path.join(self.dir.name, "x.csv")
        with open(p, "w") as f:
            f.write("a,b\nu,u\n1,2\n")
        with self.assertRaises(sampling.SamplingError):
            sampling.read_export(p)


if __name__ == "__main__":
    unittest.main()
