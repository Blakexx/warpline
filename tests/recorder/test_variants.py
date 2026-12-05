"""A SET OF VARIANTS one kernel (`warpline.recorder.variants`): each variant's launch length from its samples, the promise
(a stamped variant's launch within the cost bound of the plain one's), the timeline of the stamped variants that keep it, and
the segment overlay of the plain variant's samples over the segments a stamped variant declares (the whole call where it
stamps none)."""
import json
import os
import tempfile
import unittest

from warpline.recorder import record, variants
from tests.recorder.helpers import hump, rec, synth, write_csv

P = 2.6


def launch(path, live, total=None):
    """A launch's export: `live` samples of a hump between idle ones, `total` long."""
    vals = synth(hump(0.3, 0.12, 8.0, 1.0), P, live, seed=3, noise=0.1)
    pad = [0.0] * ((total or live + 20) - live)
    return write_csv(path, {"barrier": pad[:10] + [abs(v) + 0.1 for v in vals] + pad[10:]})


class Set(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.p = lambda n: os.path.join(self.d.name, n)
        for i in range(3):
            launch(self.p(f"plain{i}.csv"), 100)
        launch(self.p("near.csv"), 102)
        launch(self.p("far.csv"), 130)
        stamped = rec({"k/w0": ("search", [("launch.begin", 0), ("phase.a.begin", 0), ("phase.a.end", 40),
                                           ("phase.b.begin", 40), ("phase.b.end", 100), ("launch.end", 100)])})
        record.dump(stamped, self.p("near.json"))
        self.manifest = {"kernel": "k", "variants": [
            {"name": "plain", "plain": True, "stamps": None, "samples": ["plain0.csv", "plain1.csv", "plain2.csv"]},
            {"name": "near", "stamps": "near.json", "samples": ["near.csv"]},
            {"name": "far", "stamps": None, "samples": ["far.csv"]},
            {"name": "bare", "stamps": "near.json", "samples": []}]}

    def write(self):
        path = self.p("m.json")
        with open(path, "w") as f:
            json.dump(self.manifest, f)
        return path

    def test_the_promise_is_each_variants_launch_against_the_plain_ones(self):
        res = variants.run(self.write())
        by = {v.name: v for v in res.variants}
        self.assertEqual({k: v.status for k, v in by.items()}, {"plain": "plain", "near": "ok", "far": "over", "bare": "unchecked"})
        self.assertTrue(1.0 < by["near"].ratio < 1.04 and 1.1 < by["far"].ratio < 1.4, (by["near"].ratio, by["far"].ratio))
        e = by["plain"].exports[0]
        span = max(s.end - s.start for s in e.series if s.start is not None)
        self.assertEqual(by["plain"].launch_us, span * e.interval)        # the live span times the interval
        text = variants.format_set(res)
        for needle in ("COST +", "not the same kernel", "the promise is not checked"):
            self.assertIn(needle, text)
        json.dumps(variants.to_dict(res))

    def test_the_segment_overlay_folds_the_plain_samples_over_the_whole_call_where_no_segment_is_stamped(self):
        res = variants.run(self.write())
        self.assertIn("one stamped variant that passes (near, 1 record(s))", res.timeline_note)
        self.assertIn("the whole call one segment", res.segment_text)
        self.assertIn("folded over 4 launch(es)", res.segment_text)          # plain's 3 and near's 1

    def test_a_manifest_needs_exactly_one_plain_variant(self):
        self.manifest["variants"][1]["plain"] = True
        with self.assertRaises(variants.SetError):
            variants.run(self.write())


if __name__ == "__main__":
    unittest.main()
