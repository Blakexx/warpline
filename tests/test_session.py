"""THE SESSION (docs/guides/run-layer.md#a-session): `warpline session SPEC -o DIR` runs one piece of work's variants one after
another, each with its run manifest, writes the recorder's variant set and has the recorder merge it. The task and the profiler
are `tests/run_stub.py`'s stand-ins (as `tests/test_run.py`'s), the sampled pages a synthetic series, so no test needs a GPU."""
import json
import os
import sys

from tests.recorder.helpers import hump, synth, write_csv
from tests.test_run import PLACE, STUB, Run, call
from warpline import session


#: a sampled launch's period, in samples
P = 2.6


def samples(path, period, n=200):
    """A launch's sampled export: three stall series with a hump each."""
    return write_csv(path, {"barrier": synth(hump(0.3, 0.12, 8.0, 1.0), period, n, seed=1, noise=0.2),
                            "wait": synth(hump(0.6, 0.12, 5.0, 1.0), period, n, seed=2, noise=0.2)})


def spec(**variants):
    return {"format": session.FORMAT, "kernel": PLACE, "variants": [{"name": k, **v} for k, v in variants.items()]}


class Written(Run):
    def write(self, doc):
        path = self.tmp / "session.json"
        path.write_text(json.dumps(doc))
        return str(path)


class Spec(Written):
    def refused(self, doc, needle):
        code, _, err = call(["session", self.write(doc), "-o", str(self.out)])
        self.assertEqual(code, 2)
        self.assertIn(needle, err)
        self.assertFalse(self.out.exists())                      # refused before anything is made or run

    def test_a_spec_has_exactly_one_plain_variant_and_each_variant_an_instrument(self):
        task = [sys.executable, str(STUB), "task"]
        self.refused(spec(a={"command": task, "stamps": True}), "exactly one variant is plain")
        self.refused(spec(a={"command": task, "plain": True, "stamps": True}, b={"command": task, "plain": True, "stamps": True}),
                     "exactly one variant is plain")
        self.refused(spec(a={"command": task, "plain": True}), "a run takes an instrument")
        self.refused(spec(a={"command": task, "plain": True, "stamps": True, "colour": 1}), "unknown fields ['colour']")
        self.refused(spec(a={"command": task, "plain": True, "stamps": True, "regions": "r.json"}),
                     "`regions` and `lines` are given together, with `profile`")
        self.refused({**spec(a={"command": task, "plain": True, "stamps": True}), "format": "other"}, "warpline-session/1")


class Session(Written):
    def test_each_variant_runs_into_its_own_directory_and_the_set_is_written_and_merged(self):
        raw = samples(str(self.tmp / "raw.csv"), P)
        os.environ["STUB_NCU_RAW0"] = os.environ["STUB_NCU_RAW1"] = raw
        self.addCleanup(lambda: [os.environ.pop(k, None) for k in ("STUB_NCU_RAW0", "STUB_NCU_RAW1")])
        task = [sys.executable, str(STUB), "task"]
        doc = spec(plain={"command": task, "plain": True, "profile": ["PmSampling"]},
                   coarse={"command": [*task, "--record", self.record("coarse"), "coarse"], "stamps": True,
                           "profile": ["PmSampling"]})
        code, out, err = call(["session", self.write(doc), "-o", str(self.out)])
        self.assertEqual(code, 0, err)
        for name in ("plain", "coarse"):
            self.assertTrue((self.out / name / "run.manifest.json").is_file(), name)
            self.assertTrue((self.out / name / "raw.0.csv").is_file(), name)    # the sampled series exported
        made = json.loads((self.out / session.SET_MANIFEST).read_text())
        self.assertEqual(made["kernel"], PLACE)
        by = {v["name"]: v for v in made["variants"]}
        self.assertEqual((by["plain"]["plain"], by["plain"]["stamps"]), (True, None))
        self.assertEqual(by["coarse"]["stamps"], ["coarse/records/coarse.record.json"])
        self.assertEqual(by["coarse"]["samples"], ["coarse/raw.0.csv", "coarse/raw.1.csv"])
        self.assertTrue((self.out / "set.txt").is_file())                          # the recorder merged the set
        self.assertIn("set.txt", out)

    def test_a_variant_with_a_record_a_rep_writes_one_launchs_manifest_and_the_set_reads_every_record(self):
        task = [sys.executable, str(STUB), "task"]
        doc = {**spec(plain={"command": [*task, "--record", self.record("p0"), "p0", "--record", self.record("p1"), "p1"],
                             "plain": True, "stamps": True}), "reps": 2}
        code, _, err = call(["session", self.write(doc), "-o", str(self.out)])
        self.assertEqual(code, 0, err)
        self.assertTrue((self.out / "plain" / "run.manifest.json").is_file())
        made = json.loads((self.out / session.SET_MANIFEST).read_text())
        self.assertEqual(made["variants"][0]["stamps"], ["plain/records/p0.record.json", "plain/records/p1.record.json"])

    def test_a_failed_variant_fails_the_session_and_nothing_is_merged(self):
        task = [sys.executable, str(STUB), "task"]
        doc = spec(plain={"command": [*task, "--record", self.record("p"), "p"], "plain": True, "stamps": True},
                   bad={"command": [*task, "--exit", "3"], "stamps": True})
        code, _, err = call(["session", self.write(doc), "-o", str(self.out)])
        self.assertEqual(code, 2)
        self.assertIn("variant bad: the command exited 3", err)
        self.assertFalse((self.out / session.SET_MANIFEST).exists())
