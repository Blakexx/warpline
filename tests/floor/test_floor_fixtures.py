"""THE FLOOR ON A CARD'S RUNS (docs/specs/floor/floor.md#the-floors-tests): for each kernel of `tests/floor/floor_kernels.cu`, its floor
at the card's shipped facts, at the run's own SM clock (its stamped run manifest's `launch/clock_ghz`), is never above its
measured launch (`launch/grid_ns`) but where the runs refute a row (`REFUTED`), and the launch is close to it (at most
`CLOSE` times it); the stream it names is the one its counters show (its
family leads the counters' shares of the rows' rates), every counter its work expects holds in its band on the profiled run,
a deliberately wrong work is refused by the counters naming the stream, and the idle check passes it as declared (the
`serial` kernel refused without its declaration).

Two targets run it. `//tests/floor:fixtures_<device>` reads the runs recorded once on the card and kept as test data
(`tests/floor/fixtures/<device>/`), with no GPU: a refuted floor is held by its run, exactly. `//tests/floor:h100_test`, the
device test, reads the runs its recording made on an H100 that build (`--fresh`): a refuted floor is held by name alone.

Arguments: `--fresh` where the runs are a new recording, the runs' directory, its card's facts
(`warpline/facts/cards/<device>.json`), then each kernel's work declaration (`tests/floor/<name>.work.json`)."""
import json
import sys
import unittest
from pathlib import Path

from warpline import checkers, facts, floor, manifest
from warpline.checker import cli as checker_cli
from warpline.checker import ncu

FRESH = sys.argv[1:2] == ["--fresh"]
ARGS = sys.argv[2:] if FRESH else sys.argv[1:]
DIRECTORY, DESCRIPTOR = Path(ARGS[0]), Path(ARGS[1])
WORKS = {Path(p).name.split(".")[0]: Path(p) for p in ARGS[2:]}
sys.argv = sys.argv[:1]
#: the stream each kernel's design binds
BINDS = {"stream": "hbm.read", "shared": "shared.read", "mma": "tensor m16n8k16 f16.f32", "serial": "hbm.read"}
#: THE FLOORS THE RECORDING REFUTES, each a run under its floor at its own clock (`launch/grid_ns` below its `at_least`),
#: held exactly by name and run; a fresh recording's (`--fresh`) by name. None: on the H100's card recorded at 8 locked
#: clocks every kernel's run is at or above its floor at the clock it ran at
REFUTED: dict[str, int] = {}
#: HOW CLOSE a launch is to its floor: at most this times it. A kernel whose one stream binds runs within a tenth of it;
#: `serial`'s floor is its load's alone, and its math phase, declared serial, adds about half the load's time; `mma`'s loop
#: keeps 4 accumulators a warp and rebuilds its 6 fragment registers every trip (the loop the probe measured before it
#: reached the pipe), so it reaches 0.606 MMA a cycle where the tensor row's points reach 0.6645 (16 accumulators, the
#: fragments read once): 1.10 of its floor on the grid's span, its own shortfall, not the floor's
CLOSE = {"stream": 1.1, "shared": 1.1, "mma": 1.15, "serial": 1.5}


def recorded(name, work=None):
    """A kernel's work, its floor at its stamped run's clock, its stamped run manifest, its profiled run manifest (written
    from the details page, as
    `warpline run --profile` writes it) and its counters (the one launch's metrics)."""
    here = DIRECTORY / name
    rates = facts.rates_of(str(DESCRIPTOR))
    #: a recording's own work declaration (`work.json`, kept with its run) holds a kernel changed since it was recorded; a
    #: fresh recording is of the kernels as built (`WORKS`)
    kept = here / "work.json"
    work = floor.load_work(json.dumps(work) if work else kept.read_text() if kept.is_file() and not FRESH else WORKS[name].read_text())
    stamped = manifest.loads((here / "run.manifest.json").read_text())
    place = stamped.places[0].place
    clock = manifest.clock_of(manifest.fields(stamped.places[0]))
    if clock is None:
        raise AssertionError(f"{name}: the stamped run measures no clock: its floor is asked at the run's own")
    result = floor.floor(work, rates, json.loads((here / "parameters.json").read_text()), clock)
    profiled = manifest.loads(manifest.dumps(manifest.run_manifest(
        place, [checker_cli.give_rules([str(here / "counters.csv")], place)])))
    results = ncu.details_metrics((here / "counters.csv").read_text())
    if len(results) != 1:
        raise AssertionError(f"{name}: the counters hold {len(results)} results, not the one launch the region captured")
    return work, result, stamped, profiled, results[0][2]


def refusals(decl, *manifests):
    """The floor's checkers' refusals over the run manifests judged as one (the profile rules' own verdicts are not the
    floor's: the kernels are not tuned to them)."""
    return [line for r in checkers.judge(list(manifests), checkers.load(json.dumps(decl)), []) for line in r.lines()]


def held(result, kernel, name):
    """The floor's declarations, its target (`at_most` on the launch) at `CLOSE` times the floor, and the floor's own bound
    (`at_least` on the launch) left out of a kernel whose run refutes it (`REFUTED`, held by its own test); each at the
    run's own clock (the `floor` check)."""
    return {"declarations": [d for d in floor.declarations(result, kernel, CLOSE[name])["declarations"]
                             if not (d["check"] == "floor" and "at_least" in d and name in REFUTED)]}


class Fixtures(unittest.TestCase):
    def test_every_kernel_is_recorded(self):
        self.assertEqual(sorted(WORKS), sorted(BINDS))
        for name in BINDS:
            self.assertTrue((DIRECTORY / name / "run.manifest.json").is_file(), name)
            self.assertTrue((DIRECTORY / name / "counters.csv").is_file(), name)

    def test_the_descriptor_is_measured_and_shipped(self):
        rates = facts.rates_of(str(DESCRIPTOR))
        self.assertEqual(rates.source["kind"], "measured")
        self.assertEqual(facts.rates_of(DESCRIPTOR.stem), rates)
        self.assertEqual(facts.rates_of(rates.device), rates)

    def test_the_floor_and_the_counters_hold(self):
        for name in BINDS:
            with self.subTest(kernel=name):
                work, result, stamped, profiled, _ = recorded(name)
                self.assertEqual(refusals(held(result, work.kernel, name), stamped, profiled), [])

    def test_the_refuted_floors_are_the_known_ones(self):
        for name in BINDS:
            with self.subTest(kernel=name):
                work, result, stamped, profiled, _ = recorded(name)
                floor_bound = {"declarations": [d for d in floor.declarations(result, work.kernel, 1.0)["declarations"]
                                                if d["check"] == "floor" and "at_least" in d]}
                lines = [line for line in refusals(floor_bound, stamped, profiled) if not line.startswith("  ")]
                if name in REFUTED and FRESH:
                    self.assertLessEqual(len(lines), 1, lines)
                    self.assertTrue(all("launch/grid_ns is " in line for line in lines), lines)
                elif name in REFUTED:
                    self.assertEqual(len(lines), 1, lines)
                    self.assertIn(f"launch/grid_ns is {REFUTED[name]:.6g}, at least", lines[0])
                else:
                    self.assertEqual(lines, [])

    def test_every_metric_the_floor_expects_is_recorded(self):
        for name in BINDS:
            with self.subTest(kernel=name):
                _, result, _, _, counters = recorded(name)
                self.assertEqual({e.counter.metric for e in floor.expected(result)} - set(counters), set())

    def test_every_stamped_run_carries_its_twin_and_the_twin_check_passes(self):
        for name in BINDS:
            with self.subTest(kernel=name):
                work, result, stamped, _, _ = recorded(name)
                self.assertTrue(manifest.twins(stamped.places[0]))
                twin = {"declarations": [d for d in floor.declarations(result, work.kernel, 1.0)["declarations"]
                                         if d["check"] == "twin"]}
                self.assertTrue(twin["declarations"])
                self.assertEqual(refusals(twin, stamped), [])

    def test_a_wrong_work_is_refused_naming_the_stream(self):
        def wrong(name, change):
            doc = json.loads(WORKS[name].read_text())
            change(doc["phases"][0]["work"])
            work, result, stamped, profiled, _ = recorded(name, doc)
            return "\n".join(refusals(held(result, work.kernel, name), stamped, profiled))
        half = wrong("stream", lambda w: w["hbm"].update(read="ctas * 4194304"))
        self.assertIn("counters/dram__bytes_read.sum", half)
        self.assertIn("hbm.read: the work declares", half)
        self.assertIn("UNDER-DECLARED", half)
        double = wrong("stream", lambda w: w["hbm"].update(read="ctas * 16777216"))
        self.assertIn("hbm.read: the work declares", double)
        self.assertIn("OVER-DECLARED", double)
        no_issue = wrong("mma", lambda w: w.pop("issue"))
        self.assertIn("counters/sm__inst_executed.sum", no_issue)
        self.assertIn("issue: the work declares", no_issue)
        self.assertIn("UNDER-DECLARED", no_issue)
        shared = wrong("shared", lambda w: w["shared"].update(read="ctas * 512 * 6 * 16 * 1024 * 16 * 2"))
        self.assertIn("shared.read: the work declares", shared)
        self.assertIn("OVER-DECLARED", shared)

    def test_the_stream_it_names_is_the_one_the_counters_show(self):
        for name, binds in BINDS.items():
            with self.subTest(kernel=name):
                _, result, _, _, counters = recorded(name)
                self.assertEqual(result.binding.label, binds)
                shown = floor.shown(result, counters, counters["sm__cycles_elapsed.max"])
                self.assertTrue(shown, "no row's counters were collected")
                self.assertEqual(shown[0][0].family, result.binding.family, [(r.label, s) for r, s in shown])

    def test_a_serial_phase_undeclared_is_refused(self):
        work, result, stamped, _, _ = recorded("serial")
        bare = floor.floor(floor.load_work(json.dumps({**json.loads(WORKS["serial"].read_text()), "serial": {}})),
                           result.rates, json.loads((DIRECTORY / "serial" / "parameters.json").read_text()), result.clock_ghz)
        idle = {"declarations": [d for d in floor.declarations(bare, work.kernel, 1.0)["declarations"] if d["check"] == "idle"]}
        self.assertIn("phase worker/phase.math", "\n".join(refusals(idle, stamped)))


if __name__ == "__main__":
    unittest.main()
