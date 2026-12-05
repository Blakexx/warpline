"""THE FLOOR (docs/specs/floor/floor.md): a kernel's declared work over a device's measured rates, by phase, the stream that binds it, and
the bound written from it, judged over a run manifest by the common checkers (the `bound`s, the `present` and the `idle`
check). Synthetic declarations, rates and run manifests: no GPU."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

from warpline import checkers, command, declare, facts, floor, manifest, pricing

#: the tests' card: an SM's own streams a cycle an SM, the device's a nanosecond on the row's SMs (HBM's read 128 bytes a
#: nanosecond on 4 SMs: 16 a cycle an SM at 2 GHz, where the tests ask the floor)
RATES = {"format": "warpline-rates/2", "device": "test card", "sms": 4,
         "source": {"kind": "spec", "from": "the tests' card"}, "rows": [
    {"stream": "hbm.read", "rate": 128}, {"stream": "hbm.write", "rate": 128}, {"stream": "hbm", "rate": 192},
    {"stream": "l2.own", "rate": 256}, {"stream": "l2.shared", "footprint": 131072, "rate": 512},
    {"stream": "l2.shared", "footprint": 4194304, "rate": 384},
    {"stream": "shared", "rate": 128}, {"stream": "tensor", "shape": "m16n8k16", "dtype": "f16.f32", "rate": 0.5},
    {"stream": "issue", "rate": 4}, {"stream": "issue.float", "rate": 2},
    {"stream": "hbm.read", "rate": 96, "sms": 2}]}
WORK = {"format": "warpline-work/1", "kernel": "^k\\(", "parameters": ["n"], "phases": [
    {"role": "producer", "phase": "load", "work": {"hbm": {"read": "n * 1024"}}},
    {"role": "consumer", "phase": "mma", "work": {"tensor": [{"shape": "m16n8k16", "dtype": "f16.f32", "count": "n * 4"}],
                                                  "shared": {"read": "n * 512"}}},
    {"role": "consumer", "phase": "epilogue", "work": {"issue": {"float": "n * 8"}}}],
    "overlap": [["producer/load", "consumer/mma"]]}


def result(work=None, rates=None, clock=2.0, **given):
    return floor.floor(floor.load_work(json.dumps(work or WORK)), facts.load_rates(json.dumps(rates or RATES)),
                       given or {"n": 1000}, clock)


def counted(r=None, **change) -> dict:
    """A profiled run's counters that hold every counted stream at its work's count (`floor.expected` of `r`, the default
    floor's), by metric, `change` a stream's count (`{"issue": 99}`) in its metric's units."""
    out = {}
    for e in floor.expected(r or result()):
        out[e.counter.metric] = change.get(e.counter.stream.replace(".", "_"), e.work / e.counter.per)
    return out


def run_manifest(ns, phases=None, counters=None, twin=(1000.0, 1010.0), clock=2.0):
    """A run manifest of `k()` whose launch took `ns` at the SM clock `clock` (its first scope's cycles over nanoseconds),
    whose roles measured `phases` ({`role/phase`: cycles}), whose plain twin and stamped run took `twin` (plain, recorded;
    None: no twin) and whose profiled launch counted `counters` (the default floor's expected counts: `counted`)."""
    figures = {"health": {"lanes": 2, "roles": 2, "stamps": 10, "dropped": 0, "findings": {}, "open_at_end": {"lanes": 0, "regions": 0}},
               "launch": {"cycles": ns * 0.98 * clock, "ns": ns * 0.98, "clock_ghz": clock, "grid_ns": ns, "scopes": 4}}
    if phases is not None:
        roles: dict = {}
        for key, cycles in phases.items():
            role, phase = key.split("/")
            roles.setdefault(role, {"period": 100.0, "phases": {}})["phases"][phase] = {
                "cycles": cycles, "cycles_se": 0.0, "share": 0.5, "jitter": 0.0, "held": 1.0}
        figures["window"] = {"anchor": "w.begin", "period": 100.0, "period_std": 0.0, "period_se": 0.0, "windows": 8}
        figures["roles"] = roles
    if twin is not None:
        figures["twin"] = {"plain": twin[0], "recorded": twin[1]}
    m = manifest.run_manifest("k()", [manifest.RunPart(figures=figures, counters=counted() if counters is None else counters)])
    return manifest.loads(manifest.dumps(m))


def judged(decl: dict, m) -> list[str]:
    text = json.dumps(decl)
    out = declare.compare([m], declare.load_declarations(text, []), None, checkers.load(text))
    return [line for r in out.refusals for line in r.lines()]


class Formats(unittest.TestCase):
    def refused(self, fn, text, needle):
        with self.assertRaises(floor.FloorError) as e:
            fn(json.dumps(text))
        self.assertIn(needle, str(e.exception))

    def test_work_refusals(self):
        bad = lambda **change: {**WORK, **change}
        self.refused(floor.load_work, {**WORK, "format": "x"}, "not a work declaration")
        self.refused(floor.load_work, bad(phases=[{"role": "a", "phase": "p", "work": {"hbm": {"read": "m * 2"}}}]),
                     "names m, which the declaration's parameters do not")
        self.refused(floor.load_work, bad(phases=[{"role": "a", "phase": "p", "work": {"hbm": {"read": "__import__('os')"}}}]),
                     "an expression is numbers")
        self.refused(floor.load_work, bad(phases=[{"role": "a", "phase": "p", "work": {"hbm": {"read": -1}}}]), "0 or more")
        self.refused(floor.load_work, bad(phases=[{"role": "a", "phase": "p", "work": {"dram": {}}}]), "is not one of")
        self.refused(floor.load_work, bad(overlap=[["consumer/mma", "consumer/epilogue"]]), "two phases of one role")
        self.refused(floor.load_work, bad(overlap=[["producer/load", "consumer/mma"], ["producer/load", "consumer/epilogue"]]),
                     "in two overlap sets")
        self.refused(floor.load_work, bad(overlap=[["producer/load", "x/y"]]), "no declared phase")
        self.refused(floor.load_work, bad(serial={"consumer/epilogue": " "}), "needs its reason")
        self.refused(floor.load_work, bad(phases=[]), "no phases")
        self.refused(floor.load_work, bad(phases=[{"role": "a", "phase": "p", "work": {"issue": {"Float": 1}}}]),
                     "not a class as a manifest spells it")

    def test_an_issue_class_tensor_is_refused(self):
        bad = {**WORK, "phases": [{"role": "a", "phase": "p", "work": {"issue": {"tensor": 4}}}]}
        self.refused(floor.load_work, bad, "count them twice")


class WorkFunction(unittest.TestCase):
    def test_a_work_function_is_its_files_work(self):
        tile = Path(__file__).parent / "floor" / "tile.work.json"
        rates = facts.load_rates((Path(__file__).parent / "floor" / "tile.rates.json").read_text())
        made = floor.floor(floor.work_of("tile_work:work", {"n": 10}), rates, {"n": 10}, 1.0)
        declared = floor.floor(floor.work_of(str(tile), {"n": 10}), rates, {"n": 10}, 1.0)
        self.assertEqual(floor.declarations(made, "^t\\(", 1.15), floor.declarations(declared, "^t\\(", 1.15))

    def test_a_work_function_takes_the_descriptor_and_the_cell(self):
        """It mirrors the kernel's input: the descriptor (none given: {}) and the cell, each its own copy."""
        seen = []
        module = type(sys)("descriptor_work")
        module.work = lambda descriptor, cell: seen.append((descriptor, cell)) or {
            "format": "warpline-work/1", "phases": [{"role": "a", "phase": "x", "work": {"shared": {"read": cell["n"]}}}]}
        sys.modules["descriptor_work"] = module
        floor.work_of("descriptor_work:work", {"n": 4}, {"sms": 132, "dv": 64})
        floor.work_of("descriptor_work:work", {"n": 4})
        self.assertEqual(seen, [({"sms": 132, "dv": 64}, {"n": 4}), ({}, {"n": 4})])
        with self.assertRaises(floor.FloorError) as e:
            floor.work_of("descriptor_work:work", {"n": 4}, [1])
        self.assertIn("the descriptor is a JSON object", str(e.exception))

    def test_refusals(self):
        for name, needle in (("no form", "neither a file nor a work function"), ("tile_work:none", "cannot be imported"),
                             ("no_such_module:work", "cannot be imported")):
            with self.assertRaises(floor.FloorError) as e:
                floor.work_of(name, {})
            self.assertIn(needle, str(e.exception))


class Floors(unittest.TestCase):
    def test_phases_groups_and_launch(self):
        r = result()
        load, mma, epilogue = r.phases
        self.assertEqual((load.cycles, load.binding.label), (16000.0, "hbm.read"))     # 1,024,000 B / (16 B x 4 SMs)
        self.assertAlmostEqual(load.by_row["hbm"], 1024000 / 96)                       # the copy's row prices a read too
        self.assertEqual((mma.cycles, mma.binding.label), (2000.0, "tensor m16n8k16 f16.f32"))
        self.assertEqual((epilogue.cycles, epilogue.binding.label), (1000.0, "issue.float"))
        self.assertEqual([g.keys for g in r.groups], [("producer/load", "consumer/mma"), ("consumer/epilogue",)])
        #: the SMs' chain: the set's tensor 2000 cycles, then the epilogue's float 1000; the device's: the launch's HBM read
        self.assertEqual((r.chain.cycles, r.chain.ns, r.chain.binding.label), (3000.0, 1500.0, "tensor m16n8k16 f16.f32"))
        self.assertEqual((r.device.cycles, r.device.ns, r.device.binding.label), (16000.0, 8000.0, "hbm.read"))
        self.assertEqual((r.cycles, r.ns, r.binding.label), (16000.0, 8000.0, "hbm.read"))
        self.assertEqual(r.busy, ("producer/load", "consumer/mma"))

    def test_a_device_stream_bounds_the_launch_and_the_sms_own_add_in_sequence(self):
        work = {**WORK, "phases": [{"role": "a", "phase": "x", "work": {"hbm": {"read": 6400}, "shared": {"read": 51200}}},
                                   {"role": "a", "phase": "y", "work": {"issue": {"float": 1600}, "hbm": {"write": 3200}}}],
                "overlap": []}
        r = result(work)
        self.assertEqual([f.cycles for f in r.phases], [100.0, 200.0])
        self.assertEqual(r.chain.cycles, 300.0)                 # shared 100, then float 200: the SM's own, in sequence
        self.assertEqual(r.device.cycles, 9600 / 96)            # the launch's 9600 HBM bytes at the copy's 24 a cycle an SM
        self.assertEqual((r.cycles, r.binding.label), (300.0, "issue.float"))

    def test_the_floor_is_a_function_of_the_sm_clock(self):
        """The chain's cycles and the device's nanoseconds are the clock's alone; the launch's floor at f is max(C / f, N),
        and below the crossover C / N an SM's own stream binds."""
        at2, at1, slow = result(), result(clock=1.0), result(clock=0.3)
        self.assertEqual((at1.chain_cycles, at1.device_ns), (at2.chain_cycles, at2.device_ns))
        self.assertEqual((at2.chain_cycles, at2.device_ns), (3000.0, 8000.0))
        self.assertEqual((at1.ns, at1.cycles, at1.binding.label), (8000.0, 8000.0, "hbm.read"))  # HBM's 8000 ns, 8000 cycles at 1 GHz
        self.assertEqual(at1.phases[2].ns, 1000.0)              # the epilogue's 1000 float cycles at 1 GHz
        self.assertEqual(at2.crossover_ghz, 0.375)
        self.assertEqual((slow.ns, slow.binding.label), (10000.0, "tensor m16n8k16 f16.f32"))
        self.assertEqual((at2.at(0.3), at2.at(1.0)), (10000.0, 8000.0))
        self.assertIsNone(result({**WORK, "phases": WORK["phases"][1:], "overlap": []}).crossover_ghz)
        for bad in (None, 0, -1.0, True, float("nan")):
            with self.assertRaises(floor.FloorError) as e:
                result(clock=bad)
            self.assertIn("a function of the SM clock", str(e.exception))

    def test_a_clock_dependent_row_is_a_list_of_points(self):
        """A row of points: its rate at a clock is the faster of the two points nearest it, so the floor is a list of pieces
        (C, N fixed on each stretch of the clock), and a run is judged on its own clock's piece."""
        points = [{"clock_ghz": 1.0, "rate": 0.8}, {"clock_ghz": 1.5, "rate": 0.6}, {"clock_ghz": 2.0, "rate": 0.5}]
        rates = {**RATES, "rows": [{**r, "points": points} if r["stream"] == "tensor" else r
                                   for r in RATES["rows"] if not (r["stream"] == "tensor" and "rate" in r and False)]}
        rates["rows"] = [{k: v for k, v in r.items() if k != "rate"} if "points" in r else r for r in rates["rows"]]
        rates_of = facts.load_rates(json.dumps(rates))
        row = rates_of.row("tensor", "m16n8k16", "f16.f32")
        self.assertEqual((row.rate, *(pricing.rate_at(rates_of, row, c) for c in (0.5, 1.4, 1.9))), (0.8, 0.8, 0.8, 0.6))
        self.assertEqual(row.boundaries(), (1.5,))               # below 1.5 the nearest two are 1.0 and 1.5, above 1.5 and 2.0
        r = result(None, rates, clock=1.8)
        #: the MMA set's tensor 4000 MMAs over 4 SMs: 1250 cycles at 0.8 a cycle below 1.5 GHz, 1666.7 at 0.6 above
        self.assertEqual([(p.to_ghz, p.ns) for p in r.pieces], [(1.5, 8000.0), (None, 8000.0)])
        self.assertAlmostEqual(r.pieces[0].cycles, 1250.0 + 1000.0)
        self.assertAlmostEqual(r.pieces[1].cycles, 4000 / (0.6 * 4) + 1000.0)
        self.assertEqual(r.chain_cycles, r.pieces[1].cycles)
        slow = result(None, rates, clock=0.2)
        self.assertEqual((slow.at(0.2), slow.at(1.8)), (2250.0 / 0.2, 8000.0))
        decl = floor.declarations(r, "^k\\(", 1.15)["declarations"][1]
        self.assertEqual([p.get("to_ghz") for p in decl["pieces"]], [1.5, None])
        lines = "\n".join(judged(floor.declarations(r, "^k\\(", 1.0), run_manifest(10000.0, {}, clock=0.2)))
        self.assertIn("launch/grid_ns is 10000, at least 1 x the floor 11250 ns at the run's 0.2 GHz", lines)
        with self.assertRaises(facts.FactsError):
            facts.load_rates(json.dumps({**rates, "rows": [{"stream": "issue", "rate": 1, "points": points}]}))

    def test_a_step_is_priced_at_the_point_its_situation_matches(self):
        """A tensor quantity declares its situation (the warpgroups issuing at once, whether its steps form a chain): its row
        prices it at the points that match; none declared, at the fastest of every situation's; a situation no point
        matches is refused, never priced at another's."""
        rates = {**RATES, "rows": [r for r in RATES["rows"] if r["stream"] != "tensor"] + [
            {"stream": "tensor", "shape": "m16n8k16", "dtype": "f16.f32", "points": [
                {"warpgroups": 4, "chain": False, "rate": 0.5}, {"warpgroups": 1, "chain": True, "rate": 0.125}]}]}

        def mma(**situation):
            return {**WORK, "phases": [{"role": "c", "phase": "mma", "work": {"tensor": [
                {"shape": "m16n8k16", "dtype": "f16.f32", "count": 4000, **situation}]}}], "overlap": []}
        self.assertEqual(result(mma(), rates).cycles, 4000 / (0.5 * 4))
        self.assertEqual(result(mma(warpgroups=1, chain=True), rates).cycles, 4000 / (0.125 * 4))
        self.assertEqual(result(mma(chain=True), rates).cycles, 4000 / (0.125 * 4))
        with self.assertRaises(floor.FloorError) as e:
            result(mma(warpgroups=2), rates)
        self.assertIn("holds no point at warpgroups 2", str(e.exception))
        with self.assertRaises(floor.FloorError) as e:
            result(mma(chain="yes"), rates)
        self.assertIn("chain: true or false", str(e.exception))

    def test_a_row_of_two_streams_prices_at_the_best_of_it_and_its_parts(self):
        rates = {**RATES, "rows": [{**r, "rate": 8} if r["stream"] == "hbm" else r for r in RATES["rows"]]}
        self.assertEqual(result(None, rates).phases[0].by_row["hbm"], 16000.0)    # the copy's 8 a cycle, the read's 16

    def test_an_overlap_set_sums_a_stream_its_members_share(self):
        work = {**WORK, "phases": [{"role": "a", "phase": "x", "work": {"shared": {"read": 51200}}},
                                   {"role": "b", "phase": "y", "work": {"shared": {"read": 25600}}}], "overlap": [["a/x", "b/y"]]}
        r = result(work)
        self.assertEqual([f.cycles for f in r.phases], [100.0, 50.0])
        self.assertEqual(r.cycles, 150.0)                       # more than the largest member's: both read shared memory at once

    def test_the_sms_a_launch_occupies(self):
        work = {**WORK, "sms": "2", "phases": [{"role": "a", "phase": "x", "work": {"hbm": {"read": 4800}}}], "overlap": []}
        self.assertEqual(result(work).cycles, 100.0)            # the row measured on 2 SMs: 4800 / (24 x 2)
        work["phases"][0]["work"]["shared"] = {"read": 1}
        with self.assertRaises(floor.FloorError) as e:
            result(work)
        self.assertIn("priced by no row of the rates on 2 SMs", str(e.exception))

    def test_a_shared_footprint_takes_the_largest_probed_at_most_it(self):
        work = lambda f: {**WORK, "phases": [{"role": "a", "phase": "x", "work": {
            "l2": [{"pattern": "shared", "footprint": f, "bytes": 192000}]}}], "overlap": []}
        self.assertEqual(result(work(1048576)).phases[0].binding.label, "l2.shared@131072")
        self.assertEqual(result(work(16777216)).phases[0].binding.label, "l2.shared@4194304")
        #: below the smallest probed footprint: the smallest row's rate (a smaller table reads no slower: still a lower bound)
        self.assertEqual(result(work(65536)).phases[0].binding.label, "l2.shared@131072")
        self.assertEqual(result(work(1)).cycles, result(work(131072)).cycles)

    def test_work_no_row_prices_is_refused(self):
        rates = {**RATES, "rows": [r for r in RATES["rows"] if r["stream"] != "tensor"]}
        with self.assertRaises(floor.FloorError) as e:
            result(None, rates)
        self.assertIn("tensor m16n8k16 f16.f32 is priced by no row", str(e.exception))

    def test_a_parameter_not_given_is_refused(self):
        with self.assertRaises(floor.FloorError) as e:
            result(None, None, m=1)
        self.assertIn("parameter 'n' is not given", str(e.exception))


#: the tests' card with a tensor row of two situations: 4 warpgroups' independent steps 0.5 a cycle, one warpgroup's chain 0.125
SITUATED = {**RATES, "rows": [r for r in RATES["rows"] if r["stream"] != "tensor"] + [
    {"stream": "tensor", "shape": "m16n8k16", "dtype": "f16.f32", "points": [
        {"warpgroups": 4, "chain": False, "rate": 0.5}, {"warpgroups": 1, "chain": True, "rate": 0.125}]}]}


def chain(steps):
    """A CTA's work of `steps` MMAs in one warpgroup's chain: alone, steps / 0.125 cycles; at the pipe's peak, steps / 0.5."""
    return {"tensor": [{"shape": "m16n8k16", "dtype": "f16.f32", "count": steps, "warpgroups": 1, "chain": True}]}


def classed(*classes, **launch):
    """A work of CTA classes: each `(name, count, work)` one phase of its own role, its work one CTA's."""
    return {"format": "warpline-work/1", "kernel": "^k\\(", **launch,
            "classes": [{"name": n, "count": c, "phases": [{"role": n, "phase": "run", "work": w}]} for n, c, w in classes]}


class Classes(unittest.TestCase):
    """A work of CTA CLASSES (docs/specs/floor/floor.md#cta-classes): each class's CTA priced alone (its chain at its declared
    situation) and at the pipe's peak, placed in order by the primitive's list scheduler on the SMs' slots; the SMs' side is
    the busiest SM's, the larger of its last slot's end and its CTAs' summed work on one row."""

    def floor_of(self, work, card=None):
        return floor.floor(floor.load_work(json.dumps(work)), facts.load_rates(json.dumps(SITUATED)), {}, 2.0, card)

    def test_a_lone_searcher_binds_where_the_writers_spread(self):
        """1 searcher (a chain of 125 steps alone: 1000 cycles) beside 8 writers (100 cycles each) on 4 SMs a CTA each: the
        searcher's SM is the busiest, the writers fill the other three in 3 waves; spread evenly they would take 450."""
        r = self.floor_of(classed(("searcher", 1, chain(125)), ("writer", 8, {"shared": {"read": 12800}}), ctas_per_sm=1))
        self.assertEqual((r.schedule.cycles, r.schedule.busiest, r.schedule.slots, r.schedule.waves), (1000.0, 0, 4, 3))
        self.assertEqual((r.chain_cycles, r.binding.label), (1000.0, "tensor m16n8k16 f16.f32"))
        self.assertEqual([f.cycles for f in r.phases], [1000.0, 100.0])        # a CTA's own: the searcher's chain, a writer's

    def test_a_tail_wave(self):
        """9 CTAs of 800 cycles alone on 4 SMs of 2 slots: the first wave fills the 8 slots, the ninth runs after on SM 0."""
        r = self.floor_of(classed(("tile", 9, chain(100)), ctas_per_sm=2))
        self.assertEqual((r.schedule.cycles, r.schedule.busiest, r.schedule.waves, r.schedule.slot_cycles), (1600.0, 0, 2, 1600.0))
        self.assertEqual(r.schedule.peak_cycles, 3 * 200.0)                    # its 3 CTAs at the pipe's peak: 600, under

    def test_uneven_classes_share_an_sms_rows(self):
        """CTAs resident at once share the SM's pipes: a tensor CTA beside a shared-memory one overlap (each SM 100 cycles),
        two tensor CTAs on one SM sum on the tensor row (200, the row binds)."""
        tensor = {"tensor": [{"shape": "m16n8k16", "dtype": "f16.f32", "count": 50}]}
        mixed = self.floor_of(classed(("t", 4, tensor), ("s", 4, {"shared": {"read": 12800}}), ctas_per_sm=2))
        self.assertEqual(mixed.schedule.cycles, 100.0)
        alike = self.floor_of(classed(("t", 8, tensor), ctas_per_sm=2))
        self.assertEqual((alike.schedule.cycles, alike.schedule.slot_cycles, alike.schedule.peak_row.label),
                         (200.0, 100.0, "tensor m16n8k16 f16.f32"))
        self.assertEqual(alike.binding.label, "tensor m16n8k16 f16.f32")

    def test_a_persistent_launch_pulls_its_units(self):
        """4 resident CTAs pull 10 units of 100 cycles: 3 waves of units, 300 on the busiest; 2 resident CTAs, 500."""
        units = ("unit", 10, {"shared": {"read": 12800}})
        self.assertEqual(self.floor_of(classed(units, persistent=4)).schedule.cycles, 300.0)
        two = self.floor_of(classed(units, persistent=2)).schedule
        self.assertEqual((two.cycles, two.slots, two.ctas), (500.0, 2, 10))

    def test_the_device_term_and_the_counters_are_the_launchs(self):
        """The device's streams price every CTA's work at once (each CTA's x its count), and the counters count it."""
        r = self.floor_of(classed(("w", 8, {"hbm": {"read": 12800}}), ctas_per_sm=1))
        self.assertEqual(r.device_ns, 8 * 12800 / 128)
        self.assertEqual(next(e.work for e in floor.expected(r) if e.counter.stream == "hbm.read"), 8 * 12800)

    def test_a_footprint_is_placed_by_the_cards_facts(self):
        h100 = facts.card("h100-80gb-hbm3")
        work = lambda **f: classed(("tile", 16, chain(100)), footprint={"threads": 128, "registers": 64, "shared": 50000, **f})
        self.assertEqual(self.floor_of(work(), h100).schedule.slots, 4 * 4)                    # 233472 / 50000 shared: 4
        self.assertEqual(self.floor_of(work(threads=384, registers=168), h100).schedule.slots, 4)  # 65536 / (384 x 168): 1
        for bad, needle in ((work(), "the card's facts"), (work(shared=300000), "does not fit an SM")):
            with self.assertRaises(floor.FloorError) as e:
                self.floor_of(bad, h100 if "shared" in needle or "fit" in needle else None)
            self.assertIn(needle, str(e.exception))

    def on(self, doc, **sms):
        """The work `doc` with the named classes placed on SMs (`name=1`, `name="rest"`)."""
        for c in doc["classes"]:
            if c["name"] in sms:
                c["sms"] = sms[c["name"]]
        return doc

    def test_a_class_on_the_sms_it_names(self):
        """SMS PER ROLE: a searcher (50 cycles) on 1 SM beside 4 writers (100 each) on the rest of 4 SMs a CTA each: the
        writers take 3 slots, the 4th waits (200); unplaced, the 4th would take the searcher's SM (150)."""
        search = ("searcher", 1, {"shared": {"read": 6400}})
        write = ("writer", 4, {"shared": {"read": 12800}})
        loose = self.floor_of(classed(search, write, ctas_per_sm=1)).schedule
        placed = self.floor_of(self.on(classed(search, write, ctas_per_sm=1), searcher=1, writer="rest")).schedule
        self.assertEqual((loose.cycles, loose.busiest), (150.0, 0))
        self.assertEqual((placed.cycles, placed.busiest, placed.ctas, placed.waves), (200.0, 1, 5, 2))

    def test_a_class_on_k_sms(self):
        """4 CTAs of 100 cycles on 2 of 4 SMs: 2 a slot, 200; on all 4, 100. Counted classes take their SMs in order."""
        tile = ("tile", 4, {"shared": {"read": 12800}})
        self.assertEqual(self.floor_of(classed(tile, ctas_per_sm=1)).schedule.cycles, 100.0)
        self.assertEqual(self.floor_of(self.on(classed(tile, ctas_per_sm=1), tile=2)).schedule.cycles, 200.0)
        other = ("other", 2, {"shared": {"read": 6400}})
        both = self.floor_of(self.on(classed(tile, other, ctas_per_sm=1), tile=2, other=2)).schedule
        self.assertEqual((both.cycles, both.busiest), (200.0, 0))      # other on SMs 2, 3 (50 each), tile on 0, 1 (2 a slot)
        two = self.floor_of(self.on(classed(("a", 3, {"shared": {"read": 12800}}), ("b", 1, {"shared": {"read": 6400}}),
                                           ctas_per_sm=2), a="rest", b=1)).schedule
        self.assertEqual((two.cycles, two.slots), (100.0, 8))          # a on SMs 1..3 (6 slots), b on SM 0

    def test_the_devices_streams_price_a_class_over_its_sms(self):
        """A writer on 1 of 4 SMs reaches its SM's share of the HBM rate (128 B/ns over 4 SMs: 32): 400 ns, not 100."""
        write = ("writer", 1, {"hbm": {"read": 12800}})
        self.assertEqual(self.floor_of(classed(write, ctas_per_sm=1)).device_ns, 100.0)
        self.assertEqual(self.floor_of(self.on(classed(write, ctas_per_sm=1), writer=1)).device_ns, 400.0)

    def test_sms_refusals(self):
        one = ("a", 2, {"shared": {"read": 1}})
        def refused(doc, needle, **kw):
            with self.assertRaises(floor.FloorError) as e:
                self.floor_of(self.on(doc, **kw))
            self.assertIn(needle, str(e.exception))
        refused(classed(one, ctas_per_sm=1), "a whole count, 1 or more", a=0)
        refused(classed(one, ctas_per_sm=1), "a whole count", a=1.5)
        refused(classed(one, ctas_per_sm=1), "past the launch's 4", a=5)
        refused(classed(one, ("b", 1, {"shared": {"read": 1}}), ctas_per_sm=1), "take all 4", a=4, b="rest")
        refused(classed(one, ("b", 1, {"shared": {"read": 1}}), persistent=2), "place none", a=2, b=1)
        with self.assertRaises(floor.FloorError):
            floor.load_work(json.dumps(self.on(classed(one, ctas_per_sm=1), a="all")))

    def test_refusals(self):
        def refused(doc, needle):
            with self.assertRaises(floor.FloorError) as e:
                floor.load_work(json.dumps(doc))
            self.assertIn(needle, str(e.exception))
        one = ("a", 1, {"shared": {"read": 1}})
        refused({**classed(one, ctas_per_sm=1), "phases": []}, "phases is a class's")
        refused(classed(one), "declares the CTAs an SM holds at once")
        refused(classed(one, one, ctas_per_sm=1), "a name of its own")
        refused({**WORK, "persistent": 4}, "declare `classes`")
        refused(classed(one, footprint={"threads": 1}), "footprint states threads, registers, shared")
        with self.assertRaises(floor.FloorError) as e:
            self.floor_of(classed(("a", 1.5, {"shared": {"read": 1}}), ctas_per_sm=1))
        self.assertIn("a whole count", str(e.exception))


COSTED = {**RATES, "costs": [{"cost": "global.reduce", "op": "red.global.add.f32", "rows": "own", "cycles": 10.0},
                              {"cost": "shared.port", "op": "cp.async.cg", "cycles": 0.5}]}


class Costs(unittest.TestCase):
    """THE MEASURED COSTS in the work: `reduce` (`op`, `rows`, `bytes`) and `shared_port` (`op`, `bytes`), priced by the card's
    cost of the operation, cycles a 128 bytes, as an SM's own stream."""

    def work(self, **kinds):
        return {**WORK, "phases": [{"role": "a", "phase": "x", "work": kinds}], "overlap": []}

    def test_a_reduce_and_a_port_landing_are_priced_by_their_costs(self):
        reduce = [{"op": "red.global.add.f32", "rows": "own", "bytes": "n * 128"}]
        got = result(self.work(reduce=reduce), COSTED, n=4000)          # 4000 x 10 cycles a 128 bytes over the 4 SMs
        self.assertEqual((got.cycles, got.binding.label), (10000.0, "global.reduce red.global.add.f32 own"))
        self.assertEqual(got.binding.family, "l2")
        port = [{"op": "cp.async.cg", "bytes": "n * 128"}]
        got = result(self.work(shared_port=port), COSTED, n=4000)       # 4000 x 0.5 / 4
        self.assertEqual((got.cycles, got.binding.label), (500.0, "shared.port cp.async.cg"))
        self.assertEqual(got.binding.family, "shared")
        both = result(self.work(reduce=reduce, shared_port=port, shared={"read": "n * 128"}), COSTED, n=4000)
        self.assertEqual(both.phases[0].by_row, {"global.reduce red.global.add.f32 own": 10000.0,
                                                 "shared.port cp.async.cg": 500.0, "shared": 1000.0})

    def test_the_reduce_drain_is_counted_as_l2_bytes(self):
        reduce = [{"op": "red.global.add.f32", "rows": "own", "bytes": 12800}]
        got = result(self.work(reduce=reduce, shared_port=[{"op": "cp.async.cg", "bytes": 640}]), COSTED)
        l2 = next(e for e in floor.expected(got) if e.counter.stream == "l2")
        self.assertEqual((l2.work, l2.priced), (12800, "l2.own"))        # the port's landing is bytes the load already counts

    def test_a_cost_the_card_does_not_state_is_refused(self):
        for kinds in ({"reduce": [{"op": "red.global.add.f32", "rows": "own", "bytes": 1}]},
                      {"shared_port": [{"op": "cp.async.cg", "bytes": 1}]}):
            with self.assertRaises(floor.FloorError) as e:
                result(self.work(**kinds), RATES)
            self.assertIn("is priced by no row of the rates", str(e.exception))
        with self.assertRaises(floor.FloorError) as e:
            result(self.work(shared_port=[{"op": "cp.async.cs", "bytes": 1}]), COSTED)
        self.assertIn("shared.port cp.async.cs is priced by no row", str(e.exception))

    def test_the_work_names_the_key(self):
        for kinds, said in (({"reduce": [{"op": "red.global.add.f32", "bytes": 1}]}, "names its op and rows"),
                            ({"shared_port": [{"bytes": 1}]}, "names its op"),
                            ({"reduce": [{"op": "x", "rows": "own", "count": 1}]}, "count is not one of")):
            with self.assertRaises(floor.FloorError) as e:
                result(self.work(**kinds), COSTED)
            self.assertIn(said, str(e.exception))

    def test_a_cost_rides_a_cta_class(self):
        work = {"format": "warpline-work/1", "kernel": "^k\\(", "ctas_per_sm": 1, "classes": [{"name": "w", "count": 4, "phases": [{"role": "a", "phase": "x", "work": {
            "reduce": [{"op": "red.global.add.f32", "rows": "own", "bytes": 1280}]}}]}]}
        got = result(work, COSTED)                                       # one CTA a SM: 100 cycles each
        self.assertEqual(got.cycles, 100.0)


class Listing(unittest.TestCase):
    """THE PER-CLOCK LISTING: a piece holds two TERMS of its floor, max(chain cycles / f, device ns), never one time; the
    listing says so and prints the floor at the piece's ends and which term binds there."""

    def test_a_piece_lists_its_terms_and_its_floor(self):
        rates = facts.card("h100-80gb-hbm3").rates
        work = floor.work_of("tile_work:work", {"n": 10})
        got = floor.floor(work, rates, {}, 1.98)
        text = floor.report(got)
        self.assertIn("its piece's floor is max(chain cycles / f, device ns)", text)
        lines = [ln for ln in text.splitlines() if " GHz: chain " in ln]
        self.assertEqual(len(lines), len(got.pieces))
        for line, piece in zip(lines, got.pieces):
            self.assertIn(f"chain {piece.cycles:.6g} cycles, device {piece.ns:.6g} ns", line)
            if piece.to_ghz is not None:                                 # the floor at the piece's top is its own
                self.assertIn(f"floor {piece.at(piece.to_ghz):.6g} ns at {piece.to_ghz:.6g} GHz", line)
        self.assertEqual(got.at(1.98), max(got.chain_cycles / 1.98, got.device_ns))

    def test_the_chain_term_is_cycles_over_the_clock(self):
        """1.19 million cycles at 1.04 GHz is 1.14 ms: a piece with a chain that long and a device of 126 us floors at the
        chain's, and the listing names it."""
        piece = floor.Piece(1.043, 1.19355e6, 126154.0)
        line = floor._piece_floor(piece, 0.0)
        self.assertIn("floor 1.14434e+06 ns at 1.043 GHz (chain binds)", line)
        self.assertEqual(piece.at(1.043), 1.19355e6 / 1.043)


class Bound(unittest.TestCase):
    def decl(self, factor=1.15):
        return floor.declarations(result(), "^k\\(", factor)

    def test_the_declarations(self):
        d = self.decl()["declarations"]
        self.assertEqual([e["check"] for e in d[:5]], ["present", "floor", "floor", "idle", "twin"])
        self.assertTrue(all(e["check"] == "bound" and e["figure"].startswith("counters/") for e in d[5:]))
        self.assertEqual(d[4]["tolerance"], floor.TWIN)
        self.assertEqual([(e["pieces"], e.get("at_most"), e.get("at_least")) for e in d[1:3]],
                         [([{"cycles": 3000.0, "ns": 8000.0}], 1.15, None), ([{"cycles": 3000.0, "ns": 8000.0}], None, 1)])
        self.assertIn("3000 cycles, tensor m16n8k16 f16.f32; 8000 ns, hbm.read; they cross at 0.375 GHz", d[1]["reason"])
        self.assertEqual(d[3]["busy"], ["producer/load", "consumer/mma"])
        checkers.load(json.dumps(self.decl()))                 # the checkers read what the floor writes

    def test_a_run_within_the_line_passes(self):
        phases = {"producer/load": 50.0, "consumer/mma": 30.0}
        work = {**WORK, "serial": {"consumer/epilogue": "the example's serial form"}}
        decl = floor.declarations(result(work), "^k\\(", 1.15)
        self.assertEqual(judged(decl, run_manifest(9000.0, {**phases, "consumer/epilogue": 20.0})), [])

    def test_above_the_line_and_below_the_floor(self):
        self.assertIn("floor: launch/grid_ns is 9300, at most 1.15 x the floor 8000 ns at the run's 2 GHz",
                      "\n".join(judged(self.decl(), run_manifest(9300.0, {}))))
        self.assertNotIn("counters/", "\n".join(judged(self.decl(), run_manifest(9300.0, {}))))
        self.assertIn("launch/grid_ns is 7900, at least 1 x the floor 8000 ns", "\n".join(judged(self.decl(), run_manifest(7900.0, {}))))

    def test_a_run_is_judged_at_its_own_clock(self):
        """At 0.3 GHz the chain's 3000 cycles take 10000 ns: a 9000 ns launch there is under its floor, though at 2 GHz it is
        within the line; a run with no clock measured is refused, never judged at another's."""
        lines = "\n".join(judged(self.decl(), run_manifest(9000.0, {}, clock=0.3)))
        self.assertIn("launch/grid_ns is 9000, at least 1 x the floor 10000 ns at the run's 0.3 GHz", lines)
        self.assertIn("the floor at a clock f on the run's piece: max(3000 cycles / f, 8000 ns)", lines)
        doc = json.loads(manifest.dumps(run_manifest(9000.0, {})))
        for drop in ("clock_ghz", "cycles"):
            del doc["places"][0]["figures"]["launch"][drop]
        self.assertIn("the kernel has no clock measured", "\n".join(judged(self.decl(), manifest.loads(json.dumps(doc)))))
        old = json.loads(manifest.dumps(run_manifest(9000.0, {}, clock=0.3)))
        del old["places"][0]["figures"]["launch"]["clock_ghz"]          # a manifest written before the clock was: cycles / ns
        self.assertIn("at the run's 0.3 GHz", "\n".join(judged(self.decl(), manifest.loads(json.dumps(old)))))

    def test_a_phase_that_idles_the_binding_stream(self):
        lines = "\n".join(judged(self.decl(), run_manifest(9000.0, {"producer/load": 50.0, "consumer/mma": 30.0,
                                                                     "consumer/epilogue": 20.0})))
        self.assertIn("phase consumer/epilogue (20 cycles a window) idles hbm", lines)
        self.assertEqual(lines.count(": idle: "), 1)

    def test_a_phase_twice_a_window_is_its_phase(self):
        phases = {"producer/load": 50.0, "consumer/mma": 30.0, "consumer/mma#2": 10.0}
        self.assertEqual(judged(floor.declarations(result({**WORK, "serial": {"consumer/epilogue": "r"}}), "^k\\(", 1.15),
                                run_manifest(9000.0, {**phases, "consumer/epilogue": 1.0})), [])

    def test_a_declared_phase_not_measured_and_no_phases(self):
        lines = "\n".join(judged(self.decl(), run_manifest(9000.0, {"producer/load": 50.0})))
        self.assertIn("declares phase consumer/mma, which no run manifest measures", lines)
        self.assertIn("no run manifest measures a phase", "\n".join(judged(self.decl(), run_manifest(9000.0))))

    def test_a_bound_on_no_kernel_is_refused(self):
        decl = floor.declarations(result(), "^other\\(", 1.15)
        self.assertIn("present: names 0 kernel(s)", "\n".join(judged(decl, run_manifest(9000.0, {}))))

    def test_a_floor_check_is_its_figure_c_n_and_a_factor(self):
        good = {"kernel": "^k\\(", "check": "floor", "figure": "launch/grid_ns", "at_most": 1.1, "reason": "r",
                "pieces": [{"to_ghz": 1.0, "cycles": 6000, "ns": 8000}, {"cycles": 3000, "ns": 8000}]}
        checkers.load(json.dumps({"declarations": [good]}))
        for change, needle in (({"figure": "window/period"}, "figure is one of"),
                               ({"pieces": [{"cycles": 0, "ns": 0}]}, "not both 0"),
                               ({"pieces": [{"cycles": 1, "ns": -1}]}, "numbers 0 or more"), ({"at_most": 0.9}, "1 or more"),
                               ({"at_least": 1}, "one of at_most"), ({"pieces": []}, "states its pieces"),
                               ({"pieces": [{"cycles": 1, "ns": 1}, {"cycles": 1, "ns": 1}]}, "rising, but the last"),
                               ({"pieces": [{"to_ghz": 2, "cycles": 1, "ns": 1}, {"to_ghz": 1, "cycles": 1, "ns": 1},
                                            {"cycles": 1, "ns": 1}]}, "rising, but the last")):
            with self.assertRaises(checkers.CheckerError) as e:
                checkers.load(json.dumps({"declarations": [{**good, **change}]}))
            self.assertIn(needle, str(e.exception))
        #: it covers its figure and the clock it is judged at
        decl = {"coverage": True, "declarations": [good, {"kernel": "^k\\(", "check": "waive",
                                                          "fields": "(health|window|roles|twin|counters)/.*|launch/(cycles|ns|scopes)",
                                                          "reason": "r"}]}
        out = checkers.judge([run_manifest(8500.0, {})], checkers.load(json.dumps(decl)), [])
        self.assertEqual([line for r in out for line in r.lines()], [])

    def test_the_figure_and_factor(self):
        cycles = floor.declarations(result(), "^k\\(", 1.0, "launch/cycles")
        self.assertEqual(cycles["declarations"][1]["figure"], "launch/cycles")
        #: in cycles at the run's 2 GHz: max(3000, 8000 ns x 2) = 16000, and a run of 16500 cycles is over a factor of 1
        lines = "\n".join(judged(cycles, run_manifest(16500.0 / 0.98 / 2.0, {})))
        self.assertIn("launch/cycles is 16500, at most 1 x the floor 16000 cycles", lines)
        self.assertEqual(floor.declarations(result(), "^k\\(", 1.0, "launch/ns")["declarations"][1]["figure"], "launch/ns")
        for bad in ((0.9, "launch/grid_ns"), (1.15, "window/period")):
            with self.assertRaises(floor.FloorError):
                floor.declarations(result(), "^k\\(", *bad)


class Twin(unittest.TestCase):
    """The `twin` check the floor writes: every stamped run within its tolerance of its plain twin."""
    def twin(self, tolerance=0.05) -> dict:
        return {"declarations": [{"kernel": "^k\\(", "check": "twin", "tolerance": tolerance, "reason": "the stamps' cost"}]}

    def lines(self, *manifests, tolerance=0.05) -> str:
        return "\n".join(line for r in checkers.judge(list(manifests), checkers.load(json.dumps(self.twin(tolerance))), [])
                         for line in r.lines())

    def test_within_passes_and_beyond_either_side_is_refused(self):
        self.assertEqual(self.lines(run_manifest(9000.0, twin=(1000.0, 1049.0))), "")
        over = self.lines(run_manifest(9000.0, twin=(1000.0, 1100.0)))
        self.assertIn("k(): twin: stamped run 1 of 1: recorded 1100 / plain 1000 = 1.1000, more than 0.05 from 1", over)
        self.assertIn("the stamps distort the kernel", over)
        self.assertIn("= 0.9000, more than 0.05", self.lines(run_manifest(9000.0, twin=(1000.0, 900.0))))
        self.assertEqual(self.lines(run_manifest(9000.0, twin=(1000.0, 1100.0)), tolerance=0.2), "")

    def test_a_stamped_run_without_a_twin_is_unchecked_and_refused(self):
        self.assertIn("stamped run 1 of 1 carries no plain twin: unchecked, never passing",
                      self.lines(run_manifest(9000.0, twin=None)))

    def test_each_stamped_run_is_judged_and_a_profiled_one_is_not_stamped(self):
        profiled = manifest.loads(manifest.dumps(manifest.run_manifest("k()", [manifest.RunPart(counters=counted())])))
        self.assertFalse(manifest.stamped(profiled.places[0]))
        self.assertIn("no stamped run manifest of the kernel: nothing to judge", self.lines(profiled))
        lines = self.lines(run_manifest(9000.0), profiled, run_manifest(9000.0, twin=(1000.0, 1200.0)))
        self.assertIn("stamped run 2 of 2: recorded 1200", lines)
        self.assertNotIn("stamped run 1", lines)

    def test_several_records_twins_each_judged(self):
        figures = json.loads(manifest.dumps(run_manifest(9000.0)))["places"][0]["figures"]
        figures["twin"] = {"1": {"plain": 1000, "recorded": 1010}, "2": {"plain": 1000, "recorded": 1300}}
        m = manifest.loads(manifest.dumps(manifest.run_manifest("k()", [manifest.RunPart(figures=figures)])))
        self.assertEqual(manifest.twins(m.places[0]), {"1": (1000, 1010), "2": (1000, 1300)})
        self.assertIn("stamped run 1 of 1, record 2: recorded 1300", self.lines(m))
        self.assertNotIn("record 1:", self.lines(m))

    def test_a_twin_is_two_times_above_0(self):
        doc = json.loads(manifest.dumps(run_manifest(9000.0)))
        for bad in ({"plain": 0, "recorded": 1}, {"plain": 1}, {"1": {"plain": 1, "recorded": 1}, "2": 3}):
            doc["places"][0]["figures"]["twin"] = bad
            with self.assertRaises(manifest.ManifestError):
                manifest.loads(json.dumps(doc))

    def test_it_covers_the_twin_and_its_tolerance_is_a_share(self):
        decl = {**self.twin(), "coverage": True, "declarations": [*self.twin()["declarations"],
                {"kernel": "^k\\(", "check": "waive", "fields": "(health|launch|window|roles|counters)/.*", "reason": "r"}]}
        out = checkers.judge([run_manifest(9000.0, {"producer/load": 1.0})], checkers.load(json.dumps(decl)), [])
        self.assertEqual([line for r in out for line in r.lines()], [])
        for bad in (1, -0.1, "0.05", None):
            with self.assertRaises(checkers.CheckerError):
                checkers.load(json.dumps({"declarations": [{**self.twin()["declarations"][0], "tolerance": bad}]}))
        with self.assertRaises(floor.FloorError):
            floor.declarations(result(), "^k\\(", 1.15, twin=1.5)
        self.assertEqual(floor.declarations(result(), "^k\\(", 1.15, twin=0.1)["declarations"][4]["tolerance"], 0.1)


class Counters(unittest.TestCase):
    def test_the_expected_counts_and_their_bands(self):
        r = result()                                            # the launch floor: 8000 ns, HBM's read
        got = {e.counter.stream: e for e in floor.expected(r)}
        #: every counted stream on every card is held (none declared: at none); a stream only some cards count, only declared
        self.assertEqual(sorted(got), ["hbm.read", "hbm.write", "issue", "l2", "shared.read", "shared.write", "tensor.hmma",
                                       "tensor.imma"])
        hbm = got["hbm.read"]
        #: the band: 0.05 of the floor's 8000 ns at the slower of the rows that price a read (the read's 16 bytes a cycle
        #: an SM, the copy's 24), at its clock (the table's 2 GHz here), on the 4 SMs
        self.assertEqual((hbm.work, hbm.priced), (1024000.0, "hbm.read"))
        self.assertAlmostEqual(hbm.most - hbm.work, 0.05 * 8000 * 16 * 2.0 * 4)
        #: the L2's bytes are every byte an SM moves past L1: the HBM read counts there too
        self.assertEqual(got["l2"].work, 1024000.0)
        #: the issue counts every warp instruction: the epilogue's float and the MMAs
        self.assertEqual(got["issue"].work, 8000.0 + 4000.0)
        self.assertEqual(got["tensor.hmma"].work, 4000.0)
        #: no row prices an integer MMA: held at none, exactly
        self.assertEqual((got["tensor.imma"].most, got["tensor.imma"].priced), (0.0, None))

    def test_a_warpgroup_mma_is_held_where_declared(self):
        work = {**WORK, "phases": [{"role": "a", "phase": "x", "work": {"tensor": [
            {"shape": "m64n128k16", "dtype": "f16.f32", "count": 64}]}}], "overlap": []}
        rates = {**RATES, "rows": [*RATES["rows"], {"stream": "tensor", "shape": "m64n128k16", "dtype": "f16.f32", "rate": 0.1}]}
        got = {e.counter.stream: e for e in floor.expected(result(work, rates))}
        self.assertEqual((got["tensor.gmma"].work, got["tensor.gmma"].counter.metric),
                         (64.0, "sm__inst_executed_pipe_tensor_op_gmma.sum"))
        self.assertEqual(got["tensor.hmma"].work, 0.0)
        self.assertNotIn("tensor.gmma", {e.counter.stream for e in floor.expected(result())})

    def test_a_run_whose_counters_hold_passes(self):
        self.assertEqual(judged(floor.declarations(result({**WORK, "serial": {"consumer/epilogue": "r"}}), "^k\\(", 1.15),
                                run_manifest(9000.0, {"producer/load": 50.0, "consumer/mma": 30.0, "consumer/epilogue": 1.0})),
                         [])

    def test_under_and_over_declared_name_the_stream(self):
        decl = floor.declarations(result(), "^k\\(", 1.15)
        hbm = {e.counter.stream: e for e in floor.expected(result())}["hbm.read"]
        under = "\n".join(judged(decl, run_manifest(9000.0, {}, counted(hbm_read=hbm.most * 1.01))))
        self.assertIn("counters/dram__bytes_read.sum is", under)
        self.assertIn("hbm.read: the work declares 1.024e+06 bytes", under)
        self.assertIn("UNDER-DECLARED", under)
        over = "\n".join(judged(decl, run_manifest(9000.0, {}, counted(hbm_read=hbm.least * 0.99))))
        self.assertIn("OVER-DECLARED", over)
        omitted = "\n".join(judged(decl, run_manifest(9000.0, {}, counted(shared_write=1e9))))
        self.assertIn("shared.write: the work declares 0 bytes", omitted)
        self.assertIn("UNDER-DECLARED", omitted)
        unprofiled = "\n".join(judged(decl, run_manifest(9000.0, {}, {})))
        self.assertIn("'counters/sm__inst_executed\\\\.sum' names no field", unprofiled)

    def test_the_tolerance(self):
        wide = {e.counter.stream: e for e in floor.expected(result(), 0.5)}["hbm.read"]
        self.assertAlmostEqual(wide.most - wide.work, 0.5 * 8000 * 16 * 2.0 * 4)
        for bad in (-0.1, 1.0, True):
            with self.assertRaises(floor.FloorError):
                floor.declarations(result(), "^k\\(", 1.15, tolerance=bad)

    def test_the_metrics_to_profile(self):
        self.assertEqual(floor.metrics(), sorted({c.metric for c in floor.COUNTERS if c.everywhere}))
        self.assertIn("lts__t_sectors_srcunit_tex.sum", floor.metrics(result()))

    def test_the_stream_the_counters_show(self):
        r = result(None, {**RATES, "rows": [row for row in RATES["rows"] if row.get("sms", 4) == 4]})
        counters = {"dram__bytes_read.sum": 1024000, "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum": 4000,
                    "sm__inst_executed_pipe_tensor_op_hmma.sum": 4000, "sm__inst_executed.sum": 12000}
        shown = [(row.label, share) for row, share in floor.shown(r, counters, 20000)]
        self.assertEqual(shown[0], ("hbm.read", 1024000 / (16 * 4 * 20000)))
        #: issue.float's stream no counter counts: left out, never read as 0
        self.assertEqual({label for label, _ in shown}, {"hbm.read", "hbm", "shared", "tensor m16n8k16 f16.f32", "issue"})


class Verb(unittest.TestCase):
    def call(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = command.main(list(argv), [])
        return code, out.getvalue(), err.getvalue()

    def test_the_verb(self):
        with tempfile.TemporaryDirectory() as d:
            work, rates, bound, cell = (Path(d) / n for n in ("w.json", "r.json", "b.json", "cell.json"))
            work.write_text(json.dumps(WORK))
            rates.write_text(json.dumps(RATES))
            cell.write_text(json.dumps({"n": 1000, "name": "a cell", "nested": {"n": 5}}))
            code, out, _ = self.call("floor", str(work), "--rates", str(rates), "--clock", "2.0", "--param", "n=1000")
            self.assertEqual(code, 0)
            self.assertIn("launch: 8000 ns, 16000 cycles, hbm.read binds", out)
            self.assertIn("IDLE in consumer/epilogue", out)
            code, out, _ = self.call("floor", str(work), "--rates", str(rates), "--clock", "2.0", "--parameters", str(cell), "--json")
            self.assertEqual((code, json.loads(out)["cycles"]), (0, 16000.0))
            code, _, err = self.call("floor", str(work), "--rates", str(rates), "--clock", "2.0", "--param", "n=1000", "--bound", str(bound))
            self.assertEqual(code, 2)
            self.assertIn("--bound needs --factor", err)
            code, _, _ = self.call("floor", str(work), "--rates", str(rates), "--clock", "2.0", "--param", "n=1000", "--bound", str(bound),
                                   "--factor", "1.15")
            self.assertEqual((code, json.loads(bound.read_text()), ), (0, floor.declarations(result(), "^k\\(", 1.15)))
            code, _, _ = self.call("floor", str(work), "--rates", str(rates), "--clock", "2.0", "--param", "n=1000", "--bound", str(bound),
                                   "--factor", "1.15", "--twin-tolerance", "0.1")
            self.assertEqual((code, json.loads(bound.read_text())), (0, floor.declarations(result(), "^k\\(", 1.15, twin=0.1)))
            code, _, err = self.call("floor", str(work), "--rates", str(rates), "--clock", "2.0", "--param", "n=lots")
            self.assertEqual(code, 2)
            self.assertIn("parameter 'n' is not given as a number", err)
            code, out, _ = self.call("floor", "tile_work:work", "--rates", "h100-80gb-hbm3", "--clock", "1.98",
                                   "--param", "n=10")
            self.assertEqual(code, 0)
            self.assertIn("the rates measured on NVIDIA H100 80GB HBM3 by the probe at", out)
            self.assertIn("profile with: --profile ", out)
            self.assertIn("at any SM clock f, its piece's floor is max(chain cycles / f, device ns)", out)
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()) as err:
                command.main(["floor", str(work), "--rates", str(rates), "--param", "n=1000"], [])
            self.assertIn("--clock", err.getvalue())             # the floor is asked at a clock: none given is refused

    def test_a_measured_time_is_judged_against_the_floor_at_its_clock(self):
        with tempfile.TemporaryDirectory() as d:
            work, rates = Path(d) / "w.json", Path(d) / "r.json"
            work.write_text(json.dumps(WORK))
            rates.write_text(json.dumps(RATES))
            base = ("floor", str(work), "--rates", str(rates), "--clock", "2.0", "--param", "n=1000")
            code, out, _ = self.call(*base, "--time", "9000", "--factor", "1.3")          # the floor: 8000 ns
            self.assertEqual(code, 0)
            self.assertIn("time within the bound: 9000.0 ns = 1.125x the floor (8000.0 ns at 2 GHz, bound by hbm.read)", out)
            code, out, _ = self.call(*base, "--time", "12000", "--factor", "1.3")
            self.assertEqual(code, 1)
            self.assertIn("TIME OVER THE BOUND: 12000.0 ns = 1.500x", out)
            code, out, _ = self.call(*base, "--time", "7000", "--factor", "1.3")
            self.assertEqual(code, 1)
            self.assertIn("TIME UNDER THE FLOOR", out)
            code, out, _ = self.call(*base, "--time", "9000", "--factor", "1.3", "--json")
            self.assertEqual((code, json.loads(out)["time"]["within"]), (0, True))
            code, _, err = self.call(*base, "--time", "9000")
            self.assertEqual(code, 2)
            self.assertIn("--time needs --factor", err)

if __name__ == "__main__":
    unittest.main()
