"""A RECORDING SAYS WHETHER EACH OUTPUT IS VALID, AND A CARD HOLDS FACTS ONLY (docs/specs/floor/floor.md#the-probes): the table a probe
writes (`table_test.bin`, the probes' own writer over made-up sweeps) reads as a rates table, each row and cost stating
`valid` (its exact check held and, swept, its sweep reached its plateau) and, invalid, why; the card's writer refuses a
recording with an invalid output, naming it; a card is written with each row its rate or its points (`clock_ghz`, `rate`),
no more (the runs, sweep, count, lock, probe's words and check stay in the recordings). No GPU: the tables are made up.

Argument: the table writer's test program (`:table_test.bin`)."""
import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import record_card
import sample
from warpline import facts, pricing

WRITER = Path(sys.argv[1])
sys.argv = sys.argv[:1]
SHIPPED = Path(facts.__file__).parent / "cards" / "h100-80gb-hbm3.json"


class Written(unittest.TestCase):
    """The probes' own writer over made-up sweeps (`table_test.cu` says which reach their plateau)."""

    @classmethod
    def setUpClass(cls):
        out = Path(tempfile.mkdtemp()) / "rates.json"
        cls.run_ = subprocess.run([str(WRITER), str(out)], capture_output=True, text=True)
        cls.table = json.loads(out.read_text())

    def test_a_failed_count_fails_its_row_and_the_run_and_is_written_invalid(self):
        self.assertEqual(self.run_.returncode, 1, self.run_.stderr)
        by = {r["stream"]: r for r in self.table["rows"]}
        self.assertIs(by["shared.read"]["valid"], False)
        self.assertIn("its check failed", by["shared.read"]["invalid"])
        self.assertIs(by["hbm.read"]["valid"], True)
        self.assertNotIn("invalid", by["hbm.read"])

    def test_it_reads_as_a_rates_table(self):
        self.assertEqual(self.table["format"], "warpline-rates/2")
        self.assertTrue(all("clock_ghz" not in r for r in self.table["rows"]) and "clock_ghz" not in self.table)
        rates = facts.rates_from(self.table)
        self.assertEqual([r.label for r in rates.rows],
                         ["hbm.read", "l2.shared@131072", "tensor m16n8k16 f16.f32", "issue", "shared.read",
                          "shared.write", "issue.float", "hbm.write", "issue.int", "issue.rise"])
        self.assertEqual(rates.row("hbm.read").rate, 12.0)
        self.assertEqual(rates.cost("global.reduce", "red.global.add.v2.f32", "spread").cycles, 11.5)

    def test_the_measures_are_written_beside_the_rows_and_read_with_their_key(self):
        """THE MEASURES (the schema's): a fact no floor prices, a row of `measures` with its key, its SMs and its sweep."""
        self.assertEqual([(m["measure"], m["valid"], m["in_flight"]) for m in self.table["measures"]],
                         [("hbm.scatter", True, 4), ("l2.atomic", True, 4)])
        rates = facts.rates_from(self.table)
        self.assertEqual(rates.measure("hbm.scatter", 16, 32).rate, 910.0)
        self.assertEqual(rates.measure("l2.atomic", "atom.global.add.u32", 32, 1, sms=66).rate, 1.6)
        self.assertEqual(record_card.invalid({"measures": [self.table["measures"][0]]}), [])

    def test_each_count_writes_the_cards_own_sm_clock_beside_the_probes(self):
        """THE LIGHT LOAD'S CLOCK (docs/specs/probes/clocks.md#light-load): a count that carries the SM clock NVML reported
        while its launches ran writes it (`nvml_sm_ghz`) beside the probe's own (`clock_ghz`), each count of each sweep."""
        by = {r["stream"]: r for r in self.table["rows"]}
        for r in self.table["rows"]:
            for p in r["sweep"]:
                if r["stream"] in ("issue.int", "issue.rise"):  # the throttled sweeps: the card's own clock moved with the probe's
                    self.assertEqual(p["clock_ghz"], p["nvml_sm_ghz"], (r["stream"], p))
                    continue
                self.assertEqual((p["clock_ghz"], p["nvml_sm_ghz"]), (1.9, 1.9), (r["stream"], p))
                self.assertEqual(p.get("counter_ghz"), 1.064 if r["stream"] == "issue.float" and p["in_flight"] == 2 else None)

    def test_a_light_load_takes_the_cards_clock_where_the_cycle_counter_undercounted(self):
        """THE LIGHT LOAD'S CLOCK (docs/specs/probes/clocks.md#light-load, T300): a launch whose cycle counter read below 0.8 of the
        card's clock has the card's clock written (`clock_ghz`), the counter's own beside it (`counter_ghz`), and its rate a
        cycle the work a nanosecond over the card's clock (0.84 x 0.56); a count that agrees keeps its own."""
        sweep = {p["in_flight"]: p for p in {r["stream"]: r for r in self.table["rows"]}["issue.float"]["sweep"]}
        self.assertEqual((sweep[2]["clock_ghz"], sweep[2]["counter_ghz"], sweep[2]["nvml_sm_ghz"]), (1.9, 1.064, 1.9))
        self.assertAlmostEqual(sweep[2]["per_cycle"], 0.84 * 0.56, places=3)
        self.assertEqual((sweep[4]["clock_ghz"], "counter_ghz" in sweep[4]), (1.9, False))
        evidence = record_card.clock_evidence([self.table])
        self.assertEqual([e for e in evidence if not e["agree"]], [])

    def test_a_row_at_its_resources_limit_is_valid_and_says_so(self):
        """A sweep to a resource's limit (`sweep_to_limit`: a warpgroup's registers hold no more accumulators), still rising
        there, is valid and written with its `limit`; the same sweep not at a limit is refused."""
        by = {r["stream"]: r for r in self.table["rows"]}
        self.assertEqual((by["shared.write"]["plateau"], by["shared.write"]["limit"], by["shared.write"]["valid"]), (False, "registers", True))
        self.assertNotIn("limit", by["tensor"])

    def test_each_row_its_sweep_the_count_it_took_and_its_plateau(self):
        by = {r["stream"]: r for r in self.table["rows"]}
        self.assertEqual([(p["in_flight"], p["rate"]) for p in by["hbm.read"]["sweep"]], [(2, 10), (4, 12), (8, 12)])
        self.assertEqual((by["hbm.read"]["in_flight"], by["hbm.read"]["plateau"]), (4, True))
        self.assertEqual([p["in_flight"] for p in by["l2.shared"]["sweep"]], [2, 4, 8])
        self.assertEqual((by["l2.shared"]["in_flight"], by["l2.shared"]["plateau"]), (4, True))
        self.assertEqual((by["tensor"]["in_flight"], by["tensor"]["plateau"]), (8, False))
        self.assertEqual((by["issue"]["in_flight"], by["issue"]["plateau"]), (8, True))
        self.assertEqual((by["hbm.write"]["in_flight"], by["hbm.write"]["plateau"]), (16, True))
        #: counts whose clocks differ by a throttle are judged in the rate a cycle too: flat there is a plateau, rising is not
        self.assertEqual((by["issue.int"]["plateau"], by["issue.rise"]["plateau"]), (True, False))
        self.assertEqual(by["tensor"]["runs"], by["tensor"]["sweep"][-1]["runs"])
        #: each count's clock evidence: the SM clock its launch ran at and its rate a cycle an SM there (a device's stream's
        #: rate a nanosecond over its clock and its SMs)
        self.assertEqual((by["tensor"]["sweep"][0]["clock_ghz"], by["tensor"]["sweep"][0]["per_cycle"]), (1.9, 0.3))
        self.assertAlmostEqual(by["hbm.read"]["sweep"][1]["per_cycle"], 12.0 / (1.9 * 132), places=5)
        cost = self.table["costs"][0]
        self.assertEqual((cost["in_flight"], cost["plateau"]), (16, False))
        self.assertNotIn("clock_ghz", cost["sweep"][0])

    def test_the_recording_states_each_output_valid_or_why_not(self):
        self.assertEqual([(r["stream"], r["valid"]) for r in self.table["rows"]],
                         [("hbm.read", True), ("l2.shared", True), ("tensor", False), ("issue", True), ("shared.read", False),
                          ("shared.write", True), ("issue.float", True), ("hbm.write", True), ("issue.int", True),
                          ("issue.rise", True)])
        self.assertEqual(self.table["rows"][2]["invalid"], "the sweep of the work in flight reached no plateau")
        self.assertEqual((self.table["costs"][0]["valid"], self.table["costs"][0]["invalid"]),
                         (False, "the sweep of the work in flight reached no plateau"))

    def test_the_card_writer_names_what_is_invalid(self):
        bad = record_card.invalid(self.table)
        self.assertEqual(len(bad), 3, bad)
        self.assertTrue(bad[0].startswith("tensor m16n8k16 f16.f32 (the sweep of the work in flight reached no plateau)"), bad)
        self.assertTrue(bad[1].startswith("shared.read (its check failed"), bad)
        self.assertTrue(bad[2].startswith("global.reduce red.global.add.v2.f32 spread"), bad)
        self.assertEqual(record_card.invalid({"rows": [{"stream": "hbm.read"}]}),
                         ["hbm.read (the recording does not say it is valid)"])


def measured(read, grain, rate, **more):
    """A recording's `hbm.scatter` measure: its key, its rate, its probe's words (not the card's)."""
    return {"measure": "hbm.scatter", "read_bytes": read, "grain": grain, "grain_read_back": grain, "valid": True, "rate": rate,
            "sms": 132, "runs": [rate], "in_flight": 8, "plateau": True, "sweep": [], "probe": "made up", "check": "exact", **more}


#: the profiler's run around the probe: its `scatter-launch` lines and ncu's CSV (`--csv --print-units base`), in order
PROFILED = """scatter-launch 0 read_bytes 16 grain 32 reads 1000
scatter-launch 1 read_bytes 16 grain 64 reads 1000
==PROF== Connected to process 7
"ID","Process ID","Process Name","Kernel Name","Section Name","Metric Name","Metric Unit","Metric Value"
"0","7","probe","scatter_read","Command line profiler metrics","dram__bytes_read.sum","byte","32,000"
"1","7","probe","scatter_read","Command line profiler metrics","dram__bytes_read.sum","byte","64000"
"""


class Measures(unittest.TestCase):
    """THE MEASURES (`hbm.scatter`, `l2.atomic`): a card keeps each its key, its SMs and its rate (and the DRAM bytes a read
    moved, where the profiler's counter was read), no more."""

    def test_the_card_keeps_a_measures_key_rate_and_dram_bytes_only(self):
        table = recording(1980)
        table["measures"] = [measured(16, 32, 900.0), measured(16, 64, 800.0)]
        out = record_card.merged([table])
        self.assertEqual(out["measures"][0], {"measure": "hbm.scatter", "read_bytes": 16, "grain": 32, "sms": 132, "rate": 900.0})
        profiled = record_card.with_counters(table, PROFILED)
        out = record_card.merged([profiled])
        self.assertEqual([m["dram_bytes_per_read"] for m in out["measures"]], [32.0, 64.0])
        rates = facts.rates_from({**out, "rows": [{"stream": "hbm.read", "sms": 132, "rate": 1.0}]})
        self.assertEqual(rates.measure("hbm.scatter", 16, 64).value("dram_bytes_per_read"), 64.0)
        self.assertIsNone(rates.measure("hbm.scatter", 16, 32).value("nothing"))

    def test_the_dram_bytes_come_from_any_recording_at_any_lock(self):
        low, high = recording(1200), recording(1980)
        low["measures"] = [record_card.with_counters({"measures": [measured(16, 32, 1.0), measured(16, 64, 1.0)]}, PROFILED)["measures"][0],
                           record_card.with_counters({"measures": [measured(16, 32, 1.0), measured(16, 64, 1.0)]}, PROFILED)["measures"][1]]
        high["measures"] = [measured(16, 32, 900.0), measured(16, 64, 800.0)]
        out = record_card.merged([low, high])
        self.assertEqual([(m["rate"], m["dram_bytes_per_read"]) for m in out["measures"]], [(900.0, 32.0), (800.0, 64.0)])

    def test_the_profilers_run_pairs_launches_and_counters_one_to_one(self):
        self.assertEqual(record_card.dram_per_read(PROFILED), {(16, 32): 32.0, (16, 64): 64.0})
        with self.assertRaises(SystemExit) as e:
            record_card.dram_per_read(PROFILED.replace('"1","7","probe","scatter_read"', '"1","7","probe","other"'))
        self.assertIn("2 scatter launches and 1", str(e.exception))
        with self.assertRaises(SystemExit) as e:
            record_card.with_counters({"measures": [measured(32, 32, 1.0)]}, PROFILED)
        self.assertIn("no counter for hbm.scatter read 32 grain 32", str(e.exception))


class Refused(unittest.TestCase):
    def test_a_recording_with_an_invalid_output_is_refused_naming_it_and_the_card_kept(self):
        out = Path(tempfile.mkdtemp())
        subprocess.run([str(WRITER), str(out / "rates.json")], capture_output=True, text=True)
        git = Path(tempfile.mkdtemp())
        table = json.loads((out / "rates.json").read_text())
        subprocess.run(["git", "init", "-q", str(git)], check=True)
        subprocess.run(["git", "-C", str(git), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "x"],
                       check=True)
        sha = subprocess.run(["git", "-C", str(git), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        table["source"]["probe"] = sha
        (out / "rates.json").write_text(json.dumps(table))
        with self.assertRaises(SystemExit) as e:
            record_card.written_from([out], git)
        self.assertIn("states invalid: tensor m16n8k16 f16.f32", str(e.exception))
        self.assertFalse((git / "warpline").exists())

    def test_report_names_what_the_writer_would_refuse_and_writes_nothing(self):
        out = Path(tempfile.mkdtemp())
        subprocess.run([str(WRITER), str(out / "rates.json")], capture_output=True, text=True)
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(record_card.report([out]), 0)
        self.assertIn("invalid", buf.getvalue())
        self.assertIn("tensor m16n8k16 f16.f32", buf.getvalue())
        self.assertIn("clock evidence:", buf.getvalue())


def clocked(stream, rate, clock, nvml=None, **key):
    """A probe's row of a recording: `rate` in the stream's native unit, its one count's evidence the clock its launch ran
    at (and, given, the card's own SM clock NVML reported during it)."""
    return {"stream": stream, **key, "valid": True, "rate": rate, "sms": 132, "runs": [rate], "in_flight": 4, "plateau": True,
            "sweep": [{"in_flight": 4, "rate": rate, "clock_ghz": clock, **({} if nvml is None else {"nvml_sm_ghz": nvml}),
                       "per_cycle": rate, "runs": [rate]}],
            "probe": "made up", "check": "exact: made up"}


def recording(mhz, *rows):
    return {"format": "warpline-rates/2", "device": "NVIDIA H100 80GB HBM3", "sms": 132, "locked_mhz": mhz,
            "source": {"kind": "measured", "card": "NVIDIA H100 80GB HBM3", "probe": "abc"}, "rows": list(rows),
            "costs": [{"cost": "shared.port", "op": "cp.async.cg", "valid": True, "cycles": 0.29 if mhz == 1980 else 0.3,
                       "runs": [0.3], "probe": "made up", "check": "exact: made up"}]}


class Points(unittest.TestCase):
    """The probe recorded at several locked SM clocks: each row of the card a list of points, the clock its taken launch
    actually ran at (the tensor rows' throttled below the lock) and its rate there in its native unit."""

    def setUp(self):
        self.tables = [recording(mhz, clocked("tensor", rate, clock, shape="m16n8k16", dtype="f16.f32"),
                                 clocked("hbm.read", 3228.0, mhz / 1000))
                       for mhz, rate, clock in ((1980, 0.665, 1.87), (1200, 0.84, 1.2), (1500, 0.80, 1.5))]

    def test_the_cards_own_clock_is_recorded_beside_the_probes_for_each_count(self):
        """Each sweep count that carries both clocks is evidence: the two clocks, their ratio, whether they agree (within
        `CLOCK_TOLERANCE`) and whether a point is taken from it. A taken count whose clocks disagree refuses the recording (the
        probe's clock measurement is the fault); a count not taken (a light load's, which the points never read) is the
        evidence of the question and refuses nothing."""
        light = clocked("tensor", 0.84, 1.02, nvml=1.9, shape="m16n8k16", dtype="f16.f32")
        light["sweep"] = [{"in_flight": 2, "rate": 0.84, "clock_ghz": 1.02, "nvml_sm_ghz": 1.9, "runs": [0.84]},
                          {"in_flight": 16, "rate": 0.6645, "clock_ghz": 1.83, "nvml_sm_ghz": 1.9, "runs": [0.66]}]
        ev = record_card.clock_evidence([recording(1980, light)])
        self.assertEqual([(e["in_flight"], e["agree"], e["taken"]) for e in ev], [(2, False, False), (16, True, True)])
        self.assertEqual(ev[0]["ratio"], round(1.02 / 1.9, 4))
        self.assertEqual(record_card.clock_disagreements(ev), [])
        taken = clocked("tensor", 0.8, 1.0, nvml=1.9, shape="m16n8k16", dtype="f16.f32")
        off = record_card.clock_disagreements(record_card.clock_evidence([recording(1980, taken)]))
        self.assertEqual(len(off), 1)
        self.assertIn("the probe read 1.0 GHz, the card reported 1.9 GHz", off[0])
        self.assertEqual(record_card.clock_evidence([recording(1980, clocked("tensor", 0.8, 1.0, shape="m16n8k16", dtype="f16.f32"))]), [])

    def test_each_row_its_points(self):
        out = record_card.merged(self.tables)
        by = {r["stream"]: r for r in out["rows"]}
        self.assertEqual([(p["clock_ghz"], p["rate"]) for p in by["tensor"]["points"]],
                         [(1.2, 0.84), (1.5, 0.8), (1.87, 0.665)])
        #: THE CARD RECORDS FACTS ONLY: a point is its clock and rate; a row no probe's words, runs, count or check
        self.assertTrue(all(set(p) == {"clock_ghz", "rate"} for p in by["tensor"]["points"]))
        self.assertEqual(set(by["tensor"]), {"stream", "shape", "dtype", "sms", "points"})
        self.assertEqual(out["costs"], [{"cost": "shared.port", "op": "cp.async.cg", "cycles": 0.29}])
        rates = facts.rates_from(out)
        tensor = rates.row("tensor", "m16n8k16", "f16.f32")
        #: at the mma test's 1.80 GHz the nearest two are 1.87 and 1.5: the faster, 0.8
        self.assertEqual((pricing.rate_at(rates, tensor, 1.8), pricing.rate_at(rates, tensor, 1.0), tensor.rate), (0.8, 0.84, 0.84))
        #: a fact that does not move with the clock is its value
        self.assertEqual(by["hbm.read"], {"stream": "hbm.read", "sms": 132, "rate": 3228.0})
        #: the costs are the highest lock's recording's; no lock is the card's
        self.assertEqual((rates.costs[0].cycles, "locked_mhz" in out), (0.29, False))
        one = record_card.merged(self.tables[:1])
        self.assertEqual(one["rows"][0], {"stream": "tensor", "shape": "m16n8k16", "dtype": "f16.f32", "sms": 132, "rate": 0.665})
        self.assertTrue(all(set(r) <= set(record_card.KEEP) | {"rate"} for r in one["rows"]))

    def test_each_lock_takes_its_count_in_time(self):
        """A count that keeps too little in flight reads a clock below the lock (its SM's cycle counter undercounts while its
        warps idle) and a rate a cycle above the others': the point is the count that did the most work in time, at the
        clock its launch ran at."""
        row = clocked("tensor", 0.84, 1.02, shape="m16n8k16", dtype="f16.f32")
        row["sweep"] = [{"in_flight": 2, "rate": 0.84, "clock_ghz": 1.02, "runs": [0.84]},
                        {"in_flight": 16, "rate": 0.6645, "clock_ghz": 1.83, "runs": [0.66, 0.6645]}]
        out = record_card.merged([recording(1980, row), recording(1200, clocked("tensor", 0.66, 1.2, shape="m16n8k16",
                                                                                 dtype="f16.f32"))])
        point = out["rows"][0]["points"][-1]
        self.assertEqual(point, {"clock_ghz": 1.83, "rate": 0.6645})

    def test_a_row_a_situation_is_the_cards_row_of_its_points(self):
        """A probe writes a row a situation (a tensor row's warpgroups issuing at once and whether its steps form a chain):
        the card one row a stream and key, its points each its situation and clock; a chain measured in the SM's own
        cycles alone, timed at no clock, is one rate of no clock where every lock reads it alike, and refused where not."""
        def chain(rate):
            return {"stream": "tensor", "shape": "m64n8k16", "dtype": "bf16.f32", "warpgroups": 1, "chain": True, "valid": True,
                    "rate": rate, "sms": 132, "runs": [rate], "probe": "made up", "check": "exact: made up"}

        def wide(rate, clock):
            return {**clocked("tensor", rate, clock, shape="m64n8k16", dtype="bf16.f32"), "warpgroups": 4, "chain": False}

        out = record_card.merged([recording(1980, wide(0.5, 1.83), chain(0.22)), recording(1200, wide(0.5, 1.2), chain(0.22)),
                                  recording(900, wide(0.48, 0.9), chain(0.22))])
        self.assertEqual(out["rows"], [{"stream": "tensor", "shape": "m64n8k16", "dtype": "bf16.f32", "sms": 132, "points": [
            {"warpgroups": 4, "chain": False, "clock_ghz": 0.9, "rate": 0.48},
            {"warpgroups": 4, "chain": False, "clock_ghz": 1.2, "rate": 0.5},
            {"warpgroups": 4, "chain": False, "clock_ghz": 1.83, "rate": 0.5},
            {"warpgroups": 1, "chain": True, "rate": 0.22}]}])
        rates = facts.rates_from(out)
        row = rates.row("tensor", "m64n8k16", "bf16.f32")
        self.assertEqual((pricing.rate_at(rates, row, 1.0, {"chain": True}), pricing.rate_at(rates, row, 1.0, {"warpgroups": 4})),
                         (0.22, 0.5))
        with self.assertRaises(SystemExit) as e:
            record_card.merged([recording(1980, chain(0.22)), recording(1200, chain(0.2))])
        self.assertIn("timed at no clock and its rates differ", str(e.exception))
        one = record_card.merged([recording(1980, wide(0.5, 1.83), chain(0.22))])
        self.assertEqual(one["rows"][0]["points"], [{"warpgroups": 4, "chain": False, "rate": 0.5},
                                                    {"warpgroups": 1, "chain": True, "rate": 0.22}])

    def test_the_integer_step_and_the_register_a_widths_are_rows_of_their_own(self):
        """The warpgroup MMA's integer step (m64n64k32, u8.s32, A from a shared tile) and its value step at widths with A from
        registers (m64n24k16 ...) are each a `tensor` row, their points the situations they were measured in."""
        def point(shape, dtype, rate, a_registers):
            return {**clocked("tensor", rate, 1.83, shape=shape, dtype=dtype), "warpgroups": 4, "chain": False,
                    "a_registers": a_registers}

        out = record_card.merged([recording(1980, point("m64n64k32", "u8.s32", 1.0, False), point("m64n24k16", "bf16.f32", 0.9, True)),
                                  recording(1200, point("m64n64k32", "u8.s32", 1.0, False), point("m64n24k16", "bf16.f32", 0.9, True))])
        self.assertEqual([(r["shape"], r["dtype"], r["points"][0]["a_registers"]) for r in out["rows"]],
                         [("m64n64k32", "u8.s32", False), ("m64n24k16", "bf16.f32", True)])
        rates = facts.rates_from(out)
        self.assertEqual(pricing.rate_at(rates, rates.row("tensor", "m64n64k32", "u8.s32"), 1.83, {"warpgroups": 4, "a_registers": False}), 1.0)

    def test_a_recording_before_situations_reads_as_its_probe_ran_it(self):
        """The H100's card's recordings (the probe at e6b937d) state no situation and hold `wgmma.step` costs: `--legacy`
        reads each tensor row in the situation that probe ran it and each step cost as a chain row, its 4 warp instructions
        over the step's cycles; a recording of another probe is refused."""
        old = {**recording(1980, {**clocked("tensor", 0.66, 1.83, shape="m16n8k16", dtype="f16.f32")}),
               "source": {"kind": "measured", "card": "NVIDIA H100 80GB HBM3", "probe": record_card.LEGACY[0]}}
        for r in old["rows"]:
            del r["valid"]
        old["costs"] = [{"cost": "wgmma.step", "shape": "m64n8k16", "dtype": "bf16.f32", "cycles": 18.0, "runs": [18.0, 18.5],
                         "probe": "made up", "check": "exact: made up"},
                        {"cost": "shared.port", "op": "cp.async.cg", "cycles": 0.29, "runs": [0.3], "probe": "made up",
                         "check": "exact: made up"}]
        read = record_card.legacy(old)
        self.assertEqual(record_card.invalid(read), [])
        self.assertEqual([(r["shape"], r["warpgroups"], r["chain"]) for r in read["rows"]],
                         [("m16n8k16", 4, False), ("m64n8k16", 1, True)])
        self.assertAlmostEqual(read["rows"][1]["rate"], 4 / 18)
        self.assertEqual([c["cost"] for c in read["costs"]], ["shared.port"])
        facts.rates_from(read)
        with self.assertRaises(SystemExit) as e:
            record_card.legacy(recording(1980))
        self.assertIn("--legacy reads recordings of the probe at", str(e.exception))

    def test_a_missing_row_and_a_lock_twice_are_refused(self):
        lacking = [*self.tables[:2], {**self.tables[2], "rows": self.tables[2]["rows"][1:]}]
        with self.assertRaises(SystemExit) as e:
            record_card.merged(lacking)
        self.assertIn("holds no row", str(e.exception))
        with self.assertRaises(SystemExit) as e:
            record_card.merged([self.tables[0], self.tables[0]])
        self.assertIn("each a recording at its own locked clock", str(e.exception))



class Stored(unittest.TestCase):
    """THE RECORDING IN THE RESULTS STORE (T300, docs/specs/floor/floor.md#the-probes): `//probes/record:h100.sample` writes the 8 locks'
    tables as one sample directory (the store step's contract) at the label `@warpline//probes/record:h100`; stored, its folder's
    `h100_*` are what `record_card --from` reads, and the card cites the sample it was built from."""
    LABEL = "@warpline//probes/record:h100"

    def recordings(self, root):
        out = []
        for mhz in (1200, 1980):
            where = root / f"h100_{mhz:04d}"
            where.mkdir(parents=True)
            table = recording(mhz, clocked("hbm.read", 3228.0, mhz / 1000))
            table["source"]["probe"] = "a" * 40
            table["about"] = "probes/sm90a.cu: a made-up recording"
            (where / "rates.json").write_text(json.dumps(table))
            out.append(where)
        return out

    def test_the_sample_names_the_probe_the_card_the_locks_and_keeps_each_table_unchanged(self):
        root = Path(tempfile.mkdtemp())
        out = sample.build(self.LABEL, self.recordings(root / "rec"), root / "sample")
        doc = json.loads((out / "sample.json").read_text())
        self.assertEqual((doc["label"], doc["output"], doc["timing"], doc["error"]), (self.LABEL, "recording.json", True, None))
        self.assertEqual(doc["parts"], ["h100_1200/rates.json", "h100_1980/rates.json"])
        self.assertEqual(doc["semantics"]["locks_mhz"], [1200, 1980])
        self.assertEqual(doc["provenance"]["checkouts"]["warpline"]["git_sha"], "a" * 40)
        self.assertIsNone(doc["provenance"]["checkouts"]["warpline"]["diff_sha256"])
        manifest = json.loads((out / "recording.json").read_text())
        self.assertEqual(manifest["tables"], {"1200": "h100_1200/rates.json", "1980": "h100_1980/rates.json"})
        for name in ("h100_1200", "h100_1980"):
            self.assertEqual((out / name / "rates.json").read_bytes(), (root / "rec" / name / "rates.json").read_bytes())

    def test_a_dirty_probe_or_two_commits_are_not_a_recording_the_store_keeps(self):
        root = Path(tempfile.mkdtemp())
        rec = self.recordings(root / "rec")
        table = json.loads((rec[0] / "rates.json").read_text())
        table["source"]["probe"] = "a" * 40 + "-dirty"
        (rec[0] / "rates.json").write_text(json.dumps(table))
        with self.assertRaises(SystemExit) as e:
            sample.build(self.LABEL, rec, root / "s")
        self.assertIn("not one", str(e.exception))
        table["source"]["probe"] = "a" * 40
        (rec[1] / "rates.json").write_text(json.dumps({**json.loads((rec[1] / "rates.json").read_text()),
                                                       "source": {**table["source"], "probe": "b" * 40 + "-dirty"}}))
        (rec[0] / "rates.json").write_text(json.dumps({**table, "source": {**table["source"], "probe": "b" * 40 + "-dirty"}}))
        with self.assertRaises(SystemExit) as e:
            sample.build(self.LABEL, rec, root / "s2")
        self.assertIn("dirty", str(e.exception))

    def test_the_card_cites_the_stored_sample_it_was_built_from_and_a_loose_directory_none(self):
        root = Path(tempfile.mkdtemp())
        folder = root / "records" / "warpline" / "probes" / "record" / "h100" / "20261202T000000Z-abcd1234"
        folder.mkdir(parents=True)
        (folder.parent / f"{folder.name}.json").write_text(json.dumps({"label": self.LABEL, "run": folder.name}))
        parts = [folder / "h100_1200", folder / "h100_1980"]
        self.assertEqual(record_card.recording_cited(parts),
                         f"{self.LABEL} sample {folder.name} (data:records/warpline/probes/record/h100/{folder.name})")
        loose = self.recordings(root / "loose")
        self.assertIsNone(record_card.recording_cited(loose))
        tables = [recording(1200, clocked("hbm.read", 3228.0, 1.2)), recording(1980, clocked("hbm.read", 3228.0, 1.98))]
        for t in tables:
            t["about"] = "probes/sm90a.cu: made up"
        self.assertIn("built from the recording " + self.LABEL, record_card.merged(tables, record_card.recording_cited(parts))["about"])
        self.assertNotIn("built from", record_card.merged(tables)["about"])


if __name__ == "__main__":
    unittest.main()
