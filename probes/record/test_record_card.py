"""A CARD'S RECORDING REFUSES A ROW UNDER THE HARDWARE'S PEAK (docs/floor.md#the-probes): the table a probe writes
(`table_test.bin`, the probes' own writer over made-up sweeps) reads as a rates table, each swept row and cost with the
count it took, its every count and whether it reached its plateau, and the writer names the ones that did not; a table whose
rows and costs each reached the plateau of their sweep of the work in flight is written into the card; one whose sweep did
not (`"plateau": false`) is refused, naming the row and its sweep, and the card is left as it was. No GPU: the tables are
made up, or the shipped H100 card's own, each row given a sweep.

Argument: the table writer's test program (`:table_test.bin`)."""
import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import record_card
from warpline import facts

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

    def test_a_failed_count_fails_its_row_and_the_run(self):
        self.assertEqual(self.run_.returncode, 1, self.run_.stderr)
        self.assertNotIn("shared.read", [r["stream"] for r in self.table["rows"]])

    def test_it_reads_as_a_rates_table(self):
        self.assertEqual(self.table["format"], "warpline-rates/2")
        self.assertTrue(all("clock_ghz" not in r for r in self.table["rows"]) and "clock_ghz" not in self.table)
        rates = facts.rates_from(self.table)
        self.assertEqual([r.label for r in rates.rows], ["hbm.read", "l2.shared@131072", "tensor m16n8k16 f16.f32", "issue"])
        self.assertEqual(rates.row("hbm.read").rate, 12.0)
        self.assertEqual(rates.cost("global.reduce", "red.global.add.v2.f32", "spread").cycles, 11.5)

    def test_each_row_its_sweep_the_count_it_took_and_its_plateau(self):
        by = {r["stream"]: r for r in self.table["rows"]}
        self.assertEqual([(p["in_flight"], p["rate"]) for p in by["hbm.read"]["sweep"]], [(2, 10), (4, 12), (8, 12)])
        self.assertEqual((by["hbm.read"]["in_flight"], by["hbm.read"]["plateau"]), (4, True))
        self.assertEqual([p["in_flight"] for p in by["l2.shared"]["sweep"]], [2, 4, 8])
        self.assertEqual((by["l2.shared"]["in_flight"], by["l2.shared"]["plateau"]), (4, True))
        self.assertEqual((by["tensor"]["in_flight"], by["tensor"]["plateau"]), (8, False))
        self.assertEqual((by["issue"]["in_flight"], by["issue"]["plateau"]), (8, True))
        self.assertEqual(by["tensor"]["runs"], by["tensor"]["sweep"][-1]["runs"])
        #: each count's clock evidence: the SM clock its launch ran at and its rate a cycle an SM there (a device's stream's
        #: rate a nanosecond over its clock and its SMs)
        self.assertEqual((by["tensor"]["sweep"][0]["clock_ghz"], by["tensor"]["sweep"][0]["per_cycle"]), (1.9, 0.3))
        self.assertAlmostEqual(by["hbm.read"]["sweep"][1]["per_cycle"], 12.0 / (1.9 * 132), places=5)
        cost = self.table["costs"][0]
        self.assertEqual((cost["in_flight"], cost["plateau"]), (16, False))
        self.assertNotIn("clock_ghz", cost["sweep"][0])

    def test_the_writer_names_the_rows_under_the_peak(self):
        under = record_card.under_peak(self.table)
        self.assertEqual(len(under), 2, under)
        self.assertTrue(under[0].startswith("tensor m16n8k16 f16.f32 (its rate at each count in flight: 2: 0.3, 4: 0.53, 8: 0.6)"),
                        under)
        self.assertTrue(under[1].startswith("global.reduce red.global.add.v2.f32 spread"), under)


def swept(table, plateau=True):
    """The table with every row swept at 2, 4 and 8 in flight, its rate taken at 4 (a plateau), or at 8 still rising: one
    recording's (a row of the card's points taken as its fastest point's rate)."""
    table = copy.deepcopy(table)
    for r in table["rows"]:
        if "points" in r:
            r["rate"] = max(p["rate"] for p in r.pop("points"))
        rates = [r["rate"] * 0.9, r["rate"], r["rate"]] if plateau else [r["rate"] * 0.8, r["rate"] * 0.9, r["rate"]]
        r.update(in_flight=4 if plateau else 8, plateau=plateau,
                 sweep=[{"in_flight": n, "rate": x, "runs": [x]} for n, x in zip((2, 4, 8), rates)])
    return table


class Plateau(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.card = self.dir / SHIPPED.name
        self.card.write_text(SHIPPED.read_text())
        self.table = json.loads(SHIPPED.read_text())["rates"]

    def test_a_table_at_its_plateau_is_written(self):
        record_card.write_card(self.card, swept(self.table))
        written = json.loads(self.card.read_text())["rates"]
        self.assertTrue(all(r["plateau"] for r in written["rows"]))
        self.assertEqual(facts.load_rates(json.dumps(written)).rows, facts.load_rates(json.dumps(swept(self.table))).rows)

    def test_a_row_still_rising_is_refused_and_the_card_kept(self):
        before = self.card.read_text()
        table = swept(self.table)
        table["rows"] = [r if r.get("shape") != "m16n8k16" else swept({"rows": [r]}, plateau=False)["rows"][0]
                         for r in table["rows"]]
        with self.assertRaises(SystemExit) as e:
            record_card.write_card(self.card, table)
        self.assertIn("reached no plateau for tensor m16n8k16 f16.f32", str(e.exception))
        self.assertNotIn("hbm.read", str(e.exception))
        self.assertEqual(self.card.read_text(), before)

    def test_a_cost_still_falling_is_refused(self):
        table = swept(self.table)
        table["costs"][-1].update(plateau=False, sweep=[{"in_flight": 4, "cycles": 13.0, "runs": [13.0]},
                                                        {"in_flight": 8, "cycles": 12.3, "runs": [12.3]}])
        with self.assertRaises(SystemExit) as e:
            record_card.write_card(self.card, table)
        self.assertIn("global.reduce red.global.add.v2.f32 spread", str(e.exception))


def clocked(stream, rate, clock, **key):
    """A probe's row of a recording: `rate` in the stream's native unit, its one count's evidence the clock its launch ran
    at."""
    return {"stream": stream, **key, "rate": rate, "sms": 132, "runs": [rate], "in_flight": 4, "plateau": True,
            "sweep": [{"in_flight": 4, "rate": rate, "clock_ghz": clock, "per_cycle": rate, "runs": [rate]}],
            "probe": "made up", "check": "exact: made up"}


def recording(mhz, *rows):
    return {"format": "warpline-rates/2", "device": "NVIDIA H100 80GB HBM3", "sms": 132, "locked_mhz": mhz,
            "source": {"kind": "measured", "card": "NVIDIA H100 80GB HBM3", "probe": "abc"}, "rows": list(rows),
            "costs": [{"cost": "shared.port", "op": "cp.async.cg", "cycles": 0.29 if mhz == 1980 else 0.3}]}


class Points(unittest.TestCase):
    """The probe recorded at several locked SM clocks: each row of the card a list of points, the clock its taken launch
    actually ran at (the tensor rows' throttled below the lock) and its rate there in its native unit."""

    def setUp(self):
        self.tables = [recording(mhz, clocked("tensor", rate, clock, shape="m16n8k16", dtype="f16.f32"),
                                 clocked("hbm.read", 3228.0, mhz / 1000))
                       for mhz, rate, clock in ((1980, 0.665, 1.87), (1200, 0.84, 1.2), (1500, 0.80, 1.5))]

    def test_each_row_its_points(self):
        out = record_card.merged(self.tables)
        by = {r["stream"]: r for r in out["rows"]}
        self.assertEqual([(p["clock_ghz"], p["rate"], p["locked_mhz"]) for p in by["tensor"]["points"]],
                         [(1.2, 0.84, 1200), (1.5, 0.8, 1500), (1.87, 0.665, 1980)])
        self.assertTrue(all(k not in by["tensor"] for k in ("rate", "runs", "sweep", "in_flight", "plateau")))
        self.assertEqual(by["tensor"]["points"][0]["sweep"][0]["clock_ghz"], 1.2)
        rates = facts.rates_from(out)
        tensor = rates.row("tensor", "m16n8k16", "f16.f32")
        #: at the mma test's 1.80 GHz the nearest two are 1.87 and 1.5: the faster, 0.8
        self.assertEqual((tensor.rate_at(1.8), tensor.rate_at(1.0), tensor.rate), (0.8, 0.84, 0.84))
        #: a fact that does not move with the clock shows equal points
        self.assertEqual({p["rate"] for p in by["hbm.read"]["points"]}, {3228.0})
        #: the costs are the highest lock's recording's, and the lock is no table's but each point's
        self.assertEqual((rates.costs[0].cycles, "locked_mhz" in out), (0.29, False))
        self.assertEqual(record_card.merged(self.tables[:1]), self.tables[0])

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
        self.assertEqual((point["clock_ghz"], point["rate"], point["in_flight"], point["runs"]), (1.83, 0.6645, 16, [0.66, 0.6645]))

    def test_a_missing_row_and_a_lock_twice_are_refused(self):
        lacking = [*self.tables[:2], {**self.tables[2], "rows": self.tables[2]["rows"][1:]}]
        with self.assertRaises(SystemExit) as e:
            record_card.merged(lacking)
        self.assertIn("holds no row", str(e.exception))
        with self.assertRaises(SystemExit) as e:
            record_card.merged([self.tables[0], self.tables[0]])
        self.assertIn("each a recording at its own locked clock", str(e.exception))


if __name__ == "__main__":
    unittest.main()
