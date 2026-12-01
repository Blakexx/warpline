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
    """The table with every row swept at 2, 4 and 8 in flight, its rate taken at 4 (a plateau), or at 8 still rising."""
    table = copy.deepcopy(table)
    for r in table["rows"]:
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
        self.assertEqual(facts.load_rates(json.dumps(written)).rows, facts.load_rates(json.dumps(self.table)).rows)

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


def clocked(stream, rate, clock, sms=132, **key):
    """A probe's row of a table at the SM clock `clock`: `rate` a cycle an SM there, written in the stream's canonical unit
    (a device's stream's a nanosecond, its SMs at once, until a card measures it), its one count's evidence."""
    device = stream.split(".")[0] in ("hbm", "l2")
    value = rate * clock * sms if device else rate
    return {"stream": stream, **key, "rate": value, "sms": sms, "runs": [value], "in_flight": 4, "plateau": True,
            "sweep": [{"in_flight": 4, "rate": value, "clock_ghz": clock, "per_cycle": rate, "runs": [value]}],
            "probe": "made up", "check": "exact: made up"}


def table(*rows):
    return {"format": "warpline-rates/2", "device": "NVIDIA H100 80GB HBM3", "sms": 132,
            "source": {"kind": "measured", "card": "NVIDIA H100 80GB HBM3", "probe": "abc"}, "rows": list(rows)}


class TwoClocks(unittest.TestCase):
    """The probe's run at two locked SM clocks: an SM's own stream holds its rate a cycle, a device's its rate a
    nanosecond; the L2's scope is the one that held, and each row's rate the better of the two in its scope's unit."""

    def setUp(self):
        self.first = table(clocked("tensor", 0.66, 1.98, shape="m16n8k16", dtype="f16.f32"), clocked("hbm.read", 12.4, 1.98),
                           clocked("l2.shared", 80.0, 1.98, footprint=131072), clocked("l2.own", 29.0, 1.98),
                           clocked("issue.float", 3.95, 1.98))
        self.second = table(clocked("tensor", 0.84, 1.2, shape="m16n8k16", dtype="f16.f32"),
                            clocked("hbm.read", 12.4 * 1.98 / 1.2, 1.2), clocked("l2.shared", 80.5, 1.2, footprint=131072),
                            clocked("l2.own", 29.0 * 1.98 / 1.2, 1.2), clocked("issue.float", 3.95 * 1.98 / 1.2, 1.2))

    def test_each_streams_scope_and_rate(self):
        out, lines = record_card.reconciled(self.first, self.second)
        by = {r["stream"]: r for r in out["rows"]}
        rates = facts.rates_from(out)
        #: the tensor pipe held its rate a cycle: an SM's own, the better of the two (at 1.2 GHz) taken
        self.assertEqual((by["tensor"]["invariant"], rates.row("tensor", "m16n8k16", "f16.f32").rate), ("per_cycle", 0.84))
        #: HBM held its nanosecond's: the device's
        self.assertEqual(by["hbm.read"]["invariant"], "per_ns")
        self.assertAlmostEqual(rates.row("hbm.read").rate, 12.4 * 1.98 * 132)
        #: the L2's scope is measured: the shared footprint's held its cycle's (an SM's own, a cycle an SM), the own slice's
        #: its nanosecond's (the device's)
        shared, own = rates.row("l2.shared", 131072), rates.row("l2.own")
        self.assertEqual((shared.scope, shared.rate, by["l2.shared"]["scope"]), ("sm", 80.5, "sm"))
        self.assertAlmostEqual(by["l2.shared"]["runs"][0], 80.5)                 # its runs a cycle an SM too
        self.assertEqual((own.scope, by["l2.own"]["scope"]), ("device", "device"))
        self.assertAlmostEqual(own.rate, 29.0 * 1.98 * 132)
        self.assertEqual([c["clock_ghz"] for c in by["tensor"]["clocks"]], [1.98, 1.2])
        #: a stream the schema scopes whose clocks say otherwise is said: the float pipe here held its nanosecond's
        self.assertIn("issue.float", "\n".join(lines))
        self.assertIn("the schema's scope sm, the clocks say device: SAID, not hidden", "\n".join(lines))
        self.assertNotIn("scope", by["issue.float"])

    def test_clocks_too_close_and_a_missing_row_are_refused(self):
        near = table(*[{**r, "sweep": [{**r["sweep"][0], "clock_ghz": 1.9}]} for r in self.second["rows"]])
        with self.assertRaises(SystemExit) as e:
            record_card.reconciled(self.first, near)
        self.assertIn("tell no scope apart", str(e.exception))
        with self.assertRaises(SystemExit) as e:
            record_card.reconciled(self.first, table(*self.second["rows"][1:]))
        self.assertIn("holds no row", str(e.exception))


if __name__ == "__main__":
    unittest.main()
