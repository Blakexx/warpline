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


if __name__ == "__main__":
    unittest.main()
