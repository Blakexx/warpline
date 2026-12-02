"""THE HARDWARE FACTS (docs/specs/facts/hardware-facts.md): the schema, the shipped architectures and cards read against it, a rates table and its
refusals, a card's file and its refusals, the names a card and an architecture are found by, and that the module imports
nothing of warpline. No GPU."""
import json
import re
import tempfile
import unittest
from pathlib import Path

from warpline import facts

RATES = {"format": "warpline-rates/2", "device": "test card", "sms": 4,
         "source": {"kind": "spec", "from": "the tests' card"}, "rows": [{"stream": "hbm.read", "rate": 16}]}
CARD = {"format": "warpline-facts/1", "card": "test card", "architecture": "sm_90",
        "facts": {"sm_count": {"value": 4, "declared_by": "the tests' card"}}, "rates": RATES}


class Schema(unittest.TestCase):
    def test_the_schema_is_the_files_version(self):
        self.assertEqual(facts.FORMAT, f"warpline-facts/{facts.VERSION}")
        self.assertEqual(json.loads((facts.HERE / "schema.json").read_text())["format"], facts.FORMAT)
        self.assertEqual(facts.SCHEMA.streams["hbm"].covers, ("hbm.read", "hbm.write"))
        self.assertEqual({s.scope for n, s in facts.SCHEMA.streams.items() if n.split(".")[0] in ("hbm", "l2")}, {"device"})
        self.assertEqual({s.scope for n, s in facts.SCHEMA.streams.items() if n.split(".")[0] not in ("hbm", "l2")}, {"sm"})

    def test_every_shipped_file_reads(self):
        for name in facts.architectures():
            arch = facts.architecture(name)
            self.assertEqual(arch.name, name)
            self.assertEqual(arch["cc"], int(name[3:]) * 10)
            self.assertTrue(all(f.provenance in facts.SCHEMA.provenance for f in arch.facts.values()))
        for name in facts.cards():
            self.assertEqual(facts.card(name).slug, name)

    def test_the_module_imports_nothing_of_warpline(self):
        for source in facts.HERE.rglob("*.py"):
            found = re.findall(r"^\s*(?:from|import)\s+(?:warpline\b|\.\.)", source.read_text(), re.M)
            self.assertEqual(found, [], f"{source} imports warpline")


class Architectures(unittest.TestCase):
    def test_a_feature_suffix_names_the_architecture(self):
        self.assertEqual(facts.architecture("sm_90a"), facts.architecture("sm_90"))
        hopper, ampere = facts.architecture("sm_90a"), facts.architecture("sm_80")
        self.assertEqual((hopper["smem_per_sm"], hopper["warpgroup_warps"]), (233472, 4))
        self.assertIsNone(ampere.get("warpgroup_warps"))
        with self.assertRaises(facts.FactsError) as e:
            ampere["warpgroup_warps"]
        self.assertIn("sm_80 states no warpgroup_warps", str(e.exception))
        with self.assertRaises(facts.FactsError):
            hopper.get("no_such_fact")
        with self.assertRaises(facts.FactsError) as e:
            facts.architecture("sm_12")
        self.assertIn("sm_90", str(e.exception))

    def test_a_fact_every_architecture_shares(self):
        self.assertEqual((facts.common("regs_per_thread"), facts.common("warp_size")), (255, 32))
        with self.assertRaises(facts.FactsError):
            facts.common("smem_per_sm")
        with self.assertRaises(facts.FactsError):
            facts.common("warpgroup_warps")

    def test_refusals(self):
        good = json.loads(facts.architectures()["sm_80"].read_text())
        def refused(doc, needle):
            with self.assertRaises(facts.FactsError) as e:
                facts.load(json.dumps(doc))
            self.assertIn(needle, str(e.exception))
        refused({**good, "format": "warpline-facts/2"}, "not a facts file")
        refused({**good, "architecture": "sm_80a"}, "no feature suffix")
        refused({**good, "facts": {**good["facts"], "clock": {"value": 1, "documented_by": "x"}}}, "clock is no fact")
        refused({**good, "facts": {k: v for k, v in good["facts"].items() if k != "warp_size"}}, "states no warp_size")
        refused({**good, "facts": {**good["facts"], "warp_size": {"value": 32}}}, "exactly one provenance")
        refused({**good, "facts": {**good["facts"], "warp_size": {"value": 32, "documented_by": "a", "measured_by": "b"}}},
                "exactly one provenance")
        refused({**good, "facts": {**good["facts"], "warp_size": {"value": 32.0, "documented_by": "a"}}}, "integer above 0")


class Rates(unittest.TestCase):
    def refused(self, doc, needle):
        with self.assertRaises(facts.FactsError) as e:
            facts.load_rates(json.dumps(doc))
        self.assertIn(needle, str(e.exception))

    def test_refusals(self):
        self.refused({**RATES, "rows": [{"stream": "dram", "rate": 1}]}, "no stream 'dram'")
        self.refused({**RATES, "rows": [{"stream": "l2.shared", "rate": 1}]}, "footprint")
        self.refused({**RATES, "rows": [{"stream": "hbm", "rate": 0}]}, "above 0")
        self.refused({**RATES, "rows": [{"stream": "hbm", "rate": 1}, {"stream": "hbm", "rate": 2}]}, "a second time")
        self.refused({**RATES, "rows": [{"stream": "hbm", "rate": 1, "sms": 9}]}, "1 to 4")
        self.refused({**RATES, "rows": [{"stream": "issue.Float", "rate": 1}]}, "not a class")
        self.refused({**RATES, "rows": [{"stream": "tensor", "rate": 1}]}, "shape and dtype")
        self.refused({**RATES, "clock_ghz": 2.0}, "a table states no clock")
        self.refused({**RATES, "rows": [{"stream": "hbm", "rate": 1, "clock_ghz": 2.0}]}, "states a clock")
        point = {"clock_ghz": 1.5, "rate": 2}
        self.refused({**RATES, "rows": [{"stream": "hbm", "rate": 1, "points": [point]}]}, "a rate and points")
        self.refused({**RATES, "rows": [{"stream": "hbm", "points": []}]}, "one at least")
        self.refused({**RATES, "rows": [{"stream": "hbm", "points": [point, {**point, "rate": 3}]}]}, "two points at one clock")
        self.refused({**RATES, "rows": [{"stream": "hbm", "points": [{"rate": 2}, point]}]}, "as a rate of no clock and again")
        self.refused({**RATES, "rows": [{"stream": "hbm", "rate": 1, "chain": True}]}, "chain is no situation of hbm")
        tensor = {"stream": "tensor", "shape": "m16n8k16", "dtype": "f16.f32", "rate": 1}
        self.refused({**RATES, "rows": [{**tensor, "warpgroups": 0}]}, "a count above 0")
        self.refused({**RATES, "rows": [{**tensor, "chain": "yes"}]}, "true or false")
        self.refused({**RATES, "rows": [{**tensor, "chain": True}, {**tensor, "chain": True, "rate": 2}]}, "a second time")
        self.refused({**RATES, "rows": [{**{k: v for k, v in tensor.items() if k != "rate"}, "chain": True, "points": [{"chain": False, "rate": 1}]}]},
                     "a point states a situation its row states otherwise")
        self.refused({**RATES, "format": "warpline-rates/1"}, "clock_ghz")
        self.refused({k: v for k, v in RATES.items() if k != "source"}, "source is")
        self.refused({**RATES, "source": {"kind": "measured", "card": "x"}}, "names card, probe")
        self.refused({**RATES, "source": {"kind": "spec", "from": "x", "probe": "y"}}, "probe is not one")
        self.refused({**RATES, "rows": []}, "no rows")

    def test_a_row_its_key_and_scope(self):
        rows = facts.load_rates(json.dumps({**RATES, "rows": [
            {"stream": "issue.float", "rate": 2}, {"stream": "l2.shared", "footprint": 64, "rate": 3},
            {"stream": "tensor", "shape": "m16n8k16", "dtype": "f16.f32", "rate": 0.5}]})).rows
        self.assertEqual([(r.stream, r.key, r.label, r.scope) for r in rows],
                         [("issue", ("float",), "issue.float", "sm"), ("l2.shared", (64,), "l2.shared@64", "device"),
                          ("tensor", ("m16n8k16", "f16.f32"), "tensor m16n8k16 f16.f32", "sm")])

    def test_a_clock_dependent_row_is_a_list_of_points(self):
        """A clock-dependent row is a list of points, kept in the order of their clocks; the facts hold the DATA only: the
        selection of a rate at a clock and a situation is the pricing primitive's alone (`tests/pricing/test_pricing.py`),
        and no reader here selects (`Rate` has no `rate_at`, the one implementation is `warpline.pricing.rate_at`)."""
        rows = facts.load_rates(json.dumps({**RATES, "rows": [
            {"stream": "shared.read", "rate": 128}, {"stream": "hbm.read", "rate": 3200}, {"stream": "l2.own", "points": [
                {"clock_ghz": 2.0, "rate": 8000, "locked_mhz": 1980}, {"clock_ghz": 1.0, "rate": 6000},
                {"clock_ghz": 1.5, "rate": 7000}]}]})).rows
        shared, hbm, own = rows
        self.assertEqual([(p.clock_ghz, p.rate) for p in own.points], [(1.0, 6000.0), (1.5, 7000.0), (2.0, 8000.0)])
        self.assertEqual((own.rate, shared.rate, hbm.rate), (8000.0, 128, 3200))
        self.assertEqual(own.boundaries(), (1.5,))
        self.assertEqual(shared.boundaries(), ())
        for gone in ("rate_at", "nearest", "per_cycle_an_sm", "per_ns_an_sm"):
            self.assertFalse(hasattr(facts.Rate, gone), gone)
        self.assertFalse(hasattr(facts.Point, "matches"))

    def test_a_rate_that_depends_on_its_situation_is_a_list_of_points(self):
        """A tensor row's points are keyed by the warpgroups issuing at once, whether the steps form a chain and whether A
        comes from registers, as by the clock; a key the stream is not situated by is refused, and the in-flight count (the
        probe's own way of reaching peak within a situation) is no situation. A probe's table writes a row a situation:
        one row of their points."""
        tensor = {"stream": "tensor", "shape": "m64n8k16", "dtype": "bf16.f32"}
        row = facts.load_rates(json.dumps({**RATES, "rows": [
            {**tensor, "warpgroups": 4, "chain": False, "points": [{"clock_ghz": 1.0, "rate": 0.5}, {"clock_ghz": 1.5, "rate": 0.45},
                                                           {"clock_ghz": 2.0, "rate": 0.4}]},
            {**tensor, "warpgroups": 1, "chain": True, "a_registers": False, "rate": 0.2},
            {**tensor, "points": [{"warpgroups": 2, "chain": True, "a_registers": True, "rate": 0.3}]}]})).row(
                "tensor", "m64n8k16", "bf16.f32")
        self.assertEqual(sorted(row.situations()), sorted(((("chain", False), ("warpgroups", 4)),
                                            (("a_registers", False), ("chain", True), ("warpgroups", 1)),
                                            (("a_registers", True), ("chain", True), ("warpgroups", 2)))))
        self.assertEqual((row.rate, row.boundaries()), (0.5, (1.5,)))
        self.assertEqual(facts.SCHEMA.streams["tensor"].situated_by, ("warpgroups", "chain", "a_registers"))
        self.assertNotIn("in_flight", facts.SCHEMA.situations)
        #: a recording's own `in_flight` (the count the sweep took) is the probe's evidence: it is read as no situation
        counted = facts.load_rates(json.dumps({**RATES, "rows": [{**tensor, "rate": 0.5, "in_flight": 4}]})).rows[0]
        self.assertEqual(counted.situations(), ((),))
        self.refused({**RATES, "rows": [{**tensor, "rate": 0.5, "a_registers": 1}]}, "a_registers is true or false")
        self.refused({**RATES, "rows": [{"stream": "shared.read", "rate": 1, "a_registers": True}]},
                     "a_registers is no situation of shared.read")

    def test_a_first_format_table_reads_as_its_canonical_equal(self):
        """A `/1` table's rates are a cycle an SM at a clock: an SM's own stream's is kept, a device's is its rate x its
        clock (its row's, else the table's) x its SMs, a nanosecond's."""
        v1 = {**RATES, "format": "warpline-rates/1", "clock_ghz": 2.0, "rows": [
            {"stream": "hbm.read", "rate": 16, "runs": [15, 16]}, {"stream": "hbm.write", "rate": 10, "clock_ghz": 1.5, "sms": 2},
            {"stream": "issue", "rate": 3.5}]}
        rows = facts.load_rates(json.dumps(v1)).rows
        self.assertEqual([(r.stream, r.rate) for r in rows], [("hbm.read", 128.0), ("hbm.write", 30.0), ("issue", 3.5)])
        self.assertEqual(facts._from_v1(v1)["rows"][0]["runs"], [120.0, 128.0])

    def test_costs_and_their_accessors(self):
        rates = facts.load_rates(json.dumps({**RATES, "costs": [
            {"cost": "shared.port", "op": "cp.async.cg", "cycles": 0.25},
            {"cost": "global.reduce", "op": "red.global.add.f32", "rows": "own", "cycles": 9.5}]}))
        self.assertEqual(rates.row("hbm.read").rate, 16)
        self.assertEqual(rates.cost("shared.port", "cp.async.cg").label, "shared.port cp.async.cg")
        self.assertEqual(rates.cost("global.reduce", "red.global.add.f32", "own").cycles, 9.5)
        with self.assertRaises(facts.FactsError) as e:
            rates.cost("shared.port", "cp.async.ca")
        self.assertIn("states no cost shared.port cp.async.ca", str(e.exception))
        with self.assertRaises(facts.FactsError) as e:
            rates.row("hbm.write")
        self.assertIn("holds no hbm.write row on 4 SMs", str(e.exception))
        self.assertEqual(facts.load_rates(json.dumps({**RATES, "rows": [{"stream": "issue.float", "rate": 2}]}))
                         .row("issue.float").key, ("float",))

    def test_measures_and_their_accessors(self):
        """A MEASURE (the schema's `measures`): a fact no floor prices, keyed as the schema says, on the SMs it was measured on."""
        scatter = {"measure": "hbm.scatter", "read_bytes": 16, "grain": 32, "rate": 900.0, "dram_bytes_per_read": 32.0}
        atomic = {"measure": "l2.atomic", "op": "red.global.add.u32", "lanes": 1, "counters": 4, "sms": 2, "rate": 1.5}
        rates = facts.load_rates(json.dumps({**RATES, "measures": [scatter, atomic]}))
        self.assertEqual(rates.measure("hbm.scatter", 16, 32).value("dram_bytes_per_read"), 32.0)
        self.assertEqual(rates.measure("l2.atomic", "red.global.add.u32", 1, 4, sms=2).label, "l2.atomic red.global.add.u32 1 4")
        self.assertEqual(rates.priced, rates.rows)
        with self.assertRaises(facts.FactsError) as e:
            rates.measure("hbm.scatter", 16, 64)
        self.assertIn("states no measure hbm.scatter 16 64", str(e.exception))
        for bad, why in (({**scatter, "measure": "launch"}, "no measure 'launch'"), ({**scatter, "grain": 0}, "names its grain"),
                         ({**scatter, "grain": None}, "names its grain"), ({**atomic, "op": ""}, "names its op"),
                         ({**scatter, "rate": 0}, "above 0"), ({**scatter, "dram_bytes_per_read": -1}, "above 0"),
                         ({**atomic, "sms": 5}, "1 to 4")):
            self.refused({**RATES, "measures": [bad]}, why)
        self.refused({**RATES, "measures": [scatter, scatter]}, "a second time")

    def test_cost_refusals(self):
        cost = {"cost": "shared.port", "op": "ld.global.cg", "cycles": 1.2}
        self.refused({**RATES, "costs": [{**cost, "cost": "launch"}]}, "no cost 'launch'")
        self.refused({**RATES, "costs": [{k: v for k, v in cost.items() if k != "op"}]}, "names its op")
        self.refused({**RATES, "costs": [{**cost, "cycles": 0}]}, "above 0")
        self.refused({**RATES, "costs": [cost, cost]}, "a second time")

    def test_the_sources_said(self):
        self.assertIn("a spec (the tests' card)", facts.load_rates(json.dumps(RATES)).said)
        measured = {**RATES, "source": {"kind": "measured", "card": "a card", "probe": "abc123"}}
        self.assertEqual(facts.load_rates(json.dumps(measured)).said, "measured on a card by the probe at abc123")


class Cards(unittest.TestCase):
    def test_a_shipped_card_by_name(self):
        self.assertIn("h100-80gb-hbm3", facts.cards())
        h100 = facts.card("NVIDIA H100 80GB HBM3")
        self.assertEqual(h100, facts.card("h100-80gb-hbm3"))
        self.assertEqual((h100["sm_count"], h100["l2_bytes"], h100["warpgroup_warps"]), (132, 52428800, 4))
        self.assertEqual(h100.architecture.name, "sm_90")
        by_slug, by_device = facts.rates_of("h100-80gb-hbm3"), facts.rates_of("NVIDIA H100 80GB HBM3")
        self.assertEqual(by_slug, by_device)
        self.assertEqual(by_slug, h100.rates)
        self.assertEqual((by_slug.sms, by_slug.source["kind"]), (132, "measured"))
        with self.assertRaises(facts.FactsError) as e:
            facts.rates_of("no such card")
        self.assertIn("h100-80gb-hbm3", str(e.exception))

    def test_the_rates_of_a_file_a_table_or_a_card(self):
        with tempfile.TemporaryDirectory() as d:
            table, card, bare = (Path(d) / n for n in ("t.json", "c.json", "b.json"))
            table.write_text(json.dumps(RATES))
            card.write_text(json.dumps(CARD))
            bare.write_text(json.dumps({k: v for k, v in CARD.items() if k != "rates"}))
            self.assertEqual(facts.rates_of(str(table)), facts.rates_of(str(card)))
            with self.assertRaises(facts.FactsError) as e:
                facts.rates_of(str(bare))
            self.assertIn("holds no rates", str(e.exception))

    def test_refusals(self):
        def refused(doc, needle):
            with self.assertRaises(facts.FactsError) as e:
                facts.load(json.dumps(doc))
            self.assertIn(needle, str(e.exception))
        refused({**CARD, "architecture": "sm_12"}, "no architecture 'sm_12'")
        refused({**CARD, "facts": {}}, "states no sm_count")
        refused({**CARD, "facts": {**CARD["facts"], "warp_size": {"value": 32, "declared_by": "x"}}}, "warp_size is no fact")
        refused({**CARD, "card": "another card"}, "its rates are of 'test card'")
        refused({**CARD, "facts": {"sm_count": {"value": 8, "declared_by": "x"}}}, "measured on 4 SMs, the card has 8")
        refused({**CARD, "clock": 2}, "a card's file holds")
        self.assertEqual(facts.load(json.dumps(CARD))["max_threads_per_sm"], 2048)


if __name__ == "__main__":
    unittest.main()
