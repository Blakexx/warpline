"""THE PRICING PRIMITIVE (docs/specs/floor/floor.md#the-pricing-primitive): one implementation, the header `include/warpline/pricing.hpp`,
which the Python floor binds (`warpline.pricing`) and a kernel library's planning pass calls with a card's generated facts
header. Held here: the header's streams, kinds, scopes and covers are the facts' schema's; the facts reader's rate at a
situation is the primitive's; the H100's generated header, priced at compile time and at run time (`card_prices.cc`),
prices as the binding does over the card's facts file; a refusal names the usage. No GPU.

Argument: the header's program (`:card_prices`)."""
import json
import subprocess
import sys
import unittest
from pathlib import Path

from warpline import facts, pricing

PROGRAM = Path(sys.argv[1])
sys.argv = sys.argv[:1]
H100 = facts.card("h100-80gb-hbm3")
CLOCKS = (0.9, 1.5, 1.83)


class Header(unittest.TestCase):
    def test_its_tables_are_the_schemas(self):
        """The streams in the schema's order with its scopes and covers; the kinds the floor's quantities'."""
        #: the schema's streams, then its COSTS (each an SM's own stream of its bytes: `Rates.priced`)
        self.assertEqual(list(pricing.streams()), [*facts.SCHEMA.streams, *facts.SCHEMA.costs])
        lib = pricing.library()
        for name, s in pricing.streams().items():
            spec = facts.SCHEMA.streams.get(name)
            self.assertEqual(bool(lib.warpline_pricing_device_scope(s)), spec is not None and spec.scope == "device", name)
            covered = {k for k, i in pricing.kinds().items() if lib.warpline_pricing_covers(s, i)}
            #: the unkeyed issue row prices the MMAs too (an MMA is a warp instruction issued); a cost covers its own kind
            self.assertEqual(covered, set(spec.covers) | ({"tensor"} if name == "issue" else set()) if spec else {name}, name)
        self.assertEqual(set(pricing.kinds()), {"hbm.read", "hbm.write", "l2.own", "l2.shared", "shared.read", "shared.write",
                                                "tensor", "issue", *facts.SCHEMA.costs})
        self.assertEqual(pricing.enumerator("l2.shared"), "::warpline::pricing::kL2Shared")


def table(*rows) -> facts.Rates:
    return facts.load_rates(json.dumps({"format": "warpline-rates/2", "device": "test card", "sms": 4,
                                        "source": {"kind": "spec", "from": "the tests' card"}, "rows": list(rows)}))


class ReadersOfRates(unittest.TestCase):
    """THE ONE IMPLEMENTATION: a reader's rate at a clock and a situation is `pricing.rate_at` (the header's), the facts
    hold the data alone."""

    def test_a_rate_in_its_native_unit_at_a_clock(self):
        """A clock-dependent row is a list of points: its rate at a clock is the faster of the two nearest it; a row of one
        rate holds at every clock; an SM's own stream is a cycle an SM, a device's a nanosecond, its SMs at once."""
        rates = table({"stream": "shared.read", "rate": 128}, {"stream": "hbm.read", "rate": 3200},
                      {"stream": "l2.own", "points": [{"clock_ghz": 2.0, "rate": 8000}, {"clock_ghz": 1.0, "rate": 6000},
                                                      {"clock_ghz": 1.5, "rate": 7000}]})
        shared, hbm, own = rates.rows
        self.assertEqual([pricing.rate_at(rates, own, c) for c in (0.5, 1.2, 1.8, 3.0)], [7000.0, 7000.0, 8000.0, 8000.0])
        self.assertEqual(pricing.rate_at(rates, shared, 0.1), 128)
        self.assertEqual((pricing.speed(rates, shared, 2.0), pricing.speed(rates, hbm, 2.0)), ((128, 256), (400, 800)))
        self.assertEqual(pricing.speed(rates, own, 1.2)[1], 7000 / 4)

    def test_a_rate_in_a_situation(self):
        """At a declared situation each situation it matches gives the faster of its two nearest points, and the row the
        fastest of those; a key not declared is any value's, a key a point does not state any declared; no point matching is
        a gap (0), never another situation's rate; a key the stream is not situated by is refused. The operand source is a
        situation of its own: the register-A and the shared-A form each have their points."""
        tensor = {"stream": "tensor", "shape": "m64n8k16", "dtype": "bf16.f32"}
        rates = table(
            {**tensor, "warpgroups": 4, "chain": False, "points": [{"clock_ghz": 1.0, "rate": 0.5}, {"clock_ghz": 1.5, "rate": 0.45},
                                                                   {"clock_ghz": 2.0, "rate": 0.4}]},
            {**tensor, "warpgroups": 1, "chain": True, "a_registers": False, "rate": 0.2},
            {**tensor, "points": [{"warpgroups": 1, "chain": True, "a_registers": True, "rate": 0.25},
                                  {"warpgroups": 2, "chain": True, "rate": 0.3}]})
        row = rates.rows[0]
        at = lambda clock, **s: pricing.rate_at(rates, row, clock, s)  # noqa: E731
        self.assertEqual((at(2.0), at(2.0, warpgroups=4, chain=False), row.rate), (0.45, 0.45, 0.5))
        self.assertEqual((at(1.0, warpgroups=1, chain=True), at(1.0, warpgroups=1, chain=True, a_registers=False),
                          at(1.0, warpgroups=1, chain=True, a_registers=True)), (0.25, 0.2, 0.25))
        self.assertEqual((at(1.0, chain=True), at(1.0, warpgroups=2, a_registers=False)), (0.3, 0.3))
        self.assertEqual(at(1.0, warpgroups=3), 0)
        self.assertEqual(at(1.0, warpgroups=1, chain=False), 0)
        with self.assertRaises(pricing.PricingError) as e:
            at(1.0, lanes=1)
        self.assertIn("lanes is no situation of tensor", str(e.exception))
        peak = table({**tensor, "rate": 0.5}).rows[0]
        self.assertEqual(pricing.rate_at(table({**tensor, "rate": 0.5}), peak, 1.0, {"warpgroups": 1, "chain": True}), 0.5)

    def test_the_rate_holds_between_the_boundaries(self):
        """The facts' boundaries (the clocks at which a situation's two nearest points change) are where the primitive's rate
        can change: between two neighbouring boundaries it is one value, on every row and situation of the H100."""
        rates = H100.rates
        for r in rates.rows:
            edges = (0.0, *r.boundaries(), 4.0)
            for s in ((), *r.situations()):
                for lo, hi in zip(edges, edges[1:]):
                    probes = {pricing.rate_at(rates, r, lo + (hi - lo) * f, dict(s)) for f in (0.05, 0.5, 0.95)}
                    self.assertEqual(len(probes), 1, (r.label, s, lo, hi))

    def test_the_primitive_reads_each_situation_the_facts_name(self):
        """On every row and situation of the H100, the primitive's rate is that situation's own point's where the situation
        has one point at the clock of that point (the point itself is among the two nearest)."""
        rates = H100.rates
        for r in rates.rows:
            for p in r.points:
                if p.clock_ghz is None:
                    continue
                self.assertGreaterEqual(pricing.rate_at(rates, r, p.clock_ghz, dict(p.situation)), p.rate, (r.label, p))


class GeneratedHeader(unittest.TestCase):
    """The H100's generated facts header priced by `card_prices.cc` (each row's speed at each of its situations and at none,
    and the usages its `kUses` names, at three clocks) is the binding's over the card's facts file, exactly."""

    @classmethod
    def setUpClass(cls):
        out = subprocess.run([str(PROGRAM)], capture_output=True, text=True, check=True)
        cls.lines = [json.loads(line) for line in out.stdout.splitlines()]

    def test_each_rows_speed(self):
        rates = H100.rates
        speeds = [x for x in self.lines if "row" in x]
        self.assertEqual(len(speeds), len(CLOCKS) * sum(1 + len(r.points or (0,)) for r in rates.priced))
        for x in speeds:
            r = rates.priced[x["row"]]
            s = () if x["situation"] is None else tuple(
                (k, v) for k, v in (("a_registers", None if x["situation"][2] < 0 else bool(x["situation"][2])),
                                    ("chain", None if x["situation"][1] < 0 else bool(x["situation"][1])),
                                    ("warpgroups", x["situation"][0] or None)) if v is not None)
            self.assertEqual((x["cycle"], x["ns"]), pricing.speed(rates, r, x["clock"], s), x)

    def test_the_usages_price(self):
        rates = H100.rates
        uses = [pricing.Usage("hbm.read", 1e9), pricing.Usage("l2.shared", 1e8, (2097152,)), pricing.Usage("shared.read", 1e7),
                pricing.Usage("tensor", 1e6, ("m64n8k16", "bf16.f32"), (("chain", True), ("warpgroups", 1))),
                pricing.Usage("tensor", 1e6, ("m16n8k16", "f16.f32")), pricing.Usage("issue", 1e6, ("float",)),
                pricing.Usage("global.reduce", 1e6, ("red.global.add.f32", "own")),
                pricing.Usage("shared.port", 1e6, ("cp.async.cg",)), pricing.Usage("l2.shared", 1e6, (4096,))]
        index = {id(r): i for i, r in enumerate(rates.priced)}
        for x in (x for x in self.lines if "price" in x):
            got = pricing.price(rates, uses, 132, 132, x["clock"])
            at = lambda r: -1 if r is None else index[id(r)]  # noqa: E731
            self.assertEqual(x["price"], [got.cycles, got.ns, at(got.binding), got.own[0], got.own[1], at(got.own[2]),
                                          got.device[0], got.device[1], at(got.device[2]), got.refused])
            self.assertEqual(got.binding.label, "hbm.read")
            self.assertEqual(got.own[2].label, "tensor m64n8k16 bf16.f32")

    def test_a_warpgroup_mma_step_is_four_warp_instructions_and_prices_the_hardwares_dense_peak(self):
        """THE TENSOR ROWS' UNIT (T300): a tensor row's rate is MMA WARP instructions a cycle an SM, a warpgroup MMA's step 4 of them
        (one of each of its warps). The shipped row's 0.125 a cycle is so 0.03125 warpgroup instructions, a step of m64n64k16
        (65536 FMA) every 32 cycles: 2048 FMA a cycle an SM, the H100's dense bf16 peak (989 TFLOP/s over 132 SMs at 1.83 GHz),
        not 4x it; and a usage of a step is priced at 4 of the unit (`pricing.hpp`'s example: `steps * 4`)."""
        steps, fma = 1e6, 64 * 64 * 16
        got = pricing.price(H100.rates, [pricing.Usage("tensor", 4 * steps, ("m64n64k16", "bf16.f32"),
                                                       (("chain", False), ("warpgroups", 4)))], 132, 1, 1.5)
        self.assertAlmostEqual(got.cycles / steps, 32.0, delta=0.01)
        self.assertAlmostEqual(steps * fma / got.cycles, 2048.0, delta=1.0)
        self.assertAlmostEqual(2048 * 2 * 132 * 1.83e9 / 1e12, 989.4, delta=0.5)

    def test_its_facts_are_the_cards(self):
        text = pricing.header(H100, "h100-80gb-hbm3.json")
        self.assertIn("namespace warpline::cards::h100_80gb_hbm3 {", text)
        self.assertIn("inline constexpr int sm_count = 132;", text)
        self.assertIn("inline constexpr int warpgroup_warps = 4;", text)
        self.assertIn(f"inline constexpr int kRows = {len(H100.rates.priced)},", text)
        self.assertIn('"global.reduce red.global.add.f32 own", "red.global.add.f32", "own"}', text)

class Costs(unittest.TestCase):
    """THE MEASURED COSTS' KINDS: `global.reduce` and `shared.port` usages are priced by the card's cost of the operation (its
    cycles a 128 bytes), as an SM's own stream: cycles over the SMs the work spreads on, nanoseconds at the clock."""

    def test_a_cost_is_cycles_a_128_bytes(self):
        rates = H100.rates
        cost = rates.cost("global.reduce", "red.global.add.f32", "own")
        got = pricing.price(rates, [pricing.Usage("global.reduce", 128e6, ("red.global.add.f32", "own"))], 132, 1, 1.5)
        self.assertEqual((got.refused, got.binding.label), (-1, "global.reduce red.global.add.f32 own"))
        self.assertAlmostEqual(got.cycles, 1e6 * cost.cycles, delta=1e-6 * got.cycles)
        self.assertAlmostEqual(got.ns, got.cycles / 1.5, delta=1e-9 * got.ns)
        self.assertEqual(got.own[2], got.binding)
        self.assertEqual(got.device[2], None)
        port = pricing.price(rates, [pricing.Usage("shared.port", 128e6, ("cp.async.cg",))], 132, 132, 1.5)
        self.assertAlmostEqual(port.cycles, 1e6 * rates.cost("shared.port", "cp.async.cg").cycles / 132, delta=1e-6)

    def test_a_cost_is_keyed_by_its_operation_and_rows(self):
        rates = H100.rates
        own = pricing.price(rates, [pricing.Usage("global.reduce", 1e6, ("red.global.add.f32", "own"))], 132, 1, 1.5).cycles
        spread = pricing.price(rates, [pricing.Usage("global.reduce", 1e6, ("red.global.add.f32", "spread"))], 132, 1, 1.5).cycles
        self.assertLess(own, spread)
        for use in (pricing.Usage("global.reduce", 1.0, ("red.global.add.f64", "own")),
                    pricing.Usage("global.reduce", 1.0, ("red.global.add.f32", "mine")),
                    pricing.Usage("shared.port", 1.0, ("cp.async.cs",)), pricing.Usage("shared.port", 1.0)):
            got = pricing.price(rates, [use], 132, 1, 1.5)
            self.assertEqual((got.refused, got.why), (0, pricing.NO_ROW), use)
        bare = table({"stream": "hbm.read", "rate": 128})                  # a table that states no cost holds no such row
        self.assertEqual(pricing.price(bare, [pricing.Usage("shared.port", 1.0, ("cp.async.cg",))], 4, 1, 1.5).why, pricing.NO_ROW)

    def test_a_cost_is_the_family_it_drains(self):
        rates = H100.rates
        self.assertEqual([r.family for r in rates.priced if r.stream in facts.SCHEMA.costs][:1], ["shared"])
        self.assertEqual({r.family for r in rates.priced if r.stream == "global.reduce"}, {"l2"})
        self.assertEqual({r.scope for r in rates.priced if r.stream in facts.SCHEMA.costs}, {"sm"})


class SharedFootprint(unittest.TestCase):
    """THE FOOTPRINT RULE: a shared L2 usage at footprint F is priced by the row of the largest footprint at most F; below the
    smallest row's, by the smallest row (a smaller table reads no slower: still a lower bound), never refused."""

    def test_below_the_smallest_row_is_the_smallest_row(self):
        rates = table({"stream": "l2.shared", "footprint": 131072, "rate": 512}, {"stream": "l2.shared", "footprint": 4194304, "rate": 384})
        at = lambda f: pricing.price(rates, [pricing.Usage("l2.shared", 4096.0, (f,))], 4, 4, 1.0)  # noqa: E731
        for f, row in ((1, 131072), (65536, 131072), (131071, 131072), (131072, 131072), (4194303, 131072), (4194304, 4194304),
                       (1 << 40, 4194304)):
            got = at(f)
            self.assertEqual((got.refused, got.binding.key), (-1, (row,)), f)
        self.assertEqual(at(65536).ns, at(131072).ns)
        #: no shared row at all is still no row
        self.assertEqual(pricing.price(table({"stream": "hbm.read", "rate": 1}), [pricing.Usage("l2.shared", 1.0, (1,))], 4, 4,
                                       1.0).why, pricing.NO_ROW)


class ListScheduler(unittest.TestCase):
    """The list scheduler's classes on SMs (`CtaClass.first_sm`, `sms`): placed only on slots of their SMs, the others on any."""

    def test_classes_on_their_sms(self):
        rates = table({"stream": "shared.read", "rate": 128.0})
        one = (0.0,)
        # 4 SMs x 2 slots (slot i on SM i mod 4): a class of 3 on SMs 1..2 (slots 1, 2, 5, 6), then one of 3 on any SM
        got = pricing.schedule(rates, [pricing.Classed(100.0, one, 3, 1, 2), pricing.Classed(10.0, one, 3)], 4, 8)
        self.assertEqual((got.cycles, got.busiest, got.ctas), (100.0, 1, 6))     # slots 1, 2, 5 take 100; the others take the free slots 0, 3, 4
        got = pricing.schedule(rates, [pricing.Classed(100.0, one, 5, 0, 1)], 4, 8)
        self.assertEqual((got.cycles, got.busiest, got.ctas, got.waves), (300.0, 0, 5, 1))  # SM 0's slots 0 and 4 only
        none = pricing.schedule(rates, [pricing.Classed(100.0, one, 2, 6, 1)], 4, 8)
        self.assertEqual((none.ctas, none.cycles), (0, 0.0))                     # no slot on its SMs: none placed


class Refused(unittest.TestCase):
    def test_a_usage_no_row_prices_and_a_situation_no_point_holds(self):
        rates = H100.rates
        got = pricing.price(rates, [pricing.Usage("hbm.read", 1.0), pricing.Usage("tensor", 1.0, ("m8n8k4", "f64.f64"))],
                            132, 132, 1.5)
        self.assertEqual((got.refused, got.why), (1, pricing.NO_ROW))
        got = pricing.price(rates, [pricing.Usage("tensor", 1.0, ("m64n8k16", "bf16.f32"), (("warpgroups", 3),))], 132, 132, 1.5)
        self.assertEqual((got.refused, got.why), (0, pricing.NO_SITUATION))
        self.assertEqual(pricing.price(rates, [pricing.Usage("hbm.read", 1.0)], 66, 66, 1.5).why, pricing.NO_ROW)


if __name__ == "__main__":
    unittest.main()
