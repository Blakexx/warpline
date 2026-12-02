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
        self.assertEqual(list(pricing.streams()), list(facts.SCHEMA.streams))
        lib = pricing.library()
        for name, s in pricing.streams().items():
            spec = facts.SCHEMA.streams[name]
            self.assertEqual(bool(lib.warpline_pricing_device_scope(s)), spec.scope == "device", name)
            covered = {k for k, i in pricing.kinds().items() if lib.warpline_pricing_covers(s, i)}
            #: the unkeyed issue row prices the MMAs too (an MMA is a warp instruction issued)
            self.assertEqual(covered, set(spec.covers) | ({"tensor"} if name == "issue" else set()), name)
        self.assertEqual(set(pricing.kinds()), {"hbm.read", "hbm.write", "l2.own", "l2.shared", "shared.read", "shared.write",
                                                "tensor", "issue"})
        self.assertEqual(pricing.enumerator("l2.shared"), "::warpline::pricing::kL2Shared")

    def test_the_readers_rate_is_the_primitives(self):
        """The facts reader's rate at a clock and a situation (`Rate.per_cycle_an_sm`) is the primitive's speed of a row of
        one stream (a row of two is priced at the best of it and its parts: the floor's), on every row and situation."""
        rates = H100.rates
        for clock in (*CLOCKS, 0.5, 1.2, 2.5):
            for r in rates.rows:
                if r.stream in ("hbm", "shared"):
                    continue
                for s in ((), *r.situations()):
                    self.assertEqual(pricing.speed(rates, r, clock, s),
                                     (r.per_cycle_an_sm(clock, dict(s)), r.per_ns_an_sm(clock, dict(s))), (r.label, s, clock))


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
        self.assertEqual(len(speeds), len(CLOCKS) * sum(1 + len(r.points or (0,)) for r in rates.rows))
        for x in speeds:
            r = rates.rows[x["row"]]
            s = () if x["situation"] is None else tuple(
                (k, v) for k, v in (("chain", None if x["situation"][1] < 0 else bool(x["situation"][1])),
                                    ("warpgroups", x["situation"][0] or None)) if v is not None)
            self.assertEqual((x["cycle"], x["ns"]), pricing.speed(rates, r, x["clock"], s), x)

    def test_the_usages_price(self):
        rates = H100.rates
        uses = [pricing.Usage("hbm.read", 1e9), pricing.Usage("l2.shared", 1e8, (2097152,)), pricing.Usage("shared.read", 1e7),
                pricing.Usage("tensor", 1e6, ("m64n8k16", "bf16.f32"), (("chain", True), ("warpgroups", 1))),
                pricing.Usage("tensor", 1e6, ("m16n8k16", "f16.f32")), pricing.Usage("issue", 1e6, ("float",))]
        index = {id(r): i for i, r in enumerate(rates.rows)}
        for x in (x for x in self.lines if "price" in x):
            got = pricing.price(rates, uses, 132, 132, x["clock"])
            at = lambda r: -1 if r is None else index[id(r)]  # noqa: E731
            self.assertEqual(x["price"], [got.cycles, got.ns, at(got.binding), got.own[0], got.own[1], at(got.own[2]),
                                          got.device[0], got.device[1], at(got.device[2]), got.refused])
            self.assertEqual(got.binding.label, "hbm.read")
            self.assertEqual(got.own[2].label, "tensor m64n8k16 bf16.f32")

    def test_its_facts_are_the_cards(self):
        text = pricing.header(H100, "h100-80gb-hbm3.json")
        self.assertIn("namespace warpline::cards::h100_80gb_hbm3 {", text)
        self.assertIn("inline constexpr int sm_count = 132;", text)
        self.assertIn("inline constexpr int warpgroup_warps = 4;", text)
        self.assertIn(f"inline constexpr int kRows = {len(H100.rates.rows)},", text)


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
