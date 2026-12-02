"""COMPOSING THE WORK ON THE DEVICE SIDE (docs/specs/floor/floor.md#composing-the-work): the header-only composers
(`include/warpline/compose.hpp`), priced with the H100's generated facts header (`compose_floor.cc`), give the floor the Python
floor gives the same work composed with `warpline.compose` (the chain, the device, the launch's, the binding row), exactly, at
three SM clocks; and refuse as the Python helpers do (no reason, a serial piece in an overlap, an overlap of one). No GPU.

Argument: the program (`:compose_floor`)."""
import json
import subprocess
import sys
import unittest
from pathlib import Path

from warpline import compose as c
from warpline import facts, floor

PROGRAM = Path(sys.argv[1])
sys.argv = sys.argv[:1]
H100 = facts.card("h100-80gb-hbm3")


def composed() -> dict:
    """The work of `compose_floor.cc`, kind for kind: a load and an MMA at once, a store run alone, a tail after."""
    return c.work(c.then(
        c.overlap(c.piece("loader", "phase.load", hbm={"read": 4e9}, issue={"global": 1e6}),
                  c.piece("math", "phase.mma", tensor=[{"shape": "m64n8k16", "dtype": "bf16.f32", "count": 1e6,
                                                        "warpgroups": 1, "chain": True}], shared={"read": 1e8})),
        c.serial(c.piece("math", "phase.store", hbm={"write": 2e8}), why="why no overlapped form exists within the resources"),
        c.piece("math", "phase.tail", issue={"float": 5e5})))


class Across(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        out = subprocess.run([str(PROGRAM)], capture_output=True, text=True, check=True)
        cls.lines = [json.loads(line) for line in out.stdout.splitlines()]

    def test_the_floors_agree(self):
        rows = H100.rates.priced
        work = floor.load_work(composed())
        got = [x for x in self.lines if "floor" in x]
        self.assertEqual(len(got), 3)
        for x in got:
            made = floor.floor(work, H100.rates, {}, x["clock"], H100)
            cycles, ns, chain_cycles, chain_ns, device_cycles, device_ns, binding, error = x["floor"]
            self.assertEqual(error, 0)
            self.assertEqual((cycles, ns), (made.cycles, made.ns), x)
            self.assertEqual((chain_cycles, chain_ns), (made.chain.cycles, made.chain.ns), x)
            self.assertEqual((device_cycles, device_ns), (made.device.cycles, made.device.ns), x)
            self.assertEqual(rows[binding].label, made.binding.label)

    def test_the_refusals_agree(self):
        errors = next(x["errors"] for x in self.lines if "errors" in x)
        #: no reason (null, blank), serial in an overlap, an overlap of one, a scratch too small, a usage no row prices
        self.assertEqual(errors, [1, 1, 2, 3, 4, 5])
        p = c.piece("a", "x", hbm={"read": 1})
        for fn in (lambda: c.serial(p), lambda: c.serial(p, why="  "), lambda: c.overlap(c.serial(p, why="r"), c.piece("b", "y")),
                   lambda: c.overlap(p)):
            with self.assertRaises(floor.FloorError):
                fn()
        with self.assertRaises(floor.FloorError) as e:
            floor.floor(floor.load_work(c.work(c.piece("a", "x", shared_port=[{"op": "no.such.op", "bytes": 1e6}]))),
                        H100.rates, {}, 1.5, H100)
        self.assertIn("priced by no row", str(e.exception))


if __name__ == "__main__":
    unittest.main()
