"""COMPOSING THE WORK (docs/specs/floor/floor.md#composing-the-work): the helpers (`warpline.compose`) build exactly the
`warpline-work/1` object a hand-written declaration is: floor.md's two examples, the graph's `sample::tile()` (its file and its
work function), and the refusals the schema makes (a serial piece without a reason, an overlap of one role). No GPU."""
import json
import unittest
from pathlib import Path

from warpline import compose as c
from warpline import facts, floor

FLOOR = Path(__file__).parent / "floor"


def ordered(doc: dict) -> dict:
    """A work object with its phases in key order: the order of phases of different roles is the writer's (a role's own order
    is its phases' sequence, which `ordered` keeps by sorting stably on the role alone)."""
    out = dict(doc)
    if "phases" in out:
        out["phases"] = sorted(out["phases"], key=lambda p: p["role"])
    return out


def tile(n):
    """`tests/floor/tile.work.json`'s work, composed: a window's anchor alone, then each pair of phases at once."""
    return c.work(
        c.then(
            c.serial(c.piece("producer", "tick", issue={"control": n}),
                     why="the window's anchor: ten cycles a window, before the load is issued"),
            c.overlap(c.piece("producer", "load", hbm={"read": f"{n} * 8000"}, issue={"global": f"{n} * 16"}),
                      c.piece("consumer", "tick", issue={"control": n})),
            c.overlap(c.piece("producer", "compute", issue={"float": f"{n} * 200"}),
                      c.piece("consumer", "serve", hbm={"read": f"{n} * 2000"}, issue={"float": f"{n} * 400"})),
            c.overlap(c.piece("producer", "drain"), c.piece("consumer", "idle", hbm={"read": f"{n} * 1000"}))),
        kernel="^sample::tile\\(", parameters=[n],
        about="the graph's run manifest of `sample::tile()` (tests/recorder/run_record_gen.py): a producer and a consumer, n "
              "windows of 1,000 cycles; the work is the test's")


class Examples(unittest.TestCase):
    def test_the_tile_file_is_its_helpers(self):
        hand = json.loads((FLOOR / "tile.work.json").read_text())
        self.assertEqual(ordered(tile("n")), ordered(hand))
        self.assertEqual(tile("n")["overlap"], hand["overlap"])
        self.assertEqual(tile("n")["serial"], hand["serial"])

    def test_a_composed_work_prices_as_its_file(self):
        rates = facts.load_rates((FLOOR / "tile.rates.json").read_text())
        built = floor.floor(floor.load_work(tile("n")), rates, {"n": 10}, 1.0)
        filed = floor.floor(floor.load_work((FLOOR / "tile.work.json").read_text()), rates, {"n": 10}, 1.0)
        self.assertEqual((built.ns, built.cycles, built.binding), (filed.ns, filed.cycles, filed.binding))
        self.assertEqual(built.serial, filed.serial)

    def test_the_tile_work_function_is_composed(self):
        import tile_work
        hand = json.loads((FLOOR / "tile.work.json").read_text())
        got = tile_work.work({}, {"n": 10})
        self.assertEqual(ordered(got)["phases"], ordered(floor_numbers(hand, 10))["phases"])
        self.assertEqual(floor.load_work(got).overlap, floor.load_work(floor_numbers(hand, 10)).overlap)

    def test_floor_md_the_work_example(self):
        doc = c.work(
            c.then(c.overlap(c.piece("producer", "phase.load", hbm={"read": "tokens * 4096"},
                                     l2=[{"pattern": "shared", "footprint": 4194304, "bytes": "ctas * 4194304"}]),
                             c.piece("consumer", "phase.mma",
                                     tensor=[{"shape": "m16n8k16", "dtype": "f16.f32", "count": "tokens * 64"}],
                                     shared={"read": "tokens * 16384"},
                                     issue={"integer_address": "tokens * 40", "float": "tokens * 16"})),
                   c.serial(c.piece("consumer", "phase.store", hbm={"write": "tokens * 256"}),
                            why="why no overlapped form exists within the resources")),
            kernel="^my::kernel<", parameters=["tokens", "ctas"], sms="min(ctas, 132)")
        self.assertEqual(doc, {
            "format": "warpline-work/1", "kernel": "^my::kernel<", "parameters": ["tokens", "ctas"], "sms": "min(ctas, 132)",
            "phases": [
                {"role": "producer", "phase": "phase.load", "work": {"hbm": {"read": "tokens * 4096"},
                                                                     "l2": [{"pattern": "shared", "footprint": 4194304,
                                                                             "bytes": "ctas * 4194304"}]}},
                {"role": "consumer", "phase": "phase.mma", "work": {
                    "tensor": [{"shape": "m16n8k16", "dtype": "f16.f32", "count": "tokens * 64"}],
                    "shared": {"read": "tokens * 16384"},
                    "issue": {"integer_address": "tokens * 40", "float": "tokens * 16"}}},
                {"role": "consumer", "phase": "phase.store", "work": {"hbm": {"write": "tokens * 256"}}}],
            "overlap": [["producer/phase.load", "consumer/phase.mma"]],
            "serial": {"consumer/phase.store": "why no overlapped form exists within the resources"}})

    def test_floor_md_the_classes_example(self):
        doc = c.work(
            c.klass("searcher", 1, c.piece("search", "phase.walk", tensor=[
                {"shape": "m64n8k16", "dtype": "bf16.f32", "count": 4096, "warpgroups": 1, "chain": True}]), sms=1),
            c.klass("writer", "writers", c.piece("write", "phase.store", hbm={"write": 65536}), sms=c.REST),
            kernel="^my::kernel<", parameters=["writers"], ctas_per_sm=1)
        self.assertEqual(doc, {
            "format": "warpline-work/1", "kernel": "^my::kernel<", "parameters": ["writers"], "ctas_per_sm": 1,
            "classes": [
                {"name": "searcher", "count": 1, "sms": 1, "phases": [{"role": "search", "phase": "phase.walk", "work": {
                    "tensor": [{"shape": "m64n8k16", "dtype": "bf16.f32", "count": 4096, "warpgroups": 1,
                                "chain": True}]}}]},
                {"name": "writer", "count": "writers", "sms": "rest", "phases": [{"role": "write", "phase": "phase.store",
                                                                                  "work": {"hbm": {"write": 65536}}}]}]})


def floor_numbers(doc: dict, n: int) -> dict:
    """A work file's expressions over `n` evaluated (`n` the one parameter), as a work function computes its numbers."""
    def num(v):
        return eval(v, {}, {"n": n}) if isinstance(v, str) else v
    out = {k: v for k, v in doc.items() if k not in ("parameters", "about")}
    out["phases"] = [{**p, "work": {k: ({a: num(b) for a, b in v.items()} if isinstance(v, dict) else v)
                                    for k, v in p["work"].items()}} for p in doc["phases"]]
    return out


class Refusals(unittest.TestCase):
    """The helpers refuse what the schema refuses, in its words."""

    def refused(self, needle, fn):
        with self.assertRaises(floor.FloorError) as e:
            fn()
        self.assertIn(needle, str(e.exception))

    def test_a_serial_piece_needs_its_reason(self):
        p = c.piece("consumer", "phase.store", hbm={"write": 1})
        self.refused("needs its reason", lambda: c.serial(p))
        self.refused("needs its reason", lambda: c.serial(p, why=" "))
        doc = c.work(c.serial(p, why="r"))
        self.assertEqual(doc["serial"], {"consumer/phase.store": "r"})
        #: the schema's own refusal of the same work, written by hand
        self.refused("needs its reason", lambda: floor.load_work({**doc, "serial": {"consumer/phase.store": " "}}))

    def test_overlaps(self):
        a, b = c.piece("p", "x", hbm={"read": 1}), c.piece("p", "y", hbm={"read": 1})
        self.refused("one role", lambda: c.overlap(a, b))
        self.refused("two or more", lambda: c.overlap(a))
        d = c.piece("q", "z", hbm={"read": 1})
        self.refused("is serial", lambda: c.overlap(c.serial(a, why="r"), d))
        self.refused("twice", lambda: c.overlap(a, a))

    def test_a_work_is_validated_as_a_file_is(self):
        self.refused("declared twice", lambda: c.work(c.then(c.piece("p", "x"), c.piece("p", "x"))))
        self.refused("names zz", lambda: c.work(c.piece("p", "x", hbm={"read": "zz"})))
        self.refused("twice", lambda: c.piece("p", "x", {"hbm": {}}, hbm={}))
        self.refused("not both", lambda: c.work(c.piece("p", "x"), c.klass("k", 1, c.piece("p", "y"))))


if __name__ == "__main__":
    unittest.main()
