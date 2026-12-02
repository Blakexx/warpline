"""COMPOSING THE WORK (docs/specs/floor/floor.md#composing-the-work): each floor kernel's work declaration
(`tests/floor/<name>.work.json`) is exactly what the helpers (`warpline.compose`) build from the same pieces: `stream`, `shared`,
`mma` (one phase each) and `serial` (a load, then a math phase that runs alone, with its reason). No GPU.

Arguments: each kernel's work declaration."""
import json
import sys
import unittest
from pathlib import Path

from warpline.compose import piece, serial, then, work

WORKS = {Path(p).name.split(".")[0]: json.loads(Path(p).read_text()) for p in sys.argv[1:]}
sys.argv = sys.argv[:1]


def load_issue(per):
    return {"global": f"{per} * 8", "integer_address": f"{per} * 20", "select_compare": f"{per} * 2", "control": per}


def built(name):
    """The kernel's work, composed, its `kernel`, `about` and `parameters` the declaration's own."""
    hand = WORKS[name]
    head = {k: hand[k] for k in ("kernel", "about", "parameters")}
    if name == "stream":
        return work(piece("reader", "phase.read", hbm={"read": "ctas * 8388608"}, issue=load_issue("ctas * 16 * 128")), **head)
    if name == "shared":
        return work(piece("reader", "phase.read", shared={"read": "ctas * 512 * 6 * 16 * 1024 * 16"},
                          issue={"shared_load": "ctas * 16 * 1024 * 16 * 6", "integer_address": "ctas * 16 * 1024 * 16 * 13",
                                 "select_compare": "ctas * 16 * 1024 * 16", "control": "ctas * 16 * 1024 * 16"}), **head)
    if name == "mma":
        return work(piece("math", "phase.mma",
                          tensor=[{"shape": "m16n8k16", "dtype": "f16.f32", "count": "ctas * 16 * 16 * 1024 * 16"}],
                          issue={"other": "ctas * 16 * 1024 * 16", "integer_address": "ctas * 16 * 1024 * 16 * 2",
                                 "select_compare": "ctas * 16 * 1024 * 16", "control": "ctas * 16 * 1024 * 16"}), **head)
    return work(then(
        piece("worker", "phase.load", hbm={"read": "ctas * 8388608"}, issue={
            "global": "ctas * 16 * 128 * 8", "integer_address": "ctas * 16 * 128 * 20",
            "select_compare": "ctas * 16 * 128 * 2", "control": "ctas * 16 * 128"}),
        serial(piece("worker", "phase.math", issue={
            "float": "ctas * 16 * 128 * 48 * 16", "integer_address": "ctas * 16 * 2 * 48 * 16",
            "select_compare": "ctas * 16 * 48 * 16", "control": "ctas * 16 * 48 * 16"}),
            why=hand["serial"]["worker/phase.math"])), **head)


class Kernels(unittest.TestCase):
    def test_each_declaration_is_its_helpers(self):
        self.assertEqual(sorted(WORKS), ["mma", "serial", "shared", "stream"])
        for name, hand in WORKS.items():
            with self.subTest(name):
                self.assertEqual(built(name), hand)


if __name__ == "__main__":
    unittest.main()
