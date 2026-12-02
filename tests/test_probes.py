"""THE PROBES' FACTS LIST (docs/specs/floor/floor.md#the-probes): `probes/common/facts.cuh`, the list every architecture's descriptor
must answer (the program refuses to compile where one leaves a fact unanswered), is the facts' schema's every fact, in its
order: an architecture's, a card's, the rates' streams, the costs and the measures. A fact the schema gains is then a fact every
descriptor answers, measured or not measurable with why.

Arguments: the probes' common files (`//probes:common`; the facts list is the one named `facts.cuh`) and sm_90a's descriptor
(`sm90a.cu`)."""
import re
import sys
import unittest
from pathlib import Path

from warpline import facts

HEADER = next(Path(p) for p in sys.argv[1:] if Path(p).name == "facts.cuh")
DESCRIPTOR = next(Path(p) for p in sys.argv[1:] if Path(p).name == "sm90a.cu")
sys.argv = sys.argv[:1]


def listed() -> list[str]:
    """The names `kFacts` holds, in order."""
    body = re.search(r"kFacts\[\] = \{(.*?)\};", HEADER.read_text(), re.S)
    if body is None:
        raise AssertionError(f"{HEADER}: no `kFacts[] = {{...}};`")
    return re.findall(r'"([^"]+)"', re.sub(r"//[^\n]*", "", body.group(1)))


class FactsList(unittest.TestCase):
    def test_the_list_is_the_schemas(self):
        schema = facts.SCHEMA
        self.assertEqual(listed(), [*schema.architecture, *schema.card, *schema.streams, *schema.costs, *schema.measures])

    def test_no_fact_is_listed_twice(self):
        self.assertEqual(len(listed()), len(set(listed())))


class Sm90aTensorRows(unittest.TestCase):
    """The `tensor` answer of the H100's descriptor, the steps a kernel prices: the warpgroup MMA's value step at every N the
    intra fold runs (8 to 64 by 8, A from registers: 24, 40, 48, 56 are its alone) and its integer step, m64n64k32 u8 into s32."""

    def answer(self) -> str:
        return re.search(r'\{"tensor",(.*?)\},\n', DESCRIPTOR.read_text(), re.S).group(1)

    def test_every_value_step_width_is_measured(self):
        self.assertEqual(sorted(int(n) for n in re.findall(r"wgmma_rate\((\d+)\)", self.answer())), [8, 16, 24, 32, 40, 48, 56, 64])

    def test_the_integer_step_is_measured(self):
        self.assertIn("wgmma_u8_rate()", self.answer())


if __name__ == "__main__":
    unittest.main()
