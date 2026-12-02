"""THE PROBES' FACTS LIST (docs/specs/floor/floor.md#the-probes): `probes/common/facts.cuh`, the list every architecture's descriptor
must answer (the program refuses to compile where one leaves a fact unanswered), is the facts' schema's every fact, in its
order: an architecture's, a card's, the rates' streams, the costs and the measures. A fact the schema gains is then a fact every
descriptor answers, measured or not measurable with why.

Argument: the probes' common files (`//probes:common`); the facts list is the one named `facts.cuh`."""
import re
import sys
import unittest
from pathlib import Path

from warpline import facts

HEADER = next(Path(p) for p in sys.argv[1:] if Path(p).name == "facts.cuh")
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


if __name__ == "__main__":
    unittest.main()
