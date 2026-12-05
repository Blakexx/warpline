"""A SESSION IN THE GRAPH (`warpline_session`, bazel/private/session.bzl): the action's directory holds each variant's run and
run manifest, the variant set naming each variant's record, and the set the recorder merged."""
import json
import sys
import unittest
from pathlib import Path

DIR = Path(sys.argv.pop(1))


class SessionGraph(unittest.TestCase):
    def test_the_session_directory_holds_each_variants_run_and_the_merged_set(self):
        for name in ("plain", "coarse"):
            self.assertTrue((DIR / name / "run.manifest.json").is_file(), name)
        made = json.loads((DIR / "set.manifest.json").read_text())
        self.assertEqual([v["name"] for v in made["variants"]], ["plain", "coarse"])
        self.assertEqual(made["variants"][1]["stamps"], ["coarse/records/coarse.record.json"])
        self.assertTrue((DIR / "set.txt").is_file())


if __name__ == "__main__":
    unittest.main()
