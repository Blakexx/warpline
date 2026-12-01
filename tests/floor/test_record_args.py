"""The recording's arguments cover every kernel: each kernel `record` records has a work declaration among the arguments
(`<kernel>.work.json`), and `record` refuses a set that misses one before it runs anything."""
import argparse
import sys
import tempfile
import unittest
from pathlib import Path

from tests.floor import record

WORK = sys.argv[1:]
sys.argv = sys.argv[:1]


class RecordArgs(unittest.TestCase):
    def test_every_kernel_has_a_work_declaration(self):
        self.assertEqual(sorted(Path(w).name[: -len(".work.json")] for w in WORK), sorted(record.KERNELS))

    def test_a_missing_declaration_is_refused_first(self):
        a = argparse.Namespace(kernels_bin="x", ncu="x", clock_control="none", work={"stream": Path("x")})
        with tempfile.TemporaryDirectory() as t, self.assertRaises(SystemExit) as e:
            record.record(a, Path(t) / "out", Path(t))
        self.assertIn("serial", str(e.exception))


if __name__ == "__main__":
    unittest.main()
