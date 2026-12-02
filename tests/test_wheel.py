"""THE WHEEL (docs/specs/platform/modules.md#the-wheel): warpline ships ONE platform wheel, `py3-none-manylinux_x86_64`, with the
native pricing library (`warpline/_pricing.so`) inside; no pure-Python wheel beside a plugin's (there is no toolchain axis to
split on). Argument: the wheel (`//:wheel`). No GPU."""
import sys
import unittest
import zipfile
from pathlib import Path

WHEEL = Path(sys.argv[1])
sys.argv = sys.argv[:1]


class Wheel(unittest.TestCase):
    def test_it_is_one_platform_wheel(self):
        self.assertEqual(WHEEL.name, "warpline-0.1.0-py3-none-manylinux_x86_64.whl")
        with zipfile.ZipFile(WHEEL) as z:
            tags = z.read("warpline-0.1.0.dist-info/WHEEL").decode()
        self.assertIn("Tag: py3-none-manylinux_x86_64", tags)
        self.assertIn("Root-Is-Purelib: false", tags)

    def test_the_pricing_library_is_inside_an_x86_64_elf(self):
        with zipfile.ZipFile(WHEEL) as z:
            names = z.namelist()
            lib = z.read("warpline/_pricing.so")
        self.assertEqual(names.count("warpline/_pricing.so"), 1)
        self.assertEqual(lib[:4], b"\x7fELF")
        #: e_machine at offset 18: 0x3e, x86-64
        self.assertEqual(int.from_bytes(lib[18:20], "little"), 0x3E)
        self.assertIn("warpline/pricing.py", names)
        self.assertIn("warpline/facts/schema.json", names)


if __name__ == "__main__":
    unittest.main()
