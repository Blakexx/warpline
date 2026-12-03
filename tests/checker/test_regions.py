"""The profiler's samples grouped into the kernel's regions (`warpline/checker/regions.py`): the regions file, the join of a source
page to the binary's line info, the sums, every refusal, the `regions` verb and the run manifest's `regions` part. The fixtures are a
small kernel's source page (`source.csv`), its line listing (`kernel.lines`: `nvdisasm --print-line-info`, one function, a helper
inlined into the kernel) and its regions (`regions.json`)."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from warpline import command, manifest
from warpline.checker import cli as checker_cli, regions
from warpline.checker.readers import ReaderError
from warpline.checker.cli import give_regions

FIXTURES = Path(__file__).parent / "fixtures" / "regions"
SOURCE = str(FIXTURES / "source.csv")
LINES = str(FIXTURES / "kernel.lines")
REGIONS = str(FIXTURES / "regions.json")
PLACE = "sample::tile_kernel<0>(Params)"
#: samples: `other` is the setup, the unmarked-by-region tail; `load` the global load; `fold` the helper's two instructions, inlined
#: at kernel.cu:60 and 61 (the helper's own file is the innermost line); `store` kernel.cu:55-70 (the store, and the barrier that
#: carries no mark of its own and keeps the store's line)
EXPECTED = {
    "load": {"samples": 40, "share": round(40 / 126, 6), "executed": 64, "wavefronts": 0, "stalls": {"long_sb": 40}},
    "fold": {"samples": 50, "share": round(50 / 126, 6), "executed": 128, "wavefronts": 128, "stalls": {"long_sb": 5, "math": 45}},
    "store": {"samples": 20, "share": round(20 / 126, 6), "executed": 128, "wavefronts": 64, "stalls": {"barrier": 18, "long_sb": 2}},
    "other": {"samples": 16, "share": round(16 / 126, 6), "executed": 192, "wavefronts": 128, "stalls": {"long_sb": 10, "math": 6}},
}


def texts():
    return [Path(SOURCE).read_text()]


def regions_text(**regions_):
    return json.dumps({"format": regions.REGIONS_FORMAT, "regions": regions_})


def no_demangle(names):
    raise AssertionError("a listing of one function is not demangled")


def call(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = command.main(list(argv), [checker_cli])
        except SystemExit as e:
            code = e.code
    return code, out.getvalue(), err.getvalue()


class Form(unittest.TestCase):
    def test_spans(self):
        got = regions.load_regions(regions_text(a=["f.cu"], b=["g.cu:3-9", "h.cuh:4"]))
        self.assertEqual(list(got), ["a", "b"])
        self.assertEqual(got["b"], (regions.Span("g.cu", (3, 9)), regions.Span("h.cuh", (4, 4))))
        self.assertTrue(regions.Span("k.cu").holds("sample/k.cu", 5))
        self.assertFalse(regions.Span("k.cu").holds("sample/xk.cu", 5))
        self.assertFalse(regions.Span("k.cu", (1, 4)).holds("k.cu", 5))

    def test_refusals(self):
        for text, said in [("nope", "not JSON"), ("{}", "warpline-regions/1"),
                           (regions_text(), "at least one region"),
                           (regions_text(other=["f.cu"]), "reserved"), (regions_text(**{"1x": ["f.cu"]}), "region name"),
                           (regions_text(a=[]), "a list of spans"), (regions_text(a=["f.cu:9-3"]), "backward"),
                           (regions_text(a=["f.cu:x"]), "is not `FILE`")]:
            with self.subTest(text), self.assertRaisesRegex(ReaderError, said):
                regions.load_regions(text)


class Grouping(unittest.TestCase):
    def part(self, regions_json=None, **kw):
        return regions.regions_part(kw.get("texts", texts()), regions_json or Path(REGIONS).read_text(),
                                    kw.get("listing", Path(LINES).read_text()), kw.get("place", PLACE), no_demangle)

    def test_each_instruction_is_in_one_region_or_other(self):
        got = self.part().figures["regions"]
        self.assertEqual(list(got), ["load", "fold", "store", "other"])
        self.assertEqual(got, EXPECTED)
        self.assertEqual(sum(r["samples"] for r in got.values()), 126)
        self.assertAlmostEqual(sum(r["share"] for r in got.values()), 1, places=5)

    def test_lone_page_is_paired_without_a_place(self):
        self.assertEqual(self.part(place=None).figures["regions"], EXPECTED)

    def test_a_region_naming_no_instruction_is_said(self):
        part = self.part(regions_text(ghost=["nowhere.cu"], load=["kernel.cu:40-50"]))
        self.assertEqual(part.figures["regions"]["ghost"]["samples"], 0)
        self.assertIn("note: region ghost holds no instruction of the profile", part.said)

    def test_a_line_in_two_regions_is_refused(self):
        with self.assertRaisesRegex(ReaderError, r"in 2 regions \(a, b\)"):
            self.part(regions_text(a=["kernel.cu:40-50"], b=["kernel.cu"]))

    def test_the_other_kernel_of_a_listing_is_not_read(self):
        two = Path(LINES).read_text() + Path(LINES).read_text().replace("11tile_kernelILi0E", "12other_kernelILi0E")
        names = {"_ZN6sample11tile_kernelILi0EEEv6Params": "void sample::tile_kernel<0>(Params)",
                 "_ZN6sample12other_kernelILi0EEEv6Params": "void sample::other_kernel<0>(Params)"}
        got = regions.regions_part(texts(), Path(REGIONS).read_text(), two, PLACE, lambda ns: {n: names[n] for n in ns})
        self.assertEqual(got.figures["regions"], EXPECTED)
        with self.assertRaisesRegex(ReaderError, "2 functions and 0"):
            regions.regions_part(texts(), Path(REGIONS).read_text(), two, PLACE, lambda ns: {n: "void x()" for n in ns})

    def test_a_binary_without_line_info_is_refused_naming_it(self):
        bare = "\n".join(line for line in Path(LINES).read_text().splitlines() if "//##" not in line)
        with self.assertRaisesRegex(ReaderError, "no line info.*--generate-line-info"):
            self.part(listing=bare)

    def test_a_listing_of_another_build_is_refused(self):
        moved = Path(LINES).read_text().replace("/*0", "/*9").replace("/*1", "/*9")
        with self.assertRaisesRegex(ReaderError, "no instruction of the source page"):
            self.part(listing=moved)

    def test_a_profile_without_the_source_counters_section_is_refused_naming_it(self):
        details = (Path(__file__).parent / "fixtures" / "profile_rules" / "profiler_verdicts" / "fired" / "details.csv").read_text()
        with self.assertRaisesRegex(ReaderError, "SourceCounters"):
            self.part(texts=[details])
        # the page is there but its columns, the section's metrics, are not
        lines = Path(SOURCE).read_text().replace('"Warp Stall Sampling (All Samples)"', '"Other"')
        with self.assertRaisesRegex(ReaderError, "Warp Stall Sampling"):
            self.part(texts=[lines])

    def test_two_launches_need_a_launch(self):
        with self.assertRaisesRegex(ReaderError, "2 source pages"):
            self.part(texts=texts() * 2)


class Commands(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def test_the_verb_prints_the_regions(self):
        code, out, err = call(["regions", "--profile", SOURCE, "--regions", REGIONS, "--lines", LINES, "--place", PLACE])
        self.assertEqual((code, err), (0, ""))
        lines = out.splitlines()
        self.assertEqual(lines[0], "126 samples in 4 region(s)")
        self.assertEqual([ln.split()[0] for ln in lines[1:]], ["fold", "load", "store", "other"])
        self.assertIn("39.7% of samples", lines[1])
        self.assertIn("math 90%, long_sb 10%", lines[1])

    def test_the_verb_refuses_naming_the_missing_line_info(self):
        bare = Path(self.dir.name) / "bare.lines"
        bare.write_text("\n".join(ln for ln in Path(LINES).read_text().splitlines() if "//##" not in ln))
        code, out, err = call(["regions", "--profile", SOURCE, "--regions", REGIONS, "--lines", str(bare)])
        self.assertEqual(code, 2)
        self.assertIn("--generate-line-info", err)

    def test_the_run_manifest_holds_the_section(self):
        out = Path(self.dir.name) / "run.json"
        code, _, err = call(["run-manifest", "--profile", SOURCE, "--place", PLACE, "--regions", REGIONS, "--lines", LINES,
                             "-o", str(out)])
        self.assertEqual((code, err), (0, ""))
        loaded = manifest.loads(out.read_text())
        self.assertEqual(loaded.places[0].figures["regions"], EXPECTED)
        self.assertEqual(manifest.fields(loaded.places[0])["regions/fold/stalls/math"], 45)
        again = Path(self.dir.name) / "again.json"
        call(["run-manifest", "--profile", SOURCE, "--place", PLACE, "--regions", REGIONS, "--lines", LINES, "-o", str(again)])
        self.assertEqual(out.read_text(), again.read_text())          # the same inputs, the same bytes
        self.assertIn("regions/store/samples = 20", call(["run-manifest", "--profile", SOURCE, "--place", PLACE, "--regions",
                                                          REGIONS, "--lines", LINES, "--text"])[1])

    def test_a_section_that_is_not_numbers_is_refused_on_reading(self):
        doc = json.loads(manifest.dumps(give_run()))
        doc["places"][0]["figures"]["regions"]["fold"]["samples"] = "many"
        with self.assertRaisesRegex(manifest.ManifestError, "regions/fold/samples must be a number"):
            manifest.loads(json.dumps(doc))

    def test_regions_and_lines_go_together_and_with_a_profile(self):
        for argv, said in [(["--profile", SOURCE, "--regions", REGIONS], "given together"),
                           (["--profile", SOURCE, "--lines", LINES], "given together"),
                           ]:
            with self.subTest(argv):
                code, _, err = call(["run-manifest", "--place", PLACE, *argv])
                self.assertEqual(code, 2)
                self.assertIn(said, err)


def give_run():
    return manifest.run_manifest(PLACE, [give_regions([SOURCE], REGIONS, LINES, PLACE)])


if __name__ == "__main__":
    unittest.main()
