"""LAYER 2, THE PROFILER'S SAMPLES GROUPED INTO THE KERNEL'S REGIONS: a source page's rows (`ncu.source_rows`: a row an instruction)
joined to the source lines the kernel's binary carries, and summed by the region the kernel declares each line in. Reads text,
runs nothing (`runner` makes the listing).

THE BREAKDOWN OF A KERNEL'S TIME comes from here: the profiler's per-instruction samples, grouped. Stamps give a timeline, never the
breakdown (docs/guides/run-layer.md).

THE REGION FORM, a JSON file the kernel's author keeps beside the kernel (`--regions FILE`):

    {"format": "warpline-regions/1",
     "regions": {"fold": ["carry_fold.cuh"], "readout": ["carry_read.cuh", "kernel.cu:120-148"], "load": ["kernel.cu:40-88"]}}

A region is a name and the SPANS of source it holds: `FILE` (the whole file) or `FILE:A-B` (its lines A to B, `FILE:A` one line).
`FILE` matches a source path by its trailing path components (`carry_fold.cuh`, `carry/carry_fold.cuh`), the path as the build's
line info names it. A name is a letter, then letters, digits, `_`, `.` or `-`; `other` is reserved. Function names are not a form:
line info names a file and a line, no function; a function is the lines it spans.

AN INSTRUCTION'S LINE is its innermost source line (`readers.source_lines`: an inlined helper's own file, not its caller's), so a
region of a helper's file takes the helper's instructions wherever it is inlined. Each instruction is in exactly ONE region or in
`other` (the lines no region names, and an instruction with no line of its own): a line two regions both name is refused, naming
them, never counted twice.

THE JOIN: the source page's addresses are the profiler's; an instruction's offset in its function is its address less the page's
first (the function's first instruction), the offset the listing (`nvdisasm --print-line-info` of the binary built with
`--generate-line-info`) prints it at. A listing of several functions is read at the one named as the profiled kernel (`ncu.kernel_key`
of its demangled name).

THE FIGURES, a run manifest's `regions` part, a region a key (the declared order, then `other`):

    {"fold": {"samples": 6789, "share": 0.55, "executed": 120000, "wavefronts": 4096, "stalls": {"long_sb": 3000, "math": 2000}}, ...}

`samples` the warp state samples at its instructions (all, issued or not), `share` of all the page's samples, `executed` the warp
instructions executed, `wavefronts` the shared-memory wavefronts taken, `stalls` the samples by reason (a reason with none left
out). A page without the section `SourceCounters` and a binary without line info are refused, never read as one region.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Callable

from .. import manifest as formats
from . import ncu, readers
from .manifest import same_kernel
from .readers import ReaderError

REGIONS_FORMAT = "warpline-regions/1"
OTHER = "other"
_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]*$")
_SPAN = re.compile(r"^(?P<file>[^:\s]+)(?::(?P<a>\d+)(?:-(?P<b>\d+))?)?$")


@dataclass(frozen=True)
class Span:
    """A file, and the lines of it a region holds (`lines` None: the whole file)."""
    file: str
    lines: tuple[int, int] | None = None

    def holds(self, path: str, line: int) -> bool:
        return (path == self.file or path.endswith("/" + self.file)) and (self.lines is None or self.lines[0] <= line <= self.lines[1])

    def __str__(self) -> str:
        return self.file if self.lines is None else f"{self.file}:{self.lines[0]}-{self.lines[1]}"


def load_regions(text: str) -> dict[str, tuple[Span, ...]]:
    """The regions of a `warpline-regions/1` file, by name in the file's order; refused, in words, where it is not one."""
    try:
        doc = json.loads(text)
    except ValueError as e:
        raise ReaderError(f"the regions file is not JSON ({e})") from e
    if not isinstance(doc, dict) or doc.get("format") != REGIONS_FORMAT or not isinstance(doc.get("regions"), dict) or not doc["regions"]:
        raise ReaderError(f"the regions file is {{\"format\": \"{REGIONS_FORMAT}\", \"regions\": {{NAME: [SPAN, ...]}}}}, "
                          f"a span `FILE` or `FILE:A-B`, with at least one region")
    out: dict[str, tuple[Span, ...]] = {}
    for name, spans in doc["regions"].items():
        if not _NAME.match(name) or name == OTHER:
            raise ReaderError(f"region name {name!r}: a letter, then letters, digits, _ . -; `{OTHER}` is reserved for what no region names")
        if not isinstance(spans, list) or not spans or not all(isinstance(s, str) for s in spans):
            raise ReaderError(f"region {name!r}: a list of spans (`FILE` or `FILE:A-B`), at least one")
        parsed = []
        for s in spans:
            m = _SPAN.match(s)
            if not m:
                raise ReaderError(f"region {name!r}: span {s!r} is not `FILE`, `FILE:LINE` or `FILE:A-B`")
            a, b = m["a"], m["b"] or m["a"]
            if a is not None and int(a) > int(b):
                raise ReaderError(f"region {name!r}: span {s!r} runs backward")
            parsed.append(Span(m["file"], None if a is None else (int(a), int(b))))
        out[name] = tuple(parsed)
    return out


def _function(listing: str, kernel: str, demangle: Callable[[list[str]], dict[str, str]]) -> tuple[str, dict[int, tuple[str, int]]]:
    """The listing's function of the profiled kernel and its line table: the one function a listing holds, else the one whose
    demangled name is the kernel's (`ncu.kernel_key`). Refused where the function has no line info."""
    found = readers.source_lines(listing)
    names = list(found)
    if not names:
        raise ReaderError("the listing holds no function (`nvdisasm --print-line-info` of the binary's cubin)")
    if len(names) == 1:
        pick = names[0]
    else:
        known = demangle(names)
        pick_all = [n for n in names if same_kernel(kernel, known[n])]
        if len(pick_all) != 1:
            raise ReaderError(f"the listing holds {len(names)} functions and {len(pick_all)} of them are the profiled kernel "
                              f"{kernel!r}: list the binary's one kernel (`nvdisasm --print-line-info` of its cubin)")
        pick = pick_all[0]
    if not found[pick]:
        raise ReaderError(f"the binary has no line info for {pick}: build it with `--generate-line-info` (nvcc -lineinfo), "
                          f"and list it with `nvdisasm --print-line-info`")
    return pick, found[pick]


def _page(texts: list[str], place: str | None) -> ncu.SourceProfile:
    """The one source page of the kernel `place` among the exports (any page of a lone kernel's when `place` is None)."""
    pages = [ncu.source_rows(t) for t in texts if ncu.kind_of(t) == "source"]
    if not pages:
        raise ReaderError(f"the profile has no source page: profile with the section {ncu.SOURCE_SECTION} (its metrics are the "
                          f"page's columns), and export the source page ({' '.join(ncu.PAGES['source'])})")
    mine = [p for p in pages if place is None or same_kernel(p.kernel, place) or len(pages) == 1]
    if not mine:
        raise ReaderError(f"no source page is of {place!r} (the pages are of {', '.join(sorted({p.kernel for p in pages}))})")
    if len(mine) > 1:
        raise ReaderError(f"{len(mine)} source pages of {mine[0].kernel!r}: a run manifest's regions are one launch's (select one "
                          f"with --launch)")
    return mine[0]


def group(page: ncu.SourceProfile, table: dict[int, tuple[str, int]], regions: dict[str, tuple[Span, ...]]
          ) -> tuple[dict, list[str]]:
    """A source page's rows summed by region (the module's figures), and the lines said. `table` is the function's line table
    (`readers.source_lines`); a row is placed by its offset from the page's first row."""
    if not page.rows:
        raise ReaderError(f"the source page of {page.kernel!r} has no instruction")
    base = page.rows[0].address
    acc = {name: {"samples": 0, "executed": 0, "wavefronts": 0, "stalls": {}} for name in (*regions, OTHER)}
    placed = unplaced = 0
    for row in page.rows:
        where = table.get(row.address - base)
        names = [n for n, spans in regions.items() if where and any(s.holds(*where) for s in spans)]
        if len(names) > 1:
            raise ReaderError(f"the instruction {row.source!r} at {where[0]}:{where[1]} is in {len(names)} regions "
                              f"({', '.join(names)}): a line is in one region")
        if where:
            placed += 1
        else:
            unplaced += 1
        a = acc[names[0] if names else OTHER]
        a["samples"] += row.samples
        a["executed"] += row.executed
        a["wavefronts"] += row.wavefronts
        for reason, n in row.stalls.items():
            a["stalls"][reason] = a["stalls"].get(reason, 0) + n
    if not placed:
        raise ReaderError(f"no instruction of the source page of {page.kernel!r} is at an address of the listing's function "
                          f"({unplaced} instructions): the listing is of another build, or of a function the page is not")
    total = sum(a["samples"] for a in acc.values())
    if not total:
        raise ReaderError(f"the source page of {page.kernel!r} holds no samples (the section {ncu.SOURCE_SECTION} of a run long "
                          f"enough to sample)")
    said = []
    if unplaced:
        said.append(f"note: regions: {unplaced} of {len(page.rows)} instructions have no source line, counted in {OTHER}")
    said += [f"note: region {n} holds no instruction of the profile" for n in regions if not any(
        (acc[n]["samples"], acc[n]["executed"]))]
    figures = {n: {"samples": a["samples"], "share": round(a["samples"] / total, 6), "executed": a["executed"],
                   "wavefronts": a["wavefronts"], "stalls": dict(sorted(a["stalls"].items()))} for n, a in acc.items()}
    return figures, said


def regions_part(texts: list[str], regions_text: str, listing: str, place: str | None,
                 demangle: Callable[[list[str]], dict[str, str]]) -> formats.RunPart:
    """The run manifest's `regions` part (`warpline-run-manifest/1`) from the profile's exports, the regions file's text and the
    binary's line listing, of the kernel `place` (None: the exports' lone kernel)."""
    regions = load_regions(regions_text)
    page = _page(texts, place)
    _, table = _function(listing, page.kernel, demangle)
    figures, said = group(page, table, regions)
    return formats.RunPart(figures={"regions": figures}, said=tuple(said))


def report(figures: dict) -> str:
    """The regions' text, a line each, the most sampled first: share of samples, executed instructions, shared wavefronts, and the
    top reasons."""
    total = sum(r["samples"] for r in figures.values())
    out = [f"{total} samples in {len(figures)} region(s)"]
    for name, r in sorted(figures.items(), key=lambda kv: -kv[1]["samples"]):
        top = ", ".join(f"{k} {100 * v / r['samples']:.0f}%" for k, v in sorted(r["stalls"].items(), key=lambda kv: -kv[1])[:7]) \
            if r["samples"] else ""
        out.append(f"{name:<12} {100 * r['share']:5.1f}% of samples  {r['samples']:>9} samples  {r['executed']:>11} instr  "
                   f"{r['wavefronts']:>9} wavefronts" + (f" | {top}" if top else ""))
    return "\n".join(out) + "\n"
