"""A profiler's time-sampled counters, read (docs/specs/record/sampling.md): a file is one launch's export of its sampled series,
one value a sample. Each sampled series was collected in its own PASS of the kernel, so each has its own start: the first nonzero
sample of its pass (the series that share a sample count were collected together; a sparse series' own first nonzero sample is
not its kernel's start), to within a sample; its end one past the pass's last nonzero sample. Nsight Compute's names are read as
one (`sampled_name`). What the series are folded over is the kernel's own segments (`segments`), never a period guessed from
them.
"""
from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass, field

PREFIX = "pmsampling:"
INTERVAL = "profiler__pmsampler_interval_time"
#: Nsight Compute 2026's names of the time-sampled series: the warp states' (`warpsampling:smsp__pcsamp_warps_issue_stalled_<r>`)
#: and the units' throughputs (`<UNIT>.TriageCompute.<metric>`), read as the earlier `pmsampling:` names
_WARP_STATE = re.compile(r"^warpsampling:smsp__pcsamp_warps_issue_stalled_(\w+)$")
_TRIAGE = re.compile(r"^[A-Z][A-Z0-9_]*\.TriageCompute\.(.+)$")


def sampled_name(name: str) -> str | None:
    """A raw page's column as the sampled series it is, under the name the readers use (`smsp__warps_issue_stalled_<reason>.avg`
    for a warp state, the metric for a unit's throughput), or None where the column is no sampled series: Nsight Compute's
    `pmsampling:<metric>` before 2026, its `warpsampling:` warp states and `<UNIT>.TriageCompute.` throughputs from 2026."""
    if name.startswith(PREFIX):
        return name[len(PREFIX):]
    if m := _WARP_STATE.match(name):
        return f"smsp__warps_issue_stalled_{m.group(1)}.avg" if not m.group(1).endswith("_not_issued") else None
    if m := _TRIAGE.match(name):
        return m.group(1)
    return None



class SamplingError(Exception):
    pass




# ------------------------------------------------------------------------------------------------------- reading

@dataclass
class Series:
    name: str            # the readers' name (`sampled_name`: without the `pmsampling:` prefix)
    unit: str
    aggregate: str
    values: list[float]
    group: int           # the pass: series with one sample count were collected together
    start: int | None = None   # the pass's first nonzero sample; None: the series is all zero
    end: int | None = None     # one past the pass's last nonzero sample

    @property
    def short(self) -> str:
        s = self.name
        for p in ("smsp__warps_issue_stalled_", "smsp__"):
            if s.startswith(p):
                s = s[len(p):]
                break
        return s[:-4] if s.endswith(".avg") else s


@dataclass
class Export:
    path: str
    intervals: list[float]      # microseconds, one a pass as the export lists them
    series: list[Series]

    @property
    def interval(self) -> float:
        return sum(self.intervals) / len(self.intervals)


_VALUE = re.compile(r"^\s*([^()]*?)\s*\((.*)\)\s*$", re.S)


def _parse(cell: str) -> tuple[str, list[float]] | None:
    m = _VALUE.match(cell)
    if not m:
        return None
    try:
        return m.group(1), [float(x) for x in m.group(2).split(";")]
    except ValueError:
        return None


#: the series of the SMs' own work, which mark where a pass's launch runs (`read_export`)
SM_SIDE = ("sm__", "smsp__")


def read_export(path: str) -> Export:
    csv.field_size_limit(1 << 30)
    try:
        with open(path, newline="") as f:
            rows = list(csv.reader(f))
    except OSError as e:
        raise SamplingError(f"{path}: {e}")
    if len(rows) < 3 or not (len(rows[0]) == len(rows[1]) == len(rows[2])):
        raise SamplingError(f"{path}: not an export of three rows (names, units, values) of equal width")
    intervals, raw = None, []
    for name, unit, cell in zip(*rows[:3]):
        if name == INTERVAL:
            p = _parse(cell)
            if p is None:
                raise SamplingError(f"{path}: `{INTERVAL}` is not `<aggregate> (<v>; ...)`")
            intervals = p[1]
        elif (sampled := sampled_name(name)) is not None:
            p = _parse(cell)
            if p is None or not p[1]:
                raise SamplingError(f"{path}: `{name}` is not `<aggregate> (<v0>; <v1>; ...)`")
            raw.append((sampled, unit, p[0], p[1]))
    if not raw:
        raise SamplingError(f"{path}: no sampled metric (a name starting `{PREFIX}`, or Nsight Compute 2026's `warpsampling:` "
                            "and `<UNIT>.TriageCompute.`)")
    if not intervals:
        raise SamplingError(f"{path}: no `{INTERVAL}`: the sampling interval is not known")
    groups: dict[int, int] = {}
    series = [Series(n, u, a, v, groups.setdefault(len(v), len(groups))) for n, u, a, v in raw]
    for g in set(s.group for s in series):
        members = [s for s in series if s.group == g]
        #: the pass's live span is where its SMs work: the profiler restores memory before each replayed pass, so the memory
        #: side's counters (L2, DRAM) read traffic before the kernel starts; a pass with no SM-side series falls back to all
        marks = [s for s in members if s.name.startswith(SM_SIDE)] or members
        firsts = [next(i for i, x in enumerate(s.values) if x != 0) for s in marks if any(s.values)]
        lasts = [max(i for i, x in enumerate(s.values) if x != 0) for s in marks if any(s.values)]
        for s in members:
            if firsts and any(s.values):
                s.start, s.end = min(firsts), max(lasts) + 1
    return Export(path, intervals, series)
