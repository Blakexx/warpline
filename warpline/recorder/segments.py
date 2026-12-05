"""THE SEGMENT OVERLAY (docs/specs/record/sampling.md#the-segment-overlay): a kernel's time-sampled series folded over the
OVERLAPPABLE SEGMENTS it declares, laid beside its roles' stamped phases. A segment is what the kernel marks with the well-known
stamp pair `segment.begin` / `segment.end` on a lane: a window of a windowed kernel. A session runs a list of kernels (builds of
one call), each REPS times back to back, and overlaps them all. Each kernel's segments are its own: those it stamps, or, where
it stamps none, its WHOLE CALL as one segment. Nothing is guessed. Every segment of every kernel is checked to be about the
same length (`TOLERANCE`, in time): segments of unlike lengths do not line up, and the overlay says so.

The task runs the kernel back to back in the profiler's region (`:inspect`'s launches); the profiler keeps each launch's series
as its own result, each sample a total over its interval. A sample is placed at its fraction of its launch's live span (the
pass's first to one past its last nonzero sample); the stamped record gives where each segment falls as a fraction of its
launch as a whole (its earliest `launch.begin` to its latest `launch.end` over every CTA; the first scope that stamps
segments gives them, a sample being the whole device's); the
sample lands at its position within the segment it falls in. Every segment of every launch is folded into one: the sample grid
falls at another offset in each, so the fold is finer than one segment's samples. Each role's phases (`<name>.begin` and
`<name>.end` on a lane) are placed at their position within the segment their begin falls in, the median over the role's lanes
and segments.
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass, field

from . import sampling
from .record import Record, scope_of

#: the well-known stamps that mark an overlappable segment
BEGIN, END = "segment.begin", "segment.end"
#: a segment's bins, by default
BINS = 20
#: how far a segment's length may stray from the median segment's
TOLERANCE = 0.10


@dataclass
class Segments:
    """Where a call's segments fall, as fractions of the call (`[(begin, end)]`, in order), the scope they were read from, and
    whether the kernel declared them (False: none stamped, the whole call is one segment)."""
    spans: list[tuple[float, float]]
    scope: str
    declared: bool = True

    def spread(self) -> float:
        """The largest relative distance of a segment's length from the median segment's."""
        lengths = [e - b for b, e in self.spans]
        mid = statistics.median(lengths)
        return max(abs(x - mid) / mid for x in lengths) if mid > 0 else 0.0


def _edges(rec: Record, scope: str | None = None) -> tuple[int, int] | None:
    """The launch's edges: its earliest `launch.begin` and latest `launch.end` over every lane, or over `scope`'s lanes."""
    times = [(n, t) for lane in rec.lanes if scope is None or scope_of(lane) == scope for _, n, t, _ in rec.lane_stamps(lane)]
    if not times:
        return None
    begin = min((t for n, t in times if n == "launch.begin"), default=min(t for _, t in times))
    end = max((t for n, t in times if n == "launch.end"), default=max(t for _, t in times))
    return (begin, end) if end > begin else None


def whole() -> Segments:
    """A kernel that stamps no segment: its whole call, one segment."""
    return Segments([(0.0, 1.0)], "the whole call", declared=False)


def segments(rec: Record) -> Segments | None:
    """The call's overlappable segments: the first scope whose lanes stamp `segment.begin` and `segment.end`, its lane that
    stamps the most; where none does, the whole call, one segment (None only for a record with no launch to read)."""
    edges = _edges(rec)
    for scope in rec.scopes():
        if edges is None or _edges(rec, scope) is None:
            continue
        best: list[tuple[float, float]] = []
        for lane in (lid for lid in rec.lanes if scope_of(lid) == scope):
            spans, at = [], None
            for _, n, t, _ in rec.lane_stamps(lane):
                if n == BEGIN:
                    at = t
                elif n == END and at is not None:
                    spans.append(((at - edges[0]) / (edges[1] - edges[0]), (t - edges[0]) / (edges[1] - edges[0])))
                    at = None
            if len(spans) > len(best):
                best = spans
        if best:
            return Segments(best, scope)
    scopes = [sc for sc in rec.scopes() if _edges(rec, sc) is not None]
    return Segments([(0.0, 1.0)], scopes[0], declared=False) if scopes else None


def _position(seg: Segments, f: float) -> float | None:
    for b, e in seg.spans:
        if b <= f < e and e > b:
            return (f - b) / (e - b)
    return None


@dataclass
class Profile:
    """Each series' mean at a bin of the segment (None: no sample fell in it), over every segment of every launch."""
    bins: int
    launches: int
    series: dict[str, list[float | None]] = field(default_factory=dict)
    samples: dict[str, int] = field(default_factory=dict)


def profile(exports: list[sampling.Export] | list[tuple[list[sampling.Export], Segments]], seg: Segments | None = None,
            bins: int = BINS) -> Profile:
    """The series of `exports`, a launch each, folded over the segments `seg` places in every launch; or, given
    `[(exports, segments)]` (a kernel's launches and that kernel's own segments, each), every kernel's folded into one."""
    if bins < 2:
        raise sampling.SamplingError("a segment is folded into at least two bins")
    pairs = [(exports, seg)] if seg is not None else exports
    sums: dict[str, list[float]] = {}
    counts: dict[str, list[int]] = {}
    n = 0
    for exps, sg in pairs:
        n += len(exps)
        _fold_into(exps, sg, bins, sums, counts)
    out = Profile(bins, n)
    for name, acc in sums.items():
        out.series[name] = [a / c if c else None for a, c in zip(acc, counts[name])]
        out.samples[name] = sum(counts[name])
    return out


def _fold_into(exports: list[sampling.Export], seg: Segments, bins: int, sums: dict, counts: dict) -> None:
    for e in exports:
        for s in e.series:
            if s.start is None or s.end is None or s.end <= s.start:
                continue
            span = s.end - s.start
            acc, cnt = sums.setdefault(s.name, [0.0] * bins), counts.setdefault(s.name, [0] * bins)
            for k in range(s.start, s.end):
                p = _position(seg, (k - s.start + 0.5) / span)
                if p is None:
                    continue
                b = min(int(p * bins), bins - 1)
                acc[b] += s.values[k]
                cnt[b] += 1


@dataclass
class Phase:
    role: str
    name: str
    begin: float    # its position within its segment, the median over the role's lanes and segments
    end: float
    count: int


def phases(recs: Record | list[Record], seg: Segments | None = None) -> list[Phase]:
    """Each role's stamped phases at their position within the segment their begin falls in (the segment marks and the
    launch's own excepted), the median over the role's lanes and segments in every record (a rep's, a kernel's), in the order
    they begin. Each record's segments are its own (`segments`), or `seg` where given."""
    got: dict[tuple[str, str], list[tuple[float, float]]] = {}
    for rec in (recs if isinstance(recs, list) else [recs]):
        _phases_into(rec, seg or segments(rec) or whole(), got)
    out = [Phase(role, name, statistics.median(b for b, _ in v), statistics.median(e for _, e in v), len(v))
           for (role, name), v in got.items()]
    return sorted(out, key=lambda p: (p.begin, p.role, p.name))


def _phases_into(rec: Record, seg: Segments, got: dict) -> None:
    #: every lane is placed against the launch as a whole (its first CTA's begin to its last CTA's end), never against its own
    #: CTA's lifetime: CTAs that live different lengths share one axis
    edges = _edges(rec)
    if edges is None:
        return
    frac = lambda t: (t - edges[0]) / (edges[1] - edges[0])  # noqa: E731
    for lane_id, lane in rec.lanes.items():
        open_at: dict[str, float] = {}
        for _, n, t, _ in rec.lane_stamps(lane_id):
            if n in (BEGIN, END, "launch.begin", "launch.end"):
                continue
            if n.endswith(".begin"):
                open_at[n[:-6]] = frac(t)
            elif n.endswith(".end") and n[:-4] in open_at:
                b = open_at.pop(n[:-4])
                where = next(((s0, s1) for s0, s1 in seg.spans if s0 <= b < s1), None)
                if where is None or where[1] <= where[0]:
                    continue
                w = where[1] - where[0]
                got.setdefault((lane.role, n[:-4]), []).append(((b - where[0]) / w, min(frac(t) - where[0], w) / w))


def spread(lengths: list[float]) -> float:
    """The largest relative distance of a segment's length from the median segment's."""
    mid = statistics.median(lengths) if lengths else 0.0
    return max(abs(x - mid) / mid for x in lengths) if mid > 0 else 0.0


def table(prof: Profile, found: list[Phase], seg: Segments, series: list[str] | None = None,
          lengths: list[float] | None = None) -> list[str]:
    """The overlay as lines: a row a bin of the segment; each role's phase in it (the one covering most of the bin), and each
    series' mean in it. `lengths` are every kernel's segments' lengths in time, checked to line up (default: `seg`'s own)."""
    names = series if series is not None else [n for n, vs in prof.series.items() if any(v for v in vs if v)]
    roles = sorted({p.role for p in found})
    short = {n: n.removeprefix("smsp__warps_issue_stalled_").removesuffix(".avg") for n in names}
    what = (f"{len(seg.spans)} segment(s) a call (from {seg.scope})" if seg.declared
            else "the whole call one segment (no segment stamps)")
    stray = spread(lengths) if lengths is not None else seg.spread()
    lines = [f"the segment overlay: {what}, folded over {prof.launches} launch(es), {prof.bins} bins (a bin is 1/{prof.bins} "
             f"of a segment)" + ("" if stray <= TOLERANCE else
                                 f"; SEGMENTS DIFFER: a segment's length strays {100 * stray:.0f}% from the median's "
                                 f"(bound {100 * TOLERANCE:g}%), so the overlay averages unlike segments"),
             "  segment   " + "".join(f"{r[:14]:<16}" for r in roles) + "".join(f"{short[n][:12]:>13}" for n in names)]
    for b in range(prof.bins):
        lo, hi = b / prof.bins, (b + 1) / prof.bins
        cells = []
        for r in roles:
            cover = [(min(p.end, hi) - max(p.begin, lo), p.name) for p in found if p.role == r and p.end > lo and p.begin < hi]
            cells.append(max(cover)[1].removeprefix("phase.") if cover else "")
        vals = [prof.series[n][b] for n in names]
        lines.append(f"  {lo:4.2f}-{hi:4.2f} " + "".join(f"{c[:14]:<16}" for c in cells)
                     + "".join(f"{v:>13.3g}" if v is not None else f"{'-':>13}" for v in vals))
    return lines
