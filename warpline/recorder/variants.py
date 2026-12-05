"""A set of variants the user promises are one kernel.

warpline never switches a stamp: it is handed a MANIFEST naming the variants of one kernel, which one is PLAIN, and
where each one's recordings are (its stamp records, one a rep; its sampling exports, one a launch; or both). The variants run
the same call the same number of times back to back (a session's reps), and every one that keeps the promise is overlaid:

    {"kernel": "...", "variants": [{"name": "...", "plain": true, "stamps": null, "samples": ["a.csv", ...]},
                                   {"name": "...", "plain": false, "stamps": ["r0.json", ...], "samples": [...]}]}

Paths are relative to the manifest. Exactly one variant is plain.

  LAUNCH     a variant's launch length in MICROSECONDS from its samples: each export's live span (the sampled pass's
             first to one past its last nonzero sample) times the sampling interval, the median over its exports.
  PROMISE    a variant's launch over the plain one's is its COST. Beyond the tolerance (default 6%, in either direction: a
             variant faster than the plain one is not the same kernel either) the variant is named and left out of the
             merge. A variant without samples, or a set whose plain variant has none, is UNCHECKED, never reported as
             passing, and is not merged unless asked.
  MERGE      the variants that pass and carry stamps are merged with the existing merge, each stamp tagged by its
             variant (`facts.variants`: run index -> variant name).
  SEGMENTS   the samples of every variant that keeps the promise folded over its own OVERLAPPABLE SEGMENTS (those its
             records stamp, `segment.begin` / `segment.end`, else its whole call), every segment of every launch into one,
             beside the roles' phases from every record; every kernel's segments are checked to line up in time.
"""
from __future__ import annotations

import json
import os
import statistics
from dataclasses import dataclass, field

from . import merge as merge_mod
from . import sampling
from . import segments as segments_mod
from .record import Record, load

COST = 0.06


class SetError(Exception):
    pass


@dataclass
class Variant:
    name: str
    plain: bool
    stamps: list[str]
    samples: list[str]
    exports: list[sampling.Export] = field(default_factory=list)
    records: list[Record] = field(default_factory=list)
    launch_us: float | None = None
    ratio: float | None = None
    status: str = ""             # plain, ok, over, unchecked
    note: str = ""


@dataclass
class SetResult:
    kernel: str
    cost: float
    variants: list[Variant]
    merged: Record | None = None
    merged_names: list[str] = field(default_factory=list)
    merge_report: str = ""
    timeline_note: str = ""
    segment_text: str = ""


def _recorded_variant(path: str) -> str | None:
    """The `variant` a stamp record names itself, or None (also for a record that cannot be read: the variant's own
    load reports that)."""
    try:
        with open(path) as f:
            name = json.load(f).get("variant")
    except (OSError, ValueError, AttributeError):
        return None
    return name if isinstance(name, str) and name.strip() else None


def read_manifest(path: str) -> tuple[str, list[Variant]]:
    try:
        with open(path) as f:
            doc = json.load(f)
    except (OSError, ValueError) as e:
        raise SetError(f"{path}: {e}")
    if not isinstance(doc, dict) or not isinstance(doc.get("variants"), list) or not doc["variants"]:
        raise SetError(f"{path}: a manifest is {{\"kernel\": ..., \"variants\": [{{name, plain, stamps, samples}}, ...]}}")
    base = os.path.dirname(os.path.abspath(path))

    def rel(p):
        return None if p is None else (p if os.path.isabs(p) else os.path.join(base, p))

    out: list[Variant] = []
    for i, v in enumerate(doc["variants"]):
        if isinstance(v, dict) and v.get("name") is None and isinstance(v.get("stamps"), str):
            v = {**v, "name": _recorded_variant(rel(v["stamps"]))}   # a manifest may leave the name to the record
            if v["name"] is None:
                raise SetError(f"{path}: variant {i} has no `name`, and its record `{doc['variants'][i]['stamps']}` "
                               f"names no `variant`")
        if not isinstance(v, dict) or not isinstance(v.get("name"), str):
            raise SetError(f"{path}: variant {i} has no `name`")
        samples = v.get("samples") or []
        if not isinstance(samples, list) or not all(isinstance(x, str) for x in samples):
            raise SetError(f"{path}: variant `{v['name']}`: `samples` is a list of paths")
        stamps = v.get("stamps")
        stamps = [stamps] if isinstance(stamps, str) else (stamps or [])
        if not isinstance(stamps, list) or not all(isinstance(x, str) for x in stamps):
            raise SetError(f"{path}: variant `{v['name']}`: `stamps` is a path, a list of paths (one a rep) or null")
        if not stamps and not samples:
            raise SetError(f"{path}: variant `{v['name']}` has neither stamps nor samples")
        out.append(Variant(v["name"], bool(v.get("plain", False)), [rel(x) for x in stamps], [rel(x) for x in samples]))
    if len({v.name for v in out}) != len(out):
        raise SetError(f"{path}: variant names are not unique")
    n = sum(v.plain for v in out)
    if n != 1:
        raise SetError(f"{path}: exactly one variant is plain; {n} are")
    return str(doc.get("kernel", "")), out


def launch_us(exports: list[sampling.Export]) -> float | None:
    """The launch's length from its samples: each export's live span (its widest pass's) times the interval, the median over
    the exports; None without a live sample."""
    spans = []
    for e in exports:
        widest = max(((s.end - s.start) for s in e.series if s.start is not None and s.end is not None), default=0)
        if widest:
            spans.append(widest * e.interval)
    return statistics.median(spans) if spans else None


def run(manifest: str, cost: float = COST, merge_unchecked: bool = False) -> SetResult:
    kernel, vs = read_manifest(manifest)
    res = SetResult(kernel, cost, vs)
    for v in vs:
        if v.samples:
            v.exports = [sampling.read_export(p) for p in v.samples]
            v.launch_us = launch_us(v.exports)
        v.records = [load(p) for p in v.stamps]
    plain = next(v for v in vs if v.plain)
    plain.status = "plain"
    for v in vs:
        if v.plain:
            continue
        if plain.launch_us is None or v.launch_us is None:
            v.status = "unchecked"
            v.note = "no launch length from samples on both sides: the promise is not checked"
            continue
        v.ratio = v.launch_us / plain.launch_us
        v.status = "ok" if abs(v.ratio - 1) <= cost else "over"
        v.note = (f"launch {v.launch_us:.3f} us against the plain {plain.launch_us:.3f} us: COST {100 * (v.ratio - 1):+.1f}%"
                  + ("" if v.status == "ok" else f", beyond {100 * cost:g}%: not the same kernel, left out of the merge"))
    kept = [v for v in vs if v.plain or v.status == "ok" or (merge_unchecked and v.status == "unchecked")]
    stamped = [v for v in kept if v.records]
    if len(stamped) >= 2:
        try:
            m = merge_mod.merge([(v.stamps[0], v.records[0]) for v in stamped])
        except merge_mod.MergeError as e:
            res.timeline_note = f"the stamped variants' records are not merged ({e}); the overlay below lays them together"
        else:
            res.merged = m.record
            res.merge_report = merge_mod.format_report(m)
            res.merged_names = [stamped[r.index].name for r in m.runs if r.accepted]
            m.record.facts["variants"] = {str(i): stamped[i].name for i in range(len(stamped))}
            res.timeline_note = f"merged timeline: variants {res.merged_names} of {[v.name for v in stamped]}"
    elif len(stamped) == 1:
        res.timeline_note = (f"one stamped variant that passes ({stamped[0].name}, {len(stamped[0].records)} record(s)): "
                             f"its records are the timeline")
    else:
        res.timeline_note = "no variant that passes carries stamps: there is no timeline"
    res.segment_text = _segment_overlay(kept, stamped)
    return res


def _segment_overlay(kept: list[Variant], stamped: list[Variant]) -> str:
    """THE SEGMENT OVERLAY's lines: every kernel that keeps the promise, its samples folded over its own segments (those its
    records stamp, else its whole call), beside the phases of every record, with every kernel's segments checked to line up in
    time; or why there is none."""
    if not any(v.exports for v in kept):
        return "no segment overlay: no variant that keeps the promise has samples"
    records = [r for v in stamped for r in v.records]
    if not records:
        return "no segment overlay: no variant that keeps the promise carries stamps"
    own = {v.name: next((s for s in (segments_mod.segments(r) for r in v.records) if s is not None), segments_mod.whole())
           for v in kept}
    lengths = [(e - b) * v.launch_us for v in kept if v.launch_us for b, e in own[v.name].spans]
    prof = segments_mod.profile([(v.exports, own[v.name]) for v in kept if v.exports])
    shown = next((own[v.name] for v in stamped), segments_mod.whole())
    return "\n".join(segments_mod.table(prof, segments_mod.phases(records), shown, lengths=lengths))


def format_set(r: SetResult) -> str:
    L = [f"variant set of kernel `{r.kernel}`: {len(r.variants)} variants; cost bound {100 * r.cost:g}%", ""]
    for v in r.variants:
        L.append(f"variant `{v.name}`" + (" (PLAIN)" if v.plain else ""))
        if v.launch_us is not None:
            L.append(f"  launch: {v.launch_us:.3f} us from {len(v.exports)} launch(es) of samples")
        L.append(f"  promise: {'the plain variant: the reference' if v.plain else v.status.upper() + ': ' + v.note}")
    L += ["", r.timeline_note]
    if r.merge_report:
        L.append(r.merge_report.rstrip())
    L += ["", r.segment_text]
    return "\n".join(L) + "\n"


def to_dict(r: SetResult) -> dict:
    return {"kernel": r.kernel, "cost": r.cost, "timeline": r.timeline_note, "merged": r.merged_names,
            "variants": [{"name": v.name, "plain": v.plain, "status": v.status, "launch_us": v.launch_us, "ratio": v.ratio,
                          "records": len(v.records), "launches": len(v.exports), "note": v.note} for v in r.variants],
            "segments": r.segment_text}
