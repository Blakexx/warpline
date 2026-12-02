"""RECORD A CARD'S FACTS (docs/specs/facts/hardware-facts.md#a-card, docs/specs/floor/floor.md#the-probes): its architecture's probe program run on the card,
its table written into the card's facts file (`warpline/facts/cards/<device>.json`) as the card's `rates`, the card facts the
probe measured (`sm_count`, `l2_bytes`: a runtime attribute each) as the card's own, each `measured_by` the probe at its
commit, and the architecture facts it measured held to its architecture's file (a card that differs is refused). The card's
file names the card and its architecture before its first recording (docs/specs/facts/hardware-facts.md#a-card); a card with no file is refused.
A recording states per row and per cost whether it is VALID (`"valid"`: its exact check held and its sweep reached its
plateau, docs/specs/floor/floor.md#the-probes); an invalid one is refused, named with the reason it gave (`invalid`): the hardware's
peak may be above it, so a kernel could beat a floor priced at it.

THE MEASURES (`hbm.scatter`, `l2.atomic`: facts no floor prices yet) are the card's `measures`, each its key, its SMs and its rate
(`KEEP`); the DRAM bytes a scattered read moved, which no probe program reads of itself, are the profiler's: `--ncu NCU` runs
the probe again under `ncu` with `WARPLINE_PROBE_COUNTERS=1` (`dram_per_read`, `with_counters`) and writes each
`hbm.scatter` measure's `dram_bytes_per_read` into the recording, from which `merged` takes it whatever lock it was run at.

THE CARD RECORDS FACTS ONLY (docs/specs/facts/hardware-facts.md#a-card): a row is its stream and key, its SMs and its rate, or its points, each
just `{"clock_ghz", "rate"}`; a cost its name, key and cycles; one provenance line (the table's `source`, and its `about`:
the probe's file and commit, the locks). How a fact was measured (its runs, its sweep and plateau, the count in flight, the
lock asked, the probe's words and its check) stays in the recordings (`rates.json`).

THE CLOCK'S POINTS (`merged`): the card's probe is recorded at several locked SM clocks (the H100's: 8, 900 to 1980 MHz,
`//probes/record:h100`), and a clock-dependent fact is a LIST OF POINTS (docs/specs/facts/hardware-facts.md#the-rates): each row of the card
holds one point a recording, its count that did the most work in time at its lock (`_in_time`): the SM clock that
count's launch actually ran at (`clock_ghz`: a card under load may throttle below its lock) and its rate there in the
stream's native unit; a fact that does not move with the clock (every point's rate equal) is its value, a `rate`. The
card's costs and facts are the highest lock's recording's. The floor reads no lock: the clock a point ran at is the one it
prices by (`locked_mhz` stays in the recording).

    bazel build //probes/record:h100 --define=probe_commit=$(git rev-parse HEAD)   # the H100 at 8 locked clocks
    bazel run //probes/record:card -- --from .bazel/bin/probes/record/h100_*       # their points into the checkout's card
    bazel run //probes/record:card -- --probe-bin probes/sm90a.bin   # on a machine with the card: one clock, at once

`--out DIR` runs the probe alone into `DIR/rates.json` (what the device action runs: the clock level its action locked,
`FSLA_GPU_CLOCK_MHZ`, written as the table's `locked_mhz`); `--from DIR...` writes recordings' tables into the checkout's
card, their probe commit held to the checkout's (`probe_commit`)."""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from warpline import facts


#: THE PROBE'S OWN FILES: what measures (the primitives, the descriptors and their build), not this writer
PROBE_FILES = ("probes/common", "probes/sm90a.cu", "probes/sm80.cu", "probes/BUILD.bazel")


def probe_commit(checkout: Path) -> str:
    """The probe's commit: the checkout's HEAD, `-dirty` where the probe's own files (`PROBE_FILES`) differ from it."""
    head = subprocess.run(["git", "-C", str(checkout), "rev-parse", "HEAD"], check=True, capture_output=True, text=True)
    dirty = subprocess.run(["git", "-C", str(checkout), "status", "--porcelain", "--", *PROBE_FILES], check=True,
                           capture_output=True, text=True)
    return head.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")


def invalid(table: dict) -> list[str]:
    """The rows and costs a recording does not state valid (`"valid": true`), each named with its key and the reason the
    recording gave (a failed check, a sweep of the work in flight that reached no plateau, or none stated)."""
    out = []
    for kind in ("rows", "costs", "measures"):
        for r in table.get(kind) or []:
            if r.get("valid") is True:
                continue
            key = " ".join(str(r[k]) for k in ("footprint", "shape", "dtype", "op", "rows", "read_bytes", "grain", "lanes", "counters",
                                               "sms") if k in r and (kind == "measures" or k != "sms"))
            out.append(f"{r.get('stream', r.get('cost', r.get('measure')))}{' ' + key if key else ''} ({r.get('invalid') or 'the recording does not say it is valid'})")
    return out


#: what a card's row or cost keeps of a recording's: what it prices and its key; the rate or cycles are added
KEEP = ("stream", "cost", "measure", "footprint", "shape", "dtype", "op", "rows", "sms", "read_bytes", "grain", "lanes", "counters",
        "dram_bytes_per_read")


#: THE SITUATION a recording's row states past the clock (the schema's `situations`: a tensor row's warpgroups issuing at
#: once and whether its steps form a chain): a probe writes a row a situation, the card a row its points in each
SITUATION = tuple(facts.SCHEMA.situations)


def _facts(r: dict) -> dict:
    """A recording's row or cost as the card states it: its key, its SMs and its rate (its cycles), no more."""
    out = {k: v for k, v in r.items() if k in KEEP}
    out.update({k: r[k] for k in ("rate", "cycles") if k in r})
    return out


def _measure_key(m: dict) -> tuple:
    return tuple(m.get(k) for k in ("measure", "read_bytes", "grain", "op", "lanes", "counters", "sms"))


def _ident(r: dict) -> tuple:
    return (r.get("stream"), r.get("footprint"), r.get("shape"), r.get("dtype"), r.get("sms"))


def _where(r: dict) -> dict:
    """A recording's row's situation past the clock (`SITUATION`): the keys it states."""
    return {k: r[k] for k in SITUATION if k in r}


def _in_time(r: dict) -> dict:
    """A recording's row's count that did the most work IN TIME at its lock: an SM's own stream's rate a cycle x the clock
    its launch ran at, a device's rate (a nanosecond's). An SM's cycle counter undercounts while its warps idle, so a count
    that keeps too little in flight reads a clock below the lock the others ran at and a rate a cycle above theirs (the
    H100's mma.sync with 2 accumulators: 0.84 a cycle at 0.56 x the lock, the slowest in time); its point would sit at a
    clock no kernel at that lock runs at."""
    if "sweep" not in r and "in_flight" not in r:
        #: a row the probe measured in the SM's own cycles alone (a chain's step), timed at no clock: its rate holds at every
        #: clock
        return {"rate": r["rate"]}
    stream = "issue" if r["stream"].startswith("issue.") else r["stream"]
    own = facts.SCHEMA.streams[stream].scope == "sm"
    counts = [p for p in r.get("sweep", []) if "clock_ghz" in p] or [_taken(r)]
    return max(counts, key=lambda p: p["rate"] * (p["clock_ghz"] if own else 1.0))


def _taken(r: dict) -> dict:
    """A row's taken count's point of its sweep: the SM clock its launch ran at and its rate a cycle an SM there."""
    found = [p for p in r.get("sweep", []) if p.get("in_flight") == r.get("in_flight") and "clock_ghz" in p]
    if not found:
        raise SystemExit(f"record_card: {_ident(r)}: the row carries no clock its taken count ran at (a probe before "
                         f"warpline-rates/2's sweeps): record it again")
    return found[0]


def _rows(points: dict[tuple, list[dict]], first: dict[tuple, dict]) -> list[dict]:
    """The card's rows of their points (a row's every situation's): a row of one point of no clock and no situation is that
    `rate`; else its `points`, each its situation, its clock where it has one, and its rate."""
    rows = []
    for ident, given in points.items():
        row = {k: v for k, v in _facts(first[ident]).items() if k not in ("rate", *SITUATION)}
        if len(given) == 1 and set(given[0]) == {"rate"}:
            row["rate"] = given[0]["rate"]
        else:
            row["points"] = given
        rows.append(row)
    return rows


#: THE TOLERANCE of the probe's clock against the card's own: a launch's clock (a CTA's `clock64()` over its `globaltimer`)
#: within this fraction of the SM clock NVML reported during it agrees (docs/specs/probes/clocks.md#light-load)
CLOCK_TOLERANCE = 0.05


def clock_evidence(tables: list[dict]) -> list[dict]:
    """THE CARD'S OWN SM CLOCK BESIDE THE PROBE'S (docs/specs/probes/clocks.md#light-load): each recording's every sweep count that
    carries both clocks (`clock_ghz`, the probe's, and `nvml_sm_ghz`, NVML's sampled while its launches ran), the row, its
    situation and lock, the two clocks, their ratio and whether they `agree` within `CLOCK_TOLERANCE`; `taken` marks the count
    a row's point reads (`_in_time`). A count the cycle counter undercounted (`counter_ghz`: the probe settled its clock to the
    card's, `settle_clock`) agrees, the counter's own reading beside it. A recording of a probe before this reading has none."""
    out = []
    for t in sorted(tables, key=lambda t: t.get("locked_mhz") or 0):
        for r in t.get("rows", []):
            counts = [p for p in r.get("sweep", []) if "clock_ghz" in p and "nvml_sm_ghz" in p]
            if not counts:
                continue
            taken = _in_time(r) if "sweep" in r else {}
            for p in counts:
                ratio = p["clock_ghz"] / p["nvml_sm_ghz"]
                out.append({"locked_mhz": t.get("locked_mhz"), "stream": r["stream"],
                            **{k: r[k] for k in ("footprint", "shape", "dtype") if k in r}, **_where(r),
                            "in_flight": p.get("in_flight"), "probe_ghz": p["clock_ghz"], "nvml_ghz": p["nvml_sm_ghz"],
                            **({"counter_ghz": p["counter_ghz"]} if "counter_ghz" in p else {}),
                            "ratio": round(ratio, 4), "agree": abs(ratio - 1) <= CLOCK_TOLERANCE,
                            "taken": p is taken or p == taken})
    return out


def clock_disagreements(evidence: list[dict]) -> list[str]:
    """The counts a POINT IS TAKEN FROM whose probe clock disagrees with the card's own: each is a point at a clock the card
    did not run at, so the probe's clock measurement is fixed (docs/specs/probes/clocks.md#light-load) before the points are
    kept."""
    return [f"{e['stream']} {e.get('shape', '')} {e.get('dtype', '')} at {e['locked_mhz']} MHz, {e.get('in_flight')} in flight: the "
            f"probe read {e['probe_ghz']} GHz, the card reported {e['nvml_ghz']} GHz".replace("  ", " ")
            for e in evidence if e["taken"] and not e["agree"]]


def recording_cited(recorded: list[Path]) -> str | None:
    """THE RECORDING A CARD IS BUILT FROM, as the results store holds it: where `recorded` (`--from`'s directories) are the parts of
    a stored sample (`<records>/<workspace>/<package>/<target>/<run>/h100_*`, its file `<run>.json` beside the folder), its label
    and run and the path a citation of the data takes (`data:records/...`); None where they are a loose directory (a recording
    not stored, which a card must not claim to be one)."""
    folders = {r.resolve().parent for r in recorded}
    if len(folders) != 1:
        return None
    folder = folders.pop()
    sample = folder.parent / f"{folder.name}.json"
    if not sample.is_file():
        return None
    doc = json.loads(sample.read_text())
    if doc.get("run") != folder.name or "label" not in doc:
        return None
    parts = folder.parts
    if "records" not in parts:
        return None
    root = len(parts) - 1 - parts[::-1].index("records")
    return f"{doc['label']} sample {doc['run']} ({'data:' + '/'.join(parts[root:])})"


def merged(tables: list[dict], recording: str | None = None) -> dict:
    """THE CLOCK'S POINTS: recordings at several locked SM clocks as one table of facts (`KEEP`), each row the list of its
    points, one a recording and a situation (`SITUATION`: a probe writes a row a situation, the card one row a stream and
    key): the SM clock its taken launch ran at and its rate there (its native unit), and its situation, nothing else; a
    situation whose points' rates are all equal is one rate of no clock, and a row of one such and no situation that `rate`.
    The costs, facts and source are the highest lock's recording's; a row another recording lacks is refused (they are one
    probe's), and so is one recording given twice. One recording is its rates, each row a situation's best rate (no clock
    to say)."""
    tables = sorted(tables, key=lambda t: t.get("locked_mhz") or 0)
    locks = [t.get("locked_mhz") for t in tables]
    home = tables[-1]
    base = {k: v for k, v in home.items() if k not in ("locked_mhz", "rows", "costs", "measures")}
    costs = [_facts(c) for c in home.get("costs", [])]
    if costs:
        base["costs"] = costs
    measures = [_facts(m) for m in home.get("measures", [])]
    #: the DRAM bytes a read moved (`with_counters`) are one recording's, at whatever lock the profiler ran: kept from any
    for m in measures:
        for t in tables:
            for o in t.get("measures", []):
                if "dram_bytes_per_read" in o and _measure_key(o) == _measure_key(m):
                    m["dram_bytes_per_read"] = o["dram_bytes_per_read"]
    if measures:
        base["measures"] = measures
    points: dict[tuple, list[dict]] = {}
    first: dict[tuple, dict] = {}
    if len(tables) == 1:
        for r in home.get("rows", []):
            first.setdefault(_ident(r), r)
            points.setdefault(_ident(r), []).append({**_where(r), "rate": r["rate"]})
        return {**base, "rows": _rows(points, first)}
    if None in locks or len(set(locks)) != len(locks):
        raise SystemExit(f"record_card: the recordings' locks are {locks}: each a recording at its own locked clock "
                         f"(`locked_mhz`, the device action's)")
    others = [{(_ident(r), tuple(sorted(_where(r).items()))): r for r in t.get("rows", [])} for t in tables]
    for r in home.get("rows", []):
        where = _where(r)
        clocked = []
        for t, by in zip(tables, others):
            o = by.get((_ident(r), tuple(sorted(where.items()))))
            if o is None:
                raise SystemExit(f"record_card: the recording at {t['locked_mhz']} MHz holds no row {_ident(r)}"
                                 f"{' at ' + str(where) if where else ''}: the recordings are one probe's")
            best = _in_time(o)
            clocked.append({**where, **({"clock_ghz": best["clock_ghz"]} if "clock_ghz" in best else {}), "rate": best["rate"]})
        if len({p["rate"] for p in clocked}) == 1:
            clocked = [{**where, "rate": clocked[0]["rate"]}]
        elif any("clock_ghz" not in p for p in clocked):
            raise SystemExit(f"record_card: {_ident(r)}{' at ' + str(where) if where else ''} was timed at no clock and its "
                             f"rates differ between the locks: a rate that moves with the clock needs the clock it ran at")
        clocked.sort(key=lambda p: p.get("clock_ghz", 0.0))
        first.setdefault(_ident(r), r)
        points.setdefault(_ident(r), []).extend(clocked)
    base["rows"] = _rows(points, first)
    base["about"] = (f"{home.get('about', '').split(':')[0]} at {home.get('source', {}).get('probe', '?')[:12]}, recorded at {len(tables)} locked SM "
                     f"clocks ({', '.join(map(str, locks))} MHz): a row a list of points (each its situation: the SM clock "
                     f"its launch ran at, where it moves with it, and the stream's situation keys; and its rate there), "
                     f"the costs the {home['locked_mhz']} MHz recording's"
                     + (f"; built from the recording {recording}" if recording else ""))
    return base


#: THE PROBES BEFORE SITUATIONS: a recording of the probe at one of these commits states no situation and holds the
#: `wgmma.step` costs the schema no longer has; `legacy` reads it as that probe ran it (the H100's card's recordings)
LEGACY = ("e6b937de205e3233ef308d5bf09a601fd99c4a71",)
#: the situations of a legacy recording's tensor rows, as its probe ran them: `mma_rate`, 16 warps a CTA (4 warpgroups'
#: warps) each of independent accumulators; `wgmma_rate`, 4 warpgroups a CTA each alternating 2 accumulators
_LEGACY_TENSOR = {("m16n8k16", "f16.f32"): {"warpgroups": 4, "chain": False},
                  ("m64n64k16", "bf16.f32"): {"warpgroups": 4, "chain": False}}


def legacy(table: dict) -> dict:
    """A recording of a probe before situations (`LEGACY`) as that probe ran it: its `tensor` rows in their situation
    (`_LEGACY_TENSOR`), and each `wgmma.step` cost (one warpgroup an SM, its steps a chain into one accumulator, a group of 8
    less a group of 4, over 4, in the SM's own cycles) as a `tensor` row of `warpgroups` 1 and `chain` true, its rate a
    step's 4 warp instructions over its cycles, timed at no clock; each row and cost VALID as that probe said it (it wrote
    no `valid`: its check exact and, swept, its `plateau`); the rest as it is. A recording of another probe is refused."""
    if table.get("source", {}).get("probe") not in LEGACY:
        raise SystemExit(f"record_card: --legacy reads recordings of the probe at {', '.join(LEGACY)}, not at "
                         f"{table.get('source', {}).get('probe')}")
    out = dict(table)

    def said(r: dict) -> dict:
        ok = str(r.get("check", "")).startswith("exact") and r.get("plateau", True) is True
        return {**r, "valid": ok, **({} if ok else {"invalid": "its check is not exact, or its sweep reached no plateau"})}

    table = {**table, "rows": [said(r) for r in table.get("rows", [])], "costs": [said(c) for c in table.get("costs", [])]}
    rows = []
    for r in table.get("rows", []):
        if r.get("stream") == "tensor":
            r = {**r, **_LEGACY_TENSOR[(r["shape"], r["dtype"])]}
        rows.append(r)
    costs = []
    for c in table.get("costs", []):
        if c.get("cost") != "wgmma.step":
            costs.append(c)
            continue
        rows.append({"stream": "tensor", "shape": c["shape"], "dtype": c["dtype"], "warpgroups": 1, "chain": True,
                     "valid": c.get("valid"), **({"invalid": c["invalid"]} if "invalid" in c else {}),
                     "rate": 4 / c["cycles"], "sms": table["sms"], "runs": [4 / x for x in c.get("runs", [])],
                     "probe": f"{c.get('probe', '')} (its wgmma.step cost, {c['cycles']} cycles: 4 warp instructions over them)",
                     "check": c.get("check", "")})
    out["rows"], out["costs"] = rows, costs
    return out


#: THE PROFILER'S COUNTER of the scattered reads (`probes/common/scatter.cuh`): the DRAM bytes a launch read
DRAM_METRIC = "dram__bytes_read.sum"


def dram_per_read(output: str) -> dict[tuple[int, int], float]:
    """The DRAM bytes a scattered read moved, by (read bytes, grain), from the output of `ncu` around the probe run with
    `WARPLINE_PROBE_COUNTERS=1`: the probe's `scatter-launch I read_bytes R grain G reads N` lines (one launch a pair, in
    order) and ncu's CSV (`--csv --print-units base --metrics dram__bytes_read.sum`), one `scatter_read` launch's DRAM bytes
    each, in the same order: a launch's bytes over its reads. Refused where the launches and the counters are not as many."""
    launches = []
    for line in output.splitlines():
        w = line.split()
        if w[:1] == ["scatter-launch"] and len(w) == 8:
            launches.append((int(w[3]), int(w[5]), int(w[7])))
    header, counters = None, []
    for row in csv.reader(line for line in output.splitlines() if line.startswith('"')):
        if "Metric Name" in row:
            header = row
        elif header and len(row) == len(header):
            r = dict(zip(header, row))
            if r["Metric Name"] == DRAM_METRIC and "scatter_read" in r["Kernel Name"]:
                counters.append(float(r["Metric Value"].replace(",", "")))
    if not launches or len(launches) != len(counters):
        raise SystemExit(f"record_card: the profiler's run holds {len(launches)} scatter launches and {len(counters)} "
                         f"{DRAM_METRIC} counters: they pair one to one, in order")
    return {(read, grain): bytes_ / reads for (read, grain, reads), bytes_ in zip(launches, counters)}


def with_counters(table: dict, output: str) -> dict:
    """A recording's table with each `hbm.scatter` measure's `dram_bytes_per_read` written from the profiler's run
    (`dram_per_read`); a measure with no counter is refused, none is made up."""
    per = dram_per_read(output)
    out = []
    for m in table.get("measures", []):
        if m.get("measure") == "hbm.scatter":
            key = (m["read_bytes"], m["grain"])
            if key not in per:
                raise SystemExit(f"record_card: the profiler's run holds no counter for hbm.scatter read {key[0]} grain {key[1]}")
            m = {**m, "dram_bytes_per_read": per[key]}
        out.append(m)
    return {**table, "measures": out}


def write_card(card: Path, table: dict) -> None:
    """The card's file with the table as its `rates` and the facts the probe measured: a card fact as the card's, an
    architecture fact held to the architecture's file; read back as a card (its rates of the card, on its SMs)."""
    if not card.is_file():
        raise SystemExit(f"record_card: no card {card.name}: write the card's name and architecture first "
                         f"(docs/specs/facts/hardware-facts.md#a-card), then record it")
    doc = json.loads(card.read_text())
    table = dict(table)
    measured = table.pop("facts", {})
    architecture = facts.architecture(doc.get("architecture"))
    differ = []
    for name, fact in measured.items():
        if name in facts.SCHEMA.card:
            doc.setdefault("facts", {})[name] = {"value": fact["value"], "measured_by": fact["measured_by"]}
        elif architecture.get(name) != fact["value"]:
            differ.append(f"{name}: the card measures {fact['value']}, {architecture.name} states {architecture.get(name)}")
    if differ:
        raise SystemExit(f"record_card: {card.name} differs from its architecture's facts "
                         f"(warpline/facts/architectures/{architecture.name}.json): " + "; ".join(differ))
    doc["rates"] = table
    text = json.dumps(doc, indent=1) + "\n"
    facts.load(text, card.name)
    card.write_text(text)


def report(recorded: list[Path]) -> int:
    """WHAT `--from` WOULD REFUSE, written nothing: each recording's invalid rows and costs and measures, each named with its
    reason, per lock, and the card's own clock beside the probe's (`clock_evidence`) where the two disagree. Always exits 0."""
    tables = [json.loads((w / "rates.json").read_text()) for w in recorded]
    for t in sorted(tables, key=lambda t: t.get("locked_mhz") or 0):
        bad = invalid(t)
        print(f"{t.get('locked_mhz')} MHz: {len(bad)} invalid")
        for b in bad:
            print(f"  {b}")
    evidence = clock_evidence(tables)
    print(f"clock evidence: {len(evidence)} counts, {sum(not e['agree'] for e in evidence)} disagree")
    for e in evidence:
        if not e["agree"]:
            print(f"  {e['locked_mhz']} MHz {e['stream']} {e.get('shape', '')} {e.get('dtype', '')} in_flight={e.get('in_flight')}: "
                  f"probe {e['probe_ghz']} GHz, card {e['nvml_ghz']} GHz, ratio {e['ratio']}, taken={e['taken']}")
    return 0


def written_from(recorded: list[Path], checkout: Path, old: bool = False) -> int:
    """Recordings' directories (`--out`'s: `rates.json`) into the checkout's card, several at their locked clocks as one
    table of points (`merged`). Refused where a table's probe commit is not the checkout's (`probe_commit`: a recording
    of another probe, or of a `probes/` the checkout has changed since), or a row or cost of one invalid. `old`: the
    recordings are of a probe before situations (`legacy`), their commit kept as the card's source."""
    tables = []
    for where in recorded:
        path = where / "rates.json"
        table = json.loads(path.read_text())
        if old:
            table = legacy(table)
        rates = facts.rates_from(table)
        if not old and rates.source.get("probe") != probe_commit(checkout):
            raise SystemExit(f"record_card: {path} was recorded by the probe at {rates.source.get('probe')}, and the "
                             f"checkout's probe is {probe_commit(checkout)}: record it again from this checkout")
        bad = invalid(table)
        if bad:
            raise SystemExit(f"record_card: {path}: the recording states invalid: {'; '.join(bad)}: record it again "
                             f"(a failed check is a probe's bug; a sweep with no plateau needs a wider one, probes/common/)")
        tables.append(table)
    table = merged(tables, recording_cited(recorded))
    evidence = clock_evidence(tables)
    off = clock_disagreements(evidence)
    if off:
        raise SystemExit("record_card: a point's clock disagrees with the card's own SM clock (NVML's, sampled during its "
                         "launches): " + "; ".join(off) + ": the probe's clock measurement is the fault "
                         "(docs/specs/probes/clocks.md#light-load)")
    slug = facts.slug(facts.rates_from(table).device)
    card = checkout / "warpline" / "facts" / "cards" / f"{slug}.json"
    write_card(card, table)
    if evidence:
        where = checkout / "probes" / "record" / "clocks" / f"{slug}.json"
        where.parent.mkdir(parents=True, exist_ok=True)
        where.write_text(json.dumps({"about": "the probe's clock beside the card's own reported SM clock, each sweep count of each "
                                              "row at each lock (docs/specs/probes/clocks.md#light-load)",
                                     "tolerance": CLOCK_TOLERANCE, "counts": evidence}, indent=1) + "\n")
        light = [e for e in evidence if not e["agree"]]
        print(f"wrote {where.relative_to(checkout)}: {len(evidence)} counts, {len(light)} where the probe's clock and the "
              f"card's disagree (none taken as a point)")
    print(f"wrote the card {card.relative_to(checkout)} from {', '.join(map(str, recorded))}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="record_card", description=__doc__.split("\n\n")[0])
    ap.add_argument("--probe-bin", help="the card's architecture's probe program (`//probes:sm90a`): a path of the program's "
                                        "runfiles (`probes/sm90a.bin`), else the invoker's")
    ap.add_argument("--out", help="a directory for the table alone (`rates.json`): the device action's")
    ap.add_argument("--commit", help="the probe's commit, a device action's (default: the checkout's, `probe_commit`); `--from` "
                                     "holds it to the checkout's")
    ap.add_argument("--from", dest="recorded", nargs="+", help="recordings' directories (`--out`'s), one a locked clock: "
                                                               "written into the checkout's card as its points (`merged`)")
    ap.add_argument("--report", action="store_true", help="with --from: print what the writer would refuse (invalid rows per lock, "
                                                          "clock disagreements) and write nothing")
    ap.add_argument("--legacy", action="store_true", help="the recordings are of a probe before situations (`LEGACY`): read "
                                                          "as it ran them (`legacy`), their probe commit kept")
    ap.add_argument("--ncu", help="Nsight Compute's `ncu` (with --probe-bin): the probe run again under it with "
                                  "WARPLINE_PROBE_COUNTERS=1, one scattered-read launch a (read size, grain), its DRAM bytes "
                                  f"({DRAM_METRIC}) written into each `hbm.scatter` measure as `dram_bytes_per_read`")
    a = ap.parse_args(argv)
    checkout = os.environ.get("BUILD_WORKSPACE_DIRECTORY")
    #: a path given on the command line is the invoker's (`bazel run` starts the program in its runfiles)
    here = Path(os.environ.get("BUILD_WORKING_DIRECTORY", "."))
    if a.recorded:
        if not checkout:
            raise SystemExit("record_card: --from writes the checkout's card: run it with `bazel run`")
        if a.report:
            return report([here / r for r in a.recorded])
        return written_from([here / r for r in a.recorded], Path(checkout), a.legacy)
    if not a.probe_bin:
        raise SystemExit("record_card: give --from a recording, or --probe-bin the card's probe program")
    if not a.out and not checkout:
        raise SystemExit("record_card: give --out, or run it with `bazel run`")
    if a.commit == "":
        raise SystemExit("record_card: the probe's commit is given empty: a device recording takes the checkout's "
                         "(`--define=probe_commit=$(git rev-parse HEAD)`)")
    commit = a.commit or probe_commit(Path(checkout or "."))
    with tempfile.TemporaryDirectory() as tmp:
        out = here / a.out if a.out else Path(tmp)
        out.mkdir(parents=True, exist_ok=True)
        probe = Path(a.probe_bin) if Path(a.probe_bin).exists() else here / a.probe_bin
        subprocess.run([str(probe.resolve()), str(out / "rates.json"), commit], check=True)
        table = json.loads((out / "rates.json").read_text())
        facts.rates_from(table)
        if a.ncu:
            run = subprocess.run([a.ncu, "--metrics", DRAM_METRIC, "--csv", "--print-units", "base", "--kernel-name",
                                  "regex:scatter_read", str(probe.resolve()), str(out / "counters.json"), commit],
                                 check=True, capture_output=True, text=True, env={**os.environ, "WARPLINE_PROBE_COUNTERS": "1"})
            table = with_counters(table, run.stdout)
            (out / "rates.json").write_text(json.dumps(table, indent=1) + "\n")
        #: THE LOCK ITS ACTION ASKED (the worker's `FSLA_GPU_CLOCK_MHZ`, under `gpu_clock_lock`): the recording's situation
        locked = os.environ.get("FSLA_GPU_CLOCK_MHZ", "")
        if locked.isdigit():
            table["locked_mhz"] = int(locked)
            (out / "rates.json").write_text(json.dumps(table, indent=1) + "\n")
        if not a.out:
            return written_from([out], Path(checkout))
    print(f"wrote {out / 'rates.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
