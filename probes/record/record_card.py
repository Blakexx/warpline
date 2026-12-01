"""RECORD A CARD'S FACTS (docs/facts.md#a-card, docs/floor.md#the-probes): its architecture's probe program run on the card,
its table written into the card's facts file (`warpline/facts/cards/<device>.json`) as the card's `rates`, the card facts the
probe measured (`sm_count`, `l2_bytes`: a runtime attribute each) as the card's own, each `measured_by` the probe at its
commit, and the architecture facts it measured held to its architecture's file (a card that differs is refused). The card's
file names the card and its architecture before its first recording (docs/facts.md#a-card); a card with no file is refused.
A row or a cost whose sweep of the work in flight did not reach its plateau (`"plateau": false`, docs/floor.md#the-probes)
is refused: the hardware's peak is above it, so a kernel could beat a floor priced at it.

THE CLOCK'S POINTS (`merged`): the card's probe is recorded at several locked SM clocks (the H100's: 8, 900 to 1980 MHz,
`//probes/record:h100`), and a clock-dependent fact is a LIST OF POINTS (docs/facts.md#the-rates): each row of the card
holds one point a recording, its count that did the most work in time at its lock (`_in_time`): the SM clock that
count's launch actually ran at (`clock_ghz`: a card under load may throttle below its lock) and its rate there in the
stream's native unit, with the lock asked (`locked_mhz`) and the recording's
sweep as its evidence; a fact that does not move with the clock shows equal points. The card's costs and facts are the
highest lock's recording's.

    bazel build //probes/record:h100 --define=probe_commit=$(git rev-parse HEAD)   # the H100 at 8 locked clocks
    bazel run //probes/record:card -- --from .bazel/bin/probes/record/h100_*       # their points into the checkout's card
    bazel run //probes/record:card -- --probe-bin probes/sm90a.bin   # on a machine with the card: one clock, at once

`--out DIR` runs the probe alone into `DIR/rates.json` (what the device action runs: the clock level its action locked,
`FSLA_GPU_CLOCK_MHZ`, written as the table's `locked_mhz`); `--from DIR...` writes recordings' tables into the checkout's
card, their probe commit held to the checkout's (`probe_commit`)."""
from __future__ import annotations

import argparse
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


def under_peak(table: dict) -> list[str]:
    """The rows and costs of a table whose sweep of the work in flight did not reach its plateau, each named with its key and
    its sweep's counts: what the probe measured still rising, or falling for a cost, at the sweep's largest count."""
    out = []
    for kind, value in (("rows", "rate"), ("costs", "cycles")):
        for r in table.get(kind) or []:
            if r.get("plateau") is not False:
                continue
            key = " ".join(str(r[k]) for k in ("footprint", "shape", "dtype", "op", "rows") if k in r)
            sweep = ", ".join(f"{p['in_flight']}: {p[value]}" for p in r.get("sweep", []))
            out.append(f"{r.get('stream', r.get('cost'))}{' ' + key if key else ''} (its {value} at each count in flight: {sweep})")
    return out


def _ident(r: dict) -> tuple:
    return (r.get("stream"), r.get("footprint"), r.get("shape"), r.get("dtype"), r.get("sms"))


def _in_time(r: dict) -> dict:
    """A recording's row's count that did the most work IN TIME at its lock: an SM's own stream's rate a cycle x the clock
    its launch ran at, a device's rate (a nanosecond's). An SM's cycle counter undercounts while its warps idle, so a count
    that keeps too little in flight reads a clock below the lock the others ran at and a rate a cycle above theirs (the
    H100's mma.sync with 2 accumulators: 0.84 a cycle at 0.56 x the lock, the slowest in time); its point would sit at a
    clock no kernel at that lock runs at."""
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


def merged(tables: list[dict]) -> dict:
    """THE CLOCK'S POINTS: recordings at several locked SM clocks as one table, each row the list of its points, one a
    recording: the SM clock its taken launch ran at, its rate there (its native unit), and as evidence the lock asked, its
    count in flight, its plateau, its runs and its sweep. The rows, costs, facts and words are the highest lock's
    recording's; a row another recording lacks is refused (they are one probe's), and so is one recording given twice."""
    if len(tables) == 1:
        return tables[0]
    tables = sorted(tables, key=lambda t: t.get("locked_mhz") or 0)
    locks = [t.get("locked_mhz") for t in tables]
    if None in locks or len(set(locks)) != len(locks):
        raise SystemExit(f"record_card: the recordings' locks are {locks}: each a recording at its own locked clock "
                         f"(`locked_mhz`, the device action's)")
    home = tables[-1]
    others = [{_ident(r): r for r in t.get("rows", [])} for t in tables]
    rows = []
    for r in home.get("rows", []):
        points = []
        for t, by in zip(tables, others):
            o = by.get(_ident(r))
            if o is None:
                raise SystemExit(f"record_card: the recording at {t['locked_mhz']} MHz holds no row {_ident(r)}: the "
                                 f"recordings are one probe's")
            best = _in_time(o)
            points.append({"clock_ghz": best["clock_ghz"], "rate": best["rate"], "locked_mhz": t["locked_mhz"],
                           "in_flight": best["in_flight"], "plateau": o.get("plateau"), "runs": best.get("runs", []),
                           "sweep": o.get("sweep", [])})
        row = {k: v for k, v in r.items() if k not in ("rate", "runs", "in_flight", "plateau", "sweep")}
        row["points"] = sorted(points, key=lambda p: p["clock_ghz"])
        rows.append(row)
    out = {k: v for k, v in home.items() if k != "locked_mhz"}
    out["rows"] = rows
    out["about"] = home.get("about", "") + (f"; recorded at {len(tables)} locked SM clocks ({', '.join(map(str, locks))} "
                                            f"MHz): each row a list of points, the clock its taken launch ran at and its "
                                            f"rate there; the costs the {home['locked_mhz']} MHz recording's")
    return out


def write_card(card: Path, table: dict) -> None:
    """The card's file with the table as its `rates` and the facts the probe measured: a card fact as the card's, an
    architecture fact held to the architecture's file; read back as a card (its rates of the card, on its SMs)."""
    if not card.is_file():
        raise SystemExit(f"record_card: no card {card.name}: write the card's name and architecture first "
                         f"(docs/facts.md#a-card), then record it")
    under = under_peak(table)
    if under:
        raise SystemExit(f"record_card: {card.name}: the sweep of the work in flight reached no plateau for "
                         f"{'; '.join(under)}: the hardware's peak is above it; widen the sweep (probes/common/) and record again")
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


def written_from(recorded: list[Path], checkout: Path) -> int:
    """Recordings' directories (`--out`'s: `rates.json`) into the checkout's card, several at their locked clocks as one
    table of points (`merged`). Refused where a table's probe commit is not the checkout's (`probe_commit`: a recording
    of another probe, or of a `probes/` the checkout has changed since), or a row of one reached no plateau."""
    tables = []
    for where in recorded:
        path = where / "rates.json"
        table = json.loads(path.read_text())
        rates = facts.rates_from(table)
        if rates.source.get("probe") != probe_commit(checkout):
            raise SystemExit(f"record_card: {path} was recorded by the probe at {rates.source.get('probe')}, and the "
                             f"checkout's probe is {probe_commit(checkout)}: record it again from this checkout")
        under = under_peak(table)
        if under:
            raise SystemExit(f"record_card: {path}: the sweep of the work in flight reached no plateau for "
                             f"{'; '.join(under)}: the hardware's peak is above it; widen the sweep (probes/common/) and "
                             f"record again")
        tables.append(table)
    table = merged(tables)
    card = checkout / "warpline" / "facts" / "cards" / f"{facts.slug(facts.rates_from(table).device)}.json"
    write_card(card, table)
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
    a = ap.parse_args(argv)
    checkout = os.environ.get("BUILD_WORKSPACE_DIRECTORY")
    #: a path given on the command line is the invoker's (`bazel run` starts the program in its runfiles)
    here = Path(os.environ.get("BUILD_WORKING_DIRECTORY", "."))
    if a.recorded:
        if not checkout:
            raise SystemExit("record_card: --from writes the checkout's card: run it with `bazel run`")
        return written_from([here / r for r in a.recorded], Path(checkout))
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
