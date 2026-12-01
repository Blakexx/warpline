"""RECORD A CARD'S FACTS (docs/facts.md#a-card, docs/floor.md#the-probes): its architecture's probe program run on the card,
its table written into the card's facts file (`warpline/facts/cards/<device>.json`) as the card's `rates`, the card facts the
probe measured (`sm_count`, `l2_bytes`: a runtime attribute each) as the card's own, each `measured_by` the probe at its
commit, and the architecture facts it measured held to its architecture's file (a card that differs is refused). The card's
file names the card and its architecture before its first recording (docs/facts.md#a-card); a card with no file is refused.
A row or a cost whose sweep of the work in flight did not reach its plateau (`"plateau": false`, docs/floor.md#the-probes)
is refused: the hardware's peak is above it, so a kernel could beat a floor priced at it.

TWO CLOCKS (`--and`, `reconciled`): the card's probe run again at a second locked SM clock tells each stream's scope apart
-- an SM's own stream's rate a cycle holds across the clocks, a device's rate a nanosecond does -- so the recording SETTLES
the scope of a stream whose scope is measured (the L2's: each row then states `scope`), takes each row's rate as the
better of its two runs in its scope's unit (the most the hardware did), and writes each row's two clocks as its evidence
(`clocks`, and the unit that held across them, `invariant`); a stream the schema scopes whose clocks say otherwise is
said, never hidden.

    bazel build //probes/record:h100 //probes/record:h100_1200 --define=probe_commit=$(git rev-parse HEAD)  # two locked clocks
    bazel run //probes/record:card -- --from .bazel/bin/probes/record/h100 --and .bazel/bin/probes/record/h100_1200
    bazel run //probes/record:card -- --probe-bin probes/sm90a.bin   # on a machine with the card: one clock, at once

`--out DIR` runs the probe alone into `DIR/rates.json` (what the device action runs); `--from DIR` writes a recording's table
into the checkout's card (`--and DIR`, with the second clock's), its probe commit held to the checkout's (`probe_commit`)."""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from warpline import facts


def probe_commit(checkout: Path) -> str:
    """The probe's commit: the checkout's HEAD, `-dirty` where the probes' own files differ from it."""
    head = subprocess.run(["git", "-C", str(checkout), "rev-parse", "HEAD"], check=True, capture_output=True, text=True)
    dirty = subprocess.run(["git", "-C", str(checkout), "status", "--porcelain", "--", "probes"], check=True,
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


#: TWO CLOCKS APART: the second recording's SM clock differs from the first's by this share at least, or no scope is told
CLOCKS_APART = 0.1


def _ident(r: dict) -> tuple:
    return (r.get("stream"), r.get("footprint"), r.get("shape"), r.get("dtype"), r.get("sms"))


def _taken(r: dict) -> dict:
    """A row's taken count's point of its sweep: the SM clock its launch ran at and its rate a cycle an SM there."""
    found = [p for p in r.get("sweep", []) if p.get("in_flight") == r.get("in_flight") and "clock_ghz" in p]
    if not found:
        raise SystemExit(f"record_card: {_ident(r)}: the row carries no clock its taken count ran at (a probe before "
                         f"warpline-rates/2's sweeps): record it again")
    return found[0]


def reconciled(first: dict, second: dict) -> tuple[dict, list[str]]:
    """THE TWO CLOCKS' TABLE: `first`'s, each row's scope told by its rates at the two SM clocks (`second`'s row of the same
    stream and key): a cycle an SM held (an SM's own) or a nanosecond (the device's), whichever moved less; a stream whose
    scope is measured states it (`scope`), its rate in that unit; every row's rate the better of the two in its scope's
    unit, with that run's runs and sweep; each row's `clocks` and `invariant` its evidence. The lines say each row's."""
    others = {_ident(r): r for r in second.get("rows", [])}
    rows, lines = [], []
    for r in first.get("rows", []):
        o = others.get(_ident(r))
        if o is None:
            raise SystemExit(f"record_card: the second clock's table holds no row {_ident(r)}: both tables are one probe's")
        a, b = _taken(r), _taken(o)
        fa, fb = a["clock_ghz"], b["clock_ghz"]
        if abs(fb - fa) < CLOCKS_APART * max(fa, fb):
            raise SystemExit(f"record_card: {_ident(r)} ran at {fa} and {fb} GHz: clocks within {CLOCKS_APART:.0%} tell no "
                             f"scope apart (lock the second recording at another clock)")
        sms = r.get("sms", first["sms"])
        per_cycle, per_ns = b["per_cycle"] / a["per_cycle"], b["per_cycle"] * fb / (a["per_cycle"] * fa)
        held = "per_cycle" if abs(math.log(per_cycle)) <= abs(math.log(per_ns)) else "per_ns"
        told = "sm" if held == "per_cycle" else "device"
        stream = "issue" if r["stream"].startswith("issue.") else r["stream"]
        spec = facts.SCHEMA.streams[stream]
        scope = told if spec.measured else spec.scope
        unit = (lambda x, f: x["per_cycle"]) if scope == "sm" else (lambda x, f: x["per_cycle"] * f * sms)
        best, bf, pt = (r, fa, a) if unit(a, fa) >= unit(b, fb) else (o, fb, b)
        row = dict(best)
        if spec.measured:
            row["scope"] = scope
            if scope != spec.scope:
                to = (lambda x: x / (bf * sms)) if scope == "sm" else (lambda x: x * bf * sms)
                row["runs"] = [to(x) for x in best.get("runs", [])]
            row["rate"] = unit(pt, bf)
        row["clocks"] = [{"clock_ghz": f, "per_cycle": x["per_cycle"], "per_ns": x["per_cycle"] * f * sms}
                         for f, x in ((fa, a), (fb, b))]
        row["invariant"] = held
        rows.append(row)
        key = " ".join(str(r[k]) for k in ("footprint", "shape", "dtype") if k in r)
        said = (f"its scope measured: {scope}" if spec.measured else
                f"the schema's scope {spec.scope}" + ("" if told == spec.scope else f", the clocks say {told}: SAID, not hidden"))
        lines.append(f"{r['stream']}{' ' + key if key else ''}: {fa:.4g} GHz {a['per_cycle']:.6g} a cycle an SM, {fb:.4g} GHz "
                     f"{b['per_cycle']:.6g}: a cycle x{per_cycle:.3f}, a nanosecond x{per_ns:.3f}; {held} held; {said}; "
                     f"the rate {row['rate']:.6g} at {bf:.4g} GHz's run")
    out = dict(first)
    out["rows"] = rows
    out["about"] = first.get("about", "") + (f"; reconciled with the probe's run at a second SM clock "
                                             f"(probes/record/record_card.py: each row's clocks, the unit that held)")
    return out, lines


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


def written_from(recorded: Path, checkout: Path, second: Path | None = None) -> int:
    """A recording's directory (`--out`'s: `rates.json`) into the checkout's card, reconciled with a second clock's
    (`reconciled`) where given. Refused where a table's probe commit is not the checkout's (`probe_commit`: a recording of
    another probe, or of a `probes/` the checkout has changed since)."""
    tables = []
    for where in (recorded, second) if second else (recorded,):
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
    table = tables[0]
    if second:
        table, lines = reconciled(*tables)
        print("\n".join(lines))
    card = checkout / "warpline" / "facts" / "cards" / f"{facts.slug(facts.rates_from(table).device)}.json"
    write_card(card, table)
    print(f"wrote the card {card.relative_to(checkout)} from {recorded}" + (f" and {second}" if second else ""))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="record_card", description=__doc__.split("\n\n")[0])
    ap.add_argument("--probe-bin", help="the card's architecture's probe program (`//probes:sm90a`): a path of the program's "
                                        "runfiles (`probes/sm90a.bin`), else the invoker's")
    ap.add_argument("--out", help="a directory for the table alone (`rates.json`): the device action's")
    ap.add_argument("--commit", help="the probe's commit, a device action's (default: the checkout's, `probe_commit`); `--from` "
                                     "holds it to the checkout's")
    ap.add_argument("--from", dest="recorded", help="a recording's directory (`--out`'s): written into the checkout's card")
    ap.add_argument("--and", dest="second", help="with --from: the same probe's recording at a second locked SM clock, which "
                                                 "settles each stream's scope (`reconciled`)")
    a = ap.parse_args(argv)
    checkout = os.environ.get("BUILD_WORKSPACE_DIRECTORY")
    #: a path given on the command line is the invoker's (`bazel run` starts the program in its runfiles)
    here = Path(os.environ.get("BUILD_WORKING_DIRECTORY", "."))
    if a.recorded:
        if not checkout:
            raise SystemExit("record_card: --from writes the checkout's card: run it with `bazel run`")
        return written_from(here / a.recorded, Path(checkout), here / a.second if a.second else None)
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
        facts.load_rates((out / "rates.json").read_text())
        if not a.out:
            return written_from(out, Path(checkout))
    print(f"wrote {out / 'rates.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
