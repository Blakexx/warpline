"""RECORD A CARD'S FACTS (docs/facts.md#a-card, docs/floor.md#the-probes): its architecture's probe program run on the card,
its table written into the card's facts file (`warpline/facts/cards/<device>.json`) as the card's `rates`, the card facts the
probe measured (`sm_count`, `l2_bytes`: a runtime attribute each) as the card's own, each `measured_by` the probe at its
commit, and the architecture facts it measured held to its architecture's file (a card that differs is refused). The card's
file names the card and its architecture before its first recording (docs/facts.md#a-card); a card with no file is refused.
A row or a cost whose sweep of the work in flight did not reach its plateau (`"plateau": false`, docs/floor.md#the-probes)
is refused: the hardware's peak is above it, so a kernel could beat a floor priced at it.

    bazel build //probes/record:h100 --define=probe_commit=$(git rev-parse HEAD)   # on an H100 the router places it on
    bazel run //probes/record:card -- --from .bazel/bin/probes/record/h100      # that recording into the checkout's card
    bazel run //probes/record:card -- --probe-bin probes/sm90a.bin   # on a machine with the card: both at once

`--out DIR` runs the probe alone into `DIR/rates.json` (what the device action runs); `--from DIR` writes a recording's table
into the checkout's card, its probe commit held to the checkout's (`probe_commit`)."""
from __future__ import annotations

import argparse
import json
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


def written_from(recorded: Path, checkout: Path) -> int:
    """A recording's directory (`--out`'s: `rates.json`) into the checkout's card. Refused where the table's probe commit is
    not the checkout's (`probe_commit`: a recording of another probe, or of a `probes/` the checkout has changed since)."""
    path = recorded / "rates.json"
    table = json.loads(path.read_text())
    rates = facts.rates_from(table)
    if rates.source.get("probe") != probe_commit(checkout):
        raise SystemExit(f"record_card: {path} was recorded by the probe at {rates.source.get('probe')}, and the checkout's "
                         f"probe is {probe_commit(checkout)}: record it again from this checkout")
    card = checkout / "warpline" / "facts" / "cards" / f"{facts.slug(rates.device)}.json"
    write_card(card, table)
    print(f"wrote the card {card.relative_to(checkout)} from {recorded}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="record_card", description=__doc__.split("\n\n")[0])
    ap.add_argument("--probe-bin", help="the card's architecture's probe program (`//probes:sm90a`): a path of the program's "
                                        "runfiles (`probes/sm90a.bin`), else the invoker's")
    ap.add_argument("--out", help="a directory for the table alone (`rates.json`): the device action's")
    ap.add_argument("--commit", help="the probe's commit, a device action's (default: the checkout's, `probe_commit`); `--from` "
                                     "holds it to the checkout's")
    ap.add_argument("--from", dest="recorded", help="a recording's directory (`--out`'s): written into the checkout's card")
    a = ap.parse_args(argv)
    checkout = os.environ.get("BUILD_WORKSPACE_DIRECTORY")
    #: a path given on the command line is the invoker's (`bazel run` starts the program in its runfiles)
    here = Path(os.environ.get("BUILD_WORKING_DIRECTORY", "."))
    if a.recorded:
        if not checkout:
            raise SystemExit("record_card: --from writes the checkout's card: run it with `bazel run`")
        return written_from(here / a.recorded, Path(checkout))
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
