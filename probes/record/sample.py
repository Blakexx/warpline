"""A CARD'S RECORDING AS A SAMPLE OF THE RESULTS STORE (docs/specs/floor/floor.md#the-probes, the store form of `//probes/record:h100`).

    python -m sample --label @warpline//probes/record:h100 --out DIR h100_0900 h100_1050 ...

Writes `DIR` as a SAMPLE DIRECTORY, the contract every measuring action writes its result in (fsla-devtools'
`fsla_devtools.results.store_step`: `sample.json` beside the files it names), from a recording's directories (`--out`'s: a
`rates.json` each, one a locked SM clock): the output `recording.json` (the probe, the card, the commit, the locks and the
part each lock's table is) and the parts `<directory>/rates.json`, unchanged. The sample's semantics are what the recording
measures (the probe's file, the card, the locks); its provenance names the checkout and the commit the probe ran at (the tables' own
`source.probe`: one commit, not `-dirty`), so the store refuses nothing a timing needs. The store step stores it at its label
(`records/<workspace>/<package>/<target>/<run>.json`, its folder `<run>/` the parts), where `record_card --from` reads it
back (`<run>/h100_*`) and cites it. Standard library alone: warpline has no environment of fsla-devtools', so the store step
is run on fsla-devtools' own (`python3 -m fsla_devtools.results.store_step --records <fsla-results>/records DIR`).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

#: the sample description's fields (`fsla_devtools.results.store_step.write_sample`'s)
SAMPLE = "sample.json"
OUTPUT = "recording.json"


def build(label: str, recordings: list[Path], out: Path, extra: dict | None = None, run: str | None = None) -> Path:
    """The sample directory `out` of `recordings`' directories, each holding a `rates.json`."""
    by_name = {where.name: where for where in recordings}
    tables = {name: json.loads((where / "rates.json").read_text()) for name, where in sorted(by_name.items())}
    if not tables:
        raise SystemExit("sample: no recording given")
    commits = {t.get("source", {}).get("probe", "") for t in tables.values()}
    if len(commits) != 1 or "" in commits:
        raise SystemExit(f"sample: the recordings name probe commits {sorted(commits)}, not one")
    commit = commits.pop()
    if commit.endswith("-dirty"):
        raise SystemExit(f"sample: the recordings were made by a dirty tree ({commit}): a stored number names a commit")
    cards = {t.get("device", "") for t in tables.values()}
    if len(cards) != 1:
        raise SystemExit(f"sample: the recordings are of cards {sorted(cards)}, not one")
    locks = {name: t.get("locked_mhz") for name, t in tables.items()}
    if None in locks.values() or len(set(locks.values())) != len(locks):
        raise SystemExit(f"sample: the recordings' locks are {locks}: each a recording at its own locked clock")
    first = next(iter(tables.values()))
    probe_file = first.get("about", "").split(":")[0]
    out.mkdir(parents=True, exist_ok=True)
    for name in tables:
        (out / name).mkdir(exist_ok=True)
        (out / name / "rates.json").write_bytes((by_name[name] / "rates.json").read_bytes())
    (out / OUTPUT).write_text(json.dumps(
        {"format": "warpline-recording/1", "label": label, "card": cards.pop(), "probe": probe_file, "commit": commit,
         "locks_mhz": sorted(locks.values()), "tables": {str(mhz): f"{name}/rates.json" for name, mhz in sorted(locks.items(), key=lambda x: x[1])}},
        indent=1, sort_keys=True) + "\n")
    semantics = {"measures": "a card's rates and costs by the probe at locked SM clocks", "probe": probe_file,
                 "card": first.get("device"), "locks_mhz": sorted(locks.values())}
    provenance = {"checkouts": {"warpline": {"checkout": "warpline", "branch": None, "git_sha": commit, "diff_sha256": None}},
                  "device": first.get("device"), "inputs": {}}
    (out / SAMPLE).write_text(json.dumps(
        {"label": label, "semantics": semantics, "provenance": provenance, "run": run, "output": OUTPUT,
         "error": None, "parts": sorted(f"{name}/rates.json" for name in tables), "extra": extra or {}, "timing": True,
         "unless_stored": False}, indent=1, sort_keys=True) + "\n")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="sample", description=__doc__.split("\n\n")[0])
    ap.add_argument("--label", required=True, help="the label the sample is stored at (`@warpline//probes/record:h100`)")
    ap.add_argument("--out", required=True, type=Path, help="the sample directory to write")
    ap.add_argument("--run", help="the run's name (`<YYYYMMDDTHHMMSSZ>-<token>`), where the recording was made before it was stored")
    ap.add_argument("--extra", help="JSON the sample keeps as given (a backfilled sample's `backfilled` and `utc`)")
    ap.add_argument("recordings", nargs="+", type=Path, help="the recording's directories, one a locked clock")
    a = ap.parse_args(argv)
    print(f"wrote {build(a.label, a.recordings, a.out, json.loads(a.extra) if a.extra else None, a.run)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
