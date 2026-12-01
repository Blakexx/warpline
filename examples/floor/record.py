"""RECORD THE FLOOR'S FIXTURES on a card (docs/floor.md#the-fixtures): the rates table the probes write, as the card's shipped
card's rates (`rates` of `warpline/facts/cards/<device>.json`, its source the card and the checkout's commit; the card's facts
are written by hand with their provenance, docs/facts.md, so a card with no file is refused), and for each example of
`floor_examples.cu` a stamped run's manifest and a profiled run's counters, into `tests/floor/fixtures/<device>/` of the
checkout. `//:floor_fixtures_<device>` then holds the floor and the counters against them, with no GPU.

    bazel run //:record_floor_fixtures                 # on a machine with a GPU, the profiler's counters granted
    bazel run //:record_floor_fixtures -- --out DIR    # elsewhere than the checkout's fixtures
    bazel build //examples/floor:h100_recording --define=probe_commit=$(git rev-parse HEAD)   # on an H100 the router
                                                       # places it on: the same recording, a device action's directory
    bazel run //:record_floor_fixtures -- --from DIR   # that directory into the checkout's card and fixtures, no GPU

It runs `probes/rates.bin` once, then each example twice, both by the run layer (`warpline run`): stamped (`--stamps`: its
run manifest, `launch/ns` and the phases) and profiled (`--profile` with every metric the counters' check reads,
`floor.metrics()`, beside the elapsed cycles: its counters), the profiler the pinned Nsight Compute. Files:
the card's file; under the fixtures, `<example>/run.manifest.json`, `<example>/counters.csv` (the details
page) and `<example>/parameters.json` (the launch's CTAs, one an SM)."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from warpline import command, facts, floor

#: the examples: their argument to the program, and the place a run manifest names (the kernel's demangled name)
EXAMPLES = {
    "stream": "floor_examples::stream<true>(warpline::Entry*, uint4 const*, unsigned int*)",
    "shared": "floor_examples::shared<true>(warpline::Entry*, unsigned int*)",
    "mma": "floor_examples::mma<true>(warpline::Entry*, float*)",
    "serial": "floor_examples::serial<true>(warpline::Entry*, uint4 const*, unsigned int*)",
}
#: the counters every profiled run collects beside the rows' own: the SMs' elapsed cycles (a row's share is over them) and
#: the launch's time
ELAPSED = ("sm__cycles_elapsed.max", "gpu__time_duration.sum")
#: the section collected beside them: its rules give the details page the rule columns the run's reader requires (a page of
#: metrics alone has none)
SECTION = "SpeedOfLight"
#: an example's files in a recording and in the fixtures: its stamped run's manifest, its profiled run's details page, its launch
FILES = ("run.manifest.json", "counters.csv", "parameters.json")


def probe_commit(checkout: Path) -> str:
    """The probe's commit: the checkout's HEAD, `-dirty` where the probe's own files differ from it."""
    head = subprocess.run(["git", "-C", str(checkout), "rev-parse", "HEAD"], check=True, capture_output=True, text=True)
    dirty = subprocess.run(["git", "-C", str(checkout), "status", "--porcelain", "--", "probes"], check=True,
                           capture_output=True, text=True)
    return head.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")


def write_card_rates(card: Path, table: Path) -> None:
    """The card's file with the table as its `rates`, read back as a card (its rates of the card, on its SMs)."""
    if not card.is_file():
        raise SystemExit(f"record_floor_fixtures: no card {card.name}: write its facts with their provenance first "
                         f"(docs/facts.md#a-card), then record its rates")
    doc = json.loads(card.read_text())
    doc["rates"] = json.loads(table.read_text())
    text = json.dumps(doc, indent=1) + "\n"
    facts.load(text, card.name)
    card.write_text(text)


def written_from(recorded: Path, checkout: Path) -> int:
    """A recording's directory (`--out`'s: `rates.json` and an example's directory each) into the checkout: the table as its
    card's rates, the examples' runs as its fixtures. Refused where the table's probe commit is not the checkout's
    (`probe_commit`: a recording of another probe, or of a `probes/` the checkout has changed since)."""
    table = recorded / "rates.json"
    rates = facts.load_rates(table.read_text())
    if rates.source.get("probe") != probe_commit(checkout):
        raise SystemExit(f"record_floor_fixtures: {table} was recorded by the probe at {rates.source.get('probe')}, and the "
                         f"checkout's probe is {probe_commit(checkout)}: record it again from this checkout")
    device = facts.slug(rates.device)
    write_card_rates(checkout / "warpline" / "facts" / "cards" / f"{device}.json", table)
    fixtures = checkout / "tests" / "floor" / "fixtures" / device
    for name in EXAMPLES:
        (fixtures / name).mkdir(parents=True, exist_ok=True)
        for f in FILES:
            shutil.copyfile(recorded / name / f, fixtures / name / f)
    print(f"wrote the card {device} and {fixtures} from {recorded}; `bazel test //:floor_fixtures_{device}` holds the floor "
          f"and the counters against them")
    return 0


def warpline(*argv: str) -> None:
    code = command.main(list(argv))
    if code:
        raise SystemExit(f"record_floor_fixtures: `warpline {' '.join(argv)}` exited {code}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="record_floor_fixtures", description=__doc__.split("\n\n")[0])
    ap.add_argument("--rates-bin", required=True, help="the probes' program (the target's own argument)")
    ap.add_argument("--examples-bin", required=True, help="the examples' program (the target's own argument)")
    ap.add_argument("--ncu", required=True, help="the pinned Nsight Compute's `ncu` (the target's own argument)")
    ap.add_argument("--out", help="a directory for the table and the runs (default: the checkout's descriptor and fixtures)")
    ap.add_argument("--commit", help="the probe's commit, a device action's (default: the checkout's, `probe_commit`); `--from` holds "
                                     "it to the checkout's")
    ap.add_argument("--clock-control", choices=("base", "none"), default="base",
                    help="the profiler's: `none` where the card's clocks are not the profiler's to set (a rented card's)")
    ap.add_argument("--from", dest="recorded", help="a recording's directory (`--out`'s): written into the checkout's card and fixtures")
    a = ap.parse_args(argv)
    checkout = os.environ.get("BUILD_WORKSPACE_DIRECTORY")
    #: a path given on the command line is the invoker's (`bazel run` starts the program in its runfiles)
    here = Path(os.environ.get("BUILD_WORKING_DIRECTORY", "."))
    if a.recorded:
        if not checkout:
            raise SystemExit("record_floor_fixtures: --from writes the checkout's card and fixtures: run it with `bazel run`")
        return written_from(here / a.recorded, Path(checkout))
    if not a.out and not checkout:
        raise SystemExit("record_floor_fixtures: give --out, or run it with `bazel run`")
    if a.commit == "":
        raise SystemExit("record_floor_fixtures: the probe's commit is given empty: a device recording takes the checkout's "
                         "(`--define=probe_commit=$(git rev-parse HEAD)`)")
    commit = a.commit or probe_commit(Path(checkout or "."))
    with tempfile.TemporaryDirectory() as tmp:
        out = here / a.out if a.out else Path(tmp) / "recorded"
        record(a, out, commit, Path(tmp))
        if not a.out:
            return written_from(out, Path(checkout))
    print(f"wrote {out}: the table and {', '.join(EXAMPLES)}")
    return 0


def record(a, out: Path, commit: str, tmp: Path) -> None:
    """The probes' table (`rates.json`) and each example's runs (an example's directory of `FILES`), into `out`."""
    rates_bin, examples_bin, ncu = (str(Path(p).resolve()) for p in (a.rates_bin, a.examples_bin, a.ncu))
    out.mkdir(parents=True, exist_ok=True)
    table = out / "rates.json"
    subprocess.run([rates_bin, str(table), commit], check=True)
    rates = facts.load_rates(table.read_text())
    metrics = sorted(set(floor.metrics()) | set(ELAPSED))
    os.environ["CUDA_HOME"] = str(Path(ncu).parent)
    for name, place in EXAMPLES.items():
        there = out / name
        there.mkdir(exist_ok=True)
        stamped, profiled = tmp / f"{name}.stamps", tmp / f"{name}.profile"
        warpline("run", "--stamps", "--place", place, "-o", str(stamped), "--", examples_bin, name)
        warpline("run", "--profile", ",".join([SECTION, *metrics, f"clock-control={a.clock_control}"]), "--place", place,
                 "-o", str(profiled), "--", examples_bin, name)
        shutil.copy(stamped / "run.manifest.json", there / "run.manifest.json")
        shutil.copy(profiled / "details.csv", there / "counters.csv")
        (there / "parameters.json").write_text(json.dumps({"ctas": rates.sms}) + "\n")

if __name__ == "__main__":
    sys.exit(main())
