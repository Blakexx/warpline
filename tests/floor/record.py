"""RECORD THE FLOOR'S TEST RUNS on a card (docs/specs/floor/floor.md#the-floors-tests): for each kernel of `floor_kernels.cu` a stamped
run's manifest and a profiled run's counters, into `tests/floor/fixtures/<device>/` of the checkout, where
`//tests/floor:fixtures_<device>` holds the floor and the counters against them at the card's facts, with no GPU. The card's
facts are recorded apart, by its probe (`//probes/record:card`, docs/specs/facts/hardware-facts.md#a-card).

    bazel build //tests/floor:h100_recording                          # on an H100 the router places it on
    bazel run //tests/floor:record -- --from .bazel/bin/tests/floor/h100_recording   # into the checkout's fixtures
    bazel run //tests/floor:record                                    # on a machine with a GPU, the counters granted: both
    bazel run //tests/floor:record -- --out DIR                       # elsewhere than the checkout's fixtures

It runs each kernel twice, both by the run layer (`warpline run`): stamped (`--stamps`: its run manifest, `launch/ns` and the
phases) and profiled (`--profile` with every metric the counters' check reads, `floor.metrics()`, beside the elapsed cycles:
its counters), the profiler the pinned Nsight Compute. A recording holds `device.json` (the card's name and SMs) and, a kernel
each, `<kernel>/run.manifest.json`, `<kernel>/counters.csv` (the details page), `<kernel>/parameters.json` (the launch's
CTAs, one an SM) and `<kernel>/work.json` (the work declaration its run was recorded against: a kernel changed since is held
against its recording's, until it is recorded again); the fixtures hold the kernels' directories."""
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

#: the kernels: their argument to the program, and the place a run manifest names (the kernel's demangled name)
KERNELS = {
    "stream": "floor_tests::stream<true>(warpline::Entry*, uint4 const*, unsigned int*)",
    "shared": "floor_tests::shared<true>(warpline::Entry*, unsigned int*)",
    "mma": "floor_tests::mma<true>(warpline::Entry*, floor_tests::Fragments const*, float*)",
    "serial": "floor_tests::serial<true>(warpline::Entry*, uint4 const*, unsigned int*)",
}
#: the counters every profiled run collects beside the rows' own: the SMs' elapsed cycles (a row's share is over them) and
#: the launch's time
ELAPSED = ("sm__cycles_elapsed.max", "gpu__time_duration.sum")
#: the section collected beside them: its rules give the details page the rule columns the run's reader requires (a page of
#: metrics alone has none)
SECTION = "SpeedOfLight"
#: a kernel's files in a recording and in the fixtures: its stamped run's manifest, its profiled run's details page, its launch
FILES = ("run.manifest.json", "counters.csv", "parameters.json", "work.json")


def written_from(recorded: Path, checkout: Path) -> int:
    """A recording's directory (`--out`'s) into the checkout's fixtures of its card."""
    device = facts.slug(json.loads((recorded / "device.json").read_text())["device"])
    fixtures = checkout / "tests" / "floor" / "fixtures" / device
    for name in KERNELS:
        (fixtures / name).mkdir(parents=True, exist_ok=True)
        for f in FILES:
            shutil.copyfile(recorded / name / f, fixtures / name / f)
    print(f"wrote {fixtures.relative_to(checkout)} from {recorded}; `bazel test //tests/floor:fixtures_{device}` holds the "
          f"floor and the counters against them")
    return 0


def warpline(*argv: str) -> None:
    code = command.main(list(argv))
    if code:
        raise SystemExit(f"record: `warpline {' '.join(argv)}` exited {code}")


def record(a, out: Path, tmp: Path) -> None:
    """The card's name and SMs (`device.json`) and each kernel's runs (a kernel's directory of `FILES`), into `out`."""
    missing = sorted(set(KERNELS) - set(a.work))
    if missing:
        raise SystemExit(f"record: no --work KERNEL=FILE for {', '.join(missing)}")
    kernels_bin, ncu = (str(Path(p).resolve()) for p in (a.kernels_bin, a.ncu))
    out.mkdir(parents=True, exist_ok=True)
    device = json.loads(subprocess.run([kernels_bin, "device"], check=True, capture_output=True, text=True).stdout)
    (out / "device.json").write_text(json.dumps(device) + "\n")
    metrics = sorted(set(floor.metrics()) | set(ELAPSED))
    os.environ["CUDA_HOME"] = str(Path(ncu).parent)
    for name, place in KERNELS.items():
        there = out / name
        there.mkdir(exist_ok=True)
        stamped, profiled = tmp / f"{name}.stamps", tmp / f"{name}.profile"
        warpline("run", "--stamps", "--place", place, "-o", str(stamped), "--", kernels_bin, name)
        warpline("run", "--profile", ",".join([SECTION, *metrics, f"clock-control={a.clock_control}"]), "--place", place,
                 "-o", str(profiled), "--", kernels_bin, name)
        shutil.copy(stamped / "run.manifest.json", there / "run.manifest.json")
        shutil.copy(profiled / "details.csv", there / "counters.csv")
        (there / "parameters.json").write_text(json.dumps({"ctas": device["sms"]}) + "\n")
        shutil.copyfile(a.work[name], there / "work.json")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="record", description=__doc__.split("\n\n")[0])
    ap.add_argument("--kernels-bin", required=True, help="the kernels' program (the target's own argument)")
    ap.add_argument("--ncu", required=True, help="the pinned Nsight Compute's `ncu` (the target's own argument)")
    ap.add_argument("--work", action="append", default=[], metavar="KERNEL=FILE",
                    help="a kernel's work declaration (the target's own arguments), kept with its run")
    ap.add_argument("--out", help="a directory for the runs (default: the checkout's fixtures)")
    ap.add_argument("--clock-control", choices=("base", "none"), default="base",
                    help="the profiler's: `none` where the card's clocks are not the profiler's to set (a rented card's)")
    ap.add_argument("--from", dest="recorded", help="a recording's directory (`--out`'s): written into the checkout's fixtures")
    a = ap.parse_args(argv)
    a.work = {k: Path(v) for k, v in (w.split("=", 1) for w in a.work)}
    checkout = os.environ.get("BUILD_WORKSPACE_DIRECTORY")
    #: a path given on the command line is the invoker's (`bazel run` starts the program in its runfiles)
    here = Path(os.environ.get("BUILD_WORKING_DIRECTORY", "."))
    if a.recorded:
        if not checkout:
            raise SystemExit("record: --from writes the checkout's fixtures: run it with `bazel run`")
        return written_from(here / a.recorded, Path(checkout))
    if not a.out and not checkout:
        raise SystemExit("record: give --out, or run it with `bazel run`")
    with tempfile.TemporaryDirectory() as tmp:
        out = here / a.out if a.out else Path(tmp) / "recorded"
        record(a, out, Path(tmp))
        if not a.out:
            return written_from(out, Path(checkout))
    print(f"wrote {out}: {', '.join(KERNELS)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
