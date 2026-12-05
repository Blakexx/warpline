"""THE COMMON VERBS, in every command (`command.py`), whichever modules are present. Exit 0 when nothing is refused, 1 on a
refusal, 2 when an input, the declarations, notes, ledger or a manifest file is not usable.

- `warpline compare <manifest> [<manifest> ...] --declare FILE [--declare FILE ...]`: manifests, static or run, against the
  project's declarations (`declare.compare`): the one verdict. Several manifests are judged as one (a binary's manifest and its
  kernels' run manifests), and several declarations files are read as one (`declare.joined`: a floor's bound and the
  project's coverage and waivers).
- `warpline run-manifest [--record R]... [--profile CSV]... --place NAME [--launch I] [--regions FILE --lines LISTING] [-o FILE] [--text]`: the RUN MANIFEST
  of one launch of the kernel NAME (docs/specs/run/run-manifest.md), from what the modules present give: the recorder the figures of
  the record(s), the checker the profile rules' findings, counters and instances on a profiler's exports, of the kernel's
  I-th launch in them with `--launch`; with `--regions` and `--lines` (a regions file and the binary's line listing, given together),
  the profile's samples grouped into the kernel's regions (`regions`, docs/guides/run-layer.md). At least one input; an input whose
  module is absent is refused by name.
- `warpline run [--stamps] [--profile SPEC]... [--place NAME [--launch I]] -o DIR -- <command>`: the user's command run once,
  instrumented (`run.py`, docs/guides/run-layer.md): its records and the profiler's exports collected into DIR, and, with `--place`,
  the run manifest written there from them (`DIR/run.manifest.json`, by `run-manifest`'s code). At least one instrument; an
  instrument whose module is absent is refused by name.
- `warpline session SPEC -o DIR`: a SESSION of one piece of work (`session.py`, docs/guides/run-layer.md#a-session): its
  variants, the user's promise that they are one kernel (the plain build, its stamped builds; each run stamped, profiled or both),
  run one after another into DIR, each with its run manifest; then the set merged by the recorder (`SESSION_MERGE`).
- `warpline floor <work> --rates FILE|DEVICE --clock GHZ [--param NAME=VALUE]... [--parameters FILE] [--json] [-o FILE] [--bound FILE
  --factor F [--tolerance T] [--twin-tolerance T] [--kernel REGEX] [--figure launch/grid_ns|launch/ns|launch/cycles] [--reason TEXT]]`: a kernel's
  FLOOR (`floor.py`, docs/specs/floor/floor.md), its work (a declaration's file, or a work function `module.path:function` called with
  the kernel's descriptor, `--descriptor FILE`, and the cell the parameters make) over a card's rates (a rates table's file, a card's facts file, or a shipped card's name:
  `facts.rates_of`, docs/specs/facts/hardware-facts.md), at the SM clock `--clock` (the floor is a function of it: the chain's cycles, the
  device's nanoseconds and the clock they cross at are printed beside it), by phase, the stream that binds it and the
  counters it expects; with `--bound`, the declarations a run's manifests are judged by (`compare`): the time against the
  floor at each run's own clock, each counter (its band at `--clock`) and every stamped run's twin, written to FILE; with
  `--time NS --factor F`, a plain run's measured time at that clock judged against the floor (`floor.judge_time`): exit 1 when it
  is over F times the floor or under it.
- `warpline card-header <card> [--source TEXT] [-o FILE]`: a card's GENERATED FACTS HEADER (`pricing.header`,
  docs/specs/floor/floor.md#the-pricing-primitive): its facts and rates as the pricing primitive (`include/warpline/pricing.hpp`) reads
  them, a `constexpr` value callable on the host and the device.

A module gives what it can through its `cli`: `RUN_GIVES`, a flag of `run-manifest` to a function `(paths, place) ->
manifest.RunPart` (the `SELECTED` input's also takes `launch`, `--launch I`); `RUN_REGIONS`, `--regions` to a function `(profile paths,
regions file, listing, place[, launch]) -> manifest.RunPart`; `RUN_TAKES`, a flag of `run` to what it does with a run (`run.Takes`); `SESSION_MERGE`, `--stamps` to the function that merges a
session's variant set (`(set manifest, session directory) -> lines said`); and `rule_names(ledger)`, the rule
names a declaration may name (with the project's ledger, `--ledger`). This file imports neither module: it asks the modules the
command was assembled from (`args.modules`).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import checkers, declare, facts, floor as floor_mod, manifest as manifest_mod, pricing, run as run_mod
from . import session as session_mod

HEADING = "common: a run of a task, its manifest, a kernel's floor, and manifests judged against the project's declarations"
#: the inputs of the common verbs, each read by one module: a flag of an absent module is refused by name
NEEDS = {"--record": "recorder", "--profile": "checker", "--ledger": "checker", "--stamps": "recorder", "--regions": "checker"}
#: where `run` writes the run manifest in the run's directory
RUN_MANIFEST = "run.manifest.json"
#: what a run manifest says of an input not given
NOT_GIVEN = {"--record": "note: no record given: the run's figures are not measured",
             "--profile": "note: profile rules not run (no --profile)"}
#: the input `--launch` selects in: a profile holds every launch its region captured, a record is one launch's (the caller
#: gives that launch's record)
SELECTED = "--profile"
_USER_ERRORS = (declare.DeclarationError, checkers.CheckerError, manifest_mod.ManifestError, manifest_mod.InputError,
                run_mod.RunError, session_mod.SessionError, floor_mod.FloorError, facts.FactsError, pricing.PricingError, OSError)


class _Refused(Exception):
    """An input the command cannot take: an absent module's, or none at all."""


def _gathered(modules, name: str) -> dict:
    out = {}
    for m in modules:
        out.update(getattr(m, name, {}))
    return out


def _needs(flag: str) -> _Refused:
    return _Refused(f"{flag} needs the {NEEDS[flag]} module, which this installation does not have")


def _known_rules(a, manifests) -> list[str]:
    """The rule names a declaration may name: those of the modules present (with the project's ledger) and those the manifests
    hold."""
    found = [m.rule_names for m in a.modules if hasattr(m, "rule_names")]
    if getattr(a, "ledger", None) and not found:
        raise _needs("--ledger")
    return sorted({*declare.manifest_rules(manifests), *(n for names in found for n in names(getattr(a, "ledger", None)))})


def judge(a, manifests: list[manifest_mod.Manifest]) -> int:
    """Compare the manifests with the declarations (`a.declare`) and notes, print the result, and return the exit status."""
    names = _known_rules(a, manifests)
    given = a.declare if isinstance(a.declare, list) else [a.declare] if a.declare else []
    text = declare.joined([Path(f).read_text() for f in given], given) if given else '{"declarations": []}'
    declarations = declare.load_declarations(text, names)
    notes = declare.load_notes(text, names)
    if getattr(a, "notes", None):
        notes.update(declare.load_notes(Path(a.notes).read_text(), names))
    result = declare.compare(manifests, declarations, notes, checkers.load(text))
    for refusal in result.refusals:
        print("\n".join(refusal.lines()))
    for stale in result.stale:
        print(f"note: the declaration for {stale.rule} on {stale.kernel.pattern!r} names no kernel")
    if result.figures:
        print(f"{len(result.figures)} figure(s) of a bound rule, with no bound declared:")
        print("\n".join(result.figures))
    for line in result.stale_checks:
        print(line)
    for line in result.said:
        print(line)
    kernels = len({p.place for m in manifests for p in m.places if p.kernel})
    rules = len({name for m in manifests for p in m.places for name in p.rules})
    counted = [m.notices for m in manifests if m.notices is not None]
    extra = f", {sum(counted)} notice(s)" if counted else ""
    print(f"{kernels} kernel(s), {rules} rule(s){extra}: {len(result.refusals)} refusal(s)")
    return 1 if result.refusals else 0


def _fail(e: Exception) -> int:
    print(f"warpline: {e}", file=sys.stderr)
    return 2


def compare_manifests(a) -> int:
    """`compare`: manifest files against the declarations."""
    try:
        return judge(a, [manifest_mod.loads(Path(p).read_text()) for p in a.manifest_file])
    except (_Refused, *_USER_ERRORS) as e:
        return _fail(e)


def made_run_manifest(modules, given: dict[str, list[str]], place: str,
                      said: dict[str, tuple[str, ...]] | None = None, launch: int | None = None,
                      regions: tuple[str | None, str | None] = (None, None)) -> manifest_mod.Manifest:
    """The run manifest of the kernel `place` from the inputs given (`run-manifest`'s flags to their files), each read by the
    module that gives it, with the lines `said` of an input after its part (the profiler's version, from `run`); with
    `launch`, the profile read as the kernel's `launch`-th launch in it (`SELECTED`). `regions`: the regions file and the binary's
    line listing (`--regions`, `--lines`), given together, which group the profile's samples into the kernel's regions (the
    module's `RUN_REGIONS`; the profile's source page is the samples)."""
    if not any(given.values()):
        raise _Refused("a run manifest needs at least one input: --record (the stamps' record) or --profile "
                       "(a profiler's export)")
    if launch is not None and not given.get(SELECTED):
        raise _Refused(f"--launch selects a launch in a profile: give {SELECTED} (a record is one launch's: give that "
                       f"launch's record)")
    gives = _gathered(modules, "RUN_GIVES")
    for flag, paths in given.items():
        if paths and flag not in gives:
            raise _needs(flag)
    parts: list = []
    for flag in NOT_GIVEN:
        paths = given.get(flag) or []
        selected = {"launch": launch} if flag == SELECTED and launch is not None else {}
        parts += [gives[flag](paths, place, **selected) if paths else NOT_GIVEN[flag], *(said or {}).get(flag, ())]
    if any(regions):
        parts.append(_regions_part(modules, given.get(SELECTED) or [], regions, place, launch))
    return manifest_mod.run_manifest(place, parts)


def _regions_part(modules, profile: list[str], regions: tuple[str | None, str | None], place: str, launch: int | None):
    """The profile's samples grouped into the kernel's regions, by the module that reads the profile (`RUN_REGIONS`)."""
    if not all(regions):
        raise _Refused("--regions (the kernel's regions file) and --lines (the binary's line listing, `nvdisasm --print-line-info`) "
                       "are given together")
    if not profile:
        raise _Refused(f"--regions groups a profile's samples: give {SELECTED} (the source page)")
    gives = _gathered(modules, "RUN_REGIONS")
    if "--regions" not in gives:
        raise _needs("--regions")
    selected = {"launch": launch} if launch is not None else {}
    return gives["--regions"](profile, regions[0], regions[1], place, **selected)


def write_run_manifest(a) -> int:
    """`run-manifest`: the run manifest of the kernel `--place` from the inputs given, written to `-o FILE` (else stdout), or
    with `--text` every field as a line."""
    try:
        made = made_run_manifest(a.modules, {"--record": a.record or [], "--profile": a.profile or []}, a.place,
                                 launch=a.launch, regions=(a.regions, a.lines))
        text = (manifest_mod.report(made) or "no kernel\n") if a.text else manifest_mod.dumps(made)
        if a.out:
            Path(a.out).write_text(text)
        else:
            sys.stdout.write(text)
    except (_Refused, *_USER_ERRORS) as e:
        return _fail(e)
    return 0


def run_task(a) -> int:
    """`run`: the command run once under the instruments asked for, their files collected into `-o DIR`, and with `--place`
    the run manifest written there."""
    command = a.command[1:] if a.command[:1] == ["--"] else a.command
    asked = [(flag, values) for flag, values in (("--stamps", [] if a.stamps else None), ("--profile", a.profile))
             if values is not None]
    try:
        if not asked:
            raise _Refused("a run takes an instrument: --stamps (the task's records), --profile SPEC (the profiler), or both")
        if a.launch is not None and a.place is None:
            raise _Refused("--launch selects a launch of the kernel --place names: give --place")
        if (a.regions or a.lines) and (a.place is None or a.profile is None):
            raise _Refused("--regions and --lines group the profile's samples into the run manifest: give --profile and --place")
        takes = _gathered(a.modules, "RUN_TAKES")
        for flag, _ in asked:
            if flag not in takes:
                raise _needs(flag)
        out, collected = run_mod.run(a.out, [(flag, takes[flag], values) for flag, values in asked], command)
        for flag, got in collected.items():
            print(f"{flag}: {', '.join(os.path.relpath(p, out) for p in (*got.paths, *got.beside))}")
        given = {takes[flag].gives: list(got.paths) for flag, got in collected.items()}
        said = {takes[flag].gives: got.said for flag, got in collected.items()}
        if a.place is None:
            inputs = " ".join(f"{flag} {p}" for flag, paths in given.items() for p in paths)
            print(f"no --place: no run manifest written; it is `warpline run-manifest {inputs} --place NAME [--launch I]`")
            return 0
        path = out / RUN_MANIFEST
        path.write_text(manifest_mod.dumps(made_run_manifest(a.modules, given, a.place, said, a.launch, (a.regions, a.lines))))
        print(f"wrote {path}")
    except (_Refused, *_USER_ERRORS) as e:
        return _fail(e)
    return 0


def run_session(a) -> int:
    """`session`: every variant of the spec run once into `-o DIR`, each with its run manifest, and the set merged by the module
    that merges a set (`SESSION_MERGE`, the recorder's): the promise checked, the stamped variants merged, the samples laid under
    the stamps."""
    try:
        spec = session_mod.read_spec(Path(a.spec).read_text())
        takes = _gathered(a.modules, "RUN_TAKES")

        def write_manifest(v, where, got):
            #: a variant's run manifest is one launch's: with a record a rep, the first rep's (the overlay reads them all)
            given = {takes[flag].gives: list(c.paths)[:1] if flag == "--stamps" else list(c.paths) for flag, c in got.items()}
            said = {takes[flag].gives: c.said for flag, c in got.items()}
            made = made_run_manifest(a.modules, given, spec.kernel, said, v.launch, (v.regions, v.lines))
            (where / RUN_MANIFEST).write_text(manifest_mod.dumps(made))
            print(f"{v.name}: wrote {where / RUN_MANIFEST}")

        root, _ = session_mod.run(spec, a.out, takes, write_manifest)
        merge = _gathered(a.modules, "SESSION_MERGE").get("--stamps")
        if merge is None:
            print(f"wrote {root / session_mod.SET_MANIFEST}; no merge: the recorder module merges a set")
            return 0
        for line in merge(root / session_mod.SET_MANIFEST, root):
            print(line)
    except (_Refused, *_USER_ERRORS) as e:
        return _fail(e)
    return 0


def _given(a) -> dict:
    """The CELL given: a JSON object's fields (`--parameters`, a cell's description), then each `--param` (a number where its
    value reads as one, else the text). A work declaration's expressions read the numbers; a work function reads the whole."""
    given: dict = {}
    if a.parameters:
        try:
            doc = json.loads(Path(a.parameters).read_text())
        except ValueError as e:
            raise floor_mod.FloorError(f"{a.parameters}: not JSON ({e})") from e
        if not isinstance(doc, dict):
            raise floor_mod.FloorError(f"{a.parameters}: the parameters are a JSON object")
        given.update(doc)
    for item in a.param or []:
        name, sep, value = item.partition("=")
        if not sep or not name:
            raise floor_mod.FloorError(f"--param {item!r}: NAME=VALUE")
        try:
            given[name] = float(value)
        except ValueError:
            given[name] = value
    return given


def _descriptor(a) -> dict | None:
    """`--descriptor FILE`: the kernel's descriptor, a JSON object, the work function's first argument."""
    if not a.descriptor:
        return None
    try:
        doc = json.loads(Path(a.descriptor).read_text())
    except ValueError as e:
        raise floor_mod.FloorError(f"{a.descriptor}: not JSON ({e})") from e
    if not isinstance(doc, dict):
        raise floor_mod.FloorError(f"{a.descriptor}: the descriptor is a JSON object")
    return doc


def _card_of(given: str) -> facts.Card | None:
    """The card `--rates` names, where it names one (a card's facts file, or a shipped card): its facts place a footprint's
    CTAs (`floor.Work.footprint`); a rates table alone has none."""
    path = Path(given)
    if path.is_file():
        doc = json.loads(path.read_text())
        found = facts.load(path.read_text(), given) if isinstance(doc, dict) and doc.get("format") == facts.FORMAT else None
        return found if isinstance(found, facts.Card) else None
    return facts.card(given)


def write_floor(a) -> int:
    """`floor`: the floor of the work declared at the rates, printed (or `--json`); with `--bound`, the declarations written."""
    try:
        cell = _given(a)
        work = floor_mod.work_of(a.work, cell, _descriptor(a))
        result = floor_mod.floor(work, facts.rates_of(a.rates), cell, a.clock, _card_of(a.rates))
        if a.bound:
            kernel = a.kernel or work.kernel
            if not kernel:
                raise floor_mod.FloorError("--bound needs the kernel's pattern: --kernel, or the declaration's `kernel`")
            if a.factor is None:
                raise floor_mod.FloorError("--bound needs --factor, the project's (1.15: within 15% of the floor)")
            decl = floor_mod.declarations(result, kernel, a.factor, a.figure, a.reason or "", a.tolerance, a.twin_tolerance)
            Path(a.bound).write_text(json.dumps(decl, indent=1) + "\n")
        verdict = None
        if a.time is not None:
            if a.factor is None:
                raise floor_mod.FloorError("--time needs --factor, the project's (1.3: within 30% of the floor)")
            verdict = floor_mod.judge_time(result, a.time, a.factor)
        if a.json:
            data = floor_mod.to_data(result)
            if verdict:
                data["time"] = {"ns": a.time, "factor": a.factor, "within": verdict[0], "said": verdict[1]}
            text = json.dumps(data, indent=1) + "\n"
        else:
            text = floor_mod.report(result) + (verdict[1] + "\n" if verdict else "")
        if a.out:
            Path(a.out).write_text(text)
        else:
            sys.stdout.write(text)
        if verdict and not verdict[0]:
            return 1
    except (_Refused, *_USER_ERRORS) as e:
        return _fail(e)
    return 0


def write_card_header(a) -> int:
    """`card-header`: a card's GENERATED FACTS HEADER (`pricing.header`): its facts and rates as the pricing primitive reads
    them, on the host or the device."""
    try:
        path = Path(a.card)
        if path.is_file():
            doc = json.loads(path.read_text())
            given = facts.load(path.read_text(), a.card) if doc.get("format") == facts.FORMAT else facts.rates_from(doc)
        else:
            given = facts.card(a.card)
        text = pricing.header(given, a.source or a.card)
        if a.out:
            Path(a.out).write_text(text)
        else:
            sys.stdout.write(text)
    except (_Refused, *_USER_ERRORS, ValueError) as e:
        return _fail(e)
    return 0


def execute(a) -> int:
    return a.fn(a)


def register(sub) -> None:
    cp = sub.add_parser("compare", help="MANIFEST files (a static one, run ones) against the project's declarations: the "
                                        "refusals (exit 1)")
    cp.add_argument("manifest_file", metavar="manifest", nargs="+",
                    help="a manifest file (`warpline manifest`, `warpline run-manifest`); several are judged as one")
    cp.add_argument("--declare", metavar="FILE", required=True, action="append",
                    help="the project's declarations (JSON); repeated, the files are read as one (`declare.joined`)")
    cp.add_argument("--notes", metavar="FILE", help="the project's notes per rule, printed after a refusal's fix")
    cp.add_argument("--ledger", metavar="FILE", help="the project's notice ledger, for the rule names its rows count under "
                                                     "(the checker's)")
    cp.set_defaults(fn=compare_manifests)
    rm = sub.add_parser("run-manifest", help="the RUN MANIFEST of one run of a kernel: the record's figures and the profile "
                                             "rules' findings, as JSON (--text: every field, a line each)")
    rm.add_argument("--record", metavar="R", action="append",
                    help="a record the stamps wrote (the recorder's); repeat for several records of one run (a detail each)")
    rm.add_argument("--profile", metavar="CSV", action="append",
                    help="a Nsight Compute export (`--page details --csv`, or `--page source --print-source sass --csv`; "
                         "the checker's); repeat for both pages")
    rm.add_argument("--place", metavar="NAME", required=True,
                    help="the kernel the run is of: its demangled name, the static manifest's place (`sample::tile()`)")
    rm.add_argument("--launch", metavar="I", type=int,
                    help="the kernel's I-th launch in the profile (0 the first, in the order its regions captured them): "
                         "its counters, instances and rules alone (a profile of several launches writes no counters without it)")
    rm.add_argument("--regions", metavar="FILE",
                    help="the kernel's regions (`warpline-regions/1`, docs/guides/run-layer.md): the profile's samples grouped into "
                         "them, written as the run manifest's `regions` (the checker's; with --lines)")
    rm.add_argument("--lines", metavar="LISTING",
                    help="with --regions: the binary's disassembly with source-line marks (`nvdisasm --print-line-info` of its cubin, "
                         "built with `--generate-line-info`)")
    rm.add_argument("-o", "--out", metavar="FILE", help="write the run manifest here (default: stdout)")
    rm.add_argument("--text", action="store_true", help="print every field as `path = value` (what a bound or coverage names)")
    rm.set_defaults(fn=write_run_manifest)
    rn = sub.add_parser("run", help="a RUN of the task: the command run once, stamped, profiled or both, its records and the "
                                    "profiler's exports collected into a directory, with the run manifest (--place)")
    rn.add_argument("--stamps", action="store_true",
                    help="collect the records the task writes (the recorder's): `Record::write_to_run` in the task")
    rn.add_argument("--profile", metavar="SPEC", action="append",
                    help="run the task under Nsight Compute, limited to its marked regions (the checker's): a comma list of "
                         "section identifiers and metrics (an item with `__` is a metric) and at most one "
                         "`clock-control=base|none` (the profiler's --clock-control); repeat to add")
    rn.add_argument("--place", metavar="NAME",
                    help="the kernel the run is of (its demangled name): write DIR/run.manifest.json")
    rn.add_argument("--launch", metavar="I", type=int,
                    help="with --place: the kernel's I-th launch in the profile, as `run-manifest --launch` reads it")
    rn.add_argument("--regions", metavar="FILE",
                    help="the kernel's regions (`warpline-regions/1`, docs/guides/run-layer.md): the profile's samples grouped into "
                         "them, written as the run manifest's `regions` (the checker's; with --lines)")
    rn.add_argument("--lines", metavar="LISTING",
                    help="with --regions: the binary's disassembly with source-line marks (`nvdisasm --print-line-info` of its cubin, "
                         "built with `--generate-line-info`)")
    rn.add_argument("-o", "--out", metavar="DIR", required=True, help="the run's directory: made, refused when not empty")
    rn.add_argument("command", nargs=argparse.REMAINDER, help="after `--`: the task's command and its arguments")
    rn.set_defaults(fn=run_task)
    se = sub.add_parser("session", help="a SESSION of one piece of work: its variants (plain, stamped, profiled) run one after "
                                        "another, each with its run manifest, and merged into one view (docs/guides/run-layer.md)")
    se.add_argument("spec", help="the session's spec (`warpline-session/1`): the kernel and its variants")
    se.add_argument("-o", "--out", metavar="DIR", required=True, help="the session's directory: made, refused when not empty")
    se.set_defaults(fn=run_session)
    fl = sub.add_parser("floor", help="a kernel's FLOOR: its declared work over a device's measured rates, by phase, the "
                                      "stream that binds (--bound: the declarations a run manifest is judged by)")
    fl.add_argument("work", help="the kernel's work: a declaration's file (`warpline-work/1`, docs/specs/floor/floor.md), or a work "
                                 "function `module.path:function` called with the descriptor and the cell")
    fl.add_argument("--rates", metavar="FILE|DEVICE", required=True,
                    help="the card's rates: a rates table's file (`warpline-rates/2`, the probes'), a card's facts file "
                         f"(`warpline-facts/1` with its rates), or a shipped card's name ({', '.join(facts.cards()) or 'none'})")
    fl.add_argument("--clock", metavar="GHZ", type=float, required=True,
                    help="the SM clock the floor is asked at, GHz (a run's own: its manifest's launch/clock_ghz; the bound "
                         "judges each run at its own, and this clock prices the counters' bands)")
    fl.add_argument("--param", metavar="NAME=VALUE", action="append", help="a field of the cell (a number where it reads as one)")
    fl.add_argument("--parameters", metavar="FILE", help="the cell, a JSON object (the --param fields after it)")
    fl.add_argument("--descriptor", metavar="FILE", help="the kernel's descriptor, a JSON object: a work function's first "
                                                         "argument, beside the cell (default {})")
    fl.add_argument("--json", action="store_true", help="the floor as data")
    fl.add_argument("-o", "--out", metavar="FILE", help="write the floor (text, or --json) here (default: stdout)")
    fl.add_argument("--bound", metavar="FILE", help="write the bound declarations here (`compare` judges a run manifest by them)")
    fl.add_argument("--factor", type=float, help="the bound's factor over the floor, the project's (1.15)")
    fl.add_argument("--time", type=float, metavar="NS",
                    help="a MEASURED TIME, ns: a plain run's launch at the clock --clock gives, judged within --factor of the "
                         "floor and not under it (exit 1 when not)")
    fl.add_argument("--tolerance", type=float, default=floor_mod.TOLERANCE,
                    help="the counters' band, a share of the floor priced at each stream's rate "
                         f"(default {floor_mod.TOLERANCE})")
    fl.add_argument("--twin-tolerance", type=float, default=floor_mod.TWIN,
                    help="the twin's band: every stamped run's time within this share of its plain twin's "
                         f"(default {floor_mod.TWIN})")
    fl.add_argument("--kernel", metavar="REGEX", help="the kernel the bound names (default: the declaration's `kernel`)")
    fl.add_argument("--figure", default="launch/grid_ns", choices=floor_mod.FIGURES,
                    help="the run manifest's figure the bound is on (default launch/grid_ns: every scope's launch at once)")
    fl.add_argument("--reason", metavar="TEXT", help="the project's words, written after the floor's in each bound's reason")
    fl.set_defaults(fn=write_floor)
    ch = sub.add_parser("card-header", help="a card's GENERATED FACTS HEADER: its facts and rates as the pricing primitive "
                                            "(include/warpline/pricing.hpp) reads them, on the host or the device")
    ch.add_argument("card", help="a card's facts file (`warpline-facts/1`), a rates table, or a shipped card's name "
                                 f"({', '.join(facts.cards()) or 'none'})")
    ch.add_argument("--source", metavar="TEXT", help="the name the header's first line gives its source (default: CARD)")
    ch.add_argument("-o", "--out", metavar="FILE", help="write the header here (default: stdout)")
    ch.set_defaults(fn=write_card_header)
