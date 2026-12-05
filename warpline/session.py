"""THE SESSION, `warpline session SPEC -o DIR`: one piece of work's VARIANTS run one after another in one place and merged into one
view (docs/guides/run-layer.md#a-session). The variants are the user's promise that they are one kernel: the plain build, its
stamped builds (coarse marks, a detail stamp for one phase), each run plain, stamped, profiled or stamped and profiled. Each
variant is one run (`run.run`, the instruments the modules give), its run manifest written beside it; then the set the recorder
merges (`SESSION_MERGE`: the promise checked, the stamped variants merged, the samples laid under the stamps).

THE SPEC, `warpline-session/1`:

    {"format": "warpline-session/1", "kernel": "<the kernel's name, as --place takes it>",
     "variants": [{"name": "plain", "plain": true, "command": ["./task", "plain"],
                   "profile": ["PmSampling,PmSampling_WarpStates"]},
                  {"name": "coarse", "command": ["./task", "coarse"], "stamps": true}]}

The spec's `reps` (default 1) is how many times each variant's task runs its call back to back in the profiler's region,
handed to it as `WARPLINE_REPS`: a stamped task writes a record a repetition, a profiled one leaves a sampled page a launch,
and the recorder overlays every repetition of every variant (`SESSION_MERGE`). A variant: its `name` (a directory name),
`command` (run in the directory the session was started in), at least one instrument
(`stamps`, `profile`: the specs `run --profile` takes), optionally `regions` and `lines` (given together, with `profile`: the
profile's samples grouped into the kernel's regions in its run manifest) and `launch` (the launch of the kernel its run manifest
is of). Exactly one variant is `plain`. Paths are the caller's, relative to where the session was started.

THE DIRECTORY `DIR`: a variant's run in `DIR/<name>/` (its records, the profiler's pages, `run.manifest.json`), the set's manifest
`DIR/set.manifest.json` (the recorder's variant set: each variant's one record and its raw sampled pages), and what the merge
writes. A failed variant fails the session: nothing is merged from a session whose work did not all run.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import run as run_mod

FORMAT = "warpline-session/1"
#: where the session writes the variant set's manifest in its directory
SET_MANIFEST = "set.manifest.json"
_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")


class SessionError(ValueError):
    """A session that cannot be read, run or collected, in words."""


@dataclass(frozen=True)
class Variant:
    name: str
    command: tuple[str, ...]
    plain: bool = False
    stamps: bool = False
    profile: tuple[str, ...] = ()
    regions: str | None = None
    lines: str | None = None
    launch: int | None = None


#: the variable a kernel's task reads its repetitions from: it runs its call that many times back to back in the profiler's
#: region, and a stamped task writes a record a repetition
REPS = "WARPLINE_REPS"


@dataclass(frozen=True)
class Spec:
    kernel: str
    variants: tuple[Variant, ...] = field(default_factory=tuple)
    reps: int = 1


def read_spec(text: str) -> Spec:
    """The session's spec from its JSON text, refused in words where it is not one."""
    try:
        doc = json.loads(text)
    except ValueError as e:
        raise SessionError(f"the spec is not JSON ({e})") from e
    if not isinstance(doc, dict) or doc.get("format") != FORMAT:
        raise SessionError(f"the spec's format is {FORMAT!r}")
    kernel, given = doc.get("kernel"), doc.get("variants")
    if not isinstance(kernel, str) or not kernel:
        raise SessionError("the spec names its kernel (`kernel`, as `run --place` takes it)")
    if not isinstance(given, list) or not given:
        raise SessionError("the spec lists its variants (`variants`)")
    reps = doc.get("reps", 1)
    if not isinstance(reps, int) or reps < 1:
        raise SessionError(f"the spec's `reps` is a count of at least 1, not {reps!r}")
    variants = tuple(_variant(v) for v in given)
    names = [v.name for v in variants]
    if len(set(names)) != len(names):
        raise SessionError(f"two variants share a name: {sorted(n for n in set(names) if names.count(n) > 1)}")
    if sum(v.plain for v in variants) != 1:
        raise SessionError("exactly one variant is plain (`plain: true`): the build the others promise to be")
    return Spec(kernel, variants, reps)


def _variant(v) -> Variant:
    if not isinstance(v, dict):
        raise SessionError(f"a variant is an object, not {v!r}")
    name = v.get("name")
    if not isinstance(name, str) or not _NAME.match(name):
        raise SessionError(f"a variant's name is a directory name (letters, digits, `_.-`), not {name!r}")
    unknown = set(v) - {"name", "command", "plain", "stamps", "profile", "regions", "lines", "launch"}
    if unknown:
        raise SessionError(f"variant {name}: unknown fields {sorted(unknown)}")
    command = v.get("command")
    if not isinstance(command, list) or not command or not all(isinstance(c, str) for c in command):
        raise SessionError(f"variant {name}: its command is a list of strings")
    profile = v.get("profile") or []
    if not isinstance(profile, list) or not all(isinstance(p, str) for p in profile):
        raise SessionError(f"variant {name}: its profile is a list of specs (as `run --profile` takes them)")
    stamps = bool(v.get("stamps", False))
    if not stamps and not profile:
        raise SessionError(f"variant {name}: a run takes an instrument (`stamps`, `profile`)")
    regions, lines = v.get("regions"), v.get("lines")
    if (regions is None) != (lines is None) or (regions is not None and not profile):
        raise SessionError(f"variant {name}: `regions` and `lines` are given together, with `profile`")
    launch = v.get("launch")
    if launch is not None and (not isinstance(launch, int) or launch < 0):
        raise SessionError(f"variant {name}: `launch` is a launch's index")
    return Variant(name, tuple(command), bool(v.get("plain", False)), stamps, tuple(profile), regions, lines, launch)


def set_manifest(spec: Spec, collected: dict[str, dict[str, run_mod.Collected]], out: Path) -> dict:
    """The recorder's variant set (`warpline set`'s manifest) of the session's runs: each variant's records, one a rep where it
    was stamped, and its raw sampled pages, one a launch where it was sampled; paths relative to `out`. A stamped variant that
    wrote no record is refused."""
    variants = []
    for v in spec.variants:
        got = collected[v.name]
        records = sorted(p for p in (got["--stamps"].paths if "--stamps" in got else ()))
        if v.stamps and not records:
            raise SessionError(f"variant {v.name}: its run wrote no record; a stamped variant writes one a rep")
        samples = sorted((p for p in (got["--profile"].beside if "--profile" in got else ()) if Path(p).name.startswith("raw.")),
                         key=lambda p: int(Path(p).name.split(".")[1]))
        variants.append({"name": v.name, "plain": v.plain,
                         "stamps": [os.path.relpath(r, out) for r in records] or None,
                         "samples": [os.path.relpath(p, out) for p in samples]})
    return {"kernel": spec.kernel, "variants": variants}


def run(spec: Spec, out: str, takes: dict[str, run_mod.Takes], write_manifest) -> tuple[Path, dict]:
    """Every variant of `spec` run once into `out/<name>` under the instruments it asks for (`takes`, the modules' `RUN_TAKES`),
    each one's run manifest written by `write_manifest(variant, run directory, collected)`; then the set's manifest written to
    `out/SET_MANIFEST`. Returns the session's directory and the set's manifest."""
    root = run_mod.directory(out)
    collected: dict[str, dict[str, run_mod.Collected]] = {}
    for v in spec.variants:
        asked = [(flag, values) for flag, values in (("--stamps", [] if v.stamps else None),
                                                     ("--profile", list(v.profile) if v.profile else None)) if values is not None]
        missing = [flag for flag, _ in asked if flag not in takes]
        if missing:
            raise SessionError(f"variant {v.name}: {', '.join(missing)} needs a module this installation has not got")
        try:
            os.environ[REPS] = str(spec.reps)
            where, got = run_mod.run(str(root / v.name), [(flag, takes[flag], values) for flag, values in asked], list(v.command))
        except run_mod.RunError as e:
            raise SessionError(f"variant {v.name}: {e}") from e
        collected[v.name] = got
        write_manifest(v, where, got)
    doc = set_manifest(spec, collected, root)
    (root / SET_MANIFEST).write_text(json.dumps(doc, indent=1) + "\n")
    return root, doc
