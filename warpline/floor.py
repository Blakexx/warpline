"""THE FLOOR: a kernel's lower bound from its work and a card's rates (docs/specs/floor/floor.md). The WORK is the design's model of a CTA
as a black box, by phase: what crosses it at each memory level and the compute the design requires, a function of the cell
(a work function `module:function`, `work_of`, or a declaration's file whose expressions read the cell's numbers). The RATES
are a table the probes wrote on a card (`probes/`), or one hand-written from a spec, its `source` saying which, read by the
hardware facts (`warpline.facts`, docs/specs/facts/hardware-facts.md: the table's form, its streams and their scopes, and the shipped cards' measured
tables, `facts.rates_of`). Nothing here predicts a time: a floor is what the
work cannot take less than, each stream's work over its rate, and the stream that binds it; and the work is held against
what the hardware counted (`COUNTERS`, `expected`), so a wrong work function is refused on every profiled run.

    {"format": "warpline-work/1", "kernel": "^stream_read\\\\(", "parameters": ["ctas"],
     "phases": [{"role": "reader", "phase": "read",
                 "work": {"hbm": {"read": "ctas * 8388608"}, "issue": {"global": "ctas * 16384"}}}],
     "overlap": [], "serial": {}}

    {"format": "warpline-rates/2", "device": "NVIDIA H100 80GB HBM3", "sms": 132,
     "source": {"kind": "measured", "card": "NVIDIA H100 80GB HBM3", "probe": "<the probe's commit>"},
     "rows": [{"stream": "hbm.read", "rate": 3228.0, "probe": "...", "check": "..."},
              {"stream": "tensor", "shape": "m16n8k16", "dtype": "f16.f32", "rate": 0.66, ...}, ...]}

- WORK, a phase's, the whole launch's: `hbm` (`read`, `write`: bytes), `l2` (a list of `{"pattern": "own" | "shared",
  "bytes": B}`, a shared one with its `footprint`, the bytes every CTA reads from), `shared` (`read`, `write`: bytes),
  `tensor` (a list of `{"shape": "m16n8k16", "dtype": "f16.f32", "count": N}`, warp-level MMA instructions), `issue` (warp
  instructions by the checker's instruction classes, spelled as a loop's `class/<name>` figures: `integer_address`,
  `float`, ...). Every value is a number or an expression over the declaration's `parameters` (`_parse`: numbers, names,
  + - * / // % **, min, max, ceil, floor), whose values are given to `floor`. The launch's SMs are `sms` (an expression;
  the table's by default) and its work spreads evenly over them.
- A RATE ROW prices one STREAM: `hbm.read`, `hbm.write`, `hbm` (a copy's: both), `l2.own`, `l2.shared` (at its
  `footprint`), `shared.read`, `shared.write`, `shared` (both), `tensor` (its `shape` and `dtype`), `issue` (every class),
  `issue.<class>` (the unkeyed `issue` row prices the MMAs too: an MMA is a warp instruction issued); `rate` is in the
  stream's canonical unit (bytes, MMA instructions, warp instructions: an SM's own stream's a cycle an SM, a device's a
  nanosecond, its `sms` SMs at once), measured on `sms` SMs (the table's by default). A quantity of work
  is priced by every row whose stream covers it (the facts' schema, `covers`); a shared L2 quantity at footprint F by the shared row of the
  largest footprint at most F (a smaller footprint reads no slower). A row that covers two quantities (`hbm`, `shared`)
  prices their sum at the best of its own rate and its parts' (a copy streams slower than a read: a read priced at the
  copy's rate would be bounded too high). Work no row prices is refused: a stream with no probe is a gap, never a zero.
- TWO KINDS OF STREAM, the stream's `scope` in the facts' schema (the L2's as its card measured it). An SM's OWN (`shared`,
  `tensor`, `issue`): its rate is the SM's a cycle, so its time is in cycles, and in nanoseconds at the SM clock. A
  DEVICE's (`hbm`; the L2 until its card measures it), every SM's at once: its rate is a nanosecond's, so its time is in
  nanoseconds, whatever the SM clock. A ROW THAT DEPENDS ON ITS SITUATION is a list of points (warpline.facts: each its
  rate at the clock its launches ran at and, a tensor row's, the warpgroups issuing at once and whether its steps form a
  chain), its rate at a clock the faster of its two nearest points of each situation the quantity's matches (a tensor
  quantity's declared `warpgroups` and `chain`; none declared, any), the fastest of those. THE FLOOR IS A FUNCTION OF
  THE SM CLOCK `f` (`floor(..., clock_ghz)`): on each stretch of the clock where every row's rate is one (`Piece`), the SMs'
  chain's cycles C and the device's nanoseconds N are fixed, the launch's floor at `f` is max(C / f, N), and the CROSSOVER
  clock C / N (`Result.crossover_ghz`) is where the binding stream changes: below it an SM's own stream binds, above it the
  device's. A run is judged at its own clock (its run manifest's `launch/clock_ghz`, its first scope's cycles
  over its nanoseconds: the `floor` check, `checkers.py`).
- A PHASE'S FLOOR is the largest, over the rows that price its work, of the work over the rate times the SMs: its BINDING
  row the largest in nanoseconds. Phases run IN SEQUENCE in the declaration's order on each SM, except an OVERLAP set
  (`overlap`, a list of lists of `role/phase` keys) that runs at once: its floor is the largest, over the rows, of its
  members' summed work on the row (the largest member's where the members' streams differ; more where two share one),
  placed at its first member. THE LAUNCH FLOOR is the larger of the SM's CHAIN, the groups' floors on the SMs' own streams
  summed, and each DEVICE stream's work over the whole launch at its rate: the CTAs need not pass a phase together, so a
  device stream one SM leaves idle another may fill (measured: the `serial` test kernel, docs/specs/floor/floor.md#the-floors-tests). Its
  binding row is the larger term's. A phase the design runs alone, proven serial, is `serial` with its reason: no
  overlapped form exists within the resources. It is priced like any other.
- THE BOUND (`declarations`): the floor times a project's factor, as the `floor` declarations the checkers read
  (`checkers.py`) on a run manifest's figure (`launch/grid_ns`, every scope's launch at once; or the first scope's
  `launch/ns` or `launch/cycles`), each the floor's pieces evaluated at the run's own clock: `at_most` the factor (the
  target) and `at_least` 1 (a run under its floor refutes the rates or the work declared), the kernel `present`, and the
  `idle` check: every phase the run manifest
  measures is one the binding stream's family is busy in (the binding at the clock the floor was asked at), directly or by
  a declared overlap, or is declared serial; and THE COUNTERS' BOUNDS, each counted stream's metric on a profiled run's
  manifest (`counters/<metric>`) within its BAND about the work's count, `tolerance` of the floor at the stream's rate, at
  the clock the floor was asked at (`expected`): above, UNDER-DECLARED; below, OVER-DECLARED;
  and THE TWIN (`twin`): a stamped run manifest's time is within `twin` of its plain twin's (`checkers.py`), or its launch
  and phases judge nothing (a stamped kernel that much slower or faster is another kernel).
"""
from __future__ import annotations

import ast
import importlib
import json
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

from .facts import SCHEMA, FactsError, Rate, Rates

WORK_FORMAT = "warpline-work/1"
#: the work a phase may declare, by kind
WORK_KINDS = ("hbm", "l2", "shared", "tensor", "issue")
#: an issue class: the checker's instruction class spelled as a manifest's `class/<name>` (`select/compare` -> `select_compare`)
_CLASS = re.compile(r"^[a-z][a-z_]*$")
#: what an EXPRESSION may hold: numbers, the declaration's parameters, + - * / // % **, parentheses and these functions
FUNCTIONS = {"min": min, "max": max, "ceil": math.ceil, "floor": math.floor}
_OPERATORS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
              ast.Div: lambda a, b: a / b, ast.FloorDiv: lambda a, b: a // b, ast.Mod: lambda a, b: a % b,
              ast.Pow: lambda a, b: a ** b}
#: a work function's name: `module.path:function`
_FUNCTION = re.compile(r"^[A-Za-z_][\w.]*:[A-Za-z_][\w.]*$")
#: the run figures a bound may be written on: the grid's span in nanoseconds (every scope's launch edges: the work declared
#: is the launch's), the first scope's in nanoseconds, or in cycles
FIGURES = ("launch/grid_ns", "launch/ns", "launch/cycles")
#: the counters' band by default: a counted stream's count may differ from its work's by this share of the floor, priced at
#: the stream's own rate (`expected`)
TOLERANCE = 0.05
#: the twin's band by default: a stamped run's time over its plain twin's within this share of 1 (coarse stamps, a launch's
#: edges and a phase's starts, cost 3-4% of a window: docs/guides/stamping.md#5-coarse-first-then-one-detail-merged-on-anchors)
TWIN = 0.05


class FloorError(ValueError):
    """A work declaration, a rates table or a parameter that is not usable, in words."""


# ------------------------------------------------------------------------------------------------ expressions

def _names(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and n.id not in FUNCTIONS}


def _parse(text: str, where: str) -> ast.Expression:
    """An expression's tree, refused unless every node is one `EXPRESSION` admits."""
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as e:
        raise FloorError(f"{where}: {text!r} is not an expression ({e.msg})") from e
    for node in ast.walk(tree):
        ok = isinstance(node, (ast.Expression, ast.BinOp, ast.UnaryOp, ast.USub, ast.UAdd, ast.Name, ast.Load, ast.Call,
                               *_OPERATORS))
        ok = ok or (isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool))
        if isinstance(node, ast.Call):
            ok = isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS and not node.keywords
        if not ok:
            raise FloorError(f"{where}: {text!r} holds {type(node).__name__}: an expression is numbers, the declared "
                             f"parameters, + - * / // % **, parentheses and {', '.join(FUNCTIONS)}")
    return tree


def _value(node: ast.AST, values: dict[str, float]):
    if isinstance(node, ast.Expression):
        return _value(node.body, values)
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return values[node.id]
    if isinstance(node, ast.UnaryOp):
        v = _value(node.operand, values)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.BinOp):
        return _OPERATORS[type(node.op)](_value(node.left, values), _value(node.right, values))
    return FUNCTIONS[node.func.id](*(_value(a, values) for a in node.args))


@dataclass(frozen=True)
class Amount:
    """An amount of work as declared: a number, or an expression's text and tree over the parameters."""
    text: str
    tree: ast.Expression | None = None
    number: float | None = None

    def of(self, values: dict[str, float], where: str) -> float:
        if self.tree is None:
            return self.number
        try:
            v = _value(self.tree, values)
        except (ZeroDivisionError, OverflowError, ValueError, TypeError) as e:
            raise FloorError(f"{where}: {self.text!r} cannot be evaluated ({e})") from e
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
            raise FloorError(f"{where}: {self.text!r} is {v}: work is a finite number, 0 or more")
        return float(v)


def _amount(value, where: str, parameters: tuple[str, ...]) -> Amount:
    if isinstance(value, bool):
        raise FloorError(f"{where}: work is a number or an expression, not {value!r}")
    if isinstance(value, (int, float)):
        if not math.isfinite(value) or value < 0:
            raise FloorError(f"{where}: work is a finite number, 0 or more, not {value!r}")
        return Amount(repr(value), None, float(value))
    if not isinstance(value, str) or not value.strip():
        raise FloorError(f"{where}: work is a number or an expression, not {value!r}")
    tree = _parse(value, where)
    unknown = sorted(_names(tree) - set(parameters))
    if unknown:
        raise FloorError(f"{where}: {value!r} names {', '.join(unknown)}, which the declaration's parameters do not "
                         f"({', '.join(parameters) or 'none'})")
    return Amount(value, tree)


# ------------------------------------------------------------------------------------------------ the work

@dataclass(frozen=True)
class Quantity:
    """One quantity of a phase's work: `kind` (`hbm.read`, `l2.own`, `l2.shared`, `shared.read`, `tensor`, `issue`, ...),
    the key that tells two quantities of a kind apart (an L2 footprint, a tensor shape and dtype, an issue class) and the
    amount."""
    kind: str
    key: tuple = ()
    amount: Amount = Amount("0", None, 0.0)
    #: THE SITUATION it runs in, `(name, value)` pairs (a tensor quantity's `warpgroups` issuing at once and whether its
    #: steps form a `chain`): its rows price it at the points that match (docs/specs/floor/floor.md#points-by-situation);
    #: none declared, at the fastest of every situation's
    situation: tuple = ()

    @property
    def label(self) -> str:
        if self.kind == "l2.shared":
            return f"l2.shared@{self.key[0]}"
        if self.kind == "tensor":
            return f"tensor {self.key[0]} {self.key[1]}"
        if self.kind == "issue":
            return f"issue.{self.key[0]}"
        return self.kind


@dataclass(frozen=True)
class Phase:
    role: str
    phase: str
    work: tuple[Quantity, ...]

    @property
    def key(self) -> str:
        return f"{self.role}/{self.phase}"


@dataclass(frozen=True)
class Work:
    """A kernel's declared work: its phases in order, the overlap sets, the serial phases with their reasons, the parameters
    its expressions read and, where it gives one, the kernel pattern its bound names."""
    phases: tuple[Phase, ...]
    overlap: tuple[tuple[str, ...], ...] = ()
    serial: dict[str, str] = field(default_factory=dict)
    parameters: tuple[str, ...] = ()
    kernel: str | None = None
    sms: Amount | None = None


def _mapping(node, where: str, keys: tuple[str, ...]) -> dict:
    if not isinstance(node, dict):
        raise FloorError(f"{where}: an object of {', '.join(keys)}")
    extra = sorted(set(node) - set(keys))
    if extra:
        raise FloorError(f"{where}: {', '.join(extra)} is not one of {', '.join(keys)}")
    return node


def _quantities(work, where: str, parameters) -> list[Quantity]:
    out = []
    work = _mapping(work, where, WORK_KINDS)
    for kind in ("hbm", "shared"):
        for way, value in _mapping(work.get(kind, {}), f"{where}/{kind}", ("read", "write")).items():
            out.append(Quantity(f"{kind}.{way}", (), _amount(value, f"{where}/{kind}/{way}", parameters)))
    for i, item in enumerate(work.get("l2", [])):
        at = f"{where}/l2/{i}"
        pattern = item.get("pattern") if isinstance(item, dict) else None
        if pattern == "own":
            _mapping(item, at, ("pattern", "bytes"))
            out.append(Quantity("l2.own", (), _amount(item.get("bytes"), f"{at}/bytes", parameters)))
        elif pattern == "shared":
            _mapping(item, at, ("pattern", "footprint", "bytes"))
            footprint = item.get("footprint")
            if isinstance(footprint, bool) or not isinstance(footprint, int) or footprint <= 0:
                raise FloorError(f"{at}: a shared pattern's footprint is the bytes every CTA reads from, a count above 0")
            out.append(Quantity("l2.shared", (footprint,), _amount(item.get("bytes"), f"{at}/bytes", parameters)))
        else:
            raise FloorError(f"{at}: an L2 quantity is {{\"pattern\": \"own\" | \"shared\", ...}}")
    for i, item in enumerate(work.get("tensor", [])):
        at = f"{where}/tensor/{i}"
        item = _mapping(item, at, ("shape", "dtype", "count", *SCHEMA.streams["tensor"].situated_by))
        if not all(isinstance(item.get(k), str) and item[k] for k in ("shape", "dtype")):
            raise FloorError(f"{at}: a tensor quantity names its shape and dtype (`m16n8k16`, `f16.f32`)")
        out.append(Quantity("tensor", (item["shape"], item["dtype"]), _amount(item.get("count"), f"{at}/count", parameters),
                            _situation(item, "tensor", at)))
    issue = work.get("issue", {})
    if not isinstance(issue, dict):
        raise FloorError(f"{where}/issue: an object of instruction classes to warp instructions")
    for klass, value in issue.items():
        if not _CLASS.match(klass):
            raise FloorError(f"{where}/issue: {klass!r} is not a class as a manifest spells it (`integer_address`)")
        if klass == "tensor":
            raise FloorError(f"{where}/issue: the MMAs are the `tensor` kind, which the issue stream counts too: an issue "
                             f"class `tensor` would count them twice")
        out.append(Quantity("issue", (klass,), _amount(value, f"{where}/issue/{klass}", parameters)))
    return out


def _situation(item: dict, stream: str, where: str) -> tuple:
    """The situation a quantity declares (the keys of its stream's `situated_by` it states, each of its schema type), in name
    order."""
    out = []
    for k in sorted(k for k in SCHEMA.streams[stream].situated_by if k in item):
        v = item[k]
        ok = isinstance(v, bool) if SCHEMA.situations[k].type == "flag" else \
            (isinstance(v, int) and not isinstance(v, bool) and v > 0)
        if not ok:
            raise FloorError(f"{where}/{k}: {'true or false' if SCHEMA.situations[k].type == 'flag' else 'a count above 0'}, "
                             f"not {v!r} ({SCHEMA.situations[k].doc})")
        out.append((k, v))
    return tuple(out)


def load_work(text) -> Work:
    """The work declaration of a JSON text, or of the object a work function returned (`warpline-work/1`), validated: the
    format, each phase's role, phase and work, every expression over the declared parameters, the overlap sets (disjoint, of
    declared phases, two or more each) and the serial phases (declared ones, each with a reason)."""
    if isinstance(text, str):
        try:
            doc = json.loads(text)
        except ValueError as e:
            raise FloorError(f"work: not JSON ({e})") from e
    else:
        doc = text
    if not isinstance(doc, dict) or doc.get("format") != WORK_FORMAT:
        raise FloorError(f"work: not a work declaration (format {WORK_FORMAT!r})")
    _mapping(doc, "work", ("format", "kernel", "parameters", "sms", "phases", "overlap", "serial", "about"))
    parameters = doc.get("parameters", [])
    if not isinstance(parameters, list) or not all(isinstance(p, str) and p.isidentifier() and p not in FUNCTIONS
                                                   for p in parameters):
        raise FloorError("work: parameters are a list of names")
    parameters = tuple(parameters)
    kernel = doc.get("kernel")
    if kernel is not None:
        try:
            re.compile(kernel)
        except (re.error, TypeError) as e:
            raise FloorError(f"work: kernel is not a regex ({e})") from e
    phases = []
    for i, p in enumerate(doc.get("phases") or []):
        where = f"work: phase {i}"
        p = _mapping(p, where, ("role", "phase", "work", "about"))
        if not all(isinstance(p.get(k), str) and p[k] and "/" not in p[k] for k in ("role", "phase")):
            raise FloorError(f"{where}: needs a role and a phase, names without `/` (the run manifest's `roles/<role>/phases/<phase>`)")
        phases.append(Phase(p["role"], p["phase"], tuple(_quantities(p.get("work", {}), f"work: {p['role']}/{p['phase']}",
                                                                      parameters))))
    if not phases:
        raise FloorError("work: no phases: a work declaration has at least one")
    keys = [p.key for p in phases]
    if len(set(keys)) != len(keys):
        raise FloorError(f"work: a phase is declared twice ({sorted(k for k in keys if keys.count(k) > 1)[0]})")
    overlap, seen = [], set()
    for i, group in enumerate(doc.get("overlap", [])):
        if not isinstance(group, list) or len(group) < 2 or len(set(group)) != len(group):
            raise FloorError(f"work: overlap set {i} is a list of two or more distinct phases (`role/phase`)")
        for k in group:
            if k not in keys:
                raise FloorError(f"work: overlap set {i} names {k!r}, which is no declared phase")
            if k in seen:
                raise FloorError(f"work: {k!r} is in two overlap sets: a set is the phases that run at once")
            seen.add(k)
        roles = [k.split("/")[0] for k in group]
        if len(set(roles)) != len(roles):
            raise FloorError(f"work: overlap set {i} holds two phases of one role: a role's phases run in sequence")
        overlap.append(tuple(group))
    serial = doc.get("serial", {})
    if not isinstance(serial, dict):
        raise FloorError("work: serial maps a phase to the reason it runs alone")
    for k, reason in serial.items():
        if k not in keys:
            raise FloorError(f"work: serial names {k!r}, which is no declared phase")
        if not isinstance(reason, str) or not reason.strip():
            raise FloorError(f"work: the serial phase {k!r} needs its reason (why no overlapped form exists)")
    sms = doc.get("sms")
    return Work(tuple(phases), tuple(overlap), dict(serial), parameters, kernel,
                None if sms is None else _amount(sms, "work: sms", parameters))


def work_function(name: str) -> Callable[[dict], dict]:
    """The WORK FUNCTION `module.path:function` (`_FUNCTION`), imported: a callable from a cell (a JSON object: the sizes and
    names that pick the kernel's instance) to the kernel's work (a `warpline-work/1` object)."""
    if not _FUNCTION.match(name):
        raise FloorError(f"work: {name!r} is neither a file nor a work function (`module.path:function`)")
    module, _, attr = name.partition(":")
    try:
        found = importlib.import_module(module)
        for part in attr.split("."):
            found = getattr(found, part)
    except (ImportError, AttributeError) as e:
        raise FloorError(f"work: the work function {name!r} cannot be imported ({e})") from e
    if not callable(found):
        raise FloorError(f"work: {name!r} is not callable")
    return found


def work_of(spec: str, cell: dict) -> Work:
    """A kernel's work for a cell: `spec` a work declaration's file (its expressions read the cell's numbers), or a work
    function's name, called with the cell (`work_function`), its object validated as a file's is (`load_work`)."""
    if Path(spec).is_file():
        return load_work(Path(spec).read_text())
    doc = work_function(spec)(dict(cell))
    if not isinstance(doc, dict):
        raise FloorError(f"work: the work function {spec!r} returned {type(doc).__name__}, not a `{WORK_FORMAT}` object")
    return load_work(doc)


# ------------------------------------------------------------------------------------------------ the rates

def covers(r: Rate, q: Quantity) -> bool:
    """Whether a row prices the quantity (an L2 shared quantity's row is chosen by footprint: `priced`)."""
    if r.stream == "tensor":
        return q.kind == "tensor" and q.key == r.key
    if r.stream == "issue":
        #: every warp instruction: the issue classes and the MMAs (an MMA is a warp instruction issued)
        return (q.kind == "issue" and (not r.key or q.key == r.key)) or (q.kind == "tensor" and not r.key)
    return q.kind in SCHEMA.streams[r.stream].covers and q.kind != "l2.shared"


def priced(rates: Rates, q: Quantity, sms: int) -> list[Rate]:
    """The rows that price a quantity on `sms` SMs: every row whose stream covers it, or, for an L2 shared quantity at
    footprint F, the shared row of the largest footprint at most F."""
    rows = [r for r in rates.rows if r.sms == sms]
    if q.kind != "l2.shared":
        return [r for r in rows if covers(r, q)]
    shared = [r for r in rows if r.stream == "l2.shared" and r.key[0] <= q.key[0]]
    return [max(shared, key=lambda r: r.key[0])] if shared else []


def speeds(rates: Rates, r: Rate, clock_ghz: float, situation: tuple = ()) -> tuple[float, float]:
    """A row's work a cycle an SM and a nanosecond an SM at the SM clock `clock_ghz` in the declared situation (its keys of
    the row's stream; none: the fastest of every situation), as it prices (an SM's own stream's cycles are the clock's
    alone, a device's nanoseconds are: `Rate.per_cycle_an_sm`, `per_ns_an_sm`); a row that covers two quantities at the best
    of its own and its parts' rows' (on its SMs)."""
    both = SCHEMA.streams[r.stream].covers
    parts = [p for p in rates.rows if p.sms == r.sms and len(both) > 1 and p.stream in both and p.stream != r.stream] \
        if r.key == () else []
    declared = {k: v for k, v in situation if k in SCHEMA.streams[r.stream].situated_by}
    try:
        return (max(x.per_cycle_an_sm(clock_ghz, declared) for x in (r, *parts)),
                max(x.per_ns_an_sm(clock_ghz, declared) for x in (r, *parts)))
    except FactsError as e:
        raise FloorError(str(e)) from e


# ------------------------------------------------------------------------------------------------ the floor

@dataclass(frozen=True)
class Floor:
    """A floor (a phase's, a group's, the SMs' chain, the device's): in nanoseconds and in cycles, the binding row (the
    largest in nanoseconds; None where there is no work), and each pricing row's cycles and nanoseconds, by its label."""
    keys: tuple[str, ...]
    cycles: float
    binding: Rate | None
    by_row: dict[str, float]
    ns: float = 0.0
    by_ns: dict[str, float] = field(default_factory=dict)
    rows: dict[str, Rate] = field(default_factory=dict)

    def only(self, device: bool) -> Floor:
        """This floor on the device's streams alone (`device`), or on the SM's own alone."""
        keep = {k: r for k, r in self.rows.items() if (r.scope == "device") == device}
        if not keep or not any(self.by_ns[k] for k in keep):
            return Floor(self.keys, 0.0, None, {}, 0.0, {}, {})
        best = max(keep, key=lambda k: self.by_ns[k])
        return Floor(self.keys, max(self.by_row[k] for k in keep), keep[best], {k: self.by_row[k] for k in keep},
                     self.by_ns[best], {k: self.by_ns[k] for k in keep}, keep)


@dataclass(frozen=True)
class Piece:
    """THE FLOOR ON A STRETCH OF THE SM CLOCK, below `to_ghz` (None: every clock above the last piece's) and above the
    piece's before it: where every row's rate is one (each row's two nearest points fixed), the SMs' chain's `cycles` and
    the device's `ns`, so the launch's floor at a clock f there is max(cycles / f, ns)."""
    to_ghz: float | None
    cycles: float
    ns: float

    def at(self, clock_ghz: float) -> float:
        return max(self.cycles / clock_ghz, self.ns)


@dataclass(frozen=True)
class Result:
    """The floor of a launch at the SM clock `clock_ghz`: each phase's, each group's (a phase alone or an overlap set, in
    the order they run), the SMs' CHAIN (the groups' floors on the SMs' own streams, summed, in cycles) and the DEVICE's
    (the launch's work on the device's streams, in nanoseconds), the launch's (the larger, in nanoseconds and in cycles)
    and its binding row, the phases the binding stream's family is busy in (its own work, or a declared overlap with a
    phase that has some) and the serial phases. THE FLOOR AT EVERY CLOCK is its `pieces` (`Piece`: the chain's cycles and
    the device's nanoseconds on each stretch of the clock where every row's rate is one): `at(f)` is the launch's floor in
    nanoseconds at a clock, and `crossover_ghz` the clock the chain and the device meet at, at this clock's rates."""
    phases: tuple[Floor, ...]
    groups: tuple[Floor, ...]
    cycles: float
    ns: float
    binding: Rate | None
    busy: tuple[str, ...]
    serial: dict[str, str]
    sms: int
    rates: Rates
    work: dict[str, dict[str, float]]
    chain: Floor | None = None
    device: Floor | None = None
    #: the launch's work, every phase's, by quantity (its kind and key): what the counters count (`COUNTERS`)
    totals: tuple[tuple[Quantity, float], ...] = ()
    #: the SM clock it is at, GHz
    clock_ghz: float = 1.0
    #: the floor at every clock: its pieces, in the order of the clock (one, where no row's rate moves with it)
    pieces: tuple[Piece, ...] = ()

    @property
    def chain_cycles(self) -> float:
        """The SMs' chain's cycles, at this clock's rates."""
        return self.chain.cycles if self.chain else 0.0

    @property
    def device_ns(self) -> float:
        """The device's nanoseconds, at this clock's rates."""
        return self.device.ns if self.device else 0.0

    def piece(self, clock_ghz: float) -> Piece:
        """The piece the SM clock `clock_ghz` is on."""
        return next(p for p in self.pieces if p.to_ghz is None or clock_ghz < p.to_ghz)

    def at(self, clock_ghz: float) -> float:
        """The launch's floor in nanoseconds at the SM clock `clock_ghz`: its piece's max(chain cycles / clock, device ns)."""
        return self.piece(clock_ghz).at(clock_ghz)

    @property
    def crossover_ghz(self) -> float | None:
        """The SM clock at which the chain's cycles and the device's nanoseconds take as long: below it an SM's own stream
        binds, above it the device's; None where either has no work."""
        return self.chain_cycles / self.device_ns if self.chain_cycles and self.device_ns else None


def parameters_of(given: dict, work: Work) -> dict[str, float]:
    """The values of the declaration's parameters from those given (a cell's fields, `--param`): each declared one must be
    given as a finite number; the others given are not read."""
    out = {}
    for name in work.parameters:
        v = given.get(name)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise FloorError(f"parameter {name!r} is not given as a number (given: {', '.join(sorted(given)) or 'none'})")
        out[name] = v
    return out


def _floor(keys: tuple[str, ...], quantities: list[Quantity], values, rates: Rates, sms: int,
           clock_ghz: float) -> tuple[Floor, dict]:
    by_row: dict[str, float] = {}
    by_ns: dict[str, float] = {}
    rows: dict[str, Rate] = {}
    amounts: dict[str, float] = {}
    for q, key in quantities:
        amount = q.amount.of(values, f"{key}: {q.label}")
        amounts[q.label] = amounts.get(q.label, 0.0) + amount
        found = priced(rates, q, sms)
        if not any(r.family == q.kind.split(".")[0] for r in found):
            have = sorted({r.sms for r in rates.rows})
            raise FloorError(f"{key}: {q.label} is priced by no row of the rates on {sms} SMs (rows on {have} SMs): "
                             f"a stream with no probe is a gap, never a zero")
        for r in found:
            per_cycle, per_ns = speeds(rates, r, clock_ghz, q.situation)
            by_row[r.label] = by_row.get(r.label, 0.0) + amount / (per_cycle * sms)
            by_ns[r.label] = by_ns.get(r.label, 0.0) + amount / (per_ns * sms)
            rows[r.label] = r
    if not any(by_ns.values()):
        return Floor(keys, 0.0, None, by_row, 0.0, by_ns, rows), amounts
    best = max(by_ns, key=lambda k: by_ns[k])
    return Floor(keys, max(by_row.values()), rows[best], by_row, by_ns[best], by_ns, rows), amounts


def floor(work: Work, rates: Rates, given: dict | None = None, clock_ghz: float | None = None) -> Result:
    """The floor of the declared work at the rates, the parameters given (`parameters_of`), at the SM clock `clock_ghz`
    (GHz: the clock a run ran at, or the one a design is asked at): the larger of the SMs' chain and the device's (the
    module's text). The SMs the launch occupies are the declaration's `sms` (an expression) where it gives one, else the
    table's; every row that prices its work must have been measured on that many."""
    if isinstance(clock_ghz, bool) or not isinstance(clock_ghz, (int, float)) or not math.isfinite(clock_ghz) \
            or clock_ghz <= 0:
        raise FloorError(f"the floor is a function of the SM clock: give the clock it is asked at, GHz (a run's own: its "
                         f"manifest's launch/clock_ghz), not {clock_ghz!r}")
    values = parameters_of(given or {}, work)
    sms = rates.sms if work.sms is None else work.sms.of(values, "work: sms")
    if sms != int(sms) or not 0 < sms <= rates.sms:
        raise FloorError(f"work: sms is {sms}: a count of SMs, 1 to the device's {rates.sms}")
    sms = int(sms)
    result = _launch(work, rates, values, sms, float(clock_ghz))
    #: THE PIECES: between the clocks where some row's two nearest points change, every rate is one; the floor on each
    #: stretch is the launch's at a clock inside it, and neighbours with one floor are one piece
    bounds = sorted({b for r in rates.rows for b in r.boundaries()})
    inside = [bounds[0] / 2] if bounds else [float(clock_ghz)]
    inside += [(a + b) / 2 for a, b in zip(bounds, bounds[1:])] + ([bounds[-1] * 2] if bounds else [])
    pieces: list[Piece] = []
    for i, f in enumerate(inside):
        at = result if not bounds else _launch(work, rates, values, sms, f)
        piece = Piece(bounds[i] if i < len(bounds) else None, at.chain_cycles, at.device_ns)
        if pieces and (pieces[-1].cycles, pieces[-1].ns) == (piece.cycles, piece.ns):
            pieces[-1] = piece
        else:
            pieces.append(piece)
    return replace(result, pieces=tuple(pieces))


def _launch(work: Work, rates: Rates, values: dict[str, float], sms: int, clock_ghz: float) -> Result:
    """The floor of the work at the rates at one SM clock (`floor`'s, without its pieces)."""
    phases, amounts = {}, {}
    for p in work.phases:
        phases[p.key], amounts[p.key] = _floor((p.key,), [(q, p.key) for q in p.work], values, rates, sms, clock_ghz)
    groups, placed = [], set()
    sets = {k: g for g in work.overlap for k in g}
    for p in work.phases:
        if p.key in placed:
            continue
        group = sets.get(p.key, (p.key,))
        placed.update(group)
        if len(group) == 1:
            groups.append(phases[p.key])
            continue
        members = [q for k in group for q in next(x for x in work.phases if x.key == k).work]
        groups.append(_floor(group, [(q, " + ".join(group)) for q in members], values, rates, sms, clock_ghz)[0])
    own = [g.only(device=False) for g in groups]
    lead = max(own, key=lambda g: g.ns)
    chain = Floor(tuple(k for g in groups for k in g.keys), sum(g.cycles for g in own), lead.binding, {}, sum(g.ns for g in own))
    device = _floor(tuple(p.key for p in work.phases), [(q, p.key) for p in work.phases for q in p.work], values, rates,
                    sms, clock_ghz)[0].only(device=True)
    top = max((chain, device), key=lambda f: f.ns)
    cycles, ns, binding = max(chain.cycles, device.cycles), top.ns, top.binding
    family = {r.label: r.family for r in rates.rows}
    busy = []
    for g in groups:
        if binding is not None and any(v > 0 and family[label] == binding.family
                                       for k in g.keys for label, v in phases[k].by_row.items()):
            busy += list(g.keys)
    totals: dict[tuple, tuple[Quantity, float]] = {}
    for p in work.phases:
        for q in p.work:
            had = totals.get((q.kind, q.key), (q, 0.0))[1]
            totals[(q.kind, q.key)] = (q, had + q.amount.of(values, f"{p.key}: {q.label}"))
    return Result(tuple(phases[p.key] for p in work.phases), tuple(groups), cycles, ns, binding, tuple(busy),
                  dict(work.serial), sms, rates, amounts, chain, device, tuple(totals.values()), float(clock_ghz))


# ------------------------------------------------------------------------------------------------ the bound

def declarations(result: Result, kernel: str, factor: float, figure: str = "launch/grid_ns", reason: str = "",
                 tolerance: float = TOLERANCE, twin: float = TWIN) -> dict:
    """The declarations the checkers read (`checkers.load`): the kernel present in the manifests judged (a bound whose pattern
    names no kernel would judge nothing), the floor on `figure` (`FIGURES`) at most times `factor` and at least the floor
    itself, each at the run's own clock (the `floor` check: the chain's cycles and the device's nanoseconds), the `idle`
    check of the phases, the `twin` check of every stamped run at `twin`, and each counted stream's counter within its band
    (`expected`, at `tolerance`, at the clock the floor was asked at). `reason` is the project's words, after the floor's
    own."""
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) or not 0 <= tolerance < 1:
        raise FloorError(f"the counters' tolerance is a share of the floor, 0 to below 1, not {tolerance!r}")
    if isinstance(twin, bool) or not isinstance(twin, (int, float)) or not 0 <= twin < 1:
        raise FloorError(f"the twin's tolerance is a share of the plain twin's time, 0 to below 1, not {twin!r}")
    if figure not in FIGURES:
        raise FloorError(f"the bound's figure is one of {', '.join(FIGURES)}, not {figure!r}")
    if isinstance(factor, bool) or not isinstance(factor, (int, float)) or not math.isfinite(factor) or factor < 1:
        raise FloorError(f"the factor is a number, 1 or more, not {factor!r}")
    try:
        re.compile(kernel)
    except (re.error, TypeError) as e:
        raise FloorError(f"the kernel is not a regex ({e})") from e
    binds = result.binding.label if result.binding else "no stream"
    chain = result.chain.binding.label if result.chain and result.chain.binding else "no SM stream"
    device = result.device.binding.label if result.device and result.device.binding else "no device stream"
    cross = f"; they cross at {result.crossover_ghz:.4g} GHz" if result.crossover_ghz else ""
    said = f"the launch floor at the run's clock, its piece's max(cycles / clock, ns) (at {result.clock_ghz:.4g} GHz: " \
           f"{result.chain_cycles:.6g} cycles, {chain}; {result.device_ns:.6g} ns, {device}{cross}), the rates of " \
           f"{result.rates.device or 'the device'} on {result.sms} SMs" + (f"; {reason}" if reason else "")

    def pieces(down: bool) -> list[dict]:
        return [{**({"to_ghz": p.to_ghz} if p.to_ghz is not None else {}), "cycles": _round(p.cycles, down=down),
                 "ns": _round(p.ns, down=down)} for p in result.pieces]

    out = [{"kernel": kernel, "check": "present", "at_least": 1,
            "reason": "the bound's kernel is one the run manifests measure: a bound on no kernel judges nothing"},
           {"kernel": kernel, "check": "floor", "figure": figure, "pieces": pieces(False), "at_most": factor,
            "reason": f"{said} x {factor}: the target"},
           {"kernel": kernel, "check": "floor", "figure": figure, "pieces": pieces(True), "at_least": 1,
            "reason": f"{said}: a run under its floor refutes the rates or the work declared"}]
    if result.binding is not None:
        out.append({"kernel": kernel, "check": "idle", "stream": result.binding.family, "busy": list(result.busy),
                    "serial": dict(result.serial),
                    "reason": f"{binds} binds the launch at {result.clock_ghz:.4g} GHz: a phase that idles "
                              f"{result.binding.family} is a design defect"})
    out.append({"kernel": kernel, "check": "twin", "tolerance": twin,
                "reason": "the stamps' cost: a stamped run whose time is more than the tolerance from its plain twin's is another "
                          "kernel, so its launch and its phases do not judge the floor"})
    for e in expected(result, tolerance):
        c, what = e.counter, f"{e.counter.stream}: the work declares {e.work:.6g} {e.counter.unit}"
        band = f"{tolerance} of the floor's {result.ns:.6g} ns at {result.clock_ghz:.4g} GHz at {e.priced}" if e.priced \
            else "no row prices it: no band"
        figure_of = "counters/" + re.escape(c.metric)
        out.append({"kernel": kernel, "check": "bound", "figure": figure_of, "at_most": _round(e.most / c.per),
                    "reason": f"{what} ({c.metric} x {c.per:g}); a count above is work the kernel does that its work does not "
                              f"declare: UNDER-DECLARED (the band: {band})"})
        if e.least > 0:
            out.append({"kernel": kernel, "check": "bound", "figure": figure_of, "at_least": _round(e.least / c.per, down=True),
                        "reason": f"{what} ({c.metric} x {c.per:g}); a count below is work declared that the kernel does not "
                                  f"do: OVER-DECLARED (the band: {band})"})
    return {"declarations": out}


def _round(v: float, down: bool = False) -> float:
    """A bound's value at six significant digits, rounded away from refusing the floor's own value (up for an `at_most`,
    down for an `at_least`)."""
    if v == 0:
        return 0.0
    scale = 10 ** (math.floor(math.log10(abs(v))) - 5)
    return (math.floor(v / scale) if down else math.ceil(v / scale)) * scale


# ------------------------------------------------------------------------------------------------ the counters

def _tensor_op(key: tuple) -> str:
    """The tensor pipe's operation an MMA of a shape and dtype issues as: `gmma` (a warpgroup's `m64` shape, Hopper's), `imma`
    (integer inputs), `dmma` (doubles), else `hmma`."""
    shape, dtype = key
    if shape.startswith("m64"):
        return "gmma"
    first = dtype.split(".")[0]
    if re.match(r"^[su]\d+$|^b1$", first):
        return "imma"
    return "dmma" if first == "f64" else "hmma"


@dataclass(frozen=True)
class Counter:
    """A COUNTED STREAM: the profiler's metric that counts it (an Nsight Compute name, the same on Ampere and Hopper), its work
    a count (`per`), the quantities of work it counts (`counts`), the rows its band is priced at (`prices`), and whether
    every Ampere and Hopper card has the metric (`everywhere`: such a stream is held where no work is declared on it, at
    none; another only where some is)."""
    stream: str
    metric: str
    per: float
    unit: str
    counts: Callable[[Quantity], bool]
    prices: Callable[[Rate], bool]
    everywhere: bool = True


def _mma(op: str) -> Counter:
    return Counter(f"tensor.{op}", f"sm__inst_executed_pipe_tensor_op_{op}.sum", 1, "MMA instructions",
                   lambda q: q.kind == "tensor" and _tensor_op(q.key) == op,
                   lambda r: r.stream == "tensor" and _tensor_op(r.key) == op, op in ("hmma", "imma"))


#: THE COUNTERS: each counted stream's metric. The bytes are those crossing a CTA's edge at each level: DRAM's, the L2's
#: (every byte an SM moves past its L1: what it reads from or writes to HBM, and what the L2 serves it), the shared memory's
#: (its wavefronts, a wavefront 128 bytes: a bank conflict shows as more); the instructions are the tensor pipe's, by its
#: operation, and every warp instruction issued (the issue classes and the MMAs).
COUNTERS = (
    Counter("hbm.read", "dram__bytes_read.sum", 1, "bytes", lambda q: q.kind == "hbm.read",
            lambda r: r.stream in ("hbm.read", "hbm")),
    Counter("hbm.write", "dram__bytes_write.sum", 1, "bytes", lambda q: q.kind == "hbm.write",
            lambda r: r.stream in ("hbm.write", "hbm")),
    Counter("l2", "lts__t_sectors_srcunit_tex.sum", 32, "bytes",
            lambda q: q.kind in ("hbm.read", "hbm.write", "l2.own", "l2.shared"), lambda r: r.family == "l2"),
    Counter("shared.read", "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum", 128, "bytes",
            lambda q: q.kind == "shared.read", lambda r: r.stream in ("shared.read", "shared")),
    Counter("shared.write", "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum", 128, "bytes",
            lambda q: q.kind == "shared.write", lambda r: r.stream in ("shared.write", "shared")),
    *(_mma(op) for op in ("hmma", "imma", "gmma", "dmma")),
    Counter("issue", "sm__inst_executed.sum", 1, "warp instructions", lambda q: q.kind in ("issue", "tensor"),
            lambda r: r.stream == "issue" and not r.key),
)


@dataclass(frozen=True)
class Expected:
    """A counted stream's expected count, in its work's units: the work declared on it, and the band about it (`least` ..
    `most`), and the row the band is priced at (its label; None where no row prices the stream)."""
    counter: Counter
    work: float
    least: float
    most: float
    priced: str | None


def expected(result: Result, tolerance: float = TOLERANCE) -> list[Expected]:
    """Each counted stream's expected count (`COUNTERS`): the launch's work it counts, give or take its BAND, `tolerance` of
    the launch floor's nanoseconds at the slowest row that prices the stream on the launch's SMs (the work that stream moves
    in that share of the floor): a count outside it is a work function that is wrong by more than that share of the floor.
    A stream with no row has no band (its count is the work's, exactly). Every `everywhere` stream is held, at none where no
    work is declared on it; another only where work is."""
    out = []
    for c in COUNTERS:
        work = sum(amount for q, amount in result.totals if c.counts(q))
        if not c.everywhere and work == 0:
            continue
        rows = [r for r in result.rates.rows if r.sms == result.sms and c.prices(r)]
        slow = min(rows, key=lambda r: speeds(result.rates, r, result.clock_ghz)[1]) if rows else None
        band = tolerance * result.ns * speeds(result.rates, slow, result.clock_ghz)[1] * result.sms if slow else 0.0
        out.append(Expected(c, work, max(0.0, work - band), work + band, slow.label if slow else None))
    return out


def metrics(result: Result | None = None) -> list[str]:
    """The metrics a profiled run collects for the counters' check: every `everywhere` stream's, and, of a floor's, the others
    its work declares (`expected`)."""
    held = [e.counter for e in expected(result)] if result is not None else [c for c in COUNTERS if c.everywhere]
    return sorted({c.metric for c in held})


def shown(result: Result, counters: dict[str, float], cycles: float) -> list[tuple[Rate, float]]:
    """What a profiled run's COUNTERS show: for each row that prices the declared work and whose stream a counted stream's
    metric counts (`COUNTERS`, the metric among `counters`), the share of the row's rate (as it prices, `speeds`) the
    run used over `cycles` (the run's elapsed SM cycles), largest first. The binding stream's family should lead (a counter
    tells a family's rows apart no better than its metric: every L2 row reads the L2's bytes): the probes' rates and the work
    declared then agree with what the hardware counted. A row no counter of the run counts is left out."""
    used = {r.label: r for f in result.phases for r in f.rows.values()}
    out = []
    for r in used.values():
        covering = [c for c in COUNTERS if c.prices(r) and c.metric in counters]
        if not covering:
            continue
        work = sum(counters[c.metric] * c.per for c in covering)
        out.append((r, work / (speeds(result.rates, r, result.clock_ghz)[0] * result.sms * cycles)))
    return sorted(out, key=lambda x: -x[1])


# ------------------------------------------------------------------------------------------------ text

def report(result: Result) -> str:
    """The floor in a screen: each phase's cycles and binding row, each overlap set's, the launch's."""
    rates = result.rates
    out = [f"floor on {rates.device or 'the device'} ({result.sms} SMs of {rates.sms}) at the SM clock {result.clock_ghz:.4g} GHz; "
           f"the rates {rates.said}"]
    for f in result.phases:
        binds = f"{f.binding.label} binds" if f.binding else "no work"
        rest = ", ".join(f"{k} {v:.6g}" for k, v in sorted(f.by_row.items(), key=lambda x: -x[1]) if f.binding and k != f.binding.label)
        out.append(f"  phase {f.keys[0]}: {f.ns:.6g} ns, {f.cycles:.6g} cycles, {binds}" + (f" (cycles: {rest})" if rest else "") +
                   (f"  [serial: {result.serial[f.keys[0]]}]" if f.keys[0] in result.serial else ""))
    for g in result.groups:
        if len(g.keys) > 1:
            out.append(f"  overlap {' + '.join(g.keys)}: {g.ns:.6g} ns, {g.cycles:.6g} cycles, " +
                       (f"{g.binding.label} binds" if g.binding else "no work"))
    for name, f, what in (("chain", result.chain, "the SMs' own streams, the groups in sequence"),
                          ("device", result.device, "the launch's work on HBM and L2")):
        out.append(f"  {name}: {f.ns:.6g} ns, {f.cycles:.6g} cycles ({what})" + (f", {f.binding.label} binds" if f.binding else ""))
    binds = result.binding.label if result.binding else "no stream"
    out.append(f"  launch: {result.ns:.6g} ns, {result.cycles:.6g} cycles, {binds} binds")
    cross = (f"at this clock's rates the chain binds below {result.crossover_ghz:.4g} GHz, the device above"
             if result.crossover_ghz else "one side has no work: no crossover")
    out.append(f"  at any SM clock f, its piece's max(cycles / f, ns); {cross}:")
    low = 0.0
    for piece in result.pieces:
        span = f"{low:.4g} to {piece.to_ghz:.4g} GHz" if piece.to_ghz is not None else f"above {low:.4g} GHz"
        out.append(f"    {span}: {piece.cycles:.6g} cycles, {piece.ns:.6g} ns")
        low = piece.to_ghz or low
    if result.binding is not None:
        idle = [f.keys[0] for f in result.phases if f.keys[0] not in result.busy and f.keys[0] not in result.serial]
        out.append(f"  {result.binding.family} is busy in {', '.join(result.busy) or 'no phase'}" +
                   (f"; IDLE in {', '.join(idle)} (overlap it, or declare it serial with its reason)" if idle else ""))
    out.append("  counters expected (each give or take its band):")
    for e in expected(result):
        out.append(f"    {e.counter.stream}: {e.work:.6g} {e.counter.unit} ({e.least:.6g} .. {e.most:.6g}; "
                   f"{e.counter.metric} x {e.counter.per:g})")
    out.append(f"  profile with: --profile {','.join(metrics(result))}")
    return "\n".join(out) + "\n"


def to_data(result: Result) -> dict:
    def one(f: Floor) -> dict:
        return {"keys": list(f.keys), "ns": f.ns, "cycles": f.cycles, "binding": f.binding.label if f.binding else None,
                "by_row": dict(sorted(f.by_row.items()))}
    return {"device": result.rates.device, "source": result.rates.source, "sms": result.sms, "clock_ghz": result.clock_ghz,
            "chain_cycles": result.chain_cycles, "device_ns": result.device_ns, "crossover_ghz": result.crossover_ghz,
            "pieces": [{"to_ghz": p.to_ghz, "cycles": p.cycles, "ns": p.ns} for p in result.pieces],
            "phases": [{**one(f), "work": result.work[f.keys[0]]} for f in result.phases],
            "groups": [one(g) for g in result.groups], "chain": one(result.chain), "device": one(result.device),
            "cycles": result.cycles, "ns": result.ns,
            "binding": result.binding.label if result.binding else None, "busy": list(result.busy),
            "serial": result.serial,
            "counters": {e.counter.stream: {"metric": e.counter.metric, "per": e.counter.per, "work": e.work,
                                            "least": e.least, "most": e.most, "priced": e.priced} for e in expected(result)},
            "metrics": metrics(result)}
