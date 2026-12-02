"""THE HARDWARE FACTS (docs/specs/facts/hardware-facts.md): the standard facts of GPU architectures and cards, and a card's measured rates, as
versioned files with a schema, for any consumer. This module imports nothing of warpline: the floor, the checker's rules and
its runner read it as any other consumer does (`@warpline//:facts`, or the files themselves, `@warpline//:facts_files`).

- THE SCHEMA (`schema.json`, `SCHEMA`): the facts an architecture states and those a card states, each an integer with its
  unit; the provenances a fact cites; the streams a rates table prices, each with the quantities it covers and its scope (an
  SM's own, or the device's: every SM's at once); the costs it states, each with its unit and key. Its `format` is the files' (`FORMAT`, `warpline-facts/1`): a change that
  breaks a reader is a new version.
- AN ARCHITECTURE (`architectures/<sm_XY>.json`, `architecture`): `{"format", "architecture": "sm_90", "facts": {...}}`, a
  compute capability's facts, whatever card has it; `sm_90a` names `sm_90` (a feature suffix is a build's, not hardware).
- A CARD (`cards/<slug>.json`, `card`): `{"format", "card": <the device's name>, "architecture", "facts": {...}, "rates":
  {...}}`, a product's own facts (its SMs, its L2) and, where measured, its RATES: a `warpline-rates/2` table (`RATES_FORMAT`,
  `load_rates`), the probes' output (an architecture's descriptor, probes/sm90a.cu), the one form a user's own measured table
  takes too. A table holds ROWS (a stream's rate, `Rate`) and COSTS (one operation's measured cycles, `Cost`), every one the
  probe run's; the probe's own `facts` beside them (the card's runtime attributes) are written into the card's facts, not
  its rates (probes/record/record_card.py). A rate is in its stream's NATIVE UNIT: an SM's own stream's work a cycle an SM,
  a device's stream's work a nanosecond (every SM of its row at once); a floor reconciles them at the SM clock it is asked
  at (warpline.floor). A FACT THAT DEPENDS ON ITS SITUATION IS A LIST OF POINTS (`Point`): a row holds `points`, each its
  rate in a situation, the SM clock its launches ran at (a card's recording at several locked SM clocks) and the stream's
  situation keys (the schema's `situations`: a tensor row's warpgroups issuing at once and whether its steps form a chain),
  and its rate at a declared situation is, of each situation that matches it, the faster of its two points nearest the
  clock, and the fastest of those (`Rate.rate_at`); a fact that does not move with the clock shows equal points. A
  `warpline-rates/1` table (rates a cycle an SM at a clock) is read as its `/2` equal (`_from_v1`).
- A FACT is `{"value": <int>, <provenance>: <text>}`, exactly one provenance of the schema's (`measured_by`, `validated_by`,
  `documented_by`, `declared_by`). A fact the schema does not name is refused, so is a required one absent.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

#: the facts' version: every file's `format` and the schema's
VERSION = 1
FORMAT = f"warpline-facts/{VERSION}"
#: a rates table's format: the probes' output, and a card's `rates`
RATES_FORMAT = "warpline-rates/2"
#: the rates' first format, read as its `/2` equal (`_from_v1`): every rate a cycle an SM, at a clock
RATES_V1 = "warpline-rates/1"
#: A STREAM'S SCOPES: an SM's own (its rate a cycle an SM: its time scales with the SM clock) and the device's (its rate a
#: nanosecond: its time does not)
SCOPES = ("sm", "device")
HERE = Path(__file__).parent
ARCHITECTURES_DIR = HERE / "architectures"
CARDS_DIR = HERE / "cards"
#: an issue class: the checker's instruction class spelled as a static manifest's `class/<name>` (`issue.<class>`)
_CLASS = re.compile(r"^[a-z][a-z_]*$")
#: an architecture's name, and its feature suffix (`sm_90a`, `sm_100f`)
_ARCH = re.compile(r"^(sm_\d+)[a-z]?$")


class FactsError(ValueError):
    """A facts file, a rates table or a name that is not usable, in words."""


def _need(cond: bool, what: str) -> None:
    if not cond:
        raise FactsError(what)


def _json(text: str, what: str):
    try:
        return json.loads(text)
    except ValueError as e:
        raise FactsError(f"{what}: not JSON ({e})") from e


# ------------------------------------------------------------------------------------------------ the schema

@dataclass(frozen=True)
class FactSpec:
    name: str
    unit: str
    doc: str
    optional: bool = False


@dataclass(frozen=True)
class Stream:
    """A stream a rate row may price: the quantities of work it covers, its scope (`sm`: an SM's own, its rate work a cycle
    an SM, its time in cycles; `device`: every SM's at once, its rate work a nanosecond, its time in nanoseconds) and what
    tells two of its rows apart."""
    name: str
    covers: tuple[str, ...]
    scope: str
    unit: str
    keyed_by: tuple[str, ...] = ()
    #: the keys of the situation its rate depends on past the SM clock (the schema's `situations`): a tensor row's
    #: warpgroups issuing at once and whether its steps form a dependent chain
    situated_by: tuple[str, ...] = ()


@dataclass(frozen=True)
class SituationSpec:
    """A key of a rate's situation (the schema's `situations`): its name, its type (`count`, an integer above 0; `flag`, true
    or false) and what it is."""
    name: str
    type: str
    doc: str


@dataclass(frozen=True)
class CostSpec:
    """A cost a rates table may state: one operation's cycles of the SM's clock (`unit`), what tells two of its costs apart
    (`keyed_by`, each a text) and what it is."""
    name: str
    unit: str
    keyed_by: tuple[str, ...]
    doc: str


@dataclass(frozen=True)
class Schema:
    provenance: tuple[str, ...]
    architecture: dict[str, FactSpec]
    card: dict[str, FactSpec]
    streams: dict[str, Stream]
    #: a rates table's source kinds, with the fields each names
    sources: dict[str, tuple[str, ...]]
    #: the costs a rates table may state
    costs: dict[str, CostSpec] = field(default_factory=dict)
    #: the keys a rate's situation may state past the SM clock, by name
    situations: dict[str, SituationSpec] = field(default_factory=dict)


def load_schema(text: str) -> Schema:
    doc = _json(text, "schema")
    _need(isinstance(doc, dict) and doc.get("format") == FORMAT, f"schema: not the facts' schema (format {FORMAT!r})")
    specs = lambda side: {f["name"]: FactSpec(f["name"], f["unit"], f["doc"], bool(f.get("optional", False)))  # noqa: E731
                          for f in doc[side]}
    rates = doc["rates"]
    _need(rates.get("format") == RATES_FORMAT, f"schema: its rates are {RATES_FORMAT!r}")
    situations = {x["name"]: SituationSpec(x["name"], x["type"], x["doc"]) for x in rates.get("situations", [])}
    _need(all(x.type in ("count", "flag") for x in situations.values()), "schema: a situation's type is count or flag")
    streams = {s["name"]: Stream(s["name"], tuple(s["covers"]), s["scope"], s["unit"], tuple(s.get("keyed_by", ())),
                                 tuple(s.get("situated_by", ())))
               for s in rates["streams"]}
    _need(all(s.scope in SCOPES for s in streams.values()), "schema: a stream's scope is sm or device")
    _need(all(k in situations for s in streams.values() for k in s.situated_by), "schema: a stream is situated by the "
                                                                                 "schema's situations")
    costs = {c["name"]: CostSpec(c["name"], c["unit"], tuple(c["keyed_by"]), c["doc"]) for c in rates.get("costs", [])}
    return Schema(tuple(doc["provenance"]), specs("architecture"), specs("card"), streams,
                  {k: tuple(v) for k, v in rates["sources"].items()}, costs, situations)


#: THE SCHEMA warpline ships (`schema.json`)
SCHEMA = load_schema((HERE / "schema.json").read_text())


# ------------------------------------------------------------------------------------------------ facts

@dataclass(frozen=True)
class Fact:
    """A fact's value, its provenance (`documented_by`, ...) and the provenance's text."""
    value: int
    provenance: str
    said: str


def _facts(node, specs: dict[str, FactSpec], where: str) -> dict[str, Fact]:
    _need(isinstance(node, dict), f"{where}: facts is an object of facts")
    unknown = sorted(set(node) - set(specs))
    _need(not unknown, f"{where}: {', '.join(unknown)} is no fact of the schema (its facts: {', '.join(specs)})")
    missing = [n for n, s in specs.items() if not s.optional and n not in node]
    _need(not missing, f"{where}: states no {', '.join(missing)}")
    out = {}
    for name, f in node.items():
        _need(isinstance(f, dict), f"{where}: {name} is {{\"value\", <provenance>}}")
        value = f.get("value")
        _need(isinstance(value, int) and not isinstance(value, bool) and value > 0,
              f"{where}: {name}'s value is an integer above 0 ({specs[name].unit}), not {value!r}")
        cited = [k for k in f if k != "value"]
        _need(len(cited) == 1 and cited[0] in SCHEMA.provenance and isinstance(f[cited[0]], str) and f[cited[0]].strip(),
              f"{where}: {name} cites exactly one provenance ({', '.join(SCHEMA.provenance)}), a text")
        out[name] = Fact(value, cited[0], f[cited[0]])
    return out


@dataclass(frozen=True)
class Architecture:
    """A compute capability's facts (`sm_90`), whatever card has it. `a["warp_size"]` is a fact's value; a fact it does not
    state (an optional one) is refused there, and `a.get(name)` is None."""
    name: str
    facts: dict[str, Fact]

    def get(self, name: str) -> int | None:
        _need(name in SCHEMA.architecture, f"{name!r} is no architecture fact (the schema's: {', '.join(SCHEMA.architecture)})")
        return self.facts[name].value if name in self.facts else None

    def __getitem__(self, name: str) -> int:
        value = self.get(name)
        _need(value is not None, f"{self.name} states no {name}")
        return value


# ------------------------------------------------------------------------------------------------ rates

@dataclass(frozen=True)
class Point:
    """A POINT of a row (docs/specs/facts/hardware-facts.md#the-rates): its rate in the stream's native unit and the SITUATION it was
    measured in, the SM clock its launches ran at (`clock_ghz`, GHz; None: a rate that holds at every clock) and the stream's
    other situation's keys it states (`situation`, `(name, value)` pairs in name order, the schema's `situations`: a tensor
    row's warpgroups issuing at once and whether its steps form a dependent chain). A key the point does not state is any
    value's: the point holds whatever a kernel declares there."""
    rate: float
    clock_ghz: float | None = None
    situation: tuple[tuple[str, object], ...] = ()

    def matches(self, declared: dict) -> bool:
        """Whether the point holds in the DECLARED situation (a key to its value): every key it states is the declared one's,
        where declared."""
        mine = dict(self.situation)
        return all(mine[k] == v for k, v in declared.items() if k in mine)


@dataclass(frozen=True)
class Rate:
    """A row of a rates table: the stream it prices, the SMs it was measured on, its key (an L2 footprint, a tensor shape and
    dtype, an issue class) and its POINTS (`Point`), each a rate in the stream's native unit (an SM's own stream's work a
    cycle an SM; a device's stream's work a nanosecond, the row's SMs all at once) in a SITUATION: the SM clock its launches
    ran at and the stream's other keys (the schema's `situations`). A SITUATION-DEPENDENT RATE IS A LIST OF POINTS
    (`rate_at`): at a declared situation, each of its situations the declared one matches gives the faster of its two
    points nearest the clock (one rate of no clock holds at every clock), and the row the fastest of those, so the floor
    stays a lower bound; `rate` is its fastest point's. A row of one rate is one point of no situation."""
    stream: str
    rate: float
    sms: int
    key: tuple = ()
    probe: str = ""
    check: str = ""
    points: tuple[Point, ...] = ()

    @property
    def label(self) -> str:
        if self.stream == "l2.shared":
            return f"l2.shared@{self.key[0]}"
        if self.stream == "tensor":
            return f"tensor {self.key[0]} {self.key[1]}"
        if self.stream == "issue" and self.key:
            return f"issue.{self.key[0]}"
        return self.stream

    @property
    def family(self) -> str:
        """The stream's family (`hbm`, `l2`, `shared`, `tensor`, `issue`): what is busy or idle in a phase."""
        return self.stream.split(".")[0]

    @property
    def scope(self) -> str:
        """`device` (every SM's at once: a rate a nanosecond) or `sm` (an SM's own: a rate a cycle an SM), the schema's."""
        return SCHEMA.streams[self.stream].scope

    def _points(self) -> tuple[Point, ...]:
        return self.points or (Point(self.rate),)

    def situations(self) -> tuple[tuple[tuple[str, object], ...], ...]:
        """Its points' situations past the clock, each once, in the order of its points."""
        return tuple(dict.fromkeys(p.situation for p in self._points()))

    def _groups(self, situation: dict | None) -> list[tuple[Point, ...]]:
        declared = dict(situation or {})
        unknown = sorted(set(declared) - set(SCHEMA.streams[self.stream].situated_by))
        _need(not unknown, f"rates: {self.label}: {', '.join(unknown)} is no situation of {self.stream} (its: "
                           f"{', '.join(SCHEMA.streams[self.stream].situated_by) or 'the clock alone'})")
        groups = [tuple(p for p in self._points() if p.situation == s) for s in self.situations()]
        found = [g for g in groups if g[0].matches(declared)]
        _need(bool(found), f"rates: {self.label} holds no point at {_said(declared)} (its situations: "
                           f"{'; '.join(_said(dict(s)) for s in self.situations())}): a situation no probe measured is a "
                           f"gap, never another's rate")
        return found

    def nearest(self, clock_ghz: float, situation: dict | None = None) -> tuple[Point, ...]:
        """The points a rate at the SM clock `clock_ghz` and the declared situation is read from: of each situation the
        declared one matches, its two points nearest the clock (its one, of a situation of one point; its rate of no clock)."""
        out = []
        for g in self._groups(situation):
            out += sorted(g, key=lambda p: (0.0, 0.0) if p.clock_ghz is None else (abs(p.clock_ghz - clock_ghz), p.clock_ghz))[:2]
        return tuple(out)

    def rate_at(self, clock_ghz: float, situation: dict | None = None) -> float:
        """Its rate, in its native unit, at the SM clock `clock_ghz` in the DECLARED situation (a key of the stream's
        `situated_by` to its value; a key not declared, any value): the fastest of its points nearest that clock in each
        situation the declared one matches (`nearest`), so the floor stays a lower bound."""
        return max(p.rate for p in self.nearest(clock_ghz, situation))

    def boundaries(self) -> tuple[float, ...]:
        """The SM clocks at which some situation's two nearest points change: with a situation's clocks sorted, between
        points i and i + 2 (where i + 2 comes nearer than i), so its rate is one value between two neighbouring boundaries."""
        out = set()
        for s in self.situations():
            clocks = sorted(p.clock_ghz for p in self._points() if p.situation == s and p.clock_ghz is not None)
            out |= {(clocks[i] + clocks[i + 2]) / 2 for i in range(len(clocks) - 2)}
        return tuple(sorted(out))

    def per_ns_an_sm(self, clock_ghz: float, situation: dict | None = None) -> float:
        """Its work a nanosecond an SM at the SM clock `clock_ghz` (an SM's own stream's scales with it; a device's does not)."""
        rate = self.rate_at(clock_ghz, situation)
        return rate * clock_ghz if self.scope == "sm" else rate / self.sms

    def per_cycle_an_sm(self, clock_ghz: float, situation: dict | None = None) -> float:
        """Its work a cycle an SM at the SM clock `clock_ghz`."""
        rate = self.rate_at(clock_ghz, situation)
        return rate if self.scope == "sm" else rate / self.sms / clock_ghz


def _said(situation: dict) -> str:
    """A situation in words: `warpgroups 1, chain true`, or `any situation`."""
    return ", ".join(f"{k} {str(v).lower()}" for k, v in sorted(situation.items())) or "any situation"


@dataclass(frozen=True)
class Cost:
    """A cost of a rates table: one operation's cycles of the SM's clock (`SCHEMA.costs`: what it is, its unit), its key (a
    tensor shape and dtype, a load's form) and the probe's own words."""
    name: str
    key: tuple
    cycles: float
    probe: str = ""
    check: str = ""

    @property
    def label(self) -> str:
        return " ".join((self.name, *self.key))


@dataclass(frozen=True)
class Rates:
    """A rates table: its device, its SMs, its rows (each one rate, or a list of points at the clocks it was measured at)
    and costs in their native units (the table's own no clock: a floor reconciles them at the SM clock it is asked at) and
    where they come from."""
    device: str
    sms: int
    rows: tuple[Rate, ...]
    #: where the rates come from (`SCHEMA.sources`): `{"kind": "measured", "card": ..., "probe": <commit>}` or
    #: `{"kind": "spec", "from": ...}`
    source: dict = field(default_factory=dict)
    costs: tuple[Cost, ...] = ()

    @property
    def said(self) -> str:
        """The source in words: `measured on <card> by the probe at <commit>`, or `a spec: <from>`."""
        if self.source.get("kind") == "measured":
            return f"measured on {self.source['card']} by the probe at {self.source['probe']}"
        return f"a spec ({self.source.get('from', '')}): a looser lower bound than a measured table's"

    def row(self, stream: str, *key, sms: int | None = None) -> Rate:
        """The row pricing `stream` (`issue.float` is `issue` keyed by the class) at `key` on `sms` SMs (the table's
        count): refused where the table holds none."""
        if stream.startswith("issue.") and not key:
            stream, key = "issue", (stream[len("issue."):],)
        on = self.sms if sms is None else sms
        found = [r for r in self.rows if r.stream == stream and r.key == tuple(key) and r.sms == on]
        _need(bool(found), f"rates: {self.device} holds no {' '.join(map(str, (stream, *key)))} row on {on} SMs")
        return found[0]

    def cost(self, name: str, *key) -> Cost:
        """The cost `name` at `key`: refused where the table states none."""
        found = [c for c in self.costs if c.name == name and c.key == tuple(key)]
        _need(bool(found), f"rates: {self.device} states no cost {' '.join((name, *map(str, key)))}")
        return found[0]


def _positive(v, what: str) -> float:
    _need(not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v) and v > 0,
          f"rates: {what} must be a number above 0, not {v!r}")
    return float(v)


def _source(node) -> dict:
    kind = node.get("kind") if isinstance(node, dict) else None
    _need(kind in SCHEMA.sources, f"rates: source is {{\"kind\": \"measured\", \"card\": ..., \"probe\": <the probe's commit>}} "
                                  f"or {{\"kind\": \"spec\", \"from\": <the spec sheet>}}, not {node!r}")
    names = SCHEMA.sources[kind]
    extra = sorted(set(node) - {"kind", *names})
    missing = [k for k in names if not (isinstance(node.get(k), str) and node[k].strip())]
    _need(not (extra or missing), f"rates: a {kind} source names {', '.join(names)} (text each)" +
          (f"; {', '.join(extra)} is not one of them" if extra else ""))
    return dict(node)


def _row_key(r: dict, stream, where: str) -> tuple[str, tuple]:
    """A row's stream (`issue.<class>` is `issue` keyed by the class) and its key, as its stream is keyed (`Stream.keyed_by`)."""
    if isinstance(stream, str) and stream.startswith("issue."):
        klass = stream[len("issue."):]
        _need(bool(_CLASS.match(klass)), f"rates: {where}: {klass!r} is not a class as a manifest spells it")
        return "issue", (klass,)
    _need(stream in SCHEMA.streams, f"rates: {where}: no stream {stream!r} (the streams: {', '.join(SCHEMA.streams)}, issue.<class>)")
    if stream == "l2.shared":
        footprint = r.get("footprint")
        _need(not isinstance(footprint, bool) and isinstance(footprint, int) and footprint > 0,
              f"rates: {where}: a shared L2 row names its footprint in bytes")
        return stream, (footprint,)
    if stream == "tensor":
        _need(all(isinstance(r.get(k), str) and r[k] for k in ("shape", "dtype")), f"rates: {where}: a tensor row names its shape and dtype")
        return stream, (r["shape"], r["dtype"])
    return stream, ()


def _from_v1(doc: dict) -> dict:
    """A `warpline-rates/1` table as its `/2` equal: every rate of /1 is work a cycle an SM at a clock (the row's
    `clock_ghz`, else the table's), so an SM's own stream's rate is kept, and a device's stream's becomes work a nanosecond,
    the row's SMs at once (its rate, and its runs, x its clock x its SMs); the clocks are dropped."""
    sms, clock = doc.get("sms"), _positive(doc.get("clock_ghz"), "clock_ghz (a /1 table's SM clock)")
    rows = []
    for i, r in enumerate(doc.get("rows") or []):
        _need(isinstance(r, dict), f"rates: row {i} is an object")
        r = dict(r)
        at = _positive(r.pop("clock_ghz", clock), f"row {i}'s clock_ghz")
        stream, _ = _row_key(r, r.get("stream"), f"row {i}")
        if SCHEMA.streams[stream].scope == "device":
            scale = at * r.get("sms", sms)
            r["rate"] = _positive(r.get("rate"), f"row {i}'s rate") * scale
            if isinstance(r.get("runs"), list):
                r["runs"] = [x * scale for x in r["runs"]]
        rows.append(r)
    return {**{k: v for k, v in doc.items() if k != "clock_ghz"}, "format": RATES_FORMAT, "rows": rows}


def _situation(node: dict, stream: str, where: str) -> tuple[tuple[str, object], ...]:
    """The situation keys an object states past the clock (the stream's `situated_by`, each of its schema type), in name
    order; a situation key the stream is not situated by is refused."""
    names = [k for k in node if k in SCHEMA.situations]
    other = [k for k in names if k not in SCHEMA.streams[stream].situated_by]
    _need(not other, f"rates: {where}: {', '.join(other)} is no situation of {stream} (its: "
                     f"{', '.join(SCHEMA.streams[stream].situated_by) or 'the clock alone'})")
    out = []
    for k in sorted(names):
        v = node[k]
        if SCHEMA.situations[k].type == "flag":
            _need(isinstance(v, bool), f"rates: {where}: {k} is true or false, not {v!r}")
        else:
            _need(isinstance(v, int) and not isinstance(v, bool) and v > 0, f"rates: {where}: {k} is a count above 0, not {v!r}")
        out.append((k, v))
    return tuple(out)


def _points(r: dict, stream: str, where: str) -> tuple[Point, ...]:
    """A row's POINTS: its `points` (each `{"clock_ghz", "rate", <situation keys>}`: the SM clock its launches ran at and
    its rate there, in the native unit, in its situation; a point of no clock holds at every clock; the rest its evidence),
    or its one `rate`; a situation the row states is each point's. In the order of their situations and clocks: a row states
    one of `rate` and `points`, a situation one rate of no clock or points at distinct clocks."""
    base = _situation(r, stream, where)
    if "points" not in r:
        return (Point(_positive(r.get("rate"), f"{where}'s rate"), None, base),)
    _need("rate" not in r, f"rates: {where} states a rate and points: a row is one rate, or a list of points")
    given = r["points"]
    _need(isinstance(given, list) and given and all(isinstance(p, dict) for p in given),
          f"rates: {where}: points is a list of {{\"clock_ghz\", \"rate\"}}, one at least")
    out = []
    for p in given:
        own = _situation(p, stream, f"{where}'s point")
        _need(all(dict(base).get(k, v) == v for k, v in own), f"rates: {where}: a point states a situation its row states "
                                                              f"otherwise")
        clock = None if "clock_ghz" not in p else _positive(p["clock_ghz"], f"{where}'s point's clock_ghz")
        out.append(Point(_positive(p.get("rate"), f"{where}'s point's rate"), clock, tuple(sorted({**dict(base), **dict(own)}.items()))))
    return tuple(out)


def _checked(points: tuple[Point, ...], where: str) -> tuple[Point, ...]:
    """A row's points in the order of their situations and clocks, each situation one rate of no clock or points at
    distinct clocks."""
    out = sorted(points, key=lambda p: (tuple((k, str(v)) for k, v in p.situation), p.clock_ghz or 0.0))
    for s in dict.fromkeys(p.situation for p in out):
        clocks = [p.clock_ghz for p in out if p.situation == s]
        said = _said(dict(s))
        _need(None not in clocks or len(clocks) == 1, f"rates: {where} states {said} as a rate of no clock and again")
        _need(len(set(clocks)) == len(clocks), f"rates: {where} states two points at one clock ({said})")
    return tuple(out)


def rates_from(doc) -> Rates:
    """The rates table of a parsed document (`warpline-rates/2`, or `/1` read as its equal, `_from_v1`), validated: the
    device, its SMs, its source, no clock of its own (a rate is in its stream's native unit), each row's stream (one of the schema's
    or `issue.<class>`), its rate or its points (`_points`), SMs and key; no two rows pricing one stream with one key on one
    SM count; each cost's name (one of the schema's), key and cycles, no cost
    stated twice."""
    if isinstance(doc, dict) and doc.get("format") == RATES_V1:
        doc = _from_v1(doc)
    _need(isinstance(doc, dict) and doc.get("format") == RATES_FORMAT, f"rates: not a rates table (format {RATES_FORMAT!r})")
    sms = doc.get("sms")
    _need(not isinstance(sms, bool) and isinstance(sms, int) and sms > 0, "rates: sms is the device's SM count")
    _need("clock_ghz" not in doc, "rates: a table states no clock of its own: each rate is in its stream's native unit (an "
                                  "SM's own a cycle an SM, a device's a nanosecond), a clock-dependent one a list of points "
                                  "each at its clock, reconciled at the clock a floor is asked at")
    source = _source(doc.get("source"))
    #: A ROW A (stream, key, SMs): the rows of a table that state one in different situations (a probe's table writes a
    #: row a situation, each with its own sweep) are one row of their points
    rows: dict[tuple, Rate] = {}
    for i, r in enumerate(doc.get("rows") or []):
        where = f"row {i}"
        _need(isinstance(r, dict), f"rates: {where} is an object")
        stream, key = _row_key(r, r.get("stream"), where)
        row_sms = r.get("sms", sms)
        _need(not isinstance(row_sms, bool) and isinstance(row_sms, int) and 0 < row_sms <= sms,
              f"rates: {where}: sms is the SMs it was measured on, 1 to {sms}")
        _need("clock_ghz" not in r, f"rates: {where} states a clock: a rate is in its stream's native unit, a clock is "
                                    f"its points' (`points`)")
        ident = (stream, key, row_sms)
        points = _points(r, stream, where)
        had = rows.get(ident)
        if had is not None:
            _need(not {p.situation for p in points} & {p.situation for p in had.points},
                  f"rates: {where} prices {stream} {key or ''} on {row_sms} SMs a second time")
            points = had.points + points
        points = _checked(points, where)
        rows[ident] = Rate(stream, max(p.rate for p in points), row_sms, key,
                           had.probe if had else str(r.get("probe", "")), had.check if had else str(r.get("check", "")),
                           points)
    rows = list(rows.values())
    _need(bool(rows), "rates: no rows")
    costs, named = [], set()
    for i, c in enumerate(doc.get("costs") or []):
        where = f"cost {i}"
        _need(isinstance(c, dict), f"rates: {where} is an object")
        spec = SCHEMA.costs.get(c["cost"]) if isinstance(c.get("cost"), str) else None
        _need(spec is not None, f"rates: {where}: no cost {c.get('cost')!r} (the costs: {', '.join(SCHEMA.costs)})")
        _need(all(isinstance(c.get(k), str) and c[k] for k in spec.keyed_by),
              f"rates: {where}: a {spec.name} cost names its {' and '.join(spec.keyed_by)}")
        key = tuple(c[k] for k in spec.keyed_by)
        _need((spec.name, key) not in named, f"rates: {where} states {spec.name} {' '.join(key)} a second time")
        named.add((spec.name, key))
        costs.append(Cost(spec.name, key, _positive(c.get("cycles"), f"{where}'s cycles"), str(c.get("probe", "")),
                          str(c.get("check", ""))))
    return Rates(str(doc.get("device", "")), sms, tuple(rows), source, tuple(costs))


def load_rates(text: str) -> Rates:
    """The rates table of a JSON text (`rates_from`)."""
    return rates_from(_json(text, "rates"))


# ------------------------------------------------------------------------------------------------ cards

@dataclass(frozen=True)
class Card:
    """A card's facts, its architecture's and, where measured, its rates. `c["sm_count"]` is a card fact's value, else its
    architecture's (`c["warp_size"]`)."""
    device: str
    architecture: Architecture
    facts: dict[str, Fact]
    rates: Rates | None = None

    @property
    def slug(self) -> str:
        return slug(self.device)

    def get(self, name: str) -> int | None:
        if name in SCHEMA.card:
            return self.facts[name].value if name in self.facts else None
        return self.architecture.get(name)

    def __getitem__(self, name: str) -> int:
        value = self.get(name)
        _need(value is not None, f"{self.device} states no {name}")
        return value


def _architecture_from(doc, where: str) -> Architecture:
    name = doc.get("architecture")
    _need(isinstance(name, str) and _ARCH.match(name) is not None and _ARCH.match(name).group(1) == name,
          f"{where}: architecture is its name, sm_XY (no feature suffix), not {name!r}")
    _need(set(doc) <= {"format", "architecture", "facts", "about"}, f"{where}: an architecture's file holds format, "
                                                                     f"architecture, facts and about")
    return Architecture(name, _facts(doc.get("facts"), SCHEMA.architecture, where))


def _card_from(doc, where: str) -> Card:
    device = doc.get("card")
    _need(isinstance(device, str) and device.strip(), f"{where}: card is the device's name")
    _need(set(doc) <= {"format", "card", "architecture", "facts", "rates", "about"},
          f"{where}: a card's file holds format, card, architecture, facts, rates and about")
    arch = architecture(doc.get("architecture"))
    facts = _facts(doc.get("facts"), SCHEMA.card, where)
    rates = None
    if "rates" in doc:
        rates = rates_from(doc["rates"])
        _need(rates.device == device, f"{where}: its rates are of {rates.device!r}, not of the card")
        _need(rates.sms == facts["sm_count"].value, f"{where}: its rates are measured on {rates.sms} SMs, the card has "
                                                    f"{facts['sm_count'].value}")
    return Card(device, arch, facts, rates)


def load(text: str, where: str = "facts") -> Architecture | Card:
    """An architecture's or a card's facts of a JSON text (`warpline-facts/1`), validated against the schema."""
    doc = _json(text, where)
    _need(isinstance(doc, dict) and doc.get("format") == FORMAT, f"{where}: not a facts file (format {FORMAT!r})")
    return _card_from(doc, where) if "card" in doc else _architecture_from(doc, where)


def slug(device: str) -> str:
    """A card's file name: its device's name past the vendor's word, lower case, `-` between words (`h100-80gb-hbm3`)."""
    return re.sub(r"[^a-z0-9]+", "-", device.lower().replace("nvidia", "")).strip("-")


def architectures() -> dict[str, Path]:
    """The shipped architectures' files, by name (`sm_90`)."""
    return {p.stem: p for p in sorted(ARCHITECTURES_DIR.glob("*.json"))}


def architecture(name) -> Architecture:
    """The shipped facts of an architecture by its name, a feature suffix dropped (`sm_90a` is `sm_90`'s)."""
    m = _ARCH.match(name) if isinstance(name, str) else None
    found = architectures().get(m.group(1)) if m else None
    _need(found is not None, f"facts: no architecture {name!r} (the shipped: {', '.join(architectures())})")
    arch = load(found.read_text(), str(found.name))
    _need(isinstance(arch, Architecture) and arch.name == m.group(1), f"facts: {found.name} is not {m.group(1)}'s architecture")
    return arch


def common(name: str) -> int:
    """A fact every shipped architecture states alike (`regs_per_thread`, `warp_size`): refused where one differs or none
    states it."""
    values = {a: architecture(a).get(name) for a in architectures()}
    _need(len(set(values.values())) == 1 and None not in values.values(),
          f"facts: {name} is not one value on every architecture ({values})")
    return next(iter(values.values()))


def cards() -> dict[str, Path]:
    """The shipped cards' files, by name (`slug` of the device: `h100-80gb-hbm3`)."""
    return {p.stem: p for p in sorted(CARDS_DIR.glob("*.json"))}


def card(name: str) -> Card:
    """A shipped card by its name or its device's (`NVIDIA H100 80GB HBM3`)."""
    known = cards()
    found = known.get(name) or known.get(slug(name))
    _need(found is not None, f"facts: no card {name!r} (the shipped: {', '.join(known) or 'none'})")
    got = load(found.read_text(), found.name)
    _need(isinstance(got, Card) and got.slug == found.stem, f"facts: {found.name} is not the card {found.stem}'s")
    return got


def rates_of(given: str) -> Rates:
    """The rates a name gives: a file (a rates table, or a card's file with its rates), else a shipped card by its name or
    its device's. A card with no rates measured is refused."""
    path = Path(given)
    if path.is_file():
        doc = _json(path.read_text(), given)
        if isinstance(doc, dict) and doc.get("format") == FORMAT:
            found = load(path.read_text(), given)
        else:
            return rates_from(doc)
    else:
        known = cards()
        if not (known.get(given) or known.get(slug(given))):
            raise FactsError(f"rates: {given!r} is no file and no known card (the shipped: {', '.join(known) or 'none'}; a "
                             f"card's own is the probe's table, docs/specs/floor/floor.md#the-probes)")
        found = card(given)
    _need(isinstance(found, Card) and found.rates is not None, f"rates: {given} holds no rates (a card's file with `rates`)")
    return found.rates
