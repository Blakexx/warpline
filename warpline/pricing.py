"""THE PRICING PRIMITIVE, BOUND (docs/specs/floor/floor.md#the-pricing-primitive): warpline's one implementation of pricing is the
header `include/warpline/pricing.hpp` (host and device, header-only, no allocation), and the floor (`warpline.floor`) prices
through it: this module loads the header's functions as a shared library (`warpline/_pricing.so`, built from
`warpline/pricing.cc`; `WARPLINE_PRICING_LIB` names another) by ctypes, gives it a rates table as the header's arrays
(`card_of`), and writes a card's GENERATED FACTS HEADER (`header`: the facts and rates a kernel library's planning pass prices
with on the host or the device, `warpline card-header`, `warpline_card_header` in the build).

- `price(rates, usages, sms, spread, clock_ghz)`: the usages (`Usage`: a kind of work, its key, its situation, its amount)
  priced on the rows measured on `sms` SMs, the work spread over `spread`: each row's cycles and nanoseconds, the binding
  row of every row, the SM's own and the device's, or the first usage refused (`Priced`).
- `rate_at(rates, row, clock_ghz, situation)`: a row's own rate at a clock and a situation: the one selection of its points.
- `speed(rates, row, clock_ghz, situation)`: a row's work a cycle an SM and a nanosecond an SM as it prices.
- `schedule(rates, classes, sms, slots)`: the list scheduler's busiest SM (`Classed`: a CTA class's cycles, its peak on each
  row and its count).
"""
from __future__ import annotations

import ctypes
import os
import re
from dataclasses import dataclass
from pathlib import Path

from .facts import SCHEMA, Card, Point, Rate, Rates

#: the entry points' version this binding reads (`warpline_pricing_version`)
VERSION = 4
#: the library's file, beside this module (the build's `//:warpline/_pricing.so`)
LIBRARY = Path(__file__).with_name("_pricing.so")
#: a refusal's reason (`Refusal`)
PRICED, NO_ROW, NO_SITUATION = 0, 1, 2


class PricingError(ValueError):
    """The library is missing or of another version, in words."""


class _Situation(ctypes.Structure):
    _fields_ = [("warpgroups", ctypes.c_int), ("chain", ctypes.c_int), ("a_registers", ctypes.c_int)]


class _Point(ctypes.Structure):
    _fields_ = [("rate", ctypes.c_double), ("clock_ghz", ctypes.c_double), ("situation", _Situation)]


class _Row(ctypes.Structure):
    _fields_ = [("stream", ctypes.c_int), ("shape", ctypes.c_char_p), ("dtype", ctypes.c_char_p), ("klass", ctypes.c_char_p),
                ("footprint", ctypes.c_longlong), ("sms", ctypes.c_int), ("first", ctypes.c_int), ("count", ctypes.c_int),
                ("label", ctypes.c_char_p), ("op", ctypes.c_char_p), ("rows", ctypes.c_char_p)]


class _Card(ctypes.Structure):
    _fields_ = [("device", ctypes.c_char_p), ("sms", ctypes.c_int), ("rows", ctypes.POINTER(_Row)), ("n_rows", ctypes.c_int),
                ("points", ctypes.POINTER(_Point))]


class _Usage(ctypes.Structure):
    _fields_ = [("kind", ctypes.c_int), ("shape", ctypes.c_char_p), ("dtype", ctypes.c_char_p), ("klass", ctypes.c_char_p),
                ("footprint", ctypes.c_longlong), ("situation", _Situation), ("amount", ctypes.c_double),
                ("op", ctypes.c_char_p), ("rows", ctypes.c_char_p)]


class _Price(ctypes.Structure):
    _fields_ = [("cycles", ctypes.c_double), ("ns", ctypes.c_double), ("binding", ctypes.c_int),
                ("own_cycles", ctypes.c_double), ("own_ns", ctypes.c_double), ("own_binding", ctypes.c_int),
                ("device_cycles", ctypes.c_double), ("device_ns", ctypes.c_double), ("device_binding", ctypes.c_int),
                ("refused", ctypes.c_int), ("why", ctypes.c_int)]


class _Speed(ctypes.Structure):
    _fields_ = [("cycle", ctypes.c_double), ("ns", ctypes.c_double)]


class _CtaClass(ctypes.Structure):
    _fields_ = [("cycles", ctypes.c_double), ("peak", ctypes.POINTER(ctypes.c_double)), ("count", ctypes.c_longlong),
                ("first_sm", ctypes.c_int), ("sms", ctypes.c_int)]


class _Limits(ctypes.Structure):
    _fields_ = [(name, ctypes.c_longlong) for name in ("max_ctas_per_sm", "max_threads_per_sm", "max_threads_per_cta",
                                                         "regs_per_sm", "regs_per_cta", "regs_per_thread", "smem_per_sm",
                                                         "smem_per_cta_optin")]


class _Schedule(ctypes.Structure):
    _fields_ = [("cycles", ctypes.c_double), ("busiest", ctypes.c_int), ("slot_cycles", ctypes.c_double),
                ("peak_cycles", ctypes.c_double), ("peak_row", ctypes.c_int), ("ctas", ctypes.c_longlong),
                ("slots", ctypes.c_int), ("waves", ctypes.c_longlong)]


_LIB = None


def library() -> ctypes.CDLL:
    """The header's functions, loaded once: `WARPLINE_PRICING_LIB`, else `_pricing.so` beside this module."""
    global _LIB
    if _LIB is not None:
        return _LIB
    path = Path(os.environ.get("WARPLINE_PRICING_LIB") or LIBRARY)
    if not path.is_file():
        raise PricingError(f"the pricing primitive's library {path} is not built: `bazel build @warpline//:warpline/_pricing.so` "
                           f"(the floor prices through include/warpline/pricing.hpp; WARPLINE_PRICING_LIB names a built one)")
    lib = ctypes.CDLL(str(path))
    if lib.warpline_pricing_version() != VERSION:
        raise PricingError(f"{path} is the pricing primitive's entry points {lib.warpline_pricing_version()}, this binding "
                           f"reads {VERSION}: build it from this checkout")
    for name in ("warpline_pricing_stream_name", "warpline_pricing_kind_name"):
        getattr(lib, name).restype = ctypes.c_char_p
    lib.warpline_pricing_rate_at.restype = ctypes.c_double
    lib.warpline_pricing_rate_at.argtypes = [ctypes.POINTER(_Card), ctypes.c_int, ctypes.c_double, _Situation]
    lib.warpline_pricing_speed.argtypes = [ctypes.POINTER(_Card), ctypes.c_int, ctypes.c_double, _Situation,
                                           ctypes.POINTER(_Speed)]
    lib.warpline_pricing_prices.argtypes = [ctypes.POINTER(_Card), ctypes.c_int, ctypes.POINTER(_Usage), ctypes.c_int]
    lib.warpline_pricing_price.argtypes = [ctypes.POINTER(_Card), ctypes.POINTER(_Usage), ctypes.c_int, ctypes.c_int,
                                           ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double),
                                           ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(_Price)]
    lib.warpline_pricing_resident.restype = ctypes.c_longlong
    lib.warpline_pricing_resident.argtypes = [ctypes.c_longlong, ctypes.c_longlong, ctypes.c_longlong, ctypes.POINTER(_Limits)]
    lib.warpline_pricing_schedule.argtypes = [ctypes.POINTER(_Card), ctypes.POINTER(_CtaClass), ctypes.c_int, ctypes.c_int,
                                              ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int),
                                              ctypes.POINTER(_Schedule)]
    _LIB = lib
    return lib


def _names(fn) -> dict[str, int]:
    out, i = {}, 0
    while True:
        name = fn(i).decode()
        if not name:
            return out
        out[name] = i
        i += 1


def streams() -> dict[str, int]:
    """The header's streams by name, its enum's order (`Stream`)."""
    return _names(library().warpline_pricing_stream_name)


def kinds() -> dict[str, int]:
    """The header's kinds of work by name (`Kind`): the floor's quantities'."""
    return _names(library().warpline_pricing_kind_name)


def _situation(given) -> _Situation:
    """A situation (`(name, value)` pairs or a dict; a key not given, any) as the header's: warpgroups 0, chain and
    a_registers -1 where not stated."""
    s = dict(given or ())
    flag = lambda k: -1 if k not in s else int(bool(s[k]))  # noqa: E731
    return _Situation(int(s.get("warpgroups", 0)), flag("chain"), flag("a_registers"))


def _text(v) -> bytes | None:
    return None if v is None else str(v).encode()


@dataclass
class _Built:
    """A rates table as the header's arrays, kept alive with the texts they point at."""
    rates: Rates
    card: _Card
    rows: ctypes.Array
    points: ctypes.Array
    keep: list


_CARDS: dict[int, _Built] = {}


def cost_key(r: Rate) -> tuple[tuple, bool]:
    """A row's cost key (`op`, `rows`: None where the stream has none) and whether the row is a COST's (`Rates.priced`)."""
    if r.stream not in SCHEMA.costs:
        return (None, None), False
    keys = SCHEMA.costs[r.stream].keyed_by
    return tuple(r.key[keys.index(k)] if k in keys else None for k in ("op", "rows")), True


def card_of(rates: Rates) -> _Built:
    """The rates table as the header's `Card` (its rows in the table's order, each its points: a row of one rate is one point
    of no situation), made once a table."""
    built = _CARDS.get(id(rates))
    if built is not None and built.rates is rates:
        return built
    names = streams()
    keep: list = []
    points: list[_Point] = []
    rows: list[_Row] = []
    for r in rates.priced:
        mine = r.points or (Point(r.rate),)
        first = len(points)
        for p in mine:
            points.append(_Point(p.rate, p.clock_ghz or 0.0, _situation(p.situation)))
        shape, dtype = (r.key if r.stream == "tensor" else (None, None))
        klass = r.key[0] if r.stream == "issue" and r.key else None
        footprint = r.key[0] if r.stream == "l2.shared" else 0
        costed, _ = cost_key(r)
        texts = [_text(x) for x in (shape, dtype, klass, r.label, *costed)]
        keep += texts
        rows.append(_Row(names[r.stream], texts[0], texts[1], texts[2], footprint, r.sms, first, len(mine), texts[3], texts[4],
                         texts[5]))
    row_array = (_Row * len(rows))(*rows)
    point_array = (_Point * len(points))(*points)
    device = _text(rates.device)
    keep.append(device)
    built = _Built(rates, _Card(device, rates.sms, row_array, len(rows), point_array), row_array, point_array, keep)
    if len(_CARDS) > 64:
        _CARDS.clear()
    _CARDS[id(rates)] = built
    return built


@dataclass(frozen=True)
class Usage:
    """An amount of one KIND of work (the floor's quantity kinds: `hbm.read`, `l2.shared`, `tensor`, `issue`, ...) at its
    key (a tensor's shape and dtype, an issue class, a shared L2 footprint, a cost's `op` and `rows`), in its situation
    (`(name, value)` pairs). THE COSTS' KINDS, `shared.port` (a load that hit the L2 landing its bytes at the shared-memory
    port; key `(op,)`) and `global.reduce` (fp32 reductions into global memory; key `(op, rows)`), are priced by the card's
    measured cost of the operation: its cycles a 128 bytes over the amount's bytes."""
    kind: str
    amount: float
    key: tuple = ()
    situation: tuple = ()

    def _c(self, kinds_: dict[str, int], keep: list) -> _Usage:
        shape, dtype = self.key if self.kind == "tensor" else (None, None)
        klass = self.key[0] if self.kind == "issue" and self.key else None
        footprint = self.key[0] if self.kind == "l2.shared" else 0
        op, rows = (self.key + (None, None))[:2] if self.kind in SCHEMA.costs else (None, None)
        texts = [_text(x) for x in (shape, dtype, klass, op, rows)]
        keep += texts
        return _Usage(kinds_[self.kind], texts[0], texts[1], texts[2], footprint, _situation(self.situation), float(self.amount),
                      texts[3], texts[4])


@dataclass(frozen=True)
class Priced:
    """A PRICE: each row that prices a usage (`rows`: the Rate, its cycles, its nanoseconds, in the table's order), the
    cycles and nanoseconds and the binding row of every row (`binding`), of the SM's own streams (`own`) and of the device's
    (`device`), each `(cycles, ns, Rate | None)`; or `refused`, the index of the first usage no row prices (`why`: `NO_ROW`,
    `NO_SITUATION`)."""
    cycles: float
    ns: float
    binding: Rate | None
    own: tuple
    device: tuple
    rows: tuple
    refused: int
    why: int


def price(rates: Rates, usages: list[Usage], sms: int, spread: float, clock_ghz: float) -> Priced:
    """The usages priced on the table's rows measured on `sms` SMs, the work spread over `spread` SMs, at the SM clock
    `clock_ghz` (`warpline::pricing::price`)."""
    lib, built = library(), card_of(rates)
    keep: list = []
    ks = kinds()
    use = (_Usage * max(1, len(usages)))(*[u._c(ks, keep) for u in usages])
    rows = rates.priced
    n = len(rows)
    cycles, ns, used = (ctypes.c_double * n)(), (ctypes.c_double * n)(), (ctypes.c_int * n)()
    out = _Price()
    lib.warpline_pricing_price(ctypes.byref(built.card), use, len(usages), sms, float(spread), float(clock_ghz), cycles, ns,
                               used, ctypes.byref(out))

    def row(i: int) -> Rate | None:
        return rows[i] if i >= 0 else None
    return Priced(out.cycles, out.ns, row(out.binding), (out.own_cycles, out.own_ns, row(out.own_binding)),
                  (out.device_cycles, out.device_ns, row(out.device_binding)),
                  tuple((rows[i], cycles[i], ns[i]) for i in range(n) if used[i]), out.refused, out.why)


def prices(rates: Rates, row: Rate, usage: Usage, sms: int) -> bool:
    """Whether `row` prices the usage on `sms` SMs (`warpline::pricing::prices`)."""
    lib, built = library(), card_of(rates)
    keep: list = []
    c = usage._c(kinds(), keep)
    return bool(lib.warpline_pricing_prices(ctypes.byref(built.card), rates.priced.index(row), ctypes.byref(c), sms))


def rate_at(rates: Rates, row: Rate, clock_ghz: float, situation=()) -> float:
    """A row's own rate in its native unit at the SM clock in the declared situation (a key of the stream's `situated_by`
    to its value; a key not declared, any value): of each of its situations the declared one matches, the faster of its two
    points nearest the clock, and the fastest of those; 0 where no point matches it (a gap, never another situation's rate).
    THE ONE IMPLEMENTATION of the selection (`warpline::pricing::rate_at`): readers of rates go through it. A key the
    row's stream is not situated by is refused."""
    situated = SCHEMA.streams[row.stream].situated_by if row.stream in SCHEMA.streams else ()
    unknown = sorted(set(dict(situation or ())) - set(situated))
    if unknown:
        raise PricingError(f"rates: {row.label}: {', '.join(unknown)} is no situation of {row.stream} (its: "
                           f"{', '.join(situated) or 'the clock alone'})")
    lib, built = library(), card_of(rates)
    return lib.warpline_pricing_rate_at(ctypes.byref(built.card), rates.priced.index(row), float(clock_ghz), _situation(situation))


def speed(rates: Rates, row: Rate, clock_ghz: float, situation=()) -> tuple[float, float]:
    """A row's work a cycle an SM and a nanosecond an SM as it prices, at the SM clock in the declared situation (0, 0 where
    no point matches it): `warpline::pricing::speed`."""
    lib, built = library(), card_of(rates)
    out = _Speed()
    lib.warpline_pricing_speed(ctypes.byref(built.card), rates.priced.index(row), float(clock_ghz), _situation(situation),
                               ctypes.byref(out))
    return out.cycle, out.ns


@dataclass(frozen=True)
class Classed:
    """A CTA CLASS as the scheduler takes it: `count` CTAs (or units), each `cycles` alone at its declared situations, and its
    `peak` cycles on each of the table's rows (the table's order; a device row's not read). It runs on `sms` SMs from SM
    `first_sm` (SMs per role; 0: every SM of the launch)."""
    cycles: float
    peak: tuple
    count: int
    first_sm: int = 0
    sms: int = 0


@dataclass(frozen=True)
class Scheduled:
    """The list scheduler's answer: the busiest SM's cycles and index, its last slot's end and its largest row's summed work
    (and that row), the CTAs placed, the slots and the waves."""
    cycles: float
    busiest: int
    slot_cycles: float
    peak_cycles: float
    peak_row: Rate | None
    ctas: int
    slots: int
    waves: int


def resident(card: Card, threads: int, registers: int, shared: int) -> int:
    """The CTAs of a footprint an SM of the card holds at once (`warpline::pricing::resident`): 0 where one does not fit."""
    limits = _Limits(*(card[name] for name, _ in _Limits._fields_))
    return int(library().warpline_pricing_resident(threads, registers, shared, ctypes.byref(limits)))


def schedule(rates: Rates, classes: list[Classed], sms: int, slots: int) -> Scheduled:
    """The classes' CTAs, in order, each to the slot that frees first, slot i on SM i mod `sms`
    (`warpline::pricing::schedule`)."""
    lib, built = library(), card_of(rates)
    n = len(rates.priced)
    peaks = [(ctypes.c_double * n)(*c.peak) for c in classes]
    given = (_CtaClass * max(1, len(classes)))(*[_CtaClass(c.cycles, p, int(c.count), int(c.first_sm), int(c.sms)) for c, p in zip(classes, peaks)])
    scratch = (ctypes.c_double * (slots + sms * n))()
    heap = (ctypes.c_int * max(1, slots))()
    out = _Schedule()
    lib.warpline_pricing_schedule(ctypes.byref(built.card), given, len(classes), sms, slots, scratch, heap, ctypes.byref(out))
    return Scheduled(out.cycles, out.busiest, out.slot_cycles, out.peak_cycles,
                     rates.priced[out.peak_row] if out.peak_row >= 0 else None, out.ctas, out.slots, out.waves)


# ------------------------------------------------------------------------------------------------ the generated facts header

def _cxx_text(v) -> str:
    return "nullptr" if v is None else '"' + str(v).replace("\\", "\\\\").replace('"', '\\"') + '"'


def _cxx_double(v: float) -> str:
    return repr(float(v))


def enumerator(stream: str) -> str:
    """A stream's enumerator in the header (`Stream`): `hbm.read` is `kHbmRead`, `l2.shared` `kL2Shared`."""
    return "::warpline::pricing::k" + "".join(part.capitalize() for part in stream.split("."))


def namespace_of(name: str) -> str:
    """A card's slug as a C++ namespace's name: `h100-80gb-hbm3` is `h100_80gb_hbm3`."""
    out = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return out if out and not out[0].isdigit() else "card_" + out


def header(given: Card | Rates, source: str) -> str:
    """THE CARD'S GENERATED FACTS HEADER (`warpline/cards/<slug>.hpp`): the card's facts (its own and its architecture's, an
    `int` each) and its rates as the pricing primitive's arrays, a `Facts` value (`card()`, `constexpr` and callable on the
    host and the device: a planning pass keeps it where it likes, a local, `__constant__` memory) whose `view()` is the
    `warpline::pricing::Card` the primitive reads; `source`, the file it was generated from, named in its first line. A
    rates table alone has no facts: only its rates."""
    rates = given.rates if isinstance(given, Card) else given
    if rates is None:
        raise PricingError(f"{source}: the card holds no rates: its recording writes them")
    space = namespace_of(given.slug if isinstance(given, Card) else rates.device.replace("NVIDIA", ""))
    out = [f"// warpline/cards/{space}.hpp -- GENERATED by `warpline card-header` from {source} (docs/specs/floor/floor.md#the-pricing-primitive)",
           "// -- do not edit. The card's facts and its rates as the pricing primitive reads them (include/warpline/pricing.hpp).",
           "#pragma once", "", '#include "warpline/pricing.hpp"', "", "// clang-format off",
           f"namespace warpline::cards::{space} {{", ""]
    if isinstance(given, Card):
        out.append(f"//: {given.device}'s facts: its own ({', '.join(SCHEMA.card)}) and its architecture's ({given.architecture.name})")
        for name in [*SCHEMA.card, *SCHEMA.architecture]:
            if given.get(name) is not None:
                out.append(f"inline constexpr int {name} = {given[name]};")
        out.append("")
    rows, points = [], []
    for r in rates.priced:
        first = len(points)
        for p in r.points or (Point(r.rate),):
            s = _situation(p.situation)
            points.append(f"{{{_cxx_double(p.rate)}, {_cxx_double(p.clock_ghz or 0.0)}, {{{s.warpgroups}, {s.chain}, {s.a_registers}}}}}")
        shape, dtype = r.key if r.stream == "tensor" else (None, None)
        klass = r.key[0] if r.stream == "issue" and r.key else None
        footprint = r.key[0] if r.stream == "l2.shared" else 0
        op, rows_key = cost_key(r)[0]
        rows.append(f"{{{enumerator(r.stream)}, {_cxx_text(shape)}, {_cxx_text(dtype)}, {_cxx_text(klass)}, {footprint}LL, {r.sms}, "
                    f"{first}, {len(points) - first}, {_cxx_text(r.label)}, {_cxx_text(op)}, {_cxx_text(rows_key)}}}")
    out += [f"//: {rates.device}'s rates ({rates.said}): {len(rows)} rows, {len(points)} points",
            f"inline constexpr int kRows = {len(rows)}, kPoints = {len(points)};", "",
            "struct Facts {", "  ::warpline::pricing::Row rows[kRows];", "  ::warpline::pricing::Point points[kPoints];",
            "  WARPLINE_PRICING_FN constexpr ::warpline::pricing::Card view() const {",
            f"    return ::warpline::pricing::Card{{{_cxx_text(rates.device)}, {rates.sms}, rows, kRows, points}};", "  }", "};", "",
            "WARPLINE_PRICING_FN constexpr Facts card() {", "  return Facts{{"]
    out += [f"      {row}," for row in rows]
    out += ["    }, {"]
    out += [f"      {p}," for p in points]
    out += ["    }};", "}", "", f"}}  // namespace warpline::cards::{space}", "// clang-format on", ""]
    return "\n".join(out)
