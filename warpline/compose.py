"""COMPOSING THE WORK (docs/specs/floor/floor.md#composing-the-work): a work function builds the floor's work in code from
pieces, and the result is the `warpline-work/1` object the floor reads (a file's declaration, validated by `floor.load_work`
as ever): only how it is built changes, never what it says or how it is priced.

- `piece(role, phase, work)`: a role's phase and its work (`hbm=`, `issue=`, ... as the schema's `work`, numbers or
  expressions over the parameters);
- `overlap(a, b, ...)`: pieces that run at once (of different roles; priced at their summed work);
- `then(a, b, ...)`: pieces, overlaps and sequences in sequence (each role's phases keep their order);
- `serial(piece, why=...)`: a piece that runs alone, with the reason no overlapped form exists (refused without one);
- `klass(name, count, *parts, sms=)`: a CTA class's parts, one CTA's work, for `work(..., ctas_per_sm=)`;
- `work(*parts, kernel=, parameters=, ...)`: the object.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .floor import FloorError, REST, WORK_FORMAT, load_work

__all__ = ["Piece", "Composition", "Class", "piece", "overlap", "then", "serial", "klass", "work", "REST"]


@dataclass(frozen=True)
class Piece:
    """A role's phase and its work (`warpline-work/1`'s phase), `why` set where it runs alone (`serial`)."""
    role: str
    phase: str
    work: dict
    about: str | None = None
    why: str | None = None

    @property
    def key(self) -> str:
        return f"{self.role}/{self.phase}"

    def as_phase(self) -> dict:
        out = {"role": self.role, "phase": self.phase, "work": self.work}
        if self.about is not None:
            out["about"] = self.about
        return out


@dataclass(frozen=True)
class Composition:
    """Pieces in the order they run, the sets of them that run at once and the reasons of those that run alone."""
    pieces: tuple[Piece, ...] = ()
    overlaps: tuple[tuple[str, ...], ...] = ()
    reasons: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Class:
    """A CTA class (`warpline-work/1`'s `classes`): its CTAs, the SMs it runs on and its composition, one CTA's work."""
    name: str
    count: object
    sms: object
    parts: Composition
    about: str | None = None


def _reason(why, key: str) -> str:
    if not isinstance(why, str) or not why.strip():
        raise FloorError(f"work: the serial phase {key!r} needs its reason (why no overlapped form exists)")
    return why


def piece(role: str, phase: str, work: dict | None = None, *, about: str | None = None, **kinds) -> Piece:
    """The role's phase with its work: a dict as the schema's (`{"hbm": {"read": n}}`), and/or kinds as keywords
    (`hbm={"read": n}`, `tensor=[...]`); a kind given twice is refused. Validated whole by `work`."""
    work = dict(work or {})
    twice = sorted(set(work) & set(kinds))
    if twice:
        raise FloorError(f"work: {role}/{phase} gives {', '.join(twice)} twice")
    return Piece(role, phase, {**work, **kinds}, about)


def _compose(parts, where: str) -> Composition:
    pieces, overlaps, reasons = [], [], {}
    for p in parts:
        if isinstance(p, Piece):
            p = Composition((p,), (), {p.key: p.why} if p.why is not None else {})
        if not isinstance(p, Composition):
            raise FloorError(f"work: {where} composes pieces, overlaps and sequences, not {type(p).__name__}")
        pieces += p.pieces
        overlaps += p.overlaps
        reasons.update(p.reasons)
    return Composition(tuple(pieces), tuple(overlaps), reasons)


def overlap(*pieces: Piece) -> Composition:
    """Pieces that run at once: two or more, of different roles (a role's own phases run in sequence), none serial."""
    if len(pieces) < 2 or not all(isinstance(p, Piece) for p in pieces):
        raise FloorError("work: an overlap is two or more pieces (`piece(...)`) that run at once")
    keys = tuple(p.key for p in pieces)
    if len(set(keys)) != len(keys):
        raise FloorError("work: an overlap names a piece twice")
    if len({p.role for p in pieces}) != len(pieces):
        raise FloorError(f"work: overlap {', '.join(keys)} holds two phases of one role: a role's phases run in sequence")
    alone = [p.key for p in pieces if p.why is not None]
    if alone:
        raise FloorError(f"work: {alone[0]!r} is serial: it runs alone, so it is in no overlap")
    return Composition(pieces, (keys,), {})


def then(*parts) -> Composition:
    """Pieces, overlaps and sequences in sequence: the phases in the order given, each overlap's members together."""
    return _compose(parts, "then")


def serial(p: Piece, *, why: str | None = None) -> Piece:
    """The piece, run alone, with the reason no overlapped form exists within the resources (refused without one)."""
    if not isinstance(p, Piece):
        raise FloorError("work: serial marks one piece (`piece(...)`)")
    return Piece(p.role, p.phase, p.work, p.about, _reason(why, p.key))


def klass(name: str, count, *parts, sms=None, about: str | None = None) -> Class:
    """A CTA class of `count` CTAs on `sms` SMs (a count, an expression or `REST`; None: every SM), its parts one CTA's."""
    return Class(name, count, sms, _compose(parts, f"class {name}"), about)


def work(*parts, kernel: str | None = None, parameters=(), sms=None, about: str | None = None, ctas_per_sm=None,
         footprint: dict | None = None, persistent=None) -> dict:
    """THE WORK, a `warpline-work/1` object, validated as a file is (`floor.load_work`): `parts` are the launch's pieces,
    overlaps and sequences, or its CTA classes (`klass`, a launch of classes; then `ctas_per_sm`, `footprint` or
    `persistent` places them)."""
    doc: dict = {"format": WORK_FORMAT}
    if kernel is not None:
        doc["kernel"] = kernel
    if about is not None:
        doc["about"] = about
    if parameters:
        doc["parameters"] = list(parameters)
    if sms is not None:
        doc["sms"] = sms
    classes = [p for p in parts if isinstance(p, Class)]
    if classes and len(classes) != len(parts):
        raise FloorError("work: a launch is pieces or CTA classes, not both")
    for k, v in (("ctas_per_sm", ctas_per_sm), ("footprint", footprint), ("persistent", persistent)):
        if v is not None:
            doc[k] = v
    if classes:
        doc["classes"] = []
        for c in classes:
            entry: dict = {"name": c.name, "count": c.count}
            if c.sms is not None:
                entry["sms"] = c.sms
            if c.about is not None:
                entry["about"] = c.about
            entry.update(_block(c.parts))
            doc["classes"].append(entry)
    else:
        doc.update(_block(_compose(parts, "work")))
    load_work(doc)
    return doc


def _block(c: Composition) -> dict:
    out: dict = {"phases": [p.as_phase() for p in c.pieces]}
    if c.overlaps:
        out["overlap"] = [list(o) for o in c.overlaps]
    if c.reasons:
        out["serial"] = dict(c.reasons)
    return out
