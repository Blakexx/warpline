---
id: floor/floor
spec: A kernel's floor is its work over a card's rates, computed as a function of the SM clock, and the bounds written from it judge every run of the kernel.
applies-to:
  - "warpline/floor.py"
  - "warpline/pricing.py"
  - "warpline/pricing.cc"
  - "include/warpline/pricing.hpp"
  - "bazel/private/pricing.bzl"
  - "tests/pricing/**"
  - "bazel/private/floor.bzl"
  - "bazel/private/probe.bzl"
  - "bazel/private/recording.bzl"
  - "tests/floor/**"
---
## What

### The floor: a kernel's lower bound, from its work and a card's rates

A FLOOR is what a kernel's work cannot take less than on a card: each stream's work over the rate the card reached on it,
and the stream that binds. It predicts nothing: it is a lower bound, and a project's target is a factor over it. Its inputs:

- the kernel's WORK, a function of its DESCRIPTOR and its CELL (the sizes and names that pick the kernel's instance) to its
  resource use, by phase and by stream, or by CTA class (`warpline-work/1`, [the work function](#the-work-function));
- the card's RATES, a table (`warpline-rates/2`, [the hardware facts](../facts/hardware-facts.md)' form): measured by the probes on the card
  ([the probes](#the-probes)), a card's whose facts warpline ships ([the rates](#the-rates-warpline-rates2)), or
  hand-written from a spec sheet;
- the CELL itself: `--parameters cell.json` (a JSON object) and `--param NAME=VALUE` (a number where it reads as one), and
  the kernel's DESCRIPTOR a work function takes beside it (`--descriptor descriptor.json`, [the work
  function](#work-function-inputs)).

```
python -m warpline floor my.kernels:work --rates h100-80gb-hbm3 --clock 1.98 --parameters cell.json [-o FILE]  # the floor
python -m warpline floor kernel.work.json --rates card.rates.json --clock 1.98 --param ctas=132 \
    --bound kernel.bound.json --factor 1.15 [--tolerance 0.05] [--twin-tolerance 0.05] [--kernel REGEX] \
    [--figure launch/grid_ns]                                                                     # and its bounds
python -m warpline compare stamped.run.manifest.json profiled.run.manifest.json --declare kernel.bound.json  # a run judged
```

The code is the common part's `warpline/floor.py` ([the two modules](../platform/modules.md)); it reads neither module, reads the
rates through the hardware facts (`warpline/facts/`) as any consumer does, and prices through the pricing primitive
([below](#the-pricing-primitive)). The bounds it
writes are judged by the common checkers (`warpline/checkers.py`) over a run's manifests ([the run manifest](../run/run-manifest.md)):
the time on a stamped run's, the counters on a profiled run's. The gate is FLOOR, then BOUND, then CHECK, and it closes a
loop: the floor is priced from the work, and the work is held against what the hardware counted, so a work function that
is wrong is refused on every profiled run, not only a kernel that is slow.

### The work function

THE WORK IS THE DESIGN'S MODEL OF A CTA AS A BLACK BOX: what enters and leaves it (the bytes at each memory level) and the
compute the design requires of it, as a function of the cell. What happens inside the CTA is the implementation's free
choice, bounded only by the rules a project sets on how it must behave; the implementation's objective is a CTA whose
counters match the work's expected counters and whose time comes within the factor of the floor.

<a id="work-function-inputs"></a>

A WORK FUNCTION TAKES THE DESCRIPTOR AND THE CELL, MIRRORING THE KERNEL'S INPUT, AND MODELS ONLY THE WORK DONE (Blake,
2026-12-02): a Python callable `work(descriptor, cell)`, each a dict (the kernel's descriptor, what it is launched with:
`--descriptor FILE`, the build's `descriptor`, `{}` where none is given; and the cell), to the work (a `warpline-work/1`
object, below), named `module.path:function`: `floor` imports it (`warpline.floor.work_function`) and calls it with both, and
the object it returns is validated as a file is (`warpline.floor.work_of`). It reads no rate and no card: the card's facts
reach the price through warpline's pricing ([the pricing primitive](#the-pricing-primitive)), its situations through the
work's declared `warpgroups` and `chain`, its SMs' slots through `ctas_per_sm`, a `footprint` or `persistent`
([CTA classes](#cta-classes)). Its amounts are numbers it computed; the format's expressions
are there for the file form. The FILE FORM, for a project that writes no Python, is the same object as JSON, its amounts
numbers or expressions over its declared `parameters`, the cell's numbers. `tests/tile_work.py` is a work function and
`tests/floor/tile.work.json` the same work as a file.

### The work: `warpline-work/1`

```json
{"format": "warpline-work/1", "kernel": "^my::kernel<", "parameters": ["tokens", "ctas"], "sms": "min(ctas, 132)",
 "phases": [
  {"role": "producer", "phase": "phase.load", "work": {"hbm": {"read": "tokens * 4096"},
                                                       "l2": [{"pattern": "shared", "footprint": 4194304, "bytes": "ctas * 4194304"}]}},
  {"role": "consumer", "phase": "phase.mma", "work": {"tensor": [{"shape": "m16n8k16", "dtype": "f16.f32", "count": "tokens * 64"}],
                                                      "shared": {"read": "tokens * 16384"},
                                                      "issue": {"integer_address": "tokens * 40", "float": "tokens * 16"}}},
  {"role": "consumer", "phase": "phase.store", "work": {"hbm": {"write": "tokens * 256"}}}],
 "overlap": [["producer/phase.load", "consumer/phase.mma"]],
 "serial": {"consumer/phase.store": "why no overlapped form exists within the resources"}}
```

- A PHASE is a role's phase as the [run manifest](../run/run-manifest.md) names it (`roles/<role>/phases/<phase>`: a phase stamped
  at a site named `load` is `phase.load`); its key is `role/phase`. Its WORK is the whole launch's, by kind:
  - `hbm`: `read`, `write`, bytes;
  - `l2`: a list of `{"pattern": "own", "bytes": B}` (lines each SM reads alone, past L1) and `{"pattern": "shared",
    "footprint": F, "bytes": B}` (lines every CTA reads, from a table of F bytes);
  - `shared`: `read`, `write`, bytes;
  - `tensor`: a list of `{"shape", "dtype", "count"}`, MMA warp instructions (a warpgroup MMA's step one of each of its 4
    warps'), each with the SITUATION it runs in where the design fixes it (`warpgroups`, the warpgroups of an SM issuing it
    at once; `chain`, whether each warp's steps form a dependent chain): priced at the points that match ([points by
    situation](#points-by-situation));
  - `reduce`: a list of `{"op", "rows", "bytes"}`, bytes of fp32 reductions into global memory (the card's `global.reduce` cost:
    `op` `red.global.add.f32`, `red.global.add.v2.f32`; `rows` `own` or `spread`), priced by the card's cycles a 128 bytes of
    that operation; `shared_port`: a list of `{"op", "bytes"}`, bytes an async copy lands at the shared-memory port (the card's
    `shared.port` cost: `op` `ld.global.cg`, `cp.async.cg`, `cp.async.ca`). THE COSTS' KINDS ([the pricing
    primitive](#the-pricing-primitive)): every cost the card holds is a kind of work, an SM's own stream of its bytes (a
    cost's cycles a 128 bytes read as 128 bytes over them a cycle), its family the L2's (the reduce drain's lines) or the
    shared memory's (the port): the idle check reads it so; no card that states no such cost prices them (refused: a cost
    with no probe is a gap, never a zero). The reduce drain's bytes are counted with the `l2` counter's (past L1); a landing
    at the port counts nothing of its own: the load's bytes are the `hbm` or `l2` quantity declared beside it.
  - `issue`: warp instructions by class: the checker's instruction classes (`warpline.checker.model.INSTRUCTION_CLASSES`)
    spelled as a loop's `class/<name>` figures are ([the manifest](../checker/manifest.md#a-kernels-figures)): `float`,
    `integer_address`, `shared_load`, ... The MMAs are the `tensor` kind, never an issue class `tensor` (refused: the
    issue stream counts them already, an MMA being a warp instruction issued).
- A value is a number or an EXPRESSION over the declared `parameters`: numbers, the names, `+ - * / // % **`, parentheses,
  `min`, `max`, `ceil`, `floor`. A name not declared is refused at load; a declared one not given is refused at evaluation.
- `sms`, an expression: the SMs the launch occupies (the table's count where absent); its work spreads evenly over them.
- `overlap`: sets of phases of different roles that run at once (a role's own phases run in sequence).
- `serial`: a phase that runs alone, with the reason no overlapped form exists. It is priced like any other; the
  [idle check](#the-bound-and-the-idle-check) admits it.
- `kernel`: the pattern the bound names (`--kernel` overrides it); `about`: a note.

<a id="cta-classes"></a>

#### CTA classes

A launch whose CTAs differ (Blake, 2026-12-02: one searcher beside N writers; a fixed grid, or a persistent one of resident
CTAs pulling N units) declares CTA CLASSES in place of `phases`, `overlap` and `serial`, each class its own:

```json
{"format": "warpline-work/1", "kernel": "^my::kernel<", "parameters": ["writers"], "ctas_per_sm": 1,
 "classes": [{"name": "searcher", "count": 1, "sms": 1, "phases": [{"role": "search", "phase": "phase.walk", "work": {
                "tensor": [{"shape": "m64n8k16", "dtype": "bf16.f32", "count": 4096, "warpgroups": 1, "chain": true}]}}]},
             {"name": "writer", "count": "writers", "sms": "rest", "phases": [{"role": "write", "phase": "phase.store", "work": {
                "hbm": {"write": 65536}}}]}]}
```

- A class's `count` is its CTAs (an expression, a whole number); its phases' work is ONE CTA's. A phase is one class's (no
  key twice); an overlap set's phases are one class's.
- THE SMS A CLASS RUNS ON (SMs per role; Blake, 2026-12-02): `sms` is a count (an expression, a whole number of one or
  more) or `"rest"`; absent, the class runs on every SM of the launch. The classes that count their SMs take them in
  order from SM 0 (the searcher above SM 0), the classes that say `rest` the SMs left (the writers: SMs 1 on), and a class
  is placed only on slots of its SMs. Refused: a count past the launch's SMs, `rest` where the counted classes leave none,
  and a class with CTAs and no slot on its SMs (a persistent launch's slot i is on SM i mod the SMs). In the primitive a
  `CtaClass` states them as `first_sm` and `sms` (0: every SM), the scheduler's slot the one that frees first among
  those of its SMs, a tie the lower slot.
- THE SLOTS: a fixed grid's are its SMs x the CTAs an SM holds at once, `ctas_per_sm` (an expression) or its `footprint`
  (`{"threads", "registers", "shared"}`: a CTA's threads, registers a thread and shared bytes, placed by the card's facts:
  the least of the SM's CTAs, threads, registers and shared memory over the CTA's, `pricing::resident`, the registers
  unrounded so never fewer CTAs than the hardware holds; `--rates` then names a card, not a bare table); a persistent
  launch's are its resident CTAs (`persistent`, an expression), its classes' counts the units they pull.
- THE FLOOR SCHEDULES THE CLASSES (`floor._classed`): each class's CTA priced alone, on one SM, by the pricing primitive (its
  CYCLES, its groups' floors on the SM's own streams at its declared situations, in sequence; and its PEAK, its work on each
  row at the fastest situation), and THE LIST SCHEDULER (`pricing::schedule`, the primitive's) places the classes' CTAs in
  their order, each on the slot that frees first (a tie the lower slot; slot i on SM i mod the SMs, so a wave fills one slot
  of every SM before the next), its slot busy its cycles. An SM takes the larger of its last slot's end and its CTAs' summed
  peak on one row (CTAs resident at once share the SM's pipes: a tensor CTA beside a shared-memory one overlaps, two tensor
  CTAs sum); the launch's SMs' side is the BUSIEST SM's: its waves, its tail and its classes' unevenness in one number
  (`Result.schedule`: its cycles, its SM, its slots' end, its row, the CTAs, slots and waves). No CTA is simulated cycle by
  cycle. HBM and the L2 stay LAUNCH-WIDE: the device's term prices every CTA's work at once (each class's x its count), and
  the counters count the same. The binding row is the busiest SM's summed row where it binds, else the slowest class's
  chain's.

Declaring less work than the kernel does lowers its floor; [the counters](#the-counters) refuse it on a profiled run.
Declaring work no rate row prices is refused (a stream with no probe is a gap, never a zero).

<a id="composing-the-work"></a>

### Composing the work

WORK FUNCTIONS BUILD THE FLOOR'S WORK WITH WARPLINE'S HELPERS IN CODE (Blake, 2026-12-02): "these warpline helpers are just to
build the actual final schema right? its not really a change to what it does today, just how the result is built." Each piece
is priced through the pricing primitive ([the pricing primitive](#the-pricing-primitive)), the same result and the same checks
as the declarative `warpline-work/1` above; only how the object is built changes. A work function returns what
`warpline.compose.work(...)` builds, and `floor.load_work` validates it as it validates a file.

- `piece(role, phase, work=None, about=None, **kinds)`: a role's phase and its work, as the schema's `work` (a dict, or its
  kinds as keywords: `hbm=`, `l2=`, `shared=`, `tensor=`, `issue=`, `reduce=`, `shared_port=`); numbers or expressions over the
  parameters.
- `overlap(a, b, ...)`: pieces that run at once, two or more, of different roles, none serial: one entry of the schema's
  `overlap`, priced at their summed work.
- `then(a, b, ...)`: pieces, overlaps and sequences in sequence: the phases in the order given (a role's phases keep their
  order); the order across roles is the writer's.
- `serial(piece, why=...)`: the piece runs alone, and `why` is the reason no overlapped form exists within the resources, kept
  as the schema's `serial` entry. A serial piece without a reason is refused, as the schema refuses it (and so is one in an
  `overlap`).
- `klass(name, count, *parts, sms=)` and `work(*classes, ctas_per_sm=)`: [CTA classes](#cta-classes), each class's parts one
  CTA's work. `work(*parts, kernel=, parameters=, sms=, about=)` is the object.

```python
from warpline.compose import overlap, piece, serial, then, work

def work_of(descriptor, cell):
    n = cell["tokens"]
    return work(
        then(overlap(piece("producer", "phase.load", hbm={"read": n * 4096}),
                     piece("consumer", "phase.mma", tensor=[{"shape": "m16n8k16", "dtype": "f16.f32", "count": n * 64}],
                           shared={"read": n * 16384})),
             serial(piece("consumer", "phase.store", hbm={"write": n * 256}),
                    why="why no overlapped form exists within the resources")),
        kernel="^my::kernel<")
```

The object it returns is [the work](#the-work-warpline-work1) of the shape of the first example there: phases, an `overlap` set and a
`serial` reason. `tests/test_compose.py` holds each helper-built work equal to its hand-written declaration (this page's
examples, `tests/floor/*.work.json` in `tests/floor/test_compose_kernels.py`, the graph's tile and its work function) and its
refusals the schema's.

THE DEVICE-SIDE FORM, for a composer that runs on the device (a planning launch's carve): `include/warpline/compose.hpp`
(`@warpline//:compose`), header-only on the primitive, no allocation, no standard library. A `Piece` is a phase's `Usage`s
(`piece(use, count)`; `serial(piece, why)`), a `Group` pieces at once (`overlap(pieces, n)`) or one alone (`alone(&piece)`), and
`then(card, groups, n, sms, clock_ghz, scratch, cap)` prices the sequence through `pricing::price`: each group at its summed
work, the SMs' own streams' floors summed (the chain), the device's streams over the whole work, the launch's the larger
(`Floor`: cycles, nanoseconds, chain, device, the binding row, and an `error` for a serial piece without a reason, a serial piece in
an overlap, an overlap of fewer than two pieces, a scratch too small or a usage no row prices). `//tests/pricing:test_compose_floor`
holds its floor on the H100's generated header to the Python floor's of the same work composed with `warpline.compose`, exactly,
and its refusals to the helpers'; `//tests/pricing:device` compiles it as device code (sm_90a).

### The rates: `warpline-rates/2`

```json
{"format": "warpline-rates/2", "device": "NVIDIA H100 80GB HBM3", "sms": 132,
 "source": {"kind": "measured", "card": "NVIDIA H100 80GB HBM3", "probe": "f219fd8212a2d31340c645da0ab8ef3fd087e800"},
 "rows": [{"stream": "hbm.read", "rate": 3228.0, "sms": 132, "probe": "...", "check": "exact: ..."},
          {"stream": "tensor", "shape": "m16n8k16", "dtype": "f16.f32", "rate": 0.66, "probe": "...", "check": "exact: ..."}, ...]}
```

THE SOURCE says where the rates come from, and a floor prints it: `measured`, with the `card` they were measured on and the
`probe`'s commit (the warpline commit the probe was built from), or `spec`, `{"kind": "spec", "from": "<the spec sheet>"}`,
hand-written from a card's published peaks: a valid lower bound, looser than a measured one (a stream reaches less than its
peak). A table without a source is refused.

THE TABLE'S FORM IS THE HARDWARE FACTS' ([the facts](../facts/hardware-facts.md)): `warpline.facts` reads and validates it (`load_rates`), its
streams, what each covers and its scope are the facts' schema, and the measured tables of well-known cards ship there as
each card's `rates` (`warpline/facts/cards/<name>.json`, the name the device's past the vendor's word, `facts.slug`:
`h100-80gb-hbm3`, the first). `--rates` takes a rates table's file, a card's facts file, or a shipped card's name or its
device's (`--rates h100-80gb-hbm3`, `--rates "NVIDIA H100 80GB HBM3"`; `warpline.facts.rates_of`). A user keeps their own
tables, the probe's of their cards, as files.

A ROW prices one STREAM: `rate` is the stream's work (bytes, MMA instructions, warp instructions) in its scope's NATIVE
UNIT, measured on `sms` SMs (the table's where absent): an SM's OWN stream's (`shared`, `tensor`, `issue`) a cycle an SM,
the DEVICE's (`hbm`, `l2`) a nanosecond, the row's SMs at once. A CLOCK-DEPENDENT ROW IS A LIST OF POINTS (`points`, each
the SM clock its launches ran at and its rate there: a card's recording at several locked clocks, [the probes](#the-probes)),
and its rate at a clock is the faster of the two points nearest it, so the floor stays a lower bound; a row of one `rate`
holds at every clock. A `warpline-rates/1` table (every rate a cycle an SM
at a `clock_ghz`) is read as its equal: an SM's own stream's rate kept, a device's its rate x its clock x its SMs. The
streams and the work each covers:

| stream | covers | key |
|---|---|---|
| `hbm.read`, `hbm.write` | the bytes read, written | |
| `hbm` | both (a copy's rate) | |
| `l2.own` | `l2` own bytes | |
| `l2.shared` | `l2` shared bytes, at a footprint | `footprint` |
| `shared.read`, `shared.write`, `shared` | the bytes read, written, both | |
| `tensor` | the MMAs of one shape and dtype | `shape`, `dtype` |
| `issue` | every class's warp instructions, and the MMAs | |
| `issue.<class>` | the class's | |

- A shared L2 quantity at footprint F is priced by the `l2.shared` row of the largest footprint at most F (a smaller
  footprint reads no slower: the probes' rows show it). THE FOOTPRINT RULE BELOW THE SMALLEST ROW (T283): a footprint under
  the table's smallest row's is priced by that smallest row, never refused: a table that small reads no slower than the
  smallest probed one, so its rate is still a lower bound. The primitive's `prices` states it, so no caller clamps. The rates depend on the pattern and the footprint: the own lines of
  each SM past L1 read slower than one table every SM shares.
- A row that covers two quantities (`hbm`, `shared`) prices their sum at the best of its own rate and its parts': a copy
  streams slower than a read (measured, [the floor's tests](#the-floors-tests)), and a read priced at the copy's rate would be bounded
  too high.
- A row is used only for a launch on the SMs it was measured on: the rate of a device stream depends on how many SMs share
  it (on an H100, an own slice past L1 measured about 31 bytes a cycle an SM on 132 SMs and about 52 on 66).
- An MMA is priced by its `tensor` row (which must exist) and by the `issue` row, whose slot it takes.

<a id="points-by-situation"></a>

#### Points by situation

A RATE THAT DEPENDS ON THE SITUATION IS A LIST OF (SITUATION, PRICE) POINTS, as a clock-dependent one is (Blake,
2026-12-02): a row's `points` each hold a rate and the situation it was measured in, the SM clock its launches ran at and
the stream's situation keys (the facts' schema's `situations`, a stream's `situated_by`, [the rates](../facts/hardware-facts.md#the-rates)).
The `tensor` rows are keyed by the instruction's shape (the row's key) and situated by the warpgroups of an SM issuing it
at once (`warpgroups`, a warpgroup 4 warps), whether its steps form a dependent chain (`chain`) and WHERE ITS A OPERAND COMES
FROM (`a_registers`: true, from registers, a warp-level MMA's fragments or a warpgroup MMA's register-A form; false, from a
shared tile, a warpgroup MMA's descriptor): the probe keeps its whole sweep of situations, every point, not only its best
(a step of m64n8k16 is 18 cycles in one warpgroup's chain, its 4 warp instructions 0.222 a cycle; four warpgroups'
independent accumulators reach the pipe's peak). THE OPERAND SOURCE IS A SITUATION KEY OF THE TENSOR ROWS (Blake, 2026-12-02,
"t266 1 ok"): the probes cover both forms of the warpgroup MMA, so a kernel that folds with A in registers (the carry's)
prices at its own points, never at the shared-A form's; the warp-level MMA's fragments are registers, its rows `a_registers`
true. THE IN-FLIGHT COUNT IS NOT A SITUATION (Blake, 2026-12-02, "2 ok"): the count of independent accumulators or loads a
probe keeps in flight is its own way of reaching the peak WITHIN a situation (the best count kept, the whole sweep in the
recordings, [the probes](#the-probes)), never a key a kernel declares or a row states (`in_flight` is no key of the schema's
`situations`). THE FLOOR PRICES A STEP AT THE POINT MATCHING WHAT THE KERNEL DECLARES: a work's `tensor` quantity states the
situation the design runs it in (`{"shape": "m64n8k16", "dtype": "bf16.f32", "count": ..., "warpgroups": 1, "chain": true,
"a_registers": true}`), and its row's rate there is, of each situation that matches it (a key the quantity does not declare
matches any; a key a point does not state, any declared), the faster of its two points nearest the clock, and the fastest of
those (`warpline.pricing.rate_at`, `speeds`). A quantity that declares none is priced at the fastest situation's, the pipe's
peak: a lower bound for any; a situation no point matches is refused (`holds no point at warpgroups 2`: a gap, never another
situation's rate).

### The floor

- THE FLOOR IS A FUNCTION OF THE SM CLOCK: `floor` is asked at a clock (`--clock GHZ`, `floor.floor(..., clock_ghz)`: a
  run's own, or the one a design is weighed at), each row's rate is its rate there (the faster of its two nearest points),
  and each unit is reconciled there. A phase's floor, on each row that prices its work: the work over the rate, in cycles
  and in nanoseconds. An SM's OWN stream's work over its rate times the SMs is cycles, and its nanoseconds those cycles over
  the clock; a DEVICE stream's work over its rate is nanoseconds, and its cycles those times the clock. The row largest in
  nanoseconds BINDS the phase.
- Each SM runs the phases IN SEQUENCE, in the declaration's order; an OVERLAP set runs at once, its floor the largest, over the
  rows, of its members' summed work on the row (the largest member's where their streams differ; more where two share one).
- THE LAUNCH FLOOR is the larger of two terms: the SMs' CHAIN, the groups' floors on the SMs' own streams summed, and the
  DEVICE's, each device stream's work over the whole launch at its rate. The CTAs need not pass a phase together, so a device
  stream one SM leaves idle in its compute phase another SM may fill in its load phase: a sum of phases on HBM is no lower
  bound (measured on the `serial` test kernel, [below](#the-floors-tests), on an RTX 3080 Ti: its grid ran in 821 us, its phases'
  sum on HBM and the float pipe is 1.07 ms). The binding row is the larger term's.
- So the launch floor at a clock f is max(C / f, N), C the chain's cycles and N the device's nanoseconds, each fixed on a
  PIECE of the clock (between the clocks at which some row's two nearest points change; one piece where no row has
  points), and the CROSSOVER clock C / N is where the binding stream changes: below it an SM's own stream binds, above it
  the device's (`Result.pieces`, `Result.at(f)`, `Result.crossover_ghz`).

`floor` prints the rates' source, the clock it is asked at, a phase a line, each overlap set, the chain, the device and the
launch, the floor at any clock (each piece's two TERMS, C cycles and N nanoseconds, never one time: the chain's cycles over a
clock in GHz are nanoseconds, so a piece of 1.19 million cycles and 126 microseconds at 1.04 GHz floors at the chain's
1.14 milliseconds; the listing prints each piece's floor at its ends and the term that binds there, T283) and the crossover, which phases the
binding stream's family is busy in (IDLE where neither its own work nor a declared overlap is, nor a `serial`), each
counted stream's expected count and band, and the metrics to profile with; `--json` gives the same.

<a id="the-pricing-primitive"></a>

### The pricing primitive

WARPLINE OWNS PRICING AS ONE C++ PRIMITIVE, CALLABLE ON THE HOST AND THE DEVICE (Blake, 2026-12-02):
`include/warpline/pricing.hpp` (`@warpline//:pricing`), header-only, no allocation and no standard library. A kernel
library's planning pass passes its computed USAGE per resource, each tagged with its SITUATION (`Usage`: a kind of work,
`hbm.read` to `issue`, its key, `{warpgroups, chain}`, its amount), and gets back the COST and WHAT BINDS (`price`: each row's
cycles and nanoseconds into the caller's arrays where given, the largest of every row's, of the SM's own streams' and of
the device's, each with its binding row; or the first usage refused, `kNoRow`, a stream with no probe, or `kNoSituation`, a
situation no point holds). THE COSTS ARE KINDS OF WORK TOO (T283): a card's measured COSTS (`rates.costs`: an operation's
cycles a 128 bytes, `shared.port` and `global.reduce` on the H100) are rows of two more streams, `kSharedPort` and
`kGlobalReduce`, an SM's own, each row one point of rate 128 over its cycles bytes a cycle an SM on the table's SMs
(`Rates.priced`: the facts' rows, then one row a cost), priced as any row is: `kUseSharedPort` (`Usage::op`) and
`kUseGlobalReduce` (`Usage::op`, `Usage::rows`), an amount in bytes, so the cost's cycles are those bytes over 128 times
its cycles over the SMs the work spreads on, its nanoseconds those at the clock, and `Price::binding` names its row when it
binds. A usage whose `op` (and `rows`) no cost states is `kNoRow`. A SHARED L2 USAGE BELOW THE SMALLEST ROW'S FOOTPRINT is
priced by the smallest row (the footprint rule, [the rates](#the-rates-warpline-rates2)). It reads THE CARD'S GENERATED FACTS HEADER: `warpline card-header <card> -o FILE`, in the build
`defs.bzl`'s `warpline_card_header(name, card)` (a cc_library, `#include "warpline/cards/<slug>.hpp"`, never checked in), the
card's facts as `constexpr int`s and its rows and points as one `constexpr` value (`card()`, its `view()` the primitive's
`Card`), kept wherever the caller likes (a local, `__constant__` memory):

    #include "warpline/cards/h100_80gb_hbm3.hpp"
    namespace h100 = warpline::cards::h100_80gb_hbm3;
    constexpr h100::Facts k = h100::card();
    const warpline::pricing::Usage use[] = {{warpline::pricing::kUseTensor, "m64n8k16", "bf16.f32", nullptr, 0, {1, 1, 0}, steps * 4}};  // warpgroups 1, a chain, A from a shared tile
    const warpline::pricing::Price p = warpline::pricing::price(k.view(), use, 1, h100::sm_count, 1, 1.8);  // one CTA's, at 1.8 GHz

The primitive is THE ONE IMPLEMENTATION: which rows price a usage (`prices`: every row whose stream covers its kind at its
key, a shared L2 usage the row of the largest footprint at most its own), a row's rate at a clock and a situation
(`rate_at`, [points by situation](#points-by-situation)), its speed (`speed`: a row of two streams at the best of it and its
parts), and the cost. READERS OF RATES GO THROUGH IT (Blake, 2026-12-02, "5 ok"): the facts hold the data and select nothing
(`Rate` has no `rate_at`), and a reader's rate at a clock and a situation is the binding's (`warpline.pricing.rate_at`,
`warpline.pricing.speed`), one implementation. WARPLINE'S PYTHON FLOOR BINDS THE SAME C++ (`warpline/pricing.py`, entry points version 4, by ctypes over
`//:warpline/_pricing.so`, built from `warpline/pricing.cc`; `WARPLINE_PRICING_LIB` names another): `floor`'s phases, groups,
the device's term, the counters' bands and the streams the counters show are priced through it, and `//tests/pricing:test_pricing`
holds the H100's generated header, priced at compile time (a `static_assert`) and at run time, to the binding's prices over
the card's facts file, the header's streams, scopes and covers to the facts' schema and the binding's rate at a clock and a
situation to the facts' points; `//tests/pricing:device` compiles the header and the primitive as device code (sm_90a).

### The counters

Each COUNTED STREAM is a profiler metric (Nsight Compute's names, the same on Ampere and Hopper) that counts what crosses a
CTA at one level, or one pipe's instructions (`warpline.floor.COUNTERS`):

| stream | metric | x | counts the work's |
|---|---|---|---|
| `hbm.read`, `hbm.write` | `dram__bytes_read.sum`, `dram__bytes_write.sum` | 1 | `hbm` read, write bytes |
| `l2` | `lts__t_sectors_srcunit_tex.sum` | 32 | every byte an SM moves past its L1: `hbm` read and write, `l2` own and shared, `reduce` |
| `shared.read`, `shared.write` | `l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum`, `..._op_st.sum` | 128 | `shared` read, write bytes (a wavefront 128 bytes: a bank conflict counts more) |
| `tensor.hmma`, `tensor.imma` | `sm__inst_executed_pipe_tensor_op_hmma.sum`, `..._imma.sum` | 1 | the `tensor` MMAs of float, integer inputs |
| `tensor.gmma`, `tensor.dmma` | `sm__inst_executed_pipe_tensor_op_gmma.sum`, `..._dmma.sum` | 1 | the warpgroup (`m64...`), double MMAs: Hopper's and the A100's, held where declared |
| `issue` | `sm__inst_executed.sum` | 1 | every warp instruction: the `issue` classes and the MMAs |

A stream every Ampere and Hopper card counts is held even where the work declares nothing on it, at none: a work that
leaves a stream out is refused as surely as one that undercounts it. THE BAND about a stream's expected count (the launch's
work it counts) is `--tolerance` (0.05 by default) of the launch floor's nanoseconds at the slowest row that prices the
stream: the work that stream moves in that share of the floor. A count inside it is a work function right to within that
share of the floor on that stream; a stream no row prices (an integer MMA on a card with no such probe) is held at its count
exactly. The bounds are written on the profiled run manifest's counters (`counters/<metric>`, [the run
manifest](../run/run-manifest.md)):

    my::kernel(...): bound: counters/dram__bytes_read.sum is 1107417088, at most 581331000 declared (hbm.read: the work
      declares 5.53648e+08 bytes (dram__bytes_read.sum x 1); a count above is work the kernel does that its work does not
      declare: UNDER-DECLARED (the band: 0.05 of the floor's 172067 ns at hbm.read))

and OVER-DECLARED for a count below. A run profiled without a counted metric is refused by name (the bound names no field):
profile with the metrics `floor` prints (`warpline.floor.metrics`), `warpline run --profile <them>`. The HMMA pipe counts the
compiler's `HFMA2.MMA` moves too, a few a kernel, within the band.

WHAT IT DOES NOT COUNT: the issue classes one by one (the profiler's pipes are not the checker's classes: `IMAD` runs on the
FMA pipe), and, on Hopper, a warpgroup MMA's operand reads from shared memory and a bulk copy's writes into it, which are not
the LSU's wavefronts the `shared` streams count (`..._op_gmma` counts the first): a Hopper kernel whose shared traffic is
those is not yet held on it.

### The bound and the idle check

`--bound FILE --factor F` writes the declarations ([the manifest's checkers](../checker/manifest.md)) a run's manifests are
judged by:

| declaration | holds |
|---|---|
| `present`, `at_least` 1 | the bound's kernel is in the manifests judged (a bound on no kernel would judge nothing) |
| `floor` `pieces`, `at_most` F | the target, on `--figure`, at the run's own clock |
| `floor` `pieces`, `at_least` 1 | a run under its floor at its own clock refutes the rates or the work declared |
| `idle` | every measured phase is one the binding stream's family is busy in, or declared serial |
| `twin`, `tolerance` T | every stamped run is within T of its plain twin ([the twin](#the-twin-check)) |
| `bound` on `counters/<metric>`, `at_most` and `at_least` | each counted stream within its band ([the counters](#the-counters)) |

A RUN IS JUDGED AT ITS OWN CLOCK (`check: "floor"`, `warpline/checkers.py`): its stamped run manifest records its effective
SM clock, its first scope's launch cycles over its nanoseconds (`launch/clock_ghz`, [the run manifest](../run/run-manifest.md)),
and the check takes the floor there, its piece's max(C / clock, N) in nanoseconds (max(C, N x clock) on `launch/cycles`; the
pieces, each `{"to_ghz", "cycles", "ns"}`, the last every clock above): a run the card throttled is held to the floor of the
clock it ran at, never to another's, and a run with no clock measured is refused.

    my::kernel(...): floor: launch/grid_ns is 4.1e+06, at most 1.1 x the floor 3.5e+06 ns at the run's 1.8 GHz (...)
      the floor at a clock f on the run's piece: max(6.3e+06 cycles / f, 0 ns)

`--figure` is `launch/grid_ns` (default: every scope's launch at once, the span the work declared is the launch's),
`launch/ns` (the first scope's) or `launch/cycles` (the first scope's, against the floor in cycles). Each C and N is rounded at
six significant digits away from refusing the floor's own value. The counters' bands are priced at `--clock`. A stamped
run's manifest and a profiled run's are judged as one (a kernel's fields are those of every manifest that holds it).

THE IDLE CHECK (`check: "idle"`, `warpline/checkers.py`) reads a run manifest's role phases
(`roles/<role>/phases/<phase>/cycles`, `phase#2` as `phase`) and refuses a measured phase that is neither `busy` nor `serial`,
a declared phase no run manifest measures, and a kernel whose run manifests measure no phase:

    my::kernel(...): idle: phase consumer/phase.store (3210 cycles a window) idles hbm: no work on it is declared there, nor in
      a phase declared to run beside it (...)
      fix: overlap it with a phase that moves hbm (an overlap set of the work declared), or declare it serial with the reason ...

WHAT IT DOES NOT MEASURE: whether two roles' phases declared to overlap ran at once. A run manifest's phases carry their
cycles, share, jitter and hold, each in its own role's window, and no start on one frame (the recorder's digest has a
phase's `start` in its role's own window only), so the overlap is the declaration's. A run manifest that gave each phase's
start on the scope's one window (`roles/<role>/phases/<phase>/start`, the roles' windows aligned on one anchor) would let the
check refuse a declared overlap that did not happen.

<a id="the-twin-check"></a>

THE TWIN CHECK (`check: "twin"`, `warpline/checkers.py`; `--twin-tolerance T`, default 0.05): a stamped run's launch and
phases judge the floor only where the stamps left the kernel as it is. Every judged stamped run is timed beside its PLAIN
TWIN, the same kernel with its stamps compiled out, in the same session (the record's `twin`, `Record::twin(plain,
recorded)`; `warpline::run::twin` times both, [the run layer](../../guides/run-layer.md)), and its run manifest carries the pair
(`twin/plain`, `twin/recorded`, [the run manifest](../run/run-manifest.md#the-twin)). The check refuses a stamped run manifest whose
recorded/plain is more than T from 1, a stamped one with no twin (unchecked is never passing) and a kernel with no stamped run
manifest; a profiled run's manifest is not stamped and is not judged by it:

    my::kernel(...): twin: stamped run 1 of 1: recorded 1100 / plain 1000 = 1.1000, more than 0.05 from 1 (the stamps' cost: ...)
      fix: the stamps distort the kernel: stamp less (coarse marks, one detail a run, docs/guides/stamping.md), or measure again ...

The default is the coarse stamps' cost, 1.1-4.4% of a window on the lab carry ([the guide](../../guides/stamping.md#5-coarse-first-then-one-detail-merged-on-anchors)):
a run stamped in more detail is a detail run, read beside the coarse ones and not held to the floor.

### In the build graph

`defs.bzl`'s `warpline_floor_bound` is the floor as a build action: the work (`work`, a declaration's file, or
`work_function`, `module.path:function`, with the `deps` its module is in, and the kernel's `descriptor`, a JSON file), the rates (a file: the project's own table, or a
shipped card's facts, `@warpline//:warpline/facts/cards/h100-80gb-hbm3.json`), the SM clock the floor is asked at
(`clock_ghz`: the bound judges each run at its own, and this one prices the counters' bands), the cell (`parameters`, a
JSON file, and `params`, a name to a value's text), the project's `factor`, the counters' `tolerance`, the twin's
`twin_tolerance` and the `figure`; its default output is the declarations
file, and its output group `floor` the floor's text. A project's gate is then the action and `defs.bzl`'s
`warpline_compare_test` over the kernel's run manifests, stamped and profiled, with no number copied by hand:

    load("@warpline//:defs.bzl", "warpline_compare_test", "warpline_floor_bound")
    warpline_floor_bound(name = "tile_bound", work_function = "my.kernels:tile_work", deps = [":kernels"],
                         rates = "@warpline//:warpline/facts/cards/h100-80gb-hbm3.json", clock_ghz = "1.98",
                         params = {"n": "10"}, factor = "1.15")
    warpline_compare_test(name = "tile_floor", manifests = ["tile.stamped.run.manifest.json",
                                                           "tile.profiled.run.manifest.json"], declare = ":tile_bound")

`declare` takes the bound alone or a list read as one, `declare = [":tile_bound", "tile.coverage.json"]` (`compare
--declare A --declare B`, `declare.joined`): the project's own declarations beside the bound, such as `{"coverage": true, "declarations": [{"check": "waive", ...}]}`, which asks that every
field of the run manifests be held by a bound or waived with its reason (the coverage check, [the manifest's
checkers](../checker/manifest.md)). The bound holds the time and every counter; the project waives what it does not hold.

`//:tile_floor_bound` and `//:tile_floor_function_bound` (the file and the function, `tests/tile_work.py`), judged by
`//:run_manifest_floor_test` and `//:run_manifest_floor_function_test`, are that pair in this repository, over the graph's
stamped run of `sample::tile()` and a profiled one (`tests/floor/tile.counters.csv`), at `tests/floor/tile.rates.json`.

### The probes

THE PROBES ARE GENERIC: `probes/common/` holds the measurement primitives, each a header of its kernels and the host code
that times and checks them, and each architecture's DESCRIPTOR (`probes/sm90a.cu`, `probes/sm80.cu`) is a constant array
that maps every fact of warpline's facts list ([the facts](../facts/hardware-facts.md)) to the primitives that measure it, with their
parameters, or says why it is not measurable there:

    constexpr Answer kSm90a[] = {
        {"hbm.read", global_stream(Global::read)},
        {"l2.shared", l2_stream(L2::shared, 131072), l2_stream(L2::shared, 1048576), ...},
        {"tensor", mma_rate(), wgmma_rate(8), wgmma_rate(16), wgmma_rate(24), wgmma_rate(32), wgmma_rate(40), wgmma_rate(48),
                   wgmma_rate(56), wgmma_rate(64), wgmma_u8_rate()},
        {"sm_count", attribute("cudaDevAttrMultiProcessorCount")},
        {"shared", not_measurable("no primitive measures a mix of shared-memory loads and stores yet: ...")},
        ...};
    int main(int argc, char** argv) { return probes::run<kSm90a>(argc, argv, {"probes/sm90a.cu", 9, 0}); }

The facts list is `probes/common/facts.cuh` (`//:test_probes` holds it to the schema's every fact, in its order), and the
program (`probes/common/program.cuh`'s `run`) refuses to COMPILE a descriptor that leaves a fact unanswered, answers one
twice or answers one the list does not hold (`static_assert`, the compiler's message naming the fact's index,
`Unanswered<I>`). A fact the schema gains is so a fact every descriptor answers, measured or not measurable with why. The
primitives:

| primitive | header | what it writes |
|---|---|---|
| `global_stream(read \| write \| copy)` | `stream.cuh` | the `hbm.read`, `hbm.write`, `hbm` rows: a CTA its own slice of a 1 GiB table once, swept over 2, 4, 8, 16 loads (stores) a thread a trip |
| `l2_stream(own)`, `l2_stream(shared, F)` | `stream.cuh` | `l2.own` (a CTA its own slice past L1, every SM's slice in the L2) and `l2.shared` at footprint F (every CTA one table past L1; a footprint the L2 does not hold is no row), swept over 2, 4, 8, 16, 24 loads a thread a trip (24, the most a thread's registers hold: at 16 the 128 KB footprint's rate still rose), a trip longer than the footprint reading it again |
| `shared_stream(read \| write)` | `shared.cuh` | `shared.read`, `shared.write`: conflict-free 16-byte accesses, swept over 1, 2, 3, 6 a thread a trip (8 KB a CTA each) |
| `mma_rate()`, `issue_rate(mix \| float_pipe)` | `instruction.cuh` | timed instruction loops: `tensor` m16n8k16 f16.f32 (`mma.sync`, its fragments registers: `a_registers` true) at each situation, 4, 8, 12 and 16 warps a CTA (`warpgroups` 1 to 4), each `chain` false (swept over 2, 4, 8, 16, 24 independent accumulators a warp, 24 the most 16 warps' registers hold; ONE warpgroup's CTA, 4 warps, compiles for 128 threads and 255 registers each and is swept on to 32, 48 and 60, 62 spilling: its sweep ends AT A LIMIT (`limit` "registers"), valid where still rising there, the one warp a scheduler's trip carrying its loop's own ~19 cycles, a rate 4a / (6a + 19) for a accumulators) and `chain` true (one accumulator a warp, each MMA into the one before it: one count, `in_flight` 1, its own plateau); fragments read once before the loop; the pipe's peak is 2/3 MMA a cycle an SM, 1.5 cycles each, which no NVIDIA documentation states: it is the floor test's own loop's 0.9998 x 2/3, and the probe's rate must reach it), `issue` (FFMA and LOP3 chains on two pipes, swept over 2, 4, 8 chains a pipe), `issue.float` (512 FFMA a trip, swept over 4, 8, 16, 32 chains) |
| `wgmma_rate(N)` | `wgmma.cuh` | sm_90a's: `tensor` m64nNk16 bf16.f32, N 8, 16, 32, 64 (both operand sources) and 24, 40, 48, 56 (A from registers alone: the value step of a fold at those widths), B a shared tile of ones and A a shared tile (`a_registers` false) or registers read from global memory once before the loop (`a_registers` true: the register-A form, each step its own fragment so the assembler copies none in the loop), at each situation, 1 to 4 warpgroups a CTA (`warpgroups`): `chain` false (each warpgroup's steps alternately into 2 accumulators, swept over 2, 4, 8 steps a commit group, each group's wait for the one before it (`wgmma.wait_group 1`), so the next group's steps issue behind it and the tensor pipe is not drained each trip: a wait for none cost one warpgroup ~64 cycles a group, a rate 4S / (32S + 64) at m64n64k16, never within 1% of its asymptote at S 8) and `chain` true (each warpgroup's steps into one accumulator: a group of 8 steps less a group of 4, over 4, the group's round trip apart; W warpgroups' 4 warp instructions over a step's cycles, the 8-step launch's clock its evidence) |
| `wgmma_u8_rate()` | `wgmma.cuh` | sm_90a's integer step: `tensor` m64n64k32 u8.s32, both operands shared tiles of bytes 1 (`a_registers` false), at each of `wgmma_rate`'s situations, 1 to 4 warpgroups, `chain` false (2, 4, 8 steps a commit group into 2 accumulators) and `chain` true (a group of 8 less a group of 4, over 4); a step adds 32 to every s32 accumulator, exactly, and is one warp instruction in each of the warpgroup's 4 warps, as the value step is |
| `shared_port(op)` | `port.cuh` | the `shared.port` cost of `ld.global.cg`, `cp.async.cg`, `cp.async.ca`: 8 warps of `ldmatrix.x4` beside 8 streaming a 4 MB table the L2 holds, and the ldmatrix warps alone (a card whose L2 or a CTA's shared memory is smaller has none) |
| `reduce_rate(form, lines)` | `reduce.cuh` | the `global.reduce` cost of `red.global.add.f32` and the sm_90 `red.global.add.v2.f32`, into 64 lines of each CTA's own or 1,024 lines every CTA shares, swept over 4, 8, 16 reductions a warp a trip |
| `scatter_reads(R)` | `scatter.cuh` | the `hbm.scatter` MEASURES (R 16, 32, 64 bytes): every thread of a CTA an SM 1,024 independent reads of R bytes (R/16 adjacent `ld.global.cg` of 16 bytes) at hashed, R-aligned addresses of the 1 GiB table, 20 L2s of the H100's, at each L2 fetch granularity the runtime offers (`cudaLimitMaxL2FetchGranularity` 32, 64, 128: set, read back, restored after; a grain the runtime refuses is no row, one read back otherwise an invalid row), swept over 4, 8, 16 loads a thread a trip; a row a (read size, grain): the read bytes a nanosecond, every SM at once. The DRAM bytes a read moved are the profiler's `dram__bytes_read.sum`, which no program reads of itself: `WARPLINE_PROBE_COUNTERS=1` runs one launch a (read size, grain) and prints it for `record_card --ncu` to pair with the counter. It decides whether fsla's `set_l2_fetch_grain` is kept (a grain below the default that moves fewer DRAM bytes a read and so more reads a nanosecond) or dropped |
| `atomic_rate(op, lanes)` | `atomic.cuh` | the `l2.atomic` MEASURES (`atom.global.add.u32` returning, `red.global.add.u32` not; the first lane alone or all 32 at the one address): every warp 4,096 (1 lane) or 256 (32 lanes) atomics of 1, a counter in a 128-byte line of its own, the counter of op `o` of warp `w` the `(w + o) mod K`; ONE COUNTER with 1, 2, 4 ... 64 and all SMs contending, and ALL SMs over K = 2 ... 1,024 counters, swept over 2 to 64 and 112 independent atomics a warp a trip (red's to 128; 32 lanes' 2 to 16): a trip's returns are waited for before the next trip issues, so a returning atom's single lane's rate climbs as T / (T + c) with the atomics a trip (on the H100 1 / rate is about 5.6 + 10 / T cycles an SM, still 1% to 3% a doubling at 64, on its way to 0.18 a cycle an SM where red's reaches 0.1955 from T 32) and the sweep runs to the registers' limit, 112 (the most a thread of 512 holds without spilling; 120 spills): an atom single-lane row still rising there is valid and written `limit: registers`, the most a kernel that keeps that many returns in flight does (ops a warp a whole number of trips: 4,032 at 112); a row a placement (`sms`, `counters`): the atomic operations (a lane's) a nanosecond, the SMs together. Exact: each counter's final value is the operations that landed on it, and a returning atom's old values on a counter are 0 ... n - 1 (their sum checked). It decides what a counter many warps share (a work queue's ticket, a barrier's arrival count) costs as the contenders grow, and whether a spread counter or red's no-return form is cheaper |
| `attribute(name)`, `compute_capability()` | `attribute.cuh` | a fact the card states of itself, a runtime attribute (`sm_count`, `l2_bytes`, and the architecture's `warp_size`, `regs_per_cta`, ...) |

A PRIMITIVE AN ARCHITECTURE LACKS IS GUARDED to the ones that have it: the warpgroup MMA's kernels compile their bodies on
sm_90a alone (`__CUDA_ARCH_FEAT_SM90_ALL`) and its host code refuses a card of another compute capability; the two-wide
reduction is sm_90's. A descriptor's program carries its architecture's SASS alone and refuses a card of another compute
capability (`sm90a` runs on 9.0, `sm80` on any 8.x).

    bazel run @warpline//probes:sm90a -- rates.json COMMIT      # on an H100; COMMIT, the warpline pin's

writes the card's table, its source the card and the commit given, and the facts the card states of itself (`facts`, each
`measured_by` the descriptor at the commit). The programs are PUBLIC and built by the building workspace's own CUDA
toolchain (`defs.bzl`'s `warpline_rates_probe`): a workspace that depends on warpline registers a `warpline_cuda_toolchain`
(its nvcc and the toolkit's files) for `@warpline//probes:cuda_toolchain_type`, and nvcc's host compiler is its own C++
toolchain:

    load("@warpline//:defs.bzl", "warpline_cuda_toolchain")
    warpline_cuda_toolchain(name = "cuda", nvcc = "@my_cuda//:bin/nvcc", files = ["@my_cuda//:toolkit"])
    toolchain(name = "cuda_toolchain", toolchain = ":cuda", toolchain_type = "@warpline//probes:cuda_toolchain_type")
    # MODULE.bazel: register_toolchains("//:cuda_toolchain")

warpline's own build registers its pinned toolkit (`//toolchain:cuda_probe_toolchain`, a dev dependency).

A CTA an SM, 512 threads; each launch records a CTA's nanosecond timer and cycle counter at its start and end, the span the
last end less the first start, the clock the CTAs' mean cycles over nanoseconds, and a launch's rate its work over SMs x
span x clock, a cycle an SM; a row is written in its stream's canonical unit, an SM's own stream's a cycle an SM, the
device's a nanosecond (that rate x the clock x the SMs), and the table states no clock: each count's clock is its
evidence in the sweep (`clock_ghz`, and its rate a cycle an SM there, `per_cycle`). THE TIMED LAUNCH (`probes/common/core.cuh`'s `measure`) is five launches after a warm-up, its rate the best of
them, every run's written beside it. THE PROBES REACH THE HARDWARE'S PEAK: a row's primitive is compiled at each of several
counts of the work a thread or a warp keeps in flight (the loads or stores a trip, the independent accumulators, the chains,
the steps a commit group: each count a kernel of its own, held by the SASS check), each count the timed launch, and THE
SWEEP (`core.cuh`'s `sweep`) takes the best count's: the row is the best of its counts' best of five, the best IN TIME (an
SM's own stream's rate a cycle x the clock its launch ran at, which is the work a nanosecond: the cycle counter cancels
out of it. The counter does not hold as a clock where the load is light -- the H100's `mma.sync` with 2 accumulators read
0.84 a cycle at 0.53 to 0.56 of its lock at every one of 8 locks, a rate a cycle above the plateau of 4, 8 and 16 (0.647 to
0.6645) that the pipe cannot do, and the slowest in time; the same launch's work a nanosecond is sound, its clock reading
is not, so the SM cycle counter undercounts there, as the card's own NVML clock confirmed at every lock of the 2026-12-02 recordings (0.56 of NVML's, NVML's at the lock: [the clocks](../probes/clocks.md#light-load)), and `measure` takes such a launch's clock from NVML: its rate a cycle the work a nanosecond over NVML's clock, the counter's own reading beside it as `counter_ghz`), and writes the count it took
(`in_flight`) and every count's rate and runs (`sweep`). The row reached its PLATEAU (`plateau`) where the best count
is below the sweep's largest, or the largest count's worst run is within 1% of the best run of ANY smaller count (a gain
the runs' own noise holds is no rise, and a flat curve's noise is no ordered one); an SM's own sweep whose counts ran at clocks
differing by a throttle, within 10% (a power throttle: the heavy tensor rows ran 1.71 to 1.80 GHz at one lock) is judged in its rate a cycle as
well, which the clock cannot move; a row that did not is still rising at the sweep's largest count, the hardware's peak
above it. A recording states per row and per cost whether it is VALID (`valid`: its exact check held and, swept, its sweep
reached its plateau or, where its sweep ends at a resource's limit, was still rising there (`limit`); `invalid` says which did not), and a card's recording refuses an invalid one, naming it (widen the
sweep and record again). So a row is the most the hardware did over
the work in flight and the repeats, and a kernel that does more refutes it. A cost is the least of five measurements; a cost
of a rate (`global.reduce`) is swept as a row is, its least count taken. Every launch's result is checked EXACTLY against
the host (each thread's sum of the words it read, every word written, every accumulator, every chain, every float reduced),
and a row or a cost any of whose counts' checks fails is written `valid: false`, its check its reason.

THE CLOCK READING OF A LIGHT LOAD: each count writes the card's own reported SM clock beside the probe's; a launch whose cycle
counter reads under 0.8 of it is settled to the card's clock (`settle_clock`, [the clocks](../probes/clocks.md#light-load)).

THE WORK A TRIP IS THE SASS'S: each primitive prices a trip at its count (`TRIP`, `ACC`, `CHAINS`, `STEPS`, a template
parameter each) or its constants (`kFloatTrip`, `kPortTrip`, `kPortBatch`), and `//probes:sm90a_check` and
`//probes:sm80_check` (warpline's own, on its pinned toolkit) hold each loop's class counts and instructions to them exactly,
every count the sweep runs, in each descriptor's compiled program (`probes/common/declarations.json`, and the warpgroup MMA's
and the two-wide reduction's, sm_90a's alone, `probes/common/sm_90a.declarations.json`), on every build. They found four
things the assembler does: it folds a chain of adds of a constant into one add (so the integer chains are LOP3s each read
by two later steps); it hoists a plain `ld.shared` out of a loop (so the shared primitives use `ld.volatile`); given one
value for an MMA's fragment registers, it copies it into each register every trip, six instructions beside four MMAs (sm_80
reads kernel parameters from the constant bank every trip instead), so the MMA loop reads its fragments from global memory
once, before the loop, and its trip is its MMAs and the loop's own; and sm_80 leaves a loop of over about 200 instructions
by a call (so the issue mix's trip stays under it, every instruction it prices exact, and the float trip's 512 FFMA declare
it).

A CARD'S RECORDING writes its facts file ([the facts](../facts/hardware-facts.md#a-card)) from the probe RUN AT SEVERAL LOCKED SM CLOCKS:
`//probes/record:h100` is the H100's, 8 device actions (`h100_0900` to `h100_1980`, 900 to 1980 MHz, 150 MHz apart) the
router places on a card that serves their needs (`sm_90a`, `gpu_exclusive`, `gpu_clock_lock`: a box whose host agent
locks the clock), each output a directory holding its table and the lock it asked (`locked_mhz`); `//probes/record:card`
writes them into the checkout's card (`probes/record/record_card.py`): the card facts the probe measured as the card's
own, the architecture facts it measured held to the architecture's file (a card that differs is refused), the recordings'
probe commit held to the checkout's (`-dirty` where `probes/` differs from its HEAD), a recording with an invalid row or
cost refused, named with the reason it gave, and THE CLOCK'S POINTS (`merged`): each row a list of points, one a recording
and a situation (the probe writes a row a situation: [points by situation](#points-by-situation)), its count that did the
most work in time there, the SM clock that count's launch actually ran at (a card under tensor load runs below its lock:
the point is where it ran) and its rate there in its native unit; the costs the highest lock's recording's. THE CARD HOLDS
FACTS ONLY: a point is its situation keys, its `clock_ghz` and its `rate` (the floor reads no lock: the clock a point ran
at is the one it prices by), a row its stream, key, SMs and rate or points (a situation whose points are all one rate is
one point of no clock, and a row of one such and no situation that `rate`; a row timed at no clock, a chain's step in the
SM's own cycles, must read alike at every lock), a cost its cycles, and one provenance line, the table's `source` and `about` (the probe's file and commit, the
locks); the runs, sweep, count in flight, plateau, lock, the probe's words and its check stay in the recordings
(`rates.json`). No model is fitted and no scope is tested.

    bazel build //probes/record:h100 --define=probe_commit=$(git rev-parse HEAD)
    bazel run //probes/record:card -- --from .bazel/bin/probes/record/h100_*

THE RECORDING LIVES IN THE RESULTS STORE (fsla-results): `//probes/record:h100.sample` lays the 8
locks' tables out as one SAMPLE DIRECTORY of the store step's contract (`probes/record/sample.py`: `recording.json` its output, each
lock's `rates.json` a part, unchanged), the sample of the label `@warpline//probes/record:h100`, which fsla-devtools' store step stores
(`python3 -m fsla_devtools.results.store_step --records <fsla-results>/records .bazel/bin/probes/record/h100.sample`: warpline has no
environment of fsla-devtools' to run it in). A card is written from the STORED sample's `h100_*` and CITES IT
(`record_card.recording_cited`: its `about` names the label, the run and the sample's path in the store, as fsla cites a record); the 2026-12-02 recordings are
backfilled samples of that label.

`--legacy` writes the card from recordings of the probe before situations (`record_card.LEGACY`, e6b937d: the H100's
shipped card), each read as that probe ran it (`record_card.legacy`), their commit kept as the card's source.

On a machine with the card, `bazel run //probes/record:card -- --probe-bin probes/sm90a.bin` runs the probe at the clock
the card runs at and writes it at once (a row of one rate each). The tables
are 1 GiB each, so 2 GiB of device memory and 1 GiB of host memory.

### The floor's tests

The floor is tested on the card: `tests/floor/floor_kernels.cu` holds four kernels, each with its work declared beside it
(`tests/floor/<name>.work.json`): `stream` (HBM binds), `shared` (shared memory binds), `mma` (the tensor pipe binds) and
`serial` (an HBM load phase, then, behind a barrier, an FFMA phase that moves no byte: declared `serial`, the idle check's
refusal when it is not). Each is stamped (the launch's edges and each window's phases, by warp 0 of each CTA) and runs its
stamped launch inside the run layer's region. Each declares its warp instructions by class as the sm_90a SASS's loops hold
them, which is what the issue counter holds them to. The `mma` kernel reaches the pipe as the probe's does: 16 independent
`m16n8k16` MMAs a warp a trip, its fragments read once from global memory before the loop (so a trip is its MMAs and the
loop's own counter, compare, two no-ops and branch). Dev only: a workspace that depends on warpline never builds them.

THE RECORDING runs each kernel twice through the run layer (`tests/floor/record.py`: `warpline run --stamps`, and
`--profile` with the counters' metrics, the SMs' elapsed cycles, the launch's time and the `SpeedOfLight` section, whose
rules give the details page the columns its reader requires): a stamped run's manifest, a profiled run's counters (the
details page), the launch's parameters and the work declaration the run was recorded against (`work.json`: a kernel changed
since is held against its recording's until it is recorded again), a kernel each, and the card's name and SMs. `//tests/floor:h100_recording` is the
H100's, a device action the router places on a card that serves its needs (`sm_90a`, `gpu_exclusive`, `gpu_counters`; the
profiler leaves the card's clocks as they are, `clock-control=none`); on a machine with a GPU, the profiler's counters
granted to the user (Nsight Compute: `NVreg_RestrictProfilingToAdminUsers=0`, or root), `bazel run //tests/floor:record`
records there. Under a minute of card.

THE TEST (`tests/floor/test_floor_fixtures.py`) holds, for each kernel, at the card's shipped facts and the run's own SM
clock (its stamped run's `launch/clock_ghz`: a tensor-bound run the card throttles is held to the floor of the clock it ran
at): the floor is never above its measured `launch/grid_ns` (but for the runs that refute a row, below) and the launch is CLOSE to it, at most a factor
over it (`CLOSE`: 1.1 where one stream binds, 1.15 for `mma`, whose loop is under the pipe; 1.5 for `serial`, whose floor is its load's alone and whose declared math phase
adds about half the load's time); every counter its work expects is in its band (the floor's own `present`, bounds, `idle`
and counters' declarations pass on its run manifests, the profiled one written from the details page as `warpline run` writes
it); the stream the floor names is the one the counters show (the binding row's family leads the counters' shares of the
rows' rates over the run's elapsed cycles); a deliberately wrong work (HBM's read halved or doubled, the issue left out, the
shared read doubled) is refused naming its stream; and the `serial` kernel without its declaration is refused by the idle
check. Every metric the floor expects is recorded, and every stamped run carries its plain twin, which the twin check passes.
Two targets run it:

    bazel test //tests/floor:h100_test                  # THE DEVICE TEST: the kernels run on an H100 (the recording), judged
    bazel run //tests/floor:record -- --from .bazel/bin/tests/floor/h100_recording   # that recording kept as the fixtures
    bazel test //tests/floor:fixtures_h100-80gb-hbm3    # the kept runs, judged with no GPU

`//tests/floor:h100_test` judges the recording the same build made on the card (`--fresh`). The recording kept as test data,
`tests/floor/fixtures/<device>/`, is judged by `//tests/floor:fixtures_<device>`, generated for each recorded device (none
exists until one is recorded), on every build. A run under its floor would be held by name (`REFUTED`; by name and run on
the kept runs, by name on a fresh recording), its floor's own bound left out of its held declarations; on the H100's card
recorded at 8 locked clocks none is: at the clock each ran at, `stream` is 1.013 of its floor, `shared` 1.003, `mma` 1.101
(the recorded run is the kernel before it reached the pipe: 4 accumulators, its fragments rebuilt every trip, 0.606 MMA a
cycle where the tensor row's points reach 0.6645), `serial` 1.34. The `mma` kernel now reaches the pipe (16 accumulators,
fragments read once); its `CLOSE` stays 1.15 until a recording of it proves 1.1, and `tests/floor/fixtures/` holds the old
run with its own `work.json`.

## Why

Blake (2026-12-01): "Shouldn't warpline compute per clock floors ... The floor model just gives resource usage, and it knows how those scale in terms of time wrt clock. And then when you run a kernel, the manifest records the clock rate, and compared to warpline floor at that rate?"; "Ok that makes sense yeah, things should be stored in their canonical units and reconciled".

Blake (2026-12-01): hardware and kernel only: "warpline holds the hardware facts, warpline.floor gives a kernel structure's floor for given cells, the real kernel is measured against it".
