---
id: facts/hardware-facts
spec: The standard facts of architectures and cards and a card's measured rates are versioned files with a schema, read by any consumer through a module that imports nothing of warpline's own.
applies-to:
  - "warpline/facts/**"
  - "probes/**"
---
## What

### The hardware facts: architectures, cards and their rates, for any consumer

`warpline/facts/` is the standard facts of GPU hardware as versioned JSON files with a schema, and the Python that reads them
(`warpline.facts`). It is PUBLIC and GENERIC: it imports nothing of warpline, and warpline's own parts read it as any other
consumer does: the floor prices a kernel's work at a card's rates ([the floor](../floor/floor.md)), the checker's step rules read a
warpgroup's warps and a shared-memory wavefront's bytes (`warpline.checker.rules._steps`), and the checker's runner reads the
registers' maximum (`warpline.checker.runner.listable`). Another project's code that needs the same numbers (a hardware
descriptor that prices a design with the cost model the floor prices it with) reads them here, so both price with one set.

| target | what |
| --- | --- |
| `@warpline//:facts` | the Python module and its files (`from warpline import facts`) |
| `@warpline//:facts_files` | the files alone, for a consumer that reads the JSON itself |

### The files

```
warpline/facts/schema.json                    the schema: the facts each kind of file states, the provenances, the rates' streams and costs
warpline/facts/architectures/<sm_XY>.json     an ARCHITECTURE: a compute capability's facts, whatever card has it
warpline/facts/cards/<slug>.json              a CARD: a product's own facts, its architecture, and its measured RATES
```

Every file's `format` is `warpline-facts/1` (`warpline.facts.FORMAT`, from `warpline.facts.VERSION`), the schema's too: a
change that breaks a reader of the files is a new version, and a reader refuses a version it does not know.

A FACT is an integer with its provenance, exactly one of the schema's: `measured_by` (a measurement on the hardware: the
program and its commit), `validated_by` (a check that holds the value where it is read), `documented_by` (the vendor's
document) or `declared_by` (the author's own, with its reason):

    "smem_per_sm": {"value": 233472, "documented_by": "CUDA C++ Programming Guide, ..., column 9.0 (228 KB)"}

A file states every fact the schema requires of its kind and no fact the schema does not name; a fact marked `optional` may
be absent where the hardware has no such part (`warpgroup_warps` on an architecture with no warpgroup MMA).

#### An architecture

    {"format": "warpline-facts/1", "architecture": "sm_90", "facts": {"cc": {...}, "warp_size": {...}, ...}}

| fact | unit | |
| --- | --- | --- |
| `cc` | major x 100 + minor x 10 | the compute capability as `__CUDA_ARCH__` spells it (900) |
| `warp_size` | threads | |
| `schedulers_per_sm` | warp schedulers | each issues one warp instruction a clock |
| `regs_per_thread`, `regs_per_cta`, `regs_per_sm` | 32-bit registers | a thread's maximum, a CTA's, the register file's |
| `max_threads_per_cta`, `max_threads_per_sm` | threads | |
| `max_ctas_per_sm` | CTAs | resident at once |
| `smem_per_sm`, `smem_per_cta_optin` | bytes | an SM's shared memory, a CTA's opt-in maximum |
| `shared_banks`, `shared_bank_bytes` | banks, bytes | a wavefront moves a word from each bank |
| `warpgroup_warps` (optional) | warps | a warpgroup's, which issues one warpgroup MMA together |

The architecture is named without a feature suffix: `sm_90a` and `sm_90` are one hardware, the suffix a build's
(`warpline.facts.architecture` drops it). Shipped: `sm_80`, `sm_86`, `sm_90`, each from the CUDA C++ Programming Guide's
table of technical specifications per compute capability (and the PTX ISA for the warpgroup); a card's recording holds the
ones its probe reads of the card (a runtime attribute each: `cc`, `warp_size`, the registers, threads, CTAs and shared
memory) to the card's architecture's, and refuses a card that differs.

<a id="a-card"></a>

#### A card

    {"format": "warpline-facts/1", "card": "NVIDIA H100 80GB HBM3", "architecture": "sm_90",
     "facts": {"sm_count": {"value": 132, "measured_by": "..."}, "l2_bytes": {"value": 52428800, "documented_by": "..."}},
     "rates": {"format": "warpline-rates/2", "device": "NVIDIA H100 80GB HBM3", "sms": 132, ...}}

`card` is the device's name as the driver reports it; the file's name is its SLUG, the name past the vendor's word, lower
case, `-` between words (`warpline.facts.slug`: `h100-80gb-hbm3`). Its facts are the product's own (`sm_count`, and
`l2_bytes` where stated), its `architecture` names an architecture file whose facts it has as well (`card["warp_size"]`),
and its `rates`, where measured, are its RATES TABLE ([below](#the-rates)): the table's device must be the card's and its SMs
the card's `sm_count`. A card's file is written by hand first, naming the card and its architecture; its RECORDING then
writes the rest from the probe's run ([the probes](../floor/floor.md#the-probes)): the rates, and the card facts the probe measured
(`sm_count`, `l2_bytes`: a runtime attribute each, `measured_by` the probe at its commit), the architecture facts the probe
measured held to the architecture's file (a card that differs is refused), and, recorded at several locked SM clocks,
each row a list of points ([below](#the-rates)). The H100's, at 8 clocks, 900 to 1980 MHz:

    bazel build //probes/record:h100 --define=probe_commit=$(git rev-parse HEAD)
    bazel run //probes/record:card -- --from .bazel/bin/probes/record/h100_*

Shipped: `h100-80gb-hbm3`, its rates measured by the probes at e6b937d at 8 locked SM clocks, 900 to 1980 MHz (under load
the card runs at most about 1.83 GHz at its 1980 lock: that point's clock), each row a list of points; its costs the 1980
lock's recording's. Its recordings predate the situations: `--legacy` wrote it from them (`record_card.legacy`: each tensor
row in the situation that probe ran it, 4 warpgroups of independent accumulators, and each of its `wgmma.step` costs, one
warpgroup's chain of m64nNk16 steps, as a tensor point of 1 warpgroup, `chain` true, 4 warp instructions over the step's
cycles). The SM's own streams (shared memory, the tensor pipe, the issue) show equal points a cycle at every
clock; HBM rises with the SM clock to about 3.22 TB/s at 1.2 GHz and holds there, and the L2 rises with it to about
1.6-1.8 GHz. No floor test's run is under its floor at the clock it ran at ([the floor's tests](../floor/floor.md#the-floors-tests)).

A FACT'S ONLY MEASURED SOURCE IS WARPLINE'S OWN PROBE RUN: each architecture's descriptor (`probes/sm90a.cu`) answers every
fact of the schema, measured by a primitive or not measurable there with why, and a fact it cannot measure yet is measured by
extending the probes (until then it is unmeasured, or the vendor's `documented_by`), never imported from another
repository's records.

<a id="the-rates"></a>

#### The rates

A RATES TABLE, `warpline-rates/2` (`warpline.facts.RATES_FORMAT`), is what the probes write on a card (an architecture's
descriptor's program, `probes/sm90a.cu`) and the form a card's `rates` takes, and a user's own table of their card: its
`device`, `sms`, `source` (`measured`, the card and the probe's commit; or `spec`, the sheet it was written from) and its
rows, a row a STREAM. FACTS ARE IN THEIR NATIVE UNITS, RECONCILED AT THE CLOCK: a table states no clock of its own (a
point states the clock it was measured at), and each rate is in its stream's SCOPE's unit: `sm` (shared memory, the tensor pipe, the issue: an SM's own, its work a cycle an SM) or
`device` (HBM and the L2: every SM's at once, its work a nanosecond, the row's SMs together); the floor reconciles them at the SM
clock it is asked at, a run's own. THE TENSOR ROWS' UNIT IS MMA WARP INSTRUCTIONS a cycle an SM, never a warpgroup's: a
warpgroup MMA's step is 4 of them (one of each of its warps), so the m64n64k16 row's 0.125 a cycle is a step (65536 FMA) every 32
cycles, 2048 FMA a cycle an SM, the H100's dense bf16 peak (a count of warpgroup instructions, 0.03125, would be the same fact; the
row's 0.125 read as one is 4x the peak), and a usage of `s` steps is `4 s` of the unit (`tests/pricing/test_pricing.py` holds it). The streams are the schema's (the streams of `schema.json`'s rates), each with the
quantities of work it covers and its scope. A FACT THAT DEPENDS ON ITS SITUATION IS A LIST OF POINTS
([the floor's points by situation](../floor/floor.md#points-by-situation)): a row holds `points`, each a `rate` in its
SITUATION: the SM clock its launches actually ran at (`clock_ghz`, which a card under load may hold below its lock; absent
where the rate holds at every clock) and the stream's other situation keys it states (the schema's `situations`, a stream's
`situated_by`: a tensor row's `warpgroups`, the warpgroups of an SM issuing it at once, `chain`, whether each warp's
steps form a dependent chain, and `a_registers`, whether its A operand comes from registers); nothing else: no lock, count or runs. Its rate at a declared situation (read by the pricing primitive, `warpline.pricing.rate_at`; the facts hold the data and select nothing) is,
of each of its situations the declared one matches (a key a point does not state matches any value, a key not declared
any point), the faster of its two points nearest the clock (read at that clock in their native unit, the larger), and the
fastest of those, so a floor stays a lower bound; a situation no point matches is refused (a gap, never another's rate).
No model is fitted; a fact that does not move with the clock shows equal points, written as one rate of no clock. A row
states one of `rate` (one, every situation's and clock's) and `points`; a probe's table writes a row a situation (its
situation keys on the row, each with its own sweep), read as one row of their points. A `warpline-rates/1` table (every rate a cycle an SM at a `clock_ghz`) is read as its `/2`
equal. What a row means and how the floor prices with it is [the floor's](../floor/floor.md#the-rates-warpline-rates2).

A table also holds COSTS (`"costs"`, the schema's `costs`): one operation's measured cycles of the SM's clock, which a
model of a kernel prices its parts with and the floor reads as kinds of work (`reduce`, `shared_port`: [the work](../floor/floor.md#the-work-warpline-work1), [the pricing primitive](../floor/floor.md#the-pricing-primitive)). Each has its name and its key, each a text:

| cost | key | the cycles |
| --- | --- | --- |
| `shared.port` | `op` (`ld.global.cg`, `cp.async.cg`, `cp.async.ca`) | the shared-memory port's a 128 bytes a load hitting the L2 takes from it: what 8 warps of `ldmatrix` beside the load's 8 lose, over the bytes it moves |
| `global.reduce` | `op` (`red.global.add.f32`, `red.global.add.v2.f32`), `rows` (`own`, `spread`) | an SM's a 128 bytes of fp32 reductions into global memory, every SM reducing, into lines of its CTA's own or lines every CTA shares |

    "costs": [{"cost": "shared.port", "op": "cp.async.cg", "cycles": 0.29}]

A table also holds MEASURES (`"measures"`, the schema's `measures`): facts a floor does not price (yet), each one rate in a placement, keyed as the schema says, on the `sms` it was measured on, in its unit; a card keeps a measure's key, its `sms`, its `rate` and the optional values the schema allows beside it. They are what a decision between designs reads (a measure that decides one is priced by a stream or cost of its own once it is a ruled form); `Rates.measure(name, *key, sms=)` reads one.

| measure | key | the rate |
| --- | --- | --- |
| `hbm.scatter` | `read_bytes` (16, 32, 64), `grain` (the L2 fetch granularity, 32, 64, 128) | the read bytes a nanosecond of independent reads at random addresses of a footprint far past the L2, every SM at once; `dram_bytes_per_read`, where the profiler's DRAM counter was read, the DRAM bytes a read moved |
| `l2.atomic` | `op` (`atom.global.add.u32`, `red.global.add.u32`), `lanes` (1, 32), `counters` | the atomic operations (a lane's) a nanosecond of the `sms` SMs contending, over `counters` counters in lines of their own |

    "measures": [{"measure": "hbm.scatter", "read_bytes": 16, "grain": 32, "sms": 132, "rate": 900.0, "dram_bytes_per_read": 32.0}]

Every row and cost of a table is its probe run's (or, for a `spec` table, the sheet's): a table holds no number another
program measured. THE CARD RECORDS FACTS ONLY: a row is its stream and key, its `sms` and its `rate` (a fact whose points
are one rate) or its `points`; a cost its name, key and `cycles`; and one provenance line, the table's `source` (the probe's
commit) and `about`. How a fact was measured stays in the probe and its recordings (`rates.json`, [the probes](../floor/floor.md#the-probes)):
each row's `runs`, its `sweep` of the work in flight, the count taken, `plateau`, the lock asked, the probe's words and
its check, and whether it is `valid` (its exact check held, its sweep reached a plateau; the card's writer refuses a
recording with an invalid output). A reader of the rates reads none of them, and a hand-written table need not state them:

    {"stream": "tensor", "shape": "m64n8k16", "dtype": "bf16.f32", "sms": 132, "points": [
      {"warpgroups": 4, "chain": false, "clock_ghz": 1.02, "rate": 0.66}, {"warpgroups": 4, "chain": false, "clock_ghz": 1.87, "rate": 0.665}, ...,
      {"warpgroups": 1, "chain": true, "rate": 0.2222}]}
    {"stream": "hbm.read", "sms": 132, "rate": 3228.0}

The probe's own table carries, beside its rows and costs, the facts the card states of itself (`"facts"`: a name to
`{"value", "measured_by"}`), which the recording writes into the card's facts and not into its `rates`.

### Reading them

```python
from warpline import facts

facts.architecture("sm_90a")["smem_per_sm"]        # 233472: a fact's value; a feature suffix names its architecture
facts.architecture("sm_80").get("warpgroup_warps")  # None: an optional fact not stated ([] refuses it)
h100 = facts.card("h100-80gb-hbm3")                 # by slug, or by the device's name
h100["sm_count"], h100["warp_size"]                 # the card's own fact, its architecture's
facts.rates_of("h100-80gb-hbm3")                    # a shipped card's rates; or a file: a rates table, or a card's file
facts.rates_of("h100-80gb-hbm3").row("hbm.read").rate                         # a stream's row on the table's SMs
pricing.rate_at(rates, rates.row("tensor", "m64n8k16", "bf16.f32"), 1.8, {"warpgroups": 1, "chain": True})  # at a situation (warpline.pricing, rates = facts.rates_of("h100-80gb-hbm3"))
facts.rates_of("card.rates.json").cost("shared.port", "cp.async.cg")          # a cost by its name and key, where a table states it
facts.common("regs_per_thread")                     # 255: a fact every shipped architecture states alike
```

`warpline.facts.SCHEMA` is the schema read (each kind's facts with unit and doc, the provenances, the streams, the costs); `load(text)`
reads an architecture's or a card's file, `load_rates(text)` a rates table, each validated, a refusal `FactsError` naming what
is wrong. `architectures()` and `cards()` list the shipped files by name. The floor's `--rates` is `facts.rates_of`.

### Adding hardware

An architecture is a file under `architectures/` stating every required fact with its provenance, and a descriptor under
`probes/` (`probes/<arch>.cu`) answering every fact for it; a card is a file under `cards/` naming its architecture, stating
its facts, and holding its rates once its recording has measured them (a recording target under `probes/record/`). A fact the
schema lacks is added to `schema.json` first (its name, unit and doc, `optional` where some hardware has no such part), in a
change that adds it to every file that must state it, to the probes' facts list (`probes/common/facts.cuh`, which
`//:test_probes` holds to the schema) and to every descriptor's answers; a change that breaks a reader is `warpline-facts/2`.
`tests/test_facts.py` (`//:test_facts`, in the gate) reads every shipped file against the schema and holds that the module
imports nothing of warpline.

## Why

Blake (2026-11-29): "if we want warpline to expose shared, standard hardware facts other can use, thats fine, it should be done in a correct, generic way that is decoupled from its existing moduels that they, and generic consumers just use. then its fine for us to use those in our descriptor system".

Blake (2026-11-30): "i thought we would ahve like warpline expose standard ways to measure specific facts about hardware, and then warpline would record thos ein its existing hardware facts sytem".
