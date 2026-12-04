# The guide: how to stamp a kernel

warpline's in-kernel half is a few pieces, nothing owning: the stamps (`include/warpline/stamp.cuh`) and the sink and
held value that keep a measured kernel's work in its SASS (`include/warpline/sink.cuh`, [section 13](#13-keep-the-work-you-measure-the-sink-and-the-held-value)). Where stamps go, how many,
in which register or memory, and when they drain are YOUR kernel's design. This guide is the rest: what each piece
costs, and the rules a budget of stamps follows. Every number below was measured on one data-centre GPU (an Ampere
card) unless it says otherwise; read them as orders of magnitude on your own, and re-measure before you rely on one.

## 0. How a kernel is measured: stamps give the timeline, the profiler the breakdown

Stamps are for the TIMELINE only, and only a few coarse ones: the launch's two edges and each phase's start (one window's edges
and its phase boundaries), NOTHING inside a step loop. The BREAKDOWN of a kernel's time, which role or phase the time goes to
and why, comes from the profiler's samples on the PLAIN build, grouped by warpline into the kernel's regions
([the run layer](run-layer.md#how-a-kernel-is-measured-the-one-way)); no stamp is needed for it and none is added. So a kernel
author adds a handful of coarse stamps once, declares the kernel's regions in a file, and does not instrument the kernel further.
Detail stamps (a wait, an arrival) are a tool taken on demand for ONE phase, for one run, and are never left in: a stamped build
that runs more than about 5% slower than the plain one is refused by the `twin` check ([section 5](#5-coarse-first-then-one-detail-merged-on-anchors)).

## 1. The primitive, and what it costs

A STAMP is the cycle counter's low word and an event id, stored at an address you give. In SASS: one clock read, one
move of the id, one store (and, if the address is a cursor, a compare against the capacity and an address add).

- About 4 instructions. A lone warp pays about 2 cycles an instruction; a stamp on a step that waits on other work
  costs 0-1 cycles, on an integer-bound step about 8. (Built here for the example: a stamp at a caller-held address is 3
  instructions, with a one-lane predicate 4, through the cursor 5; a mark 8. See `examples/README.md`.)
- A MARK is a stamp and a second entry, the nanosecond timer's low word with the reserved kind `kTime`: one moment on
  both clocks. It costs a second entry. The launch's two edges, taken once each outside every loop, cost a window nothing.
- An entry is 8 bytes: the clock word and `kind << 16 | site`. The reserved kinds are in `entry.hpp`; kinds from
  `kUser` up are yours.
- One predicated store by the warp's first lane, no branch. An entry past the row's capacity is counted, not stored
  (`dropped` in the record says how many).

## 2. Switch at compile time, never at run time

The library has no on/off switch and no levels. A stamp you do not want is a stamp that is not written: put your own
`if constexpr`, macro or template parameter around the call (see `Line<Coarse, Detail>` in `examples/two_roles.cu`).

- A stamp behind a RUN-TIME branch costs 22-25 cycles a site, several times a stamp: the toolkit ends the block with the
  stalls its pending instructions are owed. So each variant of the kernel is its own binary.
- Compiled out means compiled out: the example with both switches off holds no clock read in its SASS
  (`cuobjdump -sass`, zero `CLOCK`/`GLOBALTIMER`). The compiler also drops a clock read whose value nothing stores, so a
  clock read written for some other use vanishes: stamp it, or use it, but do not count on it.

## 3. Never use a stamp's value

A clock read's VALUE arrives about 53 cycles after it is issued (either clock). The stamp pays for that by not waiting:
the read is issued, the store floats to where an issue slot is free. Feed the value into the work (a loop bound, a
branch) and the warp waits those cycles at that point. Stamp, and let the host read the stamps.

A clock read issued right after a named-barrier wait (`bar.sync`) does NOT wait for the barrier: the warp keeps issuing
until an instruction needs the barrier's completion. A wait-end stamp placed directly after `bar.sync` read the wait's
start (measured on a consumer card, a 13-cycle "wait" that was 1700+ cycles). `warpline::after_wait()` (a `membar.cta`)
between the barrier and the stamp makes it honest; a wait on an mbarrier's `try_wait` loop needs nothing, the loop's exit
is the release. Put it under the same compile-time condition as the stamp.

## 4. Stamps outside step bodies

A step is the unit of work whose time you are measuring (a tile's loads, an MMA group). A stamp inside it adds its
instructions to the thing measured and breaks up the compiler's schedule; stamp BETWEEN steps, at the point a phase
starts, a wait begins or ends, an arrival happens.

## 5. Coarse first, then one detail, merged on anchors

- COARSE, ALWAYS: a FEW stamps a window at phase boundaries, as marks: the launch's two edges and each phase's start,
  3-8 stamps a warp a window, NOTHING inside a step loop. Measured on the lab carry the coarse marks cost +1.1-4.4% of its time.
  This is the timeline and the anchors every run shares.
- DETAIL, ON DEMAND: every wait and every arrival costs 15-35% of a window, and stamps inside step loops cost far more (the
  library carry's stamped twin ran +57%): too much to leave on, and a kernel that slow is a different kernel. So detail is taken
  only when a question needs it, for ONE phase (one barrier's waits and its arrivals, which interact and belong in the same
  run), recorded at steady state, in a run whose coarse stamps are the same in every run, and it is never left in the kernel
  after: the build you keep carries the coarse stamps alone. A question of where the time goes is answered by the profiler's
  samples in the kernel's regions, not by stamping more.
- A STAMPED BUILD MORE THAN ABOUT 5% SLOWER THAN THE PLAIN ONE IS REFUSED. The plain kernel (the variant set, with the stamps
  compiled out) is the yardstick, and the gate is warpline's `twin` check, which compares the stamped and plain twins' times:
  put the pair in the record's `twin` (`Record::twin(plain, recorded)`; `warpline::run::twin(plain, stamped)` times the two
  launches in one session, include/warpline/run.hpp), the run manifest carries it, and the check `floor --bound` writes
  (`--twin-tolerance`, default 0.05) makes `compare` refuse a stamped run more than the tolerance from 1, or one that carries
  no twin ([the floor](../specs/floor/floor.md#the-twin-check)). A detail run exceeds it by design: it is read beside the coarse
  ones for its one phase and is not the kernel's time.
- READ THE RUNS TOGETHER: a record that stamps one barrier's waits says nothing of a role's waits elsewhere, so
  `summary` on it prints "waits: not stamped in this record" for a role that has none stamped, shows no work for it and
  names no longest chain. Take one detail a run, then `python -m warpline summary A.json B.json C.json`: the runs' windows
  and phases are checked against the first, each role's waits are taken from the run that stamps them (different runs,
  each a few percent from the plain kernel), and the longest chain is named once every role's waits are stamped by some
  run. A run whose window disagrees is named and its waits are not taken (`--tolerance PCT`).
- MERGE the runs on their anchors (`python -m warpline merge`): the coarse marks are in every run, so the runs overlay.

## 6. Where entries go

- GLOBAL where entries are sparse and beside waits: a row a warp, written directly. A wait is long against a store.
- SHARED where they are dense: a ring in shared memory, and one `warpline::dump(global_row, shared_ring, count)` run by a
  warp of your choosing at a quiet point (a phase edge, the window's end, the exit). The batch drain is yours to place.
- A row is `kHead` entries of head and then the capacity; `Cursor<CAP>` binds one for you and `close()` writes the
  count. Ignore the cursor and address entries yourself when a fixed slot or a loop counter you already hold does it with
  no register; the host takes such a row's entries and count issued apart (section 11).

## 7. Which lane writes

One lane, the warp's first. The cursor's `mine` is 1 only there, and every store is predicated on it: no branch, and
no 32 lanes storing the same entry.

## 8. Capacity, and what "dropped" means

The cursor counts every entry and stores those that fit. `close()` writes the count and the capacity; the host's
record says `dropped` (entries past capacity) and `issued` (stamps written plus dropped), so a reader accounts for every
stamp. A dropped entry is the NEWEST: a full row has the beginning of the run and loses its end, and a lost launch end is
a finding (`launch_edge_missing`). Size the row for the run you take, or stamp less.

## 9. Both clocks on anchors only, and why

An anchor (a window's start, a phase's start, the launch's edges) is a MARK: both clocks. Everything else is a stamp.
- The cycle counter is not a steady clock: its rate moved 9% between phases of one kernel, and a profiler's samples are
  on time, not on cycles. Time comes from the marks (`python -m warpline rates`).
- A mark costs a second entry, so marks are the coarse set, not the detail.
- The nanosecond timer steps (1 us here): a mark's two readings are exact only to that step, so windows should be long
  against it (the example's are 40 us).
- The cycle counter's 32-bit word wraps in about a second, the timer's in about 4.3 s: `host.hpp` unwraps each lane's
  words in order, so two consecutive entries of a lane must be less than 2^32 apart.

## 10. With a sampling profiler

THE BREAKDOWN IS THE PROFILER'S: profile the plain build with `SourceCounters` and group its samples into the kernel's regions
(`warpline run --profile ... --regions`, [the run layer](run-layer.md#the-breakdown-the-profilers-samples-in-the-kernels-regions)). That needs
no stamp, no edge and no join to a record. What follows is the OPTIONAL overlay of the samples under a stamped launch's timeline,
for a timeline of the stalls.

A time-sampling profiler stretches the kernel's time 14-18% and leaves its cycles unchanged: stamps and samples cannot
be joined on time as taken.
- The kernel carries the launch's TWO EDGES, entry and exit, each a mark on both clocks (`kLaunchBegin`, `kLaunchEnd`,
  forced: always on, outside every loop). A record without them cannot be overlaid.
- JOIN ON CYCLES, through the edges: the samples are placed under the stamps by the launch's entry and exit, not by
  correlating stalls with waits.
- The profiler must sample THE LAUNCH WHOSE STAMPS ARE RECORDED (the same launch, not a twin), or the edges are not
  the samples'.
- Expect the stretched time: take the plain kernel's time from the variant set, the stamps' cycles from the record,
  and let `overlay` reconcile them ([sampling.md](../specs/record/sampling.md)).

## 11. What the host writer declares beyond the row

`include/warpline/host.hpp` has four more calls, each optional, for a kernel that is not shaped like the example.

- A ROW WITH A HEAD OF YOUR OWN. `add_row(scope, lane, role, entries, issued, cap)` takes the entries themselves and how
  many the warp issued; `add_row(scope, lane, role, row, cap)` (a head of `kHead` entries, the count in its first) calls it.
  A row whose head is yours (a count and a base address in 32 words, say) is given as it lies, at `entries`.
- OPERATIONS. `operation(resource, issue_site, done_barrier)`: the `kIssue` entries at `issue_site` are issues of
  `resource` (`op.<resource>.issue`, the running count as the id), and `done_barrier`'s wait end is where a warp learns
  they are done (`facts.operations`). Unless you declare that barrier yourself, its one arrival is the work's landing,
  not stamped, with the issue as its cause (`barrier(done_barrier, 1, 0, resource)`). Without it a barrier released by a
  copy leaves every issue `operation_unfinished`. If the issue site's legend name already is the resource,
  `operation(resource, done_barrier)` does it.
- A RENDEZVOUS. `rendezvous(name, count, skew = 0)` for a barrier that completes by the count of its own waiters (a
  `bar.sync` where every warp waits is also an arrival). Stamp the wait's begin and end as for any wait and do not stamp
  an arrival (the writer refuses one): it writes an arrival at each wait begin, and the phase's release is the last
  waiter's wait begin. A clock read after `bar.sync` is not ordered with it (section 3), so the last waiter's begin can be
  stamped after another waiter's end by a few cycles; declare `skew`, the most you accept, and `check` allows exactly
  that. Without the call the barrier is read as before, and a barrier with no stamped arrival is a finding.
- THE VARIANT. `variant("fine")` writes `variant`. `summary` shows it, `diff` names the two when it refuses, and a
  `set` manifest may omit a variant's `name` where its stamp record carries one.

A lane that never stamps `launch.end` is read by one rule: its open regions close at its last stamp, and `check` and
`summary` count them as `open_at_end` instead of finding `region_unclosed` a lane ([format](../specs/record/format.md)). A kernel that
wants the finding stamps its exit.

## 12. Around the launch: the run layer

`include/warpline/run.hpp` holds the host side of a run ([the run layer](run-layer.md)): `Rows<CAP>`, the stamp buffer on
the device (cleared, its pointer for your kernel, copied back into a `Record` with each row's lane named by a function of
yours, `Record::add_rows`), and `Region`, the region a profiler captures (`cudaProfilerStart` and `cudaProfilerStop`, the
device synchronized at both ends). `Record::write_to_run(name)` writes the record into the run `warpline run --stamps`
started; `warpline run` collects it and the profiler's exports and writes the run manifest. Neither piece launches or
switches anything; a task that does not use them gives its own rows to `add_row` as before.

## 13. Keep the work you measure: the sink and the held value

A loop is measured only if the compiler keeps it. ptxas deletes an instruction whose result nothing stores, including a
result only tested against a value it can fold (a probe's MMAs vanished behind `acc == x && m == y` with `m` constant),
and recomputes a value it can derive at every use. `include/warpline/sink.cuh` holds two pieces for a measured kernel:

- `warpline::sink(out, v)` stores a thread's fold of everything it computed at its own slot of `out`
  (`blockIdx.x * blockDim.x + threadIdx.x`), unconditionally. The fold must not cancel: XOR-ing a value in twice folds to
  zero, and ptxas deleted a whole kernel's MMAs behind such a fold.
- `warpline::held(v)` (32 or 64 bits) is `v` in a register as it is: an empty `asm volatile` hides its derivation, so a
  lane's constants are not rematerialized from `S2R` at each use and a descriptor is not folded into what reads it. It
  emits no instruction.

Neither proves the work is there: a project holds the kernel's SASS to what it means to measure with the checker's
declarations ([declaring](declaring.md): a `sum` over its forms, a `bound` on a loop's class counts).

## Park and resume

A kernel at its register cap pays for the cursor's three words (`to`, `n`, `mine`: four registers) all the way through
its peak. `cursor.park(where)` stores them to a slot YOU own and `cursor.resume(where)` loads them back, so between the
two the cursor holds no register:

```
__shared__ Cursor<kCap>::Parked slot[kWarps];      // one 16-byte slot a warp, 16-aligned; the storage is the caller's
cur.stamp(id);
cur.park(&slot[warp]);                              // the cursor's registers are free from here ...
... the register-heavy region ...
cur.resume(&slot[warp]);                            // ... to here
cur.stamp(id);                                      // lands where it would have, the count carried on
```

- The WHOLE warp calls each, converged. `park` stores one 16-byte entry (lane 0 stores; `to` and `n` are the warp's; the
  warp's mask of writing lanes is kept, so `mine` comes back lane by lane); `resume` starts with a `__syncwarp()` and
  loads it. They are `asm volatile`: the compiler can neither keep the parked registers alive nor reuse the values it saw.
- The slot is not the recorder's: it manages no storage. A slot is read by the next `resume` of the warp that wrote it;
  two warps never share one, and the same slot serves any number of park / resume pairs.
- Between the two, do not call `stamp`, `mark`, `next` or `close` on the cursor: it holds what was last in its registers.
- The layout (`Cursor<CAP>::Parked`: `to` 8 bytes, `n`, `writers`) is checked in the header on the host, so a host
  program may size and place the slots. On the host `park` / `resume` are a one-lane copy (a test of the layout).
- Park a cursor only across a region that peaks: it is a 16-byte store, a `__syncwarp` and a 16-byte load.
  `examples/checker/park.cu` is two kernels around the same region; their SASS (`//:park_sass_test`) shows the parked
  one needs fewer registers, with one 16-byte store and one 16-byte load and the region between them.

## What you still write yourself

The kernel's own conditions and their switch; the site ids and the legend (id to name); where each warp's row is and its
capacity (`Rows<CAP>` holds the buffer and clears and copies it, the binding of a warp to its row is your kernel's); the
barrier counts (`Record::barrier`, or `Record::rendezvous`) and operations (`Record::operation`); a `dump` call where a
shared ring drains; the region a profiler captures; and deciding which variants make a set.
