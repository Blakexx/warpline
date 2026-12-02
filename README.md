# warpline

A kernel's timeline, read out of stamps, and a checker of the compiled kernel. warpline is ONE repository of TWO MODULES
that share no code but a common part ([the two modules](docs/specs/platform/modules.md)): the **recorder** (`warpline/recorder/`: the stamps
and the Python that reads their records) and the **checker** (`warpline/checker/`: the vendor tools' outputs, the kernel
model, the rules, a profiler's exports). The common part holds the one command and the MANIFESTS: the static manifest of a
binary, the [run manifest](docs/specs/run/run-manifest.md) of a run of a kernel (its records' figures, its profile rules' findings), the
checkers and the declarations that judge both. Read the recorder's half for a kernel's timeline, the checker's for a compiled
kernel's code. The recorder has TWO HALVES:

- **in the kernel**: `include/warpline/stamp.cuh`, a few free functions (`stamp`, `mark`, a cursor, `dump`) that write
  a clock value and a name where YOU say, switched at compile time by YOUR condition; `include/warpline/sink.cuh`, the
  sink and the held value that keep a measured kernel's work in its SASS; `include/warpline/host.hpp`, which
  turns the rows copied back into a record; `include/warpline/run.hpp`, the host pieces around your own launch (the stamp
  buffer, the region a profiler captures). The pieces and [the guide](docs/guides/stamping.md) (what a stamp costs, where stamps
  go, how to spend a budget) are this half; [examples/](examples/README.md) has a complete kernel.
- **on the record**: `python -m warpline.recorder` (or `warpline`), below: the checks, the average window, the merge of runs, the sampled layer.
  It reads any record in the [format](docs/specs/record/format.md), whoever wrote the stamps.

For any GPU kernel: at each cycle of a window, what is each warp doing, what is each resource carrying and for whom,
what is each warp waiting on, and what ended the wait. An agent or a person reads it to choose the next change.

The **checker** (`warpline/checker/`, the second module): given a compiled kernel it says what is wrong with it, with no
GPU and no stamps: [the checker](docs/guides/checking.md), [its model](docs/specs/checker/model.md), [writing a
rule](docs/guides/writing-a-rule.md), [the manifest and its checkers](docs/specs/checker/manifest.md), [declaring](docs/guides/declaring.md), [the notice ledger](docs/specs/checker/notices.md), [profiler rules](docs/specs/checker/profile.md). `python -m warpline.checker check <binary> --declare <file>` (or `warpline check ...`).

What a run of a kernel showed, stamped, profiled or both, is kept as one file and judged by the same checkers. The RUN
LAYER makes it from a run of your task ([the run layer](docs/guides/run-layer.md)): `python -m warpline run --stamps --profile
SourceCounters --place 'ns::kernel()' -o DIR -- ./task` runs the command once, under Nsight Compute where profiled, collects
the records it wrote and the profiler's exports into DIR and writes `DIR/run.manifest.json`; the readers run nothing, the
runner does. From files made any other way: `python -m warpline run-manifest --record <record> --profile <csv> --place
'ns::kernel()' -o run.manifest.json`. Then `python -m warpline compare run.manifest.json --declare <file>` or `check <binary>
--declare <file> --run run.manifest.json` ([the run manifest](docs/specs/run/run-manifest.md)).

A kernel's FLOOR is its lower bound on a card: its WORK, the design's model of a CTA as a black box (what crosses it at each
memory level, the compute the design requires) as a function of the cell, over a card's RATES, and the stream that binds
([the floor](docs/specs/floor/floor.md)). `python -m warpline floor my.kernels:work --rates h100-80gb-hbm3 --parameters cell.json --bound
kernel.bound.json --factor 1.15` prints it and writes the bounds a run's manifests are judged by (`compare`): the time at most
the floor times the factor and at least the floor, no phase that idles the binding stream, every stamped run within its
tolerance of its plain twin (the same kernel with its stamps compiled out, timed in the same session), and each profiled counter (DRAM's
and the L2's bytes, the shared memory's, the tensor pipe's and every issued instruction) within its band about the work's
count, so a wrong work function is refused on every profiled run. The work is a Python function (`module.path:function`,
the cell in, a `warpline-work/1` object out) or that object's file. The rates are a table of the HARDWARE FACTS, a public
module of its own (`warpline/facts/`, `@warpline//:facts`, [the facts](docs/specs/facts/hardware-facts.md)): the standard facts of architectures
and cards, versioned, with a schema, which warpline's floor and checker read as any consumer does; it ships the measured
tables of well-known cards (each card's `rates`, by name: `--rates h100-80gb-hbm3`), and a user keeps their own: the probes
measure the card they run on, every row checked exactly, built by the consuming workspace's own CUDA toolchain
(`bazel run @warpline//probes:sm90a -- rates.json COMMIT`): generic primitives (`probes/common/`) and, an architecture each,
a descriptor that maps every fact of the facts list to the primitives that measure it or says why it cannot
([the probes](docs/specs/floor/floor.md#the-probes)); a table hand-written from a spec sheet says so (`source`) and is a looser lower
bound. A card's facts file is written by its recording (`//probes/record:h100`, the H100's at 8 locked SM clocks), its
rates in their native units (an SM's own a cycle, the device's a nanosecond), one that depends on its situation a list of
points (the clock each recording ran at and, for the tensor pipe, the warpgroups issuing at once and whether the steps form
a chain; its rate there), and the floor, a function of the SM clock, is tested on the
card by its own kernels (`//tests/floor:h100_test`, the device test, and the recorded runs it keeps as test data,
[the floor's tests](docs/specs/floor/floor.md#the-floors-tests)).

The documents are in [docs/](docs/README.md): guides (how to do a thing), specs (what something is, and why) and rules (what every
change must do).

## If you are an agent, start here

Three commands, in this order, each answers in one screen (at most 40 lines) so that you never read a record's raw
stamps (a real kernel's record holds 8,000 to 31,000):

1. `python -m warpline summary <record>`: the record's health in a line, the launch, the window, and per ROLE its
   phases in order (cycles, time, share of the window), its waits by barrier, and THE LONGEST CHAIN (the role whose work
   is the largest share of the window). A role whose waits the record does not stamp (a detail run stamps one barrier's)
   shows "waits: not stamped in this record", no work, and is never the chain; the chain is named only when every role's
   waits are stamped. Several records of one kernel, one detail a run, read together:
   `python -m warpline summary A.json B.json C.json`.
2. `python -m warpline diff <before> <after>`: after you change the kernel, what moved: a row a role and phase, each
   change marked `*` (outside the spread) or `~` (not resolved). It compares one kernel's runs and refuses two different
   kernels. The spread is within each run: diff two runs of the SAME kernel first to see how much runs differ.
3. `python -m warpline sql <record> "<query>"`: the question nobody anticipated, over tables of the record
   (`--schema` lists them; `--named` lists ready queries with their SQL; rows are capped, `--limit N`).

`--json` on `summary` and `diff` gives the same as data. [docs/guides/commands.md](docs/guides/commands.md) is the reference.

## The one primitive

A **stamp**: a name and the clock's value, written by a warp at a point of its code. Nothing else is recorded.
Regions, waits, who released whom, what an asynchronous resource carried and the critical path are all computed by
the reader afterwards. See [docs/specs/record/format.md](docs/specs/record/format.md).

## The naming convention (the reader's only knowledge of meaning)

| name | meaning |
|---|---|
| `X.begin` / `X.end` | region `X` |
| `barrier.B.arrive`, `barrier.B.wait.begin` / `.end` | arrivals at, and waits on, barrier `B` |
| `op.R.issue` / `op.R.done` | an operation on resource `R`; the payload is its id |
| `write.F`, `poll.F.begin` / `.end` | the stamped write a polled wait watches, and the poll |

Facts declared once about a kernel (a barrier's arrival count, any pairing the names do not give) travel in the record.

## Tests

    bazel test //...                               # run before a push
    bazel run //:launch_set -- /tmp/set_synth     # a synthetic launch: a plain and a stamped variant, three runs each
    bazel run //docs:docrefs -- accept DOC...     # DOC's citations pinned, after reading each against its target

`//docs:docrefs` (`docs/BUILD.bazel`, in `bazel test //...`) holds every citation the docs and this README make of the
tree -- a path, a dotted name under `warpline` or `tests`, a link, a section -- pinned in the lock beside each doc (`<doc>.refs`) to
the content it was read against: a change to a cited target fails it, naming the citing doc and line, until the
sentence is read again and re-pinned. It is fsla-devtools' `fsla_devtools.docrefs`, a development dependency like the
toolkit; `bazel run //docs:docrefs -- pending` shows what changed.

`//toolchain:hermetic` (in `bazel test //...`) holds the build hermetic: every action of the tests, the commands, the
wheel and the example kernels' compiles is read, and a machine path, a machine tool (beyond fsla-devtools' allowlist and
`toolchain/hermetic.json`) or a detected C++ toolchain fails it. The host C++ compiler -- the tests' and nvcc's
(`-ccbin`, `bazel/private/cuda.bzl`) -- is PyTorch's own, its manylinux_2_28 builder's gcc-toolset on AlmaLinux 8 (glibc
2.28), from fsla-devtools' pinned RPMs (`MODULE.bazel`'s `host_toolchain`), a development dependency like the toolkit; the
machine's is never detected (`.bazelrc`).

## License

Apache-2.0, Copyright 2026 Blake Bottum.

## Building and installing

Everything is built by Bazel; there is no other packaging file.

    bazel test //...                       # the tests
    bazel run //:cli -- verify <record>    # the command (both modules' verbs), from a checkout
    bazel build //:wheel                   # the wheel: pip install .bazel/bin/warpline-0.1.0-py3-none-manylinux_x86_64.whl

Another Bazel workspace depends on it as a module (`bazel_dep(name = "warpline")` at a commit), and on ONE of its modules by
the target: `@warpline//:recorder` (the reader), `@warpline//:checker` (the checker; `defs.bzl`'s macros use it alone),
`@warpline//:warpline` (both, with the one command). The Python import is `warpline.recorder.<module>` or
`warpline.checker.<module>`; the headers are `@warpline//:stamp`, `@warpline//:host` and `@warpline//:run` (the run layer's,
over the CUDA runtime the consumer's own rules provide).
