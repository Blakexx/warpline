# The run layer: an instrumented run of your own task

warpline's readers run nothing: they read a record the stamps wrote and a profiler's exports. The RUN LAYER is what makes
those files from a run of YOUR task: two host pieces you put around your own launch, and a runner, `warpline run`, that starts
your command once, collects what it wrote and writes the [run manifest](../specs/run/run-manifest.md). warpline still manages nothing in
the kernel ([the guide](stamping.md)): the stamps, their switch and which variant you run are yours; the runner is handed the
command, built plain or stamped as you chose.

## How a kernel is measured: the one way

A kernel's TIME IS MEASURED ONE WAY, in two runs of the same task:

1. THE BREAKDOWN comes from the profiler's samples, grouped into the kernel's own regions. Profile the PLAIN build (no stamps in
   it) with the section `SourceCounters`: Nsight Compute samples every instruction of the kernel, whatever was compiled into
   it, and warpline sums the samples by the region the kernel declares each instruction in (roles, phases): each region's share
   of all samples, its stall reasons, its executed instructions and shared wavefronts ([the regions](#the-breakdown-the-profilers-samples-in-the-kernels-regions)).
   Nothing is stamped for this and the kernel is not changed.
2. THE TIMELINE comes from a FEW COARSE STAMPS: a window's edges and each phase's start (the launch's two edges and each phase
   boundary), nothing inside a step loop. Coarse stamps cost the lab carry 1.1-4.4% of its time; stamps inside step loops cost
   the library carry's stamped twin 57%, a different kernel and not the one measured.

DETAIL STAMPS (a wait, an arrival, a step) are taken only on demand, for ONE phase in one run, and are never left in a build: a
build with them in is a detail run, read beside the coarse ones, and is not the kernel's time.

A STAMPED BUILD MORE THAN ABOUT 5% SLOWER THAN THE PLAIN ONE IS REFUSED. The gate is warpline's `twin` check, in the checker's
declarations (`warpline/checkers.py`; `floor --bound` writes it, `--twin-tolerance`, default 0.05): `compare` judges each stamped
run manifest's recorded time against its plain twin's (`twin/recorded` over `twin/plain`, `warpline::run::twin` takes the pair)
and refuses one more than the tolerance from 1, or one with no twin ([the floor](../specs/floor/floor.md#the-twin-check)). A
kernel with no stamped run manifest is refused too: unchecked never passes. Run the profiler on the plain build and the stamps
on the stamped one: never both in one run, since the profiler replays the kernel and locks the clocks, which no timeline is read
under.

## What you write in the task

`include/warpline/run.hpp` (host C++17 over the CUDA runtime: `cuda_runtime.h`, `cuda_profiler_api.h`, linked with cudart,
as any CUDA host code; Bazel `@warpline//:run`) has three pieces, and `host.hpp`'s `Record` writes the run's record:

- `warpline::run::Rows<CAP>`, THE STAMP BUFFER: `n` rows of `kHead + CAP` entries on the device, cleared. `rows.device()` is
  what your kernel takes, and `Cursor<CAP>::bind(rows, i)` binds row `i` to a warp. `rows.collect(rec, lane_of)` copies the
  rows back and adds each to a `host::Record`, row `i` named by `lane_of(i)`, a `host::Lane{scope, lane, role, group}`.
  `rows.clear()` zeroes it again before another launch whose record you take.
- `warpline::run::Region`, THE MARKED REGION: its start synchronizes the device and calls `cudaProfilerStart`, its end (`end()`,
  or leaving its scope) synchronizes and calls `cudaProfilerStop`. Under `warpline run --profile` the profiler captures the
  kernels launched inside a region and none other; outside a profiler the two calls do nothing. Launch the PLAIN variant inside
  it: its samples are the breakdown.
- `warpline::run::twin(plain, stamped, n = 5)`, THE TWIN: your plain variant's time and your stamped one's in this session, in
  nanoseconds (`Twin{plain, recorded}`, `Record::twin`'s two): `n` rounds of one plain launch then one stamped (each a callable
  that launches the kernel alone), each timed by two events, each variant's best round. A stamped run is judged against it
  (the `twin` check, [the floor](../specs/floor/floor.md#the-twin-check)); take it outside the region and before the recorded launch's
  `rows.clear()`, since a stamped launch writes the rows.
- `Record::write_to_run(name)` (`host.hpp`): under `warpline run --stamps`, the record is written into the run as
  `<name>.record.json` and the call returns true; run any other way it writes nothing and returns false. One record a name a run:
  a name the run already has is refused.

```cpp
#include "warpline/run.hpp"

warpline::run::Rows<kCap> rows(n_warps);                    // allocated and cleared before the region
const auto t = warpline::run::twin([&] { my_kernel<false><<<grid, block>>>(rows.device(), args); },
                                   [&] { my_kernel<true><<<grid, block>>>(rows.device(), args); });
{
  warpline::run::Region region;                             // what the profiler captures: the PLAIN variant, for the breakdown
  my_kernel<false><<<grid, block>>>(rows.device(), args);
}                                                           // synchronized; the capture stops
rows.clear();
my_kernel<true><<<grid, block>>>(rows.device(), args);      // your coarse stamped variant, for the timeline
cudaDeviceSynchronize();
warpline::host::Record rec;                                 // the legend and the barriers (host.hpp)
rec.name(kFill, "fill");
rec.barrier("full", 1);
rec.twin(t.plain, t.recorded);                              // the plain twin, beside the stamped run
rows.collect(rec, [](uint32_t i) {
  return warpline::host::Lane{"cta" + std::to_string(i / 2), "warp" + std::to_string(i % 2), i % 2 ? "consumer" : "producer"};
});
rec.write_to_run("tile");                                   // DIR/records/tile.record.json under `warpline run --stamps`
```

`examples/two_roles.cu` is a whole program built so; outside the runner it writes the record to the path it is given. One such
program serves both runs: `warpline run --profile SourceCounters --place <plain variant> ...` takes the region's samples and
writes no record (`write_to_run` does nothing without `--stamps`); `warpline run --stamps --place <stamped variant> ...` takes the
record and its twin and profiles nothing.

THE CONTRACT, for a task that is not C++: the runner gives a stamped run's task the variable `WARPLINE_RECORD_DIR`, a directory
it writes each record into as `<name>.record.json` ([the format](../specs/record/format.md), its `twin` timed by the task beside it); and a profiled run captures what the task launches
between the CUDA runtime's `cudaProfilerStart` and `cudaProfilerStop`. Any task that does those two things is run as this one
is. warpline has no Python host piece: its Python reads records and exports.

## The runner

    warpline run [--stamps] [--profile SPEC]... [--place NAME [--launch I]] -o DIR -- <command> [<argument>...]

- `--stamps` (the recorder's): the task is told where its records go (`WARPLINE_RECORD_DIR=DIR/records`), and after it every
  `DIR/records/*.record.json` is collected, each loaded; several are read together, in the order of their names, as
  `summary A B C` reads them.
- `--profile SPEC` (the checker's): the task runs under Nsight Compute, `ncu --profile-from-start off --export DIR/profile`,
  with the sections and metrics of SPEC: a comma list, repeated to add; an item with `__` is a metric (Nsight Compute's names
  are `unit__counter...`), `clock-control=base|none` the profiler's `--clock-control` (`none` where the task's runner holds
  the clocks: a host that lets no process set them refuses the profiler's own lock), any other a section identifier.
  After it the report's pages are exported with the flags the
  readers read, declared once in `warpline/checker/ncu.py` (`PAGES`): `DIR/details.csv`, and, where the section
  `SourceCounters` was collected (the source page's columns are its metrics), `DIR/source.<I>.csv` for each result I
  (`--launch-skip I --launch-count 1`). The profiler's version (`ncu --version`) is written to `DIR/ncu-version.txt` and said
  in the run manifest: `note: profiled with Nsight Compute 2025.3.0.0 (build ...)`.
- `ncu` is found from `CUDA_HOME`, then `PATH` (`runner.profile_command`; a run takes no `--toolkit`). This repository pins it
  with fsla-devtools' shared Nsight Compute pin (`pins/nsight_compute_pin.json`, a dev dependency, fetched as `@nsight_compute`
  by its archive's digest: `ncu` at the root, `@nsight_compute//:ncu`), so a run here names one Nsight Compute version;
  `CUDA_HOME` set to the root of that repository runs it.
- `--regions FILE` and `--lines LISTING` (the checker's, with `--profile` and `--place`, given together): the profile's samples
  grouped into the kernel's regions and written into the run manifest as `figures/regions` ([below](#the-breakdown-the-profilers-samples-in-the-kernels-regions)).
- `--place NAME`: the kernel the run is of, as `run-manifest` takes it. With it the run manifest is written to
  `DIR/run.manifest.json` from the collected files by `run-manifest`'s code (the same bytes as `run-manifest` on those files,
  with the profiler's version said after the profile's lines); without it the files are collected and the `run-manifest`
  command that writes it is printed. `--launch I` (with `--place`): the manifest is of the kernel's I-th launch in the profile,
  as `run-manifest --launch` reads it ([one launch](../specs/run/run-manifest.md#one-launch)). A task that launches several kernels, or one
  kernel from several variants, makes one run and its manifests are `run-manifest` over its directory's files, one a launch.
- `-o DIR`: the run's directory, made; one that exists and holds anything is refused, so nothing of another run is collected.
- `--`, then the command and its arguments, given to the task untouched. The command is the task's own; it runs in the
  directory the runner was started in.

At least one of `--stamps` and `--profile` is given; both make one run, stamped and profiled. The runner exits 0, and 2 when it
is refused: no instrument, no command, a directory not empty, an instrument whose module the installation has not got (named:
`--profile needs the checker module`), a task that exited nonzero (a failed task is not a run, and nothing is collected), a
stamped run that wrote no record, a record that is not one, a profiled run that captured nothing (no kernel ran inside a
region), and an export a reader refuses (a column it reads is missing: [the exports](../specs/checker/profile.md#the-exports-ncupy)).

A stamped run that is also profiled is timed under the profiler's conditions: Nsight Compute locks the clocks to base by
default (`--clock-control base`) and replays a kernel once a pass of its metrics, so its stamps describe the kernel so run.
That is why the two are separate runs ([the one way](#how-a-kernel-is-measured-the-one-way)): take the timeline, to compare with
the plain kernel's, from a run without `--profile`, and the breakdown from the plain build's.

## A session

    warpline session SPEC -o DIR

One piece of work (a kernel's launch, or a window's work) seen whole: its VARIANTS, the user's promise that they are one kernel,
run one after another into one directory and merged into one view. The spec (`warpline-session/1`, `warpline/session.py`) names
the kernel (as `--place` takes it) and each variant: its `name`, its `command` (the user's, running the build it is of: the plain
build, a build with coarse stamps, a build with one phase's detail stamps; the spec's `reps`, handed to each as
`WARPLINE_REPS`, is how many times it runs its call back to back), its instruments (`stamps`, `profile` with the specs
`run --profile` takes) and, with `profile`, the kernel's `regions` and the binary's `lines`. Exactly one variant is `plain`.

    {"format": "warpline-session/1", "kernel": "void k<1>(Args)", "reps": 30,
     "variants": [{"name": "plain", "plain": true, "command": ["./task", "plain"],
                   "profile": ["SourceCounters,PmSampling"], "regions": "k.regions.json", "lines": "k.lines", "launch": 0},
                  {"name": "coarse", "command": ["./task", "coarse"], "stamps": true, "profile": ["PmSampling"]}]}

Each variant is one run (the runner above) into `DIR/<name>/`, its task running its call `reps` times back to back, with its run
manifest (of the launch `launch` names, where the profile holds several); a profile that collected a sampling section
(`PmSampling`) also exports each launch's raw page there (`raw.<I>.csv`: the time-sampled series), and a stamped task writes a
record a rep. Then the session writes the recorder's variant set (`DIR/set.manifest.json`: each variant's records and raw pages)
and the recorder reads it ([the variant set](../specs/record/sampling.md)): each variant's launch against the plain one's (the
promise), the stamped variants that keep it merged where their records merge, and the segment overlay: every kept variant's
samples folded over its own segments, beside every record's phases (`set.txt`, `set.json`). A variant whose command fails fails
the session, and nothing is merged.

In the build graph a session is one action (`warpline_session`, `bazel/private/session.bzl`): the variants as JSON, their commands'
`$(execpath ...)` expanded against `data`, the pinned profiler (`ncu`, its directory the `CUDA_HOME`) for a profiled variant; its
output is the session's directory. Where it runs is the caller's, by Bazel's `exec_compatible_with` and `exec_properties`: the rule
names no platform. `//:session_example` is one on the runner's stub task, checked by `//:test_session_graph`.

## The breakdown: the profiler's samples in the kernel's regions

    warpline run --profile SourceCounters --place NAME --regions regions.json --lines kernel.lines -o DIR -- <command>
    warpline regions --profile DIR/source.0.csv --regions regions.json --lines kernel.lines [--place NAME] [--launch I]

THE REGIONS are declared by the kernel's author, in a JSON file kept beside the kernel (`warpline-regions/1`): a region is a name
and the SPANS of source it holds, a span `FILE` (the whole file) or `FILE:A-B` (its lines A to B; `FILE:A` one line). A file names
the end of a source path (`carry_fold.cuh`, `carry/carry_fold.cuh`), as the build's line info spells it. That is the whole form:
file and line ranges, the simplest that fits kernels written as a file a role (a header per role) or a range of lines a phase. A
function is not a form (line info has no function names): name the lines it spans.

    {"format": "warpline-regions/1",
     "regions": {"fold": ["carry_fold.cuh"], "readout": ["carry_read.cuh", "kernel.cu:120-148"], "load": ["kernel.cu:40-88"]}}

THE LISTING `--lines` is `nvdisasm --print-line-info` of the binary's cubin, built with `--generate-line-info` (`nvcc -lineinfo`):
the same listing `check --lines` reads for a finding's source lines, read by the same code (`warpline/checker/readers.py`
`source_lines`). Each instruction of the profile is joined to it by its offset in its function and takes its INNERMOST source line
(a helper inlined into the kernel is the helper's own file and line, so a region of a helper's file takes it wherever it is
inlined). Each instruction is in EXACTLY ONE region, or in `other` (the lines no region names, and an instruction with no line of
its own, said): a line two regions name is refused, never counted twice. A region that holds no instruction of the profile is said.

THE FIGURES, in the run manifest, `figures/regions/<region>/...` (each a field a `bound` may name; the declared order, then `other`):
`samples` (the warp state samples at its instructions), `share` (of all the profile's samples), `executed` (warp instructions
executed), `wavefronts` (shared-memory wavefronts) and `stalls/<reason>` (the samples by stall reason; a reason with none is
left out). `warpline regions` prints them, the most sampled first, with each region's top reasons; `run-manifest --text` prints
every field.

IT REFUSES, naming what is missing: a profile without the section `SourceCounters` (it has no source page), a binary with no line
info (`--generate-line-info`), a listing that is not the profiled kernel's build (no instruction of the profile is at an address of
its function), a listing of several functions where none or several are the profiled kernel, a profile of several launches
without `--launch`, and a regions file that is not one.

## Where it lives

The runner is in the COMMON part (`warpline/run.py`, the verb in `warpline/cli.py`), by the modules' rule ([the two
modules](../specs/platform/modules.md)): it drives both modules' instruments and writes the run manifest, which is common code, and neither
module may import the other, so neither can hold a verb that uses both. Each module gives what it does with a run through its
`cli`, as it gives `run-manifest` its part: `RUN_TAKES`, a flag to a `run.Takes` (`start` before the task: a command prefix and
environment variables; `collect` after it: the files, read as the `run-manifest` input `gives`, and the lines said). The
recorder takes `--stamps` (`recorder/cli.py`), the checker `--profile` (`checker/cli.py`, which runs the profiler through
`checker/runner.py`, the checker's one module that starts a process) and gives the regions' part of a run manifest (`RUN_REGIONS`,
`checker/regions.py`). A tree with one module's directory runs `warpline run`
with that module's instrument and refuses the other's by name.

## On a card

The tests run the runner on a stub task and a stub `ncu` (`tests/test_run.py`, `tests/run_stub.py`), with no GPU, and the regions on
a small kernel's source page and line info (`tests/checker/test_regions.py`). On a machine with a GPU and Nsight Compute, the
example is the check that the pieces and the profiler agree (a check of the pieces, which stamps and profiles in one run; a
measurement is the two runs above):

    bazel build //examples:two_roles @nsight_compute//:ncu
    CUDA_HOME="$(bazel info output_base)/external/fsla_devtools++environment+nsight_compute" \
    bazel run //:cli -- run --stamps --profile SourceCounters,SpeedOfLight \
      --place 'void two_roles<true, true>(warpline::Entry*, float*)' -o /tmp/two_roles_run -- "$(bazel info bazel-bin)/examples/two_roles.bin"

It exits 0; the directory holds `records/two_roles.record.json`, `profile.ncu-repz` (the pinned Nsight Compute 2026's compressed report; `.ncu-rep` from earlier versions), `details.csv` with one result (the region's
one launch of the program's seventeen), `source.0.csv`, `ncu-version.txt` and `run.manifest.json`, whose place has `figures`
(`health/lanes` 2 and `health/roles` 2: the first scope's, `cta0`'s two warps) and `rules` (`shared_wavefronts_excess`, `profiler_verdicts`), and whose `said` holds the
profiler's version.
