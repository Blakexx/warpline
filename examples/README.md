# Example: two warp roles, one CTA

`two_roles.cu` is a producer warp and a consumer warp handing a shared-memory tile back and forth over two named
barriers, in a window loop. The stamps are switched by the file's own `constexpr` conditions (`Coarse`: the launch's
two edges and each phase's start, as marks; `Detail`: every wait and arrival, as stamps). The host side is the run
layer's pieces (`include/warpline/run.hpp`, [the run layer](../docs/guides/run-layer.md)): the rows are a `Rows`, the launch whose
record is written is inside a `Region` (what a profiler captures), and the record is written through
`include/warpline/host.hpp`, into the run when `warpline run --stamps` runs the program, else to the path it is given.

Build, from the repository root, with its pinned toolkit (CUDA 13.5, fetched by Bazel; nothing to install, no GPU needed to build):

    bazel build //examples:two_roles           # bazel-bin/examples/two_roles.bin, and two_roles.sass beside it (sm_80)

`bazel test //:stamp_example_test` reads that build's SASS for the claim below. With your own nvcc instead (CUDA 11+; change
`sm_80` to your GPU's architecture; no other dependency):

    nvcc -std=c++17 -arch=sm_80 -I../include two_roles.cu -o two_roles

Run, and read the record:

    ./two_roles record.json                    # or bazel-bin/examples/two_roles.bin, on a machine with a GPU
    python -m warpline verify record.json      # from the repository root, or with warpline installed
    python -m warpline window record.json      # the average window, each stamp's offset in it
    python -m warpline rates  record.json      # the cycle counter's rate against time, from the ties

Or as a run, stamped and profiled, its record, the profiler's exports and the run manifest collected into one directory
(on a machine with a GPU and Nsight Compute; a check that the pieces and the profiler agree, since a measurement is two runs, the
stamped build for the timeline and the profiled plain build for the breakdown: [the run layer](../docs/guides/run-layer.md#how-a-kernel-is-measured-the-one-way)):

    python -m warpline run --stamps --profile SourceCounters,SpeedOfLight \
      --place 'void two_roles<true, true>(warpline::Entry*, float*)' -o run -- ./two_roles

The program also times the plain kernel (`<false, false>`), the coarse one and coarse + detail, and prints their
milliseconds; the profiler captures the recorded launch alone, the one inside the region.

See the compiled-out claim for yourself: the kernel with both switches off holds no clock read.

    cuobjdump -sass two_roles | awk '/Function : .*ILb0ELb0/{f=1} /Function : .*ILb[01]ELb[01]/&&!/ILb0ELb0/{f=0} f' \
      | grep -cE 'CLOCK|GLOBALTIMER'        # 0

(The instantiation names are `ILb<Coarse>ELb<Detail>`.)

## What a site compiles to (`cuobjdump -sass`, sm_86)

| site | instructions |
|---|---|
| `stamp` at a caller-held address | `CS2R` clock, `MOV` id, `ST.E.64`: 3 |
| `stamp_if` (one-lane predicate) | `ISETP`, `CS2R`, `@P MOV`, `@P ST.E.64`: 4 |
| `Cursor::stamp` (capacity check, address) | `ISETP`, `IMAD.WIDE`, `CS2R`, `@P MOV`, `@P ST.E.64`: 5 (plus an `IADD3` where the running count is not folded) |
| `Cursor::mark` | `ISETP`, `IMAD.WIDE`, 2 `CS2R` (clock, timer), 2 `@P MOV`, 2 `@P ST.E.64`: 8 |
| a wait-end stamp after `bar.sync` | the stamp's 5, plus `MEMBAR.SC.CTA` from `after_wait()` |

ptxas may put a branch around a mark's two predicated stores where the mark is outside a loop (it did for the example's
launch-entry mark); inside the window loop they are predicated.
