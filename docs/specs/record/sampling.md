---
id: record/sampling
spec: A session's kernels each run their call reps times; their time-sampled counters are folded over each kernel's own overlappable segments (its whole call where it stamps none), every segment of every rep into one, beside every record's stamped phases, the segments checked to line up.
applies-to:
  - "warpline/recorder/sampling.py"
  - "warpline/recorder/segments.py"
  - "warpline/recorder/variants.py"
guide: docs/guides/commands.md
---
## What

### The sampled layer: a profiler's time-sampled counters, one value a sample

The stamps give where each role's phases fall, who waited and who released whom. They cannot give the occupancy of the machine
between stamps. A profiler can: while the kernel runs, it reads hardware counters at a fixed interval and keeps every reading.
The profiler's `PmSampling` section collects the series; it replays the kernel once a counter group, so each series comes from
its own PASS; each launch is its own result, exported one value a sample:

    ncu --import <report> --page raw --print-metric-instances values --csv --launch-skip I --launch-count 1 > raw.I.csv

The file has three rows: the metric names, their units, their values. A sampled series' value is `<aggregate> (<v0>; <v1>;
...)`, one value a sample, and its name is read as the readers' name (`sampling.sampled_name`): Nsight Compute before 2026
names it `pmsampling:<metric>`; 2026 names the warp states `warpsampling:smsp__pcsamp_warps_issue_stalled_<reason>` (read as
`smsp__warps_issue_stalled_<reason>.avg`; their `_not_issued` twins are not series of their own) and a unit's throughput
`<UNIT>.TriageCompute.<metric>` (read as the metric). `profiler__pmsampler_interval_time` is the interval in microseconds, a
pass each. A series' START is the first nonzero sample of its pass (the series that share a sample count were collected
together), its END one past the pass's last; a sample is a total over its interval, never an instant.

### <a id="the-segment-overlay"></a>The segment overlay

A session runs a list of KERNELS (builds of one call: the plain build, its stamped builds), each REPS times back to back in the
profiler's region (`warpline session`'s `reps`), and overlaps them all. A kernel may declare OVERLAPPABLE SEGMENTS with the
well-known stamp pair `segment.begin` / `segment.end` on a lane (a window of a windowed kernel); a kernel that stamps none is
its WHOLE CALL, one segment (`segments.whole`). Each kernel's samples are placed by its own segments, each record's phases by its
own, and every segment of every kernel is checked to line up in time. Nothing is guessed: no period is searched for in the
samples.

A sample lands at its fraction of its launch's live span (its pass's start to end); the stamped record gives each segment as a
fraction of the launch as a whole (its earliest `launch.begin` to its latest `launch.end` over every CTA: a sample is the whole
device's, and CTAs that live different lengths share one axis; the segments are the first scope's that stamps them); the sample is placed at its position within the segment it falls in, and every segment of every rep is folded into
one (`segments.profile`): the sample grid falls at another offset in each, so the fold is finer than one segment's samples.
Each role's phases (`<name>.begin`, `<name>.end` on a lane) are placed at their position within the segment their begin falls
in, the median over the role's lanes and segments in every record (`segments.phases`). Every segment of every kernel is checked
to be about the same length in time (its fraction times its kernel's launch; `segments.TOLERANCE`, 10% of the median
segment's): segments that do not line up are not one thing to overlap -- one kernel's whole call against another's windows --
and the overlay says `SEGMENTS DIFFER`. The overlay is a table, a row a bin of the segment: each role's phase in it and each series' mean.

### The variant set

`warpline set <manifest>` (and a session's merge, `warpline session`) takes the variants a user promises are one kernel: the
plain build and its stamped builds, each with its stamp records, one a rep, and its sampled exports, one a launch (`variants`):

- LAUNCH: a variant's launch length from its samples: each export's live span times the interval, the median over its exports.
- PROMISE: a variant's launch over the plain one's is its cost; beyond the bound (6%, either way) it is not the same kernel and
  is left out of the merge; a variant without samples is UNCHECKED, never reported as passing.
- MERGE: the stamped variants that keep the promise, merged into one record (`merge`).
- SEGMENTS: the samples of every variant that keeps the promise, folded over each one's own segments, beside the phases of
  every record.

## Why

The profiler sees the machine between stamps, at its own interval; one launch gives too few samples for a short kernel's phases,
so a call is repeated and its segments folded together. Blake (2026-12-05): "its basically like you have [kenrel_1, kenrel_2,
...], reps which will be overlapped, plus those kernels may also publish segments (if any one does, they all must, if none do,
we consider the whole call one segment generically), and then we just generically overlap segments and their stamps,
resources, etc, with a check that all segments are generally the same length within some tolerance". The window overlay that
searched the samples for a period and aligned it by correlation is gone: "why do. we need more than the stamp overlay and the
launch overlap".
