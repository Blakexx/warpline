# The three commands an agent iterates with: `summary`, `diff`, `sql`

A record of a real kernel holds 8,000 to 31,000 stamps; an agent must not read them. These three answer what an agent
asks again and again, each in one screen: what does this kernel's window look like (`summary`), what changed between two
runs (`diff`), and an ad hoc question (`sql`). Text output is at most 40 lines; where something does not fit it says what
was cut.

## `python -m warpline summary <record> [<record> ...] [--cta C] [--anchor NAME] [--skip N] [--tolerance PCT] [--json]`

One line of health (the record's `variant` when it names one, lanes, roles, stamps, dropped, ties, findings BY KIND with
counts: `verify` lists them, and the lanes OPEN AT THE END, a count, not findings: a lane that stamps no `launch.end` has
its open regions closed at its last stamp, and `verify` prints the same count), the launch
(cycles, time, cycles an us; needs `launch.begin`/`launch.end` with ties, else said), the window (anchor, period in
cycles and time, spread over the steady windows), then per ROLE: its lanes, its own period, its WORK (period less its
stamped waits, as a share of the window; none where the role's waits are not stamped), its waits (a window: count, total cycles and share, by barrier group) and its
phases in order with duration in cycles, share of the window, its own time from the ties (the cycle counter's rate changes
between phases, so a phase's time is read from its own ties, not from one rate), and the window-to-window spread; a phase
a window does not always hold shows `held N%`.

WHAT A RECORD CAN SAY ABOUT A ROLE'S WAITS, from its stamps alone, one of three (`waits_state`): `stamped` (a lane of the
role stamps a wait or a poll begin: its waits are measured); `known_unstamped` (no wait stamped, but a lane arrives at a
barrier: the role takes part in barriers whose waits this record does not stamp, named in the line); `unknown` (no barrier
stamped on it: the record cannot say). A detail run stamps one barrier's waits, so its other roles are the second or the
third. For those `summary` prints "waits: not stamped in this record" in place of 0, shows no work share (a period less
nothing is not work) and never names the role the longest chain. The format declares no role at a barrier (`facts.barriers`
holds counts), so a role that waits at a barrier and stamps no arrival there cannot be seen from the record; the smallest
addition would be a list of the waiting roles on a declared barrier.

THE LONGEST CHAIN: the role whose work is the largest share of the window, the role the window is waiting on as far as
the record can say. It is named only among roles whose waits are stamped, and only when EVERY role's are; otherwise the
line says `not named` and which roles' waits are not stamped. Even where named, a wait the record does not stamp counts
as work (a role's waits at a barrier the record does not stamp are not seen), and a role that waits on another's work is
shown by its waits, not by what it waits for. When a role has more phases than the screen holds, its smallest are left
out (`--json` has all).

SEVERAL RECORDS of one kernel (`summary A.json B.json C.json`; one detail a run): the launch, window and phases are the
first record's; each other record's period and each phase must agree with it within the larger of two combined standard
errors and `--tolerance` percent (default 3, the merge's) of the window, else the record is named, with what differs, and
its waits are not taken. Each role's waits are taken from the record(s) that stamp them, a barrier from the first that
stamps it (never twice); the output says they come from different runs, each a few percent from the plain kernel (its
stamps cost cycles), and which run gave which. The chain is named once every role's waits are stamped by some agreeing
record. Records of different kernels are refused. It reuses the merge's common anchor and tolerance; it does not use the
merge itself, which overlays stamps and drops a run on its anchors' offsets, where this asks whether the runs' numbers
agree. A detail run's own stamps stretch its window, so a coarse record and a detail run can disagree at the default:
raise `--tolerance` to take the run, knowing how much it stretches.

`--json` keys (stable; new keys are added, none renamed): `variant` (a string or null), `scope`, `scopes`, `health`
{`lanes`, `roles`, `stamps`, `dropped`, `ties`, `findings` {code: count}, `open_at_end` {`lanes`, `regions`}}, `launch` {`cycles`, `ns`, `cycles_per_us`, `setup_cycles`} or null with
`launch_note`, `window` {`anchor`, `anchor_lane`, `windows`, `period`, `period_std`, `period_se`, `period_ns`, `skip`} or
null with `window_note`, `waits_stamped` (any role), `roles` [{`role`, `lanes`, `waits_state`, `arrives_at`, `period`, `period_std`, `windows`, `own_window`,
`work`, `work_share`, `waits` {`count`, `cycles`, `share`, `std`, `se`, `by_barrier` [{`barrier`, `count`, `cycles`,
`share`}]} or null, `phases` [{`name`, `occ`, `label`, `start`, `cycles`, `ns`, `cycles_per_us`, `share`, `jitter`,
`se`, `held`, `windows`}]}], `longest_chain` {`named`, `role`, `work_share`, `unstamped_roles`, `next_role`, `next_work_share`, `note`}. `waits`, `work` and
`work_share` are null for a role whose waits are not stamped. With several records: `runs` [{`name`, `variant`, `base`,
`period`, `period_change`, `agrees`, `compared`, `disagree`, `twin_ratio`, `stamps_waits_of`, `arrives_only`}], `anchor_common`,
`tolerance`, and each role's `waits_runs` (the records its waits come from; a barrier's entry names its `run`).
Cycles are the record's clock; `ns` is null where the record has no ties; a wait's count and cycles are a window, a lane
averaged over its role's lanes.

## `python -m warpline diff <before> <after> [--cta C] [--anchor NAME] [--json]`

The same structure, a row a role and phase: before, after, the change in cycles and percent, and a mark. The launch, the
window's period and each role's waits (cycles a window) likewise, where the role's waits are stamped in BOTH records: a role
whose waits are not stamped in one or both is listed as "not stamped", not as 0, and a change from not stamped to a number
is not reported as a change; phases in only one record are listed. Two records of
different kernels (different lanes or roles) are REFUSED, naming what differs and, when either record carries one, the
two variants (exit 2).

THE TEST. Each record's own window-to-window standard deviation of a quantity, over the square root of the windows it
holds, is that quantity's standard error `se`. A change under TWO combined standard errors, `2 * sqrt(se_before^2 +
se_after^2)`, is `~` (not resolved); over it `*` (outside the spread). The launch is one value a record, with no spread:
no mark. This is the spread WITHIN each run, not between runs: two runs of one kernel can differ by more (the clocks,
what else ran, placement). To see how much, diff two runs of the same kernel first, and read a change no larger than
what they show as noise. Rows are ordered resolved first, then by size; rows past the screen are counted.

`--json` keys: `test`, `caveat`, `launch` {`before`, `after`, `change`, `percent`, `ns_before`, `ns_after`, `note`} or
null, `window` and `rows` [{`kind` (`window`, `phase`, `waits`), `role`, `name`, `before`, `after`, `change`, `percent`,
`se`, `resolved`}], `only_before`, `only_after`, `anchors`, `waits_stamped`, `waits_not_compared` [{`role`, `before`, `after` (a `waits_state`), `before_cycles`, `after_cycles`}].

## `python -m warpline sql <record> "<query>" [--csv|--json] [--limit N] [--cta C]`

The record is loaded into an in-memory SQLite database (read-only once loaded) and one query is run. Times are INTEGER
CYCLES. Output is capped at 50 rows (`--limit N`; the output says when rows were cut). `sql <record> --schema` prints the
tables and columns; `--named` lists the named queries with their SQL (they teach the schema), `--named NAME` runs one:
`phases-by-role`, `waits-by-role`, `longest-waits`, `waits-by-barrier`, `window-jitter`, `rate-by-phase`, `stamps-by-name`,
`region-spread`. `--json` prints `{columns, rows, truncated, limit, row_count}`.

| table | one row | columns |
|---|---|---|
| `lanes` | a lane | `lane`, `scope`, `role`, `grp`, `stamps`, `dropped` |
| `stamps` | a stamp | `idx`, `lane`, `t`, `name`, `kind`, `key`, `payload` |
| `regions` | a region of a lane | `lane`, `name`, `depth`, `t_begin`, `t_end`, `cycles`, `window` |
| `windows` | a steady window | `scope`, `role` (`''` the scope's; else the role's own), `idx`, `t_begin`, `t_end`, `cycles` |
| `ties` | a tie | `lane`, `cycles`, `ns` |
| `roles` | a role of the scope | `role`, `lanes`, `waits_state`, `arrives_at` |
| `waits` | a wait | `lane`, `role`, `kind`, `barrier`, `barrier_group`, `t_begin`, `t_end`, `cycles`, `window`, `released_by`, `released_at`, `release_kind` |
| `phases` | a role's phase in its average window | `role`, `name`, `occurrence`, `start`, `cycles`, `ns`, `share`, `jitter`, `held`, `lanes`, `waits_state` |
| `findings` | a check's finding | `code`, `lane`, `t`, `message` |

This format has no `site` on a stamp, so `stamps` has `kind` and `key` (the name's meaning by the naming convention)
and the payload instead. `windows` and `regions.window` count from 0 at the first steady window of the scope's anchor
lane; `phases` are in each role's own window. A role with no rows in `waits` has ZERO waits only where `roles.waits_state` is
`stamped`; otherwise the record does not stamp its waits (`waits-by-role` gives NULL, never 0, for it, and `phases` carries
the role's `waits_state`). `waits.released_by` is where the reader's join found the releasing stamp.

## Bounded output of the older commands

`verify`, `rates`, `merge`, `overlay` and `set` group findings by kind: the kind, its count and the worst case (or the
first), `--all` for every one. `rates` prints a line a role for the ties and omits the per-lane region lines and a lane
a line for the counter check unless `--all`. `--json` is unchanged.

## The checker's `manifest`

`python -m warpline manifest <binary | stem --fixture> [-o FILE]` writes the manifest (JSON); with `--text [--kernel REGEX]` it prints each
kernel's fields, one `path = value` a line, each loop's source line as a note above it: the names a `bound`, a `hash` or the coverage check of the declarations may use
([the manifest](../specs/checker/manifest.md)). Plain text, stable order.

## The checker's `held`

`python -m warpline held <binary | stem --fixture> [--kernel REGEX] [--lines LISTING]` belongs to the checker module (it reads a compiled
kernel, not a record) and is listed with `check` and `manifest`: for each kernel and loop, what is live at the loop's top,
by the source line that made it ([the checker](checking.md#what-a-loop-holds)). Plain text, stable order, at most a line a place.

## The common `run`, `run-manifest` and `compare`

`python -m warpline run [--stamps] [--profile SPEC]... [--place NAME [--launch I]] -o DIR -- <command> [<argument>...]` runs the user's
command once, stamped (`--stamps`: the records it writes through `Record::write_to_run` are collected from `DIR/records/`),
profiled (`--profile SPEC`: under Nsight Compute, limited to the task's marked regions, the sections and metrics of SPEC and its clock item
`clock-control=base|none`, the report's pages exported into DIR) or both, and with `--place` writes `DIR/run.manifest.json` from the collected files by
`run-manifest`'s code (of the kernel's I-th launch in the profile with `--launch`), the profiler's version said in it ([the run
layer](run-layer.md)). It prints what each instrument
collected and the manifest it wrote. Exit 0; 2 when refused (no instrument, no command, DIR not empty, an absent module's
instrument, a task that exited nonzero, nothing collected, an export a reader refuses).

`python -m warpline run-manifest [--record R]... [--profile CSV]... --place NAME [--launch I] [--regions FILE --lines LISTING] [-o FILE] [--text]` writes the RUN
MANIFEST of one launch of the kernel NAME ([the run manifest](../specs/run/run-manifest.md)): its `figures` are the records' `summary` (the
same code, the same defaults; several records read as `summary A B C` reads them), under paths a `bound` names, its `counters`
and `instances` the launch's metrics on a profiler's details page, and its `rules` the profile rules on a profiler's exports.
`--launch I` reads the profile as the kernel's I-th launch in it, 0 the first in the order its regions captured them
([one launch](../specs/run/run-manifest.md#one-launch)): a profile of several launches writes no counters without it. The figures are the `--json` keys above where a figure is a number: `health` (`lanes`, `roles` counted,
`stamps`, `dropped`, `findings`, `open_at_end`), `launch` (`cycles`, `ns`), `window` (`anchor`, `period`, `period_std`,
`period_se`, `windows`) and each role's `period`, `work`, `work_share`, `waits` (`count`, `cycles`, `cycles_se` from `se`,
`share`, `by_barrier`) and `phases` by label (`cycles`, `cycles_se` from `se`, `share`, `jitter`, `held`). A null of `summary` is an
absent figure and a line of the file's `said`. `--text` prints every field, `path = value`, and the lines said.

With `--regions FILE --lines LISTING` (a kernel's regions file and its binary's `nvdisasm --print-line-info` listing; `run` takes them too, with
`--profile` and `--place`) the profile's samples are grouped into the kernel's regions and written as `figures/regions` (each region's
`samples`, `share`, `executed`, `wavefronts` and `stalls` by reason): the breakdown of the kernel's time ([the run
layer](run-layer.md#the-breakdown-the-profilers-samples-in-the-kernels-regions)). `python -m warpline regions --profile CSV --regions FILE --lines
LISTING [--place NAME] [--launch I]` prints them as text, the most sampled region first; it belongs to the checker module.

`python -m warpline compare <manifest> [<manifest> ...] --declare FILE [--declare FILE ...]` judges manifests, a binary's and its
kernels' runs, against the project's declarations (exit 1 on a refusal) ([the manifest](../specs/checker/manifest.md#the-checkers-in-the-declarations)).
Several declarations files are READ AS ONE (`warpline.declare.joined`): their declarations in the order given, `coverage` and
`strict` if any file asks, their notes together (a rule noted twice with two texts is refused). So a bound a tool writes (a
floor's, `floor --bound`) is judged with the project's own `"coverage": true` and its waivers, neither file edited.

## All the commands (Python 3 standard library only)

    python -m warpline summary  <record> [<record> ...] [--cta C] [--tolerance PCT] [--json]   ONE SCREEN: health, launch, window, roles' phases and waits
    python -m warpline diff     <before> <after> [--json]     ONE SCREEN: what changed, outside the spread or not
    python -m warpline sql      <record> "<query>" [--csv|--json] [--limit N] | --schema | --named [NAME]
                                                         the record as SQLite tables, for an ad hoc question
    python -m warpline verify   <record> [--strict] [--all]   tier-0 logical checks of the record (findings by kind, the worst case)
    python -m warpline path     <record> [--cta C] [--lane L] [--steady REGION --skip N | --from T --to T]
                                                         critical path, the blocking waits with their releasers, slack
    python -m warpline step     <record> --at T [--cta C]  what every lane and resource is doing at time T
    python -m warpline window   <record> [--anchor NAME] [--skip N] [--cta C] [--json] [-o out]
                                                         the average window: each stamp's offset in the steady windows
    python -m warpline rates    <record> [--anchor NAME] [--skip N] [--cta C] [--tolerance PCT] [--all] [--json]
                                                         the rate between the cycle counter and time, from the ties
    python -m warpline merge    <record> <record> ... -o out [--tolerance PCT] [--anchor NAME]
                                                         several runs overlaid on their anchors
    python -m warpline perfetto <record> -o out.json     Chrome trace-event JSON for Perfetto's UI
    python -m warpline fold     <csv> [<csv> ...] [--bins N] [--json]
                                                         a profiler's sampled series: the window's period, the
                                                         checks, the fold onto one window, the blur
    python -m warpline overlay  <record> <csv> [<csv> ...] [--bins N] [--cta C] [--windows-from RECORD] [--frame local|anchors|mean]
                                [--frame-smooth H] [--boot N] [--cps-tolerance PCT] [--json] [--perfetto out.json]
                                                         the samples placed under a stamp record, on cycles, each pass
                                                         scaled by its own two launch edges
    python -m warpline set      <manifest.json> [--cost PCT] [--merge-unchecked] [-o merged.json] [--json]
                                                         variants the user promises are one kernel: checked, merged
    python -m warpline floor    <work.json|module:function> --rates <rates.json|device> [--param NAME=VALUE]... [--json]
                                [--bound out.json --factor F [--tolerance T]]
                                                         a kernel's floor by phase, the stream that binds and the counters
                                                         it expects; the bounds

`check`, `rates`, `merge`, `overlay` and `set` print findings grouped by kind with a count and the worst case; `--all`
prints every one (`--json` is unchanged). `rates` prints a line a role, not a line a lane, unless `--all`.

`path` prints the slack of every wait off the critical path: how much later its releaser could have arrived before
the wait's lane would have joined the path (the path's time at the lane's next dependency on the path, minus the time
the lane reached it). Where the record cannot say, the slack is "unknown", with the reason; it is never the wait's length.

### The average window

A stamp costs, so a kernel traced with every stamp runs slower than the kernel. The method: every run carries the same
few ANCHORS (a phase's start, say) and, inside a small stamp budget, one group of detail; the runs are overlaid on the
anchors. `window` is the first half. A window is the span between consecutive `begin` stamps of the anchor region on a
scope's first lane carrying it (default: the region whose begin recurs most regularly there; the command says which).
Over the steady windows (the first `--skip`, default 2, and the last partial one dropped) it gives each lane's each
stamp: its offset from the window's start (mean), its spread (min, max, standard deviation) and how many windows held
it. A lane's stamps are reported as they fall in the anchor lane's window, so a lane whose own window is shifted shows
it. THE TABLE IS BY ROLE, EACH IN ITS OWN WINDOW: a role's window is taken from the anchor event of the role's own lanes
where it has one (else the scope's, said), so a role whose window is shifted is not smeared across the scope's. Per role a
table of PHASES: the phase, its start within the role's own window, its DURATION (begin to end), the spread across lanes
and across windows, in cycles, and the role's own period; the durations of a role's phases sum to its period, and the
table says when they do not. `--json` prints an average-window record.

### The two clocks: ties and `rates`

A stamp's clock is a processor's cycle counter; a profiler's samples are on time, and the counter's rate against time
is not one number (it depends on what the kernel executes and whether the device's clock is locked). So the ANCHORS
(a window's start, a phase's start) can be taken on both clocks: a record's `ties` are `[lane, cycles, nanoseconds]`,
one moment read twice on one lane ([docs/specs/record/format.md](../specs/record/format.md)). The importer reads an event kind 6, "time", that
immediately follows a stamp of the same site, as that stamp's tie (it is no stamp).

`rates` reads, per lane, the rate between consecutive ties (cycles over microseconds); per REGION (one whose begin
stamp carries a tie and whose end, or the next tied stamp, carries one) its cycles, nanoseconds and rate, averaged over
the steady windows with the spread; by role (the spread across lanes shown) a table a region and the window's own
period in cycles, in nanoseconds and its rate. THE GRAIN, the time counter's step (the greatest common divisor of the
readings' differences; the smallest nonzero difference is stated beside it), gives every rate's uncertainty: the grain
over the interval's nanoseconds. A CHECK: the lanes of a scope share one processor's counter, so their rates over the
same window agree within `--tolerance` (default 0.5%); a lane that does not is a named finding (`lane_rate_disagrees`).

Where a variant's stamp record has ties, `set` reads the variant's window in time from them (its own measurement) and
reports it beside the period its samples give; they must agree within `--ties-tolerance` (default 2%), else the
finding `time_bases_disagree`; the variant's clock is reported from the ties a region. `overlay` does NOT use the ties
to place samples: a profiler's time sampling stretches the kernel in time and leaves its cycles unchanged, so the samples
are joined on CYCLES (a pass scaled by its own two edges, below); the ties give the rate and the launch's time. A record
without ties says so: time comes from the samples alone.

### The merge

`merge` is the second half. Each input is one run (its own binary: a stamp is switched at compile time). The ANCHORS
are the stamp names present in every run. Per anchor and role, the mean offset must agree across runs within
`--tolerance` (default 3, a percent of the window's period), and so must the periods; a run that disagrees is flagged
with the anchor and the sizes and left out of the merged timeline, its detail reported as untrusted. A run whose record
carries `twin` is flagged when recorded/plain exceeds 1 + 2 x tolerance; one without is reported as unchecked. The
merged record holds the anchors (mean over the accepted runs) and every other stamp from the run that carried it, each
tagged with its runs (`facts.runs`, `facts.window.stamps[i].runs`). The reader runs on it; a wait and its arrivals come
from one run, and the join refuses (`cross_run_join_refused`) to match a wait from one run with an arrival of another.

Perfetto output: a track a lane (regions as nested slices, waits as slices named by their barrier), a track a resource
(its operations as async slices), and flow arrows from the stamp that released a wait to the wait it ended.

`python -m warpline.recorder.importers.stamped_clocks <input.json> -o <dir> [--launch-begin NAME] [--launch-end NAME]` reads a
record of per-lane (clock, event) stamps with named kinds and writes warpline records. A phase-kind stamp whose site's
legend name is the launch's begin or end (defaults `entry` and `exit`) becomes `launch.begin` / `launch.end`, opens no phase
region, and `launch.end` closes the lane's open phase region; an input without them imports as it always did.
