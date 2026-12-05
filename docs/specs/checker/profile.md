---
id: checker/profile
spec: Profile rules read a profiler's exports and their findings are a run's, written into its run manifest and never into the static manifest.
applies-to:
  - "warpline/checker/ncu.py"
---
## What

### Rules backed by the profiler

Static rules read the compiled kernel. Some facts exist only when the kernel has run: how many wavefronts a shared access
took, what the profiler's own rules concluded. The checker reads Nsight Compute's CSV exports and runs PROFILE rules on them, and
their findings are a run's: they are written into the kernel's [run manifest](../run/run-manifest.md), never into the binary's static
manifest.

    python -m warpline run --profile SourceCounters,SpeedOfLight --place 'sample::tile()' -o run -- ./task   # the run, profiled
    python -m warpline run-manifest --profile details.csv --profile source.csv --place 'sample::tile()' -o run.manifest.json
    python -m warpline compare run.manifest.json --declare declarations.json
    python -m warpline check <binary> --declare declarations.json --run run.manifest.json     # with the binary's own rules

`warpline run --profile` runs the task under Nsight Compute, limited to its marked regions, exports the pages below and writes
the run manifest ([the run layer](../../guides/run-layer.md)); `run-manifest` reads exports made by hand. `manifest` and `check` take no
profile. A run manifest made without `--profile` says `note: profile rules not run (no --profile)`.

### The exports (`ncu.py`)

Text in, data out; a reader never runs the profiler. The flags each page is printed with are declared once, `ncu.PAGES`, and
the runner exports with them:

    ncu --import report.ncu-rep --page details --csv --print-units base --print-metric-instances details > details.csv
    ncu --import report.ncu-rep --page source --print-source sass --csv --launch-skip I --launch-count 1 > source.I.csv

and pass any of them to `run-manifest`, `--profile` repeated. The two are told apart by their header (the source page starts
with a `Kernel Name` line; the details page's header has the ID, Kernel Name, Metric Name and Metric Value columns,
`METRIC_COLUMNS`). THE RULE COLUMNS ARE A SECTION'S: Nsight Compute prints Rule Name, Rule Type, Rule Description, Estimated
Speedup Type and Estimated Speedup (`RULE_COLUMNS`) only where the profile collected a section, whose rules they report. A
profile of metrics alone (`--profile` naming no section, as a counted run's) has a details page without them, seen with
Nsight Compute 2025.3 and 2026.4 alike (the fixture `tests/checker/fixtures/exports/metrics_only/`, a 2026.4 export): it is
a details page that carries no rule result (`has_rules(text)` is false), never refused, and a rule over the rule results is
not run on it and said so, never read as rules that passed. A page with some of the rule columns is refused. A SOURCE PAGE IS ONE RESULT'S: a report of several
results prints a block a result, so result I is exported alone (`--launch-skip I --launch-count 1`); Nsight Compute may print
a result's block more than once, and identical copies are read once, while blocks that differ are refused.

A COLUMN A READER READS IS REQUIRED: a page without one is refused, naming it, never read as 0 or as empty. A profiler version
that stops exporting a column is a refusal, not a silent zero.

- `details_rules(text)` returns `RuleResult(kernel, launch, section, name, type, description, speedup_type, speedup)` for
  every row that carries a rule: the built-in rules' Rule Name, Rule Type (`OPT`, `WRN`, `INF`), Rule Description and
  Estimated Speedup (percent; `None` where the rule gives none). A page with rule columns has every column it reads
  (`DETAILS_COLUMNS`: ID, Kernel Name, Section Name, Rule Name, Rule Type, Rule Description, Estimated Speedup Type,
  Estimated Speedup); a page of metrics alone has none of the rule columns and no result.
  `details_results(text)` lists its results, `(ID, kernel name)` in order. `details_metrics(text)` gives each result's
  metrics, `(ID, kernel name, {metric name: value})`: every row with a Metric Name and a numeric Metric Value (a metric
  collected with `--metrics` is named as given, under the section `Command line profiler metrics`), in base units (the page
  is printed with `--print-units base`, so a byte count is bytes, never an auto-scaled Mbyte); a value that is not a number
  is left out, never read as 0. [The floor's tests](../floor/floor.md#the-floors-tests) reads a profiled run's counters with it. An INSTANCED
  metric (`sass__inst_executed_per_opcode`: one count an opcode) is printed with `--print-metric-instances details` as its
  aggregate and then its instances, `key: value` each, in parentheses (`381784 (IMAD: 58176; LDS: 52344; ...)`, `42 (0: 42)`
  for a launch-wide one; seen with Nsight Compute 2025.3): `details_metrics` keeps the aggregate, and `details_instances(text)`
  gives `(ID, kernel name, {metric name: {key: value}})`, each instanced metric's instances by the profiler's key in the
  page's order (`ncu.metric_value` reads one cell). A page printed with `values`, which leaves the keys off, is refused; the
  default, `none`, prints no instances at all, so the flag is the page's (`PAGES`). A section's text that holds parentheses
  (`Hopper (sm_90)`) is a text, never instances. `narrowed_details(text, keep)` writes the page with only the results `keep`
  holds: the one launch `run-manifest --launch` selects ([the run manifest](../run/run-manifest.md#one-launch)).
- `source_rows(text)` returns a `SourceProfile(kernel, rows, reasons)`, a `SourceRow(address, source, executed, space,
  wavefronts, ideal, excess, stalls, samples)` for each instruction: Instructions Executed, its Address Space, the shared-memory
  wavefronts (L1 Wavefronts Shared, Ideal, Excessive), the stall samples by reason (`stall_long_sb` as `long_sb`, zero
  counts left out; `reasons` lists the reasons the page exports, so a reason it does not export is not read as one that
  sampled nothing) and all the warp state samples taken at it (Warp Stall Sampling (All Samples)); `.opcode` is the source's opcode, its
  predicate left off. The source page's columns
  are the metrics of the sections collected: Address Space, the instructions' counts and the samples are required (`SOURCE_COLUMNS`; a profile without `SourceCounters` has none, and the refusal names the section), and
  the three wavefront columns where an instruction's address space is shared. Nsight Compute exports no wavefront column for a
  kernel with no shared-memory instruction (seen with 2025.3 and the full set): there each instruction's wavefronts are 0,
  since none takes one.
- `profiles_of(texts)` groups both into a `Profile(kernel, rules, source, has_details, has_source, reasons, has_rules)` for
  each kernel name (`has_rules`: its details page carries the rule columns): the source pages of several results of one kernel are its rows together (a count over the profiled window).

A profile is matched to the run manifest's place (`--place`, the binary's demangled kernel name) by the name before the
parameter list, with the profiler's `void ` prefix, its casts before template arguments (`(bool)`, `(int)`), namespace
qualifiers (Nsight Compute 2026 drops them on some pages), integer suffixes and spaces removed and a bool template argument read as `1`/`0` (`warpline.checker.ncu.kernel_key`, which also pairs a
profile's two pages: Nsight Compute 2026 prints `k<1>` on the details page and `k<(bool)1>` on the source page, `c++filt`
`k<true>`; it prints `k<Build{(int)900}>` where `c++filt` prints `k<Build{900}>`; `warpline.checker.manifest.same_kernel`;
`match_profile(profile, kernels)` is the same rule over a binary's kernels); a lone profile is paired with the place whatever
it is called, and a profile that matches it not is named in a note and judged under the profiler's own kernel name, a place of
its own. A declaration's regex is searched over that place. A rule needs one of the pages (`needs`): where the profile has not
got it, the run manifest says `profile rule X not run on 'K': the profile has no source page`, never a silent zero; a rule
over the rule results (`needs = "details"`) on a details page of metrics alone says `... not run on 'K': its details page
carries no rule results`.
`warpline.checker.manifest.run_rules(profiles, place, profile_rules)` gives a run manifest its rules.

### The two rules

A profile rule is a `ProfileRule` (a `Rule` whose `check` takes a profile), in a module of `rules/` that defines
`PROFILE_RULE`; `rules.profile_registry()` lists them, and `registry()` does not: a binary's rules are the static ones, and a
profile's are a run's. Fixtures are directories under `tests/checker/fixtures/profile_rules/<rule>/<name>/`
holding `details.csv` and/or `source.csv`: small neutral cuts of a real export, with the kernels renamed.

| rule | flags | count | fixtures |
|---|---|---|---|
| `shared_wavefronts_excess` | shared-memory wavefronts in excess of the conflict-free count, by instruction; `where` is the instruction's offset in the kernel (its address less the first row's) | the excess wavefronts EXECUTED, summed: a count over the profiled window | `conflicted` 98304 (three 16-bit loads at 2 wavefronts for 1); quiet: `conflict_free` |
| `profiler_verdicts` | each `OPT` or `WRN` result of the profiler's built-in rules; `where` is the profiler's rule name, the text its description and estimated speedup; `INF` results are information | 1 a verdict | `fired` 3 (the bank-conflict rule on two kernels); quiet: `informational` |

A declaration allows a count of the profiled window (`shared_wavefronts_excess`), or a number of verdicts
(`profiler_verdicts`, which does not say which). The profiled window is whatever the profiler captured: a project that
declares a count states it for its own window.

## Why

Blake (approved 2026-11-27): generic SASS and profiler reading and checking belong to warpline.
