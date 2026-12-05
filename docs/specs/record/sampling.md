---
id: record/sampling
spec: A profiler's time-sampled counters fold onto the kernel's window and lay under its stamps on cycles, each pass scaled by its own two launch edges.
applies-to:
  - "warpline/recorder/sampling.py"
  - "warpline/recorder/overlay.py"
  - "warpline/recorder/placement.py"
guide: docs/guides/commands.md
---
## What

### The sampled layer: a profiler's time-sampled counters, exported one value a sample

The stamps give where a window starts, which role and phase each stretch is, who released whom. They cannot give the
occupancy of the machine between stamps. A profiler can: while the UNTRACED kernel runs, it reads hardware counters at
a fixed interval and keeps every reading. warpline reads that series, finds the window's period in it, folds it onto
one window, and lays the fold under the stamps. Nothing here is recorded in the kernel.

### How the file is made

The profiler's sections `PmSampling` and `PmSampling_WarpStates` collect the series: on the card used here, fifteen
warp-stall reasons (`smsp__warps_issue_stalled_<reason>.avg`, in warps: how many warps wait on a barrier, a long-latency
operand, the memory pipe, ...), a reading every sampling interval (the profiler chooses it unless told; 1.5 us in the
runs read so far, set with `--pm-sampling-interval`). The profiler replays the kernel once for each counter group, so
each series comes from its own PASS of the kernel. A kernel run of one CTA is one REPORT; the report is exported:

    ncu --import <report> --page raw --print-metric-instances values --csv > run.csv

The file has three rows: the metric names, their units, their values. A sampled metric's name starts `pmsampling:` (Nsight
Compute 2026: `warpsampling:smsp__pcsamp_warps_issue_stalled_<reason>` for a warp state, read as
`smsp__warps_issue_stalled_<reason>.avg`, and `<UNIT>.TriageCompute.<metric>` for a unit's throughput) and
its value is `<aggregate> (<v0>; <v1>; ...)`, one value a sample. `profiler__pmsampler_interval_time` is the sampling
interval in microseconds, in the same form (one value a pass). Other columns are ignored. One file is one RUN; give
`warpline fold` several runs of one kernel and it averages them.

### What a sample is

A sample is a TOTAL over its interval, not an instant. The folded profile is therefore the true profile smoothed by a
box one interval wide: a share of a window equal to the interval over the window's period (0.38 on the runs read so far). Everything
sharper than that is gone, and the fold says so (`THE BLUR`).

### The steps, each computed from the series alone

1. START. A series' first live sample is its kernel's start, to within a sample. Series with the same sample count were
   collected together, so a series starts with its pass (a sparse series' own first nonzero sample is not its start).
2. STEADY SPAN. Past `--skip-windows` windows (default 4) from the start, to `--tail` samples (default 3) before the
   live end.
3. PERIOD, in samples: the period whose fold has the largest between-bin variance. Scanned over 2..6 samples at a step
   of 0.002, the best refined to 1e-4; a shorter period (a divisor of the best, within 0.7%) whose score is within 90% of
   the best is taken instead, so a multiple of the period is not mistaken for it. Its SCORE is the share of the series'
   variance the fold explains. A window under two samples cannot be told from its mirror image (it aliases): a period
   found within 15% of two is flagged.
4. FLAT. A series whose best fold explains under 25% of its variance (`--min-score`) has too little variation to give a
   period; it is reported flat and folded on the agreed period.
5. PASSES AGREE. The reference is the series that the most other series' periods lie within the tolerance (default 1%) of. A series that
   does not agree is flagged and left out of the fold.
6. STEADY. The period of the steady span's first half and of its second half agree within the tolerance, else DRIFT is
   flagged. A half is half the samples, so this check resolves a period no better than the blur over the windows in the
   half (about 1-2% on 75 samples); the report prints the spread it found.
7. FOLD. Every series on the agreed period into N bins (`--bins`, default 8; an N that leaves under 10 samples a bin on
   every series is refused): each bin's mean, standard error and count.
8. RUNS. The runs' periods (in microseconds) agree within the tolerance or the run is flagged and left out. Each run is
   aligned to the first by the rotation of one series' fold (`barrier`, else the most-varying) that maximizes the
   correlation; a run whose alignment is weak (correlation under 0.7) or ambiguous (a different rotation within 0.05) is
   flagged and left out; the rest are averaged bin by bin (weighted by count).

### The profiler must sample the launch whose stamps are recorded

The join of the samples to the stamps is made on the launch's two edges and on its CYCLES, so the two recordings must be
OF THE SAME LAUNCH, or of launches of one kernel whose cycles agree: the stamp record is the launch the profiler sampled
(the profiler replays the kernel for each counter group, and the stamps are written by that replayed launch; one
`launch.begin` / `launch.end` pair, tied, in each). WHY:

1. A profiler's time sampling STRETCHES the kernel in real time (14-18% on the kernel measured: 198.6 us unsampled, 226 to
   231 us sampled) and leaves its CYCLES unchanged (341,245 cycles unsampled; 337K to 343K sampled): the cycle counter does
   not count the time the sampling takes. The stated interval (1.5 us) is right in real time; in cycles a sample is 2,214 to
   2,233, the same for every variant of the kernel. A stamp record of an UNSAMPLED launch has its launch in a time that no
   sampled series spans: only its cycles carry over.
2. The stretch is not even at the scale of a phase (ties give 1,336 to 1,609 cycles a microsecond in single phases) and is
   even over a window and over the launch (to a percent). So the samples are placed by cycles, not by time, and the position
   inside a phase is only as good as that.
3. A pass's length varies from run to run in samples (159 to 165 live samples against a record's one launch of 161.3), and a
   window's period jitters (5,462 cycles, standard deviation 319), though not in the samples' rhythm (see THE FRAME): a
   record's one length is never compared to a pass to the sample.

A stamp record of a launch the profiler did not sample (a different run, a different clock, the profiler off) is a record
of a kernel whose window is not the sampled window: its windows can be used as fractions of its launch only as far as the
cost of stamping leaves them there (`set` checks it: an edges variant against a stamped one).

### Laid under the stamps: a pass is scaled by its own two edges, on the kernel's cycles

`warpline overlay` takes a stamp record whose lanes carry the launch's two edges (`launch.begin`, `launch.end`, each with a
tie: [format.md](format.md)) and REFUSES a record without them, naming what the kernel must stamp.

1. THE LAUNCH from the record: T in CYCLES (the earliest `launch.begin` to the latest `launch.end`), and the steady window
   starts as FRACTIONS of the launch.
2. A PASS (the series that were collected together; LIVE: any series of the pass over a threshold, default any nonzero
   value): its first live sample i0 and its last i1. The kernel's entry is at sample-time i0 + a and its exit at i1 + b,
   a and b in [0, 1) unknown. Sample j's centre is then at the fraction f = ((j + 0.5) - (i0 + a)) / ((i1 + b) - (i0 + a))
   of the launch, the cycle f * T past the entry; its WINDOW POSITION is read from a frame of the record's window
   anchors (f falls between two consecutive window starts: the fraction of that window). STATED ASSUMPTION: over a
   pass the profiler's time is linear in the kernel's cycles (even over a window and a launch, not within a phase).
3. THE CHECK that replaces the length check: a pass's CYCLES A SAMPLE (T over its live span) against the median of its
   variant's passes; one more than `--cps-tolerance` (default 3%) away is flagged and left out. Ties are no longer needed to
   place samples; they still give the rate and the launch's time.
4. THE FRAME FOLLOWS THE SAMPLES. The anchors' jitter is not the samples' rhythm on the real kernel: the intervals of
   `phase.window.begin` on one lane have a lag-1 autocorrelation of -0.5 (the signature of independent noise on each
   anchor: an early window is followed by a late one), and the pooled sharpness of every pass is higher on a mean period
   than on the raw anchors, and rises with the smoothing. The default frame is a LOCAL fit of the anchors (a line fitted at
   each anchor with Gaussian weights of standard deviation h windows: it keeps a slow drift of the window's length and drops
   a wobble shorter than about 2 pi h windows); h is chosen among the raw anchors, 2, 4, 8, 16, 32 windows and the mean
   period (the limit) by the pooled sharpness summed over the variant's passes, the smoothest within one noise standard
   deviation of the best. `--frame anchors|mean` and `--frame-smooth H` fix it; the sharpness of every pass on every
   candidate is printed with the frame chosen.
5. THE JOINT FIT of a pass. Its runs (each a pass of its own) are fitted at once to one pooled profile: each run's entry
   offset a and scale d = b - a inside what its two edges allow, maximizing the pooled fold's sharpness (the share of the
   pooled samples' variance in the first three harmonics, summed over the pass's series; a sample is a total over an
   interval, which leaves little above the third, and a harmonic fit has no bin edges). No pairwise rotations, no run left
   out for a weak fold. A common shift of every run only rotates the pooled profile and leaves the sharpness unchanged: the
   absolute offset is the edges' alone. Each run's scale is known to the plateau within one noise sigma
   (sqrt(2 Q / N)) of its best, and at each scale of the plateau the run's entry and exit must stay inside their live
   samples: the intersection over runs of the common shifts that allow is the BOX, and the placement its middle.
6. THE UNCERTAINTY IS MEASURED. (a) The runs are resampled (a bootstrap over runs, and every leave-one-run-out), each fit
   from scratch, and the spread of each series' profile phase is the larger of the two standard deviations; the series'
   half-width is the box's half-width and two spreads in quadrature. With fewer than three runs the spread is not measurable
   and the half-width is the box alone (said). (b) THE ALIAS CHECK: the pooled objective at the placement against its value
   with each run alone, and every run together, shifted by one whole sample and by one window, the margin twice the
   resampled standard deviation of the difference. A run shifted alone is told apart by the others (with one run it is
   not: ambiguous). Every run shifted together is an exact rotation of the pooled profile: the objective is the same, and
   the edges decide it; it is listed so that the reader sees it. A series whose placement moves by more than half a bin
   under a candidate within the margin, or whose resampled fits land a sample away in a tenth of the cases, is named
   PLACEMENT AMBIGUOUS BY A SAMPLE with both candidates. (c) Where the objective would be higher by more than the margin
   with a run's entry outside its first live sample, FIT AND EDGES DISAGREE is named (the placement keeps the edges' bound).
   The scale of a run at the end of the range its edges allow is the reason the box can be empty or narrow; it is shown.
   No period is fitted here, so none of the period checks of `fold` can drop a series.
7. THE CROSS-CHECK: where the record has barrier waits, the placed `barrier` fold against the waits' profile (smoothed by
   the samples' box): the rotation in bins and the correlation; they agree within the placement's half-width plus a bin, or
   a named finding.

THE EDGES VARIANT: a variant whose record has the launch events and no window anchors is the plain kernel with its two
edges, at no cost a window. Its samples are placed by ITS OWN edges on its own cycles; its windows are a named stamped
variant's (manifest `windows_from`) on ITS cycles. STATED ASSUMPTION: the stamps add cycles to the windows and none to the
setup, so the code before the first window (the skipped windows are windows) is the same cycles in both, and the rest of the
edges variant's launch is the stamped variant's windows in their relative lengths, each shortened by the factor
(T_edges - setup) / (T_stamped - setup) (`Launch.fractions_on`). THE CHECK: the edges variant's placed fold against the
stamped variant's own, series by series: the rotation (to a fraction of a bin) and the correlation; a rotation over half a
bin or a correlation under 0.7 is a named finding; the rotation is also set against the two placements' measured spreads
(two each, in quadrature) and a bin. A plain variant with no stamps is placed through a stamped variant by rotation (the
shape check), and its fold is also compared with the edges variant's.

For a set of variants the plain kernel has no stamps: its samples are placed through a stamped variant (README, `set`).

#### The table

A row a window bin; a column a ROLE (the phase most of the role's lanes are in, each lane read in its OWN window: a role
whose window is shifted is not smeared across the scope's), a column a varying stall reason (its folded value with its
standard error), a footer with each series' placement half-width. `--json` and `--perfetto` as before.

### The sampled layer's commands


A profiler can read hardware counters while the untraced kernel runs: a series of values, one a sampling interval (see
[docs/specs/record/sampling.md](sampling.md) for how the file is made). The window repeats, so the samples FOLD onto one window.

`fold` reads one export a run: for each series the window's PERIOD in samples (the scan that maximizes the folded
profile's between-bin variance, 2..6 samples at 0.002, refined to 1e-4) with its score; then the checks below; then
every series folded on the agreed period into `--bins` bins (default 8; fewer than 10 samples a bin is refused), each
bin's mean, standard error and count, and the BLUR stated. Several runs of one kernel are aligned to the first by the
rotation of their `barrier` fold, then averaged; each run's shift and correlation are printed.

`overlay` takes a stamp record and places the samples under it, JOINED ON CYCLES, each pass SCALED BY ITS OWN TWO EDGES. The
kernel carries two forced, highly coarse marks, one at its ENTRY and one at its EXIT, each on both clocks (a stamp with a tie),
a pair a lane a launch, outside every loop, so they cost a window nothing: the instant events `launch.begin` and
`launch.end` ([docs/specs/record/format.md](format.md)). Both sides see those two moments: the stamps as the marks, the samples as the
series going live and going quiet. The overlay is REFUSED without them, naming what the kernel must stamp.

A profiler's time sampling STRETCHES the kernel in real time and leaves its cycles unchanged, so the join is on the cycle
counter. For a pass (the series collected together) with first live sample i0 and last i1, the entry is at sample-time i0 + a
and the exit at i1 + b, a and b in [0, 1) unknown; sample j's centre is at the fraction f = ((j + 0.5) - (i0 + a)) /
((i1 + b) - (i0 + a)) of the launch, the cycle f * T past the entry (T the record's launch in cycles), and its WINDOW POSITION
is read from a FRAME of the record's window anchors (f falls between two consecutive window starts: the fraction of that
window). STATED ASSUMPTION: over a pass the profiler's time is linear in the kernel's cycles (even over a window and
over the launch, not within a phase: fact of the kernel measured, said in the output). A pass's length varies from run to
run, so the old length check is gone; in its place a pass's CYCLES A SAMPLE (T over its live span) is reported, and a pass
more than `--cps-tolerance` (default 3%) from the median of its variant's passes is flagged and left out.

THE FRAME FOLLOWS THE SAMPLES, not one lane's anchors: the anchors' window-to-window jitter is not the samples' rhythm
(on the kernel measured the intervals' lag-1 autocorrelation is -0.5: an early window is followed by a late one, and a
mean period folds sharper in every pass). The default frame (`--frame local`) is a LOCAL fit of the anchors: at each anchor
a line fitted to the anchors with Gaussian weights of standard deviation h windows, so a slow drift of the window's length is
kept and a wobble shorter than about 2 pi h windows is not. The bandwidth h is CHOSEN, from the raw anchors (h = 0), 2, 4, 8,
16, 32 windows and the mean period (h -> infinity), by the pooled sharpness summed over the variant's passes: the smoothest
frame within one noise standard deviation of the sharpest. So the anchors are followed where the samples follow them and
not where they do not. `--frame anchors` and `--frame mean` are stated alternatives, `--frame-smooth H` fixes h, and the
sharpness of every pass on every candidate frame is printed with the one chosen, never silent.

THE FIT of a pass is JOINT. All its runs are fitted at once to one pooled profile: each run has an entry offset a in [0, 1)
sample and a scale d = b - a (the exit offset b in [0, 1)), and the pooled fold's SHARPNESS is maximized (the share of the
pooled samples' variance that the first three harmonics of the window explain, summed over the pass's series; a sample is a
total over an interval, which leaves little above the third, and a harmonic fit has no bin edges). No run is left out for
a weak fold. The objective is blind to a COMMON shift of every run (it only rotates the pooled profile), so the absolute
placement comes from the launch's edges alone: the BOX is the interval of common shifts that keep every run's entry inside
its first live sample and its exit inside its last (each run's scale known only to the plateau within one noise standard
deviation of its best), and the placement is the box's middle. THE UNCERTAINTY IS MEASURED: the runs are resampled (a
bootstrap over runs and every leave-one-run-out, each refitted from scratch) and the spread of each series' profile phase
is reported in windows and bins; the series' half-width is the box's half-width and two spreads in quadrature (over half a bin
it is LOOSE). THE ALIAS CHECK evaluates the pooled objective at the placement against its value with each run alone, and
every run together, shifted by one whole sample and by one window, with a margin of twice the resampled standard deviation of the
difference; a series whose placement moves by more than half a bin under a candidate within the margin, or whose
resampled fits land a sample away in a tenth of the cases, is named PLACEMENT AMBIGUOUS BY A SAMPLE, with both candidates.
Where the fit would move a run outside its first live sample by more than the margin it names FIT AND EDGES DISAGREE.
The table: a row a window bin; a column a ROLE (the phase most of its lanes are in, each lane in its own window), a column a
varying stall reason (its folded value with its standard error), a footer with each series' placement half-width. Where the
record has barrier waits the placed `barrier` fold is CROSS-CHECKED against them.

A record that has the two launch edges and NO window anchors (the plain kernel with its two edges: an EDGES variant) is placed
by its own edges on its own cycles, its windows another record's as fractions of that record's launch (`--windows-from
RECORD`; in a manifest `"windows_from": "<variant name>"`).

`--json` writes it as data and `--perfetto` the stamp lanes with one counter track a series over one average window.

`set` takes a MANIFEST of variants of one kernel (a stamp is switched at compile time, so each variant is its own
binary; warpline never switches one, it is told they are one kernel):

    {"kernel": "...", "variants": [
      {"name": "plain",  "plain": true,  "stamps": null,        "samples": ["a.csv", "b.csv"]},
      {"name": "coarse", "plain": false, "stamps": "rec.json",  "samples": []}]}

Exactly one variant is plain (paths are relative to the manifest). A stamped variant may omit its `name` when its record
carries a `variant` (`Record::variant("coarse")` on the host), which then names it. A variant may carry `"windows_from": "<name>"`: it is an
EDGES variant, its record the launch's two edges and nothing else, its windows the named stamped variant's as fractions of
that variant's launch; its samples are placed by its own edges and own cycles, and its fold is checked against the stamped
variant's own placed fold series by series (the rotation to a fraction of a bin and the correlation; over half a bin or under
0.7 is a named finding). The plain variant's fold is also compared with the edges variant's. For each variant: its window in microseconds from its
samples; where it has stamps, its window in cycles, and so the CLOCK during that run (cycles an us: a measurement of that
run, not a setting). THE PROMISE is checked: a variant's window over the plain one's is its COST; beyond `--cost` (default
6%, either direction) the variant is named and left out of the merge. A variant that has stamps and no samples cannot be
checked against a plain one that has samples only: it is UNCHECKED, never reported as passing (the report says what to
record: a sampling export of that variant's run, or a stamp record of the plain one), and is not merged unless
`--merge-unchecked`. The variants that pass and carry stamps are merged with the merge above, each stamp tagged by its
variant (`facts.variants`), and the PLAIN variant's samples are placed THROUGH a stamped variant, since the plain kernel has no stamps: (a) the stamped
variant's own samples are placed on cycles by its own launch edges (the cycles-a-sample check applies in full);
(b) the plain variant's fold of each varying series is rotated onto that variant's placed fold of the same series by
correlation, THE SHAPE CHECK of the promise (a correlation under 0.7, or a runner-up within 0.05, is a named finding for
that series: the variants' sampled profiles differ, or cannot be told apart by rotation; the series is not overlaid);
(c) the stamped variant's phases are shown with the plain variant's stall reasons placed by (a)+(b), the stamped variant's
own samples' placement printed beside them (and beside the edges variant's). Each placed variant reports each pass's cycles a
sample, shown even when it passes. A set whose stamped variants carry no launch edges is reported as before and the overlay
is REFUSED, naming them.

##### Assumptions of the sampled layer

CARRIED IN THE OUTPUT: each series' pass, each pass's cycles a sample, each run's fitted entry offset and scale (with the
scale's plateau), the pooled sharpness and the edges' box, the measured spread of each series' profile phase (bootstrap and
leave-one-run-out, in windows and bins), the alias check's objective values and margins, the placement's half-width a
series, the blur, the sharpness of every pass on every candidate frame and the frame chosen.

CHECKED, and flagged when it fails (a flag is a result; nothing is loosened to remove it):
- the passes behave alike: each series was collected in its own pass of the kernel, so each series' period must agree
  with the others' within `--tolerance` (default 1%); a series that does not is left out of the fold; a flat series is
  folded on the agreed period;
- the kernel is steady: the period from the first half of a series' steady span and from the second agree (the check
  resolves no better than the blur over the windows in a half: the report prints the spread it found);
- runs of one kernel agree in period, and each aligns to the first (correlation of 0.7 or more, no equal runner-up);
- a window under about two samples is flagged: it aliases;
- the promise of a variant set: window against the plain variant's, within `--cost`;
- a pass's cycles a sample (T over its live span) within `--cps-tolerance` (default 3%) of its variant's median (it replaces
  the length check, which refused most real passes: a pass's length varies); the stamps' barrier waits and the placed fold
  agree (the cross-check); an edges variant's placed fold has the stamped variant's own up to half a bin and a correlation of
  0.7 (and the rotation is also set against the two placements' measured spreads plus a bin); the plain variant's fold of a
  series has the stamped variant's shape up to a rotation (the shape check); a placement is not AMBIGUOUS BY A SAMPLE and the
  fit does not disagree with the edges (named where it does).

CAN ONLY BE STATED (nothing in one recording checks them):
- THE TWO CLOCKS: a stamp's clock is a cycle counter, and its rate against time depends on what runs and on the
  device's clock lock, so a cycle count becomes time only by its own record's ties. The anchors are read on both
  clocks (each an exact tie); a stamp between two ties is placed by interpolation, exact only to the ties' spacing
  (and exact where the rate is constant between them); no lane's clock is assumed another's: ties are used on their
  own lane (the lanes of a scope are checked against each other by `rates`, not assumed to agree), and nothing is joined
  across scopes by cycle count; the rate carries the uncertainty of the time counter's grain;
- a sample is a total over its interval, so the fold is the true profile smoothed by a box that wide (the interval over
  the period); detail narrower than the box is not there;
- the fold is an average window, never one window; steady windows only;
- a launch of one CTA stands for the grid (a full grid has a different window, by an amount that is measured, not
  assumed);
- SAMPLING STRETCHES TIME AND NOT CYCLES: a profiler's time sampling lengthens the kernel in real time (14 to 18% on the kernel
  measured) and leaves its cycles unchanged; the join is on cycles, and a sample's time is never taken as the stamps' time;
- A PASS IS SCALED BY ITS OWN TWO EDGES: its entry falls in its first live sample and its exit in its last (live: any series of
  the pass over the threshold); a profiler that reads zero in the first interval, or a kernel whose tail runs past its exit
  mark, puts an edge in a neighbouring sample, and the scale then reaches the end of the range the edges allow (the output
  says when it does, and when the sharpest scale lies beyond it);
- LINEAR OVER A PASS: over a pass the profiler's time is linear in the kernel's cycles (even over a window and over the launch
  to a percent, not within a phase): a sample inside a phase is placed as well as that;
- EACH PASS HAS ITS OWN START: the series of one report were not measured in one execution (one pass each), so each pass is
  placed by its own entry positions (one a run, fitted jointly); nothing is carried from one pass to another;
- THE EDGES FIX THE ABSOLUTE OFFSET, AND NOTHING ELSE DOES: the sharpness is the same when every run's profile is shifted
  together (by a sample, or by any amount), so the placement rests on the first and last live sample being the sample
  of the kernel's entry and exit; a profiler that reads zero where the kernel already runs moves an edge a sample and the
  placement with it, and no resampling of the runs sees it (a common error): the alias check lists the shift of every
  run together as a rotation the objective cannot tell, and says the edges decide it;
- THE SPREAD IS THE RUNS': the resampled spread is the spread of the estimator over the runs of the recording; with fewer
  than three runs it cannot be measured and the half-width is the edges' box alone (said);
- THE PLAIN VARIANT'S SETUP AND PROFILE ARE THE STAMPED VARIANT'S, up to the rotation the shape check finds: the plain
  kernel has no stamps and is placed through a stamped variant; the rotation is known to a bin, and the shape check alone
  says the profiles are alike (a rotation of a profile that has a different cause is not told apart by it);
- sampling may perturb the kernel (the window with sampling on against off is not checked here);
- a sample's position in the window is taken at the CENTRE of its interval (the sample is a total over it): if the
  profiler stamps a sample at the end of its interval, the placement is late by half an interval;
- the stamps and the samples must be of the same launch (or of launches of one kernel whose cycles agree): see
  [docs/specs/record/sampling.md](sampling.md); the implied clock (stamped cycles over sampled microseconds) is printed so it can be
  judged;
- AN EDGES VARIANT'S WINDOWS ARE THE STAMPED VARIANT'S ON ITS OWN CYCLES: the stamps add cycles to the windows and none to the
  setup, so the code before the first window (the skipped windows are windows) is taken as the stamped variant's, in
  cycles, and the rest of the edges variant's launch as the stamped variant's windows in their relative lengths, each
  shortened alike (`Launch.fractions_on`); the check of the two placed folds measures what is left.

## Why

No why is stated beyond the what.
