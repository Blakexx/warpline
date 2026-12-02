---
id: probes/clocks
spec: A probe's clock reading is held to the card's own reported SM clock, recorded beside it for each count, so a light load's clock is judged by a reading the probe did not make itself.
applies-to:
  - "probes/common/nvml.cuh"
  - "probes/common/core.cuh"
  - "probes/common/program.cuh"
  - "probes/record/record_card.py"
---
## What

### The probe's clock and the card's

A probe's launch reads its own clock: a CTA's `clock64()` over its `globaltimer` (ns) across the span, the SM's cycle counter
against wall time ([the probes](../floor/floor.md#the-probes)). A card's recording writes each sweep count's `clock_ghz`, the
clock a point is taken at.

<a id="light-load"></a>

### The clock reading of a light load

The probe's clock is sound where the load keeps the SM busy (HBM, shared, issue, the tensor loop at 4 or more accumulators
read the lock, or the throttle under the power cap), and short by 0.55 for the `mma.sync` loop at 2 accumulators, the
H100's, whose launch read 0.84 a cycle at 0.53 to 0.56 of its lock at every one of 8 locks. Either the SM ran below its
lock (a real slowdown) or the cycle counter undercounts while its warps wait on the MMA chain; a point never takes a clock
from such a count, and the question is SETTLED ON THE H100 (Blake, 2026-12-02: "record the card's own reported SM clock
during a light probe beside the probe's reading"):

- THE RECORDING RECORDS THE CARD'S OWN REPORTED SM CLOCK beside the probe's, for every count of every sweep at every lock:
  NVML's SM clock (`nvmlDeviceGetClockInfo`, `NVML_CLOCK_SM`) sampled about every millisecond while the count's timed
  launches run (`probes/common/nvml.cuh`, opened by `dlopen`, so a program builds and runs where NVML is absent: it writes
  no reading), its mean written as the count's `nvml_sm_ghz` beside `clock_ghz`. The writer (`probes/record/record_card.py`,
  `clock_evidence`) writes each count's two clocks, their ratio, whether they agree within 5% (`CLOCK_TOLERANCE`) and whether
  a point is taken from it, to `probes/record/clocks/<card>.json`.
- AGREEMENT KEEPS THE POINTS, DISAGREEMENT FIXES THE PROBE'S CLOCK MEASUREMENT. A count a point is taken from whose probe
  clock disagrees with the card's own refuses the recording (`clock_disagreements`: a point at a clock the card did not run
  at). A light count not taken, whose probe clock is 0.55 of the card's: the card ran at its lock and the counter
  undercounts (the probe's clock measurement of a light load is the fault, replaced by a reading that holds there), or the card
  itself ran at 0.55 (a real slowdown, the count a point at its true clock). The recording's evidence says which.

Open until that recording: the H100's next recording (folded into the pending one).

## Why

Blake (2026-12-02): "record the card's own reported SM clock during a light probe beside the probe's reading".
