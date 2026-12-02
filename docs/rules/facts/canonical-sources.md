---
id: facts/canonical-sources
rule: A fact or a rate in warpline's facts comes from its own canonical probe run or from NVIDIA's documentation, each fact naming which, and never from another repository's stored record.
applies-to:
  - "warpline/facts/**"
  - "probes/**"
enforced-by: //:test_facts (every fact states exactly one provenance, and a rates table states its source); review: whether a documented source is NVIDIA's own and a measured one is a probe run of this repository
---
A fact is measured by warpline's probes (`measured_by`: the program and its commit) or documented by NVIDIA's guides and
ISA (`documented_by`). A rate the probes cannot measure yet is measured by extending the probes with a standard row,
never copied from a record another repository keeps. A price specific to one kernel is not a fact here: that kernel's own
stamped run measures it.

## Good

```
"smem_per_sm": {"value": 233472, "documented_by": "CUDA C++ Programming Guide, ..., column 9.0 (228 KB)"}
```

## Bad

```
"hbm_bytes_per_ns": {"value": 3350, "declared_by": "the number another repository's lab record holds"}
```
