---
id: probes/generic
rule: Probes are generic: the primitives are in probes/common, one descriptor an architecture answers every fact of the facts list, and one recording target a card writes that card's facts.
applies-to:
  - "probes/**"
enforced-by: the descriptor's `static_assert` in probes/common/program.cuh (a fact left unanswered, answered twice or not in the list does not compile) and //:test_probes (the facts list is the schema's facts, in its order)
---
`probes/common/` holds the measurement primitives, arch-guarded where an instruction needs it. A descriptor per
architecture (`probes/sm90a.cu`, ...) maps each fact of warpline's facts list to a primitive with its parameters, or
declares it not measurable there and says why. The floor examples stay apart as the floor model's validation, with their
own target.

## Good

```
{"tensor", mma_rate(), wgmma_rate(8), wgmma_rate(16), wgmma_rate(32), wgmma_rate(64)}, {"shared", not_measurable("no primitive measures a mix of shared-memory loads and stores yet: ...")}
```

## Bad

```
a probe file for one card that times its own loops and leaves the facts list's other rows out
```
