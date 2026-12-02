---
id: facts/canonical-units
rule: A rate is stored in its canonical unit and reconciled at the clock: an SM's own streams a cycle an SM, the device's streams a nanosecond, and a floor is a function of the SM clock.
applies-to:
  - "warpline/facts/**"
  - "warpline/floor.py"
enforced-by: //:test_facts (the schema names each stream's unit) and //:test_floor (the floor at a stated clock, the binding stream and the crossover clock named)
---
Tensor, issue and shared streams are stored per cycle per SM with no clock; HBM, and L2 by measurement at two clocks, per
nanosecond. `warpline.floor` computes a floor at a given SM clock, naming the binding stream and the crossover clock, and a
stamped run records its effective clock (cycles over nanoseconds) so it is compared with the floor at that clock.

## Good

```
tensor stream: 1024 flop a cycle an SM; HBM: 3350 bytes a nanosecond; the floor at --clock 1.98
```

## Bad

```
tensor stream: 2027 flop a nanosecond an SM (a cycle rate multiplied by the clock one recording ran at)
```
