# The documents

Docs are three kinds, and a fact is stated once, by the doc that owns it:

- [`rules/`](rules/) -- what every change in a rule's paths must do: one file a rule, by area, its front matter naming the
  paths it applies to and what enforces it.
- [`specs/`](specs/) -- what something is, by topic, and the owner's why: the record and its sampled layer
  ([record](specs/record/)), the hardware facts ([facts](specs/facts/)), the floor ([floor](specs/floor/)), the checker's
  model, notices, manifest and profile rules ([checker](specs/checker/)), the run manifest ([run](specs/run/)) and the two
  modules ([platform](specs/platform/)).
- [`guides/`](guides/) -- how to do a thing properly: [stamping a kernel](guides/stamping.md), [the commands](guides/commands.md),
  [the run layer](guides/run-layer.md), [checking a kernel](guides/checking.md), [writing a rule](guides/writing-a-rule.md)
  and [declaring](guides/declaring.md).

The example kernel is [examples/](../examples/README.md). The edit hook shows an agent every rule and spec whose paths an
edit touches; `python -m fsla_devtools.rules for PATH` lists them. Each repository's docs hold its current state only:
what was removed, and why, is in commit messages, and what is planned is outside the repository.
