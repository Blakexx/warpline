"""THE RECORDING AS A DEVICE ACTION (docs/floor.md#the-fixtures): `record.py --out` on the card the router places it on by its
needs, its directory the action's output -- the probes' table and the examples' runs, which `bazel run //:record_floor_fixtures
-- --from <it>` writes into the checkout's card and fixtures. Dev only, as the examples are (`examples/floor/BUILD.bazel`)."""

load("@fsla_devtools//bazel:defs.bzl", "DEVICE", "DEVICE_EXEC_GROUPS", "device_backend", "device_routing")

def _card_recording_impl(ctx):
    #: the probe's commit, the checkout's (`--define=probe_commit=...`): `record.py` refuses one given empty, and `--from`
    #: holds it to the checkout's
    commit = ctx.var.get("probe_commit", "")
    out = ctx.actions.declare_directory(ctx.label.name)
    own = device_backend(ctx)
    args = ctx.actions.args()
    args.add("--rates-bin", ctx.executable._rates)
    args.add("--examples-bin", ctx.file._examples)
    args.add("--ncu", ctx.file._ncu)
    args.add("--out", out.path)
    args.add("--commit", commit)
    args.add("--clock-control", "none")
    ctx.actions.run(
        executable = ctx.executable._record,
        arguments = [args],
        inputs = depset([ctx.file._examples, ctx.file._ncu] + ctx.files._ncu_files + own.inputs),
        tools = [ctx.attr._rates[DefaultInfo].files_to_run],
        outputs = [out],
        env = own.env,
        exec_group = DEVICE,
        mnemonic = "CardRecording",
        progress_message = "Recording the probes' table and the floor examples' runs for %{label} on its card",
    )
    return [DefaultInfo(files = depset([out]))]

_card_recording = rule(
    implementation = _card_recording_impl,
    exec_groups = DEVICE_EXEC_GROUPS,
    attrs = {
        "_record": attr.label(default = "//examples/floor:record", executable = True, cfg = config.exec(DEVICE)),
        "_rates": attr.label(default = "//probes:rates", executable = True, cfg = "target"),
        "_examples": attr.label(default = "//examples/floor:floor_examples.bin", allow_single_file = True),
        "_ncu": attr.label(default = "@nsight_compute//:ncu", allow_single_file = True, cfg = config.exec(DEVICE)),
        "_ncu_files": attr.label(default = "@nsight_compute//:profiler", cfg = config.exec(DEVICE)),
    },
)

def card_recording(name, needs, timeout_s, **kwargs):
    """The recording on a card its `needs` route it to (the profiler's counters among them), its stated timeout seconds."""
    _card_recording(name = name, **(device_routing(name, needs, timeout_s) | kwargs))
