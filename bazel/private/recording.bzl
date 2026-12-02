"""THE RECORDINGS AS DEVICE ACTIONS: a program run on the card the router places it on by its needs, its directory the
action's output, which a run target then writes into the checkout. `probe_recording` (docs/specs/floor/floor.md#the-probes): a card's
probe program, its table (`rates.json`), written into the card's facts file by `bazel run //probes/record:card -- --from <it>`.
`floor_recording` (docs/specs/floor/floor.md#the-floors-tests): the floor's test kernels' runs, judged by the floor's device test and
written into the fixtures by `bazel run //tests/floor:record -- --from <it>`. Dev only, as the packages that declare them
are (`probes/record/`, `tests/floor/`)."""

load("@fsla_devtools//bazel:defs.bzl", "DEVICE", "DEVICE_EXEC_GROUPS", "device_backend", "device_routing")

def _probe_recording_impl(ctx):
    #: the probe's commit, the checkout's (`--define=probe_commit=...`): `record_card.py` refuses one given empty, and `--from`
    #: holds it to the checkout's
    commit = ctx.var.get("probe_commit", "")
    out = ctx.actions.declare_directory(ctx.label.name)
    own = device_backend(ctx)
    args = ctx.actions.args()
    args.add("--probe-bin", ctx.executable.probe)
    args.add("--out", out.path)
    args.add("--commit", commit)
    ctx.actions.run(
        executable = ctx.executable._record,
        arguments = [args],
        inputs = depset(own.inputs),
        tools = [ctx.attr.probe[DefaultInfo].files_to_run],
        outputs = [out],
        env = own.env,
        exec_group = DEVICE,
        mnemonic = "CardRecording",
        progress_message = "Recording the card's facts by %{label}'s probe on its card",
    )
    return [DefaultInfo(files = depset([out]))]

_probe_recording = rule(
    implementation = _probe_recording_impl,
    exec_groups = DEVICE_EXEC_GROUPS,
    attrs = {
        "probe": attr.label(mandatory = True, executable = True, cfg = "target", doc = "the card's architecture's probe program"),
        "_record": attr.label(default = "//probes/record:card", executable = True, cfg = config.exec(DEVICE)),
    },
)

def probe_recording(name, probe, needs, timeout_s, clock_mhz = None, **kwargs):
    """A card's facts recorded by its architecture's `probe` on a card its `needs` route it to, its stated timeout seconds,
    and, where it locks the SM clock (`gpu_clock_lock` among its needs), the level it locks it at (`clock_mhz`)."""
    _probe_recording(name = name, probe = probe, **(device_routing(name, needs, timeout_s, clock_mhz) | kwargs))

def _floor_recording_impl(ctx):
    out = ctx.actions.declare_directory(ctx.label.name)
    own = device_backend(ctx)
    args = ctx.actions.args()
    args.add("--kernels-bin", ctx.file._kernels)
    args.add("--ncu", ctx.file._ncu)
    args.add("--out", out.path)
    args.add("--clock-control", "none")
    for f in ctx.files.work:
        #: a kernel's work declaration, `<kernel>.work.json`: the recording keeps it with the kernel's run
        args.add("--work=%s=%s" % (f.basename[:-len(".work.json")], f.path))
    ctx.actions.run(
        executable = ctx.executable._record,
        arguments = [args],
        inputs = depset([ctx.file._kernels, ctx.file._ncu] + ctx.files._ncu_files + ctx.files.work + own.inputs),
        outputs = [out],
        env = own.env,
        exec_group = DEVICE,
        mnemonic = "FloorRecording",
        progress_message = "Recording the floor's test kernels' runs for %{label} on its card",
    )
    return [DefaultInfo(files = depset([out]))]

_floor_recording = rule(
    implementation = _floor_recording_impl,
    exec_groups = DEVICE_EXEC_GROUPS,
    attrs = {
        "work": attr.label_list(allow_files = [".work.json"], mandatory = True, doc = "every kernel's work declaration"),
        "_record": attr.label(default = "//tests/floor:record", executable = True, cfg = config.exec(DEVICE)),
        "_kernels": attr.label(default = "//tests/floor:floor_kernels.bin", allow_single_file = True),
        "_ncu": attr.label(default = "@nsight_compute//:ncu", allow_single_file = True, cfg = config.exec(DEVICE)),
        "_ncu_files": attr.label(default = "@nsight_compute//:profiler", cfg = config.exec(DEVICE)),
    },
)

def floor_recording(name, needs, timeout_s, work, **kwargs):
    """The floor's test kernels' runs (stamped and profiled) on a card its `needs` route it to (the profiler's counters
    among them), its stated timeout seconds, and each kernel's `work` declaration."""
    _floor_recording(name = name, work = work, **(device_routing(name, needs, timeout_s) | kwargs))
