"""`warpline_session`: one piece of work's VARIANTS run and merged into one view, as one action (`warpline session`,
docs/guides/run-layer.md#a-session). The variants are the caller's builds of one kernel (the plain build, its stamped builds),
each a command over the files in `data`; the action writes the session's directory (`<name>`: each variant's run, its run
manifest, the variant set and what the recorder merged from it). Where the action runs is the caller's, by Bazel's own
`exec_compatible_with` and `exec_properties` (a card with the profiler's counters, for a profiled variant): this rule names no
platform."""

def _session_impl(ctx):
    out = ctx.actions.declare_directory(ctx.label.name)
    spec = ctx.actions.declare_file(ctx.label.name + ".session.json")
    targets = ctx.attr.data
    variants = []
    for v in json.decode(ctx.attr.variants):
        v = dict(v)
        v["command"] = [ctx.expand_location(c, targets) for c in v["command"]]
        for key in ("regions", "lines"):
            if key in v:
                v[key] = ctx.expand_location(v[key], targets)
        variants.append(v)
    ctx.actions.write(spec, json.encode({"format": "warpline-session/1", "kernel": ctx.attr.kernel, "variants": variants}))
    env = dict(ctx.attr.env)
    inputs = [spec] + ctx.files.data
    if ctx.file.ncu:
        env["CUDA_HOME"] = ctx.file.ncu.dirname
        inputs += [ctx.file.ncu] + ctx.files.ncu_files
    ctx.actions.run(
        executable = ctx.attr._cli[DefaultInfo].files_to_run,
        arguments = ["session", spec.path, "-o", out.path],
        inputs = depset(inputs, transitive = [t[DefaultInfo].default_runfiles.files for t in targets]),
        tools = [t[DefaultInfo].files_to_run for t in targets if t[DefaultInfo].files_to_run.executable],
        outputs = [out],
        env = env,
        mnemonic = "WarplineSession",
        progress_message = "warpline session %{label}",
    )
    return [DefaultInfo(files = depset([out]))]

warpline_session = rule(
    implementation = _session_impl,
    doc = "one piece of work's variants run and merged into one view, as one action (`warpline session`)",
    attrs = {
        "kernel": attr.string(mandatory = True, doc = "the kernel's name, as `warpline run --place` takes it"),
        "variants": attr.string(mandatory = True, doc = "the variants, JSON (`warpline-session/1`'s `variants`): each " +
                                                        "command's, `regions`' and `lines`' `$(location ...)` expanded " +
                                                        "against `data`"),
        "data": attr.label_list(allow_files = True, doc = "everything the variants' commands run and read"),
        "env": attr.string_dict(doc = "the commands' environment, beside the profiler's"),
        "ncu": attr.label(allow_single_file = True, doc = "the pinned profiler (`@nsight_compute//:ncu`), for a profiled " +
                                                          "variant: `CUDA_HOME` its directory"),
        "ncu_files": attr.label_list(allow_files = True, doc = "the profiler's files (`@nsight_compute//:files`)"),
        "_cli": attr.label(default = Label("//:cli"), executable = True, cfg = "exec"),
    },
)
