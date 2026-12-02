"""`warpline_card_header`: a card's GENERATED FACTS HEADER (docs/specs/floor/floor.md#the-pricing-primitive), `warpline/cards/<slug>.hpp`:
the card's facts and rates as the pricing primitive (`@warpline//:pricing`, `include/warpline/pricing.hpp`) reads them, a
`constexpr` value callable on the host and the device, written by `warpline card-header` from a card's facts file, as a
cc_library a kernel library's planning pass depends on. Generated on every build, never checked in."""

load("@rules_cc//cc:defs.bzl", "cc_library")

def _card_header_impl(ctx):
    out = ctx.outputs.out
    args = ctx.actions.args()
    args.add("card-header", ctx.file.card)
    args.add("--source", ctx.attr.card.label.name if ctx.attr.card.label.workspace_name == "" else str(ctx.attr.card.label))
    args.add("-o", out)
    ctx.actions.run(
        executable = ctx.attr.cli[DefaultInfo].files_to_run,
        arguments = [args],
        inputs = [ctx.file.card],
        outputs = [out],
        mnemonic = "WarplineCardHeader",
        progress_message = "warpline card-header %{label}",
    )
    return [DefaultInfo(files = depset([out]))]

_card_header = rule(
    implementation = _card_header_impl,
    attrs = {
        "card": attr.label(mandatory = True, allow_single_file = [".json"],
                           doc = "the card's facts file with its rates (`@warpline//:warpline/facts/cards/<slug>.json`)"),
        "out": attr.output(mandatory = True, doc = "the header, `warpline/cards/<slug>.hpp`"),
        "cli": attr.label(default = Label("//:checker_cli"), executable = True, cfg = "exec"),
    },
)

def warpline_card_header(name, card, **kwargs):
    """A card's generated facts header as a cc_library: `#include "warpline/cards/<slug>.hpp"`, its namespace
    `warpline::cards::<slug>` (`-` as `_`), `card().view()` the pricing primitive's `Card`.

    Args:
      name: the cc_library.
      card: the card's facts file (a label ending in `<slug>.json`).
      **kwargs: the cc_library's common attributes.
    """
    slug = card.split(":")[-1].split("/")[-1].removesuffix(".json").replace("-", "_")
    _card_header(
        name = name + "_header",
        card = card,
        out = "warpline/cards/%s.hpp" % slug,
        visibility = ["//visibility:private"],
        tags = kwargs.get("tags", []),
    )
    cc_library(
        name = name,
        hdrs = [":" + name + "_header"],
        includes = ["."],
        deps = [Label("//:pricing")],
        **kwargs
    )
