"""WARPLINE'S BUILD RULES AND MACROS, re-exported: the one file a workspace loads them from. Each family is a file of its own
under `bazel/private/`; this file defines nothing.

- the checker (`warpline_check_test`, `warpline_check`, `warpline_check_actions`, `warpline_compare_test`,
  `WARPLINE_CHECK_ATTRS`): `bazel/private/checker.bzl`
- the floor's bound as a build action (`warpline_floor_bound`): `bazel/private/floor.bzl`
- a card's generated facts header for the pricing primitive (`warpline_card_header`): `bazel/private/pricing.bzl`
- an architecture's probe program and the CUDA toolchain it is built with (`warpline_rates_probe`, `warpline_cuda_toolchain`):
  `bazel/private/probe.bzl`
- a session of one piece of work's variants, run and merged into one view (`warpline_session`): `bazel/private/session.bzl`

    load("@warpline//:defs.bzl", "warpline_check_test")
"""

load(
    "//bazel/private:checker.bzl",
    _WARPLINE_CHECK_ATTRS = "WARPLINE_CHECK_ATTRS",
    _warpline_check = "warpline_check",
    _warpline_check_actions = "warpline_check_actions",
    _warpline_check_test = "warpline_check_test",
    _warpline_compare_test = "warpline_compare_test",
)
load("//bazel/private:floor.bzl", _warpline_floor_bound = "warpline_floor_bound")
load("//bazel/private:pricing.bzl", _warpline_card_header = "warpline_card_header")
load("//bazel/private:session.bzl", _warpline_session = "warpline_session")
load(
    "//bazel/private:probe.bzl",
    _warpline_cuda_toolchain = "warpline_cuda_toolchain",
    _warpline_rates_probe = "warpline_rates_probe",
)

WARPLINE_CHECK_ATTRS = _WARPLINE_CHECK_ATTRS
warpline_check = _warpline_check
warpline_check_actions = _warpline_check_actions
warpline_check_test = _warpline_check_test
warpline_compare_test = _warpline_compare_test
warpline_floor_bound = _warpline_floor_bound
warpline_card_header = _warpline_card_header
warpline_cuda_toolchain = _warpline_cuda_toolchain
warpline_rates_probe = _warpline_rates_probe
warpline_session = _warpline_session
