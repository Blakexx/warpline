// tests/pricing/compose_floor.cc -- THE DEVICE-SIDE COMPOSERS, PRICED (docs/specs/floor/floor.md#composing-the-work): a composition
// of pieces (`warpline/compose.hpp`: two overlapped, one run alone, one after) priced with the H100's generated facts header at
// compile time and at run time, at three SM clocks, as JSON lines `test_compose_floor.py` holds to the Python floor's floor of
// the same work composed with `warpline.compose`; and the composition's refusals.
#include <cstdio>
#include <initializer_list>

#include "warpline/cards/h100_80gb_hbm3.hpp"
#include "warpline/compose.hpp"

namespace p = warpline::pricing;
namespace c = warpline::compose;
namespace h100 = warpline::cards::h100_80gb_hbm3;

constexpr p::Situation kAny = {0, -1, -1};
//: the pieces' usages (the Python test's work, kind for kind)
constexpr p::Usage kLoad[] = {{p::kUseHbmRead, nullptr, nullptr, nullptr, 0, kAny, 4e9},
                              {p::kUseIssue, nullptr, nullptr, "global", 0, kAny, 1e6}};
constexpr p::Usage kMma[] = {{p::kUseTensor, "m64n8k16", "bf16.f32", nullptr, 0, {1, 1, -1}, 1e6},
                             {p::kUseSharedRead, nullptr, nullptr, nullptr, 0, kAny, 1e8}};
constexpr p::Usage kStore[] = {{p::kUseHbmWrite, nullptr, nullptr, nullptr, 0, kAny, 2e8}};
constexpr p::Usage kTail[] = {{p::kUseIssue, nullptr, nullptr, "float", 0, kAny, 5e5}};

constexpr c::Floor floor_at(double clock) {
  constexpr h100::Facts k = h100::card();
  const c::Piece at_once[] = {c::piece(kLoad, 2), c::piece(kMma, 2)};
  const c::Piece store = c::serial(c::piece(kStore, 1), "why no overlapped form exists within the resources");
  const c::Piece tail = c::piece(kTail, 1);
  const c::Group steps[] = {c::overlap(at_once, 2), c::alone(&store), c::alone(&tail)};
  p::Usage scratch[8] = {};
  return c::then(k.view(), steps, 3, h100::sm_count, clock, scratch, 8);
}

static_assert(floor_at(1.5).error == c::kComposed && floor_at(1.5).binding >= 0, "the composition is priced at compile time");

int main() {
  const h100::Facts k = h100::card();
  const p::Card card = k.view();
  for (double clock : {0.9, 1.5, 1.83}) {
    const c::Floor f = floor_at(clock);
    std::printf("{\"clock\": %.17g, \"floor\": [%.17g, %.17g, %.17g, %.17g, %.17g, %.17g, %d, %d]}\n", clock, f.cycles, f.ns,
                f.chain_cycles, f.chain_ns, f.device_cycles, f.device_ns, f.binding, f.error);
  }
  //: THE REFUSALS, each by its error: no reason, serial in an overlap, an overlap of one, a scratch too small, a usage no row prices
  const c::Piece plain = c::piece(kStore, 1), other = c::piece(kTail, 1);
  const c::Piece bare = c::serial(plain, nullptr), blank = c::serial(plain, "  "), reasoned = c::serial(plain, "r");
  const c::Piece mixed[] = {reasoned, other}, one[] = {plain};
  const c::Group g_bare[] = {c::alone(&bare)}, g_blank[] = {c::alone(&blank)}, g_mixed[] = {c::overlap(mixed, 2)},
                 g_one[] = {c::overlap(one, 1)}, g_plain[] = {c::alone(&plain), c::alone(&other)};
  constexpr p::Usage kNone[] = {{p::kUseSharedPort, nullptr, nullptr, nullptr, 0, kAny, 1e6, "no.such.op"}};
  const c::Piece none = c::piece(kNone, 1);
  const c::Group g_none[] = {c::alone(&none)};
  p::Usage scratch[8] = {};
  const c::Floor refused[] = {c::then(card, g_bare, 1, h100::sm_count, 1.5, scratch, 8),
                              c::then(card, g_blank, 1, h100::sm_count, 1.5, scratch, 8),
                              c::then(card, g_mixed, 1, h100::sm_count, 1.5, scratch, 8),
                              c::then(card, g_one, 1, h100::sm_count, 1.5, scratch, 8),
                              c::then(card, g_plain, 2, h100::sm_count, 1.5, scratch, 1),
                              c::then(card, g_none, 1, h100::sm_count, 1.5, scratch, 8)};
  std::printf("{\"errors\": [");
  for (int i = 0; i < 6; ++i) std::printf("%s%d", i ? ", " : "", refused[i].error);
  std::printf("]}\n");
  return 0;
}
