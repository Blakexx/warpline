// tests/pricing/card_prices.cc -- THE GENERATED FACTS HEADER, PRICED (docs/specs/floor/floor.md#the-pricing-primitive): the H100's
// header (`warpline_card_header`) evaluated at compile time (`constexpr`: no allocation, no library) and at run time, each
// row's speed at each of its situations and at none, and a fixed set of usages priced, at three SM clocks, as JSON lines that
// `test_pricing.py` holds to the Python binding's over the card's facts file: one implementation, one set of facts.
#include <cstdio>
#include <initializer_list>

#include "warpline/cards/h100_80gb_hbm3.hpp"
#include "warpline/pricing.hpp"

namespace p = warpline::pricing;
namespace h100 = warpline::cards::h100_80gb_hbm3;

//: the usages priced: every kind once, the tensor's in a declared situation and in none
constexpr p::Usage kUses[] = {
    {p::kUseHbmRead, nullptr, nullptr, nullptr, 0, {0, -1}, 1e9},
    {p::kUseL2Shared, nullptr, nullptr, nullptr, 2097152, {0, -1}, 1e8},
    {p::kUseSharedRead, nullptr, nullptr, nullptr, 0, {0, -1}, 1e7},
    {p::kUseTensor, "m64n8k16", "bf16.f32", nullptr, 0, {1, 1}, 1e6},
    {p::kUseTensor, "m16n8k16", "f16.f32", nullptr, 0, {0, -1}, 1e6},
    {p::kUseIssue, nullptr, nullptr, "float", 0, {0, -1}, 1e6},
    {p::kUseGlobalReduce, nullptr, nullptr, nullptr, 0, {0, -1}, 1e6, "red.global.add.f32", "own"},
    {p::kUseSharedPort, nullptr, nullptr, nullptr, 0, {0, -1}, 1e6, "cp.async.cg"},
    {p::kUseL2Shared, nullptr, nullptr, nullptr, 4096, {0, -1}, 1e6},  // below the smallest row (131,072): the smallest row's
};

constexpr p::Price price_at(double clock) {
  constexpr h100::Facts k = h100::card();
  return p::price(k.view(), kUses, 9, h100::sm_count, h100::sm_count, clock);
}

//: COMPILE TIME: the facts are a value, and the price a constant expression
static_assert(h100::card().view().n_rows == h100::kRows, "the header's rows");
static_assert(price_at(1.5).refused == -1 && price_at(1.5).binding >= 0, "the usages are priced at compile time");

int main() {
  const h100::Facts k = h100::card();
  const p::Card c = k.view();
  for (double clock : {0.9, 1.5, 1.83}) {
    for (int r = 0; r < c.n_rows; ++r) {
      const p::Speed any = p::speed(c, r, clock, p::any_situation());
      std::printf("{\"clock\": %.17g, \"row\": %d, \"situation\": null, \"cycle\": %.17g, \"ns\": %.17g}\n", clock, r, any.cycle,
                  any.ns);
      for (int i = 0; i < c.rows[r].count; ++i) {
        const p::Situation s = c.points[c.rows[r].first + i].situation;
        const p::Speed at = p::speed(c, r, clock, s);
        std::printf("{\"clock\": %.17g, \"row\": %d, \"situation\": [%d, %d, %d], \"cycle\": %.17g, \"ns\": %.17g}\n", clock, r,
                    s.warpgroups, s.chain, s.a_registers, at.cycle, at.ns);
      }
    }
    const p::Price q = price_at(clock);
    std::printf("{\"clock\": %.17g, \"price\": [%.17g, %.17g, %d, %.17g, %.17g, %d, %.17g, %.17g, %d, %d]}\n", clock, q.cycles,
                q.ns, q.binding, q.own_cycles, q.own_ns, q.own_binding, q.device_cycles, q.device_ns, q.device_binding,
                q.refused);
  }
  return 0;
}
