// include/warpline/compose.hpp -- COMPOSING THE WORK, DEVICE SIDE (docs/specs/floor/floor.md#composing-the-work): the helpers a
// work function builds the floor's work with in Python (`warpline/compose.py`: `piece`, `overlap`, `then`, `serial`), for a
// composer that runs on the device (a planning launch's carve), header-only on the pricing primitive (`pricing.hpp`): no
// allocation, no standard library, host and device. Each piece is a role's phase's USAGES (`pricing::Usage`); each is priced
// through the primitive; the result is the floor the Python floor writes for the same work (`warpline.floor`, held to it by
// `//tests/pricing:test_compose`).
//
//   namespace c = warpline::compose;
//   const c::Piece load  = c::piece(load_use, 2), mma = c::piece(mma_use, 1);
//   const c::Piece store = c::serial(c::piece(store_use, 1), "why no overlapped form exists within the resources");
//   const c::Piece at_once[] = {load, mma};
//   const c::Group steps[] = {c::overlap(at_once, 2), c::alone(&store)};       // `then`: the groups in sequence
//   warpline::pricing::Usage scratch[16];                                      // the groups' usages together
//   const c::Floor f = c::then(k.view(), steps, 2, k.sms, 1.8, scratch, 16);   // f.ns, f.binding; f.error != c::kComposed: refused
//
// THE FLOOR OF A SEQUENCE (the Python floor's): each group priced on its own at its summed work (an overlap's pieces together),
// the SM's own streams' floors summed in sequence (the CHAIN), the device's streams priced over the whole work at once (the
// DEVICE), the launch's the larger. A serial piece is alone and needs its reason; an overlap is two or more pieces, none
// serial. (The Python's roles are the names of the phases; here a piece is its usages, a role's own phases are a sequence.)
#pragma once

#include "warpline/pricing.hpp"

namespace warpline::compose {

//: A PIECE: a role's phase's usages (`count` of them), alone (`serial`) with its reason (`why`)
struct Piece {
  const pricing::Usage* use;
  int count;
  const char* why;
  bool alone;
};

//: WHY a composition is refused (`Floor::error`): a serial piece with no reason, a serial piece in an overlap, an overlap of
//: fewer than two pieces, a scratch too small for the usages, or a usage no row prices (`Floor::refused`, `Floor::why`)
enum Error : int { kComposed = 0, kNoReason, kSerialInOverlap, kSmallOverlap, kScratch, kUnpriced };

WARPLINE_PRICING_FN constexpr Piece piece(const pricing::Usage* use, int count) { return Piece{use, count, nullptr, false}; }

//: the piece run alone, with the reason no overlapped form exists (a null or blank reason is refused when composed)
WARPLINE_PRICING_FN constexpr Piece serial(Piece p, const char* why) {
  p.why = why;
  p.alone = true;
  return p;
}

//: A GROUP: pieces that run at once (`overlap`), or one piece alone (`alone`)
struct Group {
  const Piece* pieces;
  int count;
  bool at_once;
};

WARPLINE_PRICING_FN constexpr Group overlap(const Piece* pieces, int count) { return Group{pieces, count, true}; }
WARPLINE_PRICING_FN constexpr Group alone(const Piece* p) { return Group{p, 1, false}; }

//: THE FLOOR: the SMs' chain and the device's, each in cycles and nanoseconds, the launch's (the larger), its binding row
//: (`pricing::Card` row index, -1 where no work) and `error`; `group` the group refused, `refused` and `why` the pricing's
struct Floor {
  double cycles, ns;
  double chain_cycles, chain_ns;
  double device_cycles, device_ns;
  int binding;
  int error, group, refused, why;
};

WARPLINE_PRICING_FN constexpr bool stated(const char* why) {
  if (why == nullptr) return false;
  for (; *why != 0; ++why)
    if (*why != ' ' && *why != '\t' && *why != '\n') return true;
  return false;
}

//: THE FLOOR OF `n` groups in sequence on the card's rows measured on `sms` SMs at the SM clock `clock_ghz`; `scratch` (`cap`
//: usages) holds the usages of a group, then of the whole work, for the primitive
WARPLINE_PRICING_FN constexpr Floor then(const pricing::Card& card, const Group* groups, int n, int sms, double clock_ghz,
                                         pricing::Usage* scratch, int cap) {
  Floor out{0, 0, 0, 0, 0, 0, -1, kComposed, -1, -1, pricing::kPriced};
  int total = 0;
  for (int g = 0; g < n && out.error == kComposed; ++g) {
    const Group& group = groups[g];
    if (group.count < 1 || (group.at_once && group.count < 2)) out.error = kSmallOverlap;
    for (int p = 0; p < group.count && out.error == kComposed; ++p) {
      const Piece& piece = group.pieces[p];
      if (piece.alone && group.at_once) out.error = kSerialInOverlap;
      else if (piece.alone && !stated(piece.why)) out.error = kNoReason;
      total += piece.count;
    }
    if (out.error != kComposed) out.group = g;
  }
  if (out.error == kComposed && total > cap) out.error = kScratch;
  if (out.error != kComposed) return out;
  int lead = -1;
  double lead_ns = 0;
  int placed = 0;
  for (int g = 0; g < n && out.error == kComposed; ++g) {
    int begin = placed;
    for (int p = 0; p < groups[g].count; ++p)
      for (int u = 0; u < groups[g].pieces[p].count; ++u) scratch[placed++] = groups[g].pieces[p].use[u];
    const pricing::Price at = pricing::price(card, scratch + begin, placed - begin, sms, sms, clock_ghz);
    if (at.refused >= 0) {
      out.error = kUnpriced, out.group = g, out.refused = at.refused, out.why = at.why;
      break;
    }
    out.chain_cycles += at.own_cycles;
    out.chain_ns += at.own_ns;
    if (at.own_binding >= 0 && (lead < 0 || at.own_ns > lead_ns)) lead = at.own_binding, lead_ns = at.own_ns;
  }
  if (out.error != kComposed) return out;
  const pricing::Price device = pricing::price(card, scratch, placed, sms, sms, clock_ghz);
  out.device_cycles = device.device_cycles;
  out.device_ns = device.device_ns;
  const bool chain = out.chain_ns >= out.device_ns;
  out.cycles = out.chain_cycles > out.device_cycles ? out.chain_cycles : out.device_cycles;
  out.ns = chain ? out.chain_ns : out.device_ns;
  out.binding = chain ? lead : device.device_binding;
  return out;
}

}  // namespace warpline::compose
