// Cursor::park / resume on the host (no GPU, no warp: a one-lane view): a parked cursor resumes to the same row and
// count, and the entries it hands out after the resume are the ones it would have handed out unparked.
// Exits 0 when every check holds.
#include <cstdio>
#include <vector>

#include "warpline/stamp.cuh"

namespace wl = warpline;
using Cur = wl::Cursor<8>;

static int bad = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAILED: %s (line %d)\n", #c, __LINE__); ++bad; } } while (0)

int main() {
  std::vector<wl::Entry> rows(2 * Cur::kRowEntries);
  Cur plain{rows.data() + Cur::kRowEntries + wl::kHead, 0, 1};
  Cur parked = plain;
  uint32_t on;
  for (int i = 0; i < 5; ++i) { plain.next(on); parked.next(on); }

  Cur::Parked slot[2] = {};
  parked.park(&slot[1]);
  parked = Cur{nullptr, 0xdeadbeef, 0};   // the registers are free: scribble over them
  parked.resume(&slot[1]);
  CHECK(parked.to == plain.to);
  CHECK(parked.n == plain.n && parked.n == 5);
  CHECK(parked.mine == 1);
  CHECK(slot[0].to == 0 && slot[0].n == 0);   // a neighbouring slot is untouched

  // the next entries land where they would have: in order, then dropped past capacity (counted, not stored)
  for (int i = 0; i < 6; ++i) {
    uint32_t on_a, on_b;
    wl::Entry* a = plain.next(on_a);
    wl::Entry* b = parked.next(on_b);
    CHECK(a == b && on_a == on_b);
    CHECK(on_a == (i < 3 ? 1u : 0u));
  }
  CHECK(plain.n == parked.n && parked.n == 11);

  // a cursor that is not the writer stays so across a park
  Cur quiet{rows.data() + wl::kHead, 3, 0};
  quiet.park(&slot[0]);
  Cur back{};
  back.resume(&slot[0]);
  CHECK(back.mine == 0 && back.n == 3 && back.to == quiet.to);

  if (!bad) std::printf("park_host: ok\n");
  return bad ? 1 : 0;
}
