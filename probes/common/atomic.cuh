// probes/common/atomic.cuh -- THE SAME-ADDRESS ATOMIC (docs/specs/floor/floor.md#the-probes): `atom.global.add.u32` returning the old value
// (`atom`) and `red.global.add.u32` returning none (`red`), every warp of a CTA issuing it at a counter, the counter of a
// warp's op `o` the one `(warp + o) mod K` of K counters (K a power of two: a mask), each counter in a 128-byte line of its own. A row (`l2.atomic`)
// an op, the lanes of a warp issuing it (1: the warp's first lane alone; 32: every lane at the one address), the counters K,
// and the SMs contending (a CTA an SM, the first `sms` of the card): the atomic operations (a lane's one) a nanosecond, the
// contenders together. Two sweeps of the placement: ONE COUNTER (K 1) with 1, 2, 4 ... 64 and all SMs contending, and ALL
// SMs over K = 2 ... 1024 counters. The work in flight a thread (independent atomics a trip: 2 to 64, and red's to 128; 32 lanes' 2 to 16) is swept.
// The exact check: each counter's final value is the operations that landed on it (the host counts them), and a returning
// atom's old values on one counter are 0 ... n - 1, so the sum of every thread's returns is the sum over the counters of
// n (n - 1) / 2.
//
// What a row decides: what a counter shared by many warps (a work queue's ticket, a barrier's arrival count) costs as the
// contenders grow, whether a counter in a line of its own spreads, and whether red's no-return form is cheaper than atom's.
#pragma once
#include <string_view>

#include "core.cuh"
#include "descriptor.cuh"

namespace probes {

//: the atomics a warp issues (a lane's: LANES x this, counted per warp instruction a lane at most), and the most counters
constexpr int kAtomicOpsWide = 256, kAtomicOpsNarrow = 4096;
constexpr uint32_t kAtomicMaxCounters = 1024;
//: the most independent returning atoms a thread holds (a trip's returns are registers a thread of 512 holds, 128 each: 112 is
//: the most that compiles without spilling, 126 registers; 120 spills): the atom's sweep ends at it, a row still rising there
//: register-limited (`sweep_to_limit`). A returning atom pays its trip's drain (its returns waited for before the next trip's
//: atomics, the assembler hoisting a sum above them): the H100's 1 / rate is about 5.6 + 10 / T cycles an SM at one
//: lane (T 2 to 64, 2026-12-02 recordings), so its rate a cycle is still 1% to 3% a doubling at 64 on its way to 0.18, where
//: red's no-return form (no drain) holds 0.1955 from T 32
constexpr int kAtomReturnsMost = 112;

//: ATOMIC ADDS: every warp `ops` atomics of 1 at its counters (a counter 32 words apart), TRIP independent ones a trip; the
//: first lane alone (LANES 1) or all 32 at the one address. RED: red, no value returned; else atom, the old values summed.
//: A trip's returns are waited for before the next trip's atomics issue (the assembler hoists a sum of the previous trip's
//: returns above the new atomics, so a split into two halves whose returns lag one another does not overlap them), which is
//: why TRIP is swept far: a trip's drain is the less of the trip's time the more atomics the trip holds
template <int RED, int LANES, int TRIP>
__global__ void __launch_bounds__(kThreads, 1) atomic_add(int iters, uint32_t counters, uint32_t* line, unsigned long long* sums,
                                                          Span* s) {
  const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31, mine = blockIdx.x * (kThreads / 32) + warp;
  span_begin(s);
  unsigned long long sum = 0;
#pragma unroll 1
  for (int it = 0; it < iters; ++it) {
    uint32_t got[TRIP];
#pragma unroll
    for (int k = 0; k < TRIP; ++k) {
      uint32_t* at = line + 32 * ((mine + it * TRIP + k) & (counters - 1));
      got[k] = 0;
      if (LANES == 32 || lane == 0) {
        if constexpr (RED)
          asm volatile("red.global.add.u32 [%0], %1;" ::"l"(at), "r"(1u) : "memory");
        else
          asm volatile("atom.global.add.u32 %0, [%1], %2;" : "=r"(got[k]) : "l"(at), "r"(1u) : "memory");
      }
    }
#pragma unroll
    for (int k = 0; k < TRIP; ++k) sum += got[k];
  }
  span_end(s);
  sums[blockIdx.x * kThreads + threadIdx.x] = sum;
}

enum class Atomic : int { atom, red };

//: the operations (a lane's) that landed on each counter, and the sum of the returns they make: the host's
inline std::vector<uint32_t> atomic_landed(int ctas, int ops, uint32_t counters, int lanes) {
  std::vector<uint32_t> n(counters, 0);
  for (uint32_t w = 0; w < static_cast<uint32_t>(ctas) * (kThreads / 32); ++w)
    for (int o = 0; o < ops; ++o) n[(w + o) & (counters - 1)] += lanes;
  return n;
}

template <int RED, int LANES>
void atomic_placement(Device& d, std::string_view fact, int ctas, uint32_t counters, uint32_t* line,
                      unsigned long long* sums) {
  const std::string op = RED ? "red.global.add.u32" : "atom.global.add.u32";
  const auto each = [&](auto n) -> std::optional<Row> {
    constexpr int T = decltype(n)::value;
    //: the atomics a warp issues, a whole number of trips (the atom's 112 a trip: 4032 of the 4096)
    const int ops = LANES == 32 ? kAtomicOpsWide : kAtomicOpsNarrow / T * T;
    const double work = static_cast<double>(ctas) * (kThreads / 32) * ops * LANES;
    Row r = measure(
        d, ctas, work,
        {std::string(fact),
         ", \"op\": \"" + op + "\", \"lanes\": " + std::to_string(LANES) + ", \"counters\": " + std::to_string(counters),
         std::string("every warp of ") + std::to_string(ctas) + " CTAs " + std::to_string(ops) + " " + op + " of 1 at " +
             std::to_string(counters) + " counters in 128-byte lines of their own, " +
             (LANES == 32 ? "all 32 lanes at the one address" : "the first lane alone") + ", " + std::to_string(T) +
             " independent a trip: the operations (a lane's) a nanosecond, the CTAs together",
         ""},
        [&] {
          CK(cudaMemset(line, 0, kAtomicMaxCounters * 128));
          atomic_add<RED, LANES, T><<<ctas, kThreads>>>(ops / T, counters, line, sums, d.spans);
        },
        [&] {
          const std::vector<uint32_t> landed = atomic_landed(ctas, ops, counters, LANES);
          std::vector<uint32_t> got(static_cast<size_t>(kAtomicMaxCounters) * 32);
          CK(cudaMemcpy(got.data(), line, got.size() * 4, cudaMemcpyDeviceToHost));
          long long wrong = 0;
          for (uint32_t c = 0; c < counters; ++c) wrong += got[c * 32] != landed[c];
          std::string out = counted(wrong, counters, "counters' final values");
          if (!RED && wrong == 0) {
            std::vector<unsigned long long> back(static_cast<size_t>(ctas) * kThreads);
            CK(cudaMemcpy(back.data(), sums, back.size() * 8, cudaMemcpyDeviceToHost));
            unsigned long long have = 0, want = 0;
            for (unsigned long long x : back) have += x;
            for (uint32_t c = 0; c < counters; ++c) want += static_cast<unsigned long long>(landed[c]) * (landed[c] - 1ull) / 2;
            if (have != want) out = "the returned old values sum to " + std::to_string(have) + ", not " + std::to_string(want);
            else out += ", the returns' sum exact";
          }
          return out;
        });
    return r;
  };
  std::optional<Row> row;
  if constexpr (LANES == 32)
    row = sweep<2, 4, 8, 16>(each);
  else if constexpr (RED)
    row = sweep<2, 4, 8, 16, 32, 64, 128>(each);
  else
    row = sweep_to_limit<2, 4, 8, 16, 32, 64, kAtomReturnsMost>(each);
  if (row) d.measures.push_back(*row);
}

template <int RED, int LANES>
void atomic_rate_of(Device& d, std::string_view fact) {
  static unsigned long long* sums = nullptr;
  static uint32_t* line = nullptr;
  if (!line) {
    CK(cudaMalloc(&line, kAtomicMaxCounters * 128));
    CK(cudaMalloc(&sums, static_cast<size_t>(d.sms) * kThreads * 8));
  }
  //: ONE COUNTER: 1, 2, 4 ... 64 SMs and all
  for (int c = 1; c < d.sms; c *= 2) atomic_placement<RED, LANES>(d, fact, c, 1, line, sums);
  atomic_placement<RED, LANES>(d, fact, d.sms, 1, line, sums);
  //: ALL SMS over K counters
  for (uint32_t k = 2; k <= kAtomicMaxCounters; k *= 2) atomic_placement<RED, LANES>(d, fact, d.sms, k, line, sums);
}

inline void atomic_run(Device& d, std::string_view fact, const Measure& m) {
  const bool red = static_cast<Atomic>(m.a) == Atomic::red;
  if (red) return m.b == 32 ? atomic_rate_of<1, 32>(d, fact) : atomic_rate_of<1, 1>(d, fact);
  return m.b == 32 ? atomic_rate_of<0, 32>(d, fact) : atomic_rate_of<0, 1>(d, fact);
}

//: the same-address atomic `op` (`atom` returning, `red` not) issued by `lanes` (1 or 32) lanes of a warp (`l2.atomic` rows)
constexpr Measure atomic_rate(Atomic op, int lanes) { return {&atomic_run, static_cast<long long>(op), lanes}; }

}  // namespace probes
