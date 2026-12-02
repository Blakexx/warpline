// probes/common/reduce.cuh -- THE REDUCE RATE (docs/specs/floor/floor.md#the-probes): fp32 adds into lines of global memory, a CTA's own
// lines or lines every CTA shares, every SM adding: an SM's cycles a 128 bytes added, the least of kRepeats launches after a
// warm-up, swept over the reductions a warp a trip (TRIP) and the least taken. `reduce_rate`: one form and one placement (a
// `global.reduce` cost). GUARDED: the two-wide form
// (`red.global.add.v2.f32`) is sm_90's: its body compiles there alone, and run on a card below compute capability 9.0 it refuses.
#pragma once
#include <string_view>

#include "core.cuh"
#include "descriptor.cuh"

namespace probes {

//: a reduction trip: TRIP warp reductions of a line (128 bytes of fp32, or 256 two-wide), TRIP swept over 4, 8 and 16, a
//: warp's reductions 8192 in all; a CTA's own lines; the shared lines
constexpr int kReduceAll = 8192;
constexpr uint32_t kReduceOwn = 64, kReduceSpread = 1024;

//: one warp's reduction of 1.0 into each float of a line: `red.global.add.f32` (V2 0: 128 bytes a warp) or the two-wide
//: `red.global.add.v2.f32` (V2 1: 256 bytes, sm_90's)
template <int V2>
__device__ __forceinline__ void reduce_line(float* line, int lane) {
  if constexpr (V2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" ::"l"(line + 2 * lane), "f"(1.0f), "f"(1.0f) : "memory");
#endif
  } else {
    asm volatile("red.global.add.f32 [%0], %1;" ::"l"(line + lane), "f"(1.0f) : "memory");
  }
}

//: the line a warp's reduction `k` of its trip `it` lands on, TRIP a trip: OWN, a line of the CTA's own kReduceOwn; else one
//: of the kReduceSpread lines every CTA shares
__host__ __device__ inline uint32_t reduce_at(int own, uint32_t trip, uint32_t cta, uint32_t warp, uint32_t it, uint32_t k) {
  if (own) return cta * kReduceOwn + (warp * trip + k + 7u * it) % kReduceOwn;
  return ((cta * 16u + warp) * 2654435761u + (it * trip + k) * 40503u) % kReduceSpread;
}

//: GLOBAL REDUCTION: every warp TRIP reductions of a line a trip, at the lines `reduce_at` names
template <int V2, int TRIP>
__global__ void __launch_bounds__(kThreads, 1) reduce(int iters, int own, float* lines, Span* s) {
  const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31, width = V2 ? 64 : 32;
  span_begin(s);
#pragma unroll 1
  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int k = 0; k < TRIP; ++k) reduce_line<V2>(lines + width * reduce_at(own, TRIP, blockIdx.x, warp, it, k), lane);
  }
  span_end(s);
}

enum class Reduce : int { f32, v2_f32 };
enum class Lines : int { own, spread };

//: the lines every placement of either form reduces into, made once a program: 64 floats a line, the most lines a placement takes
inline float* reduce_lines(const Device& d, size_t floats) {
  static float* lines = nullptr;
  if (!lines) CK(cudaMalloc(&lines, floats * 4));
  return lines;
}

template <int V2>
void reduce_rate_of(Device& d, std::string_view fact, int own) {
  const int S = d.sms;
  const size_t floats = 64ull * std::max<uint32_t>(S * kReduceOwn, kReduceSpread);
  float* lines = reduce_lines(d, floats);
  const std::string op = V2 ? "red.global.add.v2.f32" : "red.global.add.f32";
  const uint32_t width = V2 ? 64 : 32, count = own ? S * kReduceOwn : kReduceSpread;
  std::optional<Cost> cost = sweep_cost<4, 8, 16>([&](auto n) -> std::optional<Cost> {
    constexpr int T = decltype(n)::value;
    constexpr int iters = kReduceAll / T;
    Cost c{std::string(fact), ", \"op\": \"" + op + "\", \"rows\": \"" + (own ? "own" : "spread") + "\"",
           "16 warps a CTA, each " + std::to_string(T) + " " + op + " a trip of a " + std::to_string(width * 4) +
               "-byte line of 1.0s, into " + (own ? "64 lines of the CTA's own" : "1024 lines every CTA shares") +
               ": an SM's cycles a 128 bytes",
           ""};
    const double units = static_cast<double>(S) * (kThreads / 32) * iters * T * width * 4 / 128;
    for (int i = 0; i <= kRepeats; ++i) {
      CK(cudaMemset(lines, 0, floats * 4));
      reduce<V2, T><<<S, kThreads>>>(iters, own, lines, d.spans);
      CK(cudaDeviceSynchronize());
      CK(cudaGetLastError());
      if (i) c.runs.push_back(1.0 / rate_of(d, S, units).first);
    }
    //: each float of a line is the number of reductions that landed on its line
    std::vector<uint32_t> landed(count, 0);
    for (int b = 0; b < S; ++b)
      for (uint32_t w = 0; w < kThreads / 32; ++w)
        for (int it = 0; it < iters; ++it)
          for (int k = 0; k < T; ++k) ++landed[reduce_at(own, T, b, w, it, k)];
    std::vector<float> got(static_cast<size_t>(count) * width);
    CK(cudaMemcpy(got.data(), lines, got.size() * 4, cudaMemcpyDeviceToHost));
    long long wrong = 0;
    for (size_t f = 0; f < got.size(); ++f) wrong += got[f] != static_cast<float>(landed[f / width]);
    c.cycles = *std::min_element(c.runs.begin(), c.runs.end());
    return finish(c, counted(wrong, static_cast<long long>(got.size()), "floats reduced"));
  });
  if (cost) d.costs.push_back(*cost);
}

inline void reduce_rate_run(Device& d, std::string_view fact, const Measure& m) {
  const int own = static_cast<Lines>(m.b) == Lines::own;
  if (static_cast<Reduce>(m.a) == Reduce::f32) return reduce_rate_of<0>(d, fact, own);
  if (d.prop.major < 9) {
    std::fprintf(stderr, "red.global.add.v2.f32 is sm_90's: the card is of compute capability %d.%d\n", d.prop.major,
                 d.prop.minor);
    std::exit(2);
  }
  reduce_rate_of<1>(d, fact, own);
}

//: the reduce rate of the form `r` into the lines `lines` (a `global.reduce` cost); the two-wide form is sm_90's
constexpr Measure reduce_rate(Reduce r, Lines lines) {
  return {&reduce_rate_run, static_cast<long long>(r), static_cast<long long>(lines)};
}

}  // namespace probes
