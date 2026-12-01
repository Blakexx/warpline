// probes/common/instruction.cuh -- THE TIMED INSTRUCTION LOOPS (docs/floor.md#the-probes): a CTA an SM, 16 warps, each a loop of
// independent instructions whose count a trip is a constant the SASS check holds. `mma_rate`: the warp-level MMA
// (`mma.sync` m16n8k16, f16 into f32). `issue_rate`: the issue of a mix of two pipes (every warp instruction priced), or of
// the float pipe alone (`issue.float`).
#pragma once
#include <string_view>

#include "core.cuh"
#include "descriptor.cuh"

namespace probes {

//: a tensor trip: 4 independent m16n8k16 MMAs a warp
constexpr int kMmaTrip = 4;
//: an issue trip: 64 FFMA and 64 integer adds over 16 chains, and the loop's own 3 instructions (counter, compare, branch)
constexpr int kMixTrip = 131;
//: a float trip: 128 FFMA over 16 chains
constexpr int kFloatTrip = 128;

//: TENSOR: 4 independent m16n8k16 f16 MMAs into f32 a trip a warp; A all 1.0, B all 2^-8, so each MMA adds 16 x 2^-8 = 1/16
//: to every accumulator, exactly
__global__ void __launch_bounds__(kThreads, 1) mma_loop(int iters, float* out, Span* s) {
  const uint32_t a = 0x3C003C00u, b = 0x1C001C00u;
  float c[kMmaTrip][4] = {};
  span_begin(s);
#pragma unroll 1
  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int m = 0; m < kMmaTrip; ++m)
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
          : "+f"(c[m][0]), "+f"(c[m][1]), "+f"(c[m][2]), "+f"(c[m][3])
          : "r"(a), "r"(a), "r"(a), "r"(a), "r"(b), "r"(b));
  }
  span_end(s);
  float* o = out + (blockIdx.x * kThreads + threadIdx.x) * kMmaTrip * 4;
#pragma unroll
  for (int m = 0; m < kMmaTrip; ++m)
#pragma unroll
    for (int j = 0; j < 4; ++j) o[m * 4 + j] = c[m][j];
}

//: the integer step of chain `j`: y_j ^= y_(j+1) & y_(j+2), one LOP3 whose result the next two steps read, so the assembler
//: can fold no two into one (it folds a chain of adds of a constant into a single add)
__host__ __device__ inline uint32_t mix_step(uint32_t a, uint32_t b, uint32_t c) { return a ^ (b & c); }

//: ISSUE: 8 float chains (x = x * 1 + 1) and 8 integer chains (`mix_step`), interleaved, 8 rounds a trip: two pipes, so the
//: warps' issue is what binds
__global__ void __launch_bounds__(kThreads, 1) issue_mix(int iters, float* outf, uint32_t* outi, Span* s) {
  float x[8];
  uint32_t y[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    x[j] = static_cast<float>(j);
    y[j] = word_of(threadIdx.x * 8 + j);
  }
  span_begin(s);
#pragma unroll 1
  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int r = 0; r < 8; ++r)
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        asm volatile("fma.rn.f32 %0, %0, 0f3F800000, 0f3F800000;" : "+f"(x[j]));
        asm volatile("lop3.b32 %0, %0, %1, %2, 0x78;" : "+r"(y[j]) : "r"(y[(j + 1) % 8]), "r"(y[(j + 2) % 8]));
      }
  }
  span_end(s);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    outf[(blockIdx.x * kThreads + threadIdx.x) * 8 + j] = x[j];
    outi[(blockIdx.x * kThreads + threadIdx.x) * 8 + j] = y[j];
  }
}

//: FLOAT: 16 float chains, 8 rounds a trip: the float pipe binds
__global__ void __launch_bounds__(kThreads, 1) issue_float(int iters, float* outf, Span* s) {
  float x[16];
#pragma unroll
  for (int j = 0; j < 16; ++j) x[j] = static_cast<float>(j);
  span_begin(s);
#pragma unroll 1
  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int r = 0; r < 8; ++r)
#pragma unroll
      for (int j = 0; j < 16; ++j) asm volatile("fma.rn.f32 %0, %0, 0f3F800000, 0f3F800000;" : "+f"(x[j]));
  }
  span_end(s);
#pragma unroll
  for (int j = 0; j < 16; ++j) outf[(blockIdx.x * kThreads + threadIdx.x) * 16 + j] = x[j];
}

//: TENSOR: m16n8k16, f16 in, f32 accumulated
inline void mma_rate_run(Device& d, std::string_view fact, const Measure&) {
  const int S = d.sms;
  constexpr int kMmaIters = 1 << 18;
  d.rows.push_back(measure(d, S, static_cast<double>(kMmaTrip) * kMmaIters * (kThreads / 32) * S,
                           {std::string(fact), ", \"shape\": \"m16n8k16\", \"dtype\": \"f16.f32\"",
                            "mma.sync m16n8k16 f16 into f32: 4 independent accumulators a warp, 16 warps a CTA", ""},
                           [&] { mma_loop<<<S, kThreads>>>(kMmaIters, d.outf, d.spans); },
                           [&] {
                             std::vector<float> got(S * kThreads * kMmaTrip * 4);
                             CK(cudaMemcpy(got.data(), d.outf, got.size() * 4, cudaMemcpyDeviceToHost));
                             long long wrong = 0;
                             for (float v : got) wrong += v != kMmaIters / 16.0f;
                             return counted(wrong, static_cast<long long>(got.size()), "accumulators");
                           }));
}

//: the warp-level MMA's rate, m16n8k16 f16 into f32 (a `tensor` row)
constexpr Measure mma_rate() { return {&mma_rate_run}; }

enum class Issue : int { mix, float_pipe };

//: ISSUE: the mix (every class the loop holds), and the float pipe alone
inline void issue_rate_run(Device& d, std::string_view fact, const Measure& m) {
  const int S = d.sms;
  constexpr int kIssueIters = 1 << 17;
  if (static_cast<Issue>(m.a) == Issue::mix) {
    d.rows.push_back(measure(d, S, static_cast<double>(kMixTrip) * kIssueIters * (kThreads / 32) * S,
                             {std::string(fact), "", "8 FFMA and 8 integer-add chains interleaved, 131 warp instructions a trip (the loop's 3 counted)",
                              ""},
                             [&] { issue_mix<<<S, kThreads>>>(kIssueIters, d.outf, d.outi, d.spans); },
                             [&] {
                               //: the float chains of the timed launch, and the integer chains of a short one (64 trips) against
                               //: the host's own steps
                               std::vector<float> f(S * kThreads * 8);
                               CK(cudaMemcpy(f.data(), d.outf, f.size() * 4, cudaMemcpyDeviceToHost));
                               constexpr int kShort = 64;
                               issue_mix<<<S, kThreads>>>(kShort, d.outf, d.outi, d.spans);
                               CK(cudaDeviceSynchronize());
                               std::vector<uint32_t> i(S * kThreads * 8);
                               CK(cudaMemcpy(i.data(), d.outi, i.size() * 4, cudaMemcpyDeviceToHost));
                               long long wrong = 0;
                               for (size_t n = 0; n < f.size(); ++n) wrong += f[n] != static_cast<float>(n % 8) + 8.0f * kIssueIters;
                               for (int t = 0; t < kThreads; ++t) {
                                 uint32_t y[8];
                                 for (int j = 0; j < 8; ++j) y[j] = word_of(t * 8 + j);
                                 for (int step = 0; step < kShort * 8; ++step)
                                   for (int j = 0; j < 8; ++j) y[j] = mix_step(y[j], y[(j + 1) % 8], y[(j + 2) % 8]);
                                 for (int b = 0; b < S; ++b)
                                   for (int j = 0; j < 8; ++j) wrong += i[(b * kThreads + t) * 8 + j] != y[j];
                               }
                               return counted(wrong, static_cast<long long>(2 * f.size()), "chains");
                             }));
    return;
  }
  d.rows.push_back(measure(d, S, static_cast<double>(kFloatTrip) * kIssueIters * (kThreads / 32) * S,
                           {std::string(fact) + ".float", "", "16 FFMA chains, 128 FFMA a trip", ""},
                           [&] { issue_float<<<S, kThreads>>>(kIssueIters, d.outf, d.spans); },
                           [&] {
                             std::vector<float> f(S * kThreads * 16);
                             CK(cudaMemcpy(f.data(), d.outf, f.size() * 4, cudaMemcpyDeviceToHost));
                             long long wrong = 0;
                             for (size_t n = 0; n < f.size(); ++n) wrong += f[n] != static_cast<float>(n % 16) + 8.0f * kIssueIters;
                             return counted(wrong, static_cast<long long>(f.size()), "chains");
                           }));
}

//: the issue rate of `which`: the two pipes' mix (`issue`, every warp instruction) or the float pipe (`issue.float`)
constexpr Measure issue_rate(Issue which) { return {&issue_rate_run, static_cast<long long>(which)}; }

}  // namespace probes
