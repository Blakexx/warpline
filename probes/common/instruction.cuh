// probes/common/instruction.cuh -- THE TIMED INSTRUCTION LOOPS (docs/specs/floor/floor.md#the-probes): a CTA an SM, 16 warps, each a
// loop of independent instructions whose count a trip is a constant the SASS check holds, the count of independent ones
// swept. `mma_rate`: the warp-level MMA (`mma.sync` m16n8k16, f16 into f32) in each SITUATION (docs/specs/floor/floor.md#points-by-situation):
// 4, 8, 12 or 16 warps a CTA (1 to 4 warpgroups' warps issuing at once), each ACC independent accumulators (swept) or one
// dependent chain (ACC 1). `issue_rate`: the issue of a mix of two pipes (every warp instruction priced), or of the float
// pipe alone (`issue.float`), CHAINS chains a pipe a thread.
#pragma once
#include <string_view>

#include "core.cuh"
#include "descriptor.cuh"

namespace probes {

//: a tensor trip: ACC independent m16n8k16 MMAs a warp, ACC swept over 2, 4, 8, 16 and 24 (24 the most 16 warps' 128 registers hold: 28 fits, 32 spills; a warpgroup's CTA, 128 threads of up to 255 registers, to 32, 48 and 60, 62 spills; a trip's loop
//: instructions cost the pipe less the more MMAs it holds), every warp's MMAs 2^20 in all (a trip of 24 the 2^20 floored)
constexpr int kMmaAll = 1 << 20;
//: an issue trip: CHAINS chains a pipe a thread, 8 rounds: 16 x CHAINS warp instructions (8 x CHAINS FFMA and as many
//: LOP3) and the loop's own 3 (counter, compare, branch), CHAINS swept over 2, 4 and 8 (sm_80's assembler leaves a larger
//: trip's loop by a call, a fourth instruction of its own the row's count would miss); a float trip 512 FFMA, CHAINS chains
//: of 512 / CHAINS rounds, CHAINS swept over 4, 8, 16 and 32 (the loop's own instructions, which the row does not price,
//: under 0.8% of the trip's issue); each a thread's 2^24 FFMA in all
constexpr int kIssueRounds = 8, kFloatTrip = 512, kIssueAll = 1 << 24;

//: an MMA's fragments, each register its own word of global memory, read once before the loop: the assembler cannot tell
//: they hold one value nor read them again, so it builds the A and B register tuples once (given one value it copies it into
//: each tuple's registers every trip; given kernel parameters, sm_80's reads them from the constant bank every trip)
struct Fragments {
  uint32_t a[4], b[2];
};

//: TENSOR: ACC independent m16n8k16 f16 MMAs into f32 a trip a warp; A all 1.0, B all 2^-8, so each MMA adds 16 x 2^-8 = 1/16
//: to every accumulator, exactly. The trip is its MMAs and the loop's own instructions (`Fragments`)
template <int ACC, int BOUND = kThreads>
__global__ void __launch_bounds__(BOUND, 1) mma_loop(int iters, const Fragments* fragments, float* out, Span* s) {
  const Fragments f = *fragments;
  float c[ACC][4] = {};
  span_begin(s);
#pragma unroll 1
  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int m = 0; m < ACC; ++m)
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
          : "+f"(c[m][0]), "+f"(c[m][1]), "+f"(c[m][2]), "+f"(c[m][3])
          : "r"(f.a[0]), "r"(f.a[1]), "r"(f.a[2]), "r"(f.a[3]), "r"(f.b[0]), "r"(f.b[1]));
  }
  span_end(s);
  float* o = out + (blockIdx.x * kThreads + threadIdx.x) * ACC * 4;
#pragma unroll
  for (int m = 0; m < ACC; ++m)
#pragma unroll
    for (int j = 0; j < 4; ++j) o[m * 4 + j] = c[m][j];
}

//: the integer step of chain `j`: y_j ^= y_(j+1) & y_(j+2), one LOP3 whose result the next two steps read, so the assembler
//: can fold no two into one (it folds a chain of adds of a constant into a single add)
__host__ __device__ inline uint32_t mix_step(uint32_t a, uint32_t b, uint32_t c) { return a ^ (b & c); }

//: ISSUE: CHAINS float chains (x = x * 1 + 1) and CHAINS integer chains (`mix_step`), interleaved, 8 rounds a trip: two
//: pipes, so the warps' issue is what binds
template <int CHAINS>
__global__ void __launch_bounds__(kThreads, 1) issue_mix(int iters, float* outf, uint32_t* outi, Span* s) {
  float x[CHAINS];
  uint32_t y[CHAINS];
#pragma unroll
  for (int j = 0; j < CHAINS; ++j) {
    x[j] = static_cast<float>(j);
    y[j] = word_of(threadIdx.x * CHAINS + j);
  }
  span_begin(s);
#pragma unroll 1
  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int r = 0; r < kIssueRounds; ++r)
#pragma unroll
      for (int j = 0; j < CHAINS; ++j) {
        asm volatile("fma.rn.f32 %0, %0, 0f3F800000, 0f3F800000;" : "+f"(x[j]));
        asm volatile("lop3.b32 %0, %0, %1, %2, 0x78;" : "+r"(y[j]) : "r"(y[(j + 1) % CHAINS]), "r"(y[(j + 2) % CHAINS]));
      }
  }
  span_end(s);
#pragma unroll
  for (int j = 0; j < CHAINS; ++j) {
    outf[(blockIdx.x * kThreads + threadIdx.x) * CHAINS + j] = x[j];
    outi[(blockIdx.x * kThreads + threadIdx.x) * CHAINS + j] = y[j];
  }
}

//: FLOAT: CHAINS float chains, 512 / CHAINS rounds a trip: the float pipe binds
template <int CHAINS>
__global__ void __launch_bounds__(kThreads, 1) issue_float(int iters, float* outf, Span* s) {
  float x[CHAINS];
#pragma unroll
  for (int j = 0; j < CHAINS; ++j) x[j] = static_cast<float>(j);
  span_begin(s);
#pragma unroll 1
  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int r = 0; r < kFloatTrip / CHAINS; ++r)
#pragma unroll
      for (int j = 0; j < CHAINS; ++j) asm volatile("fma.rn.f32 %0, %0, 0f3F800000, 0f3F800000;" : "+f"(x[j]));
  }
  span_end(s);
#pragma unroll
  for (int j = 0; j < CHAINS; ++j) outf[(blockIdx.x * kThreads + threadIdx.x) * CHAINS + j] = x[j];
}

//: the fragments: A's f16 pairs all 1.0, B's all 2^-8
constexpr Fragments kOnes{{0x3C003C00u, 0x3C003C00u, 0x3C003C00u, 0x3C003C00u}, {0x1C001C00u, 0x1C001C00u}};

//: TENSOR: m16n8k16, f16 in, f32 accumulated, at `W` warpgroups' warps a CTA (4W warps), ACC accumulators a warp: the
//: timed launch of `mma_loop<ACC>`, its rate an MMA warp instruction a cycle an SM, its row the situation's
template <int ACC, int BOUND = kThreads>
std::optional<Row> mma_situated(Device& d, std::string_view fact, const Fragments* ones, int W) {
  const int S = d.sms, threads = W * 128;
  constexpr int iters = kMmaAll / ACC;
  const bool chain = ACC == 1;
  return measure(d, S, static_cast<double>(ACC) * iters * (threads / 32) * S,
                 {std::string(fact), ", \"shape\": \"m16n8k16\", \"dtype\": \"f16.f32\", \"warpgroups\": " +
                                         std::to_string(W) + ", \"chain\": " + (chain ? "true" : "false") +
                                         ", \"a_registers\": true",
                  "mma.sync m16n8k16 f16 into f32: " +
                      (chain ? std::string("one accumulator a warp, each MMA into the one before it")
                             : std::to_string(ACC) + " independent accumulators a warp") +
                      ", " + std::to_string(threads / 32) + " warps a CTA, the fragments read once, before the loop",
                  ""},
                 [&] { mma_loop<ACC, BOUND><<<S, threads>>>(iters, ones, d.outf, d.spans); },
                 [&] {
                   std::vector<float> got(S * kThreads * ACC * 4);
                   CK(cudaMemcpy(got.data(), d.outf, got.size() * 4, cudaMemcpyDeviceToHost));
                   long long wrong = 0, checked = 0;
                   for (size_t i = 0; i < got.size(); ++i) {
                     if (static_cast<int>(i / (ACC * 4) % kThreads) >= threads) continue;
                     wrong += got[i] != iters / 16.0f;
                     ++checked;
                   }
                   return counted(wrong, checked, "accumulators");
                 });
}

//: TENSOR: m16n8k16 at each situation: 1 to 4 warpgroups' warps a CTA, each swept over its independent accumulators a warp
//: (`chain` false) and a dependent chain (`chain` true, one accumulator a warp)
inline void mma_rate_run(Device& d, std::string_view fact, const Measure&) {
  static Fragments* ones = nullptr;
  if (!ones) {
    CK(cudaMalloc(&ones, sizeof(Fragments)));
    CK(cudaMemcpy(ones, &kOnes, sizeof(Fragments), cudaMemcpyHostToDevice));
  }
  for (int W = 1; W <= 4; ++W) {
    //: ONE WARPGROUP (4 warps a CTA) compiles for 128 threads, so each thread holds up to 255 registers, not the 512's 128: its
    //: sweep runs on to the registers' limit (`kMmaWide`), where the loop's own instructions are the least of a trip
    std::optional<Row> row =
        W == 1 ? sweep_to_limit<2, 4, 8, 16, 24, 32, 48, 60>(
                     [&](auto n) { return mma_situated<decltype(n)::value, kWarpgroup>(d, fact, ones, W); })
               : sweep<2, 4, 8, 16, 24>([&](auto n) { return mma_situated<decltype(n)::value>(d, fact, ones, W); });
    if (row) d.rows.push_back(*row);
    row = chained([&](auto n) { return mma_situated<decltype(n)::value>(d, fact, ones, W); });
    if (row) d.rows.push_back(*row);
  }
}

//: the warp-level MMA's rate, m16n8k16 f16 into f32 (a `tensor` row)
constexpr Measure mma_rate() { return {&mma_rate_run}; }

enum class Issue : int { mix, float_pipe };

//: ISSUE: the mix (every class the loop holds), and the float pipe alone, each swept over its chains a thread
inline void issue_rate_run(Device& d, std::string_view fact, const Measure& m) {
  const int S = d.sms;
  std::optional<Row> row;
  if (static_cast<Issue>(m.a) == Issue::mix) {
    row = sweep<2, 4, 8>([&](auto n) -> std::optional<Row> {
      constexpr int C = decltype(n)::value;
      constexpr int iters = kIssueAll / (kIssueRounds * C), trip = 2 * kIssueRounds * C + 3;
      return measure(d, S, static_cast<double>(trip) * iters * (kThreads / 32) * S,
                     {std::string(fact), "",
                      std::to_string(C) + " FFMA and " + std::to_string(C) + " integer chains interleaved, " +
                          std::to_string(trip) + " warp instructions a trip (the loop's 3 counted)",
                      ""},
                     [&] { issue_mix<C><<<S, kThreads>>>(iters, d.outf, d.outi, d.spans); },
                     [&] {
                       //: the float chains of the timed launch, and the integer chains of a short one (64 trips)
                       //: against the host's own steps
                       std::vector<float> f(S * kThreads * C);
                       CK(cudaMemcpy(f.data(), d.outf, f.size() * 4, cudaMemcpyDeviceToHost));
                       constexpr int kShort = 64;
                       issue_mix<C><<<S, kThreads>>>(kShort, d.outf, d.outi, d.spans);
                       CK(cudaDeviceSynchronize());
                       std::vector<uint32_t> i(S * kThreads * C);
                       CK(cudaMemcpy(i.data(), d.outi, i.size() * 4, cudaMemcpyDeviceToHost));
                       long long wrong = 0;
                       for (size_t k = 0; k < f.size(); ++k)
                         wrong += f[k] != static_cast<float>(k % C) + static_cast<float>(kIssueRounds) * iters;
                       for (int t = 0; t < kThreads; ++t) {
                         uint32_t y[C];
                         for (int j = 0; j < C; ++j) y[j] = word_of(t * C + j);
                         for (int step = 0; step < kShort * kIssueRounds; ++step)
                           for (int j = 0; j < C; ++j) y[j] = mix_step(y[j], y[(j + 1) % C], y[(j + 2) % C]);
                         for (int b = 0; b < S; ++b)
                           for (int j = 0; j < C; ++j) wrong += i[(b * kThreads + t) * C + j] != y[j];
                       }
                       return counted(wrong, static_cast<long long>(2 * f.size()), "chains");
                     });
    });
  } else {
    row = sweep<4, 8, 16, 32>([&](auto n) -> std::optional<Row> {
      constexpr int C = decltype(n)::value;
      constexpr int iters = kIssueAll / kFloatTrip;
      return measure(d, S, static_cast<double>(kFloatTrip) * iters * (kThreads / 32) * S,
                     {std::string(fact) + ".float", "",
                      std::to_string(C) + " FFMA chains, " + std::to_string(kFloatTrip) + " FFMA a trip", ""},
                     [&] { issue_float<C><<<S, kThreads>>>(iters, d.outf, d.spans); },
                     [&] {
                       std::vector<float> f(S * kThreads * C);
                       CK(cudaMemcpy(f.data(), d.outf, f.size() * 4, cudaMemcpyDeviceToHost));
                       long long wrong = 0;
                       for (size_t k = 0; k < f.size(); ++k)
                         wrong += f[k] != static_cast<float>(k % C) + static_cast<float>(kFloatTrip / C) * iters;
                       return counted(wrong, static_cast<long long>(f.size()), "chains");
                     });
    });
  }
  if (row) d.rows.push_back(*row);
}

//: the issue rate of `which`: the two pipes' mix (`issue`, every warp instruction) or the float pipe (`issue.float`)
constexpr Measure issue_rate(Issue which) { return {&issue_rate_run, static_cast<long long>(which)}; }

}  // namespace probes
