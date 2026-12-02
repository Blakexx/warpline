// probes/common/wgmma.cuh -- THE WARPGROUP MMA, sm_90a's (docs/specs/floor/floor.md#the-probes). `wgmma_rate`: its throughput, 4
// warpgroups a CTA each a loop of commit groups of STEPS m64n64k16 steps into 2 accumulators, STEPS swept (a `tensor`
// row of 4 warpgroups, `chain` false). `wgmma_step`: its latency chain, one warpgroup an SM, a group of 8 steps of m64nNk16
// into one accumulator less a group of 4, over 4 (a `tensor` row of 1 warpgroup, `chain` true: a step's 4 warp instructions
// over its cycles).
// GUARDED: the kernels' bodies compile on sm_90a alone (the image of another architecture is an empty kernel), and a
// primitive run on a card of another compute capability than 9.0 refuses.
#pragma once
#include <string_view>

#include "core.cuh"
#include "descriptor.cuh"

namespace probes {

//: a warpgroup MMA trip: STEPS m64n64k16 steps a warpgroup in one commit group (a warp instruction each of its 4 warps),
//: STEPS swept over 2, 4 and 8, a warpgroup's steps 2^18 in all; a warpgroup's threads; the tiles of A (64 x 16) and of B
//: (16 x 64), bf16, K-major, no swizzle (core matrices 128 bytes apart along K, 256 along M or N)
constexpr int kWgmmaAll = 1 << 18, kWarpgroup = 128, kWgmmaA = 2048, kWgmmaB = 2048;

//: a GMMA operand descriptor of a shared tile, no swizzle: its address, its leading and its stride byte offsets (16-byte units)
__device__ __forceinline__ uint64_t wgmma_desc(uint32_t at, uint32_t lead, uint32_t stride) {
  return uint64_t((at >> 4) & 0x3fffu) | (uint64_t(lead & 0x3fffu) << 16) | (uint64_t(stride & 0x3fffu) << 32);
}

__device__ __forceinline__ void wgmma_fence() {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#endif
}

//: commit the warpgroup's MMAs as a group, and wait until none is in flight
__device__ __forceinline__ void wgmma_commit_wait() {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  asm volatile("wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 0;" ::: "memory");
#endif
}

//: the generic proxy's stores into shared memory made visible to the async proxy's reads (a wgmma's operands)
__device__ __forceinline__ void async_fence() {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
}

//: a register an asynchronous MMA wrote, held behind the wait the compiler cannot see it depends on
__device__ __forceinline__ void wgmma_hold(float& r) { asm volatile("" : "+f"(r) : : "memory"); }

//: m64nNk16, bf16 into f32, both operands shared memory, K-major: `d` += A [64 x 16] B [16 x N]
template <int N>
__device__ void wgmma_ss(float (&d)[N / 2], uint64_t a, uint64_t b);

template <>
__device__ __forceinline__ void wgmma_ss<8>(float (&d)[4], uint64_t a, uint64_t b) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  asm volatile("{ .reg .pred p; setp.ne.b32 p, %6, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, %4, %5, p, 1, 1, 0, 0; }"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "l"(a), "l"(b), "r"(1));
#endif
}

template <>
__device__ __forceinline__ void wgmma_ss<16>(float (&d)[8], uint64_t a, uint64_t b) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  asm volatile("{ .reg .pred p; setp.ne.b32 p, %10, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1, 0, 0; }"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
               : "l"(a), "l"(b), "r"(1));
#endif
}

template <>
__device__ __forceinline__ void wgmma_ss<32>(float (&d)[16], uint64_t a, uint64_t b) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  asm volatile("{ .reg .pred p; setp.ne.b32 p, %18, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, p, 1, 1, 0, 0; }"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
               : "l"(a), "l"(b), "r"(1));
#endif
}

template <>
__device__ __forceinline__ void wgmma_ss<64>(float (&d)[32], uint64_t a, uint64_t b) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  asm volatile("{ .reg .pred p; setp.ne.b32 p, %34, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1, 0, 0; }"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "l"(a), "l"(b), "r"(1));
#endif
}

__device__ __forceinline__ void wgmma_rs(float (&d)[32], const uint32_t (&a)[4], uint64_t b) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  asm volatile("{ .reg .pred p; setp.ne.b32 p, %37, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0; }"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(1));
#endif
}

//: a shared tile's bf16 elements, every one `v`, written by the CTA's threads
__device__ __forceinline__ void fill_bf16(uint16_t* tile, int count, uint16_t v) {
  for (int i = threadIdx.x; i < count; i += blockDim.x) tile[i] = v;
}

constexpr uint16_t kBf16One = 0x3F80, kBf16Eighth = 0x3B80;  // 1.0 and 2^-8

//: TENSOR, A WARPGROUP'S MMA: 4 warpgroups a CTA, each a trip STEPS m64n64k16 steps alternately into 2 accumulators, A
//: from registers (every element 1.0), B from shared memory (every element 2^-8), the trip one commit group waited for: each
//: step adds 16 x 2^-8 = 1/16 to every accumulator, exactly
template <int STEPS>
__global__ void __launch_bounds__(kThreads, 1) wgmma_rate(int iters, float* out, Span* s) {
  __shared__ alignas(128) uint16_t tile[kWgmmaB / 2];
  fill_bf16(tile, kWgmmaB / 2, kBf16Eighth);
  async_fence();
  const uint64_t b = warpline::held(wgmma_desc(shared_address(tile), 8, 16));
  const uint32_t one = warpline::held(static_cast<uint32_t>(kBf16One) * 0x10001u);
  const uint32_t a[4] = {one, one, one, one};
  float c[2][32] = {};
  span_begin(s);
#pragma unroll 1
  for (int it = 0; it < iters; ++it) {
    wgmma_fence();
#pragma unroll
    for (int m = 0; m < STEPS; ++m) wgmma_rs(c[m & 1], a, b);
    wgmma_commit_wait();
  }
#pragma unroll
  for (int k = 0; k < 2; ++k)
#pragma unroll
    for (int j = 0; j < 32; ++j) wgmma_hold(c[k][j]);
  span_end(s);
  float* o = out + (blockIdx.x * kThreads + threadIdx.x) * 64;
#pragma unroll
  for (int k = 0; k < 2; ++k)
#pragma unroll
    for (int j = 0; j < 32; ++j) o[k * 32 + j] = c[k][j];
}

//: WGMMA STEP: one warpgroup a CTA, a trip STEPS m64nNk16 steps into ONE accumulator in one commit group waited for, both
//: operands shared tiles of 1.0 (A 64 x 16 at 0, B 16 x N after it): each step adds 16 to every accumulator, exactly
template <int N, int STEPS>
__global__ void __launch_bounds__(kWarpgroup, 1) wgmma_chain(int iters, float* out, Span* s) {
  __shared__ alignas(128) uint16_t tile[(kWgmmaA + N / 8 * 256) / 2];
  fill_bf16(tile, (kWgmmaA + N / 8 * 256) / 2, kBf16One);
  async_fence();
  const uint32_t at = shared_address(tile);
  const uint64_t a = warpline::held(wgmma_desc(at, 8, 16)), b = warpline::held(wgmma_desc(at + kWgmmaA, 8, 16));
  float d[N / 2] = {};
  span_begin(s);
#pragma unroll 1
  for (int it = 0; it < iters; ++it) {
    wgmma_fence();
#pragma unroll
    for (int k = 0; k < STEPS; ++k) wgmma_ss<N>(d, a, b);
    wgmma_commit_wait();
  }
#pragma unroll
  for (int j = 0; j < N / 2; ++j) wgmma_hold(d[j]);
  span_end(s);
#pragma unroll
  for (int j = 0; j < N / 2; ++j) out[(blockIdx.x * kWarpgroup + threadIdx.x) * (N / 2) + j] = d[j];
}

//: THE GUARD: a primitive of sm_90a's run on a card of another compute capability refuses (its kernels there are empty)
inline void sm90a_only(const Device& d, std::string_view what) {
  if (d.prop.major == 9 && d.prop.minor == 0) return;
  std::fprintf(stderr, "%.*s is sm_90a's: the card is of compute capability %d.%d\n", static_cast<int>(what.size()),
               what.data(), d.prop.major, d.prop.minor);
  std::exit(2);
}

inline void wgmma_rate_run(Device& d, std::string_view fact, const Measure&) {
  sm90a_only(d, "the warpgroup MMA's rate");
  const int S = d.sms;
  std::optional<Row> row = sweep<2, 4, 8>([&](auto n) -> std::optional<Row> {
    constexpr int T = decltype(n)::value;
    constexpr int iters = kWgmmaAll / T;
    return measure(d, S, static_cast<double>(T) * iters * (kThreads / 32) * S,
                   {std::string(fact), ", \"shape\": \"m64n64k16\", \"dtype\": \"bf16.f32\", \"warpgroups\": 4, \"chain\": false",
                    "wgmma m64n64k16 bf16 into f32, A from registers, B from shared memory: 4 warpgroups a CTA, each " +
                        std::to_string(T) +
                        " steps a commit group into 2 accumulators (a warp instruction each of its 4 warps)",
                    ""},
                   [&] { wgmma_rate<T><<<S, kThreads>>>(iters, d.outf, d.spans); },
                   [&] {
                     std::vector<float> got(S * kThreads * 64);
                     CK(cudaMemcpy(got.data(), d.outf, got.size() * 4, cudaMemcpyDeviceToHost));
                     long long wrong = 0;
                     for (float v : got) wrong += v != iters * (T / 2) / 16.0f;
                     return counted(wrong, static_cast<long long>(got.size()), "accumulators");
                   });
  });
  if (row) d.rows.push_back(*row);
}

//: the warpgroup MMA's rate, m64n64k16 bf16 into f32, A from registers (a `tensor` row); sm_90a's
constexpr Measure wgmma_rate() { return {&wgmma_rate_run}; }

//: a step's own cycles: a group of 8 less a group of 4, over 4, each group's cycles the CTAs' mean over its iterations; the
//: row's rate a step's 4 warp instructions over them, its runs each measurement's, the best (the fewest cycles) taken
template <int N>
void wgmma_step_of(Device& d, std::string_view fact) {
  const int S = d.sms;
  constexpr int kChainIters = 4096;
  const auto group = [&](auto kernel) {
    kernel<<<S, kWarpgroup>>>(kChainIters, d.outf, d.spans);
    CK(cudaDeviceSynchronize());
    CK(cudaGetLastError());
    std::vector<Span> sp(S);
    CK(cudaMemcpy(sp.data(), d.spans, S * sizeof(Span), cudaMemcpyDeviceToHost));
    double cycles = 0;
    for (const Span& x : sp) cycles += static_cast<double>(x.c1 - x.c0) / kChainIters / S;
    std::vector<float> got(S * kWarpgroup * (N / 2));
    CK(cudaMemcpy(got.data(), d.outf, got.size() * 4, cudaMemcpyDeviceToHost));
    return std::make_pair(cycles, got);
  };
  Row c{std::string(fact),
        ", \"shape\": \"m64n" + std::to_string(N) + "k16\", \"dtype\": \"bf16.f32\", \"warpgroups\": 1, \"chain\": true",
        "one warpgroup an SM: groups of 8 and of 4 wgmma m64n" + std::to_string(N) +
            "k16 steps into one accumulator, a group's cycles less, over 4: 4 warp instructions over a step's cycles",
        ""};
  group(wgmma_chain<N, 4>), group(wgmma_chain<N, 8>);
  long long wrong = 0, checked = 0;
  for (int i = 0; i < kRepeats; ++i) {
    const auto [c4, got4] = group(wgmma_chain<N, 4>);
    const auto [c8, got8] = group(wgmma_chain<N, 8>);
    c.runs.push_back(4 / ((c8 - c4) / 4));
    for (float v : got4) wrong += v != 16.0f * 4 * kChainIters;
    for (float v : got8) wrong += v != 16.0f * 8 * kChainIters;
    checked += static_cast<long long>(got4.size() + got8.size());
  }
  c.rate = *std::max_element(c.runs.begin(), c.runs.end());
  c.sms = S;
  c.check = counted(wrong, checked, "accumulators");
  c.ok = c.check.rfind("exact", 0) == 0;
  if (!c.ok) std::fprintf(stderr, "%s%s: %s\n", c.stream.c_str(), c.extra.c_str(), c.check.c_str());
  d.rows.push_back(c);
}

inline void wgmma_step_run(Device& d, std::string_view fact, const Measure& m) {
  sm90a_only(d, "the warpgroup MMA's step");
  switch (m.a) {
    case 8: return wgmma_step_of<8>(d, fact);
    case 16: return wgmma_step_of<16>(d, fact);
    case 32: return wgmma_step_of<32>(d, fact);
    default: return wgmma_step_of<64>(d, fact);
  }
}

//: the warpgroup MMA's step, m64nNk16 bf16 into f32 (a `tensor` row of one warpgroup's chain), `n` one of 8, 16, 32, 64; sm_90a's
constexpr Measure wgmma_step(int n) {
  return n == 8 || n == 16 || n == 32 || n == 64 ? Measure{&wgmma_step_run, n}
                                                  : throw "wgmma_step: N is one of 8, 16, 32, 64";
}

}  // namespace probes
