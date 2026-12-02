// probes/common/wgmma.cuh -- THE WARPGROUP MMA, sm_90a's (docs/specs/floor/floor.md#the-probes). `wgmma_rate(N)`: m64nNk16 bf16 into
// f32, in each SITUATION (docs/specs/floor/floor.md#points-by-situation): the OPERAND SOURCE (A from a shared tile, or from
// registers: `a_registers`, B a shared tile either way), 1 to 4 warpgroups a CTA issuing at once, each its steps INDEPENDENT (alternately into 2 accumulators, a loop of commit groups of STEPS steps, each group's wait the one before it
// (`wgmma.wait_group 1`: the pipe is not drained each trip), STEPS swept: `chain` false) or a dependent CHAIN (into one accumulator, a group of 8 steps less a group of 4, over 4, the
// group's round trip apart: `chain` true); a `tensor` row each, its rate a step's 4 warp instructions a cycle an SM.
// GUARDED: the kernels' bodies compile on sm_90a alone (the image of another architecture is an empty kernel), and a
// primitive run on a card of another compute capability than 9.0 refuses.
#pragma once
#include <string_view>

#include "core.cuh"
#include "descriptor.cuh"

namespace probes {

//: a warpgroup MMA trip: STEPS m64nNk16 steps a warpgroup in one commit group (a warp instruction each of its 4 warps),
//: STEPS swept over 2, 4 and 8, a warpgroup's steps 2^18 in all; a warpgroup's threads; the tiles of A (64 x 16, its bytes)
//: and of B (16 x 64 at most), bf16, K-major, no swizzle (core matrices 128 bytes apart along K, 256 along M or N)
constexpr int kWgmmaAll = 1 << 18, kWgmmaA = 2048, kWgmmaB = 2048;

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

//: commit the warpgroup's MMAs as a group and wait until at most the one group before it is in flight: the next trip's steps
//: issue behind it, so the tensor pipe is never drained between trips (a wait for none drains it, ~60 cycles a trip, which a
//: warpgroup alone keeps in its rate: 4S / (32S + 64) for S steps an m64n64k16 group; docs/specs/floor/floor.md#the-probes)
__device__ __forceinline__ void wgmma_commit_pipelined() {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  asm volatile("wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 1;" ::: "memory");
#endif
}

//: wait until no MMA is in flight (the last group a pipelined loop left)
__device__ __forceinline__ void wgmma_wait_all() {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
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
__device__ __forceinline__ void wgmma_hold(int32_t& r) { asm volatile("" : "+r"(r) : : "memory"); }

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

//: m64nNk16, bf16 into f32, A from REGISTERS (4 words of bf16 pairs a thread: the warpgroup's A fragment), B a shared tile:
//: `d` += A B (the register-A form has no transpose-A immediate)
template <int N>
__device__ void wgmma_rs(float (&d)[N / 2], const uint32_t (&a)[4], uint64_t b);

template <>
__device__ __forceinline__ void wgmma_rs<8>(float (&d)[4], const uint32_t (&a)[4], uint64_t b) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  asm volatile("{ .reg .pred p; setp.ne.b32 p, %9, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0; }"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(1));
#endif
}

template <>
__device__ __forceinline__ void wgmma_rs<16>(float (&d)[8], const uint32_t (&a)[4], uint64_t b) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  asm volatile("{ .reg .pred p; setp.ne.b32 p, %13, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0; }"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(1));
#endif
}

template <>
__device__ __forceinline__ void wgmma_rs<32>(float (&d)[16], const uint32_t (&a)[4], uint64_t b) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  asm volatile("{ .reg .pred p; setp.ne.b32 p, %21, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0; }"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(1));
#endif
}

template <>
__device__ __forceinline__ void wgmma_rs<64>(float (&d)[32], const uint32_t (&a)[4], uint64_t b) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  asm volatile("{ .reg .pred p; setp.ne.b32 p, %37, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0; }"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(1));
#endif
}

template <>
__device__ __forceinline__ void wgmma_rs<24>(float (&d)[12], const uint32_t (&a)[4], uint64_t b) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  asm volatile("{ .reg .pred p; setp.ne.b32 p, %17, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0; }"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(1));
#endif
}

template <>
__device__ __forceinline__ void wgmma_rs<40>(float (&d)[20], const uint32_t (&a)[4], uint64_t b) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  asm volatile("{ .reg .pred p; setp.ne.b32 p, %25, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, p, 1, 1, 0; }"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(1));
#endif
}

template <>
__device__ __forceinline__ void wgmma_rs<48>(float (&d)[24], const uint32_t (&a)[4], uint64_t b) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  asm volatile("{ .reg .pred p; setp.ne.b32 p, %29, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0; }"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(1));
#endif
}

template <>
__device__ __forceinline__ void wgmma_rs<56>(float (&d)[28], const uint32_t (&a)[4], uint64_t b) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  asm volatile("{ .reg .pred p; setp.ne.b32 p, %33, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, p, 1, 1, 0; }"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(1));
#endif
}

//: m64n64k32, u8 operands into s32, both operands shared memory, K-major: `d` += A [64 x 32] B [32 x 64] (the integer form has
//: no transpose or negate immediates): a tile of bytes is the bf16 tile's 4096 bytes, its 32-byte K slice two core matrices
__device__ __forceinline__ void wgmma_u8(int32_t (&d)[32], uint64_t a, uint64_t b) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  asm volatile("{ .reg .pred p; setp.ne.b32 p, %34, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.s32.u8.u8 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p; }"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]), "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
               : "l"(a), "l"(b), "r"(1));
#endif
}

//: a shared tile's bf16 elements, every one `v`, written by the CTA's threads
__device__ __forceinline__ void fill_bf16(uint16_t* tile, int count, uint16_t v) {
  for (int i = threadIdx.x; i < count; i += blockDim.x) tile[i] = v;
}

constexpr uint16_t kBf16One = 0x3F80;  // 1.0

//: TENSOR, INDEPENDENT STEPS: each warpgroup of the CTA a trip of STEPS m64nNk16 steps alternately into 2 accumulators, one
//: commit group, the group before it waited for (`wgmma_commit_pipelined`, the last after the loop), both operands shared tiles of 1.0 (A 64 x 16 at 0, B 16 x N after it): each step adds 16 to
//: every accumulator, exactly
template <int N, int STEPS>
__global__ void __launch_bounds__(kThreads, 1) wgmma_rate(int iters, float* out, Span* s) {
  __shared__ alignas(128) uint16_t tile[(kWgmmaA + N / 8 * 256) / 2];
  fill_bf16(tile, (kWgmmaA + N / 8 * 256) / 2, kBf16One);
  async_fence();
  const uint32_t at = shared_address(tile);
  const uint64_t a = warpline::held(wgmma_desc(at, 8, 16)), b = warpline::held(wgmma_desc(at + kWgmmaA, 8, 16));
  float c[2][N / 2] = {};
  span_begin(s);
#pragma unroll 1
  for (int it = 0; it < iters; ++it) {
    wgmma_fence();
#pragma unroll
    for (int m = 0; m < STEPS; ++m) wgmma_ss<N>(c[m & 1], a, b);
    wgmma_commit_pipelined();
  }
  wgmma_wait_all();
#pragma unroll
  for (int k = 0; k < 2; ++k)
#pragma unroll
    for (int j = 0; j < N / 2; ++j) wgmma_hold(c[k][j]);
  span_end(s);
  float* o = out + (blockIdx.x * kThreads + threadIdx.x) * N;
#pragma unroll
  for (int k = 0; k < 2; ++k)
#pragma unroll
    for (int j = 0; j < N / 2; ++j) o[k * (N / 2) + j] = c[k][j];
}

//: TENSOR, A CHAIN: each warpgroup of the CTA a trip of STEPS m64nNk16 steps into ONE accumulator in one commit group waited
//: for, both operands shared tiles of 1.0 (A 64 x 16 at 0, B 16 x N after it): each step adds 16 to every accumulator, exactly
template <int N, int STEPS>
__global__ void __launch_bounds__(kThreads, 1) wgmma_chain(int iters, float* out, Span* s) {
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
  for (int j = 0; j < N / 2; ++j) out[(blockIdx.x * kThreads + threadIdx.x) * (N / 2) + j] = d[j];
}

//: A bf16 pair of 1.0s, a word of the A fragment (the register-A kernels' A operand: every element 1.0), the words of the 8
//: steps' fragments (4 each) read from global memory once before the loop: a constant the assembler copies into each
//: step's registers every trip, six instructions beside a step (the warp-level MMA's lesson, `instruction.cuh`)
constexpr uint32_t kBf16Ones = 0x3F803F80u;
constexpr int kAWords = 16 * 4;

//: the fragments' words on the device, once
inline const uint32_t* a_words_on_device() {
  static uint32_t* words = nullptr;
  if (!words) {
    std::vector<uint32_t> ones(kAWords, kBf16Ones);
    CK(cudaMalloc(&words, kAWords * 4));
    CK(cudaMemcpy(words, ones.data(), kAWords * 4, cudaMemcpyHostToDevice));
  }
  return words;
}

//: TENSOR, INDEPENDENT STEPS, A FROM REGISTERS: `wgmma_rate`'s trip with A the thread's registers (words of 1.0s, held) and B
//: the shared tile; each step adds 16 to every accumulator, exactly
template <int N, int STEPS>
__global__ void __launch_bounds__(kThreads, 1) wgmma_rate_ra(int iters, float* out, Span* s, const uint32_t* a_words) {
  __shared__ alignas(128) uint16_t tile[(N / 8 * 256) / 2];
  fill_bf16(tile, (N / 8 * 256) / 2, kBf16One);
  async_fence();
  const uint32_t at = shared_address(tile);
  const uint64_t b = warpline::held(wgmma_desc(at, 8, 16));
  uint32_t a[STEPS][4];  // each step its own fragment, read from global memory once, before the loop
#pragma unroll
  for (int m = 0; m < STEPS; ++m)
#pragma unroll
    for (int k = 0; k < 4; ++k) a[m][k] = a_words[m * 4 + k];
  float c[2][N / 2] = {};
  span_begin(s);
#pragma unroll 1
  for (int it = 0; it < iters; ++it) {
    wgmma_fence();
#pragma unroll
    for (int m = 0; m < STEPS; ++m) wgmma_rs<N>(c[m & 1], a[m], b);
    wgmma_commit_pipelined();
  }
  wgmma_wait_all();
#pragma unroll
  for (int k = 0; k < 2; ++k)
#pragma unroll
    for (int j = 0; j < N / 2; ++j) wgmma_hold(c[k][j]);
  span_end(s);
  float* o = out + (blockIdx.x * kThreads + threadIdx.x) * N;
#pragma unroll
  for (int k = 0; k < 2; ++k)
#pragma unroll
    for (int j = 0; j < N / 2; ++j) o[k * (N / 2) + j] = c[k][j];
}

//: TENSOR, A CHAIN, A FROM REGISTERS: `wgmma_chain`'s trip with A the thread's registers
template <int N, int STEPS>
__global__ void __launch_bounds__(kThreads, 1) wgmma_chain_ra(int iters, float* out, Span* s, const uint32_t* a_words) {
  __shared__ alignas(128) uint16_t tile[(N / 8 * 256) / 2];
  fill_bf16(tile, (N / 8 * 256) / 2, kBf16One);
  async_fence();
  const uint32_t at = shared_address(tile);
  const uint64_t b = warpline::held(wgmma_desc(at, 8, 16));
  uint32_t a[STEPS][4];  // each step its own fragment, read from global memory once, before the loop
#pragma unroll
  for (int m = 0; m < STEPS; ++m)
#pragma unroll
    for (int k = 0; k < 4; ++k) a[m][k] = a_words[m * 4 + k];
  float d[N / 2] = {};
  span_begin(s);
#pragma unroll 1
  for (int it = 0; it < iters; ++it) {
    wgmma_fence();
#pragma unroll
    for (int k = 0; k < STEPS; ++k) wgmma_rs<N>(d, a[k], b);
    wgmma_commit_wait();
  }
#pragma unroll
  for (int j = 0; j < N / 2; ++j) wgmma_hold(d[j]);
  span_end(s);
#pragma unroll
  for (int j = 0; j < N / 2; ++j) out[(blockIdx.x * kThreads + threadIdx.x) * (N / 2) + j] = d[j];
}

//: TENSOR, INDEPENDENT STEPS, THE INTEGER FORM: `wgmma_rate`'s trip of m64n64k32 u8 into s32 steps, both operands shared tiles of
//: bytes 1 (A 64 x 32 at 0, B 32 x 64 after it, the bf16 tiles' core-matrix layout: 32 bytes a row): each step adds 32 to
//: every accumulator, exactly
template <int STEPS>
__global__ void __launch_bounds__(kThreads, 1) wgmma_rate_u8(int iters, int* out, Span* s) {
  __shared__ alignas(128) uint16_t tile[(kWgmmaA + 64 / 8 * 256) / 2];
  fill_bf16(tile, (kWgmmaA + 64 / 8 * 256) / 2, 0x0101);
  async_fence();
  const uint32_t at = shared_address(tile);
  const uint64_t a = warpline::held(wgmma_desc(at, 8, 16)), b = warpline::held(wgmma_desc(at + kWgmmaA, 8, 16));
  int32_t c[2][32] = {};
  span_begin(s);
#pragma unroll 1
  for (int it = 0; it < iters; ++it) {
    wgmma_fence();
#pragma unroll
    for (int m = 0; m < STEPS; ++m) wgmma_u8(c[m & 1], a, b);
    wgmma_commit_pipelined();
  }
  wgmma_wait_all();
#pragma unroll
  for (int k = 0; k < 2; ++k)
#pragma unroll
    for (int j = 0; j < 32; ++j) wgmma_hold(c[k][j]);
  span_end(s);
  int* o = out + (blockIdx.x * kThreads + threadIdx.x) * 64;
#pragma unroll
  for (int k = 0; k < 2; ++k)
#pragma unroll
    for (int j = 0; j < 32; ++j) o[k * 32 + j] = c[k][j];
}

//: TENSOR, A CHAIN, THE INTEGER FORM: `wgmma_chain`'s trip of m64n64k32 u8 into s32 steps into ONE accumulator
template <int STEPS>
__global__ void __launch_bounds__(kThreads, 1) wgmma_chain_u8(int iters, int* out, Span* s) {
  __shared__ alignas(128) uint16_t tile[(kWgmmaA + 64 / 8 * 256) / 2];
  fill_bf16(tile, (kWgmmaA + 64 / 8 * 256) / 2, 0x0101);
  async_fence();
  const uint32_t at = shared_address(tile);
  const uint64_t a = warpline::held(wgmma_desc(at, 8, 16)), b = warpline::held(wgmma_desc(at + kWgmmaA, 8, 16));
  int32_t d[32] = {};
  span_begin(s);
#pragma unroll 1
  for (int it = 0; it < iters; ++it) {
    wgmma_fence();
#pragma unroll
    for (int k = 0; k < STEPS; ++k) wgmma_u8(d, a, b);
    wgmma_commit_wait();
  }
#pragma unroll
  for (int j = 0; j < 32; ++j) wgmma_hold(d[j]);
  span_end(s);
#pragma unroll
  for (int j = 0; j < 32; ++j) out[(blockIdx.x * kThreads + threadIdx.x) * 32 + j] = d[j];
}

//: THE GUARD: a primitive of sm_90a's run on a card of another compute capability refuses (its kernels there are empty)
inline void sm90a_only(const Device& d, std::string_view what) {
  if (d.prop.major == 9 && d.prop.minor == 0) return;
  std::fprintf(stderr, "%.*s is sm_90a's: the card is of compute capability %d.%d\n", static_cast<int>(what.size()),
               what.data(), d.prop.major, d.prop.minor);
  std::exit(2);
}

//: the situation's words as a row's key: `"shape": "m64nNk16", "dtype": "bf16.f32", "warpgroups": W, "chain": ...,
//: "a_registers": ...` (A from registers, else from a shared tile)
template <int N, bool U8 = false>
std::string wgmma_key(int W, bool chain, bool a_registers) {
  return ", \"shape\": \"m64n" + std::to_string(N) + (U8 ? "k32" : "k16") + "\", \"dtype\": \"" +
         (U8 ? "u8.s32" : "bf16.f32") + "\", \"warpgroups\": " +
         std::to_string(W) + ", \"chain\": " + (chain ? "true" : "false") + ", \"a_registers\": " +
         (a_registers ? "true" : "false");
}

//: the accumulators the CTAs' first `threads` threads wrote, `per` floats a thread, against `want`
template <class T = float>
std::string wgmma_check(const Device& d, int threads, int per, T want) {
  std::vector<T> got(static_cast<size_t>(d.sms) * kThreads * per);  // d.outf's 4-byte words, floats or ints
  CK(cudaMemcpy(got.data(), d.outf, got.size() * 4, cudaMemcpyDeviceToHost));
  long long wrong = 0, checked = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    if (static_cast<int>(i / per % kThreads) >= threads) continue;
    wrong += got[i] != want;
    ++checked;
  }
  return counted(wrong, checked, "accumulators");
}

//: INDEPENDENT STEPS at W warpgroups: STEPS swept, the row the count that did the most in time
template <int N, bool AREG, bool U8 = false>
std::optional<Row> wgmma_independent(Device& d, std::string_view fact, int W) {
  const int S = d.sms, threads = W * kWarpgroup;
  const auto each = [&](auto n) -> std::optional<Row> {
    constexpr int T = decltype(n)::value;
    constexpr int iters = kWgmmaAll / T;
    return measure(d, S, static_cast<double>(T) * iters * (threads / 32) * S,
                   {std::string(fact), wgmma_key<N, U8>(W, false, AREG),
                    "wgmma m64n" + std::to_string(N) + (U8 ? "k32 u8 into s32, " : "k16 bf16 into f32, ") +
                        (AREG ? "A from registers, B a shared tile: " : "both operands shared tiles: ") +
                        std::to_string(W) + " warpgroups a CTA, each " + std::to_string(T) +
                        " steps a commit group alternately into 2 accumulators (a warp instruction each of its 4 warps)",
                    ""},
                   [&] {
                     if constexpr (U8)
                       wgmma_rate_u8<T><<<S, threads>>>(iters, reinterpret_cast<int*>(d.outf), d.spans);
                     else if constexpr (AREG)
                       wgmma_rate_ra<N, T><<<S, threads>>>(iters, d.outf, d.spans, a_words_on_device());
                     else
                       wgmma_rate<N, T><<<S, threads>>>(iters, d.outf, d.spans);
                   },
                   [&] {
                     if constexpr (U8) return wgmma_check<int>(d, threads, N, 32 * iters * (T / 2));
                     else return wgmma_check(d, threads, N, 16.0f * iters * (T / 2));
                   });
  };
  //: A from registers at N up to 32: 16 steps too (a step's fragment is 4 registers: 64, beside the accumulators N, in the 128 a
  //: thread of 512 holds), where the 4 or 8 steps' rate is still rising (m64n24k16's, 8 over 4 by 4%)
  if constexpr (AREG && N <= 32) return sweep<2, 4, 8, 16>(each);
  else return sweep<2, 4, 8>(each);
}

//: a chain kernel's launch: the register-A form is given the fragments' words
template <bool AREG, bool U8, class Kernel>
void launch_chain(Kernel kernel, int S, int threads, int iters, Device& d) {
  if constexpr (U8)
    kernel<<<S, threads>>>(iters, reinterpret_cast<int*>(d.outf), d.spans);
  else if constexpr (AREG)
    kernel<<<S, threads>>>(iters, d.outf, d.spans, a_words_on_device());
  else
    kernel<<<S, threads>>>(iters, d.outf, d.spans);
}

//: the chain kernel of an operand source
template <int N, int T, bool AREG, bool U8>
constexpr auto chain_kernel() {
  if constexpr (U8)
    return wgmma_chain_u8<T>;
  else if constexpr (AREG)
    return wgmma_chain_ra<N, T>;
  else
    return wgmma_chain<N, T>;
}

//: the chain kernels' trips
constexpr int kChainIters = 4096;

//: a chain's accumulators after `steps` steps a trip, every trip: each step adds 16 (bf16, k16) or 32 (u8, k32), exactly
template <bool U8>
std::string wgmma_chain_check(const Device& d, int threads, int per, int steps) {
  if constexpr (U8) return wgmma_check<int>(d, threads, per, 32 * steps * kChainIters);
  else return wgmma_check(d, threads, per, 16.0f * steps * kChainIters);
}

//: A CHAIN at W warpgroups: a step's own cycles, a group of 8 less a group of 4, over 4, each group's cycles the CTAs' mean
//: over its iterations; the row's rate W warpgroups' 4 warp instructions over them, its runs each measurement's, the best
//: (the fewest cycles) taken, its clock the 8-step group's launch's
template <int N, bool AREG, bool U8 = false>
std::optional<Row> wgmma_chained(Device& d, std::string_view fact, int W) {
  const int S = d.sms, threads = W * kWarpgroup;
  const auto group = [&](auto kernel) {
    launch_chain<AREG, U8>(kernel, S, threads, kChainIters, d);
    CK(cudaDeviceSynchronize());
    CK(cudaGetLastError());
    std::vector<Span> sp(S);
    CK(cudaMemcpy(sp.data(), d.spans, S * sizeof(Span), cudaMemcpyDeviceToHost));
    double cycles = 0, clock = 0;
    for (const Span& x : sp) {
      cycles += static_cast<double>(x.c1 - x.c0) / kChainIters / S;
      clock += static_cast<double>(x.c1 - x.c0) / static_cast<double>(x.t1 - x.t0) / S;
    }
    return std::make_pair(cycles, clock);
  };
  Row c{std::string(fact), wgmma_key<N, U8>(W, true, AREG),
        std::to_string(W) + " warpgroups a CTA, each groups of 8 and of 4 wgmma m64n" + std::to_string(N) +
            (U8 ? "k32 u8 into s32 steps into one accumulator,"
                : AREG ? "k16 steps (A from registers) into one accumulator," : "k16 steps into one accumulator,") +
            " a group's cycles less, over 4: " + std::to_string(W) + " warpgroups' 4 warp instructions over a step's cycles",
        ""};
  group(chain_kernel<N, 4, AREG, U8>()), group(chain_kernel<N, 8, AREG, U8>());
  std::string check;
  NvmlClock& card = nvml_clock();
  card.start();
  for (int i = 0; i < kRepeats; ++i) {
    const auto c4 = group(chain_kernel<N, 4, AREG, U8>());
    check = wgmma_chain_check<U8>(d, threads, N / 2, 4);
    const auto c8 = group(chain_kernel<N, 8, AREG, U8>());
    if (check.rfind("exact", 0) == 0) check = wgmma_chain_check<U8>(d, threads, N / 2, 8);
    const double rate = 4.0 * W / ((c8.first - c4.first) / 4);
    c.runs.push_back(rate);
    if (rate > c.rate) c.rate = rate, c.clock = c8.second;
    if (check.rfind("exact", 0) != 0) break;
  }
  c.nvml_mhz = card.stop();
  c.sms = S;
  c.check = check;
  c.ok = c.check.rfind("exact", 0) == 0;
  if (!c.ok) std::fprintf(stderr, "%s%s: %s\n", c.stream.c_str(), c.extra.c_str(), c.check.c_str());
  return chained([&](auto) { return std::optional<Row>(c); });
}

//: each operand source's (A from a shared tile, A from registers) every situation
template <int N, bool BOTH = true>
void wgmma_rate_of(Device& d, std::string_view fact) {
  for (int W = 1; W <= 4; ++W) {
    if constexpr (BOTH) {
      if (std::optional<Row> r = wgmma_independent<N, false>(d, fact, W)) d.rows.push_back(*r);
      if (std::optional<Row> r = wgmma_chained<N, false>(d, fact, W)) d.rows.push_back(*r);
    }
    if (std::optional<Row> r = wgmma_independent<N, true>(d, fact, W)) d.rows.push_back(*r);
    if (std::optional<Row> r = wgmma_chained<N, true>(d, fact, W)) d.rows.push_back(*r);
  }
}

inline void wgmma_rate_run(Device& d, std::string_view fact, const Measure& m) {
  sm90a_only(d, "the warpgroup MMA's rate");
  switch (m.a) {
    case 8: return wgmma_rate_of<8>(d, fact);
    case 16: return wgmma_rate_of<16>(d, fact);
    case 32: return wgmma_rate_of<32>(d, fact);
    case 24: return wgmma_rate_of<24, false>(d, fact);
    case 40: return wgmma_rate_of<40, false>(d, fact);
    case 48: return wgmma_rate_of<48, false>(d, fact);
    case 56: return wgmma_rate_of<56, false>(d, fact);
    default: return wgmma_rate_of<64>(d, fact);
  }
}

//: the warpgroup MMA's rate, m64nNk16 bf16 into f32 (a `tensor` row a situation: A from shared or from registers, 1 to 4
//: warpgroups, independent or a chain), `n` one of 8, 16, 32, 64 (both operand sources) or 24, 40, 48, 56 (A from registers
//: alone: the value steps of a fold at those widths); sm_90a's
constexpr Measure wgmma_rate(int n) {
  return n == 8 || n == 16 || n == 24 || n == 32 || n == 40 || n == 48 || n == 56 || n == 64
             ? Measure{&wgmma_rate_run, n}
             : throw "wgmma_rate: N is one of 8, 16, 24, 32, 40, 48, 56, 64";
}

inline void wgmma_u8_rate_run(Device& d, std::string_view fact, const Measure&) {
  sm90a_only(d, "the warpgroup MMA's integer rate");
  for (int W = 1; W <= 4; ++W) {
    if (std::optional<Row> r = wgmma_independent<64, false, true>(d, fact, W)) d.rows.push_back(*r);
    if (std::optional<Row> r = wgmma_chained<64, false, true>(d, fact, W)) d.rows.push_back(*r);
  }
}

//: the warpgroup MMA's INTEGER rate, m64n64k32 u8 into s32, both operands shared tiles (`a_registers` false), 1 to 4 warpgroups,
//: independent or a chain: the `tensor` rows of shape m64n64k32, dtype u8.s32; sm_90a's
constexpr Measure wgmma_u8_rate() { return Measure{&wgmma_u8_rate_run, 0}; }

}  // namespace probes
