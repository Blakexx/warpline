// probes/rates.cu -- THE RATES TABLE a floor is priced at (docs/floor.md): each stream's work a cycle an SM on the card
// this runs on, and the COSTS of single operations a model prices with, measured, each with its own exact check, written as
// `warpline-rates/1`.
//
//   rates.bin rates.json COMMIT   # every row and cost; one whose check fails is not written and the program exits 1
//
// COMMIT is the probe's: the warpline commit this program was built from (a consumer's pin of warpline), written as the
// table's `source` with the card's name (`{"kind": "measured", "card": ..., "probe": COMMIT}`, docs/floor.md#the-rates).
//
// METHOD. A CTA an SM, 512 threads (16 warps). Each launch records, a CTA, the nanosecond timer and the SM's cycle counter
// at its start and end (after a barrier): the launch's SPAN is the last end less the first start on the timer, its CLOCK
// the CTAs' mean cycles over nanoseconds, and a row's RATE the launch's work over (SMs x span x clock). A row is the best of
// kRepeats launches after a warm-up (the rate the stream reached here; a kernel that reaches more refutes the row, as the
// floor examples' `mma` and `stream` do on the H100, docs/floor.md#the-fixtures), its other runs written beside it, with
// its launch's clock; the table's clock is the highest a row ran at (an SM stream's floor in nanoseconds is taken at it). A COST is in cycles of the SM's own counter, the least of kRepeats
// measurements after a warm-up (what the operation takes at least): a warpgroup MMA's step (`wgmma.step`, one warpgroup
// an SM, a group of 8 steps less a group of 4, over 4) and a load's cycles of the shared-memory port a 128 bytes
// (`shared.port`, 8 warps of ldmatrix beside 8 warps of the load against the ldmatrix warps alone), and an SM's cycles a 128
// bytes of fp32 reductions into global memory (`global.reduce`). Every launch's result is checked exactly against the host
// (a sum of every word a thread read, every word written, landed or reduced, every accumulator),
// and a row or a cost whose check fails is not written. The warpgroup MMA's row and costs and the two-wide reduction are
// sm_90a's: measured on a card of compute capability 9.0 alone.
//
// THE WORK A TRIP is a constant here (kGlobalTrip, kSharedTrip, kMmaTrip, kMixTrip, kFloatTrip, kWgmmaTrip, kPortTrip,
// kPortBatch, kReduceTrip), and the build holds each against the compiled loop: `probes/BUILD.bazel`'s `rates_sm_80_check`
// and `rates_sm_90a_check` bound the loops' class counts and instructions exactly (`rates.declarations.json`, and sm_90a's
// own `rates.sm_90a.declarations.json`), so the rate is the work the SASS does.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "warpline/sink.cuh"

namespace probes {

constexpr int kThreads = 512, kRepeats = 5;
//: a global trip: 8 independent 16-byte loads (or stores) a thread, 512 apart: 64 KB a CTA
constexpr int kGlobalTrip = 8;
//: a shared trip: 6 16-byte loads (or stores) a thread at fixed conflict-free addresses: the 48 KB a CTA holds
constexpr int kSharedTrip = 6;
//: a tensor trip: 4 independent m16n8k16 MMAs a warp
constexpr int kMmaTrip = 4;
//: an issue trip: 64 FFMA and 64 integer adds over 16 chains, and the loop's own 3 instructions (counter, compare, branch)
constexpr int kMixTrip = 131;
//: a float trip: 128 FFMA over 16 chains
constexpr int kFloatTrip = 128;
//: a warpgroup MMA trip: 4 m64n64k16 steps a warpgroup (a warp instruction each of its 4 warps); a warpgroup's threads; the
//: tiles of A (64 x 16) and of B (16 x 64), bf16, K-major, no swizzle (core matrices 128 bytes apart along K, 256 along M or N)
constexpr int kWgmmaTrip = 4, kWarpgroup = 128, kWgmmaA = 2048, kWgmmaB = 2048;
//: the port: each half's warps, an ldmatrix warp's trip (8 `ldmatrix.x4`) and its rows (8 positions of 512 bytes), a stream
//: warp's batch (8 loads of 512 bytes a warp) and its ring (two batches), the table it streams, and the shared layout
constexpr int kPortHalf = 8, kPortWarps = 16, kPortTrip = 8, kPortBatch = 8, kPortRow = 4096, kPortRing = 8192;
constexpr uint32_t kPortTable = 4u << 20;
constexpr int kPortRingsAt = kPortHalf * kPortRow, kPortDoneAt = kPortRingsAt + kPortHalf * kPortRing, kPortSmem = kPortDoneAt + 16;
//: a reduction trip: 8 warp reductions of a line (128 bytes of fp32, or 256 two-wide); a CTA's own lines; the shared lines
constexpr int kReduceTrip = 8;
constexpr uint32_t kReduceOwn = 64, kReduceSpread = 1024;

struct Span {
  unsigned long long t0, t1, c0, c1;
};

__device__ __forceinline__ unsigned long long timer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__device__ __forceinline__ void span_begin(Span* s) {
  __syncthreads();
  if (threadIdx.x == 0) {
    s[blockIdx.x].t0 = timer();
    s[blockIdx.x].c0 = clock64();
  }
  __syncthreads();
}

__device__ __forceinline__ void span_end(Span* s) {
  __syncthreads();
  if (threadIdx.x == 0) {
    s[blockIdx.x].c1 = clock64();
    s[blockIdx.x].t1 = timer();
  }
}

//: the table's 32-bit word at index `w`
__host__ __device__ constexpr uint32_t word_of(uint64_t w) { return static_cast<uint32_t>(w) * 2654435761u + 1u; }

__host__ __device__ inline uint32_t fold(uint64_t e) {
  return word_of(4 * e) + word_of(4 * e + 1) + word_of(4 * e + 2) + word_of(4 * e + 3);
}

__global__ void fill(uint4* table, uint64_t count) {
  for (uint64_t i = blockIdx.x * static_cast<uint64_t>(blockDim.x) + threadIdx.x; i < count;
       i += static_cast<uint64_t>(gridDim.x) * blockDim.x)
    table[i] = make_uint4(word_of(4 * i), word_of(4 * i + 1), word_of(4 * i + 2), word_of(4 * i + 3));
}

//: HBM READ: a CTA its own slice of `per` 16-byte units once, a trip 8 units a thread in flight
__global__ void __launch_bounds__(kThreads, 1) hbm_read(const uint4* src, uint64_t per, uint32_t* sums, Span* s) {
  span_begin(s);
  const uint4* base = src + blockIdx.x * per;
  uint32_t sum = 0;
#pragma unroll 1
  for (uint64_t i = threadIdx.x; i < per; i += kThreads * kGlobalTrip) {
    uint4 v[kGlobalTrip];
#pragma unroll
    for (int k = 0; k < kGlobalTrip; ++k) v[k] = base[i + k * kThreads];
#pragma unroll
    for (int k = 0; k < kGlobalTrip; ++k) sum += v[k].x + v[k].y + v[k].z + v[k].w;
  }
  span_end(s);
  warpline::sink(sums, sum);
}

//: HBM WRITE: a CTA its own slice, each unit the words of its index
__global__ void __launch_bounds__(kThreads, 1) hbm_write(uint4* dst, uint64_t per, Span* s) {
  span_begin(s);
  const uint64_t first = blockIdx.x * per;
#pragma unroll 1
  for (uint64_t i = threadIdx.x; i < per; i += kThreads * kGlobalTrip) {
#pragma unroll
    for (int k = 0; k < kGlobalTrip; ++k) {
      const uint64_t e = first + i + k * kThreads;
      dst[e] = make_uint4(word_of(4 * e), word_of(4 * e + 1), word_of(4 * e + 2), word_of(4 * e + 3));
    }
  }
  span_end(s);
}

//: HBM COPY: a CTA its own slice of `src` into the same slice of `dst`
__global__ void __launch_bounds__(kThreads, 1) hbm_copy(const uint4* src, uint4* dst, uint64_t per, Span* s) {
  span_begin(s);
  const uint64_t first = blockIdx.x * per;
#pragma unroll 1
  for (uint64_t i = threadIdx.x; i < per; i += kThreads * kGlobalTrip) {
    uint4 v[kGlobalTrip];
#pragma unroll
    for (int k = 0; k < kGlobalTrip; ++k) v[k] = src[first + i + k * kThreads];
#pragma unroll
    for (int k = 0; k < kGlobalTrip; ++k) dst[first + i + k * kThreads] = v[k];
  }
  span_end(s);
}

//: L2 PAST L1 (`ld.global.cg`): a CTA reads a footprint of `slice` units (a power of two), `reps` times. OWN: its own
//: slice of the table (base `blockIdx.x * slice`); SHARED: every CTA the table's first `slice` units, from its own offset
__global__ void __launch_bounds__(kThreads, 1) l2_read(const uint4* src, uint64_t slice, int own, int reps, uint32_t* sums,
                                                       Span* s) {
  span_begin(s);
  const uint4* base = src + (own ? blockIdx.x * slice : 0);
  const uint64_t mask = slice - 1, rot = own ? 0 : (blockIdx.x * 4096ull) & mask;
  uint32_t sum = 0;
#pragma unroll 1
  for (int r = 0; r < reps; ++r) {
#pragma unroll 1
    for (uint64_t i = threadIdx.x; i < slice; i += kThreads * kGlobalTrip) {
      uint4 v[kGlobalTrip];
#pragma unroll
      for (int k = 0; k < kGlobalTrip; ++k) v[k] = __ldcg(base + ((rot + i + k * kThreads) & mask));
#pragma unroll
      for (int k = 0; k < kGlobalTrip; ++k) sum += v[k].x + v[k].y + v[k].z + v[k].w;
    }
  }
  span_end(s);
  warpline::sink(sums, sum);
}

__device__ __forceinline__ uint32_t shared_address(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

//: SHARED READ: 48 KB a CTA, each thread 6 16-byte loads a trip at fixed addresses (a warp's 512 bytes contiguous: 4
//: wavefronts, no conflict), `ld.volatile` so none is hoisted out of the loop (the assembler hoists a plain one)
__global__ void __launch_bounds__(kThreads, 1) shared_read(int iters, uint32_t* sums, Span* s) {
  __shared__ uint4 tile[kSharedTrip * kThreads];
#pragma unroll
  for (int k = 0; k < kSharedTrip; ++k) {
    const int i = k * kThreads + threadIdx.x;
    tile[i] = make_uint4(word_of(4 * i), word_of(4 * i + 1), word_of(4 * i + 2), word_of(4 * i + 3));
  }
  span_begin(s);
  uint32_t at[kSharedTrip];
#pragma unroll
  for (int k = 0; k < kSharedTrip; ++k) at[k] = shared_address(&tile[k * kThreads + threadIdx.x]);
  uint32_t sum = 0;
#pragma unroll 1
  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int k = 0; k < kSharedTrip; ++k) {
      uint32_t x, y, z, w;
      asm volatile("ld.volatile.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(x), "=r"(y), "=r"(z), "=r"(w) : "r"(at[k]));
      sum += x + y + z + w;
    }
  }
  span_end(s);
  warpline::sink(sums, sum);
}

//: SHARED WRITE: the same addresses, each trip's words formed from the trip; the last trip's are copied out for the check
__global__ void __launch_bounds__(kThreads, 1) shared_write(int iters, uint4* out, Span* s) {
  __shared__ uint4 tile[kSharedTrip * kThreads];
  span_begin(s);
  uint32_t at[kSharedTrip];
#pragma unroll
  for (int k = 0; k < kSharedTrip; ++k) at[k] = shared_address(&tile[k * kThreads + threadIdx.x]);
#pragma unroll 1
  for (int it = 0; it < iters; ++it) {
    const uint32_t v = it * 7u + threadIdx.x;
#pragma unroll
    for (int k = 0; k < kSharedTrip; ++k)
      asm volatile("st.volatile.shared.v4.u32 [%0], {%1, %2, %3, %4};" ::"r"(at[k]), "r"(v), "r"(v + 1), "r"(v + 2), "r"(v + k)
                   : "memory");
  }
  span_end(s);
  __syncthreads();
#pragma unroll
  for (int k = 0; k < kSharedTrip; ++k)
    out[blockIdx.x * kSharedTrip * kThreads + k * kThreads + threadIdx.x] = tile[k * kThreads + threadIdx.x];
}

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


// ---------------------------------------------------------------------------------------------- the warpgroup MMA (sm_90a)
// A WARPGROUP MMA (wgmma) is sm_90a's: its probes' bodies compile on that architecture alone (the image of another is an
// empty kernel), and the program runs them on a card of compute capability 9.0 alone: elsewhere they are no row and no cost.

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

//: TENSOR, A WARPGROUP'S MMA: 4 warpgroups a CTA, each a trip kWgmmaTrip m64n64k16 steps alternately into 2 accumulators,
//: A from registers (every element 1.0), B from shared memory (every element 2^-8), the trip one commit group waited for:
//: each step adds 16 x 2^-8 = 1/16 to every accumulator, exactly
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
    for (int m = 0; m < kWgmmaTrip; ++m) wgmma_rs(c[m & 1], a, b);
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

// ---------------------------------------------------------------------------------------------- the shared-memory port
//: THE PORT: warps 0-7 `ldmatrix.x4` over their own conflict-free rows; with `stream`, 8-15 load in form OP (`ld.global.cg`,
//: `cp.async.cg`, `cp.async.ca`) from a table the L2 holds until the ldmatrix warps are done; each warp's clocks out
template <int OP>
__global__ void __launch_bounds__(kThreads, 1) port(int iters, int stream, const uint4* table, uint32_t* sums, int* batches,
                                                    uint4* landed, long long* clocks) {
  extern __shared__ __align__(128) uint8_t port_smem[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  uint32_t* rows = reinterpret_cast<uint32_t*>(port_smem);
  for (int i = threadIdx.x; i < kPortHalf * kPortRow / 4; i += kThreads) rows[i] = word_of(i);
  volatile int* done = reinterpret_cast<volatile int*>(port_smem + kPortDoneAt);
  if (threadIdx.x == 0) *done = 0;
  __syncthreads();
  uint32_t sum = 0;
  const long long c0 = clock64();
  if (warp < kPortHalf) {
    const uint32_t row = shared_address(port_smem + kPortRow * warp) + 16u * lane;
#pragma unroll 1
    for (int it = 0; it < iters; ++it) {
#pragma unroll
      for (int u = 0; u < kPortTrip; ++u) {
        uint32_t r0, r1, r2, r3;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                     : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                     : "r"(row + 512u * ((it + u) & 7)));
        sum += r0 + r1 + r2 + r3;
      }
    }
    if (lane == 0) atomicAdd(const_cast<int*>(done), 1);
  } else if (stream) {
    const uint32_t g = warp - kPortHalf, ring = shared_address(port_smem + kPortRingsAt + g * kPortRing) + 16u * lane;
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(table) + 16u * lane;
    uint32_t at = ((blockIdx.x * kPortHalf + g) * 64u * 512u) & (kPortTable - 1);
    int n = 0;
#pragma unroll 1
    while (*done < kPortHalf) {
#pragma unroll
      for (int u = 0; u < kPortBatch; ++u) {
        const uint8_t* src = bytes + ((at + 512u * u) & (kPortTable - 1));
        const uint32_t dst = ring + 4096u * (n & 1) + 512u * u;
        if constexpr (OP == 0) {
          uint32_t x, y, z, w;
          asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(x), "=r"(y), "=r"(z), "=r"(w) : "l"(src));
          sum += x + y + z + w;
        } else if constexpr (OP == 1) {
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
        } else {
          asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
        }
      }
      if constexpr (OP != 0) asm volatile("cp.async.commit_group;\ncp.async.wait_group 1;" ::: "memory");
      at = (at + 512u * kPortBatch) & (kPortTable - 1);
      ++n;
    }
    if constexpr (OP != 0) {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
      uint4* mine = landed + (blockIdx.x * kPortHalf + g) * (kPortRing / 16) + lane;
      const uint8_t* own = port_smem + kPortRingsAt + g * kPortRing + 16 * lane;
#pragma unroll
      for (int k = 0; k < kPortRing / 512; ++k) mine[32 * k] = *reinterpret_cast<const uint4*>(own + 512 * k);
    }
    if (lane == 0) batches[blockIdx.x * kPortHalf + g] = n;
  }
  const long long c1 = clock64();
  if (lane == 0) {
    clocks[2 * (blockIdx.x * kPortWarps + warp)] = c0;
    clocks[2 * (blockIdx.x * kPortWarps + warp) + 1] = c1;
  }
  warpline::sink(sums, sum);
}

// ---------------------------------------------------------------------------------------------- global reductions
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

//: the line a reduction lands on: OWN, a line of the CTA's own kReduceOwn; else one of the kReduceSpread lines every CTA shares
__host__ __device__ inline uint32_t reduce_at(int own, uint32_t cta, uint32_t warp, uint32_t it, uint32_t k) {
  if (own) return cta * kReduceOwn + (warp * kReduceTrip + k + 7u * it) % kReduceOwn;
  return ((cta * 16u + warp) * 2654435761u + (it * kReduceTrip + k) * 40503u) % kReduceSpread;
}

//: GLOBAL REDUCTION: every warp kReduceTrip reductions of a line a trip, at the lines `reduce_at` names
template <int V2>
__global__ void __launch_bounds__(kThreads, 1) reduce(int iters, int own, float* lines, Span* s) {
  const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31, width = V2 ? 64 : 32;
  span_begin(s);
#pragma unroll 1
  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int k = 0; k < kReduceTrip; ++k) reduce_line<V2>(lines + width * reduce_at(own, blockIdx.x, warp, it, k), lane);
  }
  span_end(s);
}

}  // namespace probes

namespace {

using namespace probes;

#define CK(x)                                                                                 \
  do {                                                                                        \
    cudaError_t e = (x);                                                                      \
    if (e != cudaSuccess) {                                                                   \
      std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e));                            \
      std::exit(2);                                                                           \
    }                                                                                         \
  } while (0)

struct Row {
  std::string stream, extra, probe, check;
  int sms = 0;
  double rate = 0, clock = 0;
  std::vector<double> runs;
  bool ok = false;
};

//: a cost: one operation's cycles, the least of kRepeats measurements (what the operation takes at least), every one's
//: beside it, its check
struct Cost {
  std::string name, extra, probe, check;
  double cycles = 0;
  std::vector<double> runs;
  bool ok = false;
};

struct Device {
  int sms = 0;
  std::string name;
  Span* spans = nullptr;
};

//: a launch's rate: `work` over (CTAs x span x clock), and its clock, from the spans of `ctas` CTAs
std::pair<double, double> rate_of(const Device& d, int ctas, double work) {
  std::vector<Span> s(ctas);
  CK(cudaMemcpy(s.data(), d.spans, ctas * sizeof(Span), cudaMemcpyDeviceToHost));
  unsigned long long t0 = ~0ull, t1 = 0;
  double clock = 0;
  for (const Span& x : s) {
    t0 = std::min(t0, x.t0);
    t1 = std::max(t1, x.t1);
    clock += static_cast<double>(x.c1 - x.c0) / static_cast<double>(x.t1 - x.t0) / ctas;
  }
  return {work / (ctas * static_cast<double>(t1 - t0) * clock), clock};
}

//: kRepeats launches after a warm-up: the best rate, every run's, the clock of the best; `check()` after the last
template <class Launch, class Check>
Row measure(const Device& d, int ctas, double work, Row row, Launch launch, Check check) {
  launch();
  CK(cudaDeviceSynchronize());
  for (int i = 0; i < kRepeats; ++i) {
    launch();
    CK(cudaDeviceSynchronize());
    CK(cudaGetLastError());
    auto [rate, clock] = rate_of(d, ctas, work);
    row.runs.push_back(rate);
    if (rate > row.rate) {
      row.rate = rate;
      row.clock = clock;
    }
  }
  row.sms = ctas;
  row.check = check();
  row.ok = row.check.rfind("exact", 0) == 0;
  if (!row.ok) std::fprintf(stderr, "%s: %s\n", row.stream.c_str(), row.check.c_str());
  return row;
}

std::string counted(long long wrong, long long checked, const char* what) {
  return wrong ? std::to_string(wrong) + " of " + std::to_string(checked) + " " + what + " differ"
               : "exact: " + std::to_string(checked) + " " + what;
}

std::string json_text(const std::string& s) {
  std::string out = "\"";
  for (char c : s) out += (c == '"' || c == '\\') ? std::string("\\") + c : std::string(1, c);
  return out + "\"";
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3 || !argv[2][0]) {
    std::fprintf(stderr, "usage: rates OUT.json COMMIT (the warpline commit this probe was built from)\n");
    return 2;
  }
  const char* path = argv[1];
  const std::string commit = argv[2];
  Device d;
  CK(cudaDeviceGetAttribute(&d.sms, cudaDevAttrMultiProcessorCount, 0));
  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, 0));
  d.name = prop.name;
  const int S = d.sms;
  CK(cudaMalloc(&d.spans, S * sizeof(Span)));
  //: the tables: 1 GiB each (2^26 units of 16 bytes)
  constexpr uint64_t kUnits = 1ull << 26;
  uint4 *src = nullptr, *dst = nullptr;
  uint32_t* sums = nullptr;
  float* outf = nullptr;
  uint32_t* outi = nullptr;
  CK(cudaMalloc(&src, kUnits * 16));
  CK(cudaMalloc(&dst, kUnits * 16));
  CK(cudaMalloc(&sums, S * kThreads * 4));
  CK(cudaMalloc(&outf, S * kThreads * 64 * 4));
  CK(cudaMalloc(&outi, S * kThreads * 8 * 4));
  probes::fill<<<S * 4, 256>>>(src, kUnits);
  CK(cudaDeviceSynchronize());
  std::vector<Row> rows;
  const uint64_t trip = kThreads * kGlobalTrip;

  //: each thread's sum of the words it read: `reps` x the words of the units `base + i`, i = tid mod 512, i < `slice`
  const auto sums_check = [&](uint64_t slice, int own, int reps, int ctas) {
    std::vector<uint32_t> got(ctas * kThreads);
    CK(cudaMemcpy(got.data(), sums, got.size() * 4, cudaMemcpyDeviceToHost));
    long long wrong = 0;
    std::vector<uint32_t> shared(kThreads, 0);
    if (!own)
      for (uint64_t i = 0; i < slice; ++i) shared[i % kThreads] += fold(i);
    for (int b = 0; b < ctas; ++b)
      for (int t = 0; t < kThreads; ++t) {
        uint32_t want = shared[t];
        if (own) {
          want = 0;
          for (uint64_t i = t; i < slice; i += kThreads) want += fold(b * slice + i);
        }
        wrong += got[b * kThreads + t] != want * static_cast<uint32_t>(reps);
      }
    return counted(wrong, static_cast<long long>(ctas) * kThreads, "threads' sums of the words read");
  };
  //: a table's units against their index's words (a write) or the source's, which are the same (a copy)
  const auto table_check = [&](uint64_t units) {
    std::vector<uint4> got(units);
    CK(cudaMemcpy(got.data(), dst, units * 16, cudaMemcpyDeviceToHost));
    long long wrong = 0;
    for (uint64_t e = 0; e < units; ++e)
      wrong += got[e].x != word_of(4 * e) || got[e].y != word_of(4 * e + 1) || got[e].z != word_of(4 * e + 2) ||
               got[e].w != word_of(4 * e + 3);
    return counted(wrong, static_cast<long long>(units), "units written");
  };

  //: HBM: a CTA its own slice of the 1 GiB table, a whole number of trips
  const uint64_t per = kUnits / S / trip * trip;
  rows.push_back(measure(d, S, per * S * 16.0,
                         {"hbm.read", "", "a CTA its own slice of a 1 GiB table once, 16-byte loads, 8 a thread in flight", ""},
                         [&] { hbm_read<<<S, kThreads>>>(src, per, sums, d.spans); },
                         [&] { return sums_check(per, 1, 1, S); }));
  CK(cudaMemset(dst, 0, kUnits * 16));
  rows.push_back(measure(d, S, per * S * 16.0,
                         {"hbm.write", "", "a CTA its own slice of a 1 GiB table once, 16-byte stores", ""},
                         [&] { hbm_write<<<S, kThreads>>>(dst, per, d.spans); }, [&] { return table_check(per * S); }));
  const uint64_t half = kUnits / 2 / S / trip * trip;
  CK(cudaMemset(dst, 0, kUnits * 16));
  rows.push_back(measure(d, S, half * S * 32.0,
                         {"hbm", "", "a copy: a CTA its own slice of 512 MB into 512 MB (the bytes read and written)", ""},
                         [&] { hbm_copy<<<S, kThreads>>>(src, dst, half, d.spans); }, [&] { return table_check(half * S); }));
  //: L2 OWN: a CTA its own slice, 8 MB a CTA in all: 128 KB, or the largest power of two whose slices, every SM's, fit
  //: the device's L2 (64 KB at least, a trip)
  int l2 = 0;
  CK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, 0));
  uint64_t own = 131072;
  while (own > 65536 && own * S > static_cast<uint64_t>(l2)) own /= 2;
  const int own_reps = static_cast<int>((8ull << 20) / own);
  rows.push_back(measure(d, S, static_cast<double>(own) * own_reps * S,
                         {"l2.own", "",
                          "past L1 (ld.global.cg): a CTA its own " + std::to_string(own / 1024) + " KB slice " +
                              std::to_string(own_reps) + " times (every SM's slice in an L2 of " + std::to_string(l2 >> 20) +
                              " MB)",
                          ""},
                         [&] { l2_read<<<S, kThreads>>>(src, own / 16, 1, own_reps, sums, d.spans); },
                         [&] { return sums_check(own / 16, 1, own_reps, S); }));
  //: L2 SHARED: every CTA one table of the footprint, from its own offset, 8 MB a CTA in all; a footprint the device's L2
  //: does not hold is no L2 row
  for (uint64_t footprint : {131072ull, 1048576ull, 4194304ull, 16777216ull}) {
    if (footprint > static_cast<uint64_t>(l2)) continue;
    const uint64_t slice = footprint / 16;
    const int reps = static_cast<int>(std::max<uint64_t>(1, (8ull << 20) / footprint));
    Row row{"l2.shared", ", \"footprint\": " + std::to_string(footprint),
            "past L1 (ld.global.cg): every CTA one " + std::to_string(footprint) + "-byte table " + std::to_string(reps) +
                " times from its own offset",
            ""};
    rows.push_back(measure(d, S, static_cast<double>(footprint) * reps * S, row,
                           [&] { l2_read<<<S, kThreads>>>(src, slice, 0, reps, sums, d.spans); },
                           [&] { return sums_check(slice, 0, reps, S); }));
  }
  //: SHARED: 48 KB a CTA, 6 16-byte accesses a thread a trip
  constexpr int kSharedIters = 1 << 14;
  rows.push_back(measure(d, S, 16.0 * kSharedTrip * kThreads * kSharedIters * S,
                         {"shared.read", "", "16-byte loads, a warp's 512 bytes contiguous (4 wavefronts, no conflict), 48 KB a CTA",
                          ""},
                         [&] { shared_read<<<S, kThreads>>>(kSharedIters, sums, d.spans); },
                         [&] {
                           std::vector<uint32_t> got(S * kThreads);
                           CK(cudaMemcpy(got.data(), sums, got.size() * 4, cudaMemcpyDeviceToHost));
                           long long wrong = 0;
                           for (int b = 0; b < S; ++b)
                             for (int t = 0; t < kThreads; ++t) {
                               uint32_t want = 0;
                               for (int k = 0; k < kSharedTrip; ++k) want += fold(k * kThreads + t);
                               wrong += got[b * kThreads + t] != want * static_cast<uint32_t>(kSharedIters);
                             }
                           return counted(wrong, static_cast<long long>(S) * kThreads, "threads' sums of the words read");
                         }));
  rows.push_back(measure(d, S, 16.0 * kSharedTrip * kThreads * kSharedIters * S,
                         {"shared.write", "", "16-byte stores at the same addresses", ""},
                         [&] { shared_write<<<S, kThreads>>>(kSharedIters, dst, d.spans); },
                         [&] {
                           std::vector<uint4> got(S * kSharedTrip * kThreads);
                           CK(cudaMemcpy(got.data(), dst, got.size() * 16, cudaMemcpyDeviceToHost));
                           long long wrong = 0;
                           for (int b = 0; b < S; ++b)
                             for (int k = 0; k < kSharedTrip; ++k)
                               for (int t = 0; t < kThreads; ++t) {
                                 const uint32_t v = (kSharedIters - 1) * 7u + t;
                                 const uint4 g = got[(b * kSharedTrip + k) * kThreads + t];
                                 wrong += g.x != v || g.y != v + 1 || g.z != v + 2 || g.w != v + k;
                               }
                           return counted(wrong, static_cast<long long>(S) * kSharedTrip * kThreads, "units written");
                         }));
  //: TENSOR: m16n8k16, f16 in, f32 accumulated
  constexpr int kMmaIters = 1 << 18;
  rows.push_back(measure(d, S, static_cast<double>(kMmaTrip) * kMmaIters * (kThreads / 32) * S,
                         {"tensor", ", \"shape\": \"m16n8k16\", \"dtype\": \"f16.f32\"",
                          "mma.sync m16n8k16 f16 into f32: 4 independent accumulators a warp, 16 warps a CTA", ""},
                         [&] { mma_loop<<<S, kThreads>>>(kMmaIters, outf, d.spans); },
                         [&] {
                           std::vector<float> got(S * kThreads * kMmaTrip * 4);
                           CK(cudaMemcpy(got.data(), outf, got.size() * 4, cudaMemcpyDeviceToHost));
                           long long wrong = 0;
                           for (float v : got) wrong += v != kMmaIters / 16.0f;
                           return counted(wrong, static_cast<long long>(got.size()), "accumulators");
                         }));
  //: ISSUE: the mix (every class the loop holds), and the float pipe alone
  constexpr int kIssueIters = 1 << 17;
  rows.push_back(measure(d, S, static_cast<double>(kMixTrip) * kIssueIters * (kThreads / 32) * S,
                         {"issue", "", "8 FFMA and 8 integer-add chains interleaved, 131 warp instructions a trip (the loop's 3 counted)",
                          ""},
                         [&] { issue_mix<<<S, kThreads>>>(kIssueIters, outf, outi, d.spans); },
                         [&] {
                           //: the float chains of the timed launch, and the integer chains of a short one (64 trips) against
                           //: the host's own steps
                           std::vector<float> f(S * kThreads * 8);
                           CK(cudaMemcpy(f.data(), outf, f.size() * 4, cudaMemcpyDeviceToHost));
                           constexpr int kShort = 64;
                           issue_mix<<<S, kThreads>>>(kShort, outf, outi, d.spans);
                           CK(cudaDeviceSynchronize());
                           std::vector<uint32_t> i(S * kThreads * 8);
                           CK(cudaMemcpy(i.data(), outi, i.size() * 4, cudaMemcpyDeviceToHost));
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
  rows.push_back(measure(d, S, static_cast<double>(kFloatTrip) * kIssueIters * (kThreads / 32) * S,
                         {"issue.float", "", "16 FFMA chains, 128 FFMA a trip", ""},
                         [&] { issue_float<<<S, kThreads>>>(kIssueIters, outf, d.spans); },
                         [&] {
                           std::vector<float> f(S * kThreads * 16);
                           CK(cudaMemcpy(f.data(), outf, f.size() * 4, cudaMemcpyDeviceToHost));
                           long long wrong = 0;
                           for (size_t n = 0; n < f.size(); ++n) wrong += f[n] != static_cast<float>(n % 16) + 8.0f * kIssueIters;
                           return counted(wrong, static_cast<long long>(f.size()), "chains");
                         }));

  //: TENSOR, A WARPGROUP'S MMA, and WGMMA STEPS: sm_90a's, on a card of compute capability 9.0 alone
  const bool hopper = prop.major == 9 && prop.minor == 0;
  std::vector<Cost> costs;
  const auto finish = [](Cost c, std::string check) {
    c.check = std::move(check);
    c.ok = c.check.rfind("exact", 0) == 0;
    if (!c.ok) std::fprintf(stderr, "%s%s: %s\n", c.name.c_str(), c.extra.c_str(), c.check.c_str());
    return c;
  };
  if (hopper) {
    constexpr int kWgmmaIters = 1 << 16;
    rows.push_back(measure(d, S, static_cast<double>(kWgmmaTrip) * kWgmmaIters * (kThreads / 32) * S,
                           {"tensor", ", \"shape\": \"m64n64k16\", \"dtype\": \"bf16.f32\"",
                            "wgmma m64n64k16 bf16 into f32, A from registers, B from shared memory: 4 warpgroups a CTA, 4 a "
                            "trip each into 2 accumulators (a warp instruction each of its 4 warps)",
                            ""},
                           [&] { wgmma_rate<<<S, kThreads>>>(kWgmmaIters, outf, d.spans); },
                           [&] {
                             std::vector<float> got(S * kThreads * 64);
                             CK(cudaMemcpy(got.data(), outf, got.size() * 4, cudaMemcpyDeviceToHost));
                             long long wrong = 0;
                             for (float v : got) wrong += v != kWgmmaIters * (kWgmmaTrip / 2) / 16.0f;
                             return counted(wrong, static_cast<long long>(got.size()), "accumulators");
                           }));
    //: a step's own cycles: a group of 8 less a group of 4, over 4, each group's cycles the CTAs' mean over its iterations
    constexpr int kChainIters = 4096;
    const auto group = [&](auto kernel, int width) {
      kernel<<<S, kWarpgroup>>>(kChainIters, outf, d.spans);
      CK(cudaDeviceSynchronize());
      CK(cudaGetLastError());
      std::vector<Span> sp(S);
      CK(cudaMemcpy(sp.data(), d.spans, S * sizeof(Span), cudaMemcpyDeviceToHost));
      double cycles = 0;
      for (const Span& x : sp) cycles += static_cast<double>(x.c1 - x.c0) / kChainIters / S;
      std::vector<float> got(S * kWarpgroup * (width / 2));
      CK(cudaMemcpy(got.data(), outf, got.size() * 4, cudaMemcpyDeviceToHost));
      return std::make_pair(cycles, got);
    };
    const auto step = [&](auto four, auto eight, int width) {
      Cost c{"wgmma.step",
             ", \"shape\": \"m64n" + std::to_string(width) + "k16\", \"dtype\": \"bf16.f32\"",
             "one warpgroup an SM: groups of 8 and of 4 wgmma m64n" + std::to_string(width) +
                 "k16 steps into one accumulator, a group's cycles less, over 4",
             ""};
      group(four, width), group(eight, width);
      long long wrong = 0, checked = 0;
      for (int i = 0; i < kRepeats; ++i) {
        const auto [c4, got4] = group(four, width);
        const auto [c8, got8] = group(eight, width);
        c.runs.push_back((c8 - c4) / 4);
        for (float v : got4) wrong += v != 16.0f * 4 * kChainIters;
        for (float v : got8) wrong += v != 16.0f * 8 * kChainIters;
        checked += static_cast<long long>(got4.size() + got8.size());
      }
      c.cycles = *std::min_element(c.runs.begin(), c.runs.end());
      return finish(c, counted(wrong, checked, "accumulators"));
    };
    costs.push_back(step(wgmma_chain<8, 4>, wgmma_chain<8, 8>, 8));
    costs.push_back(step(wgmma_chain<16, 4>, wgmma_chain<16, 8>, 16));
    costs.push_back(step(wgmma_chain<32, 4>, wgmma_chain<32, 8>, 32));
    costs.push_back(step(wgmma_chain<64, 4>, wgmma_chain<64, 8>, 64));
  }
  //: THE SHARED-MEMORY PORT: a load's cycles of the port a 128 bytes, where the L2 holds the table and a CTA holds the
  //: port's shared memory
  if (kPortTable <= static_cast<uint64_t>(l2) && prop.sharedMemPerBlockOptin >= static_cast<size_t>(kPortSmem)) {
    constexpr int kPortIters = 2000;
    int* batches = nullptr;
    uint4* landed = nullptr;
    long long* clocks = nullptr;
    CK(cudaMalloc(&batches, S * kPortHalf * sizeof(int)));
    CK(cudaMalloc(&landed, static_cast<size_t>(S) * kPortHalf * kPortRing));
    CK(cudaMalloc(&clocks, S * kPortWarps * 2 * sizeof(long long)));
    for (auto k : {port<0>, port<1>, port<2>})
      CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, kPortSmem));
    //: an ldmatrix lane's sum of one iteration (each of its warp's 8 row positions once: warp `w`'s rows are the CTA's words
    //: from 1024 w), and a stream lane's sum of a batch at each of the table's positions (`at`, 4096 bytes apart)
    std::vector<uint32_t> ld_trip(kPortHalf * 32, 0);
    for (int w = 0; w < kPortHalf; ++w)
      for (int lane = 0; lane < 32; ++lane)
        for (int pos = 0; pos < 8; ++pos)
          for (int j = 0; j < 4; ++j)
            ld_trip[w * 32 + lane] += word_of(1024 * w + 128 * pos + 4 * (8 * j + lane / 4) + lane % 4);
    constexpr int kPositions = kPortTable / (512 * kPortBatch);
    std::vector<uint32_t> batch_sum(kPositions * 32, 0);
    for (int p = 0; p < kPositions; ++p)
      for (int lane = 0; lane < 32; ++lane)
        for (int u = 0; u < kPortBatch; ++u)
          batch_sum[p * 32 + lane] += fold((((p * 4096u + 512u * u) & (kPortTable - 1)) + 16u * lane) / 16);
    //: a stream warp's first position
    const auto first_at = [&](int sm, int g) { return (sm * kPortHalf + g) * 64 * 512 % kPortTable / 4096; };
    struct Launch {
      double wavefront = 0, rate = 0;
      long long wrong = 0, checked = 0;
    };
    //: one launch: the ldmatrix warps' cycles a wavefront and the stream's bytes a cycle, each the mean over SMs of its own
    //: warps' span; checked: every lane's sum, and a copy's last two batches in its ring
    const auto launch = [&](auto kernel, int op, int stream) {
      kernel<<<S, kThreads, kPortSmem>>>(kPortIters, stream, src, sums, batches, landed, clocks);
      CK(cudaDeviceSynchronize());
      CK(cudaGetLastError());
      std::vector<long long> c(S * kPortWarps * 2);
      std::vector<int> n(S * kPortHalf);
      std::vector<uint32_t> got(S * kThreads);
      CK(cudaMemcpy(c.data(), clocks, c.size() * sizeof(long long), cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(n.data(), batches, n.size() * sizeof(int), cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(got.data(), sums, got.size() * 4, cudaMemcpyDeviceToHost));
      std::vector<uint4> copied(stream && op ? static_cast<size_t>(S) * kPortHalf * kPortRing / 16 : 0);
      if (!copied.empty()) CK(cudaMemcpy(copied.data(), landed, copied.size() * 16, cudaMemcpyDeviceToHost));
      const auto span = [&](int sm, int first) {
        long long lo = c[2 * (sm * kPortWarps + first)], hi = c[2 * (sm * kPortWarps + first) + 1];
        for (int w = first + 1; w < first + kPortHalf; ++w) {
          lo = std::min(lo, c[2 * (sm * kPortWarps + w)]);
          hi = std::max(hi, c[2 * (sm * kPortWarps + w) + 1]);
        }
        return static_cast<double>(hi - lo);
      };
      Launch out;
      for (int sm = 0; sm < S; ++sm) {
        out.wavefront += span(sm, 0) / (static_cast<double>(kPortHalf) * kPortIters * kPortTrip * 4) / S;
        double moved = 0;
        for (int g = 0; g < kPortHalf; ++g) moved += static_cast<double>(n[sm * kPortHalf + g]) * kPortBatch * 512;
        if (stream) out.rate += moved / span(sm, kPortHalf) / S;
        for (int w = 0; w < kPortWarps; ++w)
          for (int lane = 0; lane < 32; ++lane, ++out.checked) {
            const int g = w - kPortHalf;
            uint32_t want = 0;
            if (w < kPortHalf) want = ld_trip[w * 32 + lane] * static_cast<uint32_t>(kPortIters);
            else if (stream && op == 0)
              for (int k = 0; k < n[sm * kPortHalf + g]; ++k) want += batch_sum[(first_at(sm, g) + k) % kPositions * 32 + lane];
            out.wrong += got[sm * kThreads + 32 * w + lane] != want;
          }
        for (int g = 0; g < kPortHalf && !copied.empty(); ++g) {
          //: the ring's half `h` holds batch n - 1 or n - 2, whichever has h's parity
          const int last = n[sm * kPortHalf + g];
          for (int h = 0; h < 2; ++h) {
            const int k = (last - 1) % 2 == h ? last - 1 : last - 2;
            for (int u = 0; u < kPortBatch && k >= 0; ++u)
              for (int lane = 0; lane < 32; ++lane, ++out.checked) {
                const uint64_t e = ((((first_at(sm, g) + k) % kPositions) * 4096u + 512u * u) & (kPortTable - 1)) / 16 + lane;
                const uint4 v = copied[(static_cast<size_t>(sm) * kPortHalf + g) * (kPortRing / 16) + 32 * (8 * h + u) + lane];
                out.wrong += v.x != word_of(4 * e) || v.y != word_of(4 * e + 1) || v.z != word_of(4 * e + 2) ||
                             v.w != word_of(4 * e + 3);
              }
          }
        }
      }
      return out;
    };
    //: THE LDMATRIX WARPS ALONE: their least cycles a wavefront of kRepeats launches after a warm-up
    launch(port<0>, 0, 0);
    double alone = 0;
    long long alone_wrong = 0, alone_checked = 0;
    for (int i = 0; i < kRepeats; ++i) {
      const Launch x = launch(port<0>, 0, 0);
      alone = i ? std::min(alone, x.wavefront) : x.wavefront;
      alone_wrong += x.wrong;
      alone_checked += x.checked;
    }
    //: A LOAD'S COST: `1 - alone / beside` of the ldmatrix warps' cycles over the load's 128-byte units a cycle, the least of
    //: kRepeats launches after a warm-up; checked over the alone launches and its own
    const auto port_cost = [&](auto kernel, int op, const char* name) {
      Cost c{"shared.port", std::string(", \"op\": \"") + name + "\"",
             std::string("8 warps of ldmatrix.x4 (rows consecutive) beside 8 warps of ") + name +
                 " 16 bytes a lane from a table the L2 holds, and the ldmatrix warps alone: the cycles they lose, over the "
                 "bytes the load moves, a 128",
             ""};
      launch(kernel, op, 1);
      long long wrong = alone_wrong, checked = alone_checked;
      for (int i = 0; i < kRepeats; ++i) {
        const Launch x = launch(kernel, op, 1);
        c.runs.push_back((1.0 - alone / x.wavefront) / (x.rate / 128.0));
        wrong += x.wrong;
        checked += x.checked;
      }
      c.cycles = *std::min_element(c.runs.begin(), c.runs.end());
      return finish(c, counted(wrong, checked, "lanes' sums and units landed"));
    };
    costs.push_back(port_cost(port<0>, 0, "ld.global.cg"));
    costs.push_back(port_cost(port<1>, 1, "cp.async.cg"));
    costs.push_back(port_cost(port<2>, 2, "cp.async.ca"));
  }

  //: GLOBAL REDUCTIONS: fp32 adds into lines of global memory, a CTA's own or lines every CTA shares; the two-wide form is
  //: sm_90's. A cost is an SM's cycles a 128 bytes added, every SM adding, the least of kRepeats launches after a warm-up
  {
    constexpr int kReduceIters = 1024;
    const size_t floats = 64ull * std::max<uint32_t>(S * kReduceOwn, kReduceSpread);
    float* lines = nullptr;
    CK(cudaMalloc(&lines, floats * 4));
    const auto reduction = [&](auto kernel, int v2, int own) {
      const std::string op = v2 ? "red.global.add.v2.f32" : "red.global.add.f32";
      const uint32_t width = v2 ? 64 : 32, count = own ? S * kReduceOwn : kReduceSpread;
      Cost c{"global.reduce", ", \"op\": \"" + op + "\", \"rows\": \"" + (own ? "own" : "spread") + "\"",
             "16 warps a CTA, each 8 " + op + " a trip of a " + std::to_string(width * 4) + "-byte line of 1.0s, into " +
                 (own ? "64 lines of the CTA's own" : "1024 lines every CTA shares") + ": an SM's cycles a 128 bytes",
             ""};
      const double units = static_cast<double>(S) * (kThreads / 32) * kReduceIters * kReduceTrip * width * 4 / 128;
      for (int i = 0; i <= kRepeats; ++i) {
        CK(cudaMemset(lines, 0, floats * 4));
        kernel<<<S, kThreads>>>(kReduceIters, own, lines, d.spans);
        CK(cudaDeviceSynchronize());
        CK(cudaGetLastError());
        if (i) c.runs.push_back(1.0 / rate_of(d, S, units).first);
      }
      //: each float of a line is the number of reductions that landed on its line
      std::vector<uint32_t> landed(count, 0);
      for (int b = 0; b < S; ++b)
        for (uint32_t w = 0; w < kThreads / 32; ++w)
          for (int it = 0; it < kReduceIters; ++it)
            for (int k = 0; k < kReduceTrip; ++k) ++landed[reduce_at(own, b, w, it, k)];
      std::vector<float> got(static_cast<size_t>(count) * width);
      CK(cudaMemcpy(got.data(), lines, got.size() * 4, cudaMemcpyDeviceToHost));
      long long wrong = 0;
      for (size_t f = 0; f < got.size(); ++f) wrong += got[f] != static_cast<float>(landed[f / width]);
      c.cycles = *std::min_element(c.runs.begin(), c.runs.end());
      return finish(c, counted(wrong, static_cast<long long>(got.size()), "floats reduced"));
    };
    costs.push_back(reduction(reduce<0>, 0, 1));
    costs.push_back(reduction(reduce<0>, 0, 0));
    if (hopper) {
      costs.push_back(reduction(reduce<1>, 1, 1));
      costs.push_back(reduction(reduce<1>, 1, 0));
    }
  }

  bool all = true;
  for (const Cost& c : costs) all = all && c.ok;
  std::vector<double> clocks;
  for (const Row& r : rows) {
    all = all && r.ok;
    if (r.ok) clocks.push_back(r.clock);
  }
  std::sort(clocks.begin(), clocks.end());
  FILE* f = std::fopen(path, "w");
  if (!f || clocks.empty()) {
    std::fprintf(stderr, "rates: %s\n", f ? "no row passed its check" : "cannot write the table");
    return 2;
  }
  std::fprintf(f, "{\"format\": \"warpline-rates/1\", \"device\": %s, \"sms\": %d, \"clock_ghz\": %.4f,\n \"source\": {\"kind\": \"measured\", \"card\": %s, \"probe\": %s},\n \"about\": %s,\n \"rows\": [",
               json_text(d.name).c_str(), S, clocks.back(), json_text(d.name).c_str(), json_text(commit).c_str(),
               json_text("probes/rates.cu: a row's rate is the best of " + std::to_string(kRepeats) +
                         " launches, a CTA an SM, at its own clock; clock_ghz the highest clock a row ran at").c_str());
  bool first = true;
  for (const Row& r : rows) {
    if (!r.ok) continue;
    std::string runs;
    for (double x : r.runs) runs += (runs.empty() ? "" : ", ") + std::to_string(x);
    std::fprintf(f, "%s\n  {\"stream\": \"%s\"%s, \"rate\": %.6g, \"sms\": %d, \"clock_ghz\": %.4f, \"runs\": [%s],\n   \"probe\": %s, \"check\": %s}",
                 first ? "" : ",", r.stream.c_str(), r.extra.c_str(), r.rate, r.sms, r.clock, runs.c_str(),
                 json_text(r.probe).c_str(), json_text(r.check).c_str());
    first = false;
  }
  std::fprintf(f, "]");
  first = true;
  for (const Cost& c : costs) {
    if (!c.ok) continue;
    std::string runs;
    for (double x : c.runs) runs += (runs.empty() ? "" : ", ") + std::to_string(x);
    std::fprintf(f, "%s\n  {\"cost\": \"%s\"%s, \"cycles\": %.6g, \"runs\": [%s],\n   \"probe\": %s, \"check\": %s}",
                 first ? ",\n \"costs\": [" : ",", c.name.c_str(), c.extra.c_str(), c.cycles, runs.c_str(),
                 json_text(c.probe).c_str(), json_text(c.check).c_str());
    first = false;
  }
  std::fprintf(f, "%s}\n", first ? "" : "]");
  std::fclose(f);
  std::printf("wrote %s: %zu rows, %zu costs\n", path, rows.size(), costs.size());
  return all ? 0 : 1;
}
