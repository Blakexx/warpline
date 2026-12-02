// The cursor's park / resume (docs/guides/stamping.md#park-and-resume): two kernels with the same register-heavy region
// in the middle, one holding its cursor live through it, one parking it in a shared slot around it. The region keeps
// kLive values in flight across a load wall (tests/checker/park_sass.py reads the build's register counts and SASS: the
// parked kernel holds no cursor registers through the region).
#include "warpline/stamp.cuh"

namespace wl = warpline;
using Cur = wl::Cursor<64>;
constexpr int kLive = 100;

// kLive clock reads in flight at once, folded after: a wall of live registers that a cursor held through it must share.
// (A clock read is volatile: ptxas keeps the reads in order where they are, so none sinks to its use.)
__device__ __forceinline__ uint32_t region(uint32_t t) {
  uint32_t v[kLive];
#pragma unroll
  for (int i = 0; i < kLive; ++i) v[i] = wl::clock_lo() + t;
  uint32_t acc = 0;
#pragma unroll
  for (int i = 0; i < kLive; ++i) acc = acc * 3u + v[i];
  return acc;
}

extern "C" __global__ void __launch_bounds__(512, 1) held_cursor(wl::Entry* rows, uint32_t* out, const uint32_t* row_of, uint32_t iters) {
  Cur c;
  c.bind(rows, row_of[blockIdx.x * 16 + threadIdx.x / 32]);   // a row the kernel is told: not derivable
  for (uint32_t i = 0; i < iters; ++i) c.stamp(wl::id(wl::kPhaseBegin, 1));   // the row's count is the kernel's own
  const uint32_t r = region(threadIdx.x);
  c.stamp(wl::id(wl::kPhaseBegin, 1));
  c.close();
  out[blockIdx.x * blockDim.x + threadIdx.x] = r;
}

extern "C" __global__ void __launch_bounds__(512, 1) parked_cursor(wl::Entry* rows, uint32_t* out, const uint32_t* row_of, uint32_t iters) {
  __shared__ Cur::Parked slot[16];
  Cur c;
  c.bind(rows, row_of[blockIdx.x * 16 + threadIdx.x / 32]);   // a row the kernel is told: not derivable
  for (uint32_t i = 0; i < iters; ++i) c.stamp(wl::id(wl::kPhaseBegin, 1));
  c.park(&slot[threadIdx.x / 32]);
  const uint32_t r = region(threadIdx.x);
  c.resume(&slot[threadIdx.x / 32]);
  c.stamp(wl::id(wl::kPhaseBegin, 1));
  c.close();
  out[blockIdx.x * blockDim.x + threadIdx.x] = r;
}
