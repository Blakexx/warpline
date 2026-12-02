// tests/pricing/device.cu -- THE PRICING PRIMITIVE ON THE DEVICE (docs/specs/floor/floor.md#the-pricing-primitive): a kernel that
// prices a usage with the H100's generated facts header, compiled by nvcc for sm_90a (the build holds that the header and the
// primitive are device code: no allocation, no library); the host prices the same usage. Built, not run: no GPU.
#include <cstdio>

#include "warpline/cards/h100_80gb_hbm3.hpp"
#include "warpline/pricing.hpp"

namespace p = warpline::pricing;
namespace h100 = warpline::cards::h100_80gb_hbm3;

__host__ __device__ double priced(double steps, double clock) {
  const h100::Facts k = h100::card();
  const p::Usage use[] = {{p::kUseTensor, "m64n8k16", "bf16.f32", nullptr, 0, {1, 1}, steps * 4},
                          {p::kUseGlobalReduce, nullptr, nullptr, nullptr, 0, {0, -1}, steps * 128, "red.global.add.f32", "own"},
                          {p::kUseSharedPort, nullptr, nullptr, nullptr, 0, {0, -1}, steps * 128, "cp.async.cg"},
                          {p::kUseL2Shared, nullptr, nullptr, nullptr, 4096, {0, -1}, steps * 128}};
  return p::price(k.view(), use, 4, h100::sm_count, 1, clock).cycles;
}

__global__ void price_kernel(double* out, double steps, double clock) { out[threadIdx.x] = priced(steps, clock); }

int main() {
  std::printf("%g\n", priced(1000, 1.8));
  double* out = nullptr;
  if (cudaMalloc(&out, sizeof(double)) != cudaSuccess) return 0;
  price_kernel<<<1, 1>>>(out, 1000, 1.8);
  return cudaDeviceSynchronize() == cudaSuccess ? 0 : 1;
}
