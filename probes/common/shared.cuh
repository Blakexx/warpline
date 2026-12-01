// probes/common/shared.cuh -- THE SHARED-MEMORY STREAMS (docs/floor.md#the-probes): 48 KB a CTA, each thread 6 16-byte
// accesses a trip at fixed conflict-free addresses (a warp's 512 bytes contiguous: 4 wavefronts). `shared_stream`: the loads
// or the stores, a row each.
#pragma once
#include <string_view>

#include "core.cuh"
#include "descriptor.cuh"

namespace probes {

//: a shared trip: 6 16-byte loads (or stores) a thread at fixed conflict-free addresses: the 48 KB a CTA holds
constexpr int kSharedTrip = 6;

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

enum class Shared : int { read, write };

inline void shared_stream_run(Device& d, std::string_view fact, const Measure& m) {
  const int S = d.sms;
  constexpr int kSharedIters = 1 << 14;
  const std::string stream(fact);
  if (static_cast<Shared>(m.a) == Shared::read) {
    d.rows.push_back(measure(d, S, 16.0 * kSharedTrip * kThreads * kSharedIters * S,
                             {stream, "", "16-byte loads, a warp's 512 bytes contiguous (4 wavefronts, no conflict), 48 KB a CTA",
                              ""},
                             [&] { shared_read<<<S, kThreads>>>(kSharedIters, d.sums, d.spans); },
                             [&] {
                               std::vector<uint32_t> got(S * kThreads);
                               CK(cudaMemcpy(got.data(), d.sums, got.size() * 4, cudaMemcpyDeviceToHost));
                               long long wrong = 0;
                               for (int b = 0; b < S; ++b)
                                 for (int t = 0; t < kThreads; ++t) {
                                   uint32_t want = 0;
                                   for (int k = 0; k < kSharedTrip; ++k) want += fold(k * kThreads + t);
                                   wrong += got[b * kThreads + t] != want * static_cast<uint32_t>(kSharedIters);
                                 }
                               return counted(wrong, static_cast<long long>(S) * kThreads, "threads' sums of the words read");
                             }));
    return;
  }
  d.rows.push_back(measure(d, S, 16.0 * kSharedTrip * kThreads * kSharedIters * S,
                           {stream, "", "16-byte stores at the same addresses", ""},
                           [&] { shared_write<<<S, kThreads>>>(kSharedIters, d.dst, d.spans); },
                           [&] {
                             std::vector<uint4> got(S * kSharedTrip * kThreads);
                             CK(cudaMemcpy(got.data(), d.dst, got.size() * 16, cudaMemcpyDeviceToHost));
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
}

//: the shared-memory stream `s`: the loads or the stores (a row)
constexpr Measure shared_stream(Shared s) { return {&shared_stream_run, static_cast<long long>(s)}; }

}  // namespace probes
