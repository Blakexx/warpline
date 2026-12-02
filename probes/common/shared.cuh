// probes/common/shared.cuh -- THE SHARED-MEMORY STREAMS (docs/specs/floor/floor.md#the-probes): each thread TRIP 16-byte accesses a trip
// at fixed conflict-free addresses (a warp's 512 bytes contiguous: 4 wavefronts), TRIP x 8 KB a CTA, TRIP swept over 1, 2, 3
// and 6 (the 48 KB a CTA's static shared memory holds). `shared_stream`: the loads or the stores, a row each.
#pragma once
#include <string_view>

#include "core.cuh"
#include "descriptor.cuh"

namespace probes {

//: the shared accesses a trip, all of them: TRIP x 8 KB a CTA, their trips' total the same at every TRIP of the sweep
constexpr int kSharedAll = 6 * (1 << 14);

//: SHARED READ: TRIP x 8 KB a CTA, each thread TRIP 16-byte loads a trip at fixed addresses (a warp's 512 bytes contiguous: 4
//: wavefronts, no conflict), `ld.volatile` so none is hoisted out of the loop (the assembler hoists a plain one)
template <int TRIP>
__global__ void __launch_bounds__(kThreads, 1) shared_read(int iters, uint32_t* sums, Span* s) {
  __shared__ uint4 tile[TRIP * kThreads];
#pragma unroll
  for (int k = 0; k < TRIP; ++k) {
    const int i = k * kThreads + threadIdx.x;
    tile[i] = make_uint4(word_of(4 * i), word_of(4 * i + 1), word_of(4 * i + 2), word_of(4 * i + 3));
  }
  span_begin(s);
  uint32_t at[TRIP];
#pragma unroll
  for (int k = 0; k < TRIP; ++k) at[k] = shared_address(&tile[k * kThreads + threadIdx.x]);
  uint32_t sum = 0;
#pragma unroll 1
  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int k = 0; k < TRIP; ++k) {
      uint32_t x, y, z, w;
      asm volatile("ld.volatile.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(x), "=r"(y), "=r"(z), "=r"(w) : "r"(at[k]));
      sum += x + y + z + w;
    }
  }
  span_end(s);
  warpline::sink(sums, sum);
}

//: SHARED WRITE: the same addresses, each trip's words formed from the trip; the last trip's are copied out for the check
template <int TRIP>
__global__ void __launch_bounds__(kThreads, 1) shared_write(int iters, uint4* out, Span* s) {
  __shared__ uint4 tile[TRIP * kThreads];
  span_begin(s);
  uint32_t at[TRIP];
#pragma unroll
  for (int k = 0; k < TRIP; ++k) at[k] = shared_address(&tile[k * kThreads + threadIdx.x]);
#pragma unroll 1
  for (int it = 0; it < iters; ++it) {
    const uint32_t v = it * 7u + threadIdx.x;
#pragma unroll
    for (int k = 0; k < TRIP; ++k)
      asm volatile("st.volatile.shared.v4.u32 [%0], {%1, %2, %3, %4};" ::"r"(at[k]), "r"(v), "r"(v + 1), "r"(v + 2), "r"(v + k)
                   : "memory");
  }
  span_end(s);
  __syncthreads();
#pragma unroll
  for (int k = 0; k < TRIP; ++k)
    out[blockIdx.x * TRIP * kThreads + k * kThreads + threadIdx.x] = tile[k * kThreads + threadIdx.x];
}

enum class Shared : int { read, write };

inline void shared_stream_run(Device& d, std::string_view fact, const Measure& m) {
  const int S = d.sms;
  const std::string stream(fact);
  const bool read = static_cast<Shared>(m.a) == Shared::read;
  std::optional<Row> row = sweep<1, 2, 3, 6>([&](auto n) -> std::optional<Row> {
    constexpr int T = decltype(n)::value;
    constexpr int iters = kSharedAll / T;
    const std::string flight = ", " + std::to_string(T) + " a thread a trip, " + std::to_string(T * 8) + " KB a CTA";
    if (read)
      return measure(d, S, 16.0 * T * kThreads * iters * S,
                     {stream, "", "16-byte loads, a warp's 512 bytes contiguous (4 wavefronts, no conflict)" + flight, ""},
                     [&] { shared_read<T><<<S, kThreads>>>(iters, d.sums, d.spans); },
                     [&] {
                       std::vector<uint32_t> got(S * kThreads);
                       CK(cudaMemcpy(got.data(), d.sums, got.size() * 4, cudaMemcpyDeviceToHost));
                       long long wrong = 0;
                       for (int b = 0; b < S; ++b)
                         for (int t = 0; t < kThreads; ++t) {
                           uint32_t want = 0;
                           for (int k = 0; k < T; ++k) want += fold(k * kThreads + t);
                           wrong += got[b * kThreads + t] != want * static_cast<uint32_t>(iters);
                         }
                       return counted(wrong, static_cast<long long>(S) * kThreads, "threads' sums of the words read");
                     });
    return measure(d, S, 16.0 * T * kThreads * iters * S, {stream, "", "16-byte stores at the same addresses" + flight, ""},
                   [&] { shared_write<T><<<S, kThreads>>>(iters, d.dst, d.spans); },
                   [&] {
                     std::vector<uint4> got(S * T * kThreads);
                     CK(cudaMemcpy(got.data(), d.dst, got.size() * 16, cudaMemcpyDeviceToHost));
                     long long wrong = 0;
                     for (int b = 0; b < S; ++b)
                       for (int k = 0; k < T; ++k)
                         for (int t = 0; t < kThreads; ++t) {
                           const uint32_t v = (iters - 1) * 7u + t;
                           const uint4 g = got[(b * T + k) * kThreads + t];
                           wrong += g.x != v || g.y != v + 1 || g.z != v + 2 || g.w != v + k;
                         }
                     return counted(wrong, static_cast<long long>(S) * T * kThreads, "units written");
                   });
  });
  if (row) d.rows.push_back(*row);
}

//: the shared-memory stream `s`: the loads or the stores (a row)
constexpr Measure shared_stream(Shared s) { return {&shared_stream_run, static_cast<long long>(s)}; }

}  // namespace probes
