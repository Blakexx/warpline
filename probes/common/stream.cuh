// probes/common/stream.cuh -- THE COPY STREAMS of global memory (docs/floor.md#the-probes): a CTA an SM moving 16-byte units,
// TRIP a thread in flight a trip, swept (`global_sweep`). `global_stream`: HBM read, write or copy, a CTA its own slice of a
// 1 GiB table once. `l2_stream`: past L1 (`ld.global.cg`), a CTA its own slice (OWN) or every CTA one table of a footprint
// (SHARED), read again until 8 MB a CTA, the footprints the card's L2 holds.
#pragma once
#include <string_view>

#include "core.cuh"
#include "descriptor.cuh"

namespace probes {

//: a global trip: TRIP independent 16-byte loads (or stores) a thread, 512 apart (TRIP x 8 KB a CTA), TRIP swept over 2, 4,
//: 8 and 16 (`global_sweep`)
template <class Each>
std::optional<Row> global_sweep(Each each) {
  return sweep<2, 4, 8, 16>(each);
}

//: HBM READ: a CTA its own slice of `per` 16-byte units once, a trip TRIP units a thread in flight
template <int TRIP>
__global__ void __launch_bounds__(kThreads, 1) hbm_read(const uint4* src, uint64_t per, uint32_t* sums, Span* s) {
  span_begin(s);
  const uint4* base = src + blockIdx.x * per;
  uint32_t sum = 0;
#pragma unroll 1
  for (uint64_t i = threadIdx.x; i < per; i += kThreads * TRIP) {
    uint4 v[TRIP];
#pragma unroll
    for (int k = 0; k < TRIP; ++k) v[k] = base[i + k * kThreads];
#pragma unroll
    for (int k = 0; k < TRIP; ++k) sum += v[k].x + v[k].y + v[k].z + v[k].w;
  }
  span_end(s);
  warpline::sink(sums, sum);
}

//: HBM WRITE: a CTA its own slice, each unit the words of its index
template <int TRIP>
__global__ void __launch_bounds__(kThreads, 1) hbm_write(uint4* dst, uint64_t per, Span* s) {
  span_begin(s);
  const uint64_t first = blockIdx.x * per;
#pragma unroll 1
  for (uint64_t i = threadIdx.x; i < per; i += kThreads * TRIP) {
#pragma unroll
    for (int k = 0; k < TRIP; ++k) {
      const uint64_t e = first + i + k * kThreads;
      dst[e] = make_uint4(word_of(4 * e), word_of(4 * e + 1), word_of(4 * e + 2), word_of(4 * e + 3));
    }
  }
  span_end(s);
}

//: HBM COPY: a CTA its own slice of `src` into the same slice of `dst`
template <int TRIP>
__global__ void __launch_bounds__(kThreads, 1) hbm_copy(const uint4* src, uint4* dst, uint64_t per, Span* s) {
  span_begin(s);
  const uint64_t first = blockIdx.x * per;
#pragma unroll 1
  for (uint64_t i = threadIdx.x; i < per; i += kThreads * TRIP) {
    uint4 v[TRIP];
#pragma unroll
    for (int k = 0; k < TRIP; ++k) v[k] = src[first + i + k * kThreads];
#pragma unroll
    for (int k = 0; k < TRIP; ++k) dst[first + i + k * kThreads] = v[k];
  }
  span_end(s);
}

//: L2 PAST L1 (`ld.global.cg`): a CTA reads a footprint of `slice` units (a power of two, a whole number of trips), `reps` times. OWN: its own
//: slice of the table (base `blockIdx.x * slice`); SHARED: every CTA the table's first `slice` units, from its own offset
template <int TRIP>
__global__ void __launch_bounds__(kThreads, 1) l2_read(const uint4* src, uint64_t slice, int own, int reps, uint32_t* sums,
                                                       Span* s) {
  span_begin(s);
  const uint4* base = src + (own ? blockIdx.x * slice : 0);
  const uint64_t mask = slice - 1, rot = own ? 0 : (blockIdx.x * 4096ull) & mask;
  uint32_t sum = 0;
#pragma unroll 1
  for (int r = 0; r < reps; ++r) {
#pragma unroll 1
    for (uint64_t i = threadIdx.x; i < slice; i += kThreads * TRIP) {
      uint4 v[TRIP];
#pragma unroll
      for (int k = 0; k < TRIP; ++k) v[k] = __ldcg(base + ((rot + i + k * kThreads) & mask));
#pragma unroll
      for (int k = 0; k < TRIP; ++k) sum += v[k].x + v[k].y + v[k].z + v[k].w;
    }
  }
  span_end(s);
  warpline::sink(sums, sum);
}

enum class Global : int { read, write, copy };

//: HBM: a CTA its own slice of the 1 GiB table, a whole number of trips; a copy half the table into the other table's half
inline void global_stream_run(Device& d, std::string_view fact, const Measure& m) {
  const int S = d.sms;
  const std::string stream(fact);
  const Global g = static_cast<Global>(m.a);
  std::optional<Row> row = global_sweep([&](auto n) -> std::optional<Row> {
    constexpr int T = decltype(n)::value;
    const uint64_t trip = static_cast<uint64_t>(kThreads) * T;
    const std::string flight = std::to_string(T) + " a thread in flight a trip";
    if (g == Global::read) {
      const uint64_t per = kUnits / S / trip * trip;
      return measure(d, S, per * S * 16.0, {stream, "", "a CTA its own slice of a 1 GiB table once, 16-byte loads, " + flight, ""},
                     [&] { hbm_read<T><<<S, kThreads>>>(d.src, per, d.sums, d.spans); },
                     [&] { return sums_check(d, per, 1, 1, S); });
    }
    if (g == Global::write) {
      const uint64_t per = kUnits / S / trip * trip;
      CK(cudaMemset(d.dst, 0, kUnits * 16));
      return measure(d, S, per * S * 16.0, {stream, "", "a CTA its own slice of a 1 GiB table once, 16-byte stores, " + flight, ""},
                     [&] { hbm_write<T><<<S, kThreads>>>(d.dst, per, d.spans); },
                     [&] { return table_check(d, per * S); });
    }
    const uint64_t half = kUnits / 2 / S / trip * trip;
    CK(cudaMemset(d.dst, 0, kUnits * 16));
    return measure(d, S, half * S * 32.0,
                   {stream, "", "a copy: a CTA its own slice of 512 MB into 512 MB (the bytes read and written), " + flight, ""},
                   [&] { hbm_copy<T><<<S, kThreads>>>(d.src, d.dst, half, d.spans); },
                   [&] { return table_check(d, half * S); });
  });
  if (row) d.rows.push_back(*row);
}

//: the HBM stream `g`: read, write, or copy (a row each)
constexpr Measure global_stream(Global g) { return {&global_stream_run, static_cast<long long>(g)}; }

enum class L2 : int { own, shared };

//: L2 OWN: a CTA its own slice, 8 MB a CTA in all: 128 KB, or the largest power of two whose slices, every SM's, fit the
//: device's L2 (64 KB at least). L2 SHARED: every CTA one table of the footprint, from its own offset, 8 MB a CTA in all; a
//: footprint the device's L2 does not hold is no L2 row. A count of the sweep whose trip the slice does not hold is not run
inline void l2_stream_run(Device& d, std::string_view fact, const Measure& m) {
  const int S = d.sms;
  const std::string stream(fact);
  const bool own_slice = static_cast<L2>(m.a) == L2::own;
  uint64_t bytes = static_cast<uint64_t>(m.b);
  if (own_slice) {
    bytes = 131072;
    while (bytes > 65536 && bytes * S > static_cast<uint64_t>(d.l2)) bytes /= 2;
  } else if (bytes > static_cast<uint64_t>(d.l2)) {
    return;
  }
  const uint64_t slice = bytes / 16;
  const int reps = static_cast<int>(std::max<uint64_t>(1, (8ull << 20) / bytes));
  std::optional<Row> row = global_sweep([&](auto n) -> std::optional<Row> {
    constexpr int T = decltype(n)::value;
    if (slice % (static_cast<uint64_t>(kThreads) * T)) return std::nullopt;
    const std::string flight = ", " + std::to_string(T) + " loads a thread in flight a trip";
    if (own_slice)
      return measure(d, S, static_cast<double>(bytes) * reps * S,
                     {stream, "",
                      "past L1 (ld.global.cg): a CTA its own " + std::to_string(bytes / 1024) + " KB slice " +
                          std::to_string(reps) + " times (every SM's slice in an L2 of " + std::to_string(d.l2 >> 20) +
                          " MB)" + flight,
                      ""},
                     [&] { l2_read<T><<<S, kThreads>>>(d.src, slice, 1, reps, d.sums, d.spans); },
                     [&] { return sums_check(d, slice, 1, reps, S); });
    return measure(d, S, static_cast<double>(bytes) * reps * S,
                   {stream, ", \"footprint\": " + std::to_string(bytes),
                    "past L1 (ld.global.cg): every CTA one " + std::to_string(bytes) + "-byte table " + std::to_string(reps) +
                        " times from its own offset" + flight,
                    ""},
                   [&] { l2_read<T><<<S, kThreads>>>(d.src, slice, 0, reps, d.sums, d.spans); },
                   [&] { return sums_check(d, slice, 0, reps, S); });
  });
  if (row) d.rows.push_back(*row);
}

//: the L2 stream `which`: OWN (a row), or SHARED at `footprint` bytes (a row where the card's L2 holds it)
constexpr Measure l2_stream(L2 which, long long footprint = 0) {
  return {&l2_stream_run, static_cast<long long>(which), footprint};
}

}  // namespace probes
