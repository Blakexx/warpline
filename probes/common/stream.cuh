// probes/common/stream.cuh -- THE COPY STREAMS of global memory (docs/floor.md#the-probes): a CTA an SM moving 16-byte units,
// 8 a thread in flight a trip. `global_stream`: HBM read, write or copy, a CTA its own slice of a 1 GiB table once.
// `l2_stream`: past L1 (`ld.global.cg`), a CTA its own slice (OWN) or every CTA one table of a footprint (SHARED), read again
// until 8 MB a CTA, the footprints the card's L2 holds.
#pragma once
#include <string_view>

#include "core.cuh"
#include "descriptor.cuh"

namespace probes {

//: a global trip: 8 independent 16-byte loads (or stores) a thread, 512 apart: 64 KB a CTA
constexpr int kGlobalTrip = 8;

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

enum class Global : int { read, write, copy };

//: HBM: a CTA its own slice of the 1 GiB table, a whole number of trips; a copy half the table into the other table's half
inline void global_stream_run(Device& d, std::string_view fact, const Measure& m) {
  const int S = d.sms;
  const uint64_t trip = kThreads * kGlobalTrip;
  const std::string stream(fact);
  if (static_cast<Global>(m.a) == Global::read) {
    const uint64_t per = kUnits / S / trip * trip;
    d.rows.push_back(measure(d, S, per * S * 16.0,
                             {stream, "", "a CTA its own slice of a 1 GiB table once, 16-byte loads, 8 a thread in flight", ""},
                             [&] { hbm_read<<<S, kThreads>>>(d.src, per, d.sums, d.spans); },
                             [&] { return sums_check(d, per, 1, 1, S); }));
  } else if (static_cast<Global>(m.a) == Global::write) {
    const uint64_t per = kUnits / S / trip * trip;
    CK(cudaMemset(d.dst, 0, kUnits * 16));
    d.rows.push_back(measure(d, S, per * S * 16.0, {stream, "", "a CTA its own slice of a 1 GiB table once, 16-byte stores", ""},
                             [&] { hbm_write<<<S, kThreads>>>(d.dst, per, d.spans); },
                             [&] { return table_check(d, per * S); }));
  } else {
    const uint64_t half = kUnits / 2 / S / trip * trip;
    CK(cudaMemset(d.dst, 0, kUnits * 16));
    d.rows.push_back(measure(d, S, half * S * 32.0,
                             {stream, "", "a copy: a CTA its own slice of 512 MB into 512 MB (the bytes read and written)", ""},
                             [&] { hbm_copy<<<S, kThreads>>>(d.src, d.dst, half, d.spans); },
                             [&] { return table_check(d, half * S); }));
  }
}

//: the HBM stream `g`: read, write, or copy (a row each)
constexpr Measure global_stream(Global g) { return {&global_stream_run, static_cast<long long>(g)}; }

enum class L2 : int { own, shared };

//: L2 OWN: a CTA its own slice, 8 MB a CTA in all: 128 KB, or the largest power of two whose slices, every SM's, fit the
//: device's L2 (64 KB at least, a trip). L2 SHARED: every CTA one table of the footprint, from its own offset, 8 MB a CTA in
//: all; a footprint the device's L2 does not hold is no L2 row
inline void l2_stream_run(Device& d, std::string_view fact, const Measure& m) {
  const int S = d.sms;
  const std::string stream(fact);
  if (static_cast<L2>(m.a) == L2::own) {
    uint64_t own = 131072;
    while (own > 65536 && own * S > static_cast<uint64_t>(d.l2)) own /= 2;
    const int own_reps = static_cast<int>((8ull << 20) / own);
    d.rows.push_back(measure(d, S, static_cast<double>(own) * own_reps * S,
                             {stream, "",
                              "past L1 (ld.global.cg): a CTA its own " + std::to_string(own / 1024) + " KB slice " +
                                  std::to_string(own_reps) + " times (every SM's slice in an L2 of " +
                                  std::to_string(d.l2 >> 20) + " MB)",
                              ""},
                             [&] { l2_read<<<S, kThreads>>>(d.src, own / 16, 1, own_reps, d.sums, d.spans); },
                             [&] { return sums_check(d, own / 16, 1, own_reps, S); }));
    return;
  }
  const uint64_t footprint = static_cast<uint64_t>(m.b);
  if (footprint > static_cast<uint64_t>(d.l2)) return;
  const uint64_t slice = footprint / 16;
  const int reps = static_cast<int>(std::max<uint64_t>(1, (8ull << 20) / footprint));
  Row row{stream, ", \"footprint\": " + std::to_string(footprint),
          "past L1 (ld.global.cg): every CTA one " + std::to_string(footprint) + "-byte table " + std::to_string(reps) +
              " times from its own offset",
          ""};
  d.rows.push_back(measure(d, S, static_cast<double>(footprint) * reps * S, row,
                           [&] { l2_read<<<S, kThreads>>>(d.src, slice, 0, reps, d.sums, d.spans); },
                           [&] { return sums_check(d, slice, 0, reps, S); }));
}

//: the L2 stream `which`: OWN (a row), or SHARED at `footprint` bytes (a row where the card's L2 holds it)
constexpr Measure l2_stream(L2 which, long long footprint = 0) {
  return {&l2_stream_run, static_cast<long long>(which), footprint};
}

}  // namespace probes
