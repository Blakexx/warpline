// probes/common/scatter.cuh -- THE SCATTERED READ (docs/specs/floor/floor.md#the-probes): many SMs issuing independent small reads at
// random addresses over a footprint far past the L2, at each L2 FETCH GRAIN the runtime offers (`cudaLimitMaxL2FetchGranularity`:
// 32, 64, 128 bytes), a row (`hbm.scatter`) a read size and a grain: the read bytes a nanosecond every SM at once. A read of 16
// bytes is one `ld.global.cg` a lane; of 32 and 64, 2 and 4 adjacent 16-byte loads a lane (sm_90 has no wider load), the lane's
// reads 32 and 64 bytes apart across a warp, so a warp's instruction touches 32 sectors and no two lanes share one. A CTA an
// SM, 512 threads, each thread kScatterReads reads at addresses of a hash of (its index, the read's), aligned to the read, over
// the whole 1 GiB table (20 L2s of the H100's: a read hits the L2 only by the chance of 1 in 20 of an earlier one's sector).
// The work in flight a thread (loads, 4, 8, 16) is swept. The exact check is each thread's sum of the words it read.
//
// What a row decides: whether a grain below the default moves fewer DRAM bytes a read and so more reads a nanosecond
// (fsla's `set_l2_fetch_grain` is kept where a grain brings a measured benefit and dropped where it does not). The DRAM bytes
// a read moved (`dram_bytes_per_read`) are the profiler's counter (`dram__bytes_read.sum`), which no program reads of itself:
// `WARPLINE_PROBE_COUNTERS=1` runs one launch a (read size, grain) and prints it, for `ncu` around the program (`record_card.py
// --ncu`, which writes the counter into the rows). A grain the runtime refuses or reads back otherwise is no row / an invalid one.
#pragma once
#include <string_view>

#include "core.cuh"
#include "descriptor.cuh"

namespace probes {

//: the reads a thread issues, over the table of kUnits 16-byte units (a power of two)
constexpr int kScatterReads = 1024;
constexpr int kScatterGrains[] = {32, 64, 128};

//: the 16-byte unit read `r` of thread `g` starts at, aligned to `units` units (a read's): the top 26 bits of a 64-bit hash
__host__ __device__ inline uint64_t scatter_unit(uint32_t g, uint32_t r, uint32_t units) {
  uint64_t x = (static_cast<uint64_t>(g) * kScatterReads + r + 1) * 0x9E3779B97F4A7C15ull;
  x ^= x >> 29;
  x *= 0xBF58476D1CE4E5B9ull;
  return (x >> 38) & ~static_cast<uint64_t>(units - 1);
}

//: SCATTERED READS: every thread kScatterReads reads of READ bytes (READ / 16 loads), LOADS loads a trip in flight
template <int READ, int LOADS>
__global__ void __launch_bounds__(kThreads, 1) scatter_read(const uint4* src, uint32_t* sums, Span* s) {
  constexpr int U = READ / 16, TRIP = LOADS / U;
  const uint32_t g = blockIdx.x * kThreads + threadIdx.x;
  span_begin(s);
  uint32_t sum = 0;
#pragma unroll 1
  for (int r = 0; r < kScatterReads; r += TRIP) {
    uint4 v[LOADS];
#pragma unroll
    for (int k = 0; k < TRIP; ++k) {
      const uint4* at = src + scatter_unit(g, r + k, U);
#pragma unroll
      for (int u = 0; u < U; ++u) v[k * U + u] = __ldcg(at + u);
    }
#pragma unroll
    for (int k = 0; k < LOADS; ++k) sum += v[k].x + v[k].y + v[k].z + v[k].w;
  }
  span_end(s);
  warpline::sink(sums, sum);
}

//: each thread's sum of the words its reads read, against the host's
inline std::string scatter_check(const Device& d, int read, int ctas) {
  std::vector<uint32_t> got(static_cast<size_t>(ctas) * kThreads);
  CK(cudaMemcpy(got.data(), d.sums, got.size() * 4, cudaMemcpyDeviceToHost));
  const uint32_t units = read / 16;
  long long wrong = 0;
  for (uint32_t g = 0; g < got.size(); ++g) {
    uint32_t want = 0;
    for (uint32_t r = 0; r < kScatterReads; ++r) {
      const uint64_t at = scatter_unit(g, r, units);
      for (uint32_t u = 0; u < units; ++u) want += fold(at + u);
    }
    wrong += got[g] != want;
  }
  return counted(wrong, static_cast<long long>(got.size()), "threads' sums of the words read");
}

//: whether the run is the profiler's (one launch a (read size, grain), nothing timed: `ncu` reads the DRAM counter)
inline bool counters_mode() {
  const char* e = std::getenv("WARPLINE_PROBE_COUNTERS");
  return e && e[0] == '1';
}

//: the grain `g` set and read back: the grain the device reports (`cudaLimitMaxL2FetchGranularity`), 0 where the runtime refuses it
inline int set_grain(int g) {
  if (cudaDeviceSetLimit(cudaLimitMaxL2FetchGranularity, static_cast<size_t>(g)) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  CK(cudaDeviceSynchronize());
  size_t got = 0;
  CK(cudaDeviceGetLimit(&got, cudaLimitMaxL2FetchGranularity));
  return static_cast<int>(got);
}

//: one launch a count: the scatter over the table, a CTA an SM; the rows' writer's launch
template <int READ, int LOADS>
void scatter_launch(Device& d) {
  scatter_read<READ, LOADS><<<d.sms, kThreads>>>(d.src, d.sums, d.spans);
}

template <int READ>
void scatter_reads_of(Device& d, std::string_view fact) {
  const int S = d.sms;
  size_t original = 0;
  CK(cudaDeviceGetLimit(&original, cudaLimitMaxL2FetchGranularity));
  int index = 0;
  for (int grain : kScatterGrains) {
    const int read_back = set_grain(grain);
    if (!read_back) {
      std::fprintf(stderr, "%.*s read %d: the runtime refuses an L2 fetch grain of %d: no row\n", static_cast<int>(fact.size()),
                   fact.data(), READ, grain);
      continue;
    }
    if (counters_mode()) {
      scatter_launch<READ, 8>(d);
      CK(cudaDeviceSynchronize());
      CK(cudaGetLastError());
      std::printf("scatter-launch %d read_bytes %d grain %d reads %lld\n", index++, READ, grain,
                  static_cast<long long>(S) * kThreads * kScatterReads);
    } else {
      std::optional<Row> row = sweep<4, 8, 16>([&](auto n) -> std::optional<Row> {
        constexpr int L = decltype(n)::value;
        Row r = measure(
            d, S, static_cast<double>(S) * kThreads * kScatterReads * READ,
            {std::string(fact),
             ", \"read_bytes\": " + std::to_string(READ) + ", \"grain\": " + std::to_string(grain) +
                 ", \"grain_read_back\": " + std::to_string(read_back),
             "every thread " + std::to_string(kScatterReads) + " independent " + std::to_string(READ) +
                 "-byte reads at hashed addresses of a 1 GiB table (ld.global.cg, " + std::to_string(L) +
                 " loads a thread in flight a trip), L2 fetch granularity " + std::to_string(grain) +
                 ": the read bytes a nanosecond, every SM at once",
             ""},
            [&] { scatter_launch<READ, L>(d); }, [&] { return scatter_check(d, READ, S); });
        if (read_back != grain) {
          r.ok = false;
          r.check = "the L2 fetch granularity reads back " + std::to_string(read_back) + ", not " + std::to_string(grain);
        }
        return r;
      });
      if (row) d.measures.push_back(*row);
    }
  }
  CK(cudaDeviceSetLimit(cudaLimitMaxL2FetchGranularity, original));
}

inline void scatter_run(Device& d, std::string_view fact, const Measure& m) {
  if (m.a == 16) return scatter_reads_of<16>(d, fact);
  if (m.a == 32) return scatter_reads_of<32>(d, fact);
  if (m.a == 64) return scatter_reads_of<64>(d, fact);
  std::fprintf(stderr, "scatter: no read of %lld bytes\n", m.a);
  std::exit(2);
}

//: the scattered reads of `read` bytes (16, 32 or 64), at each L2 fetch grain (`hbm.scatter` rows a grain)
constexpr Measure scatter_reads(long long read) { return {&scatter_run, read}; }

}  // namespace probes
