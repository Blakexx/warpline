// probes/common/core.cuh -- WHAT EVERY PRIMITIVE SHARES (docs/floor.md#the-probes): the card a program runs on and the
// buffers its primitives share (`Device`), a launch's span on the nanosecond timer and the SM's cycle counter, the TIMED
// LAUNCH (`measure`: the best of kRepeats launches after a warm-up, its exact check after the last), the table's words a
// check folds, the checks' wording, and the rows, costs and facts a run writes.
//
// METHOD. A CTA an SM, 512 threads (16 warps). Each launch records, a CTA, the nanosecond timer and the SM's cycle counter at
// its start and end (after a barrier): the launch's SPAN is the last end less the first start on the timer, its CLOCK the
// CTAs' mean cycles over nanoseconds, and a row's RATE the launch's work over (SMs x span x clock). A row is the best of
// kRepeats launches after a warm-up (the rate the stream reached here; a kernel that reaches more refutes the row, as the
// floor's tests `mma` and `stream` do on the H100, docs/floor.md#the-floors-tests), its other runs written beside it, with its
// launch's clock; the table's clock is the highest a row ran at (an SM stream's floor in nanoseconds is taken at it). A COST
// is in cycles of the SM's own counter, the least of kRepeats measurements after a warm-up (what the operation takes at
// least). Every launch's result is checked exactly against the host, and a row or a cost whose check fails is not written.
#pragma once
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include "warpline/sink.cuh"

namespace probes {

constexpr int kThreads = 512, kRepeats = 5;
//: the tables: 1 GiB each (2^26 units of 16 bytes)
constexpr uint64_t kUnits = 1ull << 26;

#define CK(x)                                                                                 \
  do {                                                                                        \
    cudaError_t e = (x);                                                                      \
    if (e != cudaSuccess) {                                                                   \
      std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e));                            \
      std::exit(2);                                                                           \
    }                                                                                         \
  } while (0)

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

__device__ __forceinline__ uint32_t shared_address(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__global__ void fill(uint4* table, uint64_t count) {
  for (uint64_t i = blockIdx.x * static_cast<uint64_t>(blockDim.x) + threadIdx.x; i < count;
       i += static_cast<uint64_t>(gridDim.x) * blockDim.x)
    table[i] = make_uint4(word_of(4 * i), word_of(4 * i + 1), word_of(4 * i + 2), word_of(4 * i + 3));
}

//: a row: a stream's rate (its `extra` the key it is priced by), every run's, its launch's clock, its check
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

//: a fact the card states of itself (a runtime attribute): its value and what read it
struct Fact {
  std::string name, measured_by;
  long long value = 0;
};

//: THE CARD a program runs on, the buffers its primitives share (the 1 GiB source table, filled with `word_of`'s words, and a
//: destination as large; a word a thread of every CTA; 64 floats and 8 words a thread), and what the run writes
struct Device {
  int sms = 0, l2 = 0;
  std::string name, measured_by;
  cudaDeviceProp prop{};
  Span* spans = nullptr;
  uint4 *src = nullptr, *dst = nullptr;
  uint32_t* sums = nullptr;
  float* outf = nullptr;
  uint32_t* outi = nullptr;
  std::vector<Row> rows;
  std::vector<Cost> costs;
  std::vector<Fact> facts;
};

//: a launch's rate: `work` over (CTAs x span x clock), and its clock, from the spans of `ctas` CTAs
inline std::pair<double, double> rate_of(const Device& d, int ctas, double work) {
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

//: THE TIMED LAUNCH: kRepeats launches after a warm-up: the best rate, every run's, the clock of the best; `check()` after
//: the last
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

//: a cost with its check: written where the check is exact
inline Cost finish(Cost c, std::string check) {
  c.check = std::move(check);
  c.ok = c.check.rfind("exact", 0) == 0;
  if (!c.ok) std::fprintf(stderr, "%s%s: %s\n", c.name.c_str(), c.extra.c_str(), c.check.c_str());
  return c;
}

inline std::string counted(long long wrong, long long checked, const char* what) {
  return wrong ? std::to_string(wrong) + " of " + std::to_string(checked) + " " + what + " differ"
               : "exact: " + std::to_string(checked) + " " + what;
}

inline std::string json_text(const std::string& s) {
  std::string out = "\"";
  for (char c : s) out += (c == '"' || c == '\\') ? std::string("\\") + c : std::string(1, c);
  return out + "\"";
}

//: each thread's sum of the words it read: `reps` x the words of the units `base + i`, i = tid mod 512, i < `slice`; OWN, a
//: CTA's own slice (base `b * slice`), else every CTA the table's first `slice` units
inline std::string sums_check(const Device& d, uint64_t slice, int own, int reps, int ctas) {
  std::vector<uint32_t> got(ctas * kThreads);
  CK(cudaMemcpy(got.data(), d.sums, got.size() * 4, cudaMemcpyDeviceToHost));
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
}

//: the destination's units against their index's words (a write) or the source's, which are the same (a copy)
inline std::string table_check(const Device& d, uint64_t units) {
  std::vector<uint4> got(units);
  CK(cudaMemcpy(got.data(), d.dst, units * 16, cudaMemcpyDeviceToHost));
  long long wrong = 0;
  for (uint64_t e = 0; e < units; ++e)
    wrong += got[e].x != word_of(4 * e) || got[e].y != word_of(4 * e + 1) || got[e].z != word_of(4 * e + 2) ||
             got[e].w != word_of(4 * e + 3);
  return counted(wrong, static_cast<long long>(units), "units written");
}

}  // namespace probes
