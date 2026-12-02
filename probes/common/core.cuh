// probes/common/core.cuh -- WHAT EVERY PRIMITIVE SHARES (docs/specs/floor/floor.md#the-probes): the card a program runs on and the
// buffers its primitives share (`Device`), a launch's span on the nanosecond timer and the SM's cycle counter, the TIMED
// LAUNCH (`measure`: the best of kRepeats launches after a warm-up, its exact check after the last), the table's words a
// check folds, the checks' wording, and the rows, costs and facts a run writes.
//
// METHOD. A CTA an SM, 512 threads (16 warps). Each launch records, a CTA, the nanosecond timer and the SM's cycle counter at
// its start and end (after a barrier): the launch's SPAN is the last end less the first start on the timer, its CLOCK the
// CTAs' mean cycles over nanoseconds, and a launch's RATE its work over (SMs x span x clock), a cycle an SM; a row's rate is
// in its stream's CANONICAL UNIT (`device_scope`): an SM's own stream's a cycle an SM, the device's a nanosecond (that rate x
// the clock x the SMs), and the table states no clock (the floor reconciles the units at the SM clock it is asked at). THE
// TIMED LAUNCH (`measure`) is kRepeats launches after a warm-up, its rate the best of them, its other runs written beside
// it; the clock each count's taken launch ran at is written in the sweep, its evidence.
// THE SWEEP (`sweep`): a throughput row's primitive is compiled at each of several counts of the work a thread or a warp
// keeps in flight (its loads a trip, its accumulators, its chains: each count a kernel the SASS check holds), each count the
// timed launch; the row is the best count's (`in_flight`, every count's best rate and runs written beside it as `sweep`),
// the best in time (an SM's own stream's rate a cycle x the clock its launch ran at: a count whose warps idle reads a cycle
// counter that undercounts, a clock below the lock, so its rate a cycle alone flatters it).
// It reached its PLATEAU (`plateau`) where the best count is below the sweep's largest, or the largest's worst run is
// within kPlateau of the best run of any smaller count (an SM's own sweep whose counts' clocks differ by a throttle, in the
// rate a cycle too, `clocks_agree`); a card's recording refuses a row that did not (the hardware's
// peak is above it). A row is so the most the hardware did over the work in flight and the repeats: a kernel that reaches
// more refutes it. A COST is in cycles of the SM's own counter, the least of kRepeats measurements after a warm-up (what the operation takes at
// least); a cost of a rate (`global.reduce`) is swept as a row is, its least count taken. Every launch's result is checked
// exactly against the host, and a row or a cost any of whose launches' checks fails is not written.
#pragma once
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "nvml.cuh"
#include "warpline/sink.cuh"

namespace probes {

constexpr int kThreads = 512, kRepeats = 5;
//: a warpgroup's threads
constexpr int kWarpgroup = 128;
//: THE FLOATS A THREAD WRITES at most: the tensor loop's 60 accumulators of 4 (`mma_loop<60, 128>`, a warpgroup's CTA)
constexpr int kOutFloats = 240;
//: THE PLATEAU: a sweep's largest count of the work in flight gained no more than this over the count before it (its worst
//: run over the other's best run)
constexpr double kPlateau = 0.01;
//: THE LIGHT LOAD'S CLOCK: a launch whose cycle counter reads below this fraction of the card's own reported SM clock (NVML's,
//: sampled while it ran) is one the counter undercounts (the H100's `mma.sync` at 2 accumulators read 0.56 of the clock it ran
//: at, at every lock, the same launches' work a nanosecond sound), and its clock is the card's: its rate a cycle the work a
//: nanosecond over NVML's clock (docs/specs/probes/clocks.md#light-load). A heavy launch under a power cap reads within a few
//: percent of the card's, and keeps its own reading
constexpr double kUndercount = 0.8;
//: the counts of a sweep whose clocks are within this of the fastest's ran at one clock but for a throttle (`clocks_agree`)
constexpr double kThrottle = 0.9;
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

//: a count of the work in flight a sweep measured at: its value (a rate in its canonical unit, or a cost's cycles), its
//: launch's clock, the SMs it ran on, every run's
//: and the SM clock NVML reported while its launches ran (`nvml_mhz`, MHz; 0: none)
struct Point {
  int in_flight = 0;
  double value = 0, clock = 0;
  std::vector<double> runs;
  int sms = 0;
  double nvml_mhz = 0;
  //: the cycle counter's own clock (GHz) where it undercounted and the count's `clock` is the card's (`settle_clock`); 0: not
  double counter_ghz = 0;
};

//: whether a stream is the DEVICE's (HBM's and the L2's, the facts' schema's scopes): its
//: rate a nanosecond, every SM at once; else an SM's own, its rate a cycle an SM (the facts' schema's scopes)
inline bool device_scope(const std::string& stream) { return stream.rfind("hbm", 0) == 0 || stream.rfind("l2", 0) == 0; }

//: a row: a stream's rate in its scope's canonical unit (`device_scope`: work a nanosecond, every SM at once; else work a
//: cycle an SM) (its `extra` the key it is priced by), every run's, the clock its taken launch ran at (the measurement's,
//: written in its sweep, never as the row's), its check; a swept row's count taken (`in_flight`), its sweep's every count,
//: and whether the sweep reached its plateau
struct Row {
  std::string stream, extra, probe, check;
  int sms = 0;
  double rate = 0, clock = 0;
  //: the card's own reported SM clock (NVML's, the mean of its readings, MHz) while the timed launches ran, beside the probe's
  //: `clock` (docs/specs/probes/clocks.md#light-load); 0 where NVML gave none
  double nvml_mhz = 0;
  //: the cycle counter's own reading of the clock (GHz) where it undercounted and `clock` is the card's (`settle_clock`); 0: not
  double counter_ghz = 0;
  std::vector<double> runs;
  bool ok = false;
  int in_flight = 0;
  bool plateau = false;
  //: the resource whose limit the sweep's largest count is (`sweep_to_limit`), where the sweep was still rising there
  std::string limit;
  std::vector<Point> sweep;
  double clock_of() const { return clock; }
  int sms_of() const { return sms; }
  double nvml_of() const { return nvml_mhz; }
  double counter_of() const { return counter_ghz; }
};

//: a cost: one operation's cycles, the least of kRepeats measurements (what the operation takes at least), every one's
//: beside it, its check; a swept cost's as a row's
struct Cost {
  std::string name, extra, probe, check;
  double cycles = 0;
  std::vector<double> runs;
  bool ok = false;
  int in_flight = 0;
  bool plateau = false;
  std::string limit;
  std::vector<Point> sweep;
  //: a cost's cycles are its SM's own: no clock is written beside it
  double clock_of() const { return 0; }
  int sms_of() const { return 0; }
  double nvml_of() const { return 0; }
  double counter_of() const { return 0; }
};

//: a fact the card states of itself (a runtime attribute): its value and what read it
struct Fact {
  std::string name, measured_by;
  long long value = 0;
};

//: THE CARD a program runs on, the buffers its primitives share (the 1 GiB source table, filled with `word_of`'s words, and a
//: destination as large; a word a thread of every CTA; `kOutFloats` floats and 16 words a thread), and what the run writes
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
  //: the MEASURES (the schema's `measures`: facts no floor prices yet), each a row of its own: a stream's rate in a placement, keyed
  std::vector<Row> measures;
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

//: the one sampler of the card's own SM clock a program shares (device 0: the program measures the current device)
inline NvmlClock& nvml_clock() {
  static NvmlClock card(0);
  return card;
}

//: THE TIMED LAUNCH: kRepeats launches after a warm-up: the best rate in the stream's canonical unit (a device's stream's
//: work a nanosecond, the launch's CTAs at once: its rate a cycle an SM x its clock x its CTAs), every run's, the clock of
//: the best; `check()` after the last
//: THE CLOCK OF A LAUNCH'S RUNS, settled against the card's own: `per_cycle[i]` and `clocks[i]` (GHz) are run i's rate a cycle
//: and the clock its cycle counter read; `card_mhz` NVML's mean clock while they ran (0: none). Where the counter's mean is
//: below `kUndercount` of the card's it undercounted: each run's rate a cycle is its work a nanosecond over the card's clock
//: (the rate a cycle x the counter's clock, over the card's) and the clock the card's. Returns the clock written beside the
//: row, and the counter's own (0 where it is the clock written); `per_cycle` is rewritten
inline std::pair<double, double> settle_clock(std::vector<double>& per_cycle, const std::vector<double>& clocks, double card_mhz) {
  double mean = 0;
  for (double c : clocks) mean += c / static_cast<double>(clocks.size());
  const double card = card_mhz / 1000.0;
  if (card <= 0 || mean >= kUndercount * card) return {mean, 0.0};
  for (size_t i = 0; i < per_cycle.size(); ++i) per_cycle[i] *= clocks[i] / card;
  return {card, mean};
}

//: THE TIMED LAUNCH: kRepeats launches after a warm-up: the best rate in the stream's canonical unit (a device's stream's
//: work a nanosecond, the launch's CTAs at once: its rate a cycle an SM x its clock x its CTAs), every run's, the clock of
//: the best (`settle_clock`: the card's where the cycle counter undercounted); `check()` after the last
template <class Launch, class Check>
Row measure(const Device& d, int ctas, double work, Row row, Launch launch, Check check) {
  const bool device = device_scope(row.stream);
  launch();
  CK(cudaDeviceSynchronize());
  NvmlClock& card = nvml_clock();
  card.start();
  std::vector<double> per_cycle, clocks;
  for (int i = 0; i < kRepeats; ++i) {
    launch();
    CK(cudaDeviceSynchronize());
    CK(cudaGetLastError());
    auto [rate, clock] = rate_of(d, ctas, work);
    per_cycle.push_back(rate);
    clocks.push_back(clock);
  }
  row.nvml_mhz = card.stop();
  //: a device's stream's rate is the work a nanosecond, which the clock cancels out of; an SM's own is settled
  const std::vector<double> raw = per_cycle;
  const auto [clock, counter] = settle_clock(per_cycle, clocks, row.nvml_mhz);
  row.counter_ghz = counter;
  for (int i = 0; i < kRepeats; ++i) {
    const double rate = device ? raw[i] * clocks[i] * ctas : per_cycle[i];
    row.runs.push_back(rate);
    if (rate > row.rate) {
      row.rate = rate;
      row.clock = counter > 0 ? clock : clocks[i];
    }
  }
  row.sms = ctas;
  row.check = check();
  row.ok = row.check.rfind("exact", 0) == 0;
  if (!row.ok) std::fprintf(stderr, "%s: %s\n", row.stream.c_str(), row.check.c_str());
  return row;
}

//: THE PLATEAU of a sweep's points (in the order of their counts, rising): the best (`higher`: the largest value, else the
//: least) is below the largest count, or the largest count's worst run is within kPlateau of the best run of any smaller
//: count (a gain the runs' own noise holds is no rise)
inline bool plateau_of(const std::vector<Point>& p, bool higher) {
  if (p.size() < 2) return false;
  size_t best = 0;
  for (size_t i = 1; i < p.size(); ++i)
    if (higher ? p[i].value > p[best].value : p[i].value < p[best].value) best = i;
  if (best + 1 < p.size()) return true;
  //: the best run of ANY smaller count (a flat curve's noise is no ordered rise: the count before the largest may sit below
  //: its neighbours)
  const std::vector<double>& last = p.back().runs;
  double before = higher ? 0 : 1e300;
  for (size_t i = 0; i + 1 < p.size(); ++i)
    for (double x : p[i].runs) before = higher ? std::max(before, x) : std::min(before, x);
  if (higher) return *std::min_element(last.begin(), last.end()) <= before * (1 + kPlateau);
  return *std::max_element(last.begin(), last.end()) >= before * (1 - kPlateau);
}

//: whether a sweep's counts ran at clocks within kThrottle of the fastest's: the card's clock moved between them (a power
//: throttle: heavy tensor rows ran 1.71 to 1.80 GHz at one lock), which the work in time follows and the work in flight does not
inline bool clocks_agree(const std::vector<Point>& p) {
  double lo = 1e300, hi = 0;
  for (const Point& x : p) {
    lo = std::min(lo, x.clock);
    hi = std::max(hi, x.clock);
  }
  return hi > 0 && lo >= kThrottle * hi;
}

//: a swept result's every count, which it takes and whether it plateaued; a count whose check failed fails the result,
//: its check the first failure's
template <class R>
void swept(R& out, std::vector<std::optional<R>>& each, double R::*value, bool higher, bool in_time = false) {
  //: IN TIME: an SM's own stream's counts compared at their work a nanosecond (the rate a cycle x the clock the launch
  //: ran at): the cycle counter of an SM whose warps idle undercounts (a count that keeps too little in flight reads a
  //: clock below the lock the others run at, and a rate a cycle above theirs), so its rate a cycle alone is no measure
  std::vector<Point> points, timed;
  const R* best = nullptr;
  const R* failed = nullptr;
  const auto score = [&](const R& r) { return (r.*value) * (in_time ? r.clock_of() : 1.0); };
  for (const auto& r : each) {
    if (!r) continue;
    points.push_back({r->in_flight, (*r).*value, r->clock_of(), r->runs, r->sms_of(), r->nvml_of(), r->counter_of()});
    std::vector<double> runs;
    for (double x : r->runs) runs.push_back(x * (in_time ? r->clock_of() : 1.0));
    timed.push_back({r->in_flight, score(*r), r->clock_of(), runs, r->sms_of(), r->nvml_of(), r->counter_of()});
    if (!r->ok && !failed) failed = &*r;
    if (!best || (higher ? score(*r) > score(*best) : score(*r) < score(*best))) best = &*r;
  }
  if (!best) return;
  out = *best;
  out.sweep = points;
  //: an SM's own stream's plateau is judged in time (the work a nanosecond); where its counts' clocks differ by a throttle the
  //: rate a cycle, which the clock cannot move, judges it as well (a rate a cycle that no count raises is the pipe's)
  out.plateau = plateau_of(timed, higher) || (in_time && clocks_agree(points) && plateau_of(points, higher));
  if (failed) {
    out.ok = false;
    out.check = failed->check;
  }
}

//: THE SWEEP of a row: `each(std::integral_constant<int, N>{})` the timed launch (`measure`) of the primitive compiled at N
//: of the work in flight, for each N of `Counts` (rising), or no row where N does not fit the card; the row the N that did
//: the most work in time (`swept`'s IN TIME: an SM's own stream's rate a cycle x its launch's clock),
//: every N's beside it (`sweep`), and whether it reached its plateau. A row that did not is written, said, and refused by a
//: card's recording
template <const char* LIMIT, int... Counts, class Each>
std::optional<Row> sweep_with(Each each) {
  std::vector<std::optional<Row>> rows;
  (rows.push_back([&] {
     std::optional<Row> r = each(std::integral_constant<int, Counts>{});
     if (r) r->in_flight = Counts;
     return r;
   }()),
   ...);
  Row out;
  const bool own = !rows.empty() && std::any_of(rows.begin(), rows.end(), [](const auto& r) {
    return r && !device_scope(r->stream);
  });
  swept(out, rows, &Row::rate, true, own);
  if (out.sweep.empty()) return std::nullopt;
  if (!out.plateau && LIMIT != nullptr && out.in_flight == out.sweep.back().in_flight) {
    out.limit = LIMIT;
    return out;
  }
  if (!out.plateau)
    std::fprintf(stderr, "%s%s: the sweep of the work in flight did not reach its plateau (best at %d of the largest %d)\n",
                 out.stream.c_str(), out.extra.c_str(), out.in_flight, out.sweep.back().in_flight);
  return out;
}

template <int... Counts, class Each>
std::optional<Row> sweep(Each each) {
  return sweep_with<nullptr, Counts...>(each);
}

//: THE SWEEP TO A RESOURCE'S LIMIT: as `sweep`, the largest count the most the resource holds (a warpgroup's registers: no
//: larger count compiles without spilling): a row still rising there is at its LIMIT (`limit`, written beside it), valid:
//: the most a kernel that keeps that many in flight does, which a larger count of the work in flight cannot raise
inline constexpr char kRegisters[] = "registers";
template <int... Counts, class Each>
std::optional<Row> sweep_to_limit(Each each) {
  return sweep_with<kRegisters, Counts...>(each);
}

//: A CHAIN'S ROW: `each(std::integral_constant<int, 1>{})` the timed launch of a primitive whose steps form one dependent
//: chain a warp (a warpgroup): one step in flight, nothing to sweep, so its one count is its plateau; the count written as
//: its sweep, the clock its launch ran at its evidence
template <class Each>
std::optional<Row> chained(Each each) {
  std::optional<Row> r = each(std::integral_constant<int, 1>{});
  if (!r) return std::nullopt;
  r->in_flight = 1;
  r->sweep = {Point{1, r->rate, r->clock, r->runs, r->sms, r->nvml_mhz, r->counter_ghz}};
  r->plateau = true;
  return r;
}

//: THE SWEEP of a cost of a rate: as a row's, the least N's cycles taken
template <int... Counts, class Each>
std::optional<Cost> sweep_cost(Each each) {
  std::vector<std::optional<Cost>> costs;
  (costs.push_back([&] {
     std::optional<Cost> c = each(std::integral_constant<int, Counts>{});
     if (c) c->in_flight = Counts;
     return c;
   }()),
   ...);
  Cost out;
  swept(out, costs, &Cost::cycles, false);
  if (out.sweep.empty()) return std::nullopt;
  if (!out.plateau)
    std::fprintf(stderr, "%s%s: the sweep of the work in flight did not reach its plateau (least at %d of the largest %d)\n",
                 out.name.c_str(), out.extra.c_str(), out.in_flight, out.sweep.back().in_flight);
  return out;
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
