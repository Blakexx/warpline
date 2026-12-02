// probes/common/program.cuh -- THE PROBE PROGRAM an architecture's descriptor is (docs/specs/floor/floor.md#the-probes): `run<D>` checks
// the descriptor `D` answers every fact of the list (`unanswered`, at compile time: `Unanswered`), then on the card measures each fact in
// the descriptor's order by its primitives, and writes the card's table, `warpline-rates/1`: every row and cost whose check
// is exact, and the facts the card states of itself (`facts`, each with what measured it).
//
//   <arch>.bin rates.json COMMIT   # every row and cost; one whose check fails is not written and the program exits 1
//
// COMMIT is the probe's: the warpline commit this program was built from (a consumer's pin of warpline), written as the
// table's `source` with the card's name (`{"kind": "measured", "card": ..., "probe": COMMIT}`, docs/specs/floor/floor.md#the-rates).
#pragma once
#include <cstring>
#include <string>
#include <string_view>

#include "atomic.cuh"
#include "attribute.cuh"
#include "core.cuh"
#include "descriptor.cuh"
#include "instruction.cuh"
#include "port.cuh"
#include "reduce.cuh"
#include "scatter.cuh"
#include "shared.cuh"
#include "stream.cuh"
#include "wgmma.cuh"

namespace probes {

//: a descriptor's program: its file, and the compute capability whose cards it runs on (`minor` -1: any of the major)
struct Program {
  std::string_view file;
  int major, minor;
};

//: THE DESCRIPTOR'S REFUSAL: instantiated at `unanswered(D)`, so the compiler's message names the fact by its index
//: (`Unanswered<16>`: kFacts[16], "hbm.read"; past kFactCount, the answer kFactCount less that names no fact of the list)
template <int Fact>
struct Unanswered {
  static_assert(Fact < 0, "the descriptor leaves a fact of the facts list (probes/common/facts.cuh) unanswered or answers it "
                          "twice, or answers a fact the list does not hold: Unanswered<I> names it");
  static constexpr bool none = true;
};

//: a result's runs, as a JSON list's items
inline std::string runs_text(const std::vector<double>& runs) {
  std::string out;
  for (double x : runs) out += (out.empty() ? "" : ", ") + std::to_string(x);
  return out;
}

//: a swept result's count taken, its plateau and its every count (`value`, the result's measure: a rate in its canonical
//: unit, or cycles), as JSON members; a row's count with the EVIDENCE of its clock: the SM clock its taken launch ran at and
//: its rate a cycle an SM there (`per_cycle`), what a card's recording at a second clock reconciles a scope by; none for a
//: result that was not swept
template <class R>
std::string sweep_text(const R& r, const char* value, bool device = false) {
  if (r.sweep.empty()) return "";
  std::string points;
  for (const Point& p : r.sweep) {
    char head[300], nvml[110] = "";
    if (p.nvml_mhz > 0) std::snprintf(nvml, sizeof nvml, ", \"nvml_sm_ghz\": %.4f", p.nvml_mhz / 1000.0);
    //: where the cycle counter undercounted, the clock written is the card's and the counter's own reading is kept beside it
    if (p.counter_ghz > 0) std::snprintf(nvml + std::strlen(nvml), sizeof nvml - std::strlen(nvml), ", \"counter_ghz\": %.4f", p.counter_ghz);
    if (p.clock > 0)
      std::snprintf(head, sizeof head, "{\"in_flight\": %d, \"%s\": %.6g, \"clock_ghz\": %.4f%s, \"per_cycle\": %.6g",
                    p.in_flight, value, p.value, p.clock, nvml, device ? p.value / (p.clock * p.sms) : p.value);
    else
      std::snprintf(head, sizeof head, "{\"in_flight\": %d, \"%s\": %.6g", p.in_flight, value, p.value);
    points += (points.empty() ? "" : ",\n    ") + std::string(head) + ", \"runs\": [" + runs_text(p.runs) + "]}";
  }
  return "\n   \"in_flight\": " + std::to_string(r.in_flight) + ", \"plateau\": " + (r.plateau ? "true" : "false") +
         (r.limit.empty() ? "" : ", \"limit\": " + json_text(r.limit)) + ", \"sweep\": [" + points + "],";
}

//: WHETHER A RESULT IS VALID, as the recording says it (`"valid"`): its exact check held and, where it was swept, its sweep
//: reached its plateau or its resource's limit (`limit`); else `"invalid"` says which. A card's writer rejects an invalid one (docs/specs/floor/floor.md#the-probes)
template <class R>
std::string valid_text(const R& r) {
  const bool plateau = r.sweep.empty() || r.plateau || !r.limit.empty();
  if (r.ok && plateau) return " \"valid\": true,";
  return std::string(" \"valid\": false, \"invalid\": ") +
         json_text(r.ok ? std::string("the sweep of the work in flight reached no plateau") : "its check failed: " + r.check) + ",";
}

//: THE TABLE a run writes at `path` (`warpline-rates/2`): every row and cost, each stating whether it is valid (`valid_text`),
//: each row's rate in its stream's canonical unit and no clock (a swept one with its sweep, the clocks it ran at its
//: evidence), and the facts the card states of itself; 0 where every row and cost passed its check, 1 where one did not
//: (written, invalid), 2 where no row did or the table cannot be written. Needs no card: a test writes a table of its own
inline int write_table(const char* path, const Device& d, const std::string& commit, const std::string& file) {
  bool all = true, any = false;
  for (const Cost& c : d.costs) all = all && c.ok;
  for (const Row& r : d.measures) all = all && r.ok;
  for (const Row& r : d.rows) {
    all = all && r.ok;
    any = any || r.ok;
  }
  FILE* f = std::fopen(path, "w");
  if (!f || !any) {
    std::fprintf(stderr, "rates: %s\n", f ? "no row passed its check" : "cannot write the table");
    return 2;
  }
  std::fprintf(f, "{\"format\": \"warpline-rates/2\", \"device\": %s, \"sms\": %d,\n \"source\": {\"kind\": \"measured\", \"card\": %s, \"probe\": %s},\n \"about\": %s,\n \"rows\": [",
               json_text(d.name).c_str(), d.sms, json_text(d.name).c_str(), json_text(commit).c_str(),
               json_text(file + ": a row's rate is in its stream's canonical unit (an SM's own a cycle an SM, the device's a "
                                "nanosecond, its SMs at once; no clock), the best of its sweep of the work in flight "
                                "(in_flight, the count taken; sweep, every count's, each with the SM clock its taken launch "
                                "ran at and its rate a cycle an SM there, per_cycle), each count the best of " +
                         std::to_string(kRepeats) +
                         " launches after a warm-up, a CTA an SM; plateau, the best count below the sweep's largest or "
                         "the largest's worst run within " + std::to_string(static_cast<int>(kPlateau * 100)) +
                         "% of the best run of any smaller count (an SM's own sweep whose counts' clocks differ by a throttle, in the rate a cycle too); a cost the least of " + std::to_string(kRepeats) +
                         " measurements after a warm-up (a cost of a rate swept as a row, its least count taken)").c_str());
  bool first = true;
  for (const Row& r : d.rows) {
    std::fprintf(f, "%s\n  {\"stream\": \"%s\"%s,%s \"rate\": %.6g, \"sms\": %d, \"runs\": [%s],%s\n   \"probe\": %s, \"check\": %s}",
                 first ? "" : ",", r.stream.c_str(), r.extra.c_str(), valid_text(r).c_str(), r.rate, r.sms, runs_text(r.runs).c_str(),
                 sweep_text(r, "rate", device_scope(r.stream)).c_str(), json_text(r.probe).c_str(),
                 json_text(r.check).c_str());
    first = false;
  }
  std::fprintf(f, "]");
  first = true;
  for (const Cost& c : d.costs) {
    std::fprintf(f, "%s\n  {\"cost\": \"%s\"%s,%s \"cycles\": %.6g, \"runs\": [%s],%s\n   \"probe\": %s, \"check\": %s}",
                 first ? ",\n \"costs\": [" : ",", c.name.c_str(), c.extra.c_str(), valid_text(c).c_str(), c.cycles, runs_text(c.runs).c_str(),
                 sweep_text(c, "cycles").c_str(), json_text(c.probe).c_str(), json_text(c.check).c_str());
    first = false;
  }
  std::fprintf(f, "%s", first ? "" : "]");
  first = true;
  for (const Row& r : d.measures) {
    std::fprintf(f, "%s\n  {\"measure\": \"%s\"%s,%s \"rate\": %.6g, \"sms\": %d, \"runs\": [%s],%s\n   \"probe\": %s, \"check\": %s}",
                 first ? ",\n \"measures\": [" : ",", r.stream.c_str(), r.extra.c_str(), valid_text(r).c_str(), r.rate, r.sms,
                 runs_text(r.runs).c_str(), sweep_text(r, "rate", device_scope(r.stream)).c_str(), json_text(r.probe).c_str(),
                 json_text(r.check).c_str());
    first = false;
  }
  std::fprintf(f, "%s", first ? "" : "]");
  first = true;
  for (const Fact& x : d.facts) {
    std::fprintf(f, "%s\n  %s: {\"value\": %lld, \"measured_by\": %s}", first ? ",\n \"facts\": {" : ",",
                 json_text(x.name).c_str(), x.value, json_text(x.measured_by).c_str());
    first = false;
  }
  std::fprintf(f, "%s}\n", first ? "" : "}");
  std::fclose(f);
  std::printf("wrote %s: %zu rows, %zu costs, %zu measures, %zu facts\n", path, d.rows.size(), d.costs.size(), d.measures.size(), d.facts.size());
  return all ? 0 : 1;
}

template <const auto& D>
int run(int argc, char** argv, Program program) {
  static_assert(Unanswered<unanswered(D)>::none);
  if (argc != 3 || !argv[2][0]) {
    std::fprintf(stderr, "usage: %s OUT.json COMMIT (the warpline commit this probe was built from)\n", argv[0]);
    return 2;
  }
  const std::string commit = argv[2], file(program.file);
  Device d;
  CK(cudaGetDeviceProperties(&d.prop, 0));
  if (d.prop.major != program.major || (program.minor >= 0 && d.prop.minor != program.minor)) {
    std::fprintf(stderr, "%s measures cards of compute capability %d.%s; this card is %d.%d\n", file.c_str(), program.major,
                 program.minor >= 0 ? std::to_string(program.minor).c_str() : "x", d.prop.major, d.prop.minor);
    return 2;
  }
  CK(cudaDeviceGetAttribute(&d.sms, cudaDevAttrMultiProcessorCount, 0));
  CK(cudaDeviceGetAttribute(&d.l2, cudaDevAttrL2CacheSize, 0));
  d.name = d.prop.name;
  d.measured_by = file + " at " + commit;
  const int S = d.sms;
  CK(cudaMalloc(&d.spans, S * sizeof(Span)));
  CK(cudaMalloc(&d.src, kUnits * 16));
  CK(cudaMalloc(&d.dst, kUnits * 16));
  CK(cudaMalloc(&d.sums, S * kThreads * 4));
  CK(cudaMalloc(&d.outf, S * kThreads * kOutFloats * 4));
  CK(cudaMalloc(&d.outi, S * kThreads * 16 * 4));
  fill<<<S * 4, 256>>>(d.src, kUnits);
  CK(cudaDeviceSynchronize());

  //: THE PROFILER'S RUN (`WARPLINE_PROBE_COUNTERS=1`, scatter.cuh): only the scattered reads, one launch a (read size, grain), no table
  if (counters_mode()) {
    for (const Answer& a : D)
      if (a.fact == "hbm.scatter")
        for (int i = 0; i < a.count; ++i) a.by[i].run(d, a.fact, a.by[i]);
    return 0;
  }
  for (const Answer& a : D) {
    if (!a.count)
      std::printf("not measurable here: %.*s: %.*s\n", static_cast<int>(a.fact.size()), a.fact.data(),
                  static_cast<int>(a.why.size()), a.why.data());
    for (int i = 0; i < a.count; ++i) a.by[i].run(d, a.fact, a.by[i]);
  }

  return write_table(argv[1], d, commit, file);
}

}  // namespace probes
