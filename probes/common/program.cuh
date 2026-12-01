// probes/common/program.cuh -- THE PROBE PROGRAM an architecture's descriptor is (docs/floor.md#the-probes): `run<D>` checks
// the descriptor `D` answers every fact of the list (`unanswered`, at compile time: `Unanswered`), then on the card measures each fact in
// the descriptor's order by its primitives, and writes the card's table, `warpline-rates/1`: every row and cost whose check
// is exact, and the facts the card states of itself (`facts`, each with what measured it).
//
//   <arch>.bin rates.json COMMIT   # every row and cost; one whose check fails is not written and the program exits 1
//
// COMMIT is the probe's: the warpline commit this program was built from (a consumer's pin of warpline), written as the
// table's `source` with the card's name (`{"kind": "measured", "card": ..., "probe": COMMIT}`, docs/floor.md#the-rates).
#pragma once
#include <string>
#include <string_view>

#include "attribute.cuh"
#include "core.cuh"
#include "descriptor.cuh"
#include "instruction.cuh"
#include "port.cuh"
#include "reduce.cuh"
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

template <const auto& D>
int run(int argc, char** argv, Program program) {
  static_assert(Unanswered<unanswered(D)>::none);
  if (argc != 3 || !argv[2][0]) {
    std::fprintf(stderr, "usage: %s OUT.json COMMIT (the warpline commit this probe was built from)\n", argv[0]);
    return 2;
  }
  const char* path = argv[1];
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
  CK(cudaMalloc(&d.outf, S * kThreads * 64 * 4));
  CK(cudaMalloc(&d.outi, S * kThreads * 8 * 4));
  fill<<<S * 4, 256>>>(d.src, kUnits);
  CK(cudaDeviceSynchronize());

  for (const Answer& a : D) {
    if (!a.count)
      std::printf("not measurable here: %.*s: %.*s\n", static_cast<int>(a.fact.size()), a.fact.data(),
                  static_cast<int>(a.why.size()), a.why.data());
    for (int i = 0; i < a.count; ++i) a.by[i].run(d, a.fact, a.by[i]);
  }

  bool all = true;
  for (const Cost& c : d.costs) all = all && c.ok;
  std::vector<double> clocks;
  for (const Row& r : d.rows) {
    all = all && r.ok;
    if (r.ok) clocks.push_back(r.clock);
  }
  std::sort(clocks.begin(), clocks.end());
  FILE* f = std::fopen(path, "w");
  if (!f || clocks.empty()) {
    std::fprintf(stderr, "rates: %s\n", f ? "no row passed its check" : "cannot write the table");
    return 2;
  }
  std::fprintf(f, "{\"format\": \"warpline-rates/1\", \"device\": %s, \"sms\": %d, \"clock_ghz\": %.4f,\n \"source\": {\"kind\": \"measured\", \"card\": %s, \"probe\": %s},\n \"about\": %s,\n \"rows\": [",
               json_text(d.name).c_str(), S, clocks.back(), json_text(d.name).c_str(), json_text(commit).c_str(),
               json_text(file + ": a row's rate is the best of " + std::to_string(kRepeats) +
                         " launches, a CTA an SM, at its own clock; clock_ghz the highest clock a row ran at").c_str());
  bool first = true;
  for (const Row& r : d.rows) {
    if (!r.ok) continue;
    std::string runs;
    for (double x : r.runs) runs += (runs.empty() ? "" : ", ") + std::to_string(x);
    std::fprintf(f, "%s\n  {\"stream\": \"%s\"%s, \"rate\": %.6g, \"sms\": %d, \"clock_ghz\": %.4f, \"runs\": [%s],\n   \"probe\": %s, \"check\": %s}",
                 first ? "" : ",", r.stream.c_str(), r.extra.c_str(), r.rate, r.sms, r.clock, runs.c_str(),
                 json_text(r.probe).c_str(), json_text(r.check).c_str());
    first = false;
  }
  std::fprintf(f, "]");
  first = true;
  for (const Cost& c : d.costs) {
    if (!c.ok) continue;
    std::string runs;
    for (double x : c.runs) runs += (runs.empty() ? "" : ", ") + std::to_string(x);
    std::fprintf(f, "%s\n  {\"cost\": \"%s\"%s, \"cycles\": %.6g, \"runs\": [%s],\n   \"probe\": %s, \"check\": %s}",
                 first ? ",\n \"costs\": [" : ",", c.name.c_str(), c.extra.c_str(), c.cycles, runs.c_str(),
                 json_text(c.probe).c_str(), json_text(c.check).c_str());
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
  std::printf("wrote %s: %zu rows, %zu costs, %zu facts\n", path, d.rows.size(), d.costs.size(), d.facts.size());
  return all ? 0 : 1;
}

}  // namespace probes
