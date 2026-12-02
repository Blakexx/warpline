// probes/record/table_test.cu -- THE TABLE A PROBE WRITES, with no card (docs/specs/floor/floor.md#the-probes): the sweeps of
// `probes/common/core.cuh` over made-up counts (no launch: each count's result is given), written by the program's own
// writer (`write_table`), for `test_record_card.py` to read as the card's writer does. The rows and costs:
//   hbm.read                     2, 4, 8 in flight, best at 4 and 8 alike: a plateau
//   l2.shared 131072             2, 4, 8, 16, 16 not run (as a trip the footprint does not hold), best at 4: a plateau
//   tensor m16n8k16 f16.f32      2, 4, 8, still rising at 8 past the runs' noise: no plateau
//   issue                        2, 4, 8, 8 above 4 by less than 4's runs reach: a plateau
//   shared.read                  1, 2, 3, 6, the check of 3 failed: written invalid (the table's status 1)
//   global.reduce v2 spread      4, 8, 16, still falling at 16: no plateau
//   shared.write                 2, 4, 8 to a register limit, still rising at 8: no plateau, written at its limit (valid)
//   issue.float                  2, 4, 8; the count of 2 read by a cycle counter at 0.56 of the card's clock: its clock the card's, the counter's beside it
//   hbm.write                    2, 4, 8, 16 flat within noise, 8 below 4 and 16 above it by less than 4's runs reach: a plateau (the largest is
//                                judged against every smaller count, not only the one before it)
//   issue.int                    2, 4, 8 at one rate a cycle (0.125) but clocks 1.77, 1.725, 1.80 (a throttle): a plateau in the rate a cycle
//   issue.rise                   2, 4, 8 rising in the rate a cycle (0.3, 0.4, 0.5) at those clocks, to a register limit: no plateau, valid at its limit
//   measures: hbm.scatter 16 B at grain 32, 4, 8, 16, best at 4 (a plateau); l2.atomic atom 32 lanes, 1 counter, 66 SMs, 2, 4, 8, best at 4 (a plateau)
//
//   table_test.bin OUT.json
#include "probes/common/program.cuh"

namespace {

using namespace probes;

//: a made-up count's row: its rate, its runs the rate and one `spread` below it, its check exact but where not `ok`
Row row(std::string stream, std::string extra, double rate, double spread, bool ok = true) {
  Row r{std::move(stream), std::move(extra), "made up", ok ? "exact: 1 made up" : "1 of 1 made up differ"};
  r.rate = rate;
  r.runs = {rate * (1 - spread), rate};
  r.clock = 1.9;
  r.nvml_mhz = 1900;
  r.sms = 132;
  r.ok = ok;
  return r;
}

//: a count whose cycle counter undercounted (a light load): `raw` its rate a cycle at the counter's clock `counter` (GHz), the card
//: reporting 1.9; settled as `measure` settles it
Row light(std::string stream, double raw, double counter) {
  Row r = row(std::move(stream), "", raw, 0.001);
  std::vector<double> per_cycle{raw * 0.999, raw}, clocks{counter, counter};
  const auto [clock, own] = settle_clock(per_cycle, clocks, 1900);
  r.runs = per_cycle;
  r.rate = per_cycle[1];
  r.clock = clock;
  r.counter_ghz = own;
  return r;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s OUT.json\n", argv[0]);
    return 2;
  }
  Device d;
  d.name = "NVIDIA H100 80GB HBM3";
  d.sms = 132;
  const auto rate = [](auto n, double v2, double v4, double v8) {
    constexpr int N = decltype(n)::value;
    return N == 2 ? v2 : N == 4 ? v4 : v8;
  };
  d.rows.push_back(*sweep<2, 4, 8>([&](auto n) -> std::optional<Row> {
    return row("hbm.read", "", rate(n, 10.0, 12.0, 12.0), 0.002);
  }));
  d.rows.push_back(*sweep<2, 4, 8, 16>([&](auto n) -> std::optional<Row> {
    if (decltype(n)::value == 16) return std::nullopt;
    return row("l2.shared", ", \"footprint\": 131072", rate(n, 40.0, 62.0, 61.0), 0.01);
  }));
  d.rows.push_back(*sweep<2, 4, 8>([&](auto n) -> std::optional<Row> {
    return row("tensor", ", \"shape\": \"m16n8k16\", \"dtype\": \"f16.f32\"", rate(n, 0.3, 0.53, 0.6), 0.001);
  }));
  d.rows.push_back(*sweep<2, 4, 8>([&](auto n) -> std::optional<Row> {
    return row("issue", "", rate(n, 2.0, 3.1, 3.15), 0.03);
  }));
  d.rows.push_back(*sweep<1, 2, 3, 6>([&](auto n) -> std::optional<Row> {
    return row("shared.read", "", 100.0 + decltype(n)::value, 0.001, decltype(n)::value != 3);
  }));
  d.costs.push_back(*sweep_cost<4, 8, 16>([&](auto n) -> std::optional<Cost> {
    constexpr int N = decltype(n)::value;
    const double cycles = N == 4 ? 13.0 : N == 8 ? 12.3 : 11.5;
    Cost c{"global.reduce", ", \"op\": \"red.global.add.v2.f32\", \"rows\": \"spread\"", "made up", "exact: 1 made up"};
    c.cycles = cycles;
    c.runs = {cycles, cycles * 1.001};
    c.ok = true;
    return c;
  }));
  d.measures.push_back(*sweep<4, 8, 16>([&](auto n) -> std::optional<Row> {
    return row("hbm.scatter", ", \"read_bytes\": 16, \"grain\": 32, \"grain_read_back\": 32", rate(n, 700.0, 910.0, 905.0), 0.002);
  }));
  d.measures.push_back(*sweep<2, 4, 8>([&](auto n) -> std::optional<Row> {
    Row r = row("l2.atomic", ", \"op\": \"atom.global.add.u32\", \"lanes\": 32, \"counters\": 1", rate(n, 1.5, 1.6, 1.6), 0.002);
    r.sms = 66;
    return r;
  }));
  d.rows.push_back(*sweep_to_limit<2, 4, 8>([&](auto n) -> std::optional<Row> {
    return row("shared.write", "", rate(n, 0.3, 0.5, 0.7), 0.001);
  }));
  d.rows.push_back(*sweep<2, 4, 8>([&](auto n) -> std::optional<Row> {
    if (decltype(n)::value == 2) return light("issue.float", 0.84, 1.9 * 0.56);
    return row("issue.float", "", 0.47, 0.001);
  }));
  d.rows.push_back(*sweep<2, 4, 8, 16>([&](auto n) -> std::optional<Row> {
    constexpr int N = decltype(n)::value;
    return row("hbm.write", "", N == 2 ? 10.0 : N == 4 ? 10.1 : N == 8 ? 9.9 : 10.11, 0.003);
  }));
  const auto throttled = [&](std::string stream, double v2, double v4, double v8, auto sweeping) {
    return *sweeping([&](auto n) -> std::optional<Row> {
      constexpr int N = decltype(n)::value;
      Row r = row(stream, "", rate(n, v2, v4, v8), 0.0005);
      r.clock = N == 2 ? 1.77 : N == 4 ? 1.725 : 1.80;
      r.nvml_mhz = r.clock * 1000;  // the card throttled: its own clock says so too
      return r;
    });
  };
  d.rows.push_back(throttled("issue.int", 0.125, 0.125, 0.125, [](auto each) { return sweep<2, 4, 8>(each); }));
  //: (to a register limit, so the table has no invalid row beside the three the tests name)
  d.rows.push_back(throttled("issue.rise", 0.3, 0.4, 0.5, [](auto each) { return sweep_to_limit<2, 4, 8>(each); }));
  d.facts.push_back({"sm_count", "made up", 132});
  return write_table(argv[1], d, "0123456789abcdef", "probes/record/table_test.cu");
}
