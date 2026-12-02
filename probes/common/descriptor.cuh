// probes/common/descriptor.cuh -- AN ARCHITECTURE'S DESCRIPTOR (docs/specs/floor/floor.md#the-probes): what `probes/<arch>.cu` states, a
// constant array of answers, one a fact of warpline's facts list (`facts.cuh`, the schema's): the fact MEASURED by one or
// more of the primitives this directory holds, each a function reference with its parameters (`Measure`), or NOT MEASURABLE
// on the architecture, with why (`not_measurable`). `answered` is what the program's `static_assert` holds a descriptor to:
// every fact of the list answered exactly once, and no answer naming a fact the list does not hold.
//
//   constexpr probes::Answer kSm90a[] = {
//       {"hbm.read", probes::global_stream(probes::Global::read)},
//       {"tensor", probes::mma_rate(), probes::wgmma_rate(8), probes::wgmma_rate(64)},
//       {"regs_per_thread", probes::not_measurable("no runtime attribute states it ...")},
//       ...};
#pragma once
#include <cstddef>
#include <string_view>

#include "facts.cuh"

namespace probes {

struct Device;

//: a primitive with its parameters: the function that measures (the fact it answers, and this measure, its parameters `a`,
//: `b` and `text`), on the card the program runs on
struct Measure {
  void (*run)(Device&, std::string_view fact, const Measure&) = nullptr;
  long long a = 0, b = 0;
  std::string_view text{};
};

//: why a fact is not measured on the architecture
struct Unmeasured {
  std::string_view why;
};

constexpr Unmeasured not_measurable(std::string_view why) { return {why}; }

//: the most measures one fact takes
constexpr int kMeasures = 12;

//: AN ANSWER: a fact and the measures of it, or why it is not measurable
struct Answer {
  std::string_view fact;
  Measure by[kMeasures];
  int count;
  std::string_view why;

  template <class... M>
  constexpr Answer(std::string_view f, M... m) : fact(f), by{m...}, count(sizeof...(M)), why() {
    static_assert(sizeof...(M) >= 1 && sizeof...(M) <= kMeasures, "an answer measures its fact 1 to kMeasures times");
  }
  constexpr Answer(std::string_view f, Unmeasured u) : fact(f), by{}, count(0), why(u.why) {}
};

//: THE DESCRIPTOR'S CHECK: -1 where every fact of the list is answered exactly once and every answer names a fact of the
//: list; else the first fact unanswered or answered twice (its index in `kFacts`), or kFactCount + the index of the first
//: answer that names no fact of the list
template <std::size_t N>
constexpr int unanswered(const Answer (&d)[N]) {
  for (int f = 0; f < kFactCount; ++f) {
    int n = 0;
    for (std::size_t i = 0; i < N; ++i) n += d[i].fact == kFacts[f];
    if (n != 1) return f;
  }
  for (std::size_t i = 0; i < N; ++i) {
    bool known = false;
    for (int f = 0; f < kFactCount; ++f) known = known || d[i].fact == kFacts[f];
    if (!known) return kFactCount + static_cast<int>(i);
  }
  return -1;
}

}  // namespace probes
