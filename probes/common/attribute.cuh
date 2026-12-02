// probes/common/attribute.cuh -- A FACT THE CARD STATES OF ITSELF (docs/specs/facts/hardware-facts.md): a runtime attribute read on the card the
// program runs on (`cudaDeviceGetAttribute`), written as the fact's value, measured by the program at its commit. `attribute`
// names the attribute as the runtime spells it (one of `kAttributes`: a name it does not hold does not compile);
// `compute_capability` is the card's, as `cc` spells it (major x 100 + minor x 10).
#pragma once
#include <string_view>

#include "core.cuh"
#include "descriptor.cuh"

namespace probes {

struct NamedAttribute {
  std::string_view name;
  cudaDeviceAttr attribute;
};

//: the attributes a descriptor may read, by the runtime's names
constexpr NamedAttribute kAttributes[] = {
    {"cudaDevAttrWarpSize", cudaDevAttrWarpSize},
    {"cudaDevAttrMaxRegistersPerBlock", cudaDevAttrMaxRegistersPerBlock},
    {"cudaDevAttrMaxRegistersPerMultiprocessor", cudaDevAttrMaxRegistersPerMultiprocessor},
    {"cudaDevAttrMaxThreadsPerBlock", cudaDevAttrMaxThreadsPerBlock},
    {"cudaDevAttrMaxThreadsPerMultiProcessor", cudaDevAttrMaxThreadsPerMultiProcessor},
    {"cudaDevAttrMaxBlocksPerMultiprocessor", cudaDevAttrMaxBlocksPerMultiprocessor},
    {"cudaDevAttrMaxSharedMemoryPerMultiprocessor", cudaDevAttrMaxSharedMemoryPerMultiprocessor},
    {"cudaDevAttrMaxSharedMemoryPerBlockOptin", cudaDevAttrMaxSharedMemoryPerBlockOptin},
    {"cudaDevAttrMultiProcessorCount", cudaDevAttrMultiProcessorCount},
    {"cudaDevAttrL2CacheSize", cudaDevAttrL2CacheSize},
};

constexpr int attribute_index(std::string_view name) {
  for (int i = 0; i < static_cast<int>(sizeof(kAttributes) / sizeof(kAttributes[0])); ++i)
    if (kAttributes[i].name == name) return i;
  throw "attribute: no such attribute in kAttributes";
}

inline void attribute_run(Device& d, std::string_view fact, const Measure& m) {
  int value = 0;
  CK(cudaDeviceGetAttribute(&value, kAttributes[m.a].attribute, 0));
  d.facts.push_back({std::string(fact), d.measured_by + ": " + std::string(m.text) + " on the card", value});
}

//: the runtime attribute `name` (`cudaDevAttr...`), the fact's value
constexpr Measure attribute(std::string_view name) { return {&attribute_run, attribute_index(name), 0, name}; }

inline void compute_capability_run(Device& d, std::string_view fact, const Measure&) {
  d.facts.push_back({std::string(fact), d.measured_by + ": cudaDevAttrComputeCapabilityMajor x 100 + "
                                                        "cudaDevAttrComputeCapabilityMinor x 10 on the card",
                     d.prop.major * 100 + d.prop.minor * 10});
}

//: the card's compute capability, major x 100 + minor x 10
constexpr Measure compute_capability() { return {&compute_capability_run}; }

}  // namespace probes
