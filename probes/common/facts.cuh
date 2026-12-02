// probes/common/facts.cuh -- WARPLINE'S FACTS LIST as a descriptor answers it (docs/specs/facts/hardware-facts.md): every fact the schema names
// (`warpline/facts/schema.json`), in its order: an architecture's facts, a card's, the rates' streams and the costs.
// `//:test_probes` holds this list to the schema's, so a fact the schema gains is a fact every descriptor must answer.
#pragma once
#include <string_view>

namespace probes {

constexpr std::string_view kFacts[] = {
    // an architecture's
    "cc", "warp_size", "schedulers_per_sm", "regs_per_thread", "regs_per_cta", "regs_per_sm", "max_threads_per_cta",
    "max_threads_per_sm", "max_ctas_per_sm", "smem_per_sm", "smem_per_cta_optin", "shared_banks", "shared_bank_bytes",
    "warpgroup_warps",
    // a card's
    "sm_count", "l2_bytes",
    // the rates' streams
    "hbm.read", "hbm.write", "hbm", "l2.own", "l2.shared", "shared.read", "shared.write", "shared", "tensor", "issue",
    // the rates' costs
    "shared.port", "global.reduce",
    // the measures (no floor prices them yet)
    "hbm.scatter", "l2.atomic",
};

constexpr int kFactCount = static_cast<int>(sizeof(kFacts) / sizeof(kFacts[0]));

}  // namespace probes
