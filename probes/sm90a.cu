// probes/sm90a.cu -- THE SM_90A DESCRIPTOR (docs/specs/floor/floor.md#the-probes): how a card of compute capability 9.0 (the H100) measures
// each fact of warpline's facts list, by the primitives of `probes/common/` with their parameters, or why it cannot. The
// program (`probes/common/program.cuh`) refuses to compile where a fact is left unanswered, and writes the card's table:
//
//   sm90a.bin rates.json COMMIT
#include "common/program.cuh"

namespace {

using namespace probes;

constexpr Answer kSm90a[] = {
    // an architecture's facts: the runtime's attributes where it states them
    {"cc", compute_capability()},
    {"warp_size", attribute("cudaDevAttrWarpSize")},
    {"schedulers_per_sm", not_measurable("no runtime attribute states it, and no primitive measures it yet (an issue rate "
                                         "swept over the warps an SM holds would)")},
    {"regs_per_thread", not_measurable("no runtime attribute states it: the ISA's limit on a thread's registers, which the "
                                       "assembler enforces and no run can exceed")},
    {"regs_per_cta", attribute("cudaDevAttrMaxRegistersPerBlock")},
    {"regs_per_sm", attribute("cudaDevAttrMaxRegistersPerMultiprocessor")},
    {"max_threads_per_cta", attribute("cudaDevAttrMaxThreadsPerBlock")},
    {"max_threads_per_sm", attribute("cudaDevAttrMaxThreadsPerMultiProcessor")},
    {"max_ctas_per_sm", attribute("cudaDevAttrMaxBlocksPerMultiprocessor")},
    {"smem_per_sm", attribute("cudaDevAttrMaxSharedMemoryPerMultiprocessor")},
    {"smem_per_cta_optin", attribute("cudaDevAttrMaxSharedMemoryPerBlockOptin")},
    {"shared_banks", not_measurable("no runtime attribute states it, and no primitive measures it yet (a shared-memory "
                                    "stream swept over strides would)")},
    {"shared_bank_bytes", not_measurable("no runtime attribute states it, and no primitive measures it yet (a shared-memory "
                                         "stream swept over widths would)")},
    {"warpgroup_warps", not_measurable("the PTX ISA defines it (a warpgroup is the wgmma instruction's four warps), not the "
                                       "card")},
    // a card's
    {"sm_count", attribute("cudaDevAttrMultiProcessorCount")},
    {"l2_bytes", attribute("cudaDevAttrL2CacheSize")},
    // the rates' streams
    {"hbm.read", global_stream(Global::read)},
    {"hbm.write", global_stream(Global::write)},
    {"hbm", global_stream(Global::copy)},
    {"l2.own", l2_stream(L2::own)},
    {"l2.shared", l2_stream(L2::shared, 131072), l2_stream(L2::shared, 1048576), l2_stream(L2::shared, 4194304),
     l2_stream(L2::shared, 16777216)},
    {"shared.read", shared_stream(Shared::read)},
    {"shared.write", shared_stream(Shared::write)},
    {"shared", not_measurable("no primitive measures a mix of shared-memory loads and stores yet: a floor prices shared "
                              "memory at its read and write rows")},
    {"tensor", mma_rate(), wgmma_rate(8), wgmma_rate(16), wgmma_rate(24), wgmma_rate(32), wgmma_rate(40),
     wgmma_rate(48), wgmma_rate(56), wgmma_rate(64), wgmma_u8_rate()},
    {"issue", issue_rate(Issue::mix), issue_rate(Issue::float_pipe)},
    // the rates' costs
    {"shared.port", shared_port(Port::ld_global_cg), shared_port(Port::cp_async_cg), shared_port(Port::cp_async_ca)},
    {"global.reduce", reduce_rate(Reduce::f32, Lines::own), reduce_rate(Reduce::f32, Lines::spread),
     reduce_rate(Reduce::v2_f32, Lines::own), reduce_rate(Reduce::v2_f32, Lines::spread)},
    // the measures: facts no floor prices yet
    {"hbm.scatter", scatter_reads(16), scatter_reads(32), scatter_reads(64)},
    {"l2.atomic", atomic_rate(Atomic::atom, 1), atomic_rate(Atomic::atom, 32), atomic_rate(Atomic::red, 1),
     atomic_rate(Atomic::red, 32)},
};

}  // namespace

int main(int argc, char** argv) { return probes::run<kSm90a>(argc, argv, {"probes/sm90a.cu", 9, 0}); }
