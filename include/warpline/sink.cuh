// warpline: what keeps a measured kernel's work in its SASS. Header-only, CUDA C++17, no dependency; plain CUDA can use it.
//
// A measured loop is only measured if the compiler keeps it, and ptxas deletes an instruction whose result nothing
// stores -- including a result only tested against a value it can fold (an MMA loop vanished behind `acc == x && m == y`
// with `m` constant) -- and rematerializes a value it can recompute at every use. Two pieces, each usable alone:
//   sink(out, v)   a thread's fold of everything it computed, stored unconditionally at its own slot of `out`
//   held(v)        `v` kept in a register as it is: an empty asm hides its derivation, and emits no instruction
// A fold must not cancel: XOR-ing one value in twice folds to zero, and the work behind it is deleted. See docs/guides/stamping.md.
#pragma once
#include <cstdint>

namespace warpline {

// THE SINK: `v` stored at `out[blockIdx.x * blockDim.x + threadIdx.x]`, by every thread, under no condition. `out` holds a
// word a thread of the launch.
template <class T>
__device__ __forceinline__ void sink(T* out, T v) {
  out[blockIdx.x * blockDim.x + threadIdx.x] = v;
}

// `v` HELD in a register across the code that uses it: an empty `asm volatile`, the value in and out, so the compiler
// cannot see where it came from (a lane's constants otherwise come back from `S2R` and their arithmetic at every use) and
// cannot fold it into what reads it. It emits no instruction.
__device__ __forceinline__ uint32_t held(uint32_t v) {
  asm volatile("" : "+r"(v));
  return v;
}

// The same for a 64-bit value (an operand descriptor, an address).
__device__ __forceinline__ uint64_t held(uint64_t v) {
  asm volatile("" : "+l"(v));
  return v;
}

}  // namespace warpline
