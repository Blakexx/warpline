// probes/common/port.cuh -- THE SHARED-MEMORY PORT (docs/specs/floor/floor.md#the-probes): a load's cycles of the port a 128 bytes, where
// the L2 holds the table and a CTA holds the port's shared memory. 8 warps of `ldmatrix.x4` over their own conflict-free rows,
// alone and beside 8 warps of the load (`ld.global.cg`, `cp.async.cg`, `cp.async.ca`, 16 bytes a lane) from a table the L2
// holds: the cycles the ldmatrix warps lose, over the bytes the load moves, a 128. `shared_port`: one load's (a
// `shared.port` cost). The ldmatrix warps alone are measured once, before the first load's cost, and every cost reads them.
#pragma once
#include <string_view>

#include "core.cuh"
#include "descriptor.cuh"

namespace probes {

//: the port: each half's warps, an ldmatrix warp's trip (8 `ldmatrix.x4`) and its rows (8 positions of 512 bytes), a stream
//: warp's batch (8 loads of 512 bytes a warp) and its ring (two batches), the table it streams, and the shared layout
constexpr int kPortHalf = 8, kPortWarps = 16, kPortTrip = 8, kPortBatch = 8, kPortRow = 4096, kPortRing = 8192;
constexpr uint32_t kPortTable = 4u << 20;
constexpr int kPortRingsAt = kPortHalf * kPortRow, kPortDoneAt = kPortRingsAt + kPortHalf * kPortRing, kPortSmem = kPortDoneAt + 16;

//: THE PORT: warps 0-7 `ldmatrix.x4` over their own conflict-free rows; with `stream`, 8-15 load in form OP (`ld.global.cg`,
//: `cp.async.cg`, `cp.async.ca`) from a table the L2 holds until the ldmatrix warps are done; each warp's clocks out
template <int OP>
__global__ void __launch_bounds__(kThreads, 1) port(int iters, int stream, const uint4* table, uint32_t* sums, int* batches,
                                                    uint4* landed, long long* clocks) {
  extern __shared__ __align__(128) uint8_t port_smem[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  uint32_t* rows = reinterpret_cast<uint32_t*>(port_smem);
  for (int i = threadIdx.x; i < kPortHalf * kPortRow / 4; i += kThreads) rows[i] = word_of(i);
  volatile int* done = reinterpret_cast<volatile int*>(port_smem + kPortDoneAt);
  if (threadIdx.x == 0) *done = 0;
  __syncthreads();
  uint32_t sum = 0;
  const long long c0 = clock64();
  if (warp < kPortHalf) {
    const uint32_t row = shared_address(port_smem + kPortRow * warp) + 16u * lane;
#pragma unroll 1
    for (int it = 0; it < iters; ++it) {
#pragma unroll
      for (int u = 0; u < kPortTrip; ++u) {
        uint32_t r0, r1, r2, r3;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                     : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                     : "r"(row + 512u * ((it + u) & 7)));
        sum += r0 + r1 + r2 + r3;
      }
    }
    if (lane == 0) atomicAdd(const_cast<int*>(done), 1);
  } else if (stream) {
    const uint32_t g = warp - kPortHalf, ring = shared_address(port_smem + kPortRingsAt + g * kPortRing) + 16u * lane;
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(table) + 16u * lane;
    uint32_t at = ((blockIdx.x * kPortHalf + g) * 64u * 512u) & (kPortTable - 1);
    int n = 0;
#pragma unroll 1
    while (*done < kPortHalf) {
#pragma unroll
      for (int u = 0; u < kPortBatch; ++u) {
        const uint8_t* src = bytes + ((at + 512u * u) & (kPortTable - 1));
        const uint32_t dst = ring + 4096u * (n & 1) + 512u * u;
        if constexpr (OP == 0) {
          uint32_t x, y, z, w;
          asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(x), "=r"(y), "=r"(z), "=r"(w) : "l"(src));
          sum += x + y + z + w;
        } else if constexpr (OP == 1) {
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
        } else {
          asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
        }
      }
      if constexpr (OP != 0) asm volatile("cp.async.commit_group;\ncp.async.wait_group 1;" ::: "memory");
      at = (at + 512u * kPortBatch) & (kPortTable - 1);
      ++n;
    }
    if constexpr (OP != 0) {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
      uint4* mine = landed + (blockIdx.x * kPortHalf + g) * (kPortRing / 16) + lane;
      const uint8_t* own = port_smem + kPortRingsAt + g * kPortRing + 16 * lane;
#pragma unroll
      for (int k = 0; k < kPortRing / 512; ++k) mine[32 * k] = *reinterpret_cast<const uint4*>(own + 512 * k);
    }
    if (lane == 0) batches[blockIdx.x * kPortHalf + g] = n;
  }
  const long long c1 = clock64();
  if (lane == 0) {
    clocks[2 * (blockIdx.x * kPortWarps + warp)] = c0;
    clocks[2 * (blockIdx.x * kPortWarps + warp) + 1] = c1;
  }
  warpline::sink(sums, sum);
}

enum class Port : int { ld_global_cg, cp_async_cg, cp_async_ca };

//: THE PORT'S BENCH, made once a program: its buffers, each lane's expected sums, and the ldmatrix warps alone
struct PortBench {
  static constexpr int kIters = 2000, kPositions = kPortTable / (512 * kPortBatch);
  int* batches = nullptr;
  uint4* landed = nullptr;
  long long* clocks = nullptr;
  std::vector<uint32_t> ld_trip, batch_sum;
  double alone = 0;
  long long alone_wrong = 0, alone_checked = 0;

  struct Launch {
    double wavefront = 0, rate = 0;
    long long wrong = 0, checked = 0;
  };

  //: a stream warp's first position
  static int first_at(int sm, int g) { return (sm * kPortHalf + g) * 64 * 512 % kPortTable / 4096; }

  //: one launch: the ldmatrix warps' cycles a wavefront and the stream's bytes a cycle, each the mean over SMs of its own
  //: warps' span; checked: every lane's sum, and a copy's last two batches in its ring
  template <class Kernel>
  Launch launch(const Device& d, Kernel kernel, int op, int stream) const {
    const int S = d.sms;
    kernel<<<S, kThreads, kPortSmem>>>(kIters, stream, d.src, d.sums, batches, landed, clocks);
    CK(cudaDeviceSynchronize());
    CK(cudaGetLastError());
    std::vector<long long> c(S * kPortWarps * 2);
    std::vector<int> n(S * kPortHalf);
    std::vector<uint32_t> got(S * kThreads);
    CK(cudaMemcpy(c.data(), clocks, c.size() * sizeof(long long), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(n.data(), batches, n.size() * sizeof(int), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(got.data(), d.sums, got.size() * 4, cudaMemcpyDeviceToHost));
    std::vector<uint4> copied(stream && op ? static_cast<size_t>(S) * kPortHalf * kPortRing / 16 : 0);
    if (!copied.empty()) CK(cudaMemcpy(copied.data(), landed, copied.size() * 16, cudaMemcpyDeviceToHost));
    const auto span = [&](int sm, int first) {
      long long lo = c[2 * (sm * kPortWarps + first)], hi = c[2 * (sm * kPortWarps + first) + 1];
      for (int w = first + 1; w < first + kPortHalf; ++w) {
        lo = std::min(lo, c[2 * (sm * kPortWarps + w)]);
        hi = std::max(hi, c[2 * (sm * kPortWarps + w) + 1]);
      }
      return static_cast<double>(hi - lo);
    };
    Launch out;
    for (int sm = 0; sm < S; ++sm) {
      out.wavefront += span(sm, 0) / (static_cast<double>(kPortHalf) * kIters * kPortTrip * 4) / S;
      double moved = 0;
      for (int g = 0; g < kPortHalf; ++g) moved += static_cast<double>(n[sm * kPortHalf + g]) * kPortBatch * 512;
      if (stream) out.rate += moved / span(sm, kPortHalf) / S;
      for (int w = 0; w < kPortWarps; ++w)
        for (int lane = 0; lane < 32; ++lane, ++out.checked) {
          const int g = w - kPortHalf;
          uint32_t want = 0;
          if (w < kPortHalf) want = ld_trip[w * 32 + lane] * static_cast<uint32_t>(kIters);
          else if (stream && op == 0)
            for (int k = 0; k < n[sm * kPortHalf + g]; ++k) want += batch_sum[(first_at(sm, g) + k) % kPositions * 32 + lane];
          out.wrong += got[sm * kThreads + 32 * w + lane] != want;
        }
      for (int g = 0; g < kPortHalf && !copied.empty(); ++g) {
        //: the ring's half `h` holds batch n - 1 or n - 2, whichever has h's parity
        const int last = n[sm * kPortHalf + g];
        for (int h = 0; h < 2; ++h) {
          const int k = (last - 1) % 2 == h ? last - 1 : last - 2;
          for (int u = 0; u < kPortBatch && k >= 0; ++u)
            for (int lane = 0; lane < 32; ++lane, ++out.checked) {
              const uint64_t e = ((((first_at(sm, g) + k) % kPositions) * 4096u + 512u * u) & (kPortTable - 1)) / 16 + lane;
              const uint4 v = copied[(static_cast<size_t>(sm) * kPortHalf + g) * (kPortRing / 16) + 32 * (8 * h + u) + lane];
              out.wrong += v.x != word_of(4 * e) || v.y != word_of(4 * e + 1) || v.z != word_of(4 * e + 2) ||
                           v.w != word_of(4 * e + 3);
            }
        }
      }
    }
    return out;
  }

  //: the bench on `d`: its buffers and expected sums, then THE LDMATRIX WARPS ALONE: their least cycles a wavefront of
  //: kRepeats launches after a warm-up
  explicit PortBench(const Device& d) {
    const int S = d.sms;
    CK(cudaMalloc(&batches, S * kPortHalf * sizeof(int)));
    CK(cudaMalloc(&landed, static_cast<size_t>(S) * kPortHalf * kPortRing));
    CK(cudaMalloc(&clocks, S * kPortWarps * 2 * sizeof(long long)));
    for (auto k : {port<0>, port<1>, port<2>})
      CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, kPortSmem));
    //: an ldmatrix lane's sum of one iteration (each of its warp's 8 row positions once: warp `w`'s rows are the CTA's words
    //: from 1024 w), and a stream lane's sum of a batch at each of the table's positions (`at`, 4096 bytes apart)
    ld_trip.assign(kPortHalf * 32, 0);
    for (int w = 0; w < kPortHalf; ++w)
      for (int lane = 0; lane < 32; ++lane)
        for (int pos = 0; pos < 8; ++pos)
          for (int j = 0; j < 4; ++j)
            ld_trip[w * 32 + lane] += word_of(1024 * w + 128 * pos + 4 * (8 * j + lane / 4) + lane % 4);
    batch_sum.assign(kPositions * 32, 0);
    for (int p = 0; p < kPositions; ++p)
      for (int lane = 0; lane < 32; ++lane)
        for (int u = 0; u < kPortBatch; ++u)
          batch_sum[p * 32 + lane] += fold((((p * 4096u + 512u * u) & (kPortTable - 1)) + 16u * lane) / 16);
    launch(d, port<0>, 0, 0);
    for (int i = 0; i < kRepeats; ++i) {
      const Launch x = launch(d, port<0>, 0, 0);
      alone = i ? std::min(alone, x.wavefront) : x.wavefront;
      alone_wrong += x.wrong;
      alone_checked += x.checked;
    }
  }
};

//: A LOAD'S COST: `1 - alone / beside` of the ldmatrix warps' cycles over the load's 128-byte units a cycle, the least of
//: kRepeats launches after a warm-up; checked over the alone launches and its own. A card whose L2 does not hold the table,
//: or whose CTA cannot hold the port's shared memory, states no cost
inline void shared_port_run(Device& d, std::string_view fact, const Measure& m) {
  if (kPortTable > static_cast<uint64_t>(d.l2) || d.prop.sharedMemPerBlockOptin < static_cast<size_t>(kPortSmem)) return;
  static const PortBench bench(d);
  const int op = static_cast<int>(m.a);
  const char* name = op == 0 ? "ld.global.cg" : op == 1 ? "cp.async.cg" : "cp.async.ca";
  Cost c{std::string(fact), std::string(", \"op\": \"") + name + "\"",
         std::string("8 warps of ldmatrix.x4 (rows consecutive) beside 8 warps of ") + name +
             " 16 bytes a lane from a table the L2 holds, and the ldmatrix warps alone: the cycles they lose, over the "
             "bytes the load moves, a 128",
         ""};
  const auto launch = [&] {
    return op == 0 ? bench.launch(d, port<0>, 0, 1) : op == 1 ? bench.launch(d, port<1>, 1, 1) : bench.launch(d, port<2>, 2, 1);
  };
  launch();
  long long wrong = bench.alone_wrong, checked = bench.alone_checked;
  for (int i = 0; i < kRepeats; ++i) {
    const PortBench::Launch x = launch();
    c.runs.push_back((1.0 - bench.alone / x.wavefront) / (x.rate / 128.0));
    wrong += x.wrong;
    checked += x.checked;
  }
  c.cycles = *std::min_element(c.runs.begin(), c.runs.end());
  d.costs.push_back(finish(c, counted(wrong, checked, "lanes' sums and units landed")));
}

//: the shared-memory port's cost of the load `p` (a `shared.port` cost)
constexpr Measure shared_port(Port p) { return {&shared_port_run, static_cast<long long>(p)}; }

}  // namespace probes
