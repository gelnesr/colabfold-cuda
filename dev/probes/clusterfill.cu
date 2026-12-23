// nvcc -O2 -arch=sm_90a dev/probes/clusterfill.cu -o /tmp/clusterfill && /tmp/clusterfill 4000 16
// clusterfill: three ways for a 2-CTA cluster to consume the same 32 KB tiles from L2 (an experiment for the grid bias).
//   mode 0: each CTA bulk-copies its own tile (L2 read 2x, smem fill 2x)
//   mode 1: CTA 0 multicasts one bulk copy into both CTAs (L2 read 1x, smem fill 2x)
//   mode 2: CTA 0 fills alone; CTA 1 reads CTA 0's tile over DSMEM (L2 read 1x, smem fill 1x, remote reads)
// Every thread of both CTAs reads every tile once (16 B loads); a cluster barrier ends each iteration in all modes.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA %s @%d\n", cudaGetErrorString(e), __LINE__); exit(1); } } while (0)

constexpr int TILE = 32768, NTHR = 256;
__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void clusterSync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void waitPar(uint32_t bar, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\nW:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W;\n}\n" :: "r"(bar), "r"(ph) : "memory");
}

template <int MODE>
__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(NTHR, 1) k(const uint8_t* src, size_t tiles, int iters, uint32_t* sink) {
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ __align__(8) uint64_t bar[2];
  uint32_t rank; asm("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  const int tid = threadIdx.x;
  const int pair = blockIdx.x >> 1, npair = gridDim.x >> 1;
  const bool loader = (MODE == 0) || rank == 0;
  if (tid == 0) {
    for (int s = 0; s < 2; ++s) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(su(&bar[s])));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  clusterSync();
  uint32_t peerSmem = 0, peerBar[2] = {0, 0};
  if (MODE == 2) {
    asm("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(peerSmem) : "r"(su(smem)));            // CTA 0's tiles
    for (int s = 0; s < 2; ++s) asm("mapa.shared::cluster.u32 %0, %1, 1;" : "=r"(peerBar[s]) : "r"(su(&bar[s])));  // CTA 1's barriers
  }
  auto issue = [&](int it) {
    const int s = it & 1;
    const size_t t = ((size_t)pair + (size_t)it * npair) % tiles;
    const uint8_t* g = src + t * TILE;
    const uint32_t dst = su(smem) + s * TILE, b = su(&bar[s]);
    if (MODE == 1) {
      // each CTA expects its own bytes; CTA 0 issues one multicast to both
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(TILE) : "memory");
      if (rank == 0) {
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1], %2, [%3], %4;"
                     :: "r"(dst), "l"(g), "r"(TILE), "r"(b), "h"((uint16_t)3) : "memory");
      }
    } else if (loader) {
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(TILE) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   :: "r"(dst), "l"(g), "r"(TILE), "r"(b) : "memory");
    }
  };
  if (tid == 0) issue(0);
  uint32_t acc = 0;
  for (int it = 0; it < iters; ++it) {
    const int s = it & 1;
    if (tid == 0 && it + 1 < iters) issue(it + 1);   // the other stage was released by last iteration's cluster barrier
    if (MODE == 2 && rank == 1) {
      waitPar(su(&bar[s]), (it >> 1) & 1);           // CTA 0 arrives here once its copy landed
      const uint32_t base = peerSmem + s * TILE;
#pragma unroll
      for (int j = 0; j < TILE / (16 * NTHR); ++j) {
        uint32_t a, b, c, d;
        asm volatile("ld.shared::cluster.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(base + (j * NTHR + tid) * 16));
        acc ^= a ^ b ^ c ^ d;
      }
    } else {
      waitPar(su(&bar[s]), (it >> 1) & 1);
      if (MODE == 2 && tid == 0)                     // tell CTA 1 the tile is there
        asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(peerBar[s]) : "memory");
      const uint4* p = reinterpret_cast<const uint4*>(smem + s * TILE);
#pragma unroll
      for (int j = 0; j < TILE / (16 * NTHR); ++j) { const uint4 v = p[j * NTHR + tid]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }
    }
    clusterSync();
  }
  if (acc == 0x12345678u) sink[0] = acc;
}

int main(int argc, char** argv) {
  const int iters = argc > 1 ? atoi(argv[1]) : 4000;
  const size_t mb = argc > 2 ? (size_t)atoi(argv[2]) : 16;            // source footprint (L2-resident at 16 MB)
  const size_t tiles = (mb << 20) / TILE;
  uint8_t* src; uint32_t* sink;
  CK(cudaMalloc(&src, tiles * TILE)); CK(cudaMemset(src, 1, tiles * TILE)); CK(cudaMalloc(&sink, 4));
  int sms; CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  const int grid = sms & ~1;
  const size_t sm = 2 * TILE;
  CK(cudaFuncSetAttribute(k<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm));
  CK(cudaFuncSetAttribute(k<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm));
  CK(cudaFuncSetAttribute(k<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm));
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  const char* names[3] = { "each CTA fills its own", "multicast into both  ", "CTA 0 fills, CTA 1 DSMEM" };
  for (int rep = 0; rep < 2; ++rep)
    for (int mode = 0; mode < 3; ++mode) {
      auto run = [&] {
        if (mode == 0) k<0><<<grid, NTHR, sm>>>(src, tiles, iters, sink);
        else if (mode == 1) k<1><<<grid, NTHR, sm>>>(src, tiles, iters, sink);
        else k<2><<<grid, NTHR, sm>>>(src, tiles, iters, sink);
      };
      run(); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
      CK(cudaEventRecord(e0)); run(); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
      float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
      const double consumed = (double)grid * iters * TILE;            // bytes read by all CTAs
      printf("rep %d mode %d %s: %.3f ms, consumed %.2f TB/s (per SM %.1f GB/s), L2 reads %.2f TB/s\n", rep, mode, names[mode], ms,
             consumed / ms / 1e9, consumed / ms / 1e6 / grid, (mode == 0 ? consumed : consumed / 2) / ms / 1e9);
    }
  return 0;
}
