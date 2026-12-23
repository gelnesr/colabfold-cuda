// nvcc -O2 -arch=sm_90a dev/probes/h100fill.cu -o /tmp/h100fill && /tmp/h100fill 24   (24 MB source: L2-resident; 512: HBM)
// h100fill: the H100's L2 -> shared-memory fill ceiling for a streaming consumer, by tile size and pipeline depth.
// One CTA per SM (persistent), one producer thread issuing bulk copies into an NST-stage ring, 256 consumer threads reading
// every byte once (16 B loads) and releasing the stage. Source footprint is L2-resident by default.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <algorithm>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA %s @%d\n", cudaGetErrorString(e), __LINE__); exit(1); } } while (0)

__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void waitPar(uint32_t bar, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\nW:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W;\n}\n" :: "r"(bar), "r"(ph) : "memory");
}
constexpr int NCONS = 256;

__global__ void __launch_bounds__(NCONS + 32, 1) k(const uint8_t* src, size_t tiles, int iters, int tile, int nst, int nload, int readAll, uint32_t* sink) {
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ __align__(8) uint64_t full[16], empty[16];
  const int tid = threadIdx.x;
  if (tid == 0) {
    for (int s = 0; s < nst; ++s) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(su(&full[s])));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(su(&empty[s])), "r"(NCONS / 32));
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (tid >= NCONS) {                    // producer warp
    if (tid == NCONS) {
      const int sub = tile / nload;
      for (int it = 0; it < iters; ++it) {
        const int s = it % nst;
        if (it >= nst) waitPar(su(&empty[s]), ((it / nst) - 1) & 1);
        const size_t t = ((size_t)blockIdx.x * 7919 + (size_t)it * gridDim.x) % tiles;
        const uint32_t b = su(&full[s]), dst = su(smem) + s * tile;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(tile) : "memory");
        for (int j = 0; j < nload; ++j)
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                       :: "r"(dst + j * sub), "l"(src + t * tile + j * sub), "r"(sub), "r"(b) : "memory");
      }
    }
    return;
  }
  uint32_t acc = 0;
  const int lane = tid & 31;
  for (int it = 0; it < iters; ++it) {
    const int s = it % nst;
    waitPar(su(&full[s]), (it / nst) & 1);
    if (readAll) {
      const uint4* p = reinterpret_cast<const uint4*>(smem + s * tile);
      for (int j = tid; j < tile / 16; j += NCONS) { const uint4 v = p[j]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }
    }
    __syncwarp();
    if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(su(&empty[s])) : "memory");
  }
  if (acc == 0x12345678u) sink[0] = acc;
}

int main(int argc, char** argv) {
  const size_t mb = argc > 1 ? (size_t)atoi(argv[1]) : 24;
  uint8_t* src; uint32_t* sink;
  CK(cudaMalloc(&src, mb << 20)); CK(cudaMemset(src, 1, mb << 20)); CK(cudaMalloc(&sink, 4));
  int sms; CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, 200 * 1024));
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  printf("source %zu MB, %d CTAs (one per SM)\n", mb, sms);
  for (int readAll = 1; readAll >= 0; --readAll)
  for (int tile : { 8192, 16384, 32768, 57344 })
    for (int nst : { 2, 3, 4, 6, 8, 12 }) {
      if ((size_t)tile * nst > 200 * 1024) continue;
      for (int nload : { 1, 4 }) {
        const size_t tiles = (mb << 20) / tile;
        const int iters = (int)std::max<size_t>(200, (size_t)(400u << 20) / ((size_t)tile * sms / 16));
        const size_t sm = (size_t)tile * nst;
        k<<<sms, NCONS + 32, sm>>>(src, tiles, 50, tile, nst, nload, readAll, sink); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
        CK(cudaEventRecord(e0)); k<<<sms, NCONS + 32, sm>>>(src, tiles, iters, tile, nst, nload, readAll, sink);
        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
        float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
        const double bytes = (double)sms * iters * tile;
        printf("read %d tile %6d x %2d stages (%3zu KB), %d copies/tile: %6.2f TB/s (%5.1f GB/s per SM)\n", readAll, tile, nst,
               sm >> 10, nload, bytes / ms / 1e9, bytes / ms / 1e6 / sms);
      }
    }
  return 0;
}
