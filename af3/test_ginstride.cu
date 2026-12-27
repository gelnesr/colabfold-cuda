// test_ginstride.cu - what WARP's retile costs on the input side, measured on its own.
//
// The address check (test_gin_store.py) showed the row->column gin handoff is a tiling problem:
// one row-gout tile feeds 64 distinct column-gin tiles, one row each, so no CTA ever owns a whole
// consumer tile. The only route that fixes that is retiling the producer as the consumer wants it
// (WARP, issue 8 #8125477058), which takes the fan-out from 64 to 1 and the gathered rows' stride
// from 1 flattened pair element to n.
//
// This prices that one change and nothing else. Both arms move the SAME bytes with the SAME
// instruction into the SAME shared memory; only the TMA map's dimensions and the coordinates
// differ, which is exactly the difference the retile makes:
//
//   today    dims {Wd, n*n, 1}   box {64, 64, 1}    coords (ch, ar*n + b0)   64 consecutive rows
//   retiled  dims {Wd, n,   n}   box {64,  1, 64}   coords (ch, ar, b0)      64 rows n apart
//
// If the retiled arm is slower by more than the fusion can save, the direction is dead for one
// measurement instead of a kernel. Reported as a ratio, with a copy-rate figure so the number can
// be sanity-checked against the card rather than taken on trust.
//
// nvcc -std=c++17 -gencode arch=compute_90a,code=sm_90a -O2 --default-stream per-thread \
//   af3/test_ginstride.cu -o /root/tgs -ldl -lcuda

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) {                                  \
  printf("CUDA %s at line %d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

static CUtensorMap makeMap(void* base, const uint64_t* dims, const uint64_t* strides,
                           const uint32_t* box, int rank) {
  CUtensorMap m{};
  uint32_t es[5] = {1, 1, 1, 1, 1};
  CUresult r = cuTensorMapEncodeTiled(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, rank, base,
                                      dims, strides, box, es,
                                      CU_TENSOR_MAP_INTERLEAVE_NONE,
                                      CU_TENSOR_MAP_SWIZZLE_128B,
                                      CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                                      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) { const char* s = nullptr; cuGetErrorString(r, &s);
    printf("cuTensorMapEncodeTiled failed: %s\n", s ? s : "?"); exit(1); }
  return m;
}

__device__ __forceinline__ uint32_t su(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
// Transcribed from flash90_keepkv_tu.cu:30-40, not written from memory. The first version of
// this file had three differences from the shipped form and spun forever at 100% GPU:
//   - .shared.b64 rather than .shared::cta.b64
//   - `_` as the arrive.expect_tx state sink rather than a declared .b64 register, which is
//     what left the transaction count unset so the barrier could never complete
//   - the wait as a branch loop inside one asm block rather than a C while around a try_wait
//     plus selp, which is the form the rest of this codebase uses for a reason
__device__ __forceinline__ void barInit(uint64_t* b, int c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(c) : "memory");
}
__device__ __forceinline__ void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n"
               :: "r"(su(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void barWait(uint64_t* b, uint32_t ph) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
                 " selp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(su(b)), "r"(ph) : "memory");
}
// 2D load: today's flattened map. 3D load: the retiled one.
__device__ __forceinline__ void tma2(uint32_t d, const CUtensorMap* m, uint64_t* b, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
               " [%0], [%1, {%3, %4}], [%2];\n"
               :: "r"(d), "l"(m), "r"(su(b)), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void tma3(uint32_t d, const CUtensorMap* m, uint64_t* b,
                                     int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes"
               " [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(d), "l"(m), "r"(su(b)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}

// One warpgroup, one 64-row tile per iteration, exactly as goutw90K gathers it. The consumer side
// is a token read of the loaded bytes, so neither arm can have its load optimized away and both
// pay the same consumer cost.
template <int WD, bool RETILED>
__global__ void __launch_bounds__(128, 1)
strideK(const __grid_constant__ CUtensorMap m, int n, int tilesRow, int tiles, int reps,
        float* sink) {
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* bar = reinterpret_cast<uint64_t*>(smem + 64 * WD * 2);
  const int tid = threadIdx.x;
  const bool issuer = tid == 0;
  if (issuer) {
    barInit(bar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  float acc = 0.f;
  uint32_t ph = 0;
  const int stride = (int)gridDim.x;
  for (int rep = 0; rep < reps; ++rep) {
    for (int t = (int)blockIdx.x; t < tiles; t += stride) {
      const int ar = t / tilesRow, b0 = (t % tilesRow) * 64;
      if (issuer) {
        barExpect(bar, 64u * WD * 2u);
        if constexpr (RETILED) tma3(su(smem), &m, bar, 0, ar, b0);
        else                   tma2(su(smem), &m, bar, 0, ar * n + b0);
      }
      barWait(bar, ph & 1);
      ++ph;
      // Touch the tile so the load is load-bearing in both arms, and identically so.
      acc += __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(smem)[tid * 7 % (64 * WD)]);
      __syncthreads();
    }
  }
  if (acc == 1234.5f) sink[0] = acc;   // never true; keeps acc live without a real store
}

template <int WD>
static void run(int n, int reps, int sms) {
  const int tilesRow = (n + 63) / 64;
  const int tiles = tilesRow * n;                 // one i, 64 j per tile, as goutw90K has it
  const size_t rows = (size_t)n * n;
  const size_t bytes = rows * WD * 2;
  if (bytes > (size_t)38 << 30) { printf("  n=%-5d WD=%-4d SKIPPED (%.1f GiB)\n", n, WD,
                                         bytes / 1073741824.0); return; }

  __nv_bfloat16* d = nullptr;
  if (cudaMalloc(&d, bytes) != cudaSuccess) {
    printf("  n=%-5d WD=%-4d SKIPPED (no room for %.1f GiB)\n", n, WD, bytes / 1073741824.0);
    return;
  }
  CK(cudaMemset(d, 0, bytes));

  // today: the two pair axes flattened into one, so a tile's 64 rows are consecutive
  uint64_t dim2[2] = {(uint64_t)WD, rows};
  uint64_t str2[1] = {(uint64_t)WD * 2};
  uint32_t box2[2] = {64u, 64u};
  CUtensorMap mFlat = makeMap(d, dim2, str2, box2, 2);

  // retiled: the axes kept apart, so a tile's 64 rows are n apart along the slowest axis
  uint64_t dim3[3] = {(uint64_t)WD, (uint64_t)n, (uint64_t)n};
  uint64_t str3[2] = {(uint64_t)WD * 2, (uint64_t)WD * 2 * n};
  uint32_t box3[3] = {64u, 1u, 64u};
  CUtensorMap mTile = makeMap(d, dim3, str3, box3, 3);

  float* sink = nullptr; CK(cudaMalloc(&sink, 4));
  const size_t sm = (size_t)64 * WD * 2 + 1024;
  CK(cudaFuncSetAttribute(strideK<WD, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm));
  CK(cudaFuncSetAttribute(strideK<WD, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm));

  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  auto time1 = [&](bool retiled) {
    CK(cudaEventRecord(e0));
    if (retiled) strideK<WD, true><<<sms, 128, sm>>>(mTile, n, tilesRow, tiles, reps, sink);
    else         strideK<WD, false><<<sms, 128, sm>>>(mFlat, n, tilesRow, tiles, reps, sink);
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    float ms = 0.f; CK(cudaEventElapsedTime(&ms, e0, e1));
    return ms;
  };

  time1(false); time1(true);                         // warm both paths; first calls are discarded
  // ABBA, because a single pair of timings on this box has been wrong before: arms A B B A, score
  // is the mean of the two readings of each arm.
  const float a1 = time1(false), b1 = time1(true), b2 = time1(true), a2 = time1(false);
  const float A = 0.5f * (a1 + a2), B = 0.5f * (b1 + b2);
  const double moved = (double)tiles * reps * 64.0 * WD * 2.0;
  printf("  n=%-5d WD=%-4d  flat %8.3f ms (%6.1f GB/s)   retiled %8.3f ms (%6.1f GB/s)   "
         "ratio %5.2fx\n",
         n, WD, A, moved / (A * 1e6), B, moved / (B * 1e6), B / A);

  CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
  CK(cudaFree(sink)); CK(cudaFree(d));
}

int main() {
  CK(cudaFree(nullptr));
  cudaDeviceProp pr{}; CK(cudaGetDeviceProperties(&pr, 0));
  printf("what WARP's retile costs on the input side: the gathered 64-row tile, same bytes,\n"
         "same instruction, same destination -- only the TMA map's axes differ\n");
  printf("%s, %d SMs\n\n", pr.name, pr.multiProcessorCount);
  const int sms = pr.multiProcessorCount;
  printf("-- Mol-1 (WD 320 and 448) --\n");
  run<320>(600, 4, sms);
  run<320>(1200, 1, sms);
  run<448>(600, 4, sms);
  printf("\n-- Protenix-2 (256) and OpenDDE (512) --\n");
  run<256>(600, 4, sms);
  run<256>(1200, 1, sms);
  run<512>(600, 4, sms);
  printf("\n-- OpenBind-0 (128), where the fusion already exists: the control --\n");
  run<128>(600, 4, sms);
  run<128>(1200, 1, sms);
  return 0;
}
