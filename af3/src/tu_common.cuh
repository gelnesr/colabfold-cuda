#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <array>
#include <algorithm>
#include <type_traits>
#include <utility>
#include "hacc.h"

#ifndef LF_TLS
#define LF_TLS
#endif

#ifndef LOG2E
#define LOG2E 1.44269504088896340736f
#endif

#ifndef PDL_WAIT
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#define PDL_TRIGGER() asm volatile("griddepcontrol.launch_dependents;" ::: "memory")
#else
#define PDL_WAIT() do {} while (0)
#define PDL_TRIGGER() do {} while (0)
#endif
#endif

namespace lf_tu {

using TmaEncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                 const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                 CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

inline TmaEncodeFn tmaEncoder() {
  static const TmaEncodeFn fn = [] {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q{};
#if CUDART_VERSION >= 12050
    cudaError_t e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
#else
    cudaError_t e = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
#endif
    if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || !p) {
      fprintf(stderr, "lf_tu: cuTensorMapEncodeTiled unavailable\n");
      exit(1);
    }
    return reinterpret_cast<TmaEncodeFn>(p);
  }();
  return fn;
}

inline void makeMap2D(CUtensorMap* m, CUtensorMapDataType dt, const void* ptr,
                      int cols, int rows, size_t rowBytes, int boxC, int boxR,
                      CUtensorMapSwizzle sw = CU_TENSOR_MAP_SWIZZLE_128B,
                      CUtensorMapL2promotion l2 = CU_TENSOR_MAP_L2_PROMOTION_L2_128B) {
  cuuint64_t dims[2] = { (cuuint64_t)cols, (cuuint64_t)rows };
  cuuint64_t strides[1] = { (cuuint64_t)rowBytes };
  cuuint32_t box[2] = { (cuuint32_t)boxC, (cuuint32_t)boxR };
  cuuint32_t elem[2] = { 1, 1 };
  CUresult r = tmaEncoder()(m, dt, 2, const_cast<void*>(ptr), dims, strides, box, elem,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, sw, l2, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) {
    fprintf(stderr, "lf_tu: cuTensorMapEncodeTiled 2D err %d (box %dx%d)\n", (int)r, boxC, boxR);
    exit(1);
  }
}

inline CUtensorMap makeMap3(CUtensorMapDataType t, const void* p, std::array<uint64_t, 3> dims, std::array<uint64_t, 2> strides,
                            std::array<uint32_t, 3> box, CUtensorMapSwizzle sw) {
  CUtensorMap m;
  const cuuint32_t es[3] = { 1, 1, 1 };
  CUresult r = tmaEncoder()(&m, t, 3, const_cast<void*>(p), dims.data(), strides.data(), box.data(), es,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, sw, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) {
    fprintf(stderr, "lf_tu: cuTensorMapEncodeTiled 3D err %d\n", (int)r);
    exit(1);
  }
  return m;
}

template <class K>
inline void setSmemOnce(K kernel, bool& ready, size_t bytes, const char* name) {
  if (!ready) {
    cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes);
    if (e != cudaSuccess) {
      fprintf(stderr, "%s: cudaFuncSetAttribute(%zu) failed: %s\n", name, bytes, cudaGetErrorString(e));
      exit(1);
    }
    ready = true;
  }
}

template <class K, class... Args>
inline void launchPdl(K kernel, dim3 grid, dim3 block, size_t smem, cudaStream_t stream, bool usePdl, Args... args) {
  if (usePdl) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = smem; cfg.stream = stream;
    cudaLaunchAttribute a[1]{};
    a[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    a[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = a; cfg.numAttrs = 1;
    cudaError_t e = cudaLaunchKernelEx(&cfg, kernel, args...);
    if (e != cudaSuccess) {
      fprintf(stderr, "lf_tu::launchPdl failed: %s\n", cudaGetErrorString(e));
      exit(1);
    }
  } else {
    kernel<<<grid, block, smem, stream>>>(args...);
  }
}

template <class K, class... Args>
inline void launchClusterPdl(K kernel, dim3 grid, dim3 block, size_t smem, int clX, bool usePdl, cudaStream_t stream, Args... args) {
  cudaLaunchAttribute at[2]{};
  int nAt = 0;
  if (clX > 1 && (grid.x % (unsigned)clX) == 0) {
    at[nAt].id = cudaLaunchAttributeClusterDimension;
    at[nAt].val.clusterDim.x = (unsigned)clX;
    at[nAt].val.clusterDim.y = 1;
    at[nAt].val.clusterDim.z = 1;
    ++nAt;
  }
  if (usePdl) {
    at[nAt].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[nAt].val.programmaticStreamSerializationAllowed = 1;
    ++nAt;
  }
  if (nAt == 0) {
    kernel<<<grid, block, smem, stream>>>(args...);
    return;
  }
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = smem; cfg.stream = stream;
  cfg.attrs = at; cfg.numAttrs = nAt;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kernel, args...);
  if (e != cudaSuccess) {
    fprintf(stderr, "lf_tu::launchClusterPdl failed: %s\n", cudaGetErrorString(e));
    exit(1);
  }
}

}  // namespace lf_tu

// The producing goutw90K writes each pair row's LayerNorm moments here and the consuming
// ginw90ManyK reads them instead of re-reducing (WARP, issue 5 #8106710556). Both units need the
// pointer, so it lives here. Opt-in per width: LF_GIN_MOMENTS_<C>. LF_GIN_MOMENTS_BOTH publishes both directions,
// which exists only so the two can be compared.
namespace lf_stats {
inline float2* SINK = nullptr;
inline unsigned long long* VCNT = nullptr;   // VERIFY arm: [0] rows compared, [1] mismatches
// PLUMB's whole-plane rule (#8109424830) and KITE's width check (#8109215018). goutw90's gate is
// asked PER ROW CHUNK (pairtrack tests `prs >= gwMinPrs` and `!trOutChunk` per chunk), so a leading
// chunk can go through the producer while a trailing one drops to cuBLAS, leaving a plane that is
// part fresh moments and part stale. A reader may only trust the sink if EVERY chunk of the pass
// went through the producer. So the question is decided once, by the producer, and consumed once:
//   ARMED is set true ONLY by a stats launch covering the whole plane in one call, is false
//   otherwise, and is cleared by the column gin that reads it.
inline bool ARMED = false;
inline int ARMED_N = 0;
// Counters, reported at exit whenever the experiment is on. PASSES counts producer dispatches with
// stats requested; WHOLE counts those that covered the plane in ONE call; ARMS counts the stats
// launches that actually happened. PASSES > WHOLE means the schedule chunked and the latch
// correctly refused: that is the case a zero mismatch count alone cannot distinguish from a run
// that armed and agreed (KITE, issue 5 #8110502435).
inline unsigned long long PASSES = 0, WHOLE = 0, ARMS = 0;
struct Dump {
  ~Dump() {
    fprintf(stderr, "[gout-stats] producer passes %llu, whole-plane %llu, stats launches %llu\n", PASSES, WHOLE, ARMS);
    if (VCNT) {
      unsigned long long h[4] = {0, 0, 0, 0};
      cudaMemcpy(h, VCNT, sizeof(h), cudaMemcpyDeviceToHost);
      const unsigned wb = (unsigned)h[3];
      float worst = 0.f;
      memcpy(&worst, &wb, sizeof(worst));
      fprintf(stderr,
              "[gin-verify] rows compared %llu, mismatches %llu, nonfinite moments %llu, "
              "worst normalised channel diff %.6g\n",
              h[0], h[1], h[2], (double)worst);
    }
  }
};
inline void armDump() { static Dump d; (void)d; }
}  // namespace lf_stats
