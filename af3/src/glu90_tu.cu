// Separate translation unit for Hopper pair-transition SwiGLU kernels (glu90.cuh).
#include "tu_common.cuh"

namespace {
thread_local cudaStream_t gStream = cudaStreamPerThread;
}

#define STREAM gStream
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

template <class K>
static inline void smemAttrNamed(K fn, size_t bytes, const char* name) {
  bool r = false;
  lf_tu::setSmemOnce(fn, r, bytes, name);
}

namespace tc5a {
inline CUtensorMap map3(CUtensorMapDataType t, const void* p, std::array<uint64_t, 3> dims,
                        std::array<uint64_t, 2> strides, std::array<uint32_t, 3> box, CUtensorMapSwizzle sw) {
  return lf_tu::makeMap3(t, p, dims, strides, box, sw);
}
}

#define LF_GLU90_TU 1
#include "glu90.cuh"

namespace glu90 {

void tu_launchBf16(int opt, const Params& p, int sms, cudaStream_t stream) {
  gStream = stream;
  if (opt == 1) {
    static LF_TLS bool attr = false;
    if (!attr) { smemAttrNamed((glu90KOpt<true>), (size_t)SMEM, "glu90::glu90KOpt<swz>"); attr = true; }
    glu90KOpt<true><<<(unsigned)std::min(p.num_tiles, sms), NTHR, SMEM, stream>>>(p);
  } else if (opt >= 2) {
    static LF_TLS bool attr = false;
    if (!attr) { smemAttrNamed((glu90KOpt<false>), (size_t)SMEM, "glu90::glu90KOpt<plain>"); attr = true; }
    glu90KOpt<false><<<(unsigned)std::min(p.num_tiles, sms), NTHR, SMEM, stream>>>(p);
  } else {
    static LF_TLS bool attr = false;
    if (!attr) { smemAttrNamed(glu90K, (size_t)SMEM, "glu90::glu90K"); attr = true; }
    glu90K<<<(unsigned)std::min(p.num_tiles, sms), NTHR, SMEM, stream>>>(p);
  }
}

void tu_launchFp8Up(bool out8, int C, Params8& p, size_t rows, int sms, cudaStream_t stream) {
  gStream = stream;
  p.halfLast = LF_GLU_KTAIL && (C % F8_KC) == 64;   // (set here, so a stale caller cannot link: KITE)
  if (out8) launchFp8Up<true>(p, rows, sms);
  else      launchFp8Up<false>(p, rows, sms);
}

void tu_launchF16HaccUp(bool outBf16, Params16H& p, int sms, cudaStream_t stream) {
  gStream = stream;
  constexpr int BM_C = 128, SMEM_U = 4 * (BM_C + BN) * KC * 2 + 2 * OUTB + 256;
  if (outBf16) {
    static const bool useCl2 = true;
    if (useCl2) {
      static LF_TLS int cl2Ok = -1;
      if (cl2Ok < 0) {
        int dev = 0, clSup = 0; CK(cudaGetDevice(&dev));
        CK(cudaDeviceGetAttribute(&clSup, cudaDevAttrClusterLaunch, dev));
        cl2Ok = 0;
        if (clSup) { smemAttrNamed((glu90F16HaccCoopK<true, true>), (size_t)SMEM_U, "glu90::glu90F16HaccCoopK<bf16,CL2>"); cl2Ok = 1; }
      }
      if (cl2Ok == 1) {
        p.num_tiles = ((p.tiles_m + 1) / 2) * p.tiles_n;
        const unsigned grid = (unsigned)std::min(p.num_tiles * 2, sms & ~1);
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(grid); cfg.blockDim = dim3(NTHR);
        cfg.dynamicSmemBytes = SMEM_U; cfg.stream = stream;
        cudaLaunchAttribute attr[1]{};
        attr[0].id = cudaLaunchAttributeClusterDimension;
        attr[0].val.clusterDim.x = 2; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
        cfg.attrs = attr; cfg.numAttrs = 1;
        CK(cudaLaunchKernelEx(&cfg, (glu90F16HaccCoopK<true, true>), p));
        return;
      }
    }
    static LF_TLS bool attrB = false;
    if (!attrB) { smemAttrNamed((glu90F16HaccCoopK<true, false>), (size_t)SMEM_U, "glu90::glu90F16HaccCoopK<bf16>"); attrB = true; }
    glu90F16HaccCoopK<true, false><<<(unsigned)std::min(p.num_tiles, sms), NTHR, SMEM_U, stream>>>(p);
  } else {
    static LF_TLS bool attrU = false;
    if (!attrU) { smemAttrNamed((glu90F16HaccCoopK<false>), (size_t)SMEM_U, "glu90::glu90F16HaccCoopK<f16>"); attrU = true; }
    glu90F16HaccCoopK<false><<<(unsigned)std::min(p.num_tiles, sms), NTHR, SMEM_U, stream>>>(p);
  }
}

void tu_launchDown16H(int C, const half* gated16, const half* w2, __nv_bfloat16* dst, size_t rows, int I, float invHsc, int sms, cudaStream_t stream) {
  gStream = stream;
  if (C == 512)      launchDown16H<512>(gated16, w2, dst, rows, I, invHsc, sms);
  else if (C == 448) launchDown16H<448>(gated16, w2, dst, rows, I, invHsc, sms);
  else if (C == 384) launchDown16H<384>(gated16, w2, dst, rows, I, invHsc, sms);
  else if (C == 320) launchDown16H<320>(gated16, w2, dst, rows, I, invHsc, sms);
  else               launchDown16H<256>(gated16, w2, dst, rows, I, invHsc, sms);
}

}  // namespace glu90
