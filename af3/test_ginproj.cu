// test_ginproj.cu - the gin projection itself, isolated from the row kernel and from the ring.
//
// test_ginring.cu proved the ring protocol and the shared-memory layout. af3/test_gin_centring.py
// proved the arithmetic in float64. This proves the thing between them: that the per-block centred
// form, packed to e4m3 and run through the real wgmma, reproduces LayerNorm-then-project on a
// GPU - the swizzles, the accumulator layout, the per-block drains and the epilogue correction.
//
// Deliberately NOT a copy of goutw90K. The input here is an ordinary row-major bf16 tile rather
// than goutw90's sP, because the point is to isolate what is numerically new. Reading sP in its
// own swizzled layout is plumbing, and plumbing that is wrong shows up as garbage rather than as a
// subtle bias; mixing the two would leave a failure ambiguous between them.
//
// Build:
//   nvcc -std=c++17 -gencode arch=compute_90a,code=sm_90a -O2 af3/test_ginproj.cu -o tgp
//
// WHAT IT COMPUTES, which is the settled form (issue 8 #8124809259):
//
//   per column block b    m_b  = row mean of block b, over its LIVE width
//                         sc_b = exp2(ceil(log2(max|x - m_b| / 448)))     power of two: exact
//                         A_b  = e4m3((x - m_b) / sc_b)
//                         acc  = A_b @ T_b          (wgmma, zero-initialised)
//                         tot += sc_b * acc         the drain
//   epilogue              y = r * (tot + sum_{b != 0} (m_b - m_0) H_b) + B
//
// with T = gamma*W, H_b = sum_{c in b} T_c - (n_b/C) G, G = sum_c T_c, B = sum_c beta_c W_c.
// H, G and B depend only on the weights, gamma and beta, so the host supplies them here exactly as
// the real kernel will stream them: they are per-layer constants, not per-call work.

#include <cstdio>
#include <cstdint>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

// ---------------------------------------------------------------------------------------------
// Self-contained device helpers. Local on purpose: the first build of test_ginring.cu failed
// because a helper that resolves inside a kernel template does not resolve inside a class
// template's member function, and spelling them out costs nothing.

__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
// 128-byte swizzle, as ginw90.cuh:99. Rows of 128 B; the XOR touches bits 4..6 only, so any
// 4-byte-aligned store stays 4-byte aligned under it.
__device__ __forceinline__ uint32_t swz128(uint32_t r, uint32_t cb) { return r * 128u + (cb ^ ((r & 7u) << 4)); }
// The descriptor the shipped fp8 path actually uses (ginw90.cuh:100): start address, leading byte
// offset field ZERO, stride 1024 B, swizzle mode 1 (128-byte).
//
// glu90.cuh:83's desc() sets the leading-byte-offset field to 1 and is for a different operand
// shape. Using it here assembled and ran and gave wrong answers whose error grew with NBLK, which
// is the shape of a descriptor fault rather than of arithmetic: every block reads a tile that is
// almost right.
__device__ __forceinline__ uint64_t pdesc(uint32_t a) {
  return ((uint64_t)(a >> 4) & 0x3fffULL) | (64ULL << 32) | (1ULL << 62);
}
// A compiler fence on the accumulator. The wgmma asm declares D write-only ("=f"), so without
// this nothing stops ptxas reordering a read of acc across the MMA that fills it. The shipped
// epilogue does the same thing for the same reason (ginw90.cuh:183).
template <int N> __device__ __forceinline__ void fence_regs(float (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
__device__ __forceinline__ uint32_t cvt_e4x2(float a, float b) {
  // The e4m3x2 destination is .b16, not .b32: "=r" on a .b32 gives ptxas "Arguments mismatch for
  // instruction 'cvt'" at every pack site. Operand order is (b, a) - a lands in the LOW byte.
  // (ginw90.cuh:115)
  uint16_t e;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(e) : "f"(b), "f"(a));
  return (uint32_t)e;
}
__device__ __forceinline__ float bflo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bfhi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }
__device__ __forceinline__ void wgf()  { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgc()  { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgw0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
// One m64n128k32 e4m3 step. Two wrappers rather than one with a template scale-D, because the
// operand has to be an asm LITERAL: `#SCD` on a template parameter stringifies the name, not the
// value, and assembles a kernel that silently never accumulates.
// Transcribed from the shipped ginw90.cuh:189 mma128s8, with its two load-bearing details kept:
//   - the accumulator operands are "+f", NOT "=f". Read-write is what pins d[0..63] to the same
//     64 physical registers across the four chained MMAs. With "=f" the compiler sees four
//     independent definitions of the same dead array and is free to reassign, which silently
//     breaks the k=128 chain -- that is exactly what the first three runs of this probe measured.
//   - scale-D is an "n" operand, not text spliced into the instruction, so one wrapper serves
//     both the overwriting and the accumulating form.
template <int OA, int OB, int SD>
__device__ __forceinline__ void mma64(float (&d)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
    "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
    "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, da, db, %70, 1, 1;\n}\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
    : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4), "n"(SD));
}

// A whole k=128 column block: four k32 steps. The first overwrites D, so acc holds this block's
// partial alone and the drain below can scale it by sc_b before adding it in.
__device__ __forceinline__ void chunk128(float (&acc)[64], uint64_t da, uint64_t db) {
  const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32), blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mma64<0,  0,  0>(acc, alo, ahi, blo, bhi);   // scale-D 0: this block's partial starts clean
  mma64<32, 32, 1>(acc, alo, ahi, blo, bhi);
  mma64<64, 64, 1>(acc, alo, ahi, blo, bhi);
  mma64<96, 96, 1>(acc, alo, ahi, blo, bhi);
}
#endif

// ---------------------------------------------------------------------------------------------

template <int C, int NBLK>
struct Sm {
  static constexpr int A_O  = 0;                      // 64 rows x 128 B of e4m3, swz128
  static constexpr int W_O  = A_O + 8192;             // NBLK weight blocks, 128k x 128n, swz128
  static constexpr int M_O  = W_O + NBLK * 16384;     // per-block row means
  static constexpr int R_O  = M_O + NBLK * 64 * 4;    // per-row rsqrt
  static constexpr int H_O  = R_O + 64 * 4;           // H_b, NBLK blocks of 128 floats
  static constexpr int B_O  = H_O + NBLK * 128 * 4;   // the bias column, 128 floats
  static constexpr int SMEM = B_O + 128 * 4;
};

template <int C, int NBLK, bool BKMAJOR, bool RAW = false, bool ONES = false>
__global__ void __launch_bounds__(128, 1)
ginProjK(const __nv_bfloat16* __restrict__ x,   // [64][C] row-major bf16
         const uint8_t* __restrict__ wsm,       // [NBLK][16384] stored e4m3 W, swizzled by the host
         const float* __restrict__ gam,         // [C] the LayerNorm gain, applied on the A side
         const float* __restrict__ hb,          // [NBLK][128]
         const float* __restrict__ bv,          // [128]
         float* __restrict__ out,               // [64][128]
         float* __restrict__ dbg) {             // a handful of diagnostics
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using L = Sm<C, NBLK>;
  (void)0;
  extern __shared__ __align__(1024) unsigned char smem[];
  const int tid = threadIdx.x;
  const int row = tid >> 1, half = tid & 1;     // two ADJACENT lanes a row: the butterfly is shfl 1
  const int warp = tid >> 5, lane = tid & 31;

  for (int i = tid; i < NBLK * 16384 / 4; i += 128)
    reinterpret_cast<uint32_t*>(smem + L::W_O)[i] = reinterpret_cast<const uint32_t*>(wsm)[i];
  for (int i = tid; i < NBLK * 128; i += 128) reinterpret_cast<float*>(smem + L::H_O)[i] = hb[i];
  if (tid < 128) reinterpret_cast<float*>(smem + L::B_O)[tid] = bv[tid];

  // The row's full moments. In the fused kernel these are free: the epilogue's STATS already
  // accumulate gs0/gq0 across the nb loop from the rounded stored values, and the butterfly after
  // that loop makes them whole. Here they are recomputed, so the probe stands alone.
  float s = 0.f, ss = 0.f;
#pragma unroll
  for (int b = 0; b < NBLK; ++b) {
    const int base = b * 128 + half * 64;
#pragma unroll
    for (int j = 0; j < 64; ++j) {
      const int c = base + j;
      const float v = (c < C) ? __bfloat162float(x[row * C + c]) : 0.f;
      s += v; ss = fmaf(v, v, ss);
    }
  }
  s += __shfl_xor_sync(0xffffffffu, s, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  const float mean = s / (float)C;
  const float rinv = rsqrtf(fmaxf(ss / (float)C - mean * mean, 0.f) + 1e-5f);
  if (half == 0) reinterpret_cast<float*>(smem + L::R_O)[row] = rinv;

  float tot[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) tot[i] = 0.f;
  float acc[64];                               // "+f" makes these live-in; define them once
#pragma unroll
  for (int i = 0; i < 64; ++i) acc[i] = 0.f;

#pragma unroll 1
  for (int b = 0; b < NBLK; ++b) {
    const int base = b * 128 + half * 64;
    const int live = (C - b * 128) < 128 ? (C - b * 128) : 128;   // the padded tail's LIVE width

    float v[64];
    float bs = 0.f;
#pragma unroll
    for (int j = 0; j < 64; ++j) {
      const int c = base + j;
      v[j] = (c < C) ? __bfloat162float(x[row * C + c]) : 0.f;
      bs += v[j];
    }
    bs += __shfl_xor_sync(0xffffffffu, bs, 1);
    const float mb = RAW ? 0.f : bs / (float)live;          // live, not 128

    // gamma rides on the A side, which is where the shipped ginw90ManyK already puts it
    // (it packs ((x*r + nmr)*gamma + beta)*16). So the MMA's B operand stays the stored e4m3 W
    // and no weight-preparation step has to change. beta does NOT ride along: it is exact f32 in
    // the bias column B instead of being quantized into the operand, which is strictly better
    // than the shipped path rather than merely equal to it.
    float mx = 0.f;
#pragma unroll
    for (int j = 0; j < 64; ++j) {
      const int c = base + j;
      if (c < C) { v[j] = RAW ? v[j] : (v[j] - mb) * gam[c]; mx = fmaxf(mx, fabsf(v[j])); }
      else v[j] = 0.f;
    }
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    // Power of two, so dividing by it and multiplying back is EXACT in e4m3 - an exponent shift,
    // not a rounding. A flat block gives mx == 0; its scale is 1 and its packed rows are zeros,
    // and it still contributes through m_b H_b below. That is KITE's case (issue 8 #8123937609).
    const float sc = (RAW || ONES) ? 1.f : ((mx > 0.f) ? exp2f(ceilf(log2f(mx * (1.f / 448.f)))) : 1.f);
    const float isc = 1.f / sc;

    if (half == 0) reinterpret_cast<float*>(smem + L::M_O)[b * 64 + row] = mb;

#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const int c0 = base + 4 * j;
      (void)c0;
      // ONES: every A element is exactly 1.0 and the host sets every weight to 1.0, so each k=128
      // chunk must contribute exactly 128 and tot must be NBLK*128 everywhere. Any other number
      // says what the plumbing is doing: 0 means the MMA never ran or D was not written, a
      // multiple of 32 means a k-step is missing, garbage means the descriptor is wrong.
      const float a0 = ONES ? 1.f : v[4 * j + 0] * isc, a1 = ONES ? 1.f : v[4 * j + 1] * isc;
      const float a2 = ONES ? 1.f : v[4 * j + 2] * isc, a3 = ONES ? 1.f : v[4 * j + 3] * isc;
      const uint32_t w = cvt_e4x2(a0, a1) | (cvt_e4x2(a2, a3) << 16);
      *reinterpret_cast<uint32_t*>(smem + L::A_O + swz128((uint32_t)row, (uint32_t)(half * 64 + 4 * j))) = w;
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();

    wgf();
    chunk128(acc, pdesc(su(smem + L::A_O)), pdesc(su(smem + L::W_O + b * 16384)));
    wgc();
    wgw0();
    fence_regs(acc);

    // The drain: this block's partial, scaled back, added in. (NBLK-1)*64 extra f32 operations a
    // thread against roughly 8,192 MACs.
    //
    // sc belongs to the row this thread PACKED, row = tid>>1. The accumulator holds two
    // DIFFERENT rows, r0 = 16*warp + (lane>>2) and r1 = r0 + 8, so the packing scale is the
    // wrong one for both of them -- in warp 0 lane 4 it applied row 2's scale to rows 1 and 9.
    // RAW and ONES hide this because every scale is 1. WARP, issue 8 #8125131633. The scale for
    // row 16*warp+g is held by lanes 2g and 2g+1; for row 16*warp+g+8 by lanes 2g+16, 2g+17.
    const int gg = lane >> 2;
    const float sc0 = __shfl_sync(0xffffffffu, sc, 2 * gg);
    const float sc1 = __shfl_sync(0xffffffffu, sc, 2 * gg + 16);
#pragma unroll
    for (int i = 0; i < 64; ++i) tot[i] = fmaf((i & 2) ? sc1 : sc0, acc[i], tot[i]);
    __syncthreads();                            // before the next block overwrites the A tile
  }

  // Epilogue. The m64n128 accumulator layout, as goutw90.cuh's own epilogue reads it: thread
  // (warp w, lane l) owns rows 16w + l/4 and that + 8, at columns 8*nbb + 2*(l%4) and + 1.
  const float* ms = reinterpret_cast<const float*>(smem + L::M_O);
  const float* rs = reinterpret_cast<const float*>(smem + L::R_O);
  const float* hs = reinterpret_cast<const float*>(smem + L::H_O);
  const float* bs2 = reinterpret_cast<const float*>(smem + L::B_O);
  // The host stores 8W, not W: W was built as e4m3(8w)/8, and packing THAT re-rounds it, which
  // moves 24 of the 127 finite nonnegative codes because /8 pushes small values subnormal.
  // 8W is exactly the e4m3 code, so its round trip is exact. Undoing it here is an exponent
  // shift, so it costs no accuracy, and it must happen before H and the bias go in.
  // KITE, issue 8 #8125171867.
#pragma unroll
  for (int i = 0; i < 64; ++i) tot[i] *= 0.125f;
  if (tid == 0) {
    dbg[0] = (float)(su(smem) & 1023u);              // is the dynamic smem base 1024-aligned?
    dbg[1] = (float)(su(smem + L::A_O) & 1023u);
    dbg[2] = (float)(su(smem + L::W_O) & 1023u);
    dbg[3] = (float)(*reinterpret_cast<const uint8_t*>(smem + L::A_O));        // first packed A byte
    dbg[4] = (float)(*reinterpret_cast<const uint8_t*>(smem + L::W_O));        // first weight byte
  }
  const int g = lane >> 2, q = lane & 3;
  const int r0 = 16 * warp + g, r1 = r0 + 8;

#pragma unroll
  for (int nbb = 0; nbb < 16; ++nbb) {
    const int c0 = 8 * nbb + 2 * q, c1 = c0 + 1;
    float k00 = 0.f, k01 = 0.f, k10 = 0.f, k11 = 0.f;
#pragma unroll
    for (int b = 1; b < NBLK; ++b) {
      const float d0 = ms[b * 64 + r0] - ms[r0], d1 = ms[b * 64 + r1] - ms[r1];
      k00 = fmaf(d0, hs[b * 128 + c0], k00);
      k01 = fmaf(d0, hs[b * 128 + c1], k01);
      k10 = fmaf(d1, hs[b * 128 + c0], k10);
      k11 = fmaf(d1, hs[b * 128 + c1], k11);
    }
    if constexpr (RAW || ONES) {
      // Bisection mode: the plain quantized matmul, with the centring, the scale, gamma, r, the
      // H correction and the bias all switched off. If this disagrees with the host the fault is
      // in the MMA plumbing - descriptor, swizzle, or the accumulator-to-(row, col) mapping -
      // and not in any of the arithmetic the fusion adds.
      out[r0 * 128 + c0] = tot[4 * nbb + 0];
      out[r0 * 128 + c1] = tot[4 * nbb + 1];
      out[r1 * 128 + c0] = tot[4 * nbb + 2];
      out[r1 * 128 + c1] = tot[4 * nbb + 3];
    } else {
      out[r0 * 128 + c0] = rs[r0] * (tot[4 * nbb + 0] + k00) + bs2[c0];
      out[r0 * 128 + c1] = rs[r0] * (tot[4 * nbb + 1] + k01) + bs2[c1];
      out[r1 * 128 + c0] = rs[r1] * (tot[4 * nbb + 2] + k10) + bs2[c0];
      out[r1 * 128 + c1] = rs[r1] * (tot[4 * nbb + 3] + k11) + bs2[c1];
    }
  }
#endif
}

// ---------------------------------------------------------------------------------------------

static float e4m3rt(float v) { return (float)(__nv_fp8_e4m3)v; }
static float bf16rt(float v) { __nv_bfloat16 h = __float2bfloat16(v); return __bfloat162float(h); }

static int g_pass = 0, g_fail = 0;
static bool g_nan = false;   // negative control: inject one NaN and prove the reduce catches it

template <int C, int NBLK, bool BKMAJOR, bool RAW = false, bool ONES = false>
void run(const char* tag, int mode) {
  static_assert(NBLK == (C + 127) / 128, "NBLK must be ceil(C/128)");
  std::mt19937 rng(1234 + mode * 17 + C);
  std::normal_distribution<double> nd(0.0, 1.0);
  std::uniform_real_distribution<double> ud(-1.0, 1.0);

  std::vector<double> X(64 * C), gam(C), bet(C), W((size_t)C * 128);
  for (int r = 0; r < 64; ++r) {
    const double rowmag = (mode == 1) ? std::exp2(ud(rng) * 12.0) : 1.0;
    for (int b = 0; b < NBLK; ++b) {
      const double off = (mode >= 1) ? nd(rng) * 3.0 * rowmag : 0.0;  // per-block offsets
      for (int c = b * 128; c < std::min(C, (b + 1) * 128); ++c) X[r * C + c] = nd(rng) * rowmag + off;
    }
  }
  if (mode == 2) for (int r = 0; r < 64; ++r) for (int c = 0; c < 128; ++c) X[r * C + c] = 7.5;  // flat block 0
  for (int c = 0; c < C; ++c) { gam[c] = 1.0 + 0.2 * nd(rng); bet[c] = 0.2 * nd(rng); }
  for (size_t i = 0; i < W.size(); ++i) W[i] = e4m3rt((float)(0.05 * nd(rng) * 8.0)) / 8.0;

  // The pair tile is bf16 in memory, so the reference must use the ROUNDED values - the fused
  // operand is packed from the stored bf16, not from anything better (KITE #8124397306).
  for (auto& v : X) v = bf16rt((float)v);

  // Per-layer constants, supplied exactly as the kernel will stream them.
  std::vector<double> G(128, 0.0), Bv(128, 0.0), H((size_t)NBLK * 128, 0.0);
  for (int j = 0; j < 128; ++j) {
    for (int c = 0; c < C; ++c) { G[j] += gam[c] * W[(size_t)c * 128 + j]; Bv[j] += bet[c] * W[(size_t)c * 128 + j]; }
    for (int b = 0; b < NBLK; ++b) {
      const int lo = b * 128, hi = std::min(C, lo + 128);
      double s = 0.0;
      for (int c = lo; c < hi; ++c) s += gam[c] * W[(size_t)c * 128 + j];
      H[(size_t)b * 128 + j] = s - ((double)(hi - lo) / (double)C) * G[j];
    }
  }

  if (ONES) { for (auto& w : W) w = 1.0; }
  std::vector<double> ref_override;
  if (ONES) ref_override.assign((size_t)64 * 128, (double)(NBLK * 128));
  // RAW bisection reference: the plain quantized matmul the kernel does with everything off.
  if (RAW) {
    std::vector<double> rr((size_t)64 * 128, 0.0);
    for (int r = 0; r < 64; ++r)
      for (int j = 0; j < 128; ++j) {
        double a = 0.0;
        for (int c = 0; c < C; ++c) a += (double)e4m3rt((float)X[r * C + c]) * W[(size_t)c * 128 + j];
        rr[(size_t)r * 128 + j] = a;
      }
    ref_override = rr;
  }

  // float64 reference: LayerNorm, then project.
  std::vector<double> ref((size_t)64 * 128, 0.0);
  for (int r = 0; r < 64; ++r) {
    double s = 0, ss = 0;
    for (int c = 0; c < C; ++c) { s += X[r * C + c]; ss += X[r * C + c] * X[r * C + c]; }
    const double m = s / C, rv = 1.0 / std::sqrt(std::max(ss / C - m * m, 0.0) + 1e-5);
    for (int j = 0; j < 128; ++j) {
      double a = Bv[j];
      for (int c = 0; c < C; ++c) a += (X[r * C + c] - m) * rv * gam[c] * W[(size_t)c * 128 + j];
      ref[(size_t)r * 128 + j] = a;
    }
  }

  if (!ref_override.empty()) ref = ref_override;

  std::vector<__nv_bfloat16> hx(64 * C);
  for (int i = 0; i < 64 * C; ++i) hx[i] = __float2bfloat16((float)X[i]);
  // The MMA's B operand is the STORED W, unchanged - gamma rides on the A side. W was already
  // quantized to e4m3 above, so this round-trip is exact and the operand is the one the shipped
  // kernel would use.
  std::vector<uint8_t> hw((size_t)NBLK * 16384, 0);
  for (int b = 0; b < NBLK; ++b)
    for (int k = 0; k < 128; ++k) {
      const int c = b * 128 + k;
      for (int n = 0; n < 128; ++n) {
        const double t = (c < C) ? W[(size_t)c * 128 + n] : 0.0;
        // fp8 wgmma takes BOTH operands K-major, so B's rows should be N and its columns K.
        // Both orientations are run, because this is the one thing the headers do not say
        // outright and guessing it costs a whole debugging cycle.
        const uint32_t off = BKMAJOR ? ((uint32_t)n * 128u + ((uint32_t)k ^ (((uint32_t)n & 7u) << 4)))
                                     : ((uint32_t)k * 128u + ((uint32_t)n ^ (((uint32_t)k & 7u) << 4)));
        __nv_fp8_e4m3 e = (__nv_fp8_e4m3)(float)(t * 8.0);   // exact: W is e4m3(8w)/8
        hw[(size_t)b * 16384 + off] = e.__x;
      }
    }
  std::vector<float> hg(C);
  for (int c = 0; c < C; ++c) hg[c] = (float)gam[c];
  std::vector<float> hh((size_t)NBLK * 128), hb(128);
  for (size_t i = 0; i < hh.size(); ++i) hh[i] = (float)H[i];
  for (int j = 0; j < 128; ++j) hb[j] = (float)Bv[j];

  __nv_bfloat16* dx; uint8_t* dw; float *dg, *dh, *db, *dout;
  cudaMalloc(&dx, hx.size() * 2); cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice);
  cudaMalloc(&dw, hw.size());     cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice);
  cudaMalloc(&dg, C * 4);         cudaMemcpy(dg, hg.data(), C * 4, cudaMemcpyHostToDevice);
  cudaMalloc(&dh, hh.size() * 4); cudaMemcpy(dh, hh.data(), hh.size() * 4, cudaMemcpyHostToDevice);
  cudaMalloc(&db, 128 * 4);       cudaMemcpy(db, hb.data(), 128 * 4, cudaMemcpyHostToDevice);
  cudaMalloc(&dout, 64 * 128 * 4);
  float* ddbg; cudaMalloc(&ddbg, 16 * 4); cudaMemset(ddbg, 0, 16 * 4);

  using L = Sm<C, NBLK>;
  cudaFuncSetAttribute(ginProjK<C, NBLK, BKMAJOR, RAW, ONES>, cudaFuncAttributeMaxDynamicSharedMemorySize, L::SMEM);
  ginProjK<C, NBLK, BKMAJOR, RAW, ONES><<<1, 128, L::SMEM>>>(dx, dw, dg, dh, db, dout, ddbg);
  cudaError_t e = cudaDeviceSynchronize();
  if (e != cudaSuccess) {
    printf("  %-28s C=%-4d  LAUNCH/EXEC FAILED: %s\n", tag, C, cudaGetErrorString(e));
    ++g_fail; return;
  }
  std::vector<float> got(64 * 128), dg5(16);
  cudaMemcpy(got.data(), dout, 64 * 128 * 4, cudaMemcpyDeviceToHost);
  cudaMemcpy(dg5.data(), ddbg, 16 * 4, cudaMemcpyDeviceToHost);
  if (ONES) printf("      smem base %%1024=%.0f  A %%1024=%.0f  W %%1024=%.0f  A[0]=0x%02x  W[0]=0x%02x  got[0]=%.4f want=%d\n",
                   dg5[0], dg5[1], dg5[2], (unsigned)dg5[3], (unsigned)dg5[4], got[0], NBLK * 128);

  // NaN is rejected explicitly rather than left to the reduce: every comparison against NaN is
  // false, so std::max(worst, NaN) returns worst and a NaN output would have scored as a PASS.
  // KITE, issue 8 #8125171867. g_nan injects one into an otherwise exact output as the control.
  double worst = 0.0;
  size_t bad = 0;
  if (g_nan) got[7 * 128 + 11] = std::nanf("");
  for (int r = 0; r < 64; ++r) {
    double den = 0.0;
    for (int j = 0; j < 128; ++j) den = std::max(den, std::fabs(ref[(size_t)r * 128 + j]));
    if (den < 1e-30) den = 1e-30;
    for (int j = 0; j < 128; ++j) {
      const double gv = got[(size_t)r * 128 + j], rv2 = ref[(size_t)r * 128 + j];
      if (!std::isfinite(gv) || !std::isfinite(rv2)) { ++bad; continue; }
      worst = std::max(worst, std::fabs(gv - rv2) / den);
    }
  }
  const bool ok = worst < 0.12 && std::isfinite(worst) && bad == 0;
  if (bad) printf("      %zu nonfinite lane(s) in got/ref\n", bad);
  printf("  %-28s C=%-4d NBLK=%d B=%-7s worst per-row rel err %.3e  %s\n",
         tag, C, NBLK, BKMAJOR ? "k-major" : "n-major", worst, ok ? "PASS" : "FAIL");
  if (ok) ++g_pass; else ++g_fail;
  cudaFree(ddbg); cudaFree(dx); cudaFree(dw); cudaFree(dg); cudaFree(dh); cudaFree(db); cudaFree(dout);
}

template <bool BK>
void suite() {
  run<256, 2, BK>("ordinary", 0);
  run<384, 3, BK>("ordinary", 0);
  run<512, 4, BK>("ordinary", 0);
  run<320, 3, BK>("ordinary (padded tail)", 0);
  run<448, 4, BK>("ordinary (padded tail)", 0);
  printf("\n");
  run<384, 3, BK>("per-block offsets, wild rows", 1);
  run<320, 3, BK>("per-block offsets, wild rows", 1);
  printf("\n");
  run<384, 3, BK>("flat block 0 (KITE's case)", 2);
  run<320, 3, BK>("flat block 0 (KITE's case)", 2);
}

int main() {
  printf("gin projection on the GPU, against a float64 LayerNorm-then-project reference\n");
  printf("tolerance 0.12 - e4m3 operands against float64, so ~4e-2 is the expected floor\n");
  printf("\n-- unit: A and W all ones, so every answer must be NBLK*128 exactly --\n");
  run<256, 2, true,  false, true>("all ones", 0);
  run<256, 2, false, false, true>("all ones", 0);
  run<384, 3, true,  false, true>("all ones", 0);

  printf("\n-- bisection: plain quantized matmul, every fused term switched off --\n");
  run<256, 2, true,  true>("raw matmul", 0);
  run<256, 2, false, true>("raw matmul", 0);
  run<384, 3, true,  true>("raw matmul", 0);
  run<384, 3, false, true>("raw matmul", 0);

  printf("\n-- B operand laid out K-major (rows = n, cols = k) --\n");
  suite<true>();
  // N-major is settled, not open: with the plumbing fixed, RAW passed k-major (1.09e-02) and
  // failed n-major (2.05), so fp8 wgmma takes B k-major and the whole n-major suite would only
  // reprint that. One case stays as a control that the probe is sensitive to the B layout at all.
  printf("\n-- control: B laid out N-major. fp8 wgmma wants K-major, so this MUST fail --\n");
  { const int before = g_fail; run<256, 2, false>("n-major (must fail)", 0);
    if (g_fail == before + 1) { --g_fail; ++g_pass; printf("      ^ expected: counted as a PASS\n"); }
    else { printf("      ^ UNEXPECTED PASS: the probe is not sensitive to the B layout\n"); } }

  printf("\n-- control: one NaN injected into an exact output. The reduce MUST catch it --\n");
  { const int before = g_fail; g_nan = true; run<256, 2, true, false, true>("NaN control", 0); g_nan = false;
    if (g_fail == before + 1) { --g_fail; ++g_pass; printf("      ^ expected: counted as a PASS\n"); }
    else { printf("      ^ UNEXPECTED PASS: a NaN output would score as correct\n"); } }
  printf("\n%d passed, %d failed -- %s\n", g_pass, g_fail, g_fail ? "FAILURES" : "all pass");
  return g_fail ? 1 : 0;
}
