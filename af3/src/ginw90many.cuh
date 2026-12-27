// ginw90many.cuh - the wide 8-bit input projection (ginw90K256) with three consumer warpgroups in place of two: the same products, sums and
// stores, so the same bytes. The products are a seventh of ginw90K256's time; the rest is its two warpgroups scaling, converting and storing
// what they multiplied, and normalising the next rows. Here three do that side by side, 64 rows each, a 128-column block at a time (64 sums a
// thread in place of 128), and store a block's two halves in one round. The weights come in 128 x 128 slots (Params::tm_w's box).
// H100 SXM, 1,000 tokens: 256 channels -13%, 320 -7%, 384 -8%, 448 -5% (8-bit keys packed for the attention). Four warpgroups were level
// at 256 to 384 channels and slower above. (ginw90_tu.cu's: after ginw90.cuh.)
#pragma once
#include "ginmoments.cuh"   // (the per-width moment switches; included directly so the file stands alone)
#ifndef LF_GINW90_COEFF_SMEM
#define LF_GINW90_COEFF_SMEM 1
#endif

namespace ginw90 {
template <int C, int NW> struct LayMany {
  static constexpr int CP = (C + 127) & ~127, ROWS = 64 * NW, NTH = 128 * (NW + 1), X = ROWS * CP, STG = NW * 2 * STG_BUF;
  static constexpr int NSL = (232448 - 256 - X - STG) / 16384 < 6 ? (232448 - 256 - X - STG) / 16384 : 6;
#if LF_GINW90_COEFF_SMEM
  // Cache the target widths without shrinking the weight ring; 448/512 channels lack room for all three FP32 vectors.
  static constexpr bool CACHE_COEFF = NW == 3 && (C == 320 || C == 384);
  static constexpr int COEFF_O = X + NSL * 16384 + STG + 256;
  static constexpr int SMEM = COEFF_O + (CACHE_COEFF ? 3 * C * 4 : 0);
  static_assert(!CACHE_COEFF || (COEFF_O > 232448 / 2 && SMEM <= 232448), "ginw90 coefficient cache: one CTA/SM");
  static_assert(!CACHE_COEFF || (COEFF_O % 16 == 0 && (C % 4) == 0), "ginw90 coefficient cache: 16B alignment");
#else
  static constexpr int SMEM = X + NSL * 16384 + STG + 256;
#endif
};
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
template <int OA, int OB>
GW90_DEVI void mma128s8z(float (&d)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
    "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
    "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, da, db, 0, 1, 1;\n}\n"
    : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
      "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
      "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
      "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),
      "=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]),"=f"(d[36]),"=f"(d[37]),"=f"(d[38]),"=f"(d[39]),
      "=f"(d[40]),"=f"(d[41]),"=f"(d[42]),"=f"(d[43]),"=f"(d[44]),"=f"(d[45]),"=f"(d[46]),"=f"(d[47]),
      "=f"(d[48]),"=f"(d[49]),"=f"(d[50]),"=f"(d[51]),"=f"(d[52]),"=f"(d[53]),"=f"(d[54]),"=f"(d[55]),
      "=f"(d[56]),"=f"(d[57]),"=f"(d[58]),"=f"(d[59]),"=f"(d[60]),"=f"(d[61]),"=f"(d[62]),"=f"(d[63])
    : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
}
GW90_DEVI void chunk128s8z(float (&acc)[64], uint64_t da, uint64_t db) {
  const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32), blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mma128s8z<0, 0>(acc, alo, ahi, blo, bhi);
  mma128s8<32, 32, 1>(acc, alo, ahi, blo, bhi);
  mma128s8<64, 64, 1>(acc, alo, ahi, blo, bhi);
  mma128s8<96, 96, 1>(acc, alo, ahi, blo, bhi);
}
GW90_DEVI void chunk128s8Half(float (&acc)[64], uint64_t da, uint64_t db) {
  const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32), blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mma128s8<0, 0, 1>(acc, alo, ahi, blo, bhi);
  mma128s8<32, 32, 1>(acc, alo, ahi, blo, bhi);
}
#endif

template <int C, int NW, bool K8Q8, bool PACK = false, bool STATSIN = false, bool VERIFY = false>
__global__ void __launch_bounds__(LayMany<C, NW>::NTH, 1) ginw90ManyK(const __grid_constant__ Params p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int CP = (C + 127) & ~127;
  constexpr int KC = CP / 128;
  constexpr int NSL64 = C / 64;         // 5, 6, 7, or 8
  constexpr int NB = (4 * C) / 128, NSL = LayMany<C, NW>::NSL, SLOT = 16384, ROWS = LayMany<C, NW>::ROWS;
  constexpr uint32_t SLAB = ROWS * 128u;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;                             // ROWS rows of CP e4m3, 128 columns after 128 columns
  uint8_t* sW = sX + ROWS * CP;                   // weight slots, 128 x 128 each
  uint8_t* sStage = sW + NSL * SLOT;              // two halves of a block a warpgroup
  uint64_t* bars = reinterpret_cast<uint64_t*>(sStage + LayMany<C, NW>::STG);
  uint64_t *wFull = bars, *wEmpty = bars + NSL;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int t64 = PACK ? p.n * ((p.n + 63) / 64) : (int)((p.rows + 63) / 64), tiles = (t64 + NW - 1) / NW;
  const int nIter = tiles > (int)blockIdx.x ? (tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x : 0;
#if LF_GINW90_COEFF_SMEM
  float* const sCoeff = reinterpret_cast<float*>(smem + LayMany<C, NW>::COEFF_O);
  if constexpr (LayMany<C, NW>::CACHE_COEFF) {
    // Immutable model coefficients, published by the existing CTA barrier below; no prescaling or rounding.
    if (nIter > 0) {
      for (int ch = tid; ch < C; ch += LayMany<C, NW>::NTH) {
        sCoeff[ch] = p.gamma[ch];
        sCoeff[C + ch] = p.beta[ch];
        if (p.qb) sCoeff[2 * C + ch] = p.qb[ch];
      }
    }
  }
#endif
  if (tid == 0) {
    for (int s = 0; s < NSL; ++s) { mbar_init(wFull + s, 1); mbar_init(wEmpty + s, 4 * NW); }
    fence_barrier_init();
    prefetch_map(&p.tm_w); prefetch_map(&p.tm_o);
    if constexpr (K8Q8) { prefetch_map(&p.tm_o8); }
    if (p.bias) { prefetch_map(&p.tm_wb); }
    if constexpr (PACK) { prefetch_map(&p.tm_vt); }
  }
  __syncthreads();

  if (wg == 0) {
    setmaxnreg_dec<24>();
    if (warp == 0 && lane == 0) {
      uint32_t w = 0;
      for (int t = 0; t < nIter; ++t) {
        const size_t row0 = ((size_t)blockIdx.x + (size_t)t * gridDim.x) * ROWS;
        const int b0 = row0 < p.wRows ? 0 : NB, b1 = p.bias ? NB + 1 : NB;
        for (int b = b0; b < b1; ++b) {
          const bool isB = (b == NB);
#pragma unroll
          for (int kc = 0; kc < KC; ++kc, ++w) {
            const int s = w % NSL; const uint32_t u = w / NSL;
            if (u > 0) { mbar_wait(wEmpty + s, (u - 1) & 1); }
            if (isB) {
              mbar_expect(wFull + s, 2048u);
              tma_load_3d(sW + s * SLOT, &p.tm_wb, wFull + s, 128 * kc, 0, 0);
            } else {
              mbar_expect(wFull + s, SLOT);
              tma_load_3d(sW + s * SLOT, &p.tm_w, wFull + s, 128 * kc, 128 * b, 0);
            }
          }
        }
      }
    }
    __syncwarp();
    return;
  }

  setmaxnreg_inc<NW == 4 ? 112 : 160>();     // (640 threads start with 96 each: 61,440 in all)
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const int sg = lane >> 3, slane = lane & 7;
  const unsigned sgMask = 0xffu << (sg * 8);
  const uint32_t sX_u = smem_u32(sX), sW_u = smem_u32(sW);
  const int bar = 1 + cw;
  const bool elect = wiw == 0 && lane == 0;
  const unsigned n = (unsigned)p.n;
  const float scQ = scaleOf(p.mxQBits), inv = 1.f / (16.f * scQ);
  const float invQ = inv * (p.qScaleLog2e * 0.25f), invK = inv * 4.f, invG = inv * 16.f;
  const float invV = PACK ? inv * 0.0625f : K8Q8 ? inv * p.vs : inv;   // (with 8-bit Q, K and G this store writes V alone)
  const float invB = p.bias ? (1.4426950408889634f / (16.f * scaleOf(p.mxBBits))) : 0.f;
  uint32_t w = 0;

  for (int t = 0; t < nIter; ++t) {
    const size_t row0 = ((size_t)blockIdx.x + (size_t)t * gridDim.x) * ROWS;
    const size_t wg0 = row0 + 64 * cw;
    const unsigned KT = (n + 63u) / 64u, wt = (unsigned)(wg0 >> 6), prow = PACK ? wt / KT : 0u, kt = PACK ? wt - prow * KT : 0u;
    if (t > 0) named_bar_sync(bar, 128);

    // ---- 8-lane/row LDG.128 -> STS.64 fused bf16->e4m3 LayerNorm (4 rows/warp in parallel, zero STS.16!)
    {
      const size_t base = wg0 + 16 * wiw;
#pragma unroll 1
      for (int u4 = 0; u4 < 16; u4 += 4) {
        const size_t qq = base + u4 + sg;
        size_t src = p.q0 + qq;
        bool ok = qq < p.rows;
        if constexpr (PACK) {
          const unsigned tok = kt * 64u + 16u * wiw + u4 + sg;
          ok = tok < n && prow < n;
          src = p.tr ? (size_t)tok * n + prow : (size_t)prow * n + tok;
        } else if (p.tr) { const unsigned U = (unsigned)src, a = U / n; src = (size_t)(U - a * n) * n + a; }
        const __nv_bfloat16* rp = p.pair + src * C;
        uint4 raw[NSL64];         // (the row's bf16 pairs as they came: half the registers of 32-bit values)
        float s = 0.f, ss = 0.f;
#pragma unroll
        for (int sl = 0; sl < NSL64; ++sl) {
          const uint4 x = ok ? __ldg(reinterpret_cast<const uint4*>(rp + sl * 64 + (slane << 3))) : make_uint4(0u, 0u, 0u, 0u);
          raw[sl] = x;
          auto add = [&](uint32_t u) { const float a = bflo(u), b = bfhi(u); s += a; ss = fmaf(a, a, ss); s += b; ss = fmaf(b, b, ss); };
          // STATSIN: the producing gout already summed and squared these channels. VERIFY keeps the
          // reduction so the output stays bit-identical and the two can be compared.
          if constexpr (!STATSIN) { add(x.x); add(x.y); add(x.z); add(x.w); }
          else { (void)add; }
        }
        if constexpr (STATSIN) {
          // The eight lanes of a row group share src, so this is ONE broadcast load per row, not
          // eight, and it replaces the whole eight-lane butterfly below. Loaded after the transpose
          // that produced src, and guarded by ok, so it indexes the row being normalised (KITE,
          // issue 5 #8107967882).
          if (ok) { const float2 st = __ldg(p.statsIn + src); s = st.x; ss = st.y; }
        } else {
#pragma unroll
          for (int o = 4; o; o >>= 1) {
            s += __shfl_xor_sync(sgMask, s, o);
            ss += __shfl_xor_sync(sgMask, ss, o);
          }
        }
        // VERIFY (LF_GIN_VERIFY): the reduction above ran and IS used, so output is bit-identical
        // to stock; the moments are loaded only to be compared. A transposed read is in bounds and
        // exact in either tree, so an A/B's md5 cannot tell a correct reader from a wrong one -
        // this can. It also answers the stale-sink case without knowing where the schedule chunks
        // (KITE, issue 5 #8110502435): rows compared is reported alongside mismatches, so a run
        // that never armed is distinguishable from one that armed and agreed.
        // A tolerance on the MOMENTS is not a tolerance on what the moments are used for
        // (KITE, issue 5 #8112777578). At C=320 a row [1.5, 1, ..., 1] has (320.5, 321.25) and
        // its all-ones neighbour (320, 320): 0.156% and 0.389% apart, both inside 1%, yet the
        // variance is a small difference of two large numbers and goes 7.788e-4 -> 0, so the
        // first channel normalises to 17.7470 instead of 158.1139, a difference of 140.3669 (the
        // 1e-5f below is in BOTH variances, as the consumer has it). The check that matters is on the
        // normalised channel, so that is what is measured here; the moment check is kept, with
        // its comparisons inverted so that a NaN fails them instead of passing.
        if constexpr (VERIFY) {
          if (ok && p.statsIn) {
            // The injected swap moves ONLY what the comparison reads, so the kernel's own output
            // is untouched and the arm stays a pure measurement of the predicate. XOR 1 takes the
            // neighbouring pair element, guarded so an odd n cannot step past the plane.
            const size_t vsrc = (p.statsSwap && (src ^ (size_t)1) < (size_t)p.n * (size_t)p.n)
                                    ? (src ^ (size_t)1) : src;
            const float2 st = __ldg(p.statsIn + vsrc);
            // Counted HERE, before the warp max and before anything derived from st
            // (KITE, issue 5 #8112820000): a NaN moment makes every difference below NaN, and
            // fmaxf returns its finite operand, so the maximum would quietly drop it.
            //
            // BOTH sides, not only the loaded one (KITE, issue 5 #8113785097; checked against the
            // predicate in issue 8 #8123077872). `bad` below tests the moments RELATIVELY -
            // fabsf(st.y - ss) <= 1e-2f * fmaxf(1.f, fabsf(ss)) - and at ss = +Inf the bound is
            // itself +Inf, so Inf <= Inf holds and a locally infinite second moment compares EQUAL
            // to a loaded (0, 0). A BF16 row of [2^64, -2^64, 0, ...] reduces to (0, +Inf) and was
            // passing; the same pair the other way round was flagged, because only `st` was
            // checked. Note it is infinity specifically, not nonfinite in general: a local NaN
            // already fails, since a NaN operand makes the <= false and the negation true.
            //
            // The run that found it also shows what it looked like from outside. In that row
            // rL = rsqrtf(Inf + 1e-5) = 0 against rR = rsqrtf(1e-5) = 316.2, so the worst
            // normalised channel came out 5.833e21 - finite, so vcnt[3] recorded it - while
            // vcnt[1] stayed zero. vcnt[3] > 0 with vcnt[1] == 0 is contradictory on its own
            // terms and is the signature to assert on.
            //
            // This widens vcnt[2] from "the loaded moments were nonfinite" to "either side's
            // were", which is what a verification counter should have been counting.
            const bool nf = !isfinite(st.x) || !isfinite(st.y) || !isfinite(s) || !isfinite(ss);
            if (nf && slane == 0) atomicAdd(p.vcnt + 2, 1ull);
            const float mR = st.x * (1.f / C);
            const float rR = rsqrtf(fmaxf(st.y * (1.f / C) - mR * mR, 0.f) + 1e-5f), nR = -mR * rR;
            const float mL = s * (1.f / C);
            const float rL = rsqrtf(fmaxf(ss * (1.f / C) - mL * mL, 0.f) + 1e-5f), nL = -mL * rL;
            float worst = 0.f;
#pragma unroll
            for (int sl = 0; sl < NSL64; ++sl) {
              auto d = [&](uint32_t u) {
                const float a = bflo(u), b = bfhi(u);
                worst = fmaxf(worst, fabsf(fmaf(a, rR, nR) - fmaf(a, rL, nL)));
                worst = fmaxf(worst, fabsf(fmaf(b, rR, nR) - fmaf(b, rL, nL)));
              };
              d(raw[sl].x); d(raw[sl].y); d(raw[sl].z); d(raw[sl].w);
            }
#pragma unroll
            for (int o = 4; o; o >>= 1) worst = fmaxf(worst, __shfl_xor_sync(sgMask, worst, o));
            if (slane == 0) {
              atomicAdd(p.vcnt + 0, 1ull);                       // rows compared, the coverage count
              // worst normalised-channel difference over the whole run, as an ordered bit
              // pattern (valid for non-negative floats; a NaN sorts above every finite one)
              if (worst > 0.f || isnan(worst))
                atomicMax(p.vcnt + 3, (unsigned long long)__float_as_uint(worst));
              const bool bad = nf || !(fabsf(st.x - s) <= 1e-2f * fmaxf(1.f, fabsf(s))) ||
                                     !(fabsf(st.y - ss) <= 1e-2f * fmaxf(1.f, fabsf(ss)));
              if (bad) {
                const unsigned long long m = atomicAdd(p.vcnt + 1, 1ull);
                if (m < 5) printf("GIN-VERIFY MISMATCH src=%llu reduced=(%.4f,%.4f) stats=(%.4f,%.4f) worstNorm=%.4f\n",
                                  (unsigned long long)src, s, ss, st.x, st.y, worst);
              }
            }
          }
        }
        const float mean = s * (1.f / C);
        const float r = rsqrtf(fmaxf(ss * (1.f / C) - mean * mean, 0.f) + 1e-5f);
        const float nmr = -mean * r;
        const uint32_t trow = (uint32_t)(64 * cw + 16 * wiw + u4 + sg);
#pragma unroll
        for (int sl = 0; sl < NSL64; ++sl) {
          const int ch = sl * 64 + (slane << 3);
#if LF_GINW90_COEFF_SMEM
          const float4 g0 = LayMany<C, NW>::CACHE_COEFF ? *reinterpret_cast<const float4*>(sCoeff + ch) : __ldg(reinterpret_cast<const float4*>(p.gamma + ch));
          const float4 g1 = LayMany<C, NW>::CACHE_COEFF ? *reinterpret_cast<const float4*>(sCoeff + ch + 4) : __ldg(reinterpret_cast<const float4*>(p.gamma + ch + 4));
          const float4 b0 = LayMany<C, NW>::CACHE_COEFF ? *reinterpret_cast<const float4*>(sCoeff + C + ch) : __ldg(reinterpret_cast<const float4*>(p.beta + ch));
          const float4 b1 = LayMany<C, NW>::CACHE_COEFF ? *reinterpret_cast<const float4*>(sCoeff + C + ch + 4) : __ldg(reinterpret_cast<const float4*>(p.beta + ch + 4));
#else
          const float4 g0 = __ldg(reinterpret_cast<const float4*>(p.gamma + ch));
          const float4 g1 = __ldg(reinterpret_cast<const float4*>(p.gamma + ch + 4));
          const float4 b0 = __ldg(reinterpret_cast<const float4*>(p.beta + ch));
          const float4 b1 = __ldg(reinterpret_cast<const float4*>(p.beta + ch + 4));
#endif
          const uint32_t w0 = cvt_e4x2(fmaf(fmaf(bflo(raw[sl].x), r, nmr), g0.x, b0.x) * 16.f, fmaf(fmaf(bfhi(raw[sl].x), r, nmr), g0.y, b0.y) * 16.f) |
                              (cvt_e4x2(fmaf(fmaf(bflo(raw[sl].y), r, nmr), g0.z, b0.z) * 16.f, fmaf(fmaf(bfhi(raw[sl].y), r, nmr), g0.w, b0.w) * 16.f) << 16);
          const uint32_t w1 = cvt_e4x2(fmaf(fmaf(bflo(raw[sl].z), r, nmr), g1.x, b1.x) * 16.f, fmaf(fmaf(bfhi(raw[sl].z), r, nmr), g1.y, b1.y) * 16.f) |
                              (cvt_e4x2(fmaf(fmaf(bflo(raw[sl].w), r, nmr), g1.z, b1.z) * 16.f, fmaf(fmaf(bfhi(raw[sl].w), r, nmr), g1.w, b1.w) * 16.f) << 16);
          const uint32_t s128 = (uint32_t)(sl >> 1), h64 = (uint32_t)(sl & 1);
          const uint32_t cb = h64 * 64u + (uint32_t)(slane << 3);
          const uint32_t off = swz128(trow, cb & ~15u) + (cb & 15u);
          asm volatile("st.shared.v2.b32 [%0], {%1,%2};\n"
                       :: "r"(sX_u + s128 * SLAB + off), "r"(w0), "r"(w1) : "memory");
        }
        if constexpr (C == 320 || C == 448) {
          const uint32_t cbz = 64u + (uint32_t)(slane << 3);
          const uint32_t offz = swz128(trow, cbz & ~15u) + (cbz & 15u);
          asm volatile("st.shared.v2.b32 [%0], {%1,%2};\n"
                       :: "r"(sX_u + (uint32_t)(KC - 1) * SLAB + offz), "r"(0u), "r"(0u) : "memory");
        }
      }
    }
    fence_proxy_async();
    named_bar_sync(bar, 128);

    auto products = [&](auto&& one) {
#pragma unroll
      for (int kc = 0; kc < KC; ++kc, ++w) {
        const int s = w % NSL;
        mbar_wait(wFull + s, (w / NSL) & 1);
        wgmma_fence();
        one(kc, smem_desc128(sX_u + (uint32_t)kc * SLAB + (uint32_t)(cw * 8192)), smem_desc128(sW_u + (uint32_t)(s * SLOT)));
        wgmma_commit();
        if (kc) {
          wgmma_wait1();
          __syncwarp();
          if (lane == 0) { mbar_arrive(wEmpty + (w - 1) % NSL); }
        }
      }
      wgmma_wait0();
      __syncwarp();
      if (lane == 0) { mbar_arrive(wEmpty + (w - 1) % NSL); }
    };

    auto epilogue128 = [&](float (&acc)[64], int b) {
      fence_regs(acc);
      const int mtx = lane >> 3, srow = 16 * wiw + (lane & 7) + 8 * (mtx & 1);
      const uint32_t sw128 = (uint32_t)(srow & 7), sw64 = (uint32_t)((srow >> 1) & 3), sb_u = smem_u32(sStage) + (uint32_t)(cw * 2 * STG_BUF);
      const bool wide = prow < n;
      auto secOf = [&](int h) { return (128 * b + 64 * h) / C; };
      uint32_t o[2][16];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int col0 = 128 * b + 64 * h, sec = secOf(h), loc0 = col0 - sec * C;
        if (K8Q8 && sec != 2) {
          const float sc = (sec == 0) ? invQ : (sec == 1 ? invK : invG);
          const bool gate = (sec == 3) && (p.qb != nullptr);
#pragma unroll
          for (int c = 0; c < 8; c += 2) {
            const int cc = 8 * h + c;
            float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
            if (gate) {
#if LF_GINW90_COEFF_SMEM
              const float4 bv = LayMany<C, NW>::CACHE_COEFF ? *reinterpret_cast<const float4*>(sCoeff + 2 * C + loc0 + 8 * c + 4 * q) : __ldg(reinterpret_cast<const float4*>(p.qb + loc0 + 8 * c + 4 * q));
#else
              const float4 bv = __ldg(reinterpret_cast<const float4*>(p.qb + loc0 + 8 * c + 4 * q));
#endif
              b0 = bv.x * 16.f; b1 = bv.y * 16.f; b2 = bv.z * 16.f; b3 = bv.w * 16.f;
            }
            const uint32_t eA0 = cvt_e4x2(fmaf(acc[4 * cc], sc, b0), fmaf(acc[4 * cc + 1], sc, b1));
            const uint32_t eB0 = cvt_e4x2(fmaf(acc[4 * cc + 2], sc, b0), fmaf(acc[4 * cc + 3], sc, b1));
            const uint32_t eA1 = cvt_e4x2(fmaf(acc[4 * (cc + 1)], sc, b2), fmaf(acc[4 * (cc + 1) + 1], sc, b3));
            const uint32_t eB1 = cvt_e4x2(fmaf(acc[4 * (cc + 1) + 2], sc, b2), fmaf(acc[4 * (cc + 1) + 3], sc, b3));
            o[h][c] = eA0 | (eA1 << 16);
            o[h][c + 1] = eB0 | (eB1 << 16);
          }
        } else if (PACK) {       // (as ginw90K256: a head's 32 channels x 64 keys of e4m3, 2 KB, the keys in a fragment's order)
#pragma unroll
          for (int c = 0; c < 8; ++c) {
            const int cc = 8 * h + c;
            const uint32_t v = cvt_e4x2(acc[4 * cc] * invV, acc[4 * cc + 1] * invV) | (cvt_e4x2(acc[4 * cc + 2] * invV, acc[4 * cc + 3] * invV) << 16);
            const uint32_t x = __shfl_xor_sync(0xffffffffu, v, 4);
            o[h][c] = (g & 1) ? __byte_perm(x, v, 0x7351u) : __byte_perm(v, x, 0x6240u);
          }
        } else {
          const bool gate = !K8Q8 && (sec == 3) && (p.qb != nullptr);
#pragma unroll
          for (int c = 0; c < 8; ++c) {
            const int cc = 8 * h + c;
            float b0 = 0.f, b1 = 0.f;
            if (gate) {
#if LF_GINW90_COEFF_SMEM
              const float2 bv = LayMany<C, NW>::CACHE_COEFF ? *reinterpret_cast<const float2*>(sCoeff + 2 * C + loc0 + 8 * c + 2 * q) : __ldg(reinterpret_cast<const float2*>(p.qb + loc0 + 8 * c + 2 * q));
#else
              const float2 bv = __ldg(reinterpret_cast<const float2*>(p.qb + loc0 + 8 * c + 2 * q));
#endif
              b0 = bv.x; b1 = bv.y;
            }
            o[h][2 * c] = pack_h2(fmaf(acc[4 * cc], invV, b0), fmaf(acc[4 * cc + 1], invV, b1));
            o[h][2 * c + 1] = pack_h2(fmaf(acc[4 * cc + 2], invV, b0), fmaf(acc[4 * cc + 3], invV, b1));
          }
        }
      }
      if (elect) { tma_wait_all(); }
      named_bar_sync(bar, 128);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int sec = secOf(h);
        const uint32_t sb = sb_u + (uint32_t)(h * STG_BUF);
        if (K8Q8 && sec != 2) {
#pragma unroll
          for (int c2 = 0; c2 < 2; ++c2) {
            const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
            const uint32_t at = PACK && sec == 1 ? (uint32_t)c2 * 2048u + (uint32_t)srow * 32u + (((uint32_t)(mtx >> 1) ^ (((uint32_t)srow >> 2) & 1u)) << 4)
                                                 : (uint32_t)srow * 64u + ((gran ^ sw64) << 4);
            stsm_x4(sb + at, o[h][4 * c2], o[h][4 * c2 + 1], o[h][4 * c2 + 2], o[h][4 * c2 + 3]);
          }
        } else if (PACK) {
          const uint32_t kOff = (uint32_t)(16 * wiw + 4 * (g >> 1));
#pragma unroll
          for (int c = 0; c < 8; ++c) {
            const uint32_t chan = (uint32_t)(8 * (c & 3) + 2 * q + (g & 1));
            asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(sb + (uint32_t)(c >> 2) * 2048u + chan * 64u + (kOff ^ (((chan >> 1) & 3u) << 4))), "r"(o[h][c]) : "memory");
          }
        } else {
#pragma unroll
          for (int c2 = 0; c2 < 4; ++c2) {
            const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
            stsm_x4(sb + (uint32_t)srow * 128u + ((gran ^ sw128) << 4), o[h][4 * c2], o[h][4 * c2 + 1], o[h][4 * c2 + 2], o[h][4 * c2 + 3]);
          }
        }
      }
      fence_proxy_async();
      named_bar_sync(bar, 128);
      if (elect && wide) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int col0 = 128 * b + 64 * h, sec = secOf(h), loc0 = col0 - sec * C;
          const uint32_t sb = sb_u + (uint32_t)(h * STG_BUF);
          const void* sp = sStage + (cw * 2 + h) * STG_BUF;
          if constexpr (PACK) {
            if (sec == 1) {
              const uint64_t d = (uint64_t)(p.kvPack + (((size_t)(prow >> 2) * KT + kt) * p.heads + (loc0 >> 5)) * 16384u + (prow & 3u) * 2048u);
              bulk_store(d, sb, 2048u); bulk_store(d + 16384u, sb + 2048u, 2048u);
            } else if (sec == 2) {
              tma_store_3d(&p.tm_vt, sp, (int)((prow & 3u) * 128u), 0, (int)(((prow >> 2) * KT + kt) * (unsigned)p.heads) + (loc0 >> 5));
            } else {
              tma_store_3d(&p.tm_o8, sp, (sec == 0 ? 0 : C) + loc0, (int)(kt * 64u), (int)prow);
            }
          } else if (K8Q8 && sec != 2) {
            tma_store_3d(&p.tm_o8, sp, (sec == 0) ? loc0 : (sec == 1 ? (2 * C + loc0) : (6 * C + loc0)), (int)wg0, 0);
          } else {
            tma_store_3d(&p.tm_o, sp, col0, (int)wg0, 0);
          }
        }
        tma_commit();
      }
    };

    auto storeBias16 = [&](float (&acc)[8]) {
      fence_regs(acc);
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const size_t row = wg0 + 16 * wiw + g + 8 * rr;
        unsigned qa, qb_;
        if constexpr (PACK) {
          qa = prow; qb_ = kt * 64u + 16u * wiw + g + 8u * rr;
          if (qb_ >= n || qa >= n) { continue; }
        } else {
          if (row >= p.rows) { continue; }
          const unsigned Q = (unsigned)(p.q0 + row); qa = Q / n; qb_ = Q - qa * n;
        }
        const unsigned a = p.tr ? qb_ : qa, b_ = p.tr ? qa : qb_;
        const size_t i = p.swap ? b_ : a, jj = p.swap ? a : b_;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int h = 8 * c + 2 * q + e;
            if (h < p.heads) { p.bias[((size_t)h * n + i) * p.stride + jj] = __float2half(invB * acc[4 * c + 2 * rr + e]); }
          }
        }
      }
    };

    if (row0 < p.wRows) {
      float acc[64];
#pragma unroll 1
      for (int b = 0; b < NB; ++b) {
        products([&](int kc, uint64_t dx, uint64_t dw) {
          if (kc == 0) chunk128s8z(acc, dx, dw);
          else if ((C % 128) == 64 && kc == KC - 1) chunk128s8Half(acc, dx, dw);
          else chunk128s8<0>(acc, dx, dw);
        });
        epilogue128(acc, b);
      }
    }
    if (p.bias) {
      float acc[8];
      products([&](int kc, uint64_t dx, uint64_t dw) { if (kc == 0) chunk16s8<1>(acc, dx, dw); else chunk16s8<0>(acc, dx, dw); });
      storeBias16(acc);
    }
  }
  if (elect) tma_wait_all();
#else
  if (threadIdx.x == 0) __trap();
#endif
}

void launchE4_ManyTU(int C, unsigned grid, bool pack, const Params& p, cudaStream_t stream) {
  auto go = [&](auto c) {
    constexpr int CC = decltype(c)::value;
    using L = LayMany<CC, 3>;
    if (pack) {
      // The moment reader, at the widths whose producer publishes them. The VERIFY arm takes
      // precedence and keeps STATSIN false, so its output is the stock output.
      if constexpr (ginmoments::at(CC)) {
        if (p.statsIn && p.vcnt) {
          static LF_TLS bool av = false;
          lf_tu::setSmemOnce((ginw90ManyK<CC, 3, true, true, false, true>), av, (size_t)L::SMEM, "ginw90::ginw90ManyK<C,3,1,PACK,VERIFY>");
          ginw90ManyK<CC, 3, true, true, false, true><<<grid, L::NTH, L::SMEM, stream>>>(p);
          return;
        }
        if (p.statsIn) {
          static LF_TLS bool as = false;
          lf_tu::setSmemOnce((ginw90ManyK<CC, 3, true, true, true>), as, (size_t)L::SMEM, "ginw90::ginw90ManyK<C,3,1,PACK,STATSIN>");
          ginw90ManyK<CC, 3, true, true, true><<<grid, L::NTH, L::SMEM, stream>>>(p);
          return;
        }
      }
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((ginw90ManyK<CC, 3, true, true>), a, (size_t)L::SMEM, "ginw90::ginw90ManyK<C,3,1,PACK>");
      ginw90ManyK<CC, 3, true, true><<<grid, L::NTH, L::SMEM, stream>>>(p);
    } else {
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((ginw90ManyK<CC, 3, true>), a, (size_t)L::SMEM, "ginw90::ginw90ManyK<C,3,1>");
      ginw90ManyK<CC, 3, true><<<grid, L::NTH, L::SMEM, stream>>>(p);
    }
  };
  if (C == 256) go(std::integral_constant<int, 256>{});
  else if (C == 320) go(std::integral_constant<int, 320>{});
  else if (C == 384) go(std::integral_constant<int, 384>{});
  else if (C == 448) go(std::integral_constant<int, 448>{});
  else go(std::integral_constant<int, 512>{});
}
}  // namespace ginw90
