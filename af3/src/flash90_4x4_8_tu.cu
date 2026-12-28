// 8-bit Hopper 4x4 PV_HACC triangle attention kernels.
#include "flash90_4x4_common.cuh"

namespace fl90 {
// The last fragment's codes of a row are kept in their registers until its product is done by folding their top bit into the
// overflow mask. A code's sign is 0 in a real row; in a padding row (n % 4 != 0), whose packed keys nobody writes, it is whatever
// memory held, so it goes to that row's own bit, which writeOut4x4 reads for a live row alone. (In row 0's it sent warm OpenDDE
// jobs to the FP32 rerun.)
FL90_DEVI uint32_t pinRow(uint32_t code, uint32_t bit) { return (code >> 31) ? bit : 0u; }

#if LF_FL_SP_PASSES != 0
// Bias-only Hopper block-sparse tile selector (per-QT adaptive smooth b_lse + per-row rescue, H <= 16, tiles in [4, 32], N <= 2048).
// Buffer layout (shared with wide-model consumers):
//   buf[0..15] : header {mode=1, spDiag, tiles, heads}
//   buf + 16   : qtMaskG[h * 32 + qt] (uint32_t bitmask per head & query tile; 2,112 B total at H=16)
// Computes per-query-row tile log2-sum-exp with per-query max before exp2f (zero FP32 underflow at large negative offsets),
// exact partial-tile true mass esum / (qcnt * 64), and per-row tile rescue keeping every tile carrying >= rowTileFrac of any
// live query row's bias-only softmax mass (falling back dense on non-finite values or empty live rows).
template <bool BIAS_T>
__global__ void __launch_bounds__(640, 1) streamRows8_spSelK(const __grid_constant__ Params p) {
#if LF_FL90
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int n = p.n, tiles = (n + 63) / 64;
  uint32_t* buf = p.spBuf;
  uint32_t* qtMaskG = buf + 16;
  constexpr int spK = LF_FL_SP_MIN_K;
  constexpr int spDiag = LF_FL_SP_DIAG;
  constexpr float spTau = (float)LF_FL_SP_TAU_X10 * 0.1f;
  constexpr float rowTileFrac = (float)LF_FL_SP_ROW_TILE_PCT * 0.01f;
  auto warpMax = [](float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, off));
    return v;
  };
  auto warpSum = [](float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(~0u, v, off);
    return v;
  };
  const uint32_t fullM = (tiles >= 32) ? 0xffffffffu : ((1u << tiles) - 1u);
  const int h = (int)blockIdx.x / tiles, qt = (int)blockIdx.x - h * tiles;
  const int qcnt = (qt * 64 + 64 <= n) ? 64 : (n - qt * 64);
  uint64_t* sBar = reinterpret_cast<uint64_t*>(smem + 65536);
  float* sLse = reinterpret_cast<float*>(smem + 65536 + 64);          // [32] tile-level true-mass log2 LSE
  uint32_t* sMeta = reinterpret_cast<uint32_t*>(smem + 65536 + 256);  // [0]=badFlag, [1]=baseMask, [2]=rescueMask
  // Different rows of one tile are read by different lanes of the same warp.
  // Pad by one word so the 32 lanes address distinct banks in both directions.
  constexpr int rowPitch = 33;
  static_assert(512 + 64 * rowPitch * sizeof(float) <= 9216, "row LSE fits selector scratch");
  float* sRowLse = reinterpret_cast<float*>(smem + 65536 + 512);
  if (tid == 0) {
    barInit(sBar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    sMeta[0] = 0u; sMeta[1] = 0u; sMeta[2] = 0u;
  }
  __syncthreads();
  PDL_WAIT();
  uint32_t ph = 0u;
  uint32_t localBad = 0u;
  for (int kt0 = 0; kt0 < tiles; kt0 += 8, ph ^= 1u) {
    const int cnt = (tiles - kt0 < 8) ? (tiles - kt0) : 8;
    if (tid == 0) {
      barExpect(sBar, (uint32_t)(cnt * 8192));
      for (int j = 0; j < cnt; ++j) {
        if constexpr (BIAS_T) { tma3(su(smem) + (uint32_t)(j * 8192), &p.mb, sBar, qt * 64, (kt0 + j) * 64, h); }
        else                  { tma3(su(smem) + (uint32_t)(j * 8192), &p.mb, sBar, (kt0 + j) * 64, qt * 64, h); }
      }
    }
    barWait(sBar, ph);
    if (warp < cnt) {
      const int kt = kt0 + warp;
      const int kcnt = (kt * 64 + 64 <= n) ? 64 : (n - kt * 64);
      const uint8_t* tPtr = smem + warp * 8192;
      if constexpr (!BIAS_T) {
        // 4 lanes per query row (tig = lane & 3), all 32 lanes stay converged across warp shuffles.
        const int tig = lane & 3;
        for (int r0 = 0; r0 < qcnt; r0 += 8) {
          const int q_loc = r0 + (lane >> 2);
          const bool qValid = (q_loc < qcnt);
          const int c0 = tig * 2, c1 = tig * 2 + 1;
          uint4 u0{}, u1{};
          if (qValid) {
            u0 = *reinterpret_cast<const uint4*>(tPtr + q_loc * 128 + ((c0 ^ (q_loc & 7)) << 4));
            u1 = *reinterpret_cast<const uint4*>(tPtr + q_loc * 128 + ((c1 ^ (q_loc & 7)) << 4));
          }
          const half* h0 = reinterpret_cast<const half*>(&u0);
          const half* h1 = reinterpret_cast<const half*>(&u1);
          float rmx = -1e30f;
          int hasFin = 0;
          if (qValid) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              if (c0 * 8 + e < kcnt) {
                const float v = __half2float(h0[e]);
                if (isnan(v) || (isinf(v) && v > 0.f)) localBad = 1u;
                else if (!isinf(v)) { rmx = fmaxf(rmx, v); hasFin = 1; }
              }
              if (c1 * 8 + e < kcnt) {
                const float v = __half2float(h1[e]);
                if (isnan(v) || (isinf(v) && v > 0.f)) localBad = 1u;
                else if (!isinf(v)) { rmx = fmaxf(rmx, v); hasFin = 1; }
              }
            }
          }
          rmx = fmaxf(rmx, __shfl_xor_sync(~0u, rmx, 1));
          rmx = fmaxf(rmx, __shfl_xor_sync(~0u, rmx, 2));
          hasFin |= __shfl_xor_sync(~0u, hasFin, 1);
          hasFin |= __shfl_xor_sync(~0u, hasFin, 2);
          float esum = 0.f;
          if (qValid && hasFin) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              if (c0 * 8 + e < kcnt) {
                const float v = __half2float(h0[e]);
                if (!isnan(v) && !isinf(v)) esum += exp2f(v - rmx);
              }
              if (c1 * 8 + e < kcnt) {
                const float v = __half2float(h1[e]);
                if (!isnan(v) && !isinf(v)) esum += exp2f(v - rmx);
              }
            }
          }
          esum += __shfl_xor_sync(~0u, esum, 1);
          esum += __shfl_xor_sync(~0u, esum, 2);
          if (qValid && tig == 0) {
            sRowLse[q_loc * rowPitch + kt] = (hasFin && esum > 0.f) ? (rmx + log2f(esum)) : -1e30f;
          }
        }
      } else {
        // BIAS_T == true: SMEM row is key k_loc, SMEM col is query q_loc.
        for (int s = 0; s < 2; ++s) {
          const int q_loc = lane + s * 32;
          if (q_loc >= qcnt) continue;
          const int qBlk = q_loc >> 3, qEl = q_loc & 7;
          float rmx = -1e30f;
          int hasFin = 0;
          for (int k_loc = 0; k_loc < kcnt; ++k_loc) {
            const half hv = *reinterpret_cast<const half*>(tPtr + k_loc * 128 + (((qBlk ^ (k_loc & 7)) << 4) + (qEl << 1)));
            const float v = __half2float(hv);
            if (isnan(v) || (isinf(v) && v > 0.f)) localBad = 1u;
            else if (!isinf(v)) { rmx = fmaxf(rmx, v); hasFin = 1; }
          }
          float esum = 0.f;
          if (hasFin) {
            for (int k_loc = 0; k_loc < kcnt; ++k_loc) {
              const half hv = *reinterpret_cast<const half*>(tPtr + k_loc * 128 + (((qBlk ^ (k_loc & 7)) << 4) + (qEl << 1)));
              const float v = __half2float(hv);
              if (!isnan(v) && !isinf(v)) esum += exp2f(v - rmx);
            }
          }
          sRowLse[q_loc * rowPitch + kt] = (hasFin && esum > 0.f) ? (rmx + log2f(esum)) : -1e30f;
        }
      }
    }
    __syncthreads();
  }
  if (localBad) atomicOr(&sMeta[0], 1u);
  __syncthreads();

  // Tile-level true-mass log2 LSE (exact equivalent of log2(sum_{r,k} 2^{B[r,k]} / (qcnt * 64)))
  for (int kt = warp; kt < tiles; kt += 20) {
    float mxR = -1e30f;
    for (int r = lane; r < qcnt; r += 32) mxR = fmaxf(mxR, sRowLse[r * rowPitch + kt]);
    mxR = warpMax(mxR);
    float sumR = 0.f;
    if (mxR > -1e20f) {
      for (int r = lane; r < qcnt; r += 32) {
        const float v = sRowLse[r * rowPitch + kt];
        if (v > -1e20f) sumR += exp2f(v - mxR);
      }
      sumR = warpSum(sumR);
    }
    if (lane == 0) {
      const float massDen = (float)(qcnt > 0 ? (qcnt * 64) : 1);
      sLse[kt] = (mxR > -1e20f && sumR > 0.f) ? (mxR + log2f(sumR / massDen + 1e-12f)) : -1e30f;
    }
  }
  __syncthreads();

  // Initial tile-level mask (warp 0)
  if (warp == 0) {
    const float myLse = (lane < tiles) ? sLse[lane] : -1e30f;
    const float gMaxLse = warpMax(myLse);
    const float relLse2 = (lane < tiles && myLse > -1e20f && gMaxLse > -1e20f) ? (myLse - gMaxLse) : -1e30f;
    int rk = 0;
    for (int j = 0; j < tiles; ++j) {
      const float vj = __shfl_sync(~0u, myLse, j);
      rk += (vj > myLse) || (vj == myLse && j < lane);
    }
    const bool keep = (lane < tiles) && ((relLse2 >= -spTau) || (rk < (spK > 0 ? spK : 3)));
    uint32_t m = __ballot_sync(~0u, keep);
    if constexpr ((spDiag & 1) != 0) { m |= (1u << qt); }
    if constexpr ((spDiag & 4) != 0) { if (qt > 0) m |= (1u << (qt - 1)); if (qt + 1 < tiles) m |= (1u << (qt + 1)); }
    m &= fullM;
    if (__popc(m) < 3) m = (m | 7u) & fullM;
    if (sMeta[0] != 0u || !(gMaxLse > -1e20f)) m = fullM;
    if (lane == 0) sMeta[1] = m;
  }
  __syncthreads();

  // Per-row tile rescue: keep every tile carrying >= rowTileFrac of any live query row's bias-only softmax mass,
  // using each row's own max before exp2f (zero FP32 underflow); fall back dense on non-finite or empty live rows.
  const uint32_t baseM = sMeta[1];
  if (baseM != fullM && rowTileFrac > 0.f && rowTileFrac < 1.f) {
    uint32_t myRescue = 0u;
    for (int r = warp; r < qcnt; r += 20) {
      const float rl = (lane < tiles) ? sRowLse[r * rowPitch + lane] : -1e30f;
      const int badLane = (lane < tiles) && (isnan(rl) || isinf(rl));
      const float rowMax = warpMax(rl);
      const float w = (lane < tiles && rl > -1e20f && rowMax > -1e20f) ? exp2f(rl - rowMax) : 0.f;
      const float zAll = warpSum(w);
      if (__any_sync(~0u, badLane) || !(rowMax > -1e20f) || !(zAll > 0.f) || isnan(zAll) || isinf(zAll)) {
        myRescue = fullM;
        break;
      }
      myRescue |= __ballot_sync(~0u, (lane < tiles) && (w >= rowTileFrac * zAll));
    }
    if (lane == 0 && myRescue != 0u) atomicOr(&sMeta[2], myRescue);
  }
  __syncthreads();

  if (tid == 0) {
    uint32_t m = (sMeta[1] | sMeta[2]) & fullM;
    if (__popc(m) < 3) m = (m | 7u) & fullM;
    qtMaskG[h * 32 + qt] = m;
    if (blockIdx.x == 0) {
      buf[0] = 1u; buf[1] = (uint32_t)spDiag;
      buf[2] = (uint32_t)tiles; buf[3] = (uint32_t)p.heads;
    }
  }
#else
  (void)p;
#endif
}
#endif

// X85/X114/X120: 8-bit (E4M3 Q/K, FP16 V/Bias or PV8T E4M3 V^T or packed 16 KiB K8+V8T) R=4 rows x TQ=4 query tiles.
// When QWG=true (V8T>0), quads assign 1 query tile per WG across 4 rows, holding 8 bias words in registers and preserving fused PV + next QK overlap.
#ifndef LF_FL_SP_DYN
#define LF_FL_SP_DYN 1   // sparse launches claim items by an atomic ticket (BalSched::ticket, zeroed per launch)
#endif
#ifndef LF_FLASH90_GATED_LUT
#define LF_FLASH90_GATED_LUT 1
#endif

template <int LAST, bool ROW_HEADS, bool APPROX, bool SPLIT, int V8T = 0, bool ONE_FENCE = false, bool QWG = false, bool BIAS_T = false, bool GATHER_E8 = false, int PAIR8 = 0, bool GATED = false, bool SPARSE = false>
__global__ void __launch_bounds__(640, 1) streamRows8_4x4K(const __grid_constant__ Params p, const __grid_constant__ BalSched bal, const __grid_constant__ SplitTail st) {
#if LF_FL90
  constexpr bool IS_P8 = (PAIR8 > 0);
  static_assert(V8T == 0 || APPROX, "V8T requires APPROX");
  static_assert(!GATED || (V8T != 1 && !GATHER_E8), "gated outputs come with f16 V or the packed e4m3 V");
  static_assert(!IS_P8 || (!SPLIT && ((V8T == 2 && QWG) || (V8T == 0 && !APPROX))), "PAIR8 requires V8T==2+QWG or 8d !APPROX");
  constexpr int D = 32, NST = 3, QSLOTS = (V8T > 0) ? 2 : 1;
  constexpr int K_BLK = 4 * BK * D;
  constexpr int V_ROW = (V8T == 1) ? 2560 : ((V8T == 2) ? 2048 : 4096);
  constexpr int V_BLK = (V8T > 0) ? 10240 : (4 * 4096);
  constexpr uint32_t V_TX = (V8T > 0) ? (4u * 2048u) : (uint32_t)V_BLK;
  constexpr int KV0_OFF = IS_P8 ? ((V8T == 2) ? (4 * BIAS_B + 2048) : (5 * BIAS_B)) : (4 * BIAS_B);
  constexpr int KV1_OFF = 2 * BIAS_B;
  constexpr int STG = KV0_OFF + K_BLK + V_BLK;
  constexpr int Q_TILE = 4 * BQ * D;
  constexpr int Q_QUAD = 4 * Q_TILE;
  constexpr int O_ONES = NST * STG;
  constexpr int O_Q = O_ONES + 2048;
  constexpr int O_BARS = O_Q + QSLOTS * Q_QUAD;
  constexpr int TOTAL_B = O_BARS + (2 * NST + 2 * QSLOTS) * 8;
  constexpr int O_GLUT = ((TOTAL_B + (SPARSE ? 64 : 0) + 15) & ~15);
  constexpr bool HAS_GATE_LUT = (LF_FLASH90_GATED_LUT != 0) && GATED && (O_GLUT + 1024 <= 232448);
  static_assert(O_GLUT + (HAS_GATE_LUT ? 1024 : 0) <= 232448, "streamRows8_4x4K smem");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full   = reinterpret_cast<uint64_t*>(smem + O_BARS);
  uint64_t* empty  = full + NST;
  uint64_t* qFull  = empty + NST;
  uint64_t* qEmpty = qFull + QSLOTS;
  uint32_t* spMeta = reinterpret_cast<uint32_t*>(smem + ((TOTAL_B + 15) & ~15));
  auto rdSpMeta = [&](int slot) __attribute__((always_inline)) -> uint32_t {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(su(spMeta + slot)));
    return v;
  };
  const int tid = threadIdx.x, wg = (LF_FL8_4X4_OPT && V8T == 2) ? __shfl_sync(~0u, tid >> 7, 0) : (tid >> 7), lane = tid & 31;
  const int n = p.n, heads = p.heads, Wd = heads * D, tiles = (n + BK - 1) / BK, KVH = GATED ? heads : 4;
  const int qt1 = (n + BQ - 1) / BQ, rg4 = (p.rows + 3) / 4;
  const int qtp = (qt1 + 3) / 4;
  const int nQuad = qt1 - 3 * qtp;
  const int nTrip = qtp - nQuad;
  const bool p8Rem1 = (PAIR8 == 2) && ((qt1 & 3) == 1);
  const int qFullP8 = p8Rem1 ? ((qt1 - 5) >> 2) : ((qt1 - 2) >> 2);
  const int perRowP8 = qFullP8 + (p8Rem1 ? 1 : 0);
  const int perSgP8 = 2 * perRowP8 + 1, rg8 = rg4 >> 1;
  const int totalItemsP8 = rg8 * heads * perSgP8;
  const bool use3w = (bal.kvFirst == 3);
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, use3w ? 2 : 1); barInit(empty + s, 16); }
    for (int qs = 0; qs < QSLOTS; ++qs) { barInit(qFull + qs, 1); barInit(qEmpty + qs, 16); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if constexpr (V8T == 2) {
    if (tid < 512) {
#pragma unroll
      for (int s = 0; s < NST; ++s) {
        reinterpret_cast<uint32_t*>(smem + s * STG + KV0_OFF + 16384)[tid] = 0x18181818u;
        if constexpr (IS_P8) {
          reinterpret_cast<uint32_t*>(smem + s * STG + KV1_OFF + 16384)[tid] = 0x18181818u;
        }
      }
    }
  } else if constexpr (V8T == 1) {
    if (tid < 512) {
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        const int w = tid * 3 + k, slot = w >> 7;
        reinterpret_cast<uint32_t*>(smem + (slot >> 2) * STG + 4 * BIAS_B + K_BLK + (slot & 3) * V_ROW + 2048)[w & 127] = 0x18181818u;
      }
    }
  } else {
    const uint32_t onesH2 = asU32(__float2half2_rn(1.f / p.outSc));
    if (tid < 512) reinterpret_cast<uint32_t*>(smem + O_ONES)[tid] = onesH2;
  }
  if constexpr (HAS_GATE_LUT) {
    if (tid < 256) {
      const uint16_t u16 = (uint16_t)tid;
      uint32_t h2;
      asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(u16));
      const float fv = __low2float(asH2(h2));
      float th;
      asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.03125f * fv));
      reinterpret_cast<float*>(smem + O_GLUT)[tid] = fmaf(0.5f, th, 0.5f);
    }
  }
  const float* gateLut = HAS_GATE_LUT ? reinterpret_cast<const float*>(smem + O_GLUT) : nullptr;
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  const int G = (int)gridDim.x;
#if LF_FL_FASTDIV
  const int rotMode = IS_P8 ? 0 : st.rotMode;
  auto bDiv = [](int x, uint32_t m, uint32_t s) __attribute__((always_inline)) -> int {
    return (int)(((uint32_t)x + __umulhi((uint32_t)x, m)) >> s);
  };
#else
  auto gcdInt = [](int a, int b) { while (b) { int t = a % b; a = b; b = t; } return a; };
  const int rotMode = (IS_P8 || nTrip == 0 || gcdInt(G, qtp) == 1) ? 0
                    : (gcdInt(G + 1, qtp) == 1) ? 1
                    : (gcdInt(G + 3, qtp) == 1) ? 3 : 5;
#endif
  // Sparse items cost unequal time, so a static item = block + k * grid split left 3.5-11% of the launch idle.
  // With dynOn the producer claims a ticket, which is the flat item index; consumers read it from spMeta[2 + qs].
  int dynItem = 0;
  constexpr bool DYN_T = SPARSE && (LF_FL_SP_DYN != 0) && APPROX && !SPLIT;   // dense kernels compile as before
  const bool dynOn = DYN_T && !use3w && (bal.ticket != nullptr);
  auto itemAt = [&](int k, int& q0, int& row0, int& h, bool& isTrip, bool& isPair) -> bool {
    if constexpr (IS_P8) {
      int item;
#if LF_FL8_4X4_OPT
      if constexpr (V8T == 2) {
        if (p8Rem1 && bal.on && !dynOn) {
          const int c = (int)blockIdx.x;
          if (k < bal.P) {
            int b;
            if (bal.d == 1) b = c;
            else {
#if LF_FL_FASTDIV
              const int qk = bDiv(k, bal.mL, bal.sL);
              const int a = qk - bDiv(qk, bal.mD, bal.sD) * bal.d;
#else
              const int a = (k / bal.L) % bal.d;
#endif
              if (bal.dPow2) b = c ^ a;
              else { b = c + a; if (b >= G) b -= G; }
            }
            item = k * G + b;
          } else {
            if (k * G + c >= totalItemsP8) return false;
            const int j = k - bal.P;
            const int x = j * G + c;
            const int u = j * bal.E + (c < bal.E ? c : bal.E);
            const int v = x - u;
            const int D = (u < bal.HA ? u : bal.HA) + (v < bal.HB ? v : bal.HB);
            const bool heavy = (c < bal.E) ? (u < bal.HA) : (v < bal.HB);
            const int nHeavyP8 = 2 * qFullP8 + 1;
            if (heavy) {
#if LF_FL_FASTDIV
              item = bal.P * G + D + 2 * bDiv(D, bal.mH8, bal.sH8);
#else
              item = bal.P * G + D + 2 * (D / nHeavyP8);
#endif
            } else {
              const int rr = D + bal.totS - 1 - x;
              item = bal.P * G + nHeavyP8 + rr + nHeavyP8 * (rr >> 1);
            }
          }
        } else {
          item = dynOn ? dynItem : ((int)blockIdx.x + k * G);
          if (item >= totalItemsP8) return false;
        }
      } else {
        item = dynOn ? dynItem : ((int)blockIdx.x + k * G);
        if (item >= totalItemsP8) return false;
      }
#else
      item = dynOn ? dynItem : ((int)blockIdx.x + k * G);
      if (item >= totalItemsP8) return false;
#endif
      int sg, qi;
#if LF_FL_FASTDIV
      const int grp = st.fdPerSg.div(item);
      qi = item - grp * perSgP8;
      if constexpr (ROW_HEADS) {
        if (heads == 4) { sg = grp >> 2; h = grp & 3; }
        else { sg = st.fdH.div(grp); h = grp - sg * heads; }
      } else {
        if (heads == 4) {
          const int hi = (grp >= 2 * rg8), r = grp - hi * (2 * rg8), lo = (r >= rg8);
          h = 2 * hi + lo; sg = r - lo * rg8;
        } else {
          h = st.fdRg8.div(grp); sg = grp - h * rg8;
        }
      }
#elif LF_FL_DIVFREE
      const unsigned grp = (unsigned)item / (unsigned)perSgP8;
      qi = item - (int)grp * perSgP8;
      if constexpr (ROW_HEADS) {
        if (heads == 4) { sg = (int)(grp >> 2); h = (int)(grp & 3u); }
        else { sg = (int)(grp / (unsigned)heads); h = (int)grp - sg * heads; }
      } else {
        if (heads == 4) {
          const int g = (int)grp;
          const int hi = (g >= 2 * rg8), r = g - hi * (2 * rg8), lo = (r >= rg8);
          h = 2 * hi + lo; sg = r - lo * rg8;
        } else {
          h = (int)(grp / (unsigned)rg8); sg = (int)grp - h * rg8;
        }
      }
#else
      if constexpr (ROW_HEADS) {
        const int hp = heads * perSgP8;
        sg = item / hp; const int rem = item - sg * hp;
        h = rem / perSgP8; qi = rem - h * perSgP8;
      } else {
        const int sp = rg8 * perSgP8;
        h = item / sp; const int rem = item - h * sp;
        sg = rem / perSgP8; qi = rem - sg * perSgP8;
      }
#endif
#if LF_FL8_4X4_OPT
      if constexpr (V8T == 2) {
        if (p8Rem1) {
          if (qi < qFullP8) {
            isPair = false; isTrip = false; row0 = (sg << 3); q0 = (qi << 2) * BQ;
          } else if (qi < 2 * qFullP8) {
            isPair = false; isTrip = false; row0 = (sg << 3) + 4; q0 = ((qi - qFullP8) << 2) * BQ;
          } else if (qi == 2 * qFullP8) {
            isPair = true; isTrip = false; row0 = (sg << 3); q0 = (qt1 - 2) * BQ;
          } else {
            isPair = false; isTrip = true; row0 = (sg << 3) + ((qi - 2 * qFullP8 - 1) << 2); q0 = (qFullP8 << 2) * BQ;
          }
          return true;
        }
      }
#endif
      if (qi < perRowP8) {
        isPair = false; isTrip = p8Rem1 && (qi == qFullP8); row0 = (sg << 3); q0 = (qi << 2) * BQ;
      } else if (qi < 2 * perRowP8) {
        const int lq = qi - perRowP8;
        isPair = false; isTrip = p8Rem1 && (lq == qFullP8); row0 = (sg << 3) + 4; q0 = (lq << 2) * BQ;
      } else {
        isPair = true; isTrip = false; row0 = (sg << 3); q0 = (qt1 - 2) * BQ;
      }
      return true;
    } else if constexpr (SPLIT) {
      isPair = false;
      const int c = (int)blockIdx.x;
      int grp, qTile0;
      auto splitDiv = [&](int qIdx) __attribute__((always_inline)) {
        if (qIdx < st.unsplitQ) {
#if LF_FL_FASTDIV
          grp = st.fdQ.div(qIdx); qTile0 = (qIdx - grp * st.qtp) * 4;
#elif LF_FL_DIVFREE
          if (st.qtp == 4) { grp = qIdx >> 2; qTile0 = (qIdx & 3) * 4; }
          else { grp = (int)((unsigned)qIdx / (unsigned)st.qtp); qTile0 = (qIdx - grp * st.qtp) * 4; }
#else
          grp = qIdx / st.qtp; qTile0 = (qIdx - grp * st.qtp) * 4;
#endif
        } else {
          const int rem = qIdx - st.unsplitQ, qRem = st.qtp - 3;
#if LF_FL_FASTDIV
          const int sg = st.fdQRem.div(rem);
#elif LF_FL_DIVFREE
          const int sg = (qRem == 1) ? rem : (int)((unsigned)rem / (unsigned)qRem);
#else
          const int sg = rem / qRem;
#endif
          grp = (st.groups - st.S) + sg;
          qTile0 = (rem - sg * qRem) * 4;
        }
      };
      if (k < st.qHeavy) {
        splitDiv(k * G + c);
        isTrip = false;
      } else if (c < st.X) {
        if (k > st.K) return false;
        const int tIdx = (k - st.qHeavy) * st.X + c;
        grp = (st.groups - st.S) + (tIdx >> 2);
        qTile0 = 4 * (st.qtp - 3) + 3 * (tIdx & 3);
        isTrip = true;
      } else {
        if (k >= st.K) return false;
        splitDiv(st.qHeavy * G + (k - st.qHeavy) * (G - st.X) + (c - st.X));
        isTrip = false;
      }
      if constexpr (ROW_HEADS) {
#if LF_FL_FASTDIV
        if (heads == 4) { row0 = (grp >> 2) * 4; h = grp & 3; }
        else { const int rg = st.fdH.div(grp); h = grp - rg * heads; row0 = rg * 4; }
#elif LF_FL_DIVFREE
        if (heads == 4) { row0 = (grp >> 2) * 4; h = grp & 3; }
        else { const int rg = (int)((unsigned)grp / (unsigned)heads); h = grp - rg * heads; row0 = rg * 4; }
#else
        const int rg = grp / heads; h = grp - rg * heads; row0 = rg * 4;
#endif
      } else {
#if LF_FL_FASTDIV
        if (heads == 4) {
          const int hi = (grp >= 2 * rg4), r = grp - hi * (2 * rg4), lo = (r >= rg4);
          h = 2 * hi + lo; row0 = (r - lo * rg4) * 4;
        } else {
          h = st.fdRg4.div(grp); const int rg = grp - h * rg4; row0 = rg * 4;
        }
#elif LF_FL_DIVFREE
        if (heads == 4) {
          const int hi = (grp >= 2 * rg4), r = grp - hi * (2 * rg4), lo = (r >= rg4);
          h = 2 * hi + lo; row0 = (r - lo * rg4) * 4;
        } else {
          h = (int)((unsigned)grp / (unsigned)rg4); const int rg = grp - h * rg4; row0 = rg * 4;
        }
#else
        h = grp / rg4; const int rg = grp - h * rg4; row0 = rg * 4;
#endif
      }
      q0 = qTile0 * BQ;
      return true;
    } else {
      isPair = false;
      int item;
      if constexpr (!APPROX) {
        if (bal.on) {
          const int c = (int)blockIdx.x;
          if (k < bal.P) {
            int b;
            if (bal.d == 1) b = c;
            else {
#if LF_FL_FASTDIV
              const int qk = bDiv(k, bal.mL, bal.sL);
              const int a = qk - bDiv(qk, bal.mD, bal.sD) * bal.d;
#else
              const int a = (k / bal.L) % bal.d;
#endif
              if (bal.dPow2) b = c ^ a;
              else { b = c + a; if (b >= G) b -= G; }
            }
            item = k * G + b;
          } else {
            if (k * G + c >= p.items) return false;
            const int j = k - bal.P;
            const int x = j * G + c;
            const int u = j * bal.E + (c < bal.E ? c : bal.E);
            const int v = x - u;
            const int D = (u < bal.HA ? u : bal.HA) + (v < bal.HB ? v : bal.HB);
            const bool heavy = (c < bal.E) ? (u < bal.HA) : (v < bal.HB);
            if (heavy) {
#if LF_FL_FASTDIV
              item = bal.P * G + D + nTrip * bDiv(D, bal.mQ, bal.sQ);
#else
              item = bal.P * G + D + nTrip * (D / nQuad);
#endif
            } else {
              const int rr = D + bal.totS - 1 - x;
#if LF_FL_FASTDIV
              item = bal.P * G + nQuad + rr + nQuad * bDiv(rr, bal.mT, bal.sT);
#else
              item = bal.P * G + nQuad + rr + nQuad * (rr / nTrip);
#endif
            }
          }
        } else {
#if LF_FL_FASTDIV
          const int b = (rotMode == 0) ? (int)blockIdx.x : st.fdG.rem((int)blockIdx.x + k * rotMode, G);
#else
          const int b = (rotMode == 0) ? (int)blockIdx.x : (((int)blockIdx.x + k * rotMode) % G);
#endif
          item = dynOn ? dynItem : (b + k * G);
          if (item >= p.items) return false;
        }
      } else {
#if LF_FL_FASTDIV
        const int b = (rotMode == 0) ? (int)blockIdx.x : st.fdG.rem((int)blockIdx.x + k * rotMode, G);
#else
        const int b = (rotMode == 0) ? (int)blockIdx.x : (((int)blockIdx.x + k * rotMode) % G);
#endif
        item = dynOn ? dynItem : (b + k * G);
        if (item >= p.items) return false;
      }
      int qi;
#if LF_FL_FASTDIV
      const int g = st.fdQ.div(item);
      qi = item - g * qtp;
      if constexpr (ROW_HEADS) {
        if (st.headPair && heads == 4) {
          const int hi = (g >= 2 * rg4), x = g - hi * (2 * rg4);
          row0 = 4 * (x >> 1); h = (hi << 1) + (x & 1);
        } else if (heads == 4) {
          row0 = (g >> 2) * 4; h = g & 3;
        } else {
          const int rg = st.fdH.div(g); h = g - rg * heads; row0 = rg * 4;
        }
      } else {
        if (heads == 4) {
          const int hi = (g >= 2 * rg4), r = g - hi * (2 * rg4), lo = (r >= rg4);
          h = 2 * hi + lo; row0 = (r - lo * rg4) * 4;
        } else {
          h = st.fdRg4.div(g); const int rg = g - h * rg4; row0 = rg * 4;
        }
      }
#else
      if constexpr (ROW_HEADS) {
#if LF_FL_DIVFREE
        const unsigned gu = (unsigned)item / (unsigned)qtp;
        const int g = (int)gu;
        qi = item - g * qtp;
        if (st.headPair && heads == 4) {
          const int hi = (g >= 2 * rg4), x = g - hi * (2 * rg4);
          row0 = 4 * (x >> 1); h = (hi << 1) + (x & 1);
        } else if (heads == 4) {
          row0 = (int)(gu >> 2) * 4; h = (int)(gu & 3u);
        } else {
          const int rg = (int)(gu / (unsigned)heads); h = g - rg * heads; row0 = rg * 4;
        }
#else
        const int g = item / qtp;
        qi = item - g * qtp;
        if (st.headPair && heads == 4) {
          const int hi = (g >= 2 * rg4), x = g - hi * (2 * rg4);
          row0 = 4 * (x >> 1); h = (hi << 1) + (x & 1);
        } else {
          const int rg = g / heads; h = g - rg * heads; row0 = rg * 4;
        }
#endif
      } else {
        const int hq = rg4 * qtp;
        h = item / hq; const int rem = item - h * hq, rg = rem / qtp;
        qi = rem - rg * qtp; row0 = rg * 4;
      }
#endif
      isTrip = (qi >= nQuad);
      q0 = (isTrip ? (nQuad * 4 + (qi - nQuad) * 3) : (qi * 4)) * BQ;
      return true;
    }
  };
  auto getItemMask = [&](int q0, int row0, int h, bool isTrip, bool isPair) -> uint32_t {
    if constexpr (!SPARSE) { return 0xffffffffu; }
    const uint32_t* buf = p.spBuf;
    const uint32_t spDiag = buf[1];
    const int qt0 = q0 >> 6;
    const int nq = (PAIR8 && isPair) ? 2 : (isTrip ? 3 : 4);
    const uint32_t* base = buf + 16 + h * 32;
    uint32_t m = 0u;
    for (int i = 0; i < nq && qt0 + i < qt1; ++i) m |= base[qt0 + i];
    if (spDiag & 2u) {
      const int rt = row0 >> 6;
      if (rt < tiles) m |= (1u << rt);
      if (spDiag & 8u) { if (rt > 0) m |= (1u << (rt - 1)); if (rt + 1 < tiles) m |= (1u << (rt + 1)); }
      if constexpr (PAIR8 != 0) {
        if (isPair) {
          const int rt2 = (row0 + 4) >> 6;
          if (rt2 < tiles) m |= (1u << rt2);
          if (spDiag & 8u) { if (rt2 > 0) m |= (1u << (rt2 - 1)); if (rt2 + 1 < tiles) m |= (1u << (rt2 + 1)); }
        }
      }
    }
    const uint32_t fullM = (tiles >= 32) ? 0xffffffffu : ((1u << tiles) - 1u);
    m &= fullM;
    if (__popc(m) < 3) m = (m | 7u) & fullM;
    return m;
  };
  if (wg == 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    const int pTid = tid & 127;
    const bool hintQ = p.qHint >= 1;
    const bool hintB = p.qHint >= 2;
    uint64_t polQ = 0, polB = 0;
    if (hintQ) asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(polQ));
    if (hintB) asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(polB));
    if (use3w) {
      if (pTid == 0) {
        uint32_t u = 0;
        int q0, row0, h; bool isTrip, isPair;
        for (int k = 0; itemAt(k, q0, row0, h, isTrip, isPair); ++k) {
          const uint32_t bBytes = isPair ? (uint32_t)(2 * BIAS_B) : (isTrip ? (uint32_t)(3 * BIAS_B) : (uint32_t)(4 * BIAS_B));
#pragma unroll 1
          for (int t = 0; t < tiles; ++t, ++u) {
            const int s = (int)(u % NST);
            if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); if constexpr (LF_FL8_4X4_OPT && V8T == 2) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
            const uint32_t st = su(smem) + (uint32_t)s * STG;
            barExpect(full + s, bBytes);
            auto tmaB = [&](uint32_t d, int qc) { if constexpr (BIAS_T) tma3H(hintB, polB, d, &p.mb, full + s, qc, t * BK, h); else tma3H(hintB, polB, d, &p.mb, full + s, t * BK, qc, h); };
            tmaB(st,              q0);
            tmaB(st + BIAS_B,     q0 + BQ);
            if (!isPair) {
              tmaB(st + 2 * BIAS_B, q0 + 2 * BQ);
              if (!isTrip) tmaB(st + 3 * BIAS_B, q0 + 3 * BQ);
            }
          }
        }
      } else if (pTid == 32) {
        uint32_t u = 0;
        int q0, row0, h; bool isTrip, isPair;
        constexpr uint32_t kv1Bytes = (uint32_t)K_BLK + V_TX;
        for (int k = 0; itemAt(k, q0, row0, h, isTrip, isPair); ++k) {
          const uint32_t kvBytes = isPair ? (2u * kv1Bytes) : kv1Bytes;
#pragma unroll 1
          for (int t = 0; t < tiles; ++t, ++u) {
            const int s = (int)(u % NST);
            if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); if constexpr (LF_FL8_4X4_OPT && V8T == 2) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
            const uint32_t st = su(smem) + (uint32_t)s * STG;
            barExpect(full + s, kvBytes);
            if constexpr (V8T == 2) {
              tma3(st + KV0_OFF, &p.mg, full + s, 0, (t * KVH + h) * 128, row0 >> 2);
              if constexpr (PAIR8) { if (isPair) tma3(st + KV1_OFF, &p.mg, full + s, 0, (t * KVH + h) * 128, (row0 >> 2) + 1); }
            } else if (V8T == 0 && p.pv8tPack) {
              tma3(st + KV0_OFF, &p.mg, full + s, 0, (t * 4 + h) * 192, row0 >> 2);
              if constexpr (PAIR8) { if (isPair) tma3(st + KV1_OFF, &p.mg, full + s, 0, (t * 4 + h) * 192, (row0 >> 2) + 1); }
            } else {
              tma3(st + KV0_OFF, &p.mk8, full + s, 2 * Wd + h*D, t * BK, row0);
              if constexpr (V8T == 1) {
#pragma unroll
                for (int r = 0; r < 4; ++r) tma3(st + KV0_OFF + K_BLK + r * V_ROW, &p.mg, full + s, 0, t * 128 + h * D, row0 + r);
              } else {
                tma3(st + KV0_OFF + K_BLK, &p.mq, full + s, 2 * Wd + h*D, t * BK, row0);
                if constexpr (PAIR8) {
                  if (isPair) {
                    tma3(st + KV1_OFF,         &p.mk8, full + s, 2 * Wd + h*D, t * BK, row0 + 4);
                    tma3(st + KV1_OFF + K_BLK, &p.mq,  full + s, 2 * Wd + h*D, t * BK, row0 + 4);
                  }
                }
              }
            }
          }
        }
      } else if (pTid == 64) {
        int q0, row0, h; bool isTrip, isPair;
        for (int k = 0; itemAt(k, q0, row0, h, isTrip, isPair); ++k) {
          const int qs = (QSLOTS == 2) ? (k & 1) : 0;
          const uint32_t qPh = (QSLOTS == 2) ? ((uint32_t)(k >> 1) & 1u) : ((uint32_t)k & 1u);
          if (k >= QSLOTS) barWait(qEmpty + qs, qPh ^ 1u);
          const uint32_t qDst = su(smem) + O_Q + (uint32_t)qs * Q_QUAD;
          const int qC0 = p.qHp ? 0 : (h * D), qR0 = row0 + h * p.qHp;
          barExpect(qFull + qs, isTrip ? (uint32_t)(3 * Q_TILE) : (uint32_t)Q_QUAD);
          tma3H(hintQ, polQ, qDst,              &p.mq8, qFull + qs, qC0, q0,          qR0);
          tma3H(hintQ, polQ, qDst + Q_TILE,     &p.mq8, qFull + qs, qC0, q0 + BQ,     qR0);
          if constexpr (PAIR8) {
            if (isPair) {
              tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, qC0, q0,      qR0 + 4);
              tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + BQ, qR0 + 4);
            } else {
              tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 2 * BQ, qR0);
              if (!isTrip) tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 3 * BQ, qR0);
            }
          } else {
            tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 2 * BQ, qR0);
            if (!isTrip) tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 3 * BQ, qR0);
          }
        }
      }
    } else if (pTid == 0) {
      uint32_t u = 0;
      int q0, row0, h; bool isTrip, isPair;
      auto prodNext = [&](int k) -> bool {
        if constexpr (DYN_T) {
          if (dynOn) {
            dynItem = (int)atomicAdd(bal.ticket, 1u);
            if (itemAt(k, q0, row0, h, isTrip, isPair)) return true;
            const int qs = (QSLOTS == 2) ? (k & 1) : 0;
            const uint32_t qPh = (QSLOTS == 2) ? ((uint32_t)(k >> 1) & 1u) : ((uint32_t)k & 1u);
            if (k >= QSLOTS) barWait(qEmpty + qs, qPh ^ 1u);
            spMeta[2 + qs] = 0x7fffffffu;   // sentinel: no item; completes qFull with no bytes
            barExpect(qFull + qs, 0u);
            return false;
          }
        }
        return itemAt(k, q0, row0, h, isTrip, isPair);
      };
      for (int k = 0; prodNext(k); ++k) {
        const uint32_t stgBytes = IS_P8 ? (isPair ? (uint32_t)(2 * BIAS_B + 2 * (K_BLK + V_TX)) : (uint32_t)((isTrip ? 3 : 4) * BIAS_B + K_BLK + V_TX))
                                        : ((isTrip ? (uint32_t)(STG - BIAS_B) : (uint32_t)STG) - (uint32_t)V_BLK + V_TX);
        auto issueKV = [&](int t) {
          const int s = (int)(u % NST);
          if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); if constexpr (LF_FL8_4X4_OPT && V8T == 2) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
          const uint32_t st = su(smem) + (uint32_t)s * STG;
          barExpect(full + s, stgBytes);
          auto tmaB = [&](uint32_t d, int qc) { if constexpr (BIAS_T) tma3H(hintB, polB, d, &p.mb, full + s, qc, t * BK, h); else tma3H(hintB, polB, d, &p.mb, full + s, t * BK, qc, h); };
          auto issueB = [&]() {
            tmaB(st,              q0);
            tmaB(st + BIAS_B,     q0 + BQ);
            if (!isPair) {
              tmaB(st + 2 * BIAS_B, q0 + 2 * BQ);
              if (!isTrip) tmaB(st + 3 * BIAS_B, q0 + 3 * BQ);
            }
          };
          if constexpr (V8T == 2) {
            tma3(st + KV0_OFF, &p.mg, full + s, 0, (t * KVH + h) * 128, row0 >> 2);
            if constexpr (PAIR8) { if (isPair) tma3(st + KV1_OFF, &p.mg, full + s, 0, (t * KVH + h) * 128, (row0 >> 2) + 1); }
            issueB();
          } else {
            issueB();
            if (V8T == 0 && p.pv8tPack) {
              tma3(st + KV0_OFF, &p.mg, full + s, 0, (t * 4 + h) * 192, row0 >> 2);
              if constexpr (PAIR8) { if (isPair) tma3(st + KV1_OFF, &p.mg, full + s, 0, (t * 4 + h) * 192, (row0 >> 2) + 1); }
            } else {
              tma3(st + KV0_OFF, &p.mk8, full + s, 2 * Wd + h*D, t * BK, row0);
              if constexpr (V8T == 1) {
#pragma unroll
                for (int r = 0; r < 4; ++r) tma3(st + KV0_OFF + K_BLK + r * V_ROW, &p.mg, full + s, 0, t * 128 + h * D, row0 + r);
              } else {
                tma3(st + KV0_OFF + K_BLK, &p.mq, full + s, 2 * Wd + h*D, t * BK, row0);
                if constexpr (PAIR8) {
                  if (isPair) {
                    tma3(st + KV1_OFF,         &p.mk8, full + s, 2 * Wd + h*D, t * BK, row0 + 4);
                    tma3(st + KV1_OFF + K_BLK, &p.mq,  full + s, 2 * Wd + h*D, t * BK, row0 + 4);
                  }
                }
              }
            }
          }
          ++u;
        };
        const int tStart = (!SPARSE && k > 0 && bal.kvFirst) ? (bal.kvFirst >= 2 ? 2 : 1) : 0;
        for (int t = 0; t < tStart; ++t) issueKV(t);
        const int qs = (QSLOTS == 2) ? (k & 1) : 0;
        const uint32_t qPh = (QSLOTS == 2) ? ((uint32_t)(k >> 1) & 1u) : ((uint32_t)k & 1u);
        if (k >= QSLOTS) barWait(qEmpty + qs, qPh ^ 1u);
        uint32_t spRem = 0u;
        if constexpr (DYN_T) { if (dynOn) spMeta[2 + qs] = (uint32_t)dynItem; }
        if constexpr (SPARSE) {
          spRem = getItemMask(q0, row0, h, isTrip, isPair);
          if constexpr (LAST < 64) {
            // Pinning the partial physical last tile keeps LAST < 64 on one dense-shaped consumer loop (eliminates
            // branch duplication & stack spills while beating the old two-path consumer even with the extra tail tile).
            spRem |= (1u << (tiles - 1));
            spMeta[qs] = (uint32_t)__popc(spRem);
          } else {
            spMeta[qs] = ((uint32_t)__popc(spRem) << 1) | ((spRem >> (tiles - 1)) & 1u);
          }
        }
        const uint32_t qDst = su(smem) + O_Q + (uint32_t)qs * Q_QUAD;
        const int qC0 = p.qHp ? 0 : (h * D), qR0 = row0 + h * p.qHp;
        barExpect(qFull + qs, isTrip ? (uint32_t)(3 * Q_TILE) : (uint32_t)Q_QUAD);
        tma3H(hintQ, polQ, qDst,              &p.mq8, qFull + qs, qC0, q0,          qR0);
        tma3H(hintQ, polQ, qDst + Q_TILE,     &p.mq8, qFull + qs, qC0, q0 + BQ,     qR0);
        if constexpr (PAIR8) {
          if (isPair) {
            tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, qC0, q0,      qR0 + 4);
            tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + BQ, qR0 + 4);
          } else {
            tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 2 * BQ, qR0);
            if (!isTrip) tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 3 * BQ, qR0);
          }
        } else {
          tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 2 * BQ, qR0);
          if (!isTrip) tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 3 * BQ, qR0);
        }
        if constexpr (SPARSE) {
#pragma unroll 1
          for (uint32_t rem = spRem; rem != 0u; rem &= (rem - 1u)) {
            issueKV(__ffs(rem) - 1);
          }
        } else {
#pragma unroll 1
          for (int t = tStart; t < tiles; ++t) {
            issueKV(t);
          }
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const uint32_t smBase = su(smem);
  uint32_t bBase0, bBase1, bBase2, bBase3;
  constexpr bool BS3_8D = PAIR8 && QWG && (V8T == 0) && !APPROX;
  if constexpr (BIAS_T) {
    const int trow = ((lane & 16) >> 1) + (lane & 7);
    const int tcol = warp * 2 + ((lane >> 3) & 1);
    bBase0 = smBase + ((uint32_t)trow * 128u + (((uint32_t)tcol ^ ((uint32_t)lane & 7u)) << 4));
    bBase1 = BS3_8D ? 0u : (bBase0 + 2048u);
    bBase2 = BS3_8D ? 0u : (bBase0 + 4096u);
    bBase3 = BS3_8D ? 0u : (bBase0 + 6144u);
  } else {
    const int brow = warp * 16 + (lane & 15), bkb = lane >> 4;
    bBase0 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(0 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
    bBase1 = BS3_8D ? 0u : (smBase + ((uint32_t)brow * 128u + (((uint32_t)(2 + bkb) ^ ((uint32_t)brow & 7u)) << 4)));
    bBase2 = BS3_8D ? 0u : (smBase + ((uint32_t)brow * 128u + (((uint32_t)(4 + bkb) ^ ((uint32_t)brow & 7u)) << 4)));
    bBase3 = BS3_8D ? 0u : (smBase + ((uint32_t)brow * 128u + (((uint32_t)(6 + bkb) ^ ((uint32_t)brow & 7u)) << 4)));
  }
  const uint32_t q0Addr = __shfl_sync(~0u, smBase + O_Q + (uint32_t)wg * 2048u, 0);
  const uint32_t q1Addr = q0Addr + Q_TILE, q2Addr = q0Addr + 2u * Q_TILE, q3Addr = q0Addr + 3u * Q_TILE;
  const uint32_t k0Stage = __shfl_sync(~0u, smBase + (uint32_t)(KV0_OFF + wg * 2048u), 0);
  const uint32_t v0Stage = __shfl_sync(~0u, smBase + (uint32_t)(KV0_OFF + K_BLK + wg * (uint32_t)((V8T == 2) ? 512 : V_ROW)), 0);
  const uint32_t kd0Lo = (uint32_t)desc32(k0Stage);
  const uint32_t startBaseS = __shfl_sync(~0u, (v0Stage >> 4) + ((su(smem + O_ONES) - v0Stage) << 12), 0);
  const uint32_t k1Stage = __shfl_sync(~0u, smBase + (uint32_t)(KV1_OFF + wg * 2048u), 0);
  const uint32_t v1Stage = __shfl_sync(~0u, smBase + (uint32_t)(KV1_OFF + K_BLK + wg * (uint32_t)((V8T == 2) ? 512 : V_ROW)), 0);
  const uint32_t kd1Lo = (uint32_t)desc32(k1Stage);
  const uint32_t startBaseS1 = __shfl_sync(~0u, (v1Stage >> 4) + ((su(smem + O_ONES) - v1Stage) << 12), 0);
  const uint32_t startStepS = ((uint32_t)STG >> 4) - ((uint32_t)STG << 12);
  const uint64_t qd0Base = desc32(q0Addr), qd1Base = desc32(q1Addr), qd2Base = desc32(q2Addr), qd3Base = desc32(q3Addr);
  auto doPV = [&](auto cwTag, auto firstTag, auto preTqTag, auto noComTag, int curS, uint32_t (&S)[16], PVAcc4x4& acc,
                  __half2& peaks, __half2& thresh, uint32_t& bFold, uint32_t& ovfMask, uint32_t ovfBitLo, uint32_t (&nextS)[16], uint32_t sBase = 0u, int preTq = -1) {
    constexpr int CW = decltype(cwTag)::value;
    constexpr bool FIRST = decltype(firstTag)::value;
    constexpr int PRE_TQ = decltype(preTqTag)::value;
    if constexpr (V8T > 0) {
      constexpr bool NO_COM = decltype(noComTag)::value;
      const uint32_t v8 = v0Stage + (uint32_t)curS * STG;
      const uint64_t vd0 = (V8T == 2) ? desc64_2048(v8) : desc64(v8);
      softmaxPV8_4x4<CW, FIRST, (V8T == 2), PRE_TQ, STG, NO_COM, BIAS_T>(S, acc, thresh, bFold, ovfMask, ovfBitLo, vd0, nextS, curS, bBase0, bBase1, bBase2, bBase3);
    } else {
      softmaxPV_4x4<CW, FIRST, APPROX, true, PRE_TQ, STG, BIAS_T>(curS, sBase ? sBase : startBaseS, startStepS, S, acc, peaks, thresh, bFold, ovfMask, ovfBitLo, nextS, bBase0, bBase1, bBase2, bBase3, preTq >= 0 ? preTq : PRE_TQ);
    }
  };
  uint32_t u = 0;
  int q0, row0, h; bool isTrip, isPair;
  auto consNext = [&](int k) -> bool {
    if constexpr (DYN_T) {
      if (dynOn) {
        const int qs = (QSLOTS == 2) ? (k & 1) : 0;
        const uint32_t qPh = (QSLOTS == 2) ? ((uint32_t)(k >> 1) & 1u) : ((uint32_t)k & 1u);
        barWait(qFull + qs, qPh);
        dynItem = (int)rdSpMeta(2 + qs);
      }
    }
    return itemAt(k, q0, row0, h, isTrip, isPair);
  };
  for (int k = 0; consNext(k); ++k) {
    const int qs = (QSLOTS == 2) ? (k & 1) : 0;
    const uint32_t qPh = (QSLOTS == 2) ? ((uint32_t)(k >> 1) & 1u) : ((uint32_t)k & 1u);
    const uint64_t qOff = (uint64_t)((uint32_t)qs * (Q_QUAD >> 4));
    const uint64_t qd0 = qd0Base + qOff, qd1 = qd1Base + qOff, qd2 = qd2Base + qOff, qd3 = qd3Base + qOff;
    barWait(qFull + qs, qPh);
    if (PAIR8 != 1 && isTrip) {
      if constexpr (QWG && V8T == 2 && ONE_FENCE && LF_FL8_4X4_OPT) {
        const int wgU = wg;
        const int tqA = (wgU < 2) ? 0 : 2, rA0 = (wgU & 1) * 2;
        const uint32_t qSlot = __shfl_sync(~0u, smBase + O_Q + (uint32_t)qs * Q_QUAD, 0);
        const uint32_t qA0Addr = qSlot + (uint32_t)tqA * Q_TILE + (uint32_t)rA0 * 2048u;
        const uint32_t qBAddr  = qSlot + Q_TILE + (uint32_t)wgU * 2048u;
        const uint32_t kBase0  = __shfl_sync(~0u, smBase + (uint32_t)KV0_OFF, 0);
        const uint32_t kdBase0 = (uint32_t)desc32(kBase0);
        constexpr uint32_t KD_RSTEP = 2048u >> 4;
        const uint32_t vBase0  = __shfl_sync(~0u, smBase + (uint32_t)(KV0_OFF + K_BLK), 0);
        constexpr uint32_t V8_RSTEP = 512u;
        PVAcc4x4 a0{}, a1{}, a2{};
        __half2 thresh0 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
        uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, ovfMask = 0u;
        uint32_t bias8[8], carry[16], next[16];
        int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
        barWait(full + curS, curPh);
        loadBiasLo8_4x4<64, false, STG, BIAS_T>(0, tqA, curS, n, tig, bBase0, bBase1, bias8);
        loadBiasHi8_4x4<64, false, STG, BIAS_T>(0, tqA, curS, n, tig, bBase2, bBase3, carry);
        copyBiasLo8_4x4<64>(bias8, carry);
        issueQK8_4x4<64, STG, false>(curS, kdBase0 + (uint32_t)rA0 * KD_RSTEP, qA0Addr, carry);
        wgWait0(); fenceR(carry);
#define STEP3_8_BS1F(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
          const uint64_t vdTile = desc64_2048(vBase0 + (uint32_t)curS * STG); \
          softmaxPV8_4x4_qwg<CW, FIRST, CLAST, true, STG, true, BIAS_T, true>(T_IDX, tqA, curS, n, tig, bBase2, bBase3, bias8, carry, a0, thresh0, bFold0, ovfMask, 1u, vdTile + (uint64_t)rA0 * (V8_RSTEP >> 4), next); \
          issueQK8_4x4<CW, STG, true>(curS, kdBase0 + (uint32_t)(rA0 + 1) * KD_RSTEP, qA0Addr + 2048u, next); \
          wgWait0(); fenceR(carry); fenceR(next); a0.fence(); \
          softmaxPV8_4x4_qwg<CW, FIRST, CLAST, true, STG, true, BIAS_T, false>(T_IDX, 1, curS, n, tig, bBase2, bBase3, bias8, next, a1, thresh1, bFold1, ovfMask, 4u, vdTile + (uint64_t)(rA0 + 1) * (V8_RSTEP >> 4), carry, bBase0, bBase1); \
          issueQK8_4x4<CW, STG, true>(curS, kdBase0 + (uint32_t)wgU * KD_RSTEP, qBAddr, carry); \
          wgWait0(); fenceR(next); fenceR(carry); a1.fence(); \
          if constexpr (!(HASNXT)) { __syncwarp(); if (lane == 0) barArrive(qEmpty + qs); } \
          if constexpr (HASNXT) { \
            int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; } \
            softmaxPV8_4x4_qwg_next<CW, NW, FIRST, NLAST, true, STG, BIAS_T>((T_IDX) + 1, tqA, nxtS, nxtPh, full, n, tig, bBase0, bBase1, bBase2, bBase3, bias8, carry, a2, thresh2, bFold2, ovfMask, 16u, vdTile + (uint64_t)wgU * (V8_RSTEP >> 4), next); \
            issueQK8_4x4<NW, STG, true>(nxtS, kdBase0 + (uint32_t)rA0 * KD_RSTEP, qA0Addr, next); \
            wgWait0(); fenceR(carry); fenceR(next); a2.fence(); \
            __syncwarp(); if (lane == 0) barArrive(empty + curS); \
            for (int i = 0; i < 16; ++i) carry[i] = next[i]; \
            curS = nxtS; curPh = nxtPh; \
          } else { \
            softmaxPV8_4x4<CW, FIRST, true, 0, STG, false, BIAS_T>(carry, a2, thresh2, bFold2, ovfMask, 16u, vdTile + (uint64_t)wgU * (V8_RSTEP >> 4), next, curS, bBase0, bBase1, bBase2, bBase3); \
            wgWait0(); fenceR(carry); a2.fence(); \
            if constexpr (LAST == 32 || LAST == 64) { ovfMask |= pinRow(carry[LAST / 8 - 1], 32u); } \
            __syncwarp(); if (lane == 0) barArrive(empty + curS); \
          } \
        } while (0)
        if constexpr (SPARSE && LAST == 64) {
          const uint32_t spM = __shfl_sync(~0u, rdSpMeta(qs), 0);
          const int spMid = (int)(spM >> 1) - 2;
          u += (spM >> 1);
          STEP3_8_BS1F(0, true, 64, false, true, 64, false);
#pragma unroll 1
          for (int it = 1; it < spMid; ++it) {
            STEP3_8_BS1F(it, false, 64, false, true, 64, false);
          }
          const int tEnd = (spM & 1u) ? (tiles - 1) : 0;
          STEP3_8_BS1F(tEnd - 1, false, 64, false, true, LAST, true);
          STEP3_8_BS1F(tEnd,     false, LAST, true, false, LAST, true);
        } else if constexpr (SPARSE) {
          const int spSteps = __shfl_sync(~0u, (int)rdSpMeta(qs), 0);
          u += (uint32_t)spSteps;
          STEP3_8_BS1F(0, true, 64, false, true, 64, false);
#pragma unroll 1
          for (int it = 1; it < spSteps - 2; ++it) {
            STEP3_8_BS1F(it, false, 64, false, true, 64, false);
          }
          STEP3_8_BS1F(tiles - 2, false, 64, false, true, LAST, true);
          STEP3_8_BS1F(tiles - 1, false, LAST, true, false, LAST, true);
        } else {
          STEP3_8_BS1F(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
          for (int t = 1; t < tiles - 2; ++t, ++u) {
            STEP3_8_BS1F(t, false, 64, false, true, 64, false);
          }
          STEP3_8_BS1F(tiles - 2, false, 64, false, true, LAST, true); ++u;
          STEP3_8_BS1F(tiles - 1, false, LAST, true, false, LAST, true); ++u;
        }
#undef STEP3_8_BS1F
        const GPre4x4 gpre0_0 = gatePre4x4<true, GATED>(p, row0, rA0, h, q0 + tqA * BQ, warp, g, tig);
        const GPre4x4 gpre0_1 = gatePre4x4<true, GATED>(p, row0, rA0 + 1, h, q0 + tqA * BQ, warp, g, tig);
        const GPre4x4 gpre0_2 = gatePre4x4<true, GATED>(p, row0, wgU, h, q0 + BQ, warp, g, tig);
        writeOut4x4<true, true, GATHER_E8, GATED, false, HAS_GATE_LUT>(p, row0, rA0,     h, q0 + tqA * BQ, warp, g, tig, a0, ovfMask, 1u, gateLut, &gpre0_0);
        writeOut4x4<true, true, GATHER_E8, GATED, false, HAS_GATE_LUT>(p, row0, rA0 + 1, h, q0 + tqA * BQ, warp, g, tig, a1, ovfMask, 4u, gateLut, &gpre0_1);
        writeOut4x4<true, true, GATHER_E8, GATED, false, HAS_GATE_LUT>(p, row0, wgU,     h, q0 + BQ,       warp, g, tig, a2, ovfMask, 16u, gateLut, &gpre0_2);
      } else if constexpr (QWG && V8T == 2 && !ONE_FENCE) {
        const int wgU = __shfl_sync(~0u, wg, 0);
        const int tqA = (wgU < 2) ? 0 : 2, rA0 = (wgU & 1) * 2;
        const uint32_t qSlot = __shfl_sync(~0u, smBase + O_Q + (uint32_t)qs * Q_QUAD, 0);
        const uint32_t qA0Addr = qSlot + (uint32_t)tqA * Q_TILE + (uint32_t)rA0 * 2048u;
        const uint32_t qBAddr  = qSlot + Q_TILE + (uint32_t)wgU * 2048u;
        const uint32_t kBase0  = __shfl_sync(~0u, smBase + (uint32_t)KV0_OFF, 0);
        const uint32_t kdBase0 = (uint32_t)desc32(kBase0);
        constexpr uint32_t KD_RSTEP = 2048u >> 4;
        const uint32_t vBase0  = __shfl_sync(~0u, smBase + (uint32_t)(KV0_OFF + K_BLK), 0);
        constexpr uint32_t V8_RSTEP = 512u;
        PVAcc4x4 a0{}, a1{}, a2{};
        __half2 thresh0 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
        uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, ovfMask = 0u;
        uint32_t biasA[16], carry[16];
        int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
        barWait(full + curS, curPh);
        loadBiasMaskXor4x4<64, false, STG, BIAS_T>(0, tqA, curS, n, tig, bBase0, biasA);
#define STEP3_8_BS(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
          const uint64_t vdTile = desc64_2048(vBase0 + (uint32_t)curS * STG); \
          copyBias4x4<CW>(biasA, carry); \
          issueQK8_4x4<CW, STG, false>(curS, kdBase0 + (uint32_t)rA0 * KD_RSTEP, qA0Addr, carry); \
          issueQK8_4x4<CW, STG, false>(curS, kdBase0 + (uint32_t)(rA0 + 1) * KD_RSTEP, qA0Addr + 2048u, biasA); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); \
          softmaxPV8_4x4<CW, FIRST, true, 0, STG, false, BIAS_T>(carry, a0, thresh0, bFold0, ovfMask, 1u, vdTile + (uint64_t)rA0 * (V8_RSTEP >> 4), biasA); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(biasA); \
          softmaxPV8_4x4<CW, FIRST, true, 0, STG, false, BIAS_T>(biasA, a1, thresh1, bFold1, ovfMask, 4u, vdTile + (uint64_t)(rA0 + 1) * (V8_RSTEP >> 4), carry); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); a0.fence(); \
          loadBiasMaskXor4x4<CW, CLAST, STG, BIAS_T>(T_IDX, 1, curS, n, tig, bBase0, carry); \
          issueQK8_4x4<CW, STG, false>(curS, kdBase0 + (uint32_t)wgU * KD_RSTEP, qBAddr, carry); \
          wgWait0(); fenceR(biasA); a1.fence(); fenceR(carry); \
          if constexpr (!(HASNXT)) { if (lane == 0) barArrive(qEmpty + qs); } \
          softmaxPV8_4x4<CW, FIRST, true, 0, STG, false, BIAS_T>(carry, a2, thresh2, bFold2, ovfMask, 16u, vdTile + (uint64_t)wgU * (V8_RSTEP >> 4), biasA); \
          if constexpr (HASNXT) { \
            int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; } \
            barWait(full + nxtS, nxtPh); \
            loadBiasMaskXor4x4<NW, NLAST, STG, BIAS_T>((T_IDX) + 1, tqA, nxtS, n, tig, bBase0, biasA); \
            wgWait0(); fenceR(carry); a2.fence(); \
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
            curS = nxtS; curPh = nxtPh; \
          } else { \
            wgWait0(); fenceR(carry); a2.fence(); \
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
          } \
        } while (0)
        STEP3_8_BS(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
        for (int t = 1; t < tiles - 2; ++t, ++u) {
          STEP3_8_BS(t, false, 64, false, true, 64, false);
        }
        STEP3_8_BS(tiles - 2, false, 64, false, true, LAST, true); ++u;
        STEP3_8_BS(tiles - 1, false, LAST, true, false, LAST, true); ++u;
#undef STEP3_8_BS
        const GPre4x4 gpre1_0 = gatePre4x4<true, GATED>(p, row0, rA0, h, q0 + tqA * BQ, warp, g, tig);
        const GPre4x4 gpre1_1 = gatePre4x4<true, GATED>(p, row0, rA0 + 1, h, q0 + tqA * BQ, warp, g, tig);
        const GPre4x4 gpre1_2 = gatePre4x4<true, GATED>(p, row0, wgU, h, q0 + BQ, warp, g, tig);
        writeOut4x4<true, true, GATHER_E8, GATED, false, HAS_GATE_LUT>(p, row0, rA0,     h, q0 + tqA * BQ, warp, g, tig, a0, ovfMask, 1u, gateLut, &gpre1_0);
        writeOut4x4<true, true, GATHER_E8, GATED, false, HAS_GATE_LUT>(p, row0, rA0 + 1, h, q0 + tqA * BQ, warp, g, tig, a1, ovfMask, 4u, gateLut, &gpre1_1);
        writeOut4x4<true, true, GATHER_E8, GATED, false, HAS_GATE_LUT>(p, row0, wgU,     h, q0 + BQ,       warp, g, tig, a2, ovfMask, 16u, gateLut, &gpre1_2);
      } else if constexpr (BS3_8D) {
        const int wgU = __shfl_sync(~0u, wg, 0);
        const int tqA = (wgU < 2) ? 0 : 2, rA0 = (wgU & 1) * 2;
        const uint32_t qA0Addr = __shfl_sync(~0u, smBase + O_Q + (uint32_t)tqA * Q_TILE + (uint32_t)rA0 * 2048u, 0);
        const uint32_t qBAddr  = __shfl_sync(~0u, smBase + O_Q + Q_TILE + (uint32_t)wgU * 2048u, 0);
        const uint32_t kBase0  = __shfl_sync(~0u, smBase + (uint32_t)KV0_OFF, 0);
        const uint32_t kdBase0 = (uint32_t)desc32(kBase0);
        constexpr uint32_t KD_RSTEP = 2048u >> 4;
        const uint32_t vBase3  = kBase0 + K_BLK + 3u * 4096u;
        const uint32_t vStart3 = __shfl_sync(~0u, (vBase3 >> 4) + ((su(smem + O_ONES) - vBase3) << 12), 0);
        constexpr uint64_t V_RPOS8 = 0x00ffff00ull;
        PVAcc4x4 a0{}, a1{}, a2{};
        __half2 peaks0 = __float2half2_rn(-65504.f), peaks1 = __float2half2_rn(-65504.f), peaks2 = __float2half2_rn(-65504.f);
        __half2 thresh0 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
        uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, ovfMask = 0u;
        uint32_t biasA[16], carry[16];
        int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
        barWait(full + curS, curPh);
        loadBiasMaskXor4x4<64, false, STG, BIAS_T>(0, tqA, curS, n, tig, bBase0, biasA);
#define STEP3_8D_BS(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
          const uint64_t vdTile3 = ((2ull << 62) | (32ull << 32)) | (uint64_t)(vStart3 + (uint32_t)curS * startStepS + (uint32_t)(CW / 16 - 1) * (64u - (64u << 16))); \
          copyBias4x4<CW>(biasA, carry); \
          issueQK8_4x4<CW, STG, false>(curS, kdBase0 + (uint32_t)rA0 * KD_RSTEP, qA0Addr, carry); \
          issueQK8_4x4<CW, STG, false>(curS, kdBase0 + (uint32_t)(rA0 + 1) * KD_RSTEP, qA0Addr + 2048u, biasA); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); \
          softmaxPV_4x4_vd<CW, FIRST, false, 1, 0, STG, BIAS_T>(curS, vdTile3 + (uint64_t)(3 - rA0) * V_RPOS8, carry, a0, peaks0, thresh0, bFold0, ovfMask, 1u, biasA); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(biasA); \
          softmaxPV_4x4_vd<CW, FIRST, false, 1, 0, STG, BIAS_T>(curS, vdTile3 + (uint64_t)(2 - rA0) * V_RPOS8, biasA, a1, peaks1, thresh1, bFold1, ovfMask, 4u, carry); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); a0.fence(); \
          loadBiasMaskXor4x4<CW, CLAST, STG, BIAS_T>(T_IDX, 1, curS, n, tig, bBase0, carry); \
          issueQK8_4x4<CW, STG, false>(curS, kdBase0 + (uint32_t)wgU * KD_RSTEP, qBAddr, carry); \
          wgWait0(); fenceR(biasA); a1.fence(); fenceR(carry); \
          if constexpr (!(HASNXT)) { if (lane == 0) barArrive(qEmpty + qs); } \
          softmaxPV_4x4_vd<CW, FIRST, false, 1, 0, STG, BIAS_T>(curS, vdTile3 + (uint64_t)(3 - wgU) * V_RPOS8, carry, a2, peaks2, thresh2, bFold2, ovfMask, 16u, biasA); \
          if constexpr (HASNXT) { \
            int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; } \
            barWait(full + nxtS, nxtPh); \
            loadBiasMaskXor4x4<NW, NLAST, STG, BIAS_T>((T_IDX) + 1, tqA, nxtS, n, tig, bBase0, biasA); \
            wgWait0(); fenceR(carry); a2.fence(); \
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
            curS = nxtS; curPh = nxtPh; \
          } else { \
            wgWait0(); fenceR(carry); a2.fence(); \
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
          } \
        } while (0)
        STEP3_8D_BS(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
        for (int t = 1; t < tiles - 2; ++t, ++u) {
          STEP3_8D_BS(t, false, 64, false, true, 64, false);
        }
        STEP3_8D_BS(tiles - 2, false, 64, false, true, LAST, true); ++u;
        STEP3_8D_BS(tiles - 1, false, LAST, true, false, LAST, true); ++u;
#undef STEP3_8D_BS
        const GPre4x4 gpre2_0 = gatePre4x4<false, GATED>(p, row0, rA0, h, q0 + tqA * BQ, warp, g, tig);
        const GPre4x4 gpre2_1 = gatePre4x4<false, GATED>(p, row0, rA0 + 1, h, q0 + tqA * BQ, warp, g, tig);
        const GPre4x4 gpre2_2 = gatePre4x4<false, GATED>(p, row0, wgU, h, q0 + BQ, warp, g, tig);
        writeOut4x4<false, false, false, GATED, false, HAS_GATE_LUT>(p, row0, rA0,     h, q0 + tqA * BQ, warp, g, tig, a0, ovfMask, 1u, gateLut, &gpre2_0);
        writeOut4x4<false, false, false, GATED, false, HAS_GATE_LUT>(p, row0, rA0 + 1, h, q0 + tqA * BQ, warp, g, tig, a1, ovfMask, 4u, gateLut, &gpre2_1);
        writeOut4x4<false, false, false, GATED, false, HAS_GATE_LUT>(p, row0, wgU,     h, q0 + BQ,       warp, g, tig, a2, ovfMask, 16u, gateLut, &gpre2_2);
      } else {
      PVAcc4x4 a0{}, a1{}, a2{};
      __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
      __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      __half2 peaks2 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, ovfMask = 0u;
      uint32_t carry[16], next[16];
      int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
      loadQK8_4x4<64, false, STG, false, false, BIAS_T>(0, 0, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd0, carry);
      wgWait0(); fenceR(carry);
#define STEP3_8(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
        constexpr bool OF = ONE_FENCE && (V8T > 0) && !(CLAST); \
        doPV(std::integral_constant<int, CW>{}, std::bool_constant<FIRST>{}, std::integral_constant<int, 1>{}, std::bool_constant<OF>{}, curS, carry, a0, peaks0, thresh0, bFold0, ovfMask, 1u, next); \
        loadQK8_4x4<CW, CLAST, STG, true, OF, BIAS_T>(1, T_IDX, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd1, next); \
        wgWait0(); fenceR(carry); fenceR(next); a0.fence(); \
        doPV(std::integral_constant<int, CW>{}, std::bool_constant<FIRST>{}, std::integral_constant<int, 2>{}, std::bool_constant<OF>{}, curS, next, a1, peaks1, thresh1, bFold1, ovfMask, 4u, carry); \
        loadQK8_4x4<CW, CLAST, STG, true, OF, BIAS_T>(2, T_IDX, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd2, carry); \
        wgWait0(); fenceR(next); fenceR(carry); a1.fence(); \
        if constexpr (!(HASNXT)) { if (lane == 0) barArrive(qEmpty + qs); } \
        doPV(std::integral_constant<int, CW>{}, std::bool_constant<FIRST>{}, std::integral_constant<int, 0>{}, std::false_type{}, curS, carry, a2, peaks2, thresh2, bFold2, ovfMask, 16u, next); \
        if constexpr (HASNXT) { \
          int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; } \
          loadQK8_4x4<NW, NLAST, STG, false, false, BIAS_T>(0, (T_IDX) + 1, nxtS, nxtPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd0, next); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); a2.fence(); \
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
          wgWait0(); fenceR(next); \
          for (int i = 0; i < 16; ++i) { carry[i] = next[i]; } \
          curS = nxtS; curPh = nxtPh; \
        } else { \
          wgWait0(); fenceR(carry); a2.fence(); \
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
        } \
      } while (0)
      STEP3_8(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t, ++u) {
        STEP3_8(t, false, 64, false, true, 64, false);
      }
      STEP3_8(tiles - 2, false, 64, false, true, LAST, true); ++u;
      STEP3_8(tiles - 1, false, LAST, true, false, LAST, true); ++u;
#undef STEP3_8
      const GPre4x4 gpre3_0 = gatePre4x4<(V8T == 2), GATED>(p, row0, wg, h, q0, warp, g, tig);
      const GPre4x4 gpre3_1 = gatePre4x4<(V8T == 2), GATED>(p, row0, wg, h, q0 + BQ, warp, g, tig);
      const GPre4x4 gpre3_2 = gatePre4x4<(V8T == 2), GATED>(p, row0, wg, h, q0 + 2 * BQ, warp, g, tig);
      writeOut4x4<APPROX, (V8T == 2), GATHER_E8, GATED, false, HAS_GATE_LUT>(p, row0, wg, h, q0, warp, g, tig, a0, ovfMask, 1u, gateLut, &gpre3_0);
      writeOut4x4<APPROX, (V8T == 2), GATHER_E8, GATED, false, HAS_GATE_LUT>(p, row0, wg, h, q0 + BQ, warp, g, tig, a1, ovfMask, 4u, gateLut, &gpre3_1);
      writeOut4x4<APPROX, (V8T == 2), GATHER_E8, GATED, false, HAS_GATE_LUT>(p, row0, wg, h, q0 + 2 * BQ, warp, g, tig, a2, ovfMask, 16u, gateLut, &gpre3_2);
      }
    } else if constexpr (QWG && V8T > 0) {
      const int bSlot = LF_FL8_4X4_OPT ? __shfl_sync(~0u, (PAIR8 && isPair) ? (wg & 1) : wg, 0) : ((PAIR8 && isPair) ? (wg & 1) : wg);
      const uint32_t kvOff = LF_FL8_4X4_OPT ? __shfl_sync(~0u, (PAIR8 && isPair && wg >= 2) ? (uint32_t)KV1_OFF : (uint32_t)KV0_OFF, 0) : ((PAIR8 && isPair && wg >= 2) ? (uint32_t)KV1_OFF : (uint32_t)KV0_OFF);
      const uint32_t outRowQPack = LF_FL8_4X4_OPT ? __shfl_sync(~0u, ((uint32_t)(row0 + ((PAIR8 && isPair && wg >= 2) ? 4 : 0)) << 16) | (uint32_t)(q0 + bSlot * BQ), 0) : 0u;
      const uint32_t qWgSlot = __shfl_sync(~0u, smBase + O_Q + (uint32_t)qs * Q_QUAD + (uint32_t)wg * Q_TILE, 0);
      const uint32_t kBase0 = __shfl_sync(~0u, smBase + kvOff, 0);
      const uint32_t kdBase0 = (uint32_t)desc32(kBase0);
      constexpr uint32_t KD_RSTEP = 2048u >> 4;
      const uint32_t vBase0 = __shfl_sync(~0u, smBase + kvOff + K_BLK, 0);
      constexpr uint32_t V8_RSTEP = (V8T == 2) ? 512u : (uint32_t)V_ROW;
      PVAcc4x4 a0{}, a1{}, a2{}, a3{};
      __half2 thresh0 = __float2half2_rn(-65504.f);
      __half2 thresh1 = __float2half2_rn(-65504.f);
      __half2 thresh2 = __float2half2_rn(-65504.f);
      __half2 thresh3 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, bFold3 = 0u, ovfMask = 0u;
      uint32_t bias8[8], carry[16], next[16];
      int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
      barWait(full + curS, curPh);
      loadBiasLo8_4x4<64, false, STG, BIAS_T>(0, bSlot, curS, n, tig, bBase0, bBase1, bias8);
      seedBiasHi8_4x4<64, false, STG, BIAS_T>(0, bSlot, curS, n, tig, bBase2, bBase3, bias8, carry);
      issueQK8_4x4<64, STG, false>(curS, kdBase0, qWgSlot, carry);
      wgWait0(); fenceR(carry);
#define STEP4_8_QWG(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
        constexpr bool OF = ONE_FENCE && (LF_FL8_4X4_OPT ? true : !(CLAST)); \
        const uint64_t vdTile = (V8T == 2) ? desc64_2048(vBase0 + (uint32_t)curS * STG) : desc64(vBase0 + (uint32_t)curS * STG); \
        softmaxPV8_4x4_qwg<CW, FIRST, CLAST, (V8T == 2), STG, OF, BIAS_T>(T_IDX, bSlot, curS, n, tig, bBase2, bBase3, bias8, carry, a0, thresh0, bFold0, ovfMask, 1u, vdTile, next); \
        issueQK8_4x4<CW, STG, OF>(curS, kdBase0 + KD_RSTEP, qWgSlot + 2048u, next); \
        wgWait0(); fenceR(carry); fenceR(next); a0.fence(); \
        softmaxPV8_4x4_qwg<CW, FIRST, CLAST, (V8T == 2), STG, OF, BIAS_T>(T_IDX, bSlot, curS, n, tig, bBase2, bBase3, bias8, next, a1, thresh1, bFold1, ovfMask, 4u, vdTile + (uint64_t)(V8_RSTEP >> 4), carry); \
        issueQK8_4x4<CW, STG, OF>(curS, kdBase0 + 2u * KD_RSTEP, qWgSlot + 4096u, carry); \
        wgWait0(); fenceR(next); fenceR(carry); a1.fence(); \
        softmaxPV8_4x4_qwg<CW, FIRST, CLAST, (V8T == 2), STG, OF, BIAS_T>(T_IDX, bSlot, curS, n, tig, bBase2, bBase3, bias8, carry, a2, thresh2, bFold2, ovfMask, 16u, vdTile + 2ull * (uint64_t)(V8_RSTEP >> 4), next); \
        issueQK8_4x4<CW, STG, OF>(curS, kdBase0 + 3u * KD_RSTEP, qWgSlot + 6144u, next); \
        wgWait0(); fenceR(carry); fenceR(next); a2.fence(); \
        if constexpr (!(HASNXT)) { __syncwarp(); if (lane == 0) barArrive(qEmpty + qs); } \
        if constexpr (OF && HASNXT) { \
          int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; } \
          softmaxPV8_4x4_qwg_next<CW, NW, FIRST, NLAST, (V8T == 2), STG, BIAS_T>((T_IDX) + 1, bSlot, nxtS, nxtPh, full, n, tig, bBase0, bBase1, bBase2, bBase3, bias8, next, a3, thresh3, bFold3, ovfMask, 64u, vdTile + 3ull * (uint64_t)(V8_RSTEP >> 4), carry); \
          issueQK8_4x4<NW, STG, true>(nxtS, kdBase0, qWgSlot, carry); \
          wgWait0(); fenceR(next); fenceR(carry); a3.fence(); \
          if constexpr (LF_FL8_4X4_OPT == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); \
          __syncwarp(); if (lane == 0) barArrive(empty + curS); \
          curS = nxtS; curPh = nxtPh; \
        } else { \
          softmaxPV8_4x4<CW, FIRST, (V8T == 2), 0, STG, false, BIAS_T>(next, a3, thresh3, bFold3, ovfMask, 64u, vdTile + 3ull * (uint64_t)(V8_RSTEP >> 4), carry, curS, bBase0, bBase1, bBase2, bBase3); \
          if constexpr (HASNXT) { \
            int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; } \
            barWait(full + nxtS, nxtPh); \
            loadBiasLo8_4x4<NW, NLAST, STG, BIAS_T>((T_IDX) + 1, bSlot, nxtS, n, tig, bBase0, bBase1, bias8); \
            seedBiasHi8_4x4<NW, NLAST, STG, BIAS_T>((T_IDX) + 1, bSlot, nxtS, n, tig, bBase2, bBase3, bias8, carry); \
            issueQK8_4x4<NW, STG, false>(nxtS, kdBase0, qWgSlot, carry); \
            asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
            fenceR(next); a3.fence(); \
            if constexpr (LF_FL8_4X4_OPT == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); \
            __syncwarp(); if (lane == 0) barArrive(empty + curS); \
            wgWait0(); fenceR(carry); \
            curS = nxtS; curPh = nxtPh; \
          } else { \
            wgWait0(); fenceR(next); a3.fence(); \
            if constexpr (LF_FL8_4X4_OPT && (LAST == 32 || LAST == 64)) { ovfMask |= pinRow(next[LAST / 8 - 1], 128u); } \
            if constexpr (LF_FL8_4X4_OPT == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); \
            __syncwarp(); if (lane == 0) barArrive(empty + curS); \
          } \
        } \
      } while (0)
      if constexpr (SPARSE && LAST == 64) {
        const uint32_t spM = __shfl_sync(~0u, rdSpMeta(qs), 0);
        const int spMid = (int)(spM >> 1) - 2;
        u += (spM >> 1);
        STEP4_8_QWG(0, true, 64, false, true, 64, false);
#pragma unroll 1
        for (int it = 1; it < spMid; ++it) {
          STEP4_8_QWG(it, false, 64, false, true, 64, false);
        }
        const int tEnd = (spM & 1u) ? (tiles - 1) : 0;
        STEP4_8_QWG(tEnd - 1, false, 64, false, true, LAST, true);
        STEP4_8_QWG(tEnd,     false, LAST, true, false, LAST, true);
      } else if constexpr (SPARSE) {
        const int spSteps = __shfl_sync(~0u, (int)rdSpMeta(qs), 0);
        u += (uint32_t)spSteps;
        STEP4_8_QWG(0, true, 64, false, true, 64, false);
#pragma unroll 1
        for (int it = 1; it < spSteps - 2; ++it) {
          STEP4_8_QWG(it, false, 64, false, true, 64, false);
        }
        STEP4_8_QWG(tiles - 2, false, 64, false, true, LAST, true);
        STEP4_8_QWG(tiles - 1, false, LAST, true, false, LAST, true);
      } else {
        STEP4_8_QWG(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
        for (int t = 1; t < tiles - 2; ++t, ++u) {
          STEP4_8_QWG(t, false, 64, false, true, 64, false);
        }
        STEP4_8_QWG(tiles - 2, false, 64, false, true, LAST, true); ++u;
        STEP4_8_QWG(tiles - 1, false, LAST, true, false, LAST, true); ++u;
      }
#undef STEP4_8_QWG
      const int outRow0 = LF_FL8_4X4_OPT ? (int)(outRowQPack >> 16) : (row0 + ((PAIR8 && isPair && wg >= 2) ? 4 : 0));
      const int qOut = LF_FL8_4X4_OPT ? (int)(outRowQPack & 0xffffu) : (q0 + bSlot * BQ);
      const GPre4x4 gpre4_0 = gatePre4x4<(V8T == 2), GATED>(p, outRow0, 0, h, qOut, warp, g, tig);
      const GPre4x4 gpre4_1 = gatePre4x4<(V8T == 2), GATED>(p, outRow0, 1, h, qOut, warp, g, tig);
      const GPre4x4 gpre4_2 = gatePre4x4<(V8T == 2), GATED>(p, outRow0, 2, h, qOut, warp, g, tig);
      const GPre4x4 gpre4_3 = gatePre4x4<(V8T == 2), GATED>(p, outRow0, 3, h, qOut, warp, g, tig);
      writeOut4x4<APPROX, (V8T == 2), GATHER_E8, GATED, false, HAS_GATE_LUT>(p, outRow0, 0, h, qOut, warp, g, tig, a0, ovfMask, 1u, gateLut, &gpre4_0);
      writeOut4x4<APPROX, (V8T == 2), GATHER_E8, GATED, false, HAS_GATE_LUT>(p, outRow0, 1, h, qOut, warp, g, tig, a1, ovfMask, 4u, gateLut, &gpre4_1);
      writeOut4x4<APPROX, (V8T == 2), GATHER_E8, GATED, false, HAS_GATE_LUT>(p, outRow0, 2, h, qOut, warp, g, tig, a2, ovfMask, 16u, gateLut, &gpre4_2);
      writeOut4x4<APPROX, (V8T == 2), GATHER_E8, GATED, false, HAS_GATE_LUT>(p, outRow0, 3, h, qOut, warp, g, tig, a3, ovfMask, 64u, gateLut, &gpre4_3);
    } else if constexpr (QWG && V8T == 0 && !APPROX) {
      const int wgU = __shfl_sync(~0u, wg, 0);
      const int bSlot = (PAIR8 && isPair) ? (wgU & 1) : wgU;
      const uint32_t kvOff = (PAIR8 && isPair && wgU >= 2) ? (uint32_t)KV1_OFF : (uint32_t)KV0_OFF;
      const uint32_t qWgAddr = __shfl_sync(~0u, smBase + O_Q + (uint32_t)wgU * Q_TILE, 0);
      const uint32_t kBase0 = __shfl_sync(~0u, smBase + kvOff, 0);
      const uint32_t kdBase0 = (uint32_t)desc32(kBase0);
      constexpr uint32_t KD_RSTEP = 2048u >> 4;
      const uint32_t vBase3 = kBase0 + K_BLK + 3u * 4096u;
      const uint32_t vStart3 = __shfl_sync(~0u, (vBase3 >> 4) + ((su(smem + O_ONES) - vBase3) << 12), 0);
      constexpr uint64_t V_RPOS8 = 0x00ffff00ull;
      PVAcc4x4 a0{}, a1{}, a2{}, a3{};
      __half2 peaks0 = __float2half2_rn(-65504.f), peaks1 = __float2half2_rn(-65504.f);
      __half2 peaks2 = __float2half2_rn(-65504.f), peaks3 = __float2half2_rn(-65504.f);
      __half2 thresh0 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      __half2 thresh2 = __float2half2_rn(-65504.f), thresh3 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, bFold3 = 0u, ovfMask = 0u;
      uint32_t bias[16], carry[16];
      int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
      barWait(full + curS, curPh);
      constexpr bool USE_PAIR_G2_8D = (!SPLIT && PAIR8 == 0 && (LAST == 48 || LAST == 16)) || (PAIR8 == 2);
      loadBiasMaskXor4x4<64, false, STG, BIAS_T>(0, bSlot, curS, n, tig, bBase0, carry);
#define STEP4_8D_QWG(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
        const uint64_t vdTile3 = ((2ull << 62) | (32ull << 32)) | (uint64_t)(vStart3 + (uint32_t)curS * startStepS + (uint32_t)(CW / 16 - 1) * (64u - (64u << 16))); \
        copyBias4x4<CW>(carry, bias); \
        issueQK8_4x4<CW, STG, false>(curS, kdBase0,            qWgAddr,          carry); \
        issueQK8_4x4<CW, STG, false>(curS, kdBase0 + KD_RSTEP, qWgAddr + 2048u,  bias); \
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
        fenceR(carry); \
        softmaxPV_4x4_vd<CW, FIRST, false, (USE_PAIR_G2_8D ? 2 : 1), 0, STG, BIAS_T>(curS, vdTile3 + 3ull * V_RPOS8, carry, a0, peaks0, thresh0, bFold0, ovfMask, 1u, bias); \
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
        fenceR(bias); \
        softmaxPV_4x4_vd<CW, FIRST, false, (USE_PAIR_G2_8D ? 2 : 1), 0, STG, BIAS_T>(curS, vdTile3 + 2ull * V_RPOS8, bias, a1, peaks1, thresh1, bFold1, ovfMask, 4u, carry); \
        if constexpr (USE_PAIR_G2_8D) { \
          wgWait0(); fenceR(carry); a0.fence(); fenceR(bias); a1.fence(); \
          loadBiasMaskXor4x4<CW, CLAST, STG, BIAS_T>(T_IDX, bSlot, curS, n, tig, bBase0, carry); \
        } else { \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); a0.fence(); \
          loadBiasMaskXor4x4<CW, CLAST, STG, BIAS_T>(T_IDX, bSlot, curS, n, tig, bBase0, carry); \
          wgWait0(); fenceR(bias); a1.fence(); \
        } \
        copyBias4x4<CW>(carry, bias); \
        issueQK8_4x4<CW, STG, false>(curS, kdBase0 + 2u * KD_RSTEP, qWgAddr + 4096u,  carry); \
        issueQK8_4x4<CW, STG, false>(curS, kdBase0 + 3u * KD_RSTEP, qWgAddr + 6144u,  bias); \
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
        fenceR(carry); \
        softmaxPV_4x4_vd<CW, FIRST, false, (USE_PAIR_G2_8D ? 2 : 1), 0, STG, BIAS_T>(curS, vdTile3 + V_RPOS8, carry, a2, peaks2, thresh2, bFold2, ovfMask, 16u, bias); \
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
        fenceR(bias); \
        if constexpr (!(HASNXT)) { if (lane == 0) barArrive(qEmpty + qs); } \
        softmaxPV_4x4_vd<CW, FIRST, false, (USE_PAIR_G2_8D ? 2 : 1), 0, STG, BIAS_T>(curS, vdTile3, bias, a3, peaks3, thresh3, bFold3, ovfMask, 64u, carry); \
        if constexpr (USE_PAIR_G2_8D) { \
          wgWait0(); fenceR(carry); a2.fence(); fenceR(bias); a3.fence(); \
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
          if constexpr (HASNXT) { \
            int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; } \
            barWait(full + nxtS, nxtPh); \
            loadBiasMaskXor4x4<NW, NLAST, STG, BIAS_T>((T_IDX) + 1, bSlot, nxtS, n, tig, bBase0, carry); \
            curS = nxtS; curPh = nxtPh; \
          } \
        } else if constexpr (HASNXT) { \
          int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; } \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); a2.fence(); \
          barWait(full + nxtS, nxtPh); \
          loadBiasMaskXor4x4<NW, NLAST, STG, BIAS_T>((T_IDX) + 1, bSlot, nxtS, n, tig, bBase0, carry); \
          wgWait0(); fenceR(bias); a3.fence(); \
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
          curS = nxtS; curPh = nxtPh; \
        } else { \
          wgWait0(); fenceR(carry); a2.fence(); fenceR(bias); a3.fence(); \
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
        } \
      } while (0)
      STEP4_8D_QWG(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t, ++u) {
        STEP4_8D_QWG(t, false, 64, false, true, 64, false);
      }
      STEP4_8D_QWG(tiles - 2, false, 64, false, true, LAST, true); ++u;
      STEP4_8D_QWG(tiles - 1, false, LAST, true, false, LAST, true); ++u;
#undef STEP4_8D_QWG
      const int outRow0 = row0 + ((PAIR8 && isPair && wgU >= 2) ? 4 : 0);
      const int qOut = q0 + bSlot * BQ;
      const GPre4x4 gpre5_0 = gatePre4x4<false, GATED>(p, outRow0, 0, h, qOut, warp, g, tig);
      const GPre4x4 gpre5_1 = gatePre4x4<false, GATED>(p, outRow0, 1, h, qOut, warp, g, tig);
      const GPre4x4 gpre5_2 = gatePre4x4<false, GATED>(p, outRow0, 2, h, qOut, warp, g, tig);
      const GPre4x4 gpre5_3 = gatePre4x4<false, GATED>(p, outRow0, 3, h, qOut, warp, g, tig);
      writeOut4x4<false, false, false, GATED, false, HAS_GATE_LUT>(p, outRow0, 0, h, qOut, warp, g, tig, a0, ovfMask, 1u, gateLut, &gpre5_0);
      writeOut4x4<false, false, false, GATED, false, HAS_GATE_LUT>(p, outRow0, 1, h, qOut, warp, g, tig, a1, ovfMask, 4u, gateLut, &gpre5_1);
      writeOut4x4<false, false, false, GATED, false, HAS_GATE_LUT>(p, outRow0, 2, h, qOut, warp, g, tig, a2, ovfMask, 16u, gateLut, &gpre5_2);
      writeOut4x4<false, false, false, GATED, false, HAS_GATE_LUT>(p, outRow0, 3, h, qOut, warp, g, tig, a3, ovfMask, 64u, gateLut, &gpre5_3);
    } else {
      const uint32_t kdLoB = (PAIR8 && isPair) ? kd1Lo : kd0Lo;
      const uint32_t startBaseSB = (PAIR8 && isPair) ? startBaseS1 : startBaseS;
      const int tq2 = (PAIR8 && isPair) ? 0 : 2;
      const int tq3 = (PAIR8 && isPair) ? 1 : 3;
      PVAcc4x4 a0{}, a1{}, a2{}, a3{};
      __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
      __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      __half2 peaks2 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
      __half2 peaks3 = __float2half2_rn(-65504.f), thresh3 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, bFold3 = 0u, ovfMask = 0u;
      uint32_t carry[16], next[16];
      int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
      loadQK8_4x4<64, false, STG, false, false, BIAS_T>(0, 0, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd0, carry);
      wgWait0(); fenceR(carry);
#define STEP4_8(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
        constexpr bool OF = ONE_FENCE && (V8T > 0) && !(CLAST); \
        doPV(std::integral_constant<int, CW>{}, std::bool_constant<FIRST>{}, std::integral_constant<int, 1>{}, std::bool_constant<OF>{}, curS, carry, a0, peaks0, thresh0, bFold0, ovfMask, 1u, next, startBaseS, 1); \
        loadQK8_4x4<CW, CLAST, STG, true, OF, BIAS_T>(1, T_IDX, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd1, next); \
        wgWait0(); fenceR(carry); fenceR(next); a0.fence(); \
        doPV(std::integral_constant<int, CW>{}, std::bool_constant<FIRST>{}, std::integral_constant<int, 2>{}, std::bool_constant<OF>{}, curS, next, a1, peaks1, thresh1, bFold1, ovfMask, 4u, carry, startBaseS, tq2); \
        loadQK8_4x4<CW, CLAST, STG, true, OF, BIAS_T>(tq2, T_IDX, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kdLoB, qd2, carry); \
        wgWait0(); fenceR(next); fenceR(carry); a1.fence(); \
        doPV(std::integral_constant<int, CW>{}, std::bool_constant<FIRST>{}, std::integral_constant<int, 3>{}, std::bool_constant<OF>{}, curS, carry, a2, peaks2, thresh2, bFold2, ovfMask, 16u, next, startBaseSB, tq3); \
        loadQK8_4x4<CW, CLAST, STG, true, OF, BIAS_T>(tq3, T_IDX, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kdLoB, qd3, next); \
        wgWait0(); fenceR(carry); fenceR(next); a2.fence(); \
        if constexpr (!(HASNXT)) { if (lane == 0) barArrive(qEmpty + qs); } \
        doPV(std::integral_constant<int, CW>{}, std::bool_constant<FIRST>{}, std::integral_constant<int, 0>{}, std::false_type{}, curS, next, a3, peaks3, thresh3, bFold3, ovfMask, 64u, carry, startBaseSB); \
        if constexpr (HASNXT) { \
          int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; } \
          loadQK8_4x4<NW, NLAST, STG, false, false, BIAS_T>(0, (T_IDX) + 1, nxtS, nxtPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd0, carry); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(next); a3.fence(); \
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
          wgWait0(); fenceR(carry); \
          curS = nxtS; curPh = nxtPh; \
        } else { \
          wgWait0(); fenceR(next); a3.fence(); \
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
        } \
      } while (0)
      STEP4_8(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t, ++u) {
        STEP4_8(t, false, 64, false, true, 64, false);
      }
      STEP4_8(tiles - 2, false, 64, false, true, LAST, true); ++u;
      STEP4_8(tiles - 1, false, LAST, true, false, LAST, true); ++u;
#undef STEP4_8
      const int rowB = (PAIR8 && isPair) ? (row0 + 4) : row0;
      const int q2Out = (PAIR8 && isPair) ? q0 : (q0 + 2 * BQ);
      const int q3Out = (PAIR8 && isPair) ? (q0 + BQ) : (q0 + 3 * BQ);
      const GPre4x4 gpre6_0 = gatePre4x4<(V8T == 2), GATED>(p, row0, wg, h, q0, warp, g, tig);
      const GPre4x4 gpre6_1 = gatePre4x4<(V8T == 2), GATED>(p, row0, wg, h, q0 + BQ, warp, g, tig);
      const GPre4x4 gpre6_2 = gatePre4x4<(V8T == 2), GATED>(p, rowB, wg, h, q2Out, warp, g, tig);
      const GPre4x4 gpre6_3 = gatePre4x4<(V8T == 2), GATED>(p, rowB, wg, h, q3Out, warp, g, tig);
      writeOut4x4<APPROX, (V8T == 2), GATHER_E8, GATED, false, HAS_GATE_LUT>(p, row0, wg, h, q0, warp, g, tig, a0, ovfMask, 1u, gateLut, &gpre6_0);
      writeOut4x4<APPROX, (V8T == 2), GATHER_E8, GATED, false, HAS_GATE_LUT>(p, row0, wg, h, q0 + BQ, warp, g, tig, a1, ovfMask, 4u, gateLut, &gpre6_1);
      writeOut4x4<APPROX, (V8T == 2), GATHER_E8, GATED, false, HAS_GATE_LUT>(p, rowB, wg, h, q2Out, warp, g, tig, a2, ovfMask, 16u, gateLut, &gpre6_2);
      writeOut4x4<APPROX, (V8T == 2), GATHER_E8, GATED, false, HAS_GATE_LUT>(p, rowB, wg, h, q3Out, warp, g, tig, a3, ovfMask, 64u, gateLut, &gpre6_3);
    }
  }
#endif
}


// The ticket is allocated on the first claiming launch made outside graph capture. A launch captured before that
// gets nullptr and keeps the static schedule (same output), so a pass that only starts claiming under capture is safe.
// (one ticket buffer for all four tail units: defined in this unit, declared in flash90_4x4_8_l*_tu.cu)
#ifdef FL8_4X4_LAST
uint32_t* flTicketDev4x4(cudaStream_t stream);
#else
uint32_t* flTicketDev4x4(cudaStream_t stream) {
  static LF_TLS uint32_t* d = nullptr;
  if (!d) {
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) return nullptr;
    if (cudaMalloc(&d, 256) != cudaSuccess) { d = nullptr; fprintf(stderr, "flash90_4x4: ticket cudaMalloc failed\n"); exit(1); }
  }
  return d;
}
#endif
template <int LAST>
static void run8_4x4(const Params& p, int sms, bool useRh, bool gatherE8, cudaStream_t stream, bool usePdl) {
  // (GENIE) a launch that claims items by ticket zeroes the ticket first (a captured memset, so every replay starts at 0).
  auto lp4 = [&](auto kern, dim3 g, dim3 b, size_t sm, const Params& pp, BalSched bb, SplitTail ss, cudaStream_t strm, bool pdl) {
    const bool want = (LF_FL_SP_DYN != 0) && !pdl && !ss.on && (pp.spBuf != nullptr);   // sparse launches only
    if (want && (bb.ticket = flTicketDev4x4(strm)) != nullptr) {
      if (cudaMemsetAsync(bb.ticket, 0, sizeof(uint32_t), strm) != cudaSuccess) { fprintf(stderr, "flash90_4x4: ticket memset failed\n"); exit(1); }
    }
    launchPdl4Bal(kern, g, b, sm, pp, bb, ss, strm, pdl);
  };

  constexpr size_t SMEM = 206912, SMEM8T = 221264;
  static const bool fl192s = true;
  static const int flBal = 2;
  static const int flSplit8 = -1;
  static const int flKvFirst = -1;
  // GENIE: the packed 4x4 path's two-producer staging (use3w, through bal.kvFirst == 3). 50e568eb
  // added that form and 94e4207b kept it from 132 SMs up, both measured on OpenBind-0. Mol-1 does
  // not want it on an H100 SXM. One binary a constant apart, Bench7 on real bundles, A B B A,
  // warm mean of calls 2-3, --fp8 --approx, every cif byte-identical. Per length, mean of the
  // A B B A blocks (negative = this form off is faster), blocks negative out of blocks run:
  //   200 -0.34% 4/5 | 400 -0.04% 2/5 | 600 -0.54% 7/7 | 800 -0.21% 3/3 | 1000 -0.20% 4/4
  //   1200 +0.03% 1/4 | 1400 -0.20% 3/3   - 24 of 31 blocks negative, -0.21% over the seven.
  // Clear at 600-1000 and 1400, level at 400 and 1200. Other models were not measured here, so
  // if one of them still wants the two-producer form this wants a gate rather than this default.
  static const int fl8_3w = 0;
  const bool useApprox = p.approx && fl192s && p.outSc >= 16.f;
  const bool useV8t = (useApprox || (p.vCorr != nullptr && fl192s && p.outSc >= 16.f)) && p.pv8t;
  const bool useV8tPack = useV8t && p.pv8tPack;
  if (gatherE8 && !useV8tPack) { fprintf(stderr, "flash90_4x4: gatherE8 requires V8T_M == 2\n"); exit(1); }
  const int grid = std::min(p.items, sms);
  const bool balOn = (flBal == 1) || (flBal == 2 && (!useApprox || p.n <= 448));
  BalSched bal = balOn ? computeBalSched(p.n, p.items, grid) : BalSched{};
  const int kvFirstVal = flKvFirst >= 0 ? flKvFirst : (useV8tPack ? 0 : 1);
  bal.kvFirst = (fl8_3w >= 2 || (fl8_3w == 1 && useApprox)) ? 3 : kvFirstVal;
  const bool doSplit8 = (flSplit8 >= 0) ? (flSplit8 != 0) : (useV8tPack || sms >= 132);
  SplitTail st = doSplit8 ? computeSplitTail(p.n, p.rows, p.heads, grid) : SplitTail{};
  static const int fl8_1f = 1;
  static const int fl8Qwg = -1;
  static const int fl8QwgMinN = 700;
  static const int fl8Pair8 = 1;
  static const int fl4x4Pdl = -1;
  const bool pdlUse = usePdl && (fl4x4Pdl >= 0 ? (fl4x4Pdl != 0) : (p.n < 385));
  const bool useQwg8 = fl8Qwg >= 0 ? (fl8Qwg != 0) : (p.n >= fl8QwgMinN || (useV8tPack && p.n >= 385 && p.n <= 448));
  const int qt1 = (p.n + BQ - 1) / BQ, rg4 = (p.rows + 3) / 4;
  const bool p8Rem2 = ((qt1 & 3) == 2) && qt1 >= 10;
  const bool p8Rem1 = (LF_FL_PAIR8_R1 != 0) && (LAST == 32) && ((qt1 & 3) == 1) && qt1 >= 9 && (useV8tPack || !useApprox);
  const bool usePair8Shape = (fl8Pair8 > 0) && !st.on && (p8Rem2 || p8Rem1) && rg4 >= 2 && ((rg4 & 1) == 0);
  const bool usePair8 = usePair8Shape && useV8tPack && (useQwg8 || p.gate8 || fl8Pair8 >= 2 || qt1 == 10 || p8Rem1);
  const bool usePair8_8d = usePair8Shape && !useApprox && !useV8t && (qt1 >= 14 || p8Rem1 || ((LF_FL_PAIR8_R1 != 0) && qt1 >= 10));
  const int perRowP8 = p8Rem1 ? (((qt1 - 5) >> 2) + 1) : ((qt1 - 2) >> 2);
  const int totalItemsP8 = (rg4 >> 1) * p.heads * (2 * perRowP8 + 1);
  const int gridP8 = (usePair8 || usePair8_8d) ? std::min(totalItemsP8, sms) : grid;
#if LF_FL8_4X4_OPT
  if (p8Rem1 && usePair8) {
    const int kvfSaved = bal.kvFirst;
    bal = computeBalSchedGS(totalItemsP8, gridP8, 2 * perRowP8 - 1, 2);
    bal.kvFirst = kvfSaved;
  }
#endif
  constexpr size_t SMEM8T_P8 = 227408, SMEM8D_P8 = 231552;
#if LF_FL_SP_PASSES != 0
  const bool spRun = (p.spBuf != nullptr) && useV8tPack && useQwg8 && (fl8_1f != 0) && (LF_FL8_4X4_OPT != 0);
  auto launchSpSel = [&](auto btTag) {
    constexpr bool BTV = decltype(btTag)::value;
    constexpr size_t SEL_SMEM = 65536 + 9216;
    static thread_local bool sReady = false;
    auto sk = streamRows8_spSelK<BTV>;
    setSmemOnce4(sk, sReady, SEL_SMEM);
    const int spTiles = (p.n + BQ - 1) / BQ;
    void* args0[] = { const_cast<Params*>(&p) };
    if (pdlUse) {
      cudaLaunchAttribute attr{}; attr.id = cudaLaunchAttributeProgrammaticStreamSerialization; attr.val.programmaticStreamSerializationAllowed = 1;
      cudaLaunchConfig_t cfg{}; cfg.gridDim = dim3((unsigned)(p.heads * spTiles)); cfg.blockDim = dim3(640); cfg.dynamicSmemBytes = SEL_SMEM; cfg.stream = stream; cfg.attrs = &attr; cfg.numAttrs = 1;
      cudaError_t e = cudaLaunchKernelExC(&cfg, reinterpret_cast<const void*>(sk), args0);
      if (e != cudaSuccess) { fprintf(stderr, "flash90_spSel: %s\n", cudaGetErrorString(e)); exit(1); }
    } else {
      sk<<<dim3((unsigned)(p.heads * spTiles)), dim3(640), SEL_SMEM, stream>>>(p);
    }
  };
  auto launchSp = [&](auto btTag, auto k, int g, size_t sm, bool& ready) {
    launchSpSel(btTag);
    BalSched balSp = bal;
    balSp.kvFirst = 0;
    const size_t smSp = sm + 64;
    setSmemOnce4(k, ready, smSp);
    lp4(k, dim3((unsigned)g), dim3(640), smSp, p, balSp, st, stream, pdlUse);
  };
#endif
  if (p.gate8) {           // (gated models - 10, 12 and 14 heads: f16 V, e4m3 out through the gates)
    constexpr size_t GLUT_B = (LF_FLASH90_GATED_LUT != 0) ? 1024u : 0u;
    auto launch = [&](auto k, int g, size_t sm, bool& ready) {
      const size_t smG = (sm + GLUT_B <= 232448u) ? (sm + GLUT_B) : sm;
      setSmemOnce4(k, ready, smG);
      launchPdl4Bal(k, dim3((unsigned)g), dim3(640), smG, p, bal, st, stream, pdlUse);
    };
    auto goG = [&](auto rhTag) {
      constexpr bool RH = decltype(rhTag)::value;
      static thread_local bool r0 = false, r1 = false, r2 = false, r3 = false, r4 = false, r6 = false, r7 = false, r8 = false;
      if (useV8tPack) {     // (the packed keys and e4m3 values: OpenBind-0's kernel body, its gates read as before)
        constexpr bool F1 = LF_FL8_4X4_OPT ? true : (LAST == 16 || LAST == 48);
        constexpr int P8_M = (LAST == 32) ? 2 : 1;
#if LF_FL_SP_PASSES != 0
        if (spRun && F1 && (usePair8 || !st.on)) {   // (split-tail launches stay dense)
          static thread_local bool s6 = false, s8 = false;
          if (usePair8) launchSp(std::false_type{}, streamRows8_4x4K<LAST, RH, true, false, 2, F1, true, false, false, P8_M, true, true>, gridP8, SMEM8T_P8 + GLUT_B, s6);
          else          launchSp(std::false_type{}, streamRows8_4x4K<LAST, RH, true, false, 2, F1, true, false, false, 0, true, true>, grid, SMEM8T + GLUT_B, s8);
          return;
        }
#endif
        if (usePair8)      launch(streamRows8_4x4K<LAST, RH, true, false, 2, F1, true, false, false, P8_M, true>, gridP8, SMEM8T_P8, r6);
        else if (st.on)    launch(streamRows8_4x4K<LAST, RH, true, true, 2, F1, true, false, false, 0, true>, grid, SMEM8T, r7);
        else               launch(streamRows8_4x4K<LAST, RH, true, false, 2, F1, true, false, false, 0, true>, grid, SMEM8T, r8);
        return;
      }
      if (useApprox) { if (st.on) launch(streamRows8_4x4K<LAST, RH, true, true, 0, false, false, false, false, 0, true>, grid, SMEM, r0);
                       else       launch(streamRows8_4x4K<LAST, RH, true, false, 0, false, false, false, false, 0, true>, grid, SMEM, r1); return; }
      if (usePair8_8d) {
        constexpr int P8_M = (LAST == 32) ? 2 : 1;
        launch(streamRows8_4x4K<LAST, RH, false, false, 0, false, (LAST == 64 || LAST == 32), false, false, P8_M, true>, gridP8, SMEM8D_P8, r2);
        return;
      }
      if constexpr (LAST == 48) {
        if (!st.on && p.n >= 577) { static thread_local bool r5 = false; launch(streamRows8_4x4K<LAST, RH, false, false, 0, false, true, false, false, 0, true>, grid, SMEM, r5); return; }
      }
      if (st.on) launch(streamRows8_4x4K<LAST, RH, false, true, 0, false, false, false, false, 0, true>, grid, SMEM, r3);
      else       launch(streamRows8_4x4K<LAST, RH, false, false, 0, false, false, false, false, 0, true>, grid, SMEM, r4);
    };
    if (useRh) goG(std::true_type{}); else goG(std::false_type{});
    return;
  }
  auto go = [&](auto rhTag, auto apTag, auto spTag, auto v8tTag) {
    constexpr int V8T_M = decltype(v8tTag)::value;
    constexpr size_t SM = (V8T_M > 0) ? SMEM8T : SMEM;
    constexpr bool CAN_1F = (V8T_M > 0) && (LAST == 16 || LAST == 48);
    constexpr bool CAN_1F_QWG = LF_FL8_4X4_OPT ? (V8T_M == 2) : CAN_1F;
    if constexpr (V8T_M == 2) {
      auto goBt = [&](auto btTag) {
        constexpr bool BT = decltype(btTag)::value;
        if constexpr (!decltype(spTag)::value) {
          if (usePair8) {
            constexpr int P8_M = (LAST == 32) ? 2 : 1;
            if (gatherE8) {
              if (!fl8_1f) { fprintf(stderr, "flash90_4x4: gatherE8 requires AF3_FL8_1F!=0\n"); exit(1); }
#if LF_FL_SP_PASSES != 0
              if (spRun) {
                static thread_local bool sReady = false;
                launchSp(btTag, streamRows8_4x4K<LAST, decltype(rhTag)::value, true, false, 2, CAN_1F_QWG, true, BT, true, P8_M, false, true>, gridP8, SMEM8T_P8, sReady);
                return;
              }
#endif
              auto k = streamRows8_4x4K<LAST, decltype(rhTag)::value, true, false, 2, CAN_1F_QWG, true, BT, true, P8_M>;
              static thread_local bool ready = false;
              setSmemOnce4(k, ready, SMEM8T_P8);
              launchPdl4Bal(k, dim3((unsigned)gridP8), dim3(640), SMEM8T_P8, p, bal, st, stream, pdlUse);
              return;
            }
            if (CAN_1F_QWG && fl8_1f) {
#if LF_FL_SP_PASSES != 0
              if (spRun) {
                static thread_local bool sReady = false;
                launchSp(btTag, streamRows8_4x4K<LAST, decltype(rhTag)::value, true, false, 2, CAN_1F_QWG, true, BT, false, P8_M, false, true>, gridP8, SMEM8T_P8, sReady);
                return;
              }
#endif
              auto k = streamRows8_4x4K<LAST, decltype(rhTag)::value, true, false, 2, CAN_1F_QWG, true, BT, false, P8_M>;
              static thread_local bool ready = false;
              setSmemOnce4(k, ready, SMEM8T_P8);
              launchPdl4Bal(k, dim3((unsigned)gridP8), dim3(640), SMEM8T_P8, p, bal, st, stream, pdlUse);
            } else {
              auto k = streamRows8_4x4K<LAST, decltype(rhTag)::value, true, false, 2, false, true, BT, false, P8_M>;
              static thread_local bool ready = false;
              setSmemOnce4(k, ready, SMEM8T_P8);
              launchPdl4Bal(k, dim3((unsigned)gridP8), dim3(640), SMEM8T_P8, p, bal, st, stream, pdlUse);
            }
            return;
          }
        }
        if (gatherE8) {
          if (!fl8_1f) { fprintf(stderr, "flash90_4x4: gatherE8 requires AF3_FL8_1F!=0\n"); exit(1); }
          if (useQwg8) {
#if LF_FL_SP_PASSES != 0
            if (spRun) {
              static thread_local bool sReady = false;
              launchSp(btTag, streamRows8_4x4K<LAST, decltype(rhTag)::value, true, decltype(spTag)::value, 2, CAN_1F_QWG, true, BT, true, 0, false, true>, grid, SM, sReady);
              return;
            }
#endif
            auto k = streamRows8_4x4K<LAST, decltype(rhTag)::value, true, decltype(spTag)::value, 2, CAN_1F_QWG, true, BT, true>;
            static thread_local bool ready = false;
            setSmemOnce4(k, ready, SM);
            launchPdl4Bal(k, dim3((unsigned)grid), dim3(640), SM, p, bal, st, stream, pdlUse);
          } else {
            auto k = streamRows8_4x4K<LAST, decltype(rhTag)::value, true, decltype(spTag)::value, 2, CAN_1F, false, BT, true>;
            static thread_local bool ready = false;
            setSmemOnce4(k, ready, SM);
            launchPdl4Bal(k, dim3((unsigned)grid), dim3(640), SM, p, bal, st, stream, pdlUse);
          }
          return;
        }
        if (useQwg8) {
          if (CAN_1F_QWG && fl8_1f) {
#if LF_FL_SP_PASSES != 0
            if (spRun) {
              static thread_local bool sReady = false;
              launchSp(btTag, streamRows8_4x4K<LAST, decltype(rhTag)::value, true, decltype(spTag)::value, 2, CAN_1F_QWG, true, BT, false, 0, false, true>, grid, SM, sReady);
              return;
            }
#endif
            auto k = streamRows8_4x4K<LAST, decltype(rhTag)::value, true, decltype(spTag)::value, 2, CAN_1F_QWG, true, BT>;
            static thread_local bool ready = false;
            setSmemOnce4(k, ready, SM);
            launchPdl4Bal(k, dim3((unsigned)grid), dim3(640), SM, p, bal, st, stream, pdlUse);
          } else {
            auto k = streamRows8_4x4K<LAST, decltype(rhTag)::value, true, decltype(spTag)::value, 2, false, true, BT>;
            static thread_local bool ready = false;
            setSmemOnce4(k, ready, SM);
            launchPdl4Bal(k, dim3((unsigned)grid), dim3(640), SM, p, bal, st, stream, pdlUse);
          }
          return;
        }
        if (CAN_1F && fl8_1f) {
          auto k = streamRows8_4x4K<LAST, decltype(rhTag)::value, true, decltype(spTag)::value, 2, CAN_1F, false, BT>;
          static thread_local bool ready = false;
          setSmemOnce4(k, ready, SM);
          launchPdl4Bal(k, dim3((unsigned)grid), dim3(640), SM, p, bal, st, stream, pdlUse);
        } else {
          auto k = streamRows8_4x4K<LAST, decltype(rhTag)::value, true, decltype(spTag)::value, 2, false, false, BT>;
          static thread_local bool ready = false;
          setSmemOnce4(k, ready, SM);
          launchPdl4Bal(k, dim3((unsigned)grid), dim3(640), SM, p, bal, st, stream, pdlUse);
        }
      };
      if (p.biasT) goBt(std::true_type{});
      else         goBt(std::false_type{});
      return;
    }
    if constexpr (V8T_M == 0 && !decltype(apTag)::value) {
      static const int fl8dQwg = 1;
      static const int fl8dQwgG2 = 1;
      auto goBt0 = [&](auto btTag) {
        constexpr bool BT = decltype(btTag)::value;
        if constexpr (!decltype(spTag)::value) {
          if (usePair8_8d) {
            if constexpr (LAST == 64 || LAST == 32) {
              if (fl8dQwg > 0) {
                constexpr int P8_M = (LAST == 32) ? 2 : 1;
                auto k = streamRows8_4x4K<LAST, decltype(rhTag)::value, false, false, 0, false, true, BT, false, P8_M>;
                static thread_local bool ready = false;
                setSmemOnce4(k, ready, SMEM8D_P8);
                launchPdl4Bal(k, dim3((unsigned)gridP8), dim3(640), SMEM8D_P8, p, bal, st, stream, pdlUse);
                return;
              }
            }
            auto k = streamRows8_4x4K<LAST, decltype(rhTag)::value, false, false, 0, false, false, BT, false, 1>;
            static thread_local bool ready = false;
            setSmemOnce4(k, ready, SMEM8D_P8);
            launchPdl4Bal(k, dim3((unsigned)gridP8), dim3(640), SMEM8D_P8, p, bal, st, stream, pdlUse);
            return;
          }
          if constexpr (LAST == 48 || LAST == 16) {
            if (fl8dQwgG2 > 0 && p.n >= (LAST == 48 ? 577 : 385)) {
              auto k = streamRows8_4x4K<LAST, decltype(rhTag)::value, false, false, 0, false, true, BT, false, 0>;
              static thread_local bool ready = false;
              setSmemOnce4(k, ready, SM);
              launchPdl4Bal(k, dim3((unsigned)grid), dim3(640), SM, p, bal, st, stream, pdlUse);
              return;
            }
          }
        }
        auto k = streamRows8_4x4K<LAST, decltype(rhTag)::value, false, decltype(spTag)::value, 0, false, false, BT>;
        static thread_local bool ready = false;
        setSmemOnce4(k, ready, SM);
        launchPdl4Bal(k, dim3((unsigned)grid), dim3(640), SM, p, bal, st, stream, pdlUse);
      };
      if (p.biasT) goBt0(std::true_type{});
      else         goBt0(std::false_type{});
      return;
    }
    if (CAN_1F && fl8_1f) {
      auto k = streamRows8_4x4K<LAST, decltype(rhTag)::value, decltype(apTag)::value, decltype(spTag)::value, V8T_M, CAN_1F, false>;
      static thread_local bool ready = false;
      setSmemOnce4(k, ready, SM);
      launchPdl4Bal(k, dim3((unsigned)grid), dim3(640), SM, p, bal, st, stream, pdlUse);
    } else {
      auto k = streamRows8_4x4K<LAST, decltype(rhTag)::value, decltype(apTag)::value, decltype(spTag)::value, V8T_M, false, false>;
      static thread_local bool ready = false;
      setSmemOnce4(k, ready, SM);
      launchPdl4Bal(k, dim3((unsigned)grid), dim3(640), SM, p, bal, st, stream, pdlUse);
    }
  };
  auto goSp = [&](auto rhTag, auto apTag, auto v8tTag) {
    if (st.on) go(rhTag, apTag, std::true_type{}, v8tTag);
    else       go(rhTag, apTag, std::false_type{}, v8tTag);
  };
  if (useRh) {
    if (useV8tPack)     goSp(std::true_type{},  std::true_type{},  std::integral_constant<int, 2>{});
    else if (useV8t)    goSp(std::true_type{},  std::true_type{},  std::integral_constant<int, 1>{});
    else if (useApprox) goSp(std::true_type{},  std::true_type{},  std::integral_constant<int, 0>{});
    else                goSp(std::true_type{},  std::false_type{}, std::integral_constant<int, 0>{});
  } else {
    if (useV8tPack)     goSp(std::false_type{}, std::true_type{},  std::integral_constant<int, 2>{});
    else if (useV8t)    goSp(std::false_type{}, std::true_type{},  std::integral_constant<int, 1>{});
    else if (useApprox) goSp(std::false_type{}, std::true_type{},  std::integral_constant<int, 0>{});
    else                goSp(std::false_type{}, std::false_type{}, std::integral_constant<int, 0>{});
  }
}

// Each tail width is a unit of its own (flash90_4x4_8_l{32,48,64}_tu.cu include this file with FL8_4X4_LAST set), so the
// four instantiations compile in parallel: one unit held all of them and was the build's serial tail. Same kernels.
#define FL8_4X4_UNIT(L) \
  void run8_4x4L##L(const Params& p, int sms, bool rh, bool g, cudaStream_t s, bool pdl) { run8_4x4<L>(p, sms, rh, g, s, pdl); }
#ifdef FL8_4X4_LAST
#if FL8_4X4_LAST == 32
FL8_4X4_UNIT(32)
#elif FL8_4X4_LAST == 48
FL8_4X4_UNIT(48)
#elif FL8_4X4_LAST == 64
FL8_4X4_UNIT(64)
#else
#error "FL8_4X4_LAST is 32, 48 or 64"
#endif
#else
static_assert(BK == 64, "the l64 unit instantiates LAST = BK");
void run8_4x4L32(const Params&, int, bool, bool, cudaStream_t, bool);
void run8_4x4L48(const Params&, int, bool, bool, cudaStream_t, bool);
void run8_4x4L64(const Params&, int, bool, bool, cudaStream_t, bool);

void launchStreamRows8_4x4TU(const Params& p, int sms, int last, bool rowHeads, int mode,
                             int peakShift, cudaStream_t stream, bool usePdl) {
  const bool gatherE8 = (mode == 10);
  (void)peakShift;
  if (last <= 16)      run8_4x4<16>(p, sms, rowHeads, gatherE8, stream, usePdl);
  else if (last <= 32) run8_4x4L32(p, sms, rowHeads, gatherE8, stream, usePdl);
  else if (last <= 48) run8_4x4L48(p, sms, rowHeads, gatherE8, stream, usePdl);
  else                 run8_4x4L64(p, sms, rowHeads, gatherE8, stream, usePdl);
}
#endif

}  // namespace fl90
