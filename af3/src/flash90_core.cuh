// flash90_core.cuh - kernel bodies: flash90K flash90K_q6Fold streamRows16_D16_4x2K streamRows16_D16_4x4K. Only their own unit includes this file.
#pragma once
#include "kern_dev.cuh"
#include "trans90_dev.cuh"
#include "flash_tc5_dev.cuh"
#include "flash90_dev.cuh"
// flash90.cuh - flash90's launchers, host state, and the kernels that are not compiled apart
// flash90.cuh - the dense 32-wide grid (triangle) attention on Hopper (sm_90a): flashGrid2R's contract and arithmetic - q and the
// gate f16 out of qkvg ([row][pos][4W]: q, k, v, gate), the pair bias f16 (already times log2 e) seeding f16 scores, the speculative
// softmax in f16 pairs, P's row sums by the tensor cores, O in f32 - with the tiles by TMA and the products by wgmma.
//
// A block: one head, 64 queries, R grid rows sharing the bias tile. Warpgroup r (threads 128 r ..) is row r's softmax: Q in registers
// (the A operand of Q K^T), per 64-key tile the scores seeded from the bias tile by ldmatrix (an 8x8 matrix's thread layout is the
// accumulator's), S += Q K^T (wgmma m64n64k16, f16 accumulators, K as TMA laid it: 64-byte rows, 64B swizzle), P = 2^(S - ref) in
// f16 pairs - which ARE the A fragments of O += P V (m64n32k16, V N-major as TMA laid it, the instruction's transposed B) and of the
// row sum (m64n8k16 against ones). One more warp issues the loads through a ring of NST stages (the bias tile, R K tiles, R V tiles).

namespace fl90 {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define LF_FL90 1
#else
#define LF_FL90 0
#endif
#define FL90_DEVI __device__ __forceinline__

template <int R, int NST, class OT, int MB, int D, bool K8, bool QQ, bool Q8, bool RB, bool SPLIT_TAIL, bool GATED, bool SHORT_K, int BT, bool ROW_HEADS, int TQ_OV, int TAIL_K, bool NO_GATE, bool KEEP_KV, bool LONG_BIAS, bool MIXED, bool CL2, bool PIPE, bool PEAKS, int EXP_FMA, bool EARLY_REL, bool HACC_PV_T>
__global__ void __launch_bounds__(R * 128 + ((R == 5 || (PIPE && MIXED) || (NO_GATE && !RB && !KEEP_KV) || (PIPE && LONG_BIAS) || (PIPE && RB && QQ && ((NO_GATE && !K8) || (K8 && Q8 && !GATED)) && BT <= 4) || (PIPE && D == 16)) ? 128 : 32), MB) flash90K(const __grid_constant__ Params p) {
#if LF_FL90
  static_assert(!HACC_PV_T || (D == 32 && EXP_FMA == 24 && ((K8 && !GATED) || NO_GATE)), "flash90 HACC_PV_T requires D=32 EF24 noGate");
  static_assert(!NO_GATE || (!GATED && !K8 && D == 32));
  static_assert(!CL2 || MIXED, "flash90 CL2 requires MIXED");
  static_assert(!PIPE || (MIXED && NST == 4 && SHORT_K && TAIL_K == 16 && R == 4 && D == 32)
                      || (NO_GATE && !RB && !KEEP_KV && R == 4 && D == 32 && (NST == 3 || NST == 4))
                      || (LONG_BIAS && R == 4 && (D == 32 || D == 16) && (NST == 3 || NST == 4))
                      || (RB && QQ && ((NO_GATE && !K8) || (K8 && Q8 && !GATED)) && R == 4 && D == 32 && NST == 4 && BT <= 4)
                      || (K8 && Q8 && !GATED && !RB && !KEEP_KV && R == 4 && D == 32 && NST >= 5)
                      || (D == 16 && !K8 && !Q8 && !GATED && !RB && !KEEP_KV && R == 4),
                "flash90 PIPE requires MIXED NST=4 TAIL_K=16, STREAM_HALF, LONG_BIAS, RB 2Q, STREAM_E8, or D=16");
  using L = RBLay<R, NST, D, K8, QQ, Q8, RB, GATED, BT, TQ_OV, NO_GATE, KEEP_KV, LONG_BIAS, MIXED, (int)sizeof(OT), PIPE, TAIL_K>;
  constexpr bool fixed = L::FIXED, fixed5 = L::FIXED5, compactKV = L::COMPACT_KV, compactBias = L::COMPACT_BIAS;
  constexpr bool WRAP13 = LONG_BIAS && !K8 && BT == 13 && D == 32 && PIPE;
  constexpr bool MED4D = LONG_BIAS && !K8 && QQ && BT == 10 && D == 32 && PIPE;
  constexpr bool FIXQ = L::STREAM_HALF && QQ && NST == 4 && PIPE && (BT == 16 || BT == 22);
  constexpr bool FIX4 = RB && QQ && NST == 4 && BT == 4 && PIPE && !MIXED && !LONG_BIAS && !KEEP_KV;
  // H100A d378f349: 6-stage streamed FP8 (panel=16 for 17/18 tiles, panel=20 for 21/22 tiles) cycles 4 slots + 2 dedicated tail slots.
  constexpr int panel = (NST == 6 && K8 && Q8 && !RB && !KEEP_KV && !GATED && !MIXED) ? BT : 0;
  static_assert(!panel || (K8 && (panel == 16 || panel == 20)));
  constexpr bool all4Widths = L::STREAM_HALF || (L::STREAM_E8 && !GATED) || LONG_BIAS || (RB && QQ && NO_GATE && !K8) || (D == 16 && PEAKS);
  constexpr int tailT = fixed5 ? 4 : 8;
  constexpr int KV_B = L::KV_B, K_B = L::K_B, KV_ROW = L::KV_ROW;
  constexpr int RR = L::RR, TQ = L::TQ, STG = L::STG, QSTR = L::QSTR, QGB = L::QGB, QSLOTS = L::QSLOTS;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::O_BARS);
  uint64_t* empty = full + L::SLOTS;
  uint64_t* qFull = empty + L::SLOTS;
  uint64_t* qEmpty = qFull + QSLOTS;
  uint64_t* bBar = qEmpty + QSLOTS;
  uint64_t* bEmpty = bBar + 1;
  static_assert(!HACC_PV_T || L::ZERO_Y, "flash90 HACC_PV_T requires ZERO_Y");
  const int tid = threadIdx.x, wg = (K8 || HACC_PV_T) ? __shfl_sync(~0u, tid >> 7, 0) : (tid >> 7), lane = tid & 31, n = p.n;
  const int QT = ((n + BQ - 1) / BQ + TQ - 1) / TQ, RG = (p.rows + RR - 1) / RR;
  const int tiles = (MIXED && TAIL_K == 16) ? (BT / 2) : ((n + BK - 1) / BK);
  const int Wd = (MIXED ? 4 : p.heads) * D;
  const int queries = TAIL_K == 16 ? BT / 2 : QT;
  const bool g132 = gridDim.x == 132;
  // (gemini, GH200-confirmed by Fable: at queries == 5 on 132 SMs, 12/9 (96 paired + 36 singleton CTAs) balances
  // singleton critical path 88.8K -> 77.1K cycles (83.9% -> 92.9% SM balance) vs 13/7; -1.5 ms 8b / -4.3 ms 16b SXM)
  const int pairedB = g132 ? (queries == 5 ? 12 : queries == 7 ? 9 : 7) : (queries == 5 ? 11 : queries == 7 ? 8 : 6);
  const int singleB = g132 ? (queries == 5 ? 9 : queries == 7 ? 6 : 5) : (queries == 5 ? 6 : 4);
  const int boundary = (queries >> 1) * 4 * pairedB;
  const bool paired = MIXED && (int)blockIdx.x < boundary;
  const int queryTiles = paired ? 2 : TQ;
  const int biasPlaneBytes = compactBias ? L::BIAS_PLANE : (tiles * BIAS_B);
  if (tid == 0) {
    for (int s = 0; s < L::SLOTS; ++s) { barInit(full + s, 1); barInit(empty + s, 4 * R); }
    for (int s = 0; s < QSLOTS; ++s) { barInit(qFull + s, 1); barInit(qEmpty + s, 4 * R); }
    if constexpr (RB) { barInit(bBar, 1); if constexpr (SPLIT_TAIL) barInit(bEmpty, 4 * R); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if constexpr (CL2) barExpect(bBar, queryTiles * biasPlaneBytes);
  }
  {   // the ones operand (any layout: every element is 1, or 1/256 under #195 HACC_PV_T)
    uint32_t* o = reinterpret_cast<uint32_t*>(smem + L::O_ONES);
    const uint32_t onesW = HACC_PV_T ? 0x1C001C00u : 0x3C003C00u;
    for (int i = tid; i < 512; i += L::THREADS) o[i] = onesW;
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  __syncthreads();
  if constexpr (CL2) {
    asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  }
  PDL_WAIT();
  PDL_TRIGGER();
  // the block's k-th work item: (query tile or pair, first row, head)
  const int NC = RB ? p.heads * QT : 1, cmb0 = RB ? (int)(blockIdx.x % NC) : 0, jj0 = RB ? (int)(blockIdx.x / NC) : 0;
  const int JJ0 = RB ? ((int)gridDim.x - cmb0 + NC - 1) / NC : 1;
  // Precompute per-CTA SPLIT_TAIL bounds once with unsigned arithmetic (eliminates 23 signed in-loop divisions, -14 regs)
  int qtFix = 0, stH0 = 0, stRg0 = 0, stNIter = 0, stTailPerH = 0;
  bool stIsTail = false;
  constexpr bool ST_DEAL = RB && SPLIT_TAIL && !MIXED && !LONG_BIAS && !KEEP_KV;     // (itemAt's own order: LONG_BIAS deals first)
  if constexpr (ST_DEAL) {
    const unsigned uG = (unsigned)gridDim.x / (unsigned)QT;
    const unsigned uB = (unsigned)blockIdx.x;
    qtFix = (int)(uB % (unsigned)QT);
    const unsigned uGrp = uB / (unsigned)QT;
    if (uGrp < uG) {
      const unsigned uH = (unsigned)p.heads;
      const unsigned uQ = uG / uH, uRem = uG - uQ * uH;
      if (uRem == 0u) {
        const unsigned set = uGrp / uH;
        stH0 = (int)(uGrp - set * uH);
        const int r0 = (int)(((unsigned)RG * set) / uQ);
        const int r1 = (int)(((unsigned)RG * (set + 1u)) / uQ);
        stRg0 = r0; stNIter = r1 - r0;
      } else {
        const unsigned mF = (uH * (unsigned)RG) / uG;
        const unsigned mC = (mF + 1u <= (unsigned)RG / uQ) ? (mF + 1u) : mF;
        const unsigned tF = (uH * ((unsigned)RG - uQ * mF) + uRem - 1u) / uRem;
        const unsigned tC = (uH * ((unsigned)RG - uQ * mC) + uRem - 1u) / uRem;
        const unsigned mainPer = ((mC > tC ? mC : tC) < (mF > tF ? mF : tF)) ? mC : mF;
        const unsigned mEnd = uQ * mainPer;
        const unsigned tPerH = (unsigned)RG - mEnd;
        stTailPerH = (int)tPerH;
        if (uGrp < uQ * uH) {
          const unsigned set = uGrp / uH;
          stH0 = (int)(uGrp - set * uH);
          stRg0 = (int)(set * mainPer);
          stNIter = (int)mainPer;
        } else {
          const unsigned tTot = uH * tPerH;
          const unsigned tIdx = uGrp - uQ * uH;
          const unsigned it0 = (tTot * tIdx) / uRem;
          const unsigned it1 = (tTot * (tIdx + 1u)) / uRem;
          stNIter = (int)(it1 - it0);
          if (stNIter > 0 && tPerH > 0u) {
            stH0 = (int)(it0 / tPerH);
            stRg0 = (int)(mEnd + (it0 - (unsigned)stH0 * tPerH));
            stIsTail = true;
          }
        }
      }
    }
  }
  // Spread complete (query tile, head) sets across the card (H100A 04f2748).
  const int pairs = p.heads * QT, sets = LONG_BIAS ? (int)gridDim.x / pairs : 0;
  const int mainBlocks = sets * pairs, spare = (int)gridDim.x - mainBlocks;
  const int chunk = LONG_BIAS ? min(RG / sets, (RG * pairs + 2 * spare + (int)gridDim.x - 1) / (int)gridDim.x) : 0;
  const int left = RG - chunk * sets;
  const int j = (int)blockIdx.x - mainBlocks;
  const int lo = LONG_BIAS && spare ? j * left * pairs / spare : 0;
  const int hi = LONG_BIAS && spare ? (j + 1) * left * pairs / spare : 0;
  // Pair adjacent query tiles over two rows, then use four rows for the odd tile (H100A 0a86c84 / 782c29d).
  static_assert(!MIXED || (R == 4 && D == 32 && !QQ && RB && !SPLIT_TAIL &&
                           !GATED && Q8 == K8 && (BT == 10 || BT == 14 || BT == 18) &&
                           SHORT_K == (TAIL_K < BK) && !LONG_BIAS && !KEEP_KV));
  const int rowCount = paired ? 2 : RR;
  const int stageBytes = MIXED ? rowCount * KV_ROW : STG;
  const int tailOff = compactKV ? (NST * stageBytes) : 0;
  const int biasOffset = compactKV ? (tailOff + rowCount * L::KV_ROW_T) : (MIXED ? L::SLOTS * stageBytes : L::O_BIASR);
  const unsigned mId = (unsigned)blockIdx.x - (paired ? 0u : (unsigned)boundary);
  const unsigned mBlk = (unsigned)(paired ? pairedB : singleB);
  const unsigned mGroup = MIXED ? (mId / mBlk) : 0u;
  const int mPart0 = MIXED ? (int)(mId - mGroup * mBlk) : 0;
  auto itemAt = [&](uint32_t kk, int& qt, int& row0, int& h, int& cmb) -> bool {
    if constexpr (MIXED) {
      qt = paired ? ((int)(mGroup >> 2) * 2) : (queries - 1);
      h = (int)(mGroup & 3u);
      cmb = h;
      row0 = rowCount * ((int)kk * (int)mBlk + mPart0);
      return row0 < p.rows;
    } else if constexpr (LONG_BIAS) {
      if (j < 0) {
        if ((int)kk >= chunk) return false;
        cmb = (int)blockIdx.x % pairs;
        row0 = ((int)blockIdx.x / pairs * chunk + (int)kk) * RR;
      } else {
        const int it = lo + (int)kk;
        if (it >= hi) return false;
        cmb = it / left;
        row0 = (sets * chunk + it - cmb * left) * RR;
      }
      qt = cmb / p.heads; h = cmb % p.heads;
      return true;
    } else if constexpr (KEEP_KV) {
      qt = (int)kk;
      row0 = (int)(blockIdx.x / 4);
      h = (int)(blockIdx.x % 4);
      cmb = 0;
      return (int)kk < QT;
    } else if constexpr (RB && SPLIT_TAIL) {
      if ((int)kk >= stNIter) return false;
      qt = qtFix;
      int rg = stRg0 + (int)kk, hh = stH0;
      if (stIsTail) {
        while (rg >= RG) { rg -= stTailPerH; ++hh; }
      }
      h = hh; row0 = rg * RR; cmb = hh;
      return true;
    } else if constexpr (RB) {
      const int rg = jj0 + (int)kk * JJ0;
      qt = cmb0 % QT; h = cmb0 / QT; row0 = rg * RR; cmb = cmb0;
      return rg < RG;
    } else {
      const long long it = (long long)blockIdx.x + (long long)kk * (long long)gridDim.x;
      if (it >= p.items) return false;
      qt = (int)(it % QT); const int rest = (int)(it / QT);
      if constexpr (ROW_HEADS) {
        row0 = (rest / p.heads) * RR; h = rest % p.heads;
      } else {
        row0 = (rest % RG) * RR; h = rest / RG;
      }
      cmb = h * QT + qt;
      return true;
    }
  };
  // a persistent block: work items blockIdx.x, + gridDim.x, ... - (head, row group, query tile), the query tile fastest, so the
  // blocks in flight share their rows' K and V - and the ring runs on across them: an item's queries, gates and first tiles
  // are in shared memory before the one ahead of it is done
  if (wg == R) {                          // ---- the loads
    if constexpr (R == 5) { asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory"); }
    else if constexpr ((PIPE && MIXED) || L::STREAM_HALF || (PIPE && LONG_BIAS) || (PIPE && RB && QQ && ((NO_GATE && !K8) || (K8 && Q8 && !GATED)) && BT <= 4) || (PIPE && D == 16)) { asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory"); }
    if ((tid & 127) == 0) {
      uint32_t u = 0, k = 0, bPhase = 0;
      int curCmb = -1;
      auto issueQG = [&](uint32_t kk) {
        int qt, row0, h, cmb;
        if (!itemAt(kk, qt, row0, h, cmb)) return;
        const int q0 = qt * TQ * BQ;
        const int qs = (QSLOTS == 1) ? 0 : (int)(kk & 1);
        if (kk >= (uint32_t)QSLOTS) barWait(qEmpty + qs, ((kk / (uint32_t)QSLOTS) - 1u) & 1u);
        const uint32_t qg = su(smem) + L::O_QGS + qs * QGB;
        if constexpr (!MIXED && !K8 && !Q8 && !GATED && NO_GATE && RB && !L::STREAM_HALF && D == 32) {
          if (p.q8_16) {
            barExpect(qFull + qs, (uint32_t)(R * 2048));
#pragma unroll
            for (int r = 0; r < R; ++r) {
              const int dq = paired ? r / 2 : r / RR, dr = paired ? r % 2 : r % RR;
              tma3(qg + (uint32_t)r * 2048u, &p.mg, qFull + qs, h * D, q0 + dq * BQ, row0 + dr);
            }
            return;
          }
        }
        barExpect(qFull + qs, (GATED || (!K8 && !NO_GATE && !p.noGate)) ? R * (L::Q_B + L::G_B) : R * L::Q_B);
        if constexpr (L::STREAM_HALF) {
#pragma unroll
          for (int dq = 0; dq < TQ; ++dq) tma3(qg + dq * RR * QSTR, &p.mq8, qFull + qs, h * D, q0 + dq * BQ, row0);
        } else {
#pragma unroll
        for (int r = 0; r < R; ++r) {
          const int dq = paired ? r / 2 : r / RR, dr = paired ? r % 2 : r % RR;
          if constexpr (Q8) tma3(qg + r * QSTR, MIXED ? &p.mk8 : &p.mq8, qFull + qs, h * D, q0 + dq * BQ, row0 + dr);
          else tma3(qg + r * QSTR, MIXED ? &p.mq : &p.mg, qFull + qs, h * D, q0 + dq * BQ, row0 + dr);
          if constexpr (GATED && K8 && Q8) {
            tma3(qg + r * QSTR + L::Q_B, &p.mq8, qFull + qs, 6 * Wd + h * D, q0 + dq * BQ, row0 + dr);
          } else if constexpr (GATED) {
            tma3(qg + r * QSTR + L::Q_B, &p.mg, qFull + qs, 3 * Wd + h * D, q0 + dq * BQ, row0 + dr);
          } else if constexpr (!K8 && !NO_GATE) {
            if (!p.noGate) tma3(qg + r * QSTR + KV_B, &p.mg, qFull + qs, 3 * Wd + h * D, q0 + dq * BQ, row0 + dr);
          }
        }
        }
      };
      int qt, row0, h, cmb;
      if constexpr (RB && !SPLIT_TAIL) {   // the pair's bias, once
        if (itemAt(0, qt, row0, h, cmb)) {
          if constexpr (CL2) {
            const int rank = (int)(blockIdx.x & 1u);
            const bool pairOk = (unsigned)(mPart0 + (rank ? -1 : 1)) < mBlk;
            if (pairOk) {
              for (int tq = 0; tq < queryTiles; ++tq)
                for (int t = ((rank + tq * tiles) & 1); t < tiles; t += 2)
                  tma3Mcast(su(smem) + biasOffset + tq * biasPlaneBytes + t * BIAS_B,
                            (compactBias && t == 8) ? &p.mq8 : &p.mb, bBar, t * BK, (qt * TQ + tq) * BQ, h, 3u);
            } else {
              for (int tq = 0; tq < queryTiles; ++tq)
                for (int t = 0; t < tiles; ++t)
                  tma3(su(smem) + biasOffset + tq * biasPlaneBytes + t * BIAS_B,
                       (compactBias && t == 8) ? &p.mq8 : &p.mb, bBar, t * BK, (qt * TQ + tq) * BQ, h);
            }
          } else {
            barExpect(bBar, queryTiles * biasPlaneBytes);
            for (int tq = 0; tq < queryTiles; ++tq)
              for (int t = 0; t < tiles; ++t)
                tma3(su(smem) + biasOffset + tq * biasPlaneBytes + t * BIAS_B,
                     (compactBias && t == 8) ? &p.mq8 : &p.mb, bBar, t * BK, (qt * TQ + tq) * BQ, h);
          }
        }
      }
      issueQG(0);
      const int tIssueQ = WRAP13 ? 1 : ((tiles > 2) ? 2 : (tiles - 1));
      for (; itemAt(k, qt, row0, h, cmb); ++k) {
        const int q0 = qt * TQ * BQ;
        if constexpr (RB && SPLIT_TAIL) {
          if (cmb != curCmb) {
            if (curCmb != -1) barWait(bEmpty, (bPhase - 1u) & 1u);
            barExpect(bBar, TQ * tiles * BIAS_B);
            for (int tq = 0; tq < TQ; ++tq)
              for (int t = 0; t < tiles; ++t) tma3(su(smem) + biasOffset + (tq * tiles + t) * BIAS_B, &p.mb, bBar, t * BK, (qt * TQ + tq) * BQ, h);
            curCmb = cmb; ++bPhase;
          }
        }
        if constexpr (QSLOTS == 2) issueQG(k + 1);
        auto prodTile = [&](int t) {
          const int s = WRAP13 ? (t % 3)
                      : (FIXQ || FIX4) ? (t & 3)
                      : panel ? (t < panel ? (t & 3) : (t - panel + 4))
                      : fixed ? (t == tailT ? 4 : (t & 3)) : (int)(u % NST);
          const bool reuse = WRAP13 ? (t >= 3 || k > 0)
                           : FIX4 ? (k > 0)
                           : FIXQ ? (t >= 4 || k > 0)
                           : panel ? (k > 0 || (t >= 4 && t < panel))
                           : fixed5 ? (k > 0) : fixed ? (k > 0 || (t >= 4 && t < 8)) : (u >= NST);
          if (reuse) {
            const uint32_t ph = WRAP13 ? ((uint32_t)(t / 3) + ((t % 3 == 0) ? k : 0u) - 1u)
                              : FIX4 ? (k - 1u)
                              : FIXQ ? ((uint32_t)(t >> 2) + ((BT == 22 && (t & 3) >= 2) ? k : 0u) - 1u)
                              : panel ? ((t < panel ? ((uint32_t)(t >> 2) + k * (uint32_t)((panel >> 2) & 1)) : k) - 1u)
                              : fixed5 ? (k - 1u) : fixed ? (t == 8 ? (k - 1u) : (uint32_t)(t < 4)) : ((u / NST) - 1u);
            barWait(empty + s, ph & 1u);
          }
          if constexpr (compactKV) {
            if (t == tailT) {
              barExpect(full + 4, rowCount * L::KV_ROW_T);
#pragma unroll
              for (int r = 0; r < RR; ++r) {
                if (r >= rowCount) continue;
                const uint32_t dstV = su(smem) + (uint32_t)(tailOff + r * L::V_B_T);
                const uint32_t dstK = su(smem) + (uint32_t)(tailOff + rowCount * L::V_B_T + r * L::K_B_T);
                if constexpr (K8) {
                  tma3(dstK, &p.mq8, full + 4, 2 * Wd + h * D, tailT * BK, row0 + r);
                  tma3(dstV, &p.mg,  full + 4, 2 * Wd + h * D, tailT * BK, row0 + r);
                } else {
                  tma3(dstK, &p.mk8, full + 4, Wd + h * D,     tailT * BK, row0 + r);
                  tma3(dstV, &p.mk8, full + 4, 2 * Wd + h * D, tailT * BK, row0 + r);
                }
              }
            } else {
              const uint32_t st = su(smem) + s * (2 * KV_ROW);
              barExpect(full + s, stageBytes);
#pragma unroll
              for (int r = 0; r < RR; ++r) {
                if (r >= rowCount) continue;
                const int row = (r >= 2) ? (r - 2 + 2 * NST) : r;
                if constexpr (K8) tma3(st + row * KV_ROW, &p.mk8, full + s, 2 * Wd + h * D, t * BK, row0 + r);
                else              tma3(st + row * KV_ROW, &p.mq,  full + s, Wd + h * D,     t * BK, row0 + r);
                tma3(st + row * KV_ROW + K_B, &p.mq, full + s, 2 * Wd + h * D, t * BK, row0 + r);
              }
            }
            if constexpr (QSLOTS == 1) { if (t == tIssueQ) issueQG(k + 1); }
            return;
          }
          const uint32_t st = su(smem) + s * (fixed ? 2 * KV_ROW : stageBytes);
          barExpect(full + s, stageBytes + (KEEP_KV && !k ? KV_ROW : 0));
          if constexpr (KEEP_KV) {
            if (!k) {
              const uint32_t kv = su(smem) + NST * STG + t * KV_ROW;
              if constexpr (K8) tma3(kv, &p.mk8, full + s, 2 * Wd + h * D, t * BK, row0);
              else tma3(kv, &p.mq, full + s, Wd + h * D, t * BK, row0);
              tma3(kv + K_B, &p.mq, full + s, 2 * Wd + h * D, t * BK, row0);
            }
          }
          constexpr int KVO = RB ? 0 : TQ * BIAS_B;
          if constexpr (!RB) {
#pragma unroll
            for (int tq = 0; tq < TQ; ++tq) tma3(st + tq * BIAS_B, &p.mb, full + s, t * BK, q0 + tq * BQ, h);
          }
          if constexpr (L::STREAM_HALF || WRAP13 || MED4D) {
            asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
                         "[%0], [%1, {%3, %4, %5, %6}], [%2];\n"
                         :: "r"(st + KVO), "l"(&p.mk8), "r"(su(full + s)),
                            "r"(h * D), "r"(t * BK), "r"(1), "r"(row0) : "memory");
          } else {
#pragma unroll
          for (int r = 0; r < (KEEP_KV ? 0 : RR); ++r) {
            if (r >= rowCount) continue;
            const int row = (fixed && r >= 2) ? (r - 2 + 2 * L::SLOTS) : r;
            if constexpr (K8) tma3(st + KVO + row * KV_ROW, &p.mk8, full + s, 2 * Wd + h * D, t * BK, row0 + r);
            else tma3(st + KVO + row * KV_ROW, &p.mq, full + s, Wd + h * D, t * BK, row0 + r);
            tma3(st + KVO + row * KV_ROW + K_B, &p.mq, full + s, 2 * Wd + h * D, t * BK, row0 + r);
          }
          }
          if constexpr (QSLOTS == 1) { if (t == tIssueQ) issueQG(k + 1); }
        };
        if constexpr (fixed) {
#pragma unroll
          for (int t = 0; t < BT / 2; ++t, ++u) prodTile(t);
        } else if constexpr (WRAP13) {
#pragma unroll
          for (int t = 0; t < 13; ++t) prodTile(t);
        } else if constexpr (FIXQ || FIX4) {
#pragma unroll
          for (int t = 0; t < BT; ++t) prodTile(t);
        } else {
#pragma unroll 1
          for (int t = 0; t < tiles; ++t, ++u) prodTile(t);
        }
      }
    }
    return;
  }
  // ---- row wg's softmax: this thread rows g and g + 8 of the warp's 16 queries, columns 2 tig (+1) of each 8-key block
  if constexpr (R == 5) { asm volatile("setmaxnreg.inc.sync.aligned.u32 88;\n" ::: "memory"); }
  else if constexpr ((PIPE && MIXED) || L::STREAM_HALF || (PIPE && LONG_BIAS) || (PIPE && RB && QQ && ((NO_GATE && !K8) || (K8 && Q8 && !GATED)) && BT <= 4) || (PIPE && D == 16)) { asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory"); }
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  static_assert(L::O_ONES < (1 << 18), "flash90 O_ONES must fit 14-bit WGMMA LDO");
  // the bias tile's rows for ldmatrix: matrix m = lane >> 3 is (rows 8 (m & 1) .., key block m >> 1 of a pair)
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  // (#960) K8, D == 32 forms: this thread's four ldmatrix offsets into a bias tile do not change with the key tile. Held in
  // registers, the stage loop adds them to the tile base instead of rebuilding them from the thread id every 64 keys
  // (15 -> 5 integer instructions a stage, same addresses). Not elsewhere: on CUDA 13 some 16-bit-key forms spill with it
  // and the D == 64 K8 forms go from 96 to 99 registers.
  uint32_t bOff[4] = {0u, 0u, 0u, 0u};
  if constexpr (K8 && D == 32) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      bOff[i] = (uint32_t)(brow * 128 + ((((2 * i + bkb) ^ (brow & 7))) << 4));
      asm volatile("" : "+r"(bOff[i]));
    }
  }
  OT* Ys = reinterpret_cast<OT*>(smem + L::O_YS) + (size_t)(wg * 4 + warp) * (LONG_BIAS && !K8 ? 8 : 16) * D;
  constexpr bool BROAD_KV = MIXED || LONG_BIAS || L::STREAM_HALF || (D == 64 && ROW_HEADS);
  constexpr int bankStride = compactKV ? (2 * NST) : (2 * L::SLOTS);
  const int bankRow = (wg & 1) + (!paired && wg >= 2 ? bankStride : 0);
  const uint32_t kvOff = fixed ? __shfl_sync(~0u, (uint32_t)(bankRow * KV_ROW), 0)
                               : BROAD_KV ? __shfl_sync(~0u, (uint32_t)((paired ? wg % 2 : wg % RR) * KV_ROW), 0)
                                          : (uint32_t)((paired ? wg % 2 : wg % RR) * KV_ROW);
  const uint32_t v0Fixed = fixed ? (su(smem) + kvOff + K_B) : 0u;
  const uint32_t startBaseFixed = fixed ? ((v0Fixed >> 4) + ((su(smem + L::O_ONES) - v0Fixed) << 12)) : 0u;
  // Keep hoisted stage-0 K/V base strictly warp-uniform (UR, 0 GPRs) so R<=4 stays below C7511 reg cap and R=5 stays 0 spill.
  constexpr bool HOIST_START = !KEEP_KV && !fixed && !compactKV && R <= 4 && !panel;
  const uint32_t k0Stage = HOIST_START ? __shfl_sync(~0u, su(smem) + (uint32_t)(RB ? 0 : TQ * BIAS_B) + kvOff, 0) : 0u;
  const uint32_t v0Stage = k0Stage + K_B;
  const uint32_t kd0Lo = (HOIST_START && !K8 && (D == 32 || D == 16)) ? (uint32_t)(D == 32 ? desc64(k0Stage) : desc32(k0Stage)) : 0u;
  const uint32_t startBaseS = HOIST_START ? __shfl_sync(~0u, (v0Stage >> 4) + ((su(smem + L::O_ONES) - v0Stage) << 12), 0) : 0u;
  const uint32_t startStepS = ((uint32_t)stageBytes >> 4) - ((uint32_t)stageBytes << 12);
  auto runConsumer = [&](auto shortTag) {
  constexpr bool shortQuery = decltype(shortTag)::value;
  constexpr bool HACC_PV = (!shortQuery && HACC_PV_T);
  constexpr bool MASK_BIAS = RB && (K8 || D == 16 || fixed5 || fixed || LONG_BIAS || (QQ && NO_GATE && !K8));
  auto maskBias = [&] {
    if constexpr (MASK_BIAS) {
      constexpr int cMax = SHORT_K ? TAIL_K : BK;
      const int tailLive = n - (tiles - 1) * BK;
      if (tailLive < cMax) {
        const int nTq = SPLIT_TAIL ? TQ : queryTiles;
#pragma unroll 1
        for (int tq = 0; tq < nTq; ++tq) {
          uint8_t* bt = smem + biasOffset + tq * biasPlaneBytes + (tiles - 1) * BIAS_B;
#pragma unroll 1
          for (int idx = tid; idx < BQ * cMax; idx += R * 128) {
            const int r = idx / cMax, c = idx - r * cMax;
            if (c >= tailLive) {
              if constexpr (compactBias) {
                const int sw = ((c >> 3) ^ ((r >> 2) & 1)) << 4;
                *reinterpret_cast<uint16_t*>(bt + r * 32 + sw + (c & 7) * 2) = 0xFC00u;
              } else {
                const int sw = ((c >> 3) ^ (r & 7)) << 4;
                *reinterpret_cast<uint16_t*>(bt + r * 128 + sw + (c & 7) * 2) = 0xFC00u;
              }
            }
          }
        }
        asm volatile("barrier.cta.sync 3, %0;\n" :: "n"(R * 128) : "memory");
      }
    }
  };
  uint32_t u = 0, k = 0, bPhase = 0;
  int curCmb = -1;
  bool biasIn = false;
  for (;; ++k) {
    const int wr = paired ? wg % 2 : wg % RR, wq = paired ? wg / 2 : wg / RR;                              // this warpgroup's row and query tile of the item
    int qt, row0, h, cmb;
    if (!itemAt(k, qt, row0, h, cmb)) break;
    if constexpr (RB && SPLIT_TAIL) {
      if (cmb != curCmb) { barWait(bBar, bPhase & 1u); maskBias(); curCmb = cmb; ++bPhase; }
    } else if constexpr (RB) {
      if (!biasIn) { barWait(bBar, 0); maskBias(); biasIn = true; }
    }
    const int q0 = (qt * TQ + wq) * BQ;
    const bool live = row0 + wr < p.rows;
    // the queries (scaled: the A operand of Q K^T) and the gates, out of the item's slot
    const int qsl = (QSLOTS == 1) ? 0 : (int)(k & 1);
    barWait(qFull + qsl, (k / (uint32_t)QSLOTS) & 1u);
    const half* Qs = reinterpret_cast<const half*>(smem + L::O_QGS + qsl * QGB + wg * QSTR);
    const int ql = warp * 16 + g;
    auto q2 = [&](int r, int e) -> uint32_t {
      if (p.qPre) return *reinterpret_cast<const uint32_t*>(Qs + r * D + e);   // (QH)
      float2 f = __half22float2(*reinterpret_cast<const half2*>(Qs + r * D + e));
      if (p.qBias) { f.x += p.qBias[h * D + e]; f.y += p.qBias[h * D + e + 1]; }
      return pack2(f.x * qs, f.y * qs);
    };
    uint32_t qa[K8 ? (D / 32) : (D / 16)][4];
    if constexpr (MIXED && K8 && Q8) {
      const int rr = warp * 16 + (lane & 15);
      const int sw = (rr >> 2) & 1;
      ldsm4x(qa[0], su(Qs) + (uint32_t)(rr * 32 + 16 * ((lane >> 4) ^ sw)));
    } else if constexpr (MIXED && !K8) {
      const int rr = warp * 16 + (lane & 15);
      const int sw = (rr >> 1) & 3;
#pragma unroll
      for (int ks = 0; ks < D / 16; ++ks) {
        uint32_t v[4];
        ldsm4x(v, su(Qs) + (uint32_t)(rr * 64 + 16 * ((ks * 2 + (lane >> 4)) ^ sw)));
        if (p.qPre) { qa[ks][0] = v[0]; qa[ks][1] = v[1]; qa[ks][2] = v[2]; qa[ks][3] = v[3]; continue; }   // (QH)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 f = __half22float2(asH2(v[j]));
          const int e = ks * 16 + tig * 2 + (j >= 2 ? 8 : 0);
          if (p.qBias) { f.x += p.qBias[h * D + e]; f.y += p.qBias[h * D + e + 1]; }
          qa[ks][j] = pack2(f.x * qs, f.y * qs);
        }
      }
    } else if constexpr (K8) {            // (a register four k of one row: position 16 hh + 4 tig + j of each 32-byte chunk)
      if constexpr (Q8) {          // (the bytes as gin90 / gin256 wrote them: a register four k of one row)
        const uint8_t* Q8s = reinterpret_cast<const uint8_t*>(Qs);
#pragma unroll
        for (int ks = 0; ks < D / 32; ++ks) {
          const int e0 = ks * 32 + 4 * tig;
          qa[ks][0] = *reinterpret_cast<const uint32_t*>(Q8s + ql * D + e0);
          qa[ks][1] = *reinterpret_cast<const uint32_t*>(Q8s + (ql + 8) * D + e0);
          qa[ks][2] = *reinterpret_cast<const uint32_t*>(Q8s + ql * D + e0 + 16);
          qa[ks][3] = *reinterpret_cast<const uint32_t*>(Q8s + (ql + 8) * D + e0 + 16);
        }
      } else {
        auto q8 = [&](int r, int e0) -> uint32_t {
          const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(Qs + r * D + e0)), f1 = __half22float2(*reinterpret_cast<const half2*>(Qs + r * D + e0 + 2));
          float v[4] = {f0.x, f0.y, f1.x, f1.y};
          if (p.qBias) { for (int j = 0; j < 4; ++j) v[j] += p.qBias[h * D + e0 + j]; }
          const float s4 = qs * 0.25f;
          const __nv_fp8x2_e4m3 a(make_float2(v[0] * s4, v[1] * s4)), b(make_float2(v[2] * s4, v[3] * s4));
          return (uint32_t)(*reinterpret_cast<const uint16_t*>(&a)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(&b)) << 16);
        };
#pragma unroll
        for (int ks = 0; ks < D / 32; ++ks) {
          const int e0 = ks * 32 + 4 * tig;
          qa[ks][0] = q8(ql, e0); qa[ks][1] = q8(ql + 8, e0); qa[ks][2] = q8(ql, e0 + 16); qa[ks][3] = q8(ql + 8, e0 + 16);
        }
      }
    } else {
      if constexpr (!MIXED && !K8 && !Q8 && !GATED && NO_GATE && RB && !L::STREAM_HALF && D == 32) {
        if (p.q8_16) {
          const uint32_t q8Base = su(smem) + L::O_QGS + (uint32_t)qsl * QGB + (uint32_t)wg * 2048u;
          const int rr = warp * 16 + (lane & 15), sw = (rr >> 2) & 1;
          uint32_t q8[4];
          ldsm4x(q8, q8Base + (uint32_t)(rr * 32 + 16 * ((lane >> 4) ^ sw)));
          unpackQ8Reg(q8, qa, g, tig);
        } else {
#pragma unroll
          for (int ks = 0; ks < D / 16; ++ks) {
            const int e = ks * 16 + tig * 2;
            qa[ks][0] = q2(ql, e); qa[ks][1] = q2(ql + 8, e); qa[ks][2] = q2(ql, e + 8); qa[ks][3] = q2(ql + 8, e + 8);
          }
        }
      } else {
#pragma unroll
        for (int ks = 0; ks < D / 16; ++ks) {
          const int e = ks * 16 + tig * 2;
          qa[ks][0] = q2(ql, e); qa[ks][1] = q2(ql + 8, e); qa[ks][2] = q2(ql, e + 8); qa[ks][3] = q2(ql + 8, e + 8);
        }
      }
    }
    uint32_t ga[D / 8], gb[D / 8];
    auto loadGate = [&] {
      if constexpr (GATED && K8 && Q8) {
        const uint8_t* G8s = reinterpret_cast<const uint8_t*>(Qs) + L::Q_B;
#pragma unroll
        for (int et = 0; et < D / 8; ++et) {
          const int e = et * 8 + tig * 2;
          ga[et] = (uint32_t)(*reinterpret_cast<const uint16_t*>(G8s + ql * D + e));
          gb[et] = (uint32_t)(*reinterpret_cast<const uint16_t*>(G8s + (ql + 8) * D + e));
        }
      } else if constexpr (GATED || (!K8 && !NO_GATE)) {
        if (GATED || !p.noGate) {
          const half* Gs = reinterpret_cast<const half*>(reinterpret_cast<const uint8_t*>(Qs) + L::Q_B);
#pragma unroll
          for (int et = 0; et < D / 8; ++et) {
            const int e = et * 8 + tig * 2;
            ga[et] = *reinterpret_cast<const uint32_t*>(Gs + ql * D + e);
            gb[et] = *reinterpret_cast<const uint32_t*>(Gs + (ql + 8) * D + e);
          }
        }
      }
    };
    loadGate();
    if constexpr (QSLOTS == 1 || !MIXED || fixed5) {
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    }
    __syncwarp();   // (#767, reported by Zhen Cao: lane 0 gives the slot back for the whole warp - every lane's Q / gate reads come first)
    if (lane == 0) barArrive(qEmpty + qsl);
    float o[D / 2 < 16 ? 16 : D / 2], l[4];
    uint32_t oh[HACC_PV ? 8 : 1], lh[HACC_PV ? 2 : 1];
    if constexpr (HACC_PV) {
#pragma unroll
      for (int i = 0; i < 8; ++i) oh[i] = 0u;
      lh[0] = 0u; lh[1] = 0u;
    } else {
#pragma unroll
      for (int i = 0; i < (D / 2 < 16 ? 16 : D / 2); ++i) o[i] = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) l[i] = 0.f;
    }
    auto fenceAcc = [&]() {
      if constexpr (HACC_PV) { fenceH8(oh); fenceH2(lh); }
      else { fenceF(o); fenceF(l); }
    };
    auto scaleAccH = [&](__half2 c0h, __half2 c1h) {
#pragma unroll
      for (int et = 0; et < 4; ++et) {
        oh[2 * et]     = asU32(__hmul2(asH2(oh[2 * et]), c0h));
        oh[2 * et + 1] = asU32(__hmul2(asH2(oh[2 * et + 1]), c1h));
      }
      lh[0] = asU32(__hmul2(asH2(lh[0]), c0h));
      lh[1] = asU32(__hmul2(asH2(lh[1]), c1h));
    };
    __half2 hn0 = __float2half2_rn(-INFINITY), hn1 = hn0, th0{}, th1{};
    __half2 peaks = __float2half2_rn(-INFINITY), threshold{};
    uint32_t bFold = 0u, ovfBad = 0u;
    // Peel a short key tile off the end so the main loop also loses its mask. Keep the same
    // running max, accumulation order, and producer/consumer phase for every live key.
    static_assert(!SHORT_K || D == 16 || D == 32 || D == 64, "short keys need 16-, 32-, or 64-wide heads");
    static_assert(TAIL_K == 16 || D == 32 || D == 16, "32/48-key tails need D=16 or D=32");
    auto attend = [&](int t, auto width, auto firstTag, auto lastTag) {
      constexpr int N = decltype(width)::value;
      constexpr int FIRST_MODE = decltype(firstTag)::value; // 1 = always t==0, 0 = never t==0, -1 = runtime (t == 0)
      constexpr int LAST_MODE = decltype(lastTag)::value;   // 1 = always last, 0 = never last, -1 = runtime (t == tiles - 1)
      const int s = panel ? (t < panel ? (t & 3) : (t - panel + 4))
                  : fixed ? (t == tailT ? 4 : (t & 3)) : (int)(u % NST);
      const uint32_t fullPh = panel ? (t < panel ? ((uint32_t)(t >> 2) + k * (uint32_t)((panel >> 2) & 1)) : k)
                            : fixed5 ? k : fixed ? (t == 8 ? k : (uint32_t)(t >> 2)) : (u / NST);
      barWait(full + s, fullPh & 1u);
      const uint32_t sBytes = (uint32_t)s * (uint32_t)(fixed ? 2 * KV_ROW : stageBytes);
      const uint32_t st = su(smem) + sBytes;
      const uint32_t bt = RB ? (su(smem) + (uint32_t)(biasOffset + wq * biasPlaneBytes + t * BIAS_B))
                             : (st + (uint32_t)(wq * BIAS_B));
      uint32_t S[N / 4];
      if (!shortQuery || warp == 0) {
        if constexpr (compactBias && N == 16) {
          uint32_t r4[4];
          ldsm4x(r4, bt + brow * 32 + (((bkb ^ ((brow >> 2) & 1))) << 4));
          S[0] = r4[0]; S[1] = r4[1]; S[2] = r4[2]; S[3] = r4[3];
        } else {
#pragma unroll
          for (int nb = 0; nb < N / 8; nb += 2) {
            uint32_t r4[4];
            if constexpr (K8 && D == 32) {
              ldsm4x(r4, bt + bOff[nb >> 1]);
            } else {
              ldsm4x(r4, bt + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
            }
            S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
          }
        }
        if constexpr (!MASK_BIAS && (N < BK || LAST_MODE != 0)) {
          constexpr int firstMask = all4Widths ? (N / 8 - 2) : 0;
          if (N < BK || (!SHORT_K && (LAST_MODE == 1 ? true : (t == tiles - 1)))) { // keys past n: -inf
#pragma unroll
            for (int nb = firstMask; nb < N / 8; ++nb) {
              const int jg = t * BK + nb * 8 + tig * 2;
              if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
              if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
            }
          }
        }
      } else {
#pragma unroll
        for (int j = 0; j < N / 4; ++j) S[j] = 0u;
      }
      const uint32_t addr = (compactKV && N == 16)
          ? (su(smem) + (uint32_t)(tailOff + rowCount * L::V_B_T + wr * L::K_B_T))
          : fixed ? (su(smem) + kvOff + s * (2 * KV_ROW))
                  : (HOIST_START ? (k0Stage + sBytes) : (st + (RB ? 0 : TQ * BIAS_B) + kvOff));
      const uint32_t kS = KEEP_KV ? (su(smem) + NST * STG + t * KV_ROW)
                                  : ((BROAD_KV && !HOIST_START) ? __shfl_sync(~0u, addr, 0) : addr);
      const uint32_t vS = (compactKV && N == 16)
          ? __shfl_sync(~0u, su(smem) + (uint32_t)(tailOff + wr * L::V_B_T), 0)
          : (kS + K_B);
      fenceR(S);
      wgFence();
      if constexpr (N == 16 && !K8) {
#pragma unroll
        for (int ks = 0; ks < D / 16; ++ks)
          mmaSTail(S, qa[ks], D == 64 ? desc128(kS + ks * 32) : D == 32 ? desc64(kS + ks * 32) : desc32(kS + ks * 32));
      } else if constexpr (N == 16) {
#pragma unroll
        for (int ks = 0; ks < D / 32; ++ks) mmaS8Tail(S, qa[ks], D == 64 ? desc64(kS + ks * 32) : desc32(kS));
      } else if constexpr (N == 32 && !K8) {
#pragma unroll
        for (int ks = 0; ks < D / 16; ++ks) mmaSHalf(S, qa[ks], D == 64 ? desc128(kS + ks * 32) : D == 32 ? desc64(kS + ks * 32) : desc32(kS + ks * 32));
      } else if constexpr (N == 48 && K8) {
        mmaS8_48(S, qa[0], desc32(kS));
      } else if constexpr (N == 48) {
#pragma unroll
        for (int ks = 0; ks < D / 16; ++ks) mmaS48(S, qa[ks], D == 64 ? desc128(kS + ks * 32) : D == 32 ? desc64(kS + ks * 32) : desc32(kS + ks * 32));
      } else if constexpr (N == 32) {
        mmaS8Half(S, qa[0], desc32(kS));
      } else if constexpr (K8) {
#pragma unroll
        for (int ks = 0; ks < D / 32; ++ks) mmaS8(S, qa[ks], D == 64 ? desc64(kS + ks * 32) : desc32(kS));
      } else {
#pragma unroll
        for (int ks = 0; ks < D / 16; ++ks) mmaS(S, qa[ks], D == 64 ? desc128(kS + ks * 32) : D == 32 ? desc64(kS + ks * 32) : desc32(kS + ks * 32));
      }
      wgCommit();
      wgWait0();
      fenceR(S);
      if constexpr (shortQuery) {
        if (warp != 0) {
          if (lane == 0) barArrive(empty + s);
          return;
        }
      }
      // Speculative softmax with packed half2 running maxima (H100A 38a2f23 generalized to all D & FP8/FP16):
      // scores are half, so strict > against round-down half(mx + 8) is exact; keep maxima packed in hn0/hn1.
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < N / 8; ++nb) {
        if constexpr (EXP_FMA == 24 || EXP_FMA == 25) {
          x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1]));
        } else {
          x0 = __hmax2(x0, asH2(S[2 * nb])); x1 = __hmax2(x1, asH2(S[2 * nb + 1]));
        }
      }
      if constexpr (EXP_FMA == 24 || EXP_FMA == 25) {
        if (FIRST_MODE == 1 || (FIRST_MODE == -1 && t == 0) || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
          __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
          both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
          both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
          const __half2 kOff = __float2half2_rn(9.5f), kLow = __float2half2_rn(-1025.f);
          __half2 cOld = kLow;
          if constexpr (FIRST_MODE != 1) {
            if (FIRST_MODE == 0 || t > 0) { cOld = __hsub2(threshold, kOff); both = __hmax2_nan(both, cOld); }
          }
          const float2 nf = __half22float2(both);
          if ((nf.x != -INFINITY) && !(nf.x >= -1024.f && nf.x <= 1000.f)) ovfBad |= 0x00008000u;
          if ((nf.y != -INFINITY) && !(nf.y >= -1024.f && nf.y <= 1000.f)) ovfBad |= 0x80000000u;
          const __half2 cNew = __floats2half2_rn(ceilf(nf.x), ceilf(nf.y));
          if constexpr (FIRST_MODE != 1) {
            if (FIRST_MODE == 0 || t > 0) {
              if constexpr (HACC_PV) {
                uint32_t sc;
                asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
                    : "r"(asU32(__hsub2(__hmax2(cOld, kLow), __hmax2(cNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
                asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
                const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
                scaleAccH(__low2half2(sch), __high2half2(sch));
              } else {
                const float2 of = __half22float2(__hmax2(cOld, kLow));
                const float2 cf = __half22float2(__hmax2(cNew, kLow));
                const float c0 = exp2f(of.x - cf.x), c1 = exp2f(of.y - cf.y);
#pragma unroll
                for (int et = 0; et < D / 8; ++et) { o[4 * et] *= c0; o[4 * et + 1] *= c0; o[4 * et + 2] *= c1; o[4 * et + 3] *= c1; }
                l[0] *= c0; l[1] *= c0; l[2] *= c1; l[3] *= c1;
              }
            }
          }
          threshold = __hadd2(cNew, kOff);
          bFold = (EXP_FMA == 25) ? foldB279(asU32(__hmax2(cNew, kLow))) : foldB192s(asU32(__hmax2(cNew, kLow)));
          peaks = cNew;
        }
      } else if constexpr (PEAKS) {
        if constexpr (K8 || D == 16) {
          if (FIRST_MODE == 1 || (FIRST_MODE == -1 && t == 0) || __any_sync(~0u, __hgt2_mask(x0, __low2half2(threshold)) | __hgt2_mask(x1, __high2half2(threshold)))) {
            __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
            both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
            both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
            both = __hmax2(both, peaks);
            const float2 nf = __half22float2(both);
            if constexpr (FIRST_MODE != 1) {
              if (FIRST_MODE == 0 || t > 0) {
                const float2 of = __half22float2(peaks);
                const float c0 = exp2f(of.x - nf.x), c1 = exp2f(of.y - nf.y);
#pragma unroll
                for (int et = 0; et < D / 8; ++et) { o[4 * et] *= c0; o[4 * et + 1] *= c0; o[4 * et + 2] *= c1; o[4 * et + 3] *= c1; }
                l[0] *= c0; l[1] *= c0; l[2] *= c1; l[3] *= c1;
              }
            }
            threshold = __halves2half2(__float2half_rd(nf.x + 8.f), __float2half_rd(nf.y + 8.f));
            peaks = both;
          }
        } else {
          __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
          if (FIRST_MODE == 1 || (FIRST_MODE == -1 && t == 0) || __any_sync(~0u, __hgt2_mask(both, threshold))) {
            both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
            both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
            both = __hmax2(both, peaks);
            const float2 nf = __half22float2(both);
            if constexpr (FIRST_MODE != 1) {
              if (FIRST_MODE == 0 || t > 0) {
                const float2 of = __half22float2(peaks);
                const float c0 = exp2f(of.x - nf.x), c1 = exp2f(of.y - nf.y);
#pragma unroll
                for (int et = 0; et < D / 8; ++et) { o[4 * et] *= c0; o[4 * et + 1] *= c0; o[4 * et + 2] *= c1; o[4 * et + 3] *= c1; }
                l[0] *= c0; l[1] *= c0; l[2] *= c1; l[3] *= c1;
              }
            }
            threshold = __halves2half2(__float2half_rd(nf.x + 8.f), __float2half_rd(nf.y + 8.f));
            peaks = both;
          }
        }
      } else {
        bool fullStep = true;
        if constexpr (FIRST_MODE == 0) fullStep = __any_sync(~0u, __hgt2_mask(x0, th0) | __hgt2_mask(x1, th1));
        else if constexpr (FIRST_MODE == -1) { if (t > 0) fullStep = __any_sync(~0u, __hgt2_mask(x0, th0) | __hgt2_mask(x1, th1)); }
        if (fullStep) {
          __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
          both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
          both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
          const float t0 = __low2float(both), t1 = __high2float(both);
          float mx0 = __low2float(hn0), mx1 = __low2float(hn1);
          if (FIRST_MODE == 1 || (FIRST_MODE == -1 && t == 0)) {
            mx0 = __half2float(__float2half(t0)); mx1 = __half2float(__float2half(t1));
          } else {
            const float n0 = __half2float(__float2half(fmaxf(mx0, t0))), n1 = __half2float(__float2half(fmaxf(mx1, t1)));
            const float c0 = exp2f(mx0 - n0), c1 = exp2f(mx1 - n1);
            mx0 = n0; mx1 = n1;
#pragma unroll
            for (int et = 0; et < D / 8; ++et) { o[4 * et] *= c0; o[4 * et + 1] *= c0; o[4 * et + 2] *= c1; o[4 * et + 3] *= c1; }
            l[0] *= c0; l[1] *= c0; l[2] *= c1; l[3] *= c1;
          }
          th0 = __half2half2(__float2half_rd(mx0 + 8.f));
          th1 = __half2half2(__float2half_rd(mx1 + 8.f));
          hn0 = __float2half2_rn(mx0); hn1 = __float2half2_rn(mx1);
        }
      }
      const __half2 p0 = PEAKS ? __low2half2(peaks) : hn0, p1 = PEAKS ? __high2half2(peaks) : hn1;
      // Joined P[V | 1] WGMMA (m64n24/40/72k16 via B leading-dim offset to O_ONES, H100A 731f257/162802f).
      // Overlap 4-way SFU (ex2h2) with Tensor (mmaOL) on FP8, D=64, D=16 RB, MIXED NST=4, STREAM_HALF (112 regs), and LONG_BIAS.
      const uint32_t start = (fixed && !(compactKV && N == 16))
          ? (startBaseFixed + (uint32_t)s * ((2u * KV_ROW >> 4) - (2u * KV_ROW << 12)))
          : HOIST_START ? (startBaseS + (uint32_t)s * startStepS)
                        : ((vS >> 4) + ((su(smem + L::O_ONES) - vS) << 12));
      auto issueOL = [&](int kk) {
        if constexpr (D == 64) {
          const uint64_t vd = (1ull << 62) | (64ull << 32) | (start + (uint32_t)kk * (128u - (128u << 16)));
          mmaOL64(l, o, S + 4 * kk, vd);
        } else if constexpr (D == 32) {
          if constexpr (D == 16) {
            const uint64_t vd = (3ull << 62) | (16ull << 32) | (start + (uint32_t)kk * (32u - (32u << 16)));
            mmaOL16(l, o, S + 4 * kk, vd);
          } else {
            const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
            if constexpr (HACC_PV) mmaOLH(lh, oh, S + 4 * kk, vd);
            else mmaOL(l, o, S + 4 * kk, vd);
          }
        } else {
          const uint64_t vd = (3ull << 62) | (16ull << 32) | (start + (uint32_t)kk * (32u - (32u << 16)));
          mmaOL16(l, o, S + 4 * kk, vd);
        }
      };
      if constexpr (shortQuery) {
        if constexpr (EXP_FMA == 24 || EXP_FMA == 25) {
          const uint32_t b0 = asU32(__low2half2(asH2(bFold))), b1 = asU32(__high2half2(asH2(bFold)));
#pragma unroll
          for (int nb = 0; nb < N / 8; ++nb) {
            S[2 * nb] = (EXP_FMA == 25) ? ex2h2Fold279(S[2 * nb], b0) : ex2h2Fold192s(S[2 * nb], b0);
            S[2 * nb + 1] = (EXP_FMA == 25) ? ex2h2Fold279(S[2 * nb + 1], b1) : ex2h2Fold192s(S[2 * nb + 1], b1);
          }
        } else {
#pragma unroll
          for (int nb = 0; nb < N / 8; ++nb) {
            S[2 * nb] = ex2h2(asU32(__hsub2(asH2(S[2 * nb]), p0)));
            S[2 * nb + 1] = ex2h2(asU32(__hsub2(asH2(S[2 * nb + 1]), p1)));
          }
        }
        warpPV16<N>(o, l, S, vS, lane);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // (#771 precedent, ChatGPT/Fable/Claude: generic LDSM -> TMA overwrite)
        __syncwarp();
        if (lane == 0) barArrive(empty + s);
        return;
      }
      if constexpr (EXP_FMA == 24 || EXP_FMA == 25) {
        const uint32_t b0 = asU32(__low2half2(asH2(bFold))), b1 = asU32(__high2half2(asH2(bFold)));
        fenceAcc();
        auto doExp = [&](auto kkTag) {
          constexpr int kk = decltype(kkTag)::value;
          S[4 * kk + 0] = (EXP_FMA == 25) ? ex2h2Fold279(S[4 * kk + 0], b0) : ex2h2Fold192s(S[4 * kk + 0], b0);
          S[4 * kk + 2] = (EXP_FMA == 25) ? ex2h2Fold279(S[4 * kk + 2], b0) : ex2h2Fold192s(S[4 * kk + 2], b0);
          S[4 * kk + 1] = (EXP_FMA == 25) ? ex2h2Fold279(S[4 * kk + 1], b1) : ex2h2Fold192s(S[4 * kk + 1], b1);
          S[4 * kk + 3] = (EXP_FMA == 25) ? ex2h2Fold279(S[4 * kk + 3], b1) : ex2h2Fold192s(S[4 * kk + 3], b1);
          asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
        };
        doExp(std::integral_constant<int, 0>{});
        if constexpr (N >= 32) doExp(std::integral_constant<int, 1>{});
        if constexpr (N >= 48) doExp(std::integral_constant<int, 2>{});
        if constexpr (N >= 64) doExp(std::integral_constant<int, 3>{});
        wgFence();
        issueOL(0);
        if constexpr (N >= 32) issueOL(1);
        if constexpr (N >= 48) issueOL(2);
        if constexpr (N >= 64) issueOL(3);
      } else if constexpr (K8 || D == 64 || D == 16 || (MIXED && TAIL_K == 16 && NST == 4) || L::STREAM_HALF || (LONG_BIAS && R <= 4)) {
        fenceF(o); fenceF(l);
        auto doKk = [&](auto kkTag) {
          constexpr int kk = decltype(kkTag)::value;
          const uint32_t d0 = asU32(__hsub2(asH2(S[4 * kk + 0]), p0));
          const uint32_t d1 = asU32(__hsub2(asH2(S[4 * kk + 1]), p1));
          const uint32_t d2 = asU32(__hsub2(asH2(S[4 * kk + 2]), p0));
          const uint32_t d3 = asU32(__hsub2(asH2(S[4 * kk + 3]), p1));
          S[4 * kk + 0] = useExpFma<EXP_FMA, kk, 0>() ? ex2h2Fma(d0) : ex2h2(d0);
          S[4 * kk + 2] = useExpFma<EXP_FMA, kk, 2>() ? ex2h2Fma(d2) : ex2h2(d2);
          S[4 * kk + 1] = useExpFma<EXP_FMA, kk, 1>() ? ex2h2Fma(d1) : ex2h2(d1);
          S[4 * kk + 3] = useExpFma<EXP_FMA, kk, 3>() ? ex2h2Fma(d3) : ex2h2(d3);
          asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
          wgFence();
          issueOL(kk);
        };
        doKk(std::integral_constant<int, 0>{});
        if constexpr (N >= 32) doKk(std::integral_constant<int, 1>{});
        if constexpr (N >= 48) doKk(std::integral_constant<int, 2>{});
        if constexpr (N >= 64) doKk(std::integral_constant<int, 3>{});
      } else {
#pragma unroll
        for (int nb = 0; nb < N / 8; ++nb) {
          S[2 * nb] = ex2h2(asU32(__hsub2(asH2(S[2 * nb]), p0)));
          S[2 * nb + 1] = ex2h2(asU32(__hsub2(asH2(S[2 * nb + 1]), p1)));
        }
        fenceR(S); fenceF(o); fenceF(l);
        wgFence();
#pragma unroll
        for (int kk = 0; kk < N / 16; ++kk) issueOL(kk);
      }
      wgCommit();
      wgWait0();
      fenceR(S); fenceAcc();
      if (lane == 0) barArrive(empty + s);
    };
    if constexpr (PIPE && !shortQuery) {
      constexpr auto F_YES = std::integral_constant<int, 1>{};
      constexpr auto F_NO  = std::integral_constant<int, 0>{};
      constexpr auto F_RT  = std::integral_constant<int, -1>{};
      constexpr auto L_YES = std::integral_constant<int, 1>{};
      constexpr auto L_NO  = std::integral_constant<int, 0>{};
      constexpr int LAST_W = SHORT_K ? TAIL_K : BK;
      constexpr bool CARRY_SLOT = (NST == 3) && !panel && !fixed && !WRAP13;
      int curS = CARRY_SLOT ? (int)(u % NST) : 0;
      uint32_t curPh = CARRY_SLOT ? ((u / NST) & 1u) : 0u;
      auto loadQK = [&](int t, uint32_t uu, int sIn, uint32_t phIn, auto& S, auto width, auto lastTag) {
        constexpr int N = decltype(width)::value;
        constexpr int LAST_MODE = decltype(lastTag)::value;
        const int s = (CARRY_SLOT || WRAP13 || FIXQ || FIX4) ? sIn
                    : panel ? (t < panel ? (t & 3) : (t - panel + 4))
                    : fixed ? (t == tailT ? 4 : (t & 3)) : (int)(uu % NST);
        const uint32_t fullPh = (CARRY_SLOT || WRAP13 || FIXQ || FIX4) ? phIn
                              : panel ? (t < panel ? ((uint32_t)(t >> 2) + k * (uint32_t)((panel >> 2) & 1)) : k)
                              : fixed5 ? k : fixed ? (t == 8 ? k : (uint32_t)(t >> 2)) : (uu / NST);
        if constexpr (!RB) barWait(full + s, fullPh & 1u);
        const uint32_t sBytes = (uint32_t)s * (uint32_t)(fixed ? 2 * KV_ROW : stageBytes);
        const uint32_t bt = RB ? (su(smem) + (uint32_t)(biasOffset + wq * biasPlaneBytes + t * BIAS_B))
                               : (su(smem) + sBytes + (uint32_t)(wq * BIAS_B));
        if constexpr (compactBias && N == 16) {
          uint32_t r4[4];
          ldsm4x(r4, bt + brow * 32 + (((bkb ^ ((brow >> 2) & 1))) << 4));
          S[0] = r4[0]; S[1] = r4[1]; S[2] = r4[2]; S[3] = r4[3];
        } else {
#pragma unroll
          for (int nb = 0; nb < N / 8; nb += 2) {
            uint32_t r4[4];
            if constexpr (K8 && D == 32) {
              ldsm4x(r4, bt + bOff[nb >> 1]);
            } else {
              ldsm4x(r4, bt + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
            }
            S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
          }
        }
        // Resident bias tail tile is pre-masked once in SMEM on bBar arrival (maskBias) when MASK_BIAS is true.
        // Streamed (!RB) last tile MUST mask even when N == BK (e.g. L=1400 has 56/64 live keys).
        if constexpr (!MASK_BIAS && (N < BK || LAST_MODE != 0)) {
          constexpr int firstMask = all4Widths ? (N / 8 - 2) : 0;
          if (N < BK || (!SHORT_K && LAST_MODE == 1)) {
#pragma unroll
            for (int nb = firstMask; nb < N / 8; ++nb) {
              const int jg = t * BK + nb * 8 + tig * 2;
              if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
              if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
            }
          }
        }
        if constexpr (RB) barWait(full + s, fullPh & 1u);
        const uint32_t kS = (compactKV && N == 16)
            ? __shfl_sync(~0u, su(smem) + (uint32_t)(tailOff + rowCount * L::V_B_T + wr * L::K_B_T), 0)
            : fixed ? (su(smem) + kvOff + s * (2 * KV_ROW))
                    : HOIST_START ? (k0Stage + sBytes)
                                  : (su(smem) + sBytes + (RB ? 0u : (uint32_t)(TQ * BIAS_B)) + kvOff);
        fenceR(S);
        wgFence();
        if constexpr (HOIST_START && !K8 && (D == 32 || D == 16) && !compactKV && !fixed) {
          constexpr uint64_t KD_HI = (D == 32)
              ? (((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62))
              : (((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62));
          const uint32_t kdLo = kd0Lo + (uint32_t)s * ((uint32_t)stageBytes >> 4);
          const uint64_t kd0 = KD_HI | (uint64_t)kdLo;
          if constexpr (D == 16) {
            if constexpr (N == 16) mmaSTail(S, qa[0], kd0);
            else if constexpr (N == 32) mmaSHalf(S, qa[0], kd0);
            else if constexpr (N == 48) mmaS48(S, qa[0], kd0);
            else mmaS(S, qa[0], kd0);
          } else {
            const uint64_t kd1 = KD_HI | (uint64_t)(kdLo + 2u);
            if constexpr (N == 16) { mmaSTail(S, qa[0], kd0); mmaSTail(S, qa[1], kd1); }
            else if constexpr (N == 32) { mmaSHalf(S, qa[0], kd0); mmaSHalf(S, qa[1], kd1); }
            else if constexpr (N == 48) { mmaS48(S, qa[0], kd0); mmaS48(S, qa[1], kd1); }
            else { mmaS(S, qa[0], kd0); mmaS(S, qa[1], kd1); }
          }
        } else if constexpr (N == 16 && !K8) {
#pragma unroll
          for (int ks = 0; ks < D / 16; ++ks) mmaSTail(S, qa[ks], D == 16 ? desc32(kS + ks * 32) : desc64(kS + ks * 32));
        } else if constexpr (N == 16) {
          mmaS8Tail(S, qa[0], desc32(kS));
        } else if constexpr (N == 32 && !K8) {
#pragma unroll
          for (int ks = 0; ks < D / 16; ++ks) mmaSHalf(S, qa[ks], D == 16 ? desc32(kS + ks * 32) : desc64(kS + ks * 32));
        } else if constexpr (N == 32) {
          mmaS8Half(S, qa[0], desc32(kS));
        } else if constexpr (N == 48 && K8) {
          mmaS8_48(S, qa[0], desc32(kS));
        } else if constexpr (N == 48) {
#pragma unroll
          for (int ks = 0; ks < D / 16; ++ks) mmaS48(S, qa[ks], D == 16 ? desc32(kS + ks * 32) : desc64(kS + ks * 32));
        } else if constexpr (K8) {
          mmaS8(S, qa[0], desc32(kS));
        } else {
#pragma unroll
          for (int ks = 0; ks < D / 16; ++ks) mmaS(S, qa[ks], D == 16 ? desc32(kS + ks * 32) : desc64(kS + ks * 32));
        }
        wgCommit();
      };
      uint32_t carry[BK / 4];
      auto stepPipe = [&](int t, auto width, auto nextWidth, auto firstTag, auto nextLastTag) {
        constexpr int N = decltype(width)::value;
        constexpr int N2 = decltype(nextWidth)::value;
        constexpr int FIRST_MODE = decltype(firstTag)::value;
        uint32_t S[N / 4];
#pragma unroll
        for (int i = 0; i < N / 4; ++i) S[i] = carry[i];
        const int s = WRAP13 ? (t % 3)
                    : (FIXQ || FIX4) ? (t & 3)
                    : CARRY_SLOT ? curS
                    : panel ? (t < panel ? (t & 3) : (t - panel + 4))
                    : fixed ? (t == tailT ? 4 : (t & 3)) : (int)(u % NST);
        uint64_t* const relBar = empty + s;
        const uint32_t sBytes = (uint32_t)s * (uint32_t)(fixed ? 2 * KV_ROW : stageBytes);
        const uint32_t vS = (compactKV && N == 16)
            ? __shfl_sync(~0u, su(smem) + (uint32_t)(tailOff + wr * L::V_B_T), 0)
            : fixed ? (v0Fixed + (uint32_t)s * (2u * KV_ROW))
                    : HOIST_START ? (v0Stage + sBytes)
                                  : (su(smem) + sBytes + (RB ? 0u : (uint32_t)(TQ * BIAS_B)) + kvOff + K_B);
        __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
        for (int nb = 1; nb < N / 8; ++nb) {
          if constexpr (EXP_FMA == 24 || EXP_FMA == 25) {
            x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1]));
          } else {
            x0 = __hmax2(x0, asH2(S[2 * nb])); x1 = __hmax2(x1, asH2(S[2 * nb + 1]));
          }
        }
        if constexpr (EXP_FMA == 24 || EXP_FMA == 25) {
          if (FIRST_MODE == 1 || (FIRST_MODE == -1 && t == 0) || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
            __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
            both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
            both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
            const __half2 kOff = __float2half2_rn(9.5f), kLow = __float2half2_rn(-1025.f);
            __half2 cOld = kLow;
            if constexpr (FIRST_MODE != 1) {
              if (FIRST_MODE == 0 || t > 0) { cOld = __hsub2(threshold, kOff); both = __hmax2_nan(both, cOld); }
            }
            const float2 nf = __half22float2(both);
            if ((nf.x != -INFINITY) && !(nf.x >= -1024.f && nf.x <= 1000.f)) ovfBad |= 0x00008000u;
            if ((nf.y != -INFINITY) && !(nf.y >= -1024.f && nf.y <= 1000.f)) ovfBad |= 0x80000000u;
            const __half2 cNew = __floats2half2_rn(ceilf(nf.x), ceilf(nf.y));
            if constexpr (FIRST_MODE != 1) {
              if (FIRST_MODE == 0 || t > 0) {
                if constexpr (HACC_PV) {
                  uint32_t sc;
                  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
                      : "r"(asU32(__hsub2(__hmax2(cOld, kLow), __hmax2(cNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
                  asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
                  const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
                  scaleAccH(__low2half2(sch), __high2half2(sch));
                } else {
                  const float2 of = __half22float2(__hmax2(cOld, kLow));
                  const float2 cf = __half22float2(__hmax2(cNew, kLow));
                  const float c0 = exp2f(of.x - cf.x), c1 = exp2f(of.y - cf.y);
#pragma unroll
                  for (int et = 0; et < D / 8; ++et) { o[4 * et] *= c0; o[4 * et + 1] *= c0; o[4 * et + 2] *= c1; o[4 * et + 3] *= c1; }
                  l[0] *= c0; l[1] *= c0; l[2] *= c1; l[3] *= c1;
                }
              }
            }
            threshold = __hadd2(cNew, kOff);
            bFold = (EXP_FMA == 25) ? foldB279(asU32(__hmax2(cNew, kLow))) : foldB192s(asU32(__hmax2(cNew, kLow)));
            peaks = cNew;
          }
        } else if constexpr (PEAKS) {
          constexpr bool shift6 = (EXP_FMA == 2 || EXP_FMA == 3);
          if constexpr (K8) {
            if (FIRST_MODE == 1 || (FIRST_MODE == -1 && t == 0) || __any_sync(~0u, __hgt2_mask(x0, __low2half2(threshold)) | __hgt2_mask(x1, __high2half2(threshold)))) {
              __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
              both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
              both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
              if constexpr (shift6) both = __hsub2(both, __float2half2_rn(6.0f));
              both = __hmax2(both, peaks);
              const float2 nf = __half22float2(both);
              if constexpr (FIRST_MODE != 1) {
                if (FIRST_MODE == 0 || t > 0) {
                  const float2 of = __half22float2(peaks);
                  const float c0 = exp2f(of.x - nf.x), c1 = exp2f(of.y - nf.y);
#pragma unroll
                  for (int et = 0; et < D / 8; ++et) { o[4 * et] *= c0; o[4 * et + 1] *= c0; o[4 * et + 2] *= c1; o[4 * et + 3] *= c1; }
                  l[0] *= c0; l[1] *= c0; l[2] *= c1; l[3] *= c1;
                }
              }
              constexpr float thOff = shift6 ? 14.f : 8.f;
              threshold = __halves2half2(__float2half_rd(nf.x + thOff), __float2half_rd(nf.y + thOff));
              peaks = both;
            }
          } else {
            __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
            if (FIRST_MODE == 1 || (FIRST_MODE == -1 && t == 0) || __any_sync(~0u, __hgt2_mask(both, threshold))) {
              both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
              both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
              if constexpr (shift6) both = __hsub2(both, __float2half2_rn(6.0f));
              both = __hmax2(both, peaks);
              const float2 nf = __half22float2(both);
              if constexpr (FIRST_MODE != 1) {
                if (FIRST_MODE == 0 || t > 0) {
                  const float2 of = __half22float2(peaks);
                  const float c0 = exp2f(of.x - nf.x), c1 = exp2f(of.y - nf.y);
#pragma unroll
                  for (int et = 0; et < D / 8; ++et) { o[4 * et] *= c0; o[4 * et + 1] *= c0; o[4 * et + 2] *= c1; o[4 * et + 3] *= c1; }
                  l[0] *= c0; l[1] *= c0; l[2] *= c1; l[3] *= c1;
                }
              }
              constexpr float thOff = shift6 ? 14.f : 8.f;
              threshold = __halves2half2(__float2half_rd(nf.x + thOff), __float2half_rd(nf.y + thOff));
              peaks = both;
            }
          }
        } else {
          bool fullStep = true;
          if constexpr (FIRST_MODE == 0) fullStep = __any_sync(~0u, __hgt2_mask(x0, th0) | __hgt2_mask(x1, th1));
          else if constexpr (FIRST_MODE == -1) { if (t > 0) fullStep = __any_sync(~0u, __hgt2_mask(x0, th0) | __hgt2_mask(x1, th1)); }
          if (fullStep) {
            __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
            both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
            both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
            const float t0 = __low2float(both), t1 = __high2float(both);
            float mx0 = __low2float(hn0), mx1 = __low2float(hn1);
            if (FIRST_MODE == 1 || (FIRST_MODE == -1 && t == 0)) {
              mx0 = __half2float(__float2half(t0)); mx1 = __half2float(__float2half(t1));
            } else {
              const float n0 = __half2float(__float2half(fmaxf(mx0, t0))), n1 = __half2float(__float2half(fmaxf(mx1, t1)));
              const float c0 = exp2f(mx0 - n0), c1 = exp2f(mx1 - n1);
              mx0 = n0; mx1 = n1;
#pragma unroll
              for (int et = 0; et < D / 8; ++et) { o[4 * et] *= c0; o[4 * et + 1] *= c0; o[4 * et + 2] *= c1; o[4 * et + 3] *= c1; }
              l[0] *= c0; l[1] *= c0; l[2] *= c1; l[3] *= c1;
            }
            th0 = __half2half2(__float2half_rd(mx0 + 8.f));
            th1 = __half2half2(__float2half_rd(mx1 + 8.f));
            hn0 = __float2half2_rn(mx0); hn1 = __float2half2_rn(mx1);
          }
        }
        const __half2 p0 = PEAKS ? __low2half2(peaks) : hn0, p1 = PEAKS ? __high2half2(peaks) : hn1;
        const uint32_t start = (fixed && !(compactKV && N == 16))
            ? (startBaseFixed + (uint32_t)s * ((2u * KV_ROW >> 4) - (2u * KV_ROW << 12)))
            : HOIST_START ? (startBaseS + (uint32_t)s * startStepS)
                          : ((vS >> 4) + ((su(smem + L::O_ONES) - vS) << 12));
        fenceAcc();
        if constexpr (EXP_FMA == 24 || EXP_FMA == 25) {
          const uint32_t b0 = asU32(__low2half2(asH2(bFold))), b1 = asU32(__high2half2(asH2(bFold)));
          auto doExpP = [&](auto kkTag) {
            constexpr int kk = decltype(kkTag)::value;
            S[4 * kk + 0] = (EXP_FMA == 25) ? ex2h2Fold279(S[4 * kk + 0], b0) : ex2h2Fold192s(S[4 * kk + 0], b0);
            S[4 * kk + 2] = (EXP_FMA == 25) ? ex2h2Fold279(S[4 * kk + 2], b0) : ex2h2Fold192s(S[4 * kk + 2], b0);
            S[4 * kk + 1] = (EXP_FMA == 25) ? ex2h2Fold279(S[4 * kk + 1], b1) : ex2h2Fold192s(S[4 * kk + 1], b1);
            S[4 * kk + 3] = (EXP_FMA == 25) ? ex2h2Fold279(S[4 * kk + 3], b1) : ex2h2Fold192s(S[4 * kk + 3], b1);
            asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
          };
          auto issueOLP = [&](int kk) {
            if constexpr (D == 16) {
              const uint64_t vd = (3ull << 62) | (16ull << 32) | (start + (uint32_t)kk * (32u - (32u << 16)));
              mmaOL16(l, o, S + 4 * kk, vd);
            } else {
              const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
              if constexpr (HACC_PV) mmaOLH(lh, oh, S + 4 * kk, vd);
              else mmaOL(l, o, S + 4 * kk, vd);
            }
          };
          doExpP(std::integral_constant<int, 0>{});
          if constexpr (N >= 32) doExpP(std::integral_constant<int, 1>{});
          if constexpr (N >= 48) doExpP(std::integral_constant<int, 2>{});
          if constexpr (N >= 64) doExpP(std::integral_constant<int, 3>{});
          wgFence();
          issueOLP(0);
          if constexpr (N >= 32) issueOLP(1);
          if constexpr (N >= 48) issueOLP(2);
          if constexpr (N >= 64) issueOLP(3);
        } else {
        auto doKkPipe = [&](auto kkTag) {
          constexpr int kk = decltype(kkTag)::value;
          const uint32_t d0 = asU32(__hsub2(asH2(S[4 * kk + 0]), p0));
          const uint32_t d1 = asU32(__hsub2(asH2(S[4 * kk + 1]), p1));
          const uint32_t d2 = asU32(__hsub2(asH2(S[4 * kk + 2]), p0));
          const uint32_t d3 = asU32(__hsub2(asH2(S[4 * kk + 3]), p1));
          S[4 * kk + 0] = evalExpH2<EXP_FMA, kk, 0>(d0);
          S[4 * kk + 2] = evalExpH2<EXP_FMA, kk, 2>(d2);
          S[4 * kk + 1] = evalExpH2<EXP_FMA, kk, 1>(d1);
          S[4 * kk + 3] = evalExpH2<EXP_FMA, kk, 3>(d3);
          asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
          wgFence();
          if constexpr (D == 16) {
            const uint64_t vd = (3ull << 62) | (16ull << 32) | (start + (uint32_t)kk * (32u - (32u << 16)));
            mmaOL16(l, o, S + 4 * kk, vd);
          } else {
            const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
            if constexpr (HACC_PV) mmaOLH(lh, oh, S + 4 * kk, vd);
            else mmaOL(l, o, S + 4 * kk, vd);
          }
        };
        doKkPipe(std::integral_constant<int, 0>{});
        if constexpr (N >= 32) doKkPipe(std::integral_constant<int, 1>{});
        if constexpr (N >= 48) doKkPipe(std::integral_constant<int, 2>{});
        if constexpr (N >= 64) doKkPipe(std::integral_constant<int, 3>{});
        }
        wgCommit();
        if constexpr (N2 > 0) {
          int nxtS = 0; uint32_t nxtPh = 0u;
          if constexpr (WRAP13) {
            nxtS = (t + 1) % 3;
            nxtPh = ((uint32_t)((t + 1) / 3) + (((t + 1) % 3 == 0) ? k : 0u)) & 1u;
          } else if constexpr (FIX4) {
            nxtS = (t + 1) & 3;
            nxtPh = k & 1u;
          } else if constexpr (FIXQ) {
            nxtS = (t + 1) & 3;
            nxtPh = ((uint32_t)((t + 1) >> 2) + ((BT == 22 && nxtS >= 2) ? k : 0u)) & 1u;
          } else if constexpr (CARRY_SLOT) {
            nxtS = curS + 1; nxtPh = curPh;
            if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; }
          }
          uint32_t next[N2 / 4];
          loadQK(t + 1, u + 1, nxtS, nxtPh, next, nextWidth, nextLastTag);
          if constexpr (EARLY_REL) {
            asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
            fenceR(S); fenceAcc();
            if (lane == 0) barArrive(relBar);
            wgWait0();
            fenceR(next);
          } else {
            wgWait0();
            fenceR(S); fenceR(next);
          }
#pragma unroll
          for (int i = 0; i < N2 / 4; ++i) carry[i] = next[i];
          if constexpr (CARRY_SLOT) { curS = nxtS; curPh = nxtPh; }
        } else {
          wgWait0();
          fenceR(S);
        }
        if constexpr (!EARLY_REL || N2 == 0) {
          fenceAcc();
          if (lane == 0) barArrive(relBar);
        }
      };
      if constexpr (fixed) {
        loadQK(0, u, 0, 0u, carry, std::integral_constant<int, BK>{}, L_NO);
        wgWait0();
        fenceR(carry);
#pragma unroll
        for (int t = 0; t < BT / 2 - 2; ++t, ++u)
          stepPipe(t, std::integral_constant<int, BK>{}, std::integral_constant<int, BK>{}, F_RT, L_NO);
        stepPipe(tiles - 2, std::integral_constant<int, BK>{}, std::integral_constant<int, LAST_W>{}, F_NO, L_YES);
        ++u;
        stepPipe(tiles - 1, std::integral_constant<int, LAST_W>{}, std::integral_constant<int, 0>{}, F_NO, L_NO);
        ++u;
      } else if constexpr (WRAP13) {
        loadQK(0, 0u, 0, k & 1u, carry, std::integral_constant<int, BK>{}, L_NO);
        wgWait0();
        fenceR(carry);
        stepPipe(0, std::integral_constant<int, BK>{}, std::integral_constant<int, BK>{}, F_YES, L_NO);
#pragma unroll
        for (int t = 1; t < 11; ++t)
          stepPipe(t, std::integral_constant<int, BK>{}, std::integral_constant<int, BK>{}, F_NO, L_NO);
        stepPipe(11, std::integral_constant<int, BK>{}, std::integral_constant<int, LAST_W>{}, F_NO, L_YES);
        stepPipe(12, std::integral_constant<int, LAST_W>{}, std::integral_constant<int, 0>{}, F_NO, L_NO);
      } else if constexpr (FIX4) {
        loadQK(0, 0u, 0, k & 1u, carry, std::integral_constant<int, BK>{}, L_NO);
        wgWait0();
        fenceR(carry);
        stepPipe(0, std::integral_constant<int, BK>{}, std::integral_constant<int, BK>{}, F_YES, L_NO);
        stepPipe(1, std::integral_constant<int, BK>{}, std::integral_constant<int, BK>{}, F_NO,  L_NO);
        stepPipe(2, std::integral_constant<int, BK>{}, std::integral_constant<int, LAST_W>{}, F_NO, L_YES);
        stepPipe(3, std::integral_constant<int, LAST_W>{}, std::integral_constant<int, 0>{}, F_NO, L_NO);
      } else if constexpr (FIXQ) {
        loadQK(0, 0u, 0, 0u, carry, std::integral_constant<int, BK>{}, L_NO);
        wgWait0();
        fenceR(carry);
        stepPipe(0, std::integral_constant<int, BK>{}, std::integral_constant<int, BK>{}, F_YES, L_NO);
#pragma unroll
        for (int t = 1; t < BT - 2; ++t)
          stepPipe(t, std::integral_constant<int, BK>{}, std::integral_constant<int, BK>{}, F_NO, L_NO);
        stepPipe(BT - 2, std::integral_constant<int, BK>{}, std::integral_constant<int, LAST_W>{}, F_NO, L_YES);
        stepPipe(BT - 1, std::integral_constant<int, LAST_W>{}, std::integral_constant<int, 0>{}, F_NO, L_NO);
      } else if constexpr (L::STREAM_HALF || D == 16) {
        loadQK(0, u, curS, curPh, carry, std::integral_constant<int, BK>{}, L_NO);
        wgWait0();
        fenceR(carry);
        stepPipe(0, std::integral_constant<int, BK>{}, std::integral_constant<int, BK>{}, F_YES, L_NO);
        ++u;
#pragma unroll 1
        for (int t = 1; t < tiles - 2; ++t, ++u)
          stepPipe(t, std::integral_constant<int, BK>{}, std::integral_constant<int, BK>{}, F_NO, L_NO);
        stepPipe(tiles - 2, std::integral_constant<int, BK>{}, std::integral_constant<int, LAST_W>{}, F_NO, L_YES);
        ++u;
        stepPipe(tiles - 1, std::integral_constant<int, LAST_W>{}, std::integral_constant<int, 0>{}, F_NO, L_NO);
        ++u;
      } else {
        loadQK(0, u, curS, curPh, carry, std::integral_constant<int, BK>{}, L_NO);
        wgWait0();
        fenceR(carry);
#pragma unroll 1
        for (int t = 0; t < tiles - 2; ++t, ++u)
          stepPipe(t, std::integral_constant<int, BK>{}, std::integral_constant<int, BK>{}, F_RT, L_NO);
        stepPipe(tiles - 2, std::integral_constant<int, BK>{}, std::integral_constant<int, LAST_W>{}, F_NO, L_YES);
        ++u;
        stepPipe(tiles - 1, std::integral_constant<int, LAST_W>{}, std::integral_constant<int, 0>{}, F_NO, L_NO);
        ++u;
      }
    } else if constexpr (SHORT_K || all4Widths) {
      constexpr auto F_NO  = std::integral_constant<int, 0>{};
      constexpr auto F_RT  = std::integral_constant<int, -1>{};
      constexpr auto L_YES = std::integral_constant<int, 1>{};
      constexpr auto L_NO  = std::integral_constant<int, 0>{};
      constexpr int LAST_W = SHORT_K ? TAIL_K : BK;
      if constexpr (panel) {
#pragma unroll 4
        for (int t = 0; t < panel; ++t, ++u) attend(t, std::integral_constant<int, BK>{}, F_RT, L_NO);
        if (tiles > panel + 1) {
          attend(panel, std::integral_constant<int, BK>{}, F_NO, L_NO);
          ++u;
        }
        attend(tiles - 1, std::integral_constant<int, LAST_W>{}, F_NO, L_YES);
        ++u;
      } else if constexpr (fixed && !shortQuery) {
#pragma unroll
        for (int t = 0; t < BT / 2 - 1; ++t, ++u) attend(t, std::integral_constant<int, BK>{}, F_RT, L_NO);
        attend(tiles - 1, std::integral_constant<int, LAST_W>{}, F_NO, L_YES);
        ++u;
      } else {
        for (int t = 0; t < tiles - 1; ++t, ++u) attend(t, std::integral_constant<int, BK>{}, F_RT, L_NO);
        attend(tiles - 1, std::integral_constant<int, LAST_W>{}, F_NO, L_YES);
        ++u;
      }
    } else {
      constexpr auto F_RT = std::integral_constant<int, -1>{};
      constexpr auto L_RT = std::integral_constant<int, -1>{};
      for (int t = 0; t < tiles; ++t, ++u) attend(t, std::integral_constant<int, BK>{}, F_RT, L_RT);
    }
    if constexpr (RB && SPLIT_TAIL) {
      bool last;                         // (the head ends with this item: the producer waits for bEmpty before the next head's bias)
      if constexpr (ST_DEAL) { last = stIsTail && ((int)k + 1 >= stNIter || row0 + RR >= p.rows); }
      else { int nqt, nrow0, nh, ncmb; last = !itemAt(k + 1, nqt, nrow0, nh, ncmb) || ncmb != curCmb; }
      if (last) {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp();
        if (lane == 0) barArrive(bEmpty);
      }
    }
    if constexpr (shortQuery) { if (warp != 0) continue; }
    if constexpr (EXP_FMA == 24 || EXP_FMA == 25) {
      const int i0 = q0 + warp * 16 + g, i1 = i0 + 8;
      if (live && ((i0 < n && (ovfBad & 0x00008000u)) || (i1 < n && (ovfBad & 0x80000000u))))
        atomicExch(p.pvOvf, 1u);
    }
    // o / l under the gate, stored as whole 16-byte pieces (direct 4-shuffle register-to-global for 2B OT, D=32/64)
    if constexpr (HACC_PV) {
      const float inv0 = p.outSc / __low2float(asH2(lh[0]));
      const float inv1 = p.outSc / __low2float(asH2(lh[1]));
      uint32_t hBad = 0u;
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float inv = side ? inv1 : inv0;
        const int i = q0 + warp * 16 + side * 8 + g;
        uint32_t r[4];
        uint32_t m = expCarry2(lh[side]);
#pragma unroll
        for (int e4 = 0; e4 < 4; ++e4) {
          const uint32_t hw = oh[2 * e4 + side];
          m |= expCarry2(hw);
          const float2 fv = __half22float2(asH2(hw));
          const half2 h2 = __floats2half2_rn(fv.x * inv - p.vsub, fv.y * inv - p.vsub);
          r[e4] = *reinterpret_cast<const uint32_t*>(&h2);
        }
        if (live && i < n && ((m & 0x80008000u) || !isfinite(inv))) hBad = 1u;
        if constexpr (std::is_same_v<OT, half> && D == 32 && !K8 && !GATED) {
          if (p.out8) {
            if (live && i < n && ((expCarry2(r[0]) | expCarry2(r[1]) | expCarry2(r[2]) | expCarry2(r[3])) & 0x80008000u)) hBad = 1u;
            uint16_t b[4];
#pragma unroll
            for (int e4 = 0; e4 < 4; ++e4) asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(b[e4]) : "r"(r[e4]));
            const uint32_t A = (uint32_t)b[0] | ((uint32_t)b[1] << 16);
            const uint32_t B = (uint32_t)b[2] | ((uint32_t)b[3] << 16);
            const uint32_t K = (tig & 1) ? B : A;
            const uint32_t S = __shfl_xor_sync(0xffffffffu, (tig & 1) ? A : B, 1);
            if (live && i < n) {
              const uint2 out8 = (tig & 1) ? make_uint2(S, K) : make_uint2(K, S);
              const int off8 = ((tig & 1) * 2 + (tig >> 1)) * 8;
              *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)(row0 + wr) * p.outRowStride
                                        + (size_t)i * p.outPosStride + h * D + off8) = out8;
            }
            continue;
          }
        }
        const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
        const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[2] : r[3], 1);
        const uint32_t p0 = (tig & 1) ? s01 : r[0], p1 = (tig & 1) ? r[1] : s01;
        const uint32_t q0v = (tig & 1) ? s23 : r[2], q1v = (tig & 1) ? r[3] : s23;
        const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0v, 2);
        const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1v, 2);
        if (live && i < n) {
          const uint4 out4 = (tig & 2) ? make_uint4(u0, u1, q0v, q1v) : make_uint4(p0, p1, u0, u1);
          *reinterpret_cast<uint4*>(reinterpret_cast<OT*>(p.out) + (size_t)(row0 + wr) * p.outRowStride
                                    + (size_t)i * p.outPosStride + h * D + tig * 8) = out4;
        }
      }
      if (hBad) atomicExch(p.pvOvf, 1u);
      continue;
    }
    const float inv0 = (HACC_PV_T ? 256.f : (std::is_same_v<OT, uint8_t> ? p.outSc : 1.f)) / l[0];
    const float inv1 = (HACC_PV_T ? 256.f : (std::is_same_v<OT, uint8_t> ? p.outSc : 1.f)) / l[2];
    if constexpr (L::ZERO_Y) {
      auto cv = [](float x, float y) -> uint32_t {
        if constexpr (std::is_same_v<OT, half>) {
          const half2 h = __floats2half2_rn(x, y);
          return *reinterpret_cast<const uint32_t*>(&h);
        } else {
          const __nv_bfloat162 b = __floats2bfloat162_rn(x, y);
          return *reinterpret_cast<const uint32_t*>(&b);
        }
      };
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float inv = side ? inv1 : inv0;
        const int i = q0 + warp * 16 + side * 8 + g;
        if constexpr (D == 16) {
          uint32_t r[2];
#pragma unroll
          for (int et = 0; et < 2; ++et) {
            const int pos = 4 * et + 2 * side;
            auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
            if (!GATED && p.noGate) {
              r[et] = cv(o[pos] * inv, o[pos + 1] * inv);
            } else {
              const float2 gv = __half22float2(asH2(side ? gb[et] : ga[et]));
              r[et] = cv(o[pos] * inv * sg(gv.x), o[pos + 1] * inv * sg(gv.y));
            }
          }
          const uint32_t ex = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
          if (live && i < n) {
            const uint2 out2 = (tig & 1) ? make_uint2(ex, r[1]) : make_uint2(r[0], ex);
            *reinterpret_cast<uint2*>(reinterpret_cast<OT*>(p.out) + (size_t)(row0 + wr) * p.outRowStride
                                      + (size_t)i * p.outPosStride + h * D + 4 * (tig >> 1) + 8 * (tig & 1)) = out2;
          }
        } else {
#pragma unroll
        for (int blk = 0; blk < D / 32; ++blk) {
          uint32_t r[4];
#pragma unroll
          for (int e4 = 0; e4 < 4; ++e4) {
            const int et = blk * 4 + e4;
            const int pos = 4 * et + 2 * side;
            if constexpr ((K8 && !GATED) || NO_GATE) {
              if constexpr (HACC_PV_T) r[e4] = cv(o[pos] * inv - p.vsub, o[pos + 1] * inv - p.vsub);
              else                     r[e4] = cv(o[pos] * inv, o[pos + 1] * inv);
            } else if constexpr (GATED && K8 && Q8) {
              auto e4toF2 = [](uint32_t u16) -> float2 {
                uint32_t h2;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"((uint16_t)u16));
                return __half22float2(asH2(h2));
              };
              auto sg16 = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.03125f * v)); return fmaf(0.5f, th, 0.5f); };
              const float2 gv = e4toF2(side ? gb[et] : ga[et]);
              r[e4] = cv(o[pos] * inv * sg16(gv.x), o[pos + 1] * inv * sg16(gv.y));
            } else {
              auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
              if (!GATED && p.noGate) {
                r[e4] = cv(o[pos] * inv, o[pos + 1] * inv);
              } else {
                const float2 gv = __half22float2(asH2(side ? gb[et] : ga[et]));
                r[e4] = cv(o[pos] * inv * sg(gv.x), o[pos + 1] * inv * sg(gv.y));
              }
            }
          }
          if constexpr (std::is_same_v<OT, half> && D == 32 && !GATED &&
              (!K8 || (RB && QQ && NST == 4 && BT == 4 && PIPE && !MIXED && !LONG_BIAS && !KEEP_KV))) {
            if (p.out8) {
              if (live && i < n && ((expCarry2(r[0]) | expCarry2(r[1]) | expCarry2(r[2]) | expCarry2(r[3])) & 0x80008000u)) atomicExch(p.pvOvf, 1u);
              uint16_t b[4];
#pragma unroll
              for (int e4 = 0; e4 < 4; ++e4) asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(b[e4]) : "r"(r[e4]));
              const uint32_t A = (uint32_t)b[0] | ((uint32_t)b[1] << 16);
              const uint32_t B = (uint32_t)b[2] | ((uint32_t)b[3] << 16);
              const uint32_t K = (tig & 1) ? B : A;
              const uint32_t S = __shfl_xor_sync(0xffffffffu, (tig & 1) ? A : B, 1);
              if (live && i < n) {
                const uint2 out8 = (tig & 1) ? make_uint2(S, K) : make_uint2(K, S);
                const int off8 = ((tig & 1) * 2 + (tig >> 1)) * 8;
                *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)(row0 + wr) * p.outRowStride
                                          + (size_t)i * p.outPosStride + h * D + off8) = out8;
              }
              continue;
            }
          }
          const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
          const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[2] : r[3], 1);
          const uint32_t p0 = (tig & 1) ? s01 : r[0], p1 = (tig & 1) ? r[1] : s01;
          const uint32_t q0v = (tig & 1) ? s23 : r[2], q1v = (tig & 1) ? r[3] : s23;
          const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0v, 2);
          const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1v, 2);
          if (live && i < n) {
            const uint4 out4 = (tig & 2) ? make_uint4(u0, u1, q0v, q1v) : make_uint4(p0, p1, u0, u1);
            *reinterpret_cast<uint4*>(reinterpret_cast<OT*>(p.out) + (size_t)(row0 + wr) * p.outRowStride
                                      + (size_t)i * p.outPosStride + h * D + blk * 32 + tig * 8) = out4;
          }
        }
        }
      }
      continue;
    }
    if constexpr (LONG_BIAS && !K8) {
      // Stage eight rows per warp at a time. The saved 8 KiB holds
      // the thirteenth bias tile while all three K/V stages stay live.
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float inv = side ? inv1 : inv0;
#pragma unroll
        for (int et = 0; et < 4; ++et) {
          const int pos = 4 * et + 2 * side;
          *reinterpret_cast<half2*>(Ys + g * D + et * 8 + tig * 2) = __floats2half2_rn(o[pos] * inv, o[pos + 1] * inv);
        }
        __syncwarp();
        const int i = q0 + warp * 16 + side * 8 + g;
        if (live && i < n)
          *reinterpret_cast<uint4*>(reinterpret_cast<OT*>(p.out) + (size_t)(row0 + wr) * p.outRowStride + (size_t)i * p.outPosStride + h * D + tig * 8) =
              *reinterpret_cast<const uint4*>(Ys + g * D + tig * 8);
        __syncwarp();
      }
      continue;
    }
#pragma unroll
    for (int et = 0; et < D / 8; ++et) {
      const int e = et * 8 + tig * 2;
      auto cv = [](float x, float y) {
        if constexpr (std::is_same_v<OT, uint8_t>) {
          uint16_t r;
          asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(y), "f"(x));
          return r;
        } else if constexpr (std::is_same_v<OT, half>) return __floats2half2_rn(x, y);
        else return __floats2bfloat162_rn(x, y);
      };
      using OT2 = decltype(cv(0.f, 0.f));
      if constexpr ((K8 && !GATED) || NO_GATE) {
        *reinterpret_cast<OT2*>(Ys + g * D + e) = cv(o[4 * et] * inv0, o[4 * et + 1] * inv0);
        *reinterpret_cast<OT2*>(Ys + (g + 8) * D + e) = cv(o[4 * et + 2] * inv1, o[4 * et + 3] * inv1);
      } else if constexpr (GATED && K8 && Q8) {
        auto e4toF2 = [](uint32_t u16) -> float2 {
          uint32_t h2;
          asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"((uint16_t)u16));
          return __half22float2(asH2(h2));
        };
        auto sg16 = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.03125f * v)); return fmaf(0.5f, th, 0.5f); };
        const float2 a = e4toF2(ga[et]), b = e4toF2(gb[et]);
        *reinterpret_cast<OT2*>(Ys + g * D + e) = cv(o[4 * et] * inv0 * sg16(a.x), o[4 * et + 1] * inv0 * sg16(a.y));
        *reinterpret_cast<OT2*>(Ys + (g + 8) * D + e) = cv(o[4 * et + 2] * inv1 * sg16(b.x), o[4 * et + 3] * inv1 * sg16(b.y));
      } else {
        // (the gate's sigmoid one special-function operation, (1 + tanh(g / 2)) / 2, where 1 / (1 + e^-g) is two: the softmax's
        // exponentials have that unit to themselves otherwise, and a 64-key tile's worth of them is what a block's gates cost)
        auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
        if (!GATED && p.noGate) {
          *reinterpret_cast<OT2*>(Ys + g * D + e) = cv(o[4 * et] * inv0, o[4 * et + 1] * inv0);
          *reinterpret_cast<OT2*>(Ys + (g + 8) * D + e) = cv(o[4 * et + 2] * inv1, o[4 * et + 3] * inv1);
        } else {
          const float2 a = __half22float2(asH2(ga[et])), b = __half22float2(asH2(gb[et]));
          *reinterpret_cast<OT2*>(Ys + g * D + e) = cv(o[4 * et] * inv0 * sg(a.x), o[4 * et + 1] * inv0 * sg(a.y));
          *reinterpret_cast<OT2*>(Ys + (g + 8) * D + e) = cv(o[4 * et + 2] * inv1 * sg(b.x), o[4 * et + 3] * inv1 * sg(b.y));
        }
      }
    }
    __syncwarp();
    constexpr int ELEMS16 = 16 / (int)sizeof(OT);
    constexpr int PIECES = D / ELEMS16;
    constexpr int ITERS = (16 * PIECES) / 32;
#pragma unroll
    for (int kk = 0; kk < ITERS; ++kk) {        // (a row is PIECES pieces of 16 bytes)
      const int uu = kk * 32 + lane, r = uu / PIECES, c = (uu % PIECES) * ELEMS16, i = q0 + warp * 16 + r;
      if (live && i < n)
        *reinterpret_cast<uint4*>(reinterpret_cast<OT*>(p.out) + (size_t)(row0 + wr) * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
            *reinterpret_cast<const uint4*>(Ys + r * D + c);
    }
    __syncwarp();
  }
  };
  if constexpr (MIXED && RB && SHORT_K && TAIL_K == 16) {
    if (!paired) runConsumer(std::true_type{});
    else runConsumer(std::false_type{});
  } else {
    runConsumer(std::false_type{});
  }
#endif
}

template <int Q6_MODE, int NST>
__global__ void __launch_bounds__(640, 1) flash90K_q6Fold(const __grid_constant__ Params p) {
#if LF_FL90 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using L = LayQ6Fold<NST>;
  constexpr int R = L::R, D = L::D, TILES = L::TILES;
  constexpr int KV_B = L::KV_B, KV_ROW = L::KV_ROW, STAGE_BYTES = L::STAGE_BYTES;
  constexpr int BIAS_B = L::BIAS_B, BIAS6_B = L::BIAS6_B;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full    = reinterpret_cast<uint64_t*>(smem + L::O_BARS);
  uint64_t* empty   = full + NST;
  uint64_t* qFull   = empty + NST;
  uint64_t* qEmpty  = qFull + 1;
  uint64_t* bBar    = qEmpty + 1;
  uint64_t* q6Full  = bBar + 1;
  uint64_t* q6Empty = q6Full + 1;
  uint64_t* q6SlotE = q6Empty + 1; // NST slots
  uint64_t* bBar0   = q6SlotE + NST; // (#959) t=0 bias barrier (21 barriers = 168 B <= 256 B)

  auto adv1 = [](int& s, uint32_t& ph) __attribute__((always_inline)) {
    ++s; if (s == NST) { s = 0; ph ^= 1u; }
  };
  auto adv7 = [](int& s, uint32_t& ph) __attribute__((always_inline)) {
    s += 7;
    if constexpr (NST == 4) { ph ^= (uint32_t)((s >> 2) & 1); s &= 3; }
    else { if (s >= 10) { s -= 10; } else { s -= 5; ph ^= 1u; } }
  };

  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3, n = p.n;
  const int Wd = 4 * D;
  const int P = (p.rows + 1) >> 1;

  auto decodeBid = [](int b, int& pg, int& hd, int& p0, int& nb) {
    if constexpr (Q6_MODE == 1) {
      // 10/10/13 CTAs per head across 4 heads = 40 + 40 + 52 = 132 CTAs
      if (b < 40)      { pg = 0; hd = b / 10; p0 = b % 10; nb = 10; }
      else if (b < 80) { pg = 1; hd = (b - 40) / 10; p0 = (b - 40) % 10; nb = 10; }
      else             { pg = 2; hd = (b - 80) / 13; p0 = (b - 80) % 13; nb = 13; }
    } else {
      // 11/11/11 CTAs per head across 4 heads = 132 CTAs
      const int grp = b / 11;
      pg = grp >> 2; hd = grp & 3; p0 = b % 11; nb = 11;
    }
  };
  int pairGroup, h, part0, nBlk;
  decodeBid((int)blockIdx.x, pairGroup, h, part0, nBlk);
  const int qt = pairGroup * 2;
  const bool ctaHasQ6 = (Q6_MODE == 2) || (pairGroup == 2);

  auto rowOf = [&](int kk) -> int {
    const int lin = kk * nBlk + part0;
    return (lin < P) ? (2 * lin) : -1;
  };
  auto doQ6At = [&](int kk) -> bool {
    if (!ctaHasQ6) return false;
    const int lin = kk * nBlk + part0;
    if (lin >= P) return false;
    return (Q6_MODE == 2) ? ((lin % 3) == pairGroup) : true;
  };

  if (tid == 0) {
    for (int s = 0; s < NST; ++s) {
      barInit(full + s, 1);
      barInit(empty + s, 4 * R);
      barInit(q6SlotE + s, 2);
    }
    barInit(qFull, 1); barInit(qEmpty, 4 * R); barInit(bBar, 1); barInit(bBar0, 1);
    barInit(q6Full, 1); barInit(q6Empty, 2);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(bBar0, 2 * BIAS_B);
    barExpect(bBar, 12 * BIAS_B + (ctaHasQ6 ? TILES * BIAS6_B : 0));
  }
  {
    uint32_t* o = reinterpret_cast<uint32_t*>(smem + L::O_ONES);
    for (int i = tid; i < 512; i += L::THREADS) o[i] = 0x1C001C00u;
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  PDL_WAIT();
  PDL_TRIGGER();

  const float qs = p.scale * LOG2E;

  if (wg == R) {
    if (wiw == 0) {
      if (lane == 0) {
        // CL2 multicast bias if cluster mate shares exact (pairGroup, h)
        int mp, mh, mp0, mnb;
        decodeBid((int)(blockIdx.x ^ 1u), mp, mh, mp0, mnb);
        const bool pairOk = (mp == pairGroup && mh == h);
        const int rank = (int)(blockIdx.x & 1u);
        // (#959) Issue t=0 bias (16 KiB) + Q(0) + KV(0,0) FIRST so consumers start k=0,t=0 while t=1..6 bias loads on bBar
        if (pairOk) {
          tma3Mcast(su(smem) + L::O_BIAS + (rank * TILES) * BIAS_B, &p.mb, bBar0, 0, (qt + rank) * BQ, h, 3u);
        } else {
          tma3(su(smem) + L::O_BIAS,                  &p.mb, bBar0, 0, qt * BQ,       h);
          tma3(su(smem) + L::O_BIAS + TILES * BIAS_B, &p.mb, bBar0, 0, (qt + 1) * BQ, h);
        }
        auto issueQ = [&](int kk) {
          const int r0 = rowOf(kk);
          if (r0 < 0) return;
          if (kk > 0) barWait(qEmpty, (kk - 1) & 1);
          const uint32_t qRowB = p.q8_16 ? 2048u : (uint32_t)KV_B;
          barExpect(qFull, R * qRowB);
          if (p.k8t) {
            tma4(su(smem) + L::O_Q,             &p.mv8t, qFull, h * D, qt * BQ,       0, r0);
            tma4(su(smem) + L::O_Q + 2 * qRowB, &p.mv8t, qFull, h * D, (qt + 1) * BQ, 0, r0);
          } else {
#pragma unroll
            for (int r = 0; r < R; ++r)
              tma3(su(smem) + L::O_Q + r * qRowB, p.q8_16 ? &p.mg : &p.mq, qFull, h * D, (qt + (r >> 1)) * BQ, r0 + (r & 1));
          }
        };
        issueQ(0);
        auto issueBiasRest = [&]() {
          if (pairOk) {
            for (int tq = 0; tq < 2; ++tq)
              for (int t = 1 + ((rank + tq) & 1); t < TILES; t += 2)
                tma3Mcast(su(smem) + L::O_BIAS + (tq * TILES + t) * BIAS_B, &p.mb, bBar, t * BK, (qt + tq) * BQ, h, 3u);
            if (ctaHasQ6) {
              for (int t = rank; t < TILES; t += 2)
                tma3Mcast(su(smem) + L::O_B6 + t * BIAS6_B, &p.mq8, bBar, t * BK, 384, h, 3u);
            }
          } else {
            for (int tq = 0; tq < 2; ++tq)
              for (int t = 1; t < TILES; ++t)
                tma3(su(smem) + L::O_BIAS + (tq * TILES + t) * BIAS_B, &p.mb, bBar, t * BK, (qt + tq) * BQ, h);
            if (ctaHasQ6) {
              for (int t = 0; t < TILES; ++t)
                tma3(su(smem) + L::O_B6 + t * BIAS6_B, &p.mq8, bBar, t * BK, 384, h);
            }
          }
        };
        int pS = 0; uint32_t pPh = 0u, u6 = 0, q6SlotPh = 0u, q6SlotPend = 0u;
        bool wrapped = false, biasRestSent = false;
        for (int k = 0; ; ++k) {
          const int row0 = rowOf(k);
          if (row0 < 0) break;
          const bool need6 = doQ6At(k);
          if (need6) {
            if (u6 > 0) barWait(q6Empty, (u6 - 1) & 1);
            const uint32_t q6B = p.q8_16 ? 512u : 1024u;
            barExpect(q6Full, 2u * q6B);
            tma3(su(smem) + L::O_Q6,       &p.mk8, q6Full, h * D, 384, row0);
            tma3(su(smem) + L::O_Q6 + q6B, &p.mk8, q6Full, h * D, 384, row0 + 1);
          }
#pragma unroll 1
          for (int t = 0; t < TILES; ++t) {
            const int s = pS;
            if (wrapped) barWait(empty + s, pPh ^ 1u);
            if ((q6SlotPend >> s) & 1u) {
              barWait(q6SlotE + s, (q6SlotPh >> s) & 1u);
              q6SlotPh ^= (1u << s);
              q6SlotPend &= ~(1u << s);
            }
            const uint32_t st = su(smem) + (uint32_t)s * STAGE_BYTES;
            barExpect(full + s, STAGE_BYTES);
            if (p.k8t) {
              tma4(st, &p.mk8t, full + s, h * D, t * BK, 1, row0);
            } else {
#pragma unroll
              for (int r = 0; r < 2; ++r) {
                tma3(st + r * KV_ROW,        &p.mq, full + s, Wd + h * D,     t * BK, row0 + r);
                tma3(st + r * KV_ROW + KV_B, &p.mq, full + s, 2 * Wd + h * D, t * BK, row0 + r);
              }
            }
            if (!biasRestSent) { issueBiasRest(); biasRestSent = true; }
            if (need6) q6SlotPend |= (1u << s);
            if (t == 3) issueQ(k + 1);   // (later Q: one stage more of K/V before the issuer can stand on qEmpty; t = NST - 1 at NST 4)
            ++pS; if (pS == NST) { pS = 0; pPh ^= 1u; wrapped = true; }
          }
          if (need6) ++u6;
        }
        if (!biasRestSent) issueBiasRest();
      }
      return;
    }

    // ---- Helper Warps 1 & 2: exact shortQuery q6 (<=16 queries, EF24 192s + warpPV16 FP32 PV + p.vsub) ----
    if (!ctaHasQ6 || (wiw != 1 && wiw != 2)) return;
    const int wr = wiw - 1;
    barWait(bBar, 0);
    const int tailLive = n - (TILES - 1) * BK;
    if (tailLive < 16) {
      if (wiw == 1) {
        uint8_t* bt = smem + L::O_B6 + (TILES - 1) * BIAS6_B;
        for (int idx = lane; idx < 16 * 16; idx += 32) {
          const int r = idx >> 4, c = idx & 15;
          if (c >= tailLive) {
            const int sw = ((c >> 3) ^ (r & 7)) << 4;
            *reinterpret_cast<uint16_t*>(bt + r * 128 + sw + (c & 7) * 2) = 0xFC00u;
          }
        }
      }
      asm volatile("barrier.cta.sync 4, 64;\n" ::: "memory");
    }
    int hS = 0; uint32_t hPh = 0u, q6k = 0;
    for (int k = 0; ; ++k) {
      const int row0 = rowOf(k);
      if (row0 < 0) break;
      if (!doQ6At(k)) { adv7(hS, hPh); continue; }
      const bool live = (row0 + wr) < p.rows;
      barWait(q6Full, q6k & 1); ++q6k;
      const uint32_t qBase = su(smem) + L::O_Q6 + (uint32_t)wr * (p.q8_16 ? 512u : 1024u);
      uint32_t qa[2][4];
      if (p.q8_16) {
        const int rr = lane & 15, sw = (rr >> 2) & 1;
        uint32_t q8[4];
        ldsm4x(q8, qBase + (uint32_t)(rr * 32 + 16 * ((lane >> 4) ^ sw)));
        unpackQ8Reg(q8, qa, g, tig);
      } else {
        const int rr = lane & 15, sw = (rr >> 1) & 3;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          uint32_t v[4];
          ldsm4x(v, qBase + rr * 64u + (((ks * 2 + (lane >> 4)) ^ sw) << 4));
          if (p.qPre) {
            qa[ks][0] = v[0]; qa[ks][1] = v[1]; qa[ks][2] = v[2]; qa[ks][3] = v[3];
          } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              float2 f = __half22float2(asH2(v[j]));
              const int e = ks * 16 + tig * 2 + (j >= 2 ? 8 : 0);
              if (p.qBias) { f.x += p.qBias[h * D + e]; f.y += p.qBias[h * D + e + 1]; }
              qa[ks][j] = pack2(f.x * qs, f.y * qs);
            }
          }
        }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncwarp();
      if (lane == 0) barArrive(q6Empty);

      float o[16] = {}, l[4] = {};
      __half2 peaks = __float2half2_rn(-1025.f), threshold = __float2half2_rn(-1015.5f);
      uint32_t bFold = foldB192s(asU32(peaks)), ovfBad = 0u;

      auto doQ6Step = [&](int t, auto nTag) {
        constexpr int N = decltype(nTag)::value;
        const int s = hS;
        const uint32_t kS = su(smem) + (uint32_t)s * STAGE_BYTES + (uint32_t)wr * KV_ROW;
        const uint32_t vS = kS + KV_B;
        const uint32_t bS = su(smem) + L::O_B6 + (uint32_t)t * BIAS6_B;

        uint32_t S[N / 4];
        const int br = (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
#pragma unroll
        for (int nb = 0; nb < N / 8; nb += 2) {
          uint32_t r4[4];
          ldsm4x(r4, bS + br * 128u + ((((nb + bkb) ^ (br & 7))) << 4));
          S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1];
          S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
        }
        barWait(full + s, hPh);
        const int kr4 = lane & 15, kk4 = (lane >> 4) & 1;
#pragma unroll
        for (int nb = 0; nb < N / 8; nb += 2) {
          const int kRow = nb * 8 + kr4, kSw = (kRow >> 1) & 3;
          uint32_t bk0[4], bk1[4];
          ldsm4x(bk0, kS + kRow * 64u + ((kk4 ^ kSw) << 4));
          ldsm4x(bk1, kS + kRow * 64u + (((2 + kk4) ^ kSw) << 4));
          auto mma16h = [](uint32_t& d0, uint32_t& d1, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                         : "+r"(d0), "+r"(d1) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
          };
          mma16h(S[2 * nb],     S[2 * nb + 1], qa[0][0], qa[0][1], qa[0][2], qa[0][3], bk0[0], bk0[2]);
          mma16h(S[2 * nb],     S[2 * nb + 1], qa[1][0], qa[1][1], qa[1][2], qa[1][3], bk1[0], bk1[2]);
          mma16h(S[2 * nb + 2], S[2 * nb + 3], qa[0][0], qa[0][1], qa[0][2], qa[0][3], bk0[1], bk0[3]);
          mma16h(S[2 * nb + 2], S[2 * nb + 3], qa[1][0], qa[1][1], qa[1][2], qa[1][3], bk1[1], bk1[3]);
        }
        __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
        for (int nb = 1; nb < N / 8; ++nb) {
          x0 = __hmax2_nan(x0, asH2(S[2 * nb]));
          x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1]));
        }
        if (t == 0 || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
          __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
          both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
          both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
          const __half2 kOff = __float2half2_rn(9.5f), kLow = __float2half2_rn(-1025.f);
          __half2 cOld = kLow;
          if (t > 0) { cOld = __hsub2(threshold, kOff); both = __hmax2_nan(both, cOld); }
          const float2 nf = __half22float2(both);
          if ((nf.x != -INFINITY) && !(nf.x >= -1024.f && nf.x <= 1000.f)) ovfBad |= 0x00008000u;
          if ((nf.y != -INFINITY) && !(nf.y >= -1024.f && nf.y <= 1000.f)) ovfBad |= 0x80000000u;
          const __half2 cNew = __floats2half2_rn(ceilf(nf.x), ceilf(nf.y));
          if (t > 0) {
            const float2 of = __half22float2(__hmax2(cOld, kLow));
            const float2 cf = __half22float2(__hmax2(cNew, kLow));
            const float c0 = exp2f(of.x - cf.x), c1 = exp2f(of.y - cf.y);
#pragma unroll
            for (int et = 0; et < 4; ++et) { o[4 * et] *= c0; o[4 * et + 1] *= c0; o[4 * et + 2] *= c1; o[4 * et + 3] *= c1; }
            l[0] *= c0; l[1] *= c0; l[2] *= c1; l[3] *= c1;
          }
          threshold = __hadd2(cNew, kOff);
          bFold = foldB192s(asU32(__hmax2(cNew, kLow)));
          peaks = cNew;
        }
        const uint32_t b0 = asU32(__low2half2(asH2(bFold))), b1 = asU32(__high2half2(asH2(bFold)));
#pragma unroll
        for (int nb = 0; nb < N / 8; ++nb) {
          S[2 * nb]     = ex2h2Fold192s(S[2 * nb],     b0);
          S[2 * nb + 1] = ex2h2Fold192s(S[2 * nb + 1], b1);
        }
        warpPV16<N>(o, l, S, vS, lane);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // (#771 precedent, ChatGPT/Fable/Claude: generic LDSM -> TMA overwrite)
        __syncwarp();
        if (lane == 0) barArrive(q6SlotE + s);
        adv1(hS, hPh);
      };
#pragma unroll 1
      for (int t = 0; t < TILES - 1; ++t) doQ6Step(t, std::integral_constant<int, BK>{});
      doQ6Step(TILES - 1, std::integral_constant<int, 16>{});

      const int i0 = 384 + g, i1 = i0 + 8;
      if (live && ((i0 < n && (ovfBad & 0x00008000u)) || (i1 < n && (ovfBad & 0x80000000u))))
        atomicExch(p.pvOvf, 1u);
      const float inv0 = 256.f / l[0], inv1 = 256.f / l[2];
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float inv = side ? inv1 : inv0;
        const int i = 384 + side * 8 + g;
        uint32_t r[4];
#pragma unroll
        for (int e4 = 0; e4 < 4; ++e4) {
          const int pos = 4 * e4 + 2 * side;
          const half2 h2 = __floats2half2_rn(o[pos] * inv - p.vsub, o[pos + 1] * inv - p.vsub);
          r[e4] = *reinterpret_cast<const uint32_t*>(&h2);
        }
        if (p.out8) {
          if (live && i < n && ((expCarry2(r[0]) | expCarry2(r[1]) | expCarry2(r[2]) | expCarry2(r[3])) & 0x80008000u)) atomicExch(p.pvOvf, 1u);
          uint16_t b[4];
#pragma unroll
          for (int e4 = 0; e4 < 4; ++e4) asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(b[e4]) : "r"(r[e4]));
          const uint32_t A = (uint32_t)b[0] | ((uint32_t)b[1] << 16);
          const uint32_t B = (uint32_t)b[2] | ((uint32_t)b[3] << 16);
          const uint32_t K = (tig & 1) ? B : A;
          const uint32_t S = __shfl_xor_sync(0xffffffffu, (tig & 1) ? A : B, 1);
          if (live && i < n) {
            const uint2 out8 = (tig & 1) ? make_uint2(S, K) : make_uint2(K, S);
            const int off8 = ((tig & 1) * 2 + (tig >> 1)) * 8;
            *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)(row0 + wr) * p.outRowStride
                                      + (size_t)i * p.outPosStride + h * D + off8) = out8;
          }
        } else {
          const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
          const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[2] : r[3], 1);
          const uint32_t p0 = (tig & 1) ? s01 : r[0], p1 = (tig & 1) ? r[1] : s01;
          const uint32_t q0v = (tig & 1) ? s23 : r[2], q1v = (tig & 1) ? r[3] : s23;
          const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0v, 2);
          const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1v, 2);
          if (live && i < n) {
            const uint4 out4 = (tig & 2) ? make_uint4(u0, u1, q0v, q1v) : make_uint4(p0, p1, u0, u1);
            *reinterpret_cast<uint4*>(reinterpret_cast<half*>(p.out) + (size_t)(row0 + wr) * p.outRowStride
                                      + (size_t)i * p.outPosStride + h * D + tig * 8) = out4;
          }
        }
      }
    }
    return;
  }

  // ---- Consumer WGs 0..3: exact flash90K HACC_PV + PIPE + EREL + EF24 (static 96 regs, 0 setmaxnreg!) ----
  const int wr = wg & 1, wq = wg >> 1;
  const int brow = wiw * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  uint32_t q6bOff[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    q6bOff[i] = (uint32_t)(brow * 128u + ((((2 * i + bkb) ^ (brow & 7))) << 4));
    asm volatile("" : "+r"(q6bOff[i]));
  }
  const uint32_t kvOff = __shfl_sync(~0u, (uint32_t)(wr * KV_ROW), 0);
  const uint32_t k0Stage = __shfl_sync(~0u, su(smem) + kvOff, 0);
  const uint32_t v0Stage = k0Stage + KV_B;
  const uint32_t kd0Lo = (uint32_t)desc64(k0Stage);
  const uint32_t startBaseS = __shfl_sync(~0u, (v0Stage >> 4) + ((su(smem + L::O_ONES) - v0Stage) << 12), 0);
  const uint32_t startStepS = ((uint32_t)STAGE_BYTES >> 4) - ((uint32_t)STAGE_BYTES << 12);

  barWait(bBar0, 0);

  int curS = 0; uint32_t curPh = 0u;
  for (int k = 0; ; ++k) {
    const int row0 = rowOf(k);
    if (row0 < 0) break;
    const int q0 = (qt + wq) * BQ;
    const bool live = (row0 + wr) < p.rows;
    barWait(qFull, k & 1);
    const uint32_t qBase = su(smem) + L::O_Q + (uint32_t)wg * (p.q8_16 ? 2048u : (uint32_t)KV_B);
    uint32_t qa[2][4];
    if (p.q8_16) {
      const int rr = wiw * 16 + (lane & 15), sw = (rr >> 2) & 1;
      uint32_t q8[4];
      ldsm4x(q8, qBase + (uint32_t)(rr * 32 + 16 * ((lane >> 4) ^ sw)));
      unpackQ8Reg(q8, qa, g, tig);
    } else {
      const int rr = wiw * 16 + (lane & 15), sw = (rr >> 1) & 3;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t v[4];
        ldsm4x(v, qBase + rr * 64u + (((ks * 2 + (lane >> 4)) ^ sw) << 4));
        if (p.qPre) {
          qa[ks][0] = v[0]; qa[ks][1] = v[1]; qa[ks][2] = v[2]; qa[ks][3] = v[3];
        } else {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(asH2(v[j]));
            const int e = ks * 16 + tig * 2 + (j >= 2 ? 8 : 0);
            if (p.qBias) { f.x += p.qBias[h * D + e]; f.y += p.qBias[h * D + e + 1]; }
            qa[ks][j] = pack2(f.x * qs, f.y * qs);
          }
        }
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) barArrive(qEmpty);

    uint32_t oh[8] = {}, lh[2] = {};
    __half2 peaks = __float2half2_rn(-1025.f), threshold = __float2half2_rn(-1015.5f);
    uint32_t bFold = foldB192s(asU32(peaks)), ovfBad = 0u;
    auto fenceAcc = [&]() {
      asm volatile("" : "+r"(oh[0]), "+r"(oh[1]), "+r"(oh[2]), "+r"(oh[3]),
                        "+r"(oh[4]), "+r"(oh[5]), "+r"(oh[6]), "+r"(oh[7]),
                        "+r"(lh[0]), "+r"(lh[1]) :: "memory");
    };
    auto scaleAccH = [&](__half2 c0, __half2 c1) {
#pragma unroll
      for (int et = 0; et < 4; ++et) {
        oh[2 * et]     = asU32(__hmul2(asH2(oh[2 * et]), c0));
        oh[2 * et + 1] = asU32(__hmul2(asH2(oh[2 * et + 1]), c1));
      }
      lh[0] = asU32(__hmul2(asH2(lh[0]), c0));
      lh[1] = asU32(__hmul2(asH2(lh[1]), c1));
    };

    auto loadQK = [&](int t, int s, uint32_t phIn, auto& S, auto width) {
      constexpr int N = decltype(width)::value;
      const uint32_t bt = su(smem) + L::O_BIAS + (uint32_t)(wq * TILES + t) * BIAS_B;
#pragma unroll
      for (int nb = 0; nb < N / 8; nb += 2) {
        uint32_t r4[4];
        ldsm4x(r4, bt + q6bOff[nb >> 1]);
        S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
      }
      barWait(full + s, phIn & 1u);
      fenceR(S);
      wgFence();
      constexpr uint64_t KD_HI = ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
      const uint32_t kdLo = kd0Lo + (uint32_t)s * ((uint32_t)STAGE_BYTES >> 4);
      const uint64_t kd0 = KD_HI | (uint64_t)kdLo, kd1 = KD_HI | (uint64_t)(kdLo + 2u);
      if constexpr (N == 16) { mmaSTail(S, qa[0], kd0); mmaSTail(S, qa[1], kd1); }
      else                   { mmaS(S, qa[0], kd0);     mmaS(S, qa[1], kd1); }
      wgCommit();
    };
    uint32_t carry[BK / 4];
    auto stepPipe = [&](int t, auto width, auto nextWidth, auto firstTag) {
      constexpr int N = decltype(width)::value;
      constexpr int N2 = decltype(nextWidth)::value;
      constexpr int FIRST_MODE = decltype(firstTag)::value;
      uint32_t S[N / 4];
#pragma unroll
      for (int i = 0; i < N / 4; ++i) S[i] = carry[i];
      const int s = curS;
      uint64_t* const relBar = empty + s;
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < N / 8; ++nb) {
        x0 = __hmax2_nan(x0, asH2(S[2 * nb]));
        x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1]));
      }
      if (FIRST_MODE == 1 || (FIRST_MODE == -1 && t == 0) || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
        __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
        both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
        both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
        const __half2 kOff = __float2half2_rn(9.5f), kLow = __float2half2_rn(-1025.f);
        __half2 cOld = kLow;
        if constexpr (FIRST_MODE != 1) {
          if (FIRST_MODE == 0 || t > 0) { cOld = __hsub2(threshold, kOff); both = __hmax2_nan(both, cOld); }
        }
        const float2 nf = __half22float2(both);
        if ((nf.x != -INFINITY) && !(nf.x >= -1024.f && nf.x <= 1000.f)) ovfBad |= 0x00008000u;
        if ((nf.y != -INFINITY) && !(nf.y >= -1024.f && nf.y <= 1000.f)) ovfBad |= 0x80000000u;
        const __half2 cNew = __floats2half2_rn(ceilf(nf.x), ceilf(nf.y));
        if constexpr (FIRST_MODE != 1) {
          if (FIRST_MODE == 0 || t > 0) {
            uint32_t sc;
            asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
                : "r"(asU32(__hsub2(__hmax2(cOld, kLow), __hmax2(cNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
            asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
            const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
            scaleAccH(__low2half2(sch), __high2half2(sch));
          }
        }
        threshold = __hadd2(cNew, kOff);
        bFold = foldB192s(asU32(__hmax2(cNew, kLow)));
        peaks = cNew;
      }
      const uint32_t start = startBaseS + (uint32_t)s * startStepS;
      constexpr uint32_t VD_DN = (64u << 16) - 64u;
      const uint32_t vMin = (start - (uint32_t)(N / 16 - 1) * VD_DN) & 0x3fffffffu;
      const uint64_t vdMin = (2ull << 62) | (32ull << 32) | (uint64_t)vMin;
      fenceAcc();
      const uint32_t b0 = asU32(__low2half2(asH2(bFold))), b1 = asU32(__high2half2(asH2(bFold)));
      auto doExpP = [&](auto kkTag) {
        constexpr int kk = decltype(kkTag)::value;
        S[4 * kk + 0] = ex2h2Fold192s(S[4 * kk + 0], b0);
        S[4 * kk + 2] = ex2h2Fold192s(S[4 * kk + 2], b0);
        S[4 * kk + 1] = ex2h2Fold192s(S[4 * kk + 1], b1);
        S[4 * kk + 3] = ex2h2Fold192s(S[4 * kk + 3], b1);
        asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
      };
      auto issueOLP = [&](int kk) {
        const uint64_t vd = vdMin + (uint64_t)((uint32_t)(N / 16 - 1 - kk) * VD_DN);
        mmaOLH(lh, oh, S + 4 * kk, vd);
      };
      doExpP(std::integral_constant<int, 0>{});
      if constexpr (N >= 32) doExpP(std::integral_constant<int, 1>{});
      if constexpr (N >= 48) doExpP(std::integral_constant<int, 2>{});
      if constexpr (N >= 64) doExpP(std::integral_constant<int, 3>{});
      wgFence();
      issueOLP(0);
      if constexpr (N >= 32) issueOLP(1);
      if constexpr (N >= 48) issueOLP(2);
      if constexpr (N >= 64) issueOLP(3);
      wgCommit();
      if constexpr (N2 > 0) {
        if constexpr (FIRST_MODE == 1) {
          if (k == 0) {
            barWait(bBar, 0);
            const int tailLive = n - (TILES - 1) * BK;
            if (tailLive < 16) {
#pragma unroll 1
              for (int tq = 0; tq < 2; ++tq) {
                uint8_t* bt = smem + L::O_BIAS + (tq * TILES + (TILES - 1)) * BIAS_B;
#pragma unroll 1
                for (int idx = tid; idx < BQ * 16; idx += R * 128) {
                  const int r = idx >> 4, c = idx & 15;
                  if (c >= tailLive) {
                    const int sw = ((c >> 3) ^ (r & 7)) << 4;
                    *reinterpret_cast<uint16_t*>(bt + r * 128 + sw + (c & 7) * 2) = 0xFC00u;
                  }
                }
              }
              asm volatile("barrier.cta.sync 3, 512;\n" ::: "memory");
            }
          }
        }
        int nxtS = curS; uint32_t nxtPh = curPh;
        adv1(nxtS, nxtPh);
        uint32_t next[N2 / 4];
        loadQK(t + 1, nxtS, nxtPh, next, nextWidth);
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        fenceR(S); fenceAcc();
        if (lane == 0) barArrive(relBar);
        wgWait0();
        fenceR(next);
#pragma unroll
        for (int i = 0; i < N2 / 4; ++i) carry[i] = next[i];
        curS = nxtS; curPh = nxtPh;
      } else {
        wgWait0();
        fenceR(S); fenceAcc();
        if (lane == 0) barArrive(relBar);
        adv1(curS, curPh);
      }
    };
    loadQK(0, curS, curPh, carry, std::integral_constant<int, BK>{});
    wgWait0();
    fenceR(carry);
    stepPipe(0, std::integral_constant<int, BK>{}, std::integral_constant<int, BK>{}, std::integral_constant<int, 1>{});
#pragma unroll 1
    for (int t = 1; t < TILES - 2; ++t)
      stepPipe(t, std::integral_constant<int, BK>{}, std::integral_constant<int, BK>{}, std::integral_constant<int, 0>{});
    stepPipe(TILES - 2, std::integral_constant<int, BK>{}, std::integral_constant<int, 16>{}, std::integral_constant<int, 0>{});
    stepPipe(TILES - 1, std::integral_constant<int, 16>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});

    const int i0 = q0 + wiw * 16 + g, i1 = i0 + 8;
    if (live && ((i0 < n && (ovfBad & 0x00008000u)) || (i1 < n && (ovfBad & 0x80000000u))))
      atomicExch(p.pvOvf, 1u);
    const float inv0 = p.outSc / __low2float(asH2(lh[0]));
    const float inv1 = p.outSc / __low2float(asH2(lh[1]));
    uint32_t hBad = 0u;
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      const float inv = side ? inv1 : inv0;
      const int i = q0 + wiw * 16 + side * 8 + g;
      uint32_t r[4];
      uint32_t m = expCarry2(lh[side]);
#pragma unroll
      for (int e4 = 0; e4 < 4; ++e4) {
        const uint32_t hw = oh[2 * e4 + side];
        m |= expCarry2(hw);
        const float2 fv = __half22float2(asH2(hw));
        const half2 h2 = __floats2half2_rn(fv.x * inv - p.vsub, fv.y * inv - p.vsub);
        r[e4] = *reinterpret_cast<const uint32_t*>(&h2);
      }
      if (live && i < n && ((m & 0x80008000u) || !isfinite(inv))) hBad = 1u;
      if (p.out8) {
        if (live && i < n && ((expCarry2(r[0]) | expCarry2(r[1]) | expCarry2(r[2]) | expCarry2(r[3])) & 0x80008000u)) hBad = 1u;
        uint16_t b[4];
#pragma unroll
        for (int e4 = 0; e4 < 4; ++e4) asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(b[e4]) : "r"(r[e4]));
        const uint32_t A = (uint32_t)b[0] | ((uint32_t)b[1] << 16);
        const uint32_t B = (uint32_t)b[2] | ((uint32_t)b[3] << 16);
        const uint32_t K = (tig & 1) ? B : A;
        const uint32_t S = __shfl_xor_sync(0xffffffffu, (tig & 1) ? A : B, 1);
        if (live && i < n) {
          const uint2 out8 = (tig & 1) ? make_uint2(S, K) : make_uint2(K, S);
          const int off8 = ((tig & 1) * 2 + (tig >> 1)) * 8;
          *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)(row0 + wr) * p.outRowStride
                                    + (size_t)i * p.outPosStride + h * D + off8) = out8;
        }
      } else {
        const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
        const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[2] : r[3], 1);
        const uint32_t p0 = (tig & 1) ? s01 : r[0], p1 = (tig & 1) ? r[1] : s01;
        const uint32_t q0v = (tig & 1) ? s23 : r[2], q1v = (tig & 1) ? r[3] : s23;
        const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0v, 2);
        const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1v, 2);
        if (live && i < n) {
          const uint4 out4 = (tig & 2) ? make_uint4(u0, u1, q0v, q1v) : make_uint4(p0, p1, u0, u1);
          *reinterpret_cast<uint4*>(reinterpret_cast<half*>(p.out) + (size_t)(row0 + wr) * p.outRowStride
                                    + (size_t)i * p.outPosStride + h * D + tig * 8) = out4;
        }
      }
    }
    if (hBad) atomicExch(p.pvOvf, 1u);
  }
#endif
}
// Byte-exact template-stack D=16 R=4 rows x TQ=2 query tiles (QT=16 / L=1000: beats LONG_BIAS by -13..-17 ms on 132 SMs).
// 4D grouped K+V TMA (16 KiB/stage), 3D 4-row unswizzled Q/G TMA, register-A qa0/qa1 + register gate ga/gb (immediate qEmpty
// release before K-loop), NST=4, QSLOTS=2 (198,752 B SMEM), single m64n*k16 QK, mmaOL16 PV+L, and D=16 gated uint2 writeback.
template <int LAST, int EXP_FMA>
__global__ void __launch_bounds__(640, 1) streamRows16_D16_4x2K(const __grid_constant__ Params p) {
#if LF_FL90
  constexpr int D = 16, NST = 4, QSLOTS = 2;
  constexpr int KV_ROW = BK * D * 4;              // 4096 B (2048 K + 2048 V)
  constexpr int STG = 2 * BIAS_B + 4 * KV_ROW;    // 32768 B/stage (2 bias + 4 rows K/V)
  constexpr int Q_TILE = 4 * BQ * D * 2;          // 8192 B (4 rows x 64x16 half)
  constexpr int Q_PAIR = 4 * Q_TILE;              // 32768 B (Q0, G0, Q1, G1 x 4 rows)
  constexpr int O_ONES = NST * STG;               // 131072
  constexpr int O_Q = O_ONES + 2048;              // 133120
  constexpr int O_BARS = O_Q + QSLOTS * Q_PAIR;   // 198656
  constexpr int TOTAL_B = O_BARS + (2 * NST + 2 * QSLOTS) * 8; // 198752 <= 232448
  static_assert(TOTAL_B <= 232448, "streamRows16_D16_4x2K smem");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full   = reinterpret_cast<uint64_t*>(smem + O_BARS);
  uint64_t* empty  = full + NST;
  uint64_t* qFull  = empty + NST;
  uint64_t* qEmpty = qFull + QSLOTS;
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  const int n = p.n, heads = p.heads, Wd = heads * D, tiles = (n + BK - 1) / BK;
  const int qt1 = (n + BQ - 1) / BQ, qtp = (qt1 + 1) / 2;
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 16); }
    for (int s = 0; s < QSLOTS; ++s) { barInit(qFull + s, 1); barInit(qEmpty + s, 16); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (tid < 512) reinterpret_cast<uint32_t*>(smem + O_ONES)[tid] = (EXP_FMA == 24) ? (p.use195 ? 0x1c001c00u : 0x2c002c00u) : 0x3c003c00u;
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  auto itemAt = [&](int k, int& q0, int& row0, int& h) -> bool {
    const int item = (int)blockIdx.x + k * (int)gridDim.x;
    if (item >= p.items) return false;
    const int rg = item / (heads * qtp), rem = item - rg * (heads * qtp);
    h = rem / qtp;
    q0 = (rem - h * qtp) * (2 * BQ);
    row0 = rg * 4;
    return true;
  };
  if (wg == 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if ((tid & 127) == 0) {
      auto issueQ = [&](int kk) {
        int q0, row0, h;
        if (!itemAt(kk, q0, row0, h)) return;
        const int qs = kk & 1;
        if (kk >= QSLOTS) barWait(qEmpty + qs, ((uint32_t)(kk >> 1) - 1u) & 1u);
        const uint32_t dst = su(smem) + O_Q + (uint32_t)qs * Q_PAIR;
        const int q1 = (q0 + BQ < n) ? (q0 + BQ) : q0;
        barExpect(qFull + qs, Q_PAIR);
        tma3(dst + 0 * Q_TILE, &p.mq8, qFull + qs, h * D,          q0, row0);
        tma3(dst + 1 * Q_TILE, &p.mq8, qFull + qs, 3 * Wd + h * D, q0, row0);
        tma3(dst + 2 * Q_TILE, &p.mq8, qFull + qs, h * D,          q1, row0);
        tma3(dst + 3 * Q_TILE, &p.mq8, qFull + qs, 3 * Wd + h * D, q1, row0);
      };
      issueQ(0);
      uint32_t u = 0;
      int q0, row0, h;
      for (int k = 0; itemAt(k, q0, row0, h); ++k) {
        issueQ(k + 1);
        const int q1 = (q0 + BQ < n) ? (q0 + BQ) : q0;
#pragma unroll 1
        for (int t = 0; t < tiles; ++t, ++u) {
          const int s = (int)(u & 3u);
          if (u >= NST) { barWait(empty + s, ((u >> 2) - 1u) & 1u); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
          const uint32_t st = su(smem) + (uint32_t)s * STG;
          barExpect(full + s, STG);
          tma3(st,          &p.mb, full + s, t * BK, q0, h);
          tma3(st + BIAS_B, &p.mb, full + s, t * BK, q1, h);
          asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
                       "[%0], [%1, {%3, %4, %5, %6}], [%2];\n"
                       :: "r"(st + 2 * BIAS_B), "l"(&p.mk8), "r"(su(full + s)),
                          "r"(h * D), "r"(t * BK), "r"(1), "r"(row0) : "memory");
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const int ql = warp * 16 + g, qe = tig * 2;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 15), bkb = lane >> 4;
  const uint32_t smBase = su(smem);
  const uint32_t bBase0 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(0 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase1 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(2 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase2 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(4 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase3 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(6 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t k0Stage = __shfl_sync(~0u, smBase + (uint32_t)(2 * BIAS_B + wg * KV_ROW), 0);
  const uint32_t v0Stage = k0Stage + 2048u;
  const uint32_t kd0Lo = (uint32_t)desc32(k0Stage);
  const uint32_t startBaseS = __shfl_sync(~0u, (v0Stage >> 4) + ((su(smem + O_ONES) - v0Stage) << 12), 0);
  const uint32_t startStepS = ((uint32_t)STG >> 4) - ((uint32_t)STG << 12);
  constexpr uint64_t KD32_HI = ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
  uint32_t u = 0;
  int q0, row0, h;
  for (int k = 0; itemAt(k, q0, row0, h); ++k) {
    const int qSlot = k & 1;
    barWait(qFull + qSlot, (uint32_t)(k >> 1) & 1u);
    const uint32_t qSlotOff = O_Q + (uint32_t)qSlot * Q_PAIR + (uint32_t)wg * 2048u;
    const half* Q0s = reinterpret_cast<const half*>(smem + qSlotOff + 0 * Q_TILE);
    const half* G0s = reinterpret_cast<const half*>(smem + qSlotOff + 1 * Q_TILE);
    const half* Q1s = reinterpret_cast<const half*>(smem + qSlotOff + 2 * Q_TILE);
    const half* G1s = reinterpret_cast<const half*>(smem + qSlotOff + 3 * Q_TILE);
    auto q2 = [&](const half* Qp, int r, int e) -> uint32_t {
      float2 f = __half22float2(*reinterpret_cast<const half2*>(Qp + r * D + e));
      if (p.qBias) { f.x += p.qBias[h * D + e]; f.y += p.qBias[h * D + e + 1]; }
      return pack2(f.x * qs, f.y * qs);
    };
    uint32_t qa0[4], qa1[4], ga0[2], gb0[2], ga1[2], gb1[2];
    qa0[0] = q2(Q0s, ql, qe);     qa0[1] = q2(Q0s, ql + 8, qe);
    qa0[2] = q2(Q0s, ql, qe + 8); qa0[3] = q2(Q0s, ql + 8, qe + 8);
    qa1[0] = q2(Q1s, ql, qe);     qa1[1] = q2(Q1s, ql + 8, qe);
    qa1[2] = q2(Q1s, ql, qe + 8); qa1[3] = q2(Q1s, ql + 8, qe + 8);
    if (!p.noGate) {
#pragma unroll
      for (int et = 0; et < 2; ++et) {
        const int e = et * 8 + qe;
        ga0[et] = *reinterpret_cast<const uint32_t*>(G0s + ql * D + e);
        gb0[et] = *reinterpret_cast<const uint32_t*>(G0s + (ql + 8) * D + e);
        ga1[et] = *reinterpret_cast<const uint32_t*>(G1s + ql * D + e);
        gb1[et] = *reinterpret_cast<const uint32_t*>(G1s + (ql + 8) * D + e);
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) barArrive(qEmpty + qSlot);
    float o0[8] = {}, l0[4] = {}, o1[8] = {}, l1[4] = {};
    __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
    __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
    uint32_t bFold0 = 0u, ovfBad0 = 0u, bFold1 = 0u, ovfBad1 = 0u;
    auto loadQK_Q = [&](int tq, int t, int s, uint32_t ph, uint32_t (&S)[16], auto widthTag, auto lastTag) {
      constexpr int N = decltype(widthTag)::value;
      constexpr bool IS_LAST = decltype(lastTag)::value;
      if (tq == 0) barWait(full + s, ph);
      const uint32_t bStg = (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
      auto loadB = [&](int off, uint32_t addr) {
        uint32_t r4[4]; ldsm4x(r4, addr);
        S[off] = r4[0]; S[off + 1] = r4[1]; S[off + 2] = r4[2]; S[off + 3] = r4[3];
      };
      loadB(0, bBase0 + bStg);
      if constexpr (N >= 32) loadB(4, bBase1 + bStg);
      if constexpr (N >= 48) loadB(8, bBase2 + bStg);
      if constexpr (N >= 64) loadB(12, bBase3 + bStg);
      if constexpr (IS_LAST) {
        const int baseJ = t * BK + 2 * tig;
#pragma unroll
        for (int nb = 0; nb < N / 8; ++nb) {
          const int j = baseJ + nb * 8;
          if (j + 1 >= n) {
            if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
            else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
          }
        }
      }
      fenceR(S); wgFence();
      const uint64_t kd = KD32_HI | (uint64_t)(kd0Lo + (uint32_t)s * (STG >> 4));
      const uint32_t* qa = tq == 0 ? qa0 : qa1;
      if constexpr (N == 16) mmaSTail(reinterpret_cast<uint32_t(&)[4]>(S), qa, kd);
      else if constexpr (N == 32) mmaSHalf(reinterpret_cast<uint32_t(&)[8]>(S), qa, kd);
      else if constexpr (N == 48) mmaS48(reinterpret_cast<uint32_t(&)[12]>(S), qa, kd);
      else mmaS(S, qa, kd);
      wgCommit();
    };
    auto softmaxPV = [&](int s, uint32_t (&S)[16], float (&o)[8], float (&l)[4],
                         __half2& peaks, __half2& threshold, uint32_t& bFold, uint32_t& ovfBad, auto firstTag, auto widthTag) {
      constexpr bool IS_FIRST = decltype(firstTag)::value;
      constexpr int N = decltype(widthTag)::value;
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < N / 8; ++nb) {
        if constexpr ((EXP_FMA == 25 || EXP_FMA == 27)) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
        else { x0 = __hmax2(x0, asH2(S[2 * nb])); x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
      }
      if constexpr ((EXP_FMA == 25 || EXP_FMA == 27)) {
        if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
          __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
          both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
          both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
          const __half2 kOff = __float2half2_rn(9.5f), kLow = __float2half2_rn(-1025.f);
          __half2 cOld = kLow;
          if constexpr (!IS_FIRST) { cOld = __hsub2(threshold, kOff); both = __hmax2_nan(both, cOld); }
          const float2 nf = __half22float2(both);
          if ((nf.x != -INFINITY) && !(nf.x >= -1024.f && nf.x <= 1000.f)) ovfBad |= 0x00008000u;
          if ((nf.y != -INFINITY) && !(nf.y >= -1024.f && nf.y <= 1000.f)) ovfBad |= 0x80000000u;
          const __half2 cNew = __floats2half2_rn(ceilf(nf.x), ceilf(nf.y));
          if constexpr (!IS_FIRST) {
            const float2 of = __half22float2(__hmax2(cOld, kLow));
            const float2 cf = __half22float2(__hmax2(cNew, kLow));
            const float c0 = exp2f(of.x - cf.x), c1 = exp2f(of.y - cf.y);
#pragma unroll
            for (int et = 0; et < 2; ++et) { o[4 * et] *= c0; o[4 * et + 1] *= c0; o[4 * et + 2] *= c1; o[4 * et + 3] *= c1; }
            l[0] *= c0; l[1] *= c0; l[2] *= c1; l[3] *= c1;
          }
          threshold = __hadd2(cNew, kOff);
          bFold = foldB279(asU32(__hmax2(cNew, kLow)));
          peaks = cNew;
        }
        const uint32_t b0 = asU32(__low2half2(asH2(bFold))), b1 = asU32(__high2half2(asH2(bFold)));
        const uint32_t start = startBaseS + (uint32_t)s * startStepS;
        fenceF(o); fenceF(l);
        auto doExp = [&](auto kkTag) {
          constexpr int kk = decltype(kkTag)::value;
          S[4 * kk + 0] = (EXP_FMA == 27) ? ex2h2Fold192s(S[4 * kk + 0], b0) : ex2h2Fold279(S[4 * kk + 0], b0);
          S[4 * kk + 2] = (EXP_FMA == 27) ? ex2h2Fold192s(S[4 * kk + 2], b0) : ex2h2Fold279(S[4 * kk + 2], b0);
          S[4 * kk + 1] = (EXP_FMA == 27) ? ex2h2Fold192s(S[4 * kk + 1], b1) : ex2h2Fold279(S[4 * kk + 1], b1);
          S[4 * kk + 3] = (EXP_FMA == 27) ? ex2h2Fold192s(S[4 * kk + 3], b1) : ex2h2Fold279(S[4 * kk + 3], b1);
          asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
        };
        doExp(std::integral_constant<int, 0>{});
        if constexpr (N >= 32) doExp(std::integral_constant<int, 1>{});
        if constexpr (N >= 48) doExp(std::integral_constant<int, 2>{});
        if constexpr (N >= 64) doExp(std::integral_constant<int, 3>{});
        wgFence();
        auto issue16 = [&](int kk) {
          const uint64_t vd = (3ull << 62) | (16ull << 32) | (start + (uint32_t)kk * (32u - (32u << 16)));
          mmaOL16(l, o, S + 4 * kk, vd);
        };
        issue16(0);
        if constexpr (N >= 32) issue16(1);
        if constexpr (N >= 48) issue16(2);
        if constexpr (N >= 64) issue16(3);
        wgCommit();
        return;
      }
      if (IS_FIRST || __any_sync(~0u, __hgt2_mask(x0, __low2half2(threshold)) | __hgt2_mask(x1, __high2half2(threshold)))) {
        __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
        both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
        both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
        both = __hmax2(both, peaks);
        const float2 nf = __half22float2(both);
        if constexpr (!IS_FIRST) {
          const float2 of = __half22float2(peaks);
          const float c0 = exp2f(of.x - nf.x), c1 = exp2f(of.y - nf.y);
#pragma unroll
          for (int et = 0; et < 2; ++et) { o[4 * et] *= c0; o[4 * et + 1] *= c0; o[4 * et + 2] *= c1; o[4 * et + 3] *= c1; }
          l[0] *= c0; l[1] *= c0; l[2] *= c1; l[3] *= c1;
        }
        threshold = __halves2half2(__float2half_rd(nf.x + 8.f), __float2half_rd(nf.y + 8.f));
        peaks = both;
      }
      const __half2 p0 = __low2half2(peaks), p1 = __high2half2(peaks);
      const uint32_t start = startBaseS + (uint32_t)s * startStepS;
      fenceF(o); fenceF(l);
      auto doKk = [&](auto kkTag) {
        constexpr int kk = decltype(kkTag)::value;
        const uint32_t d0 = asU32(__hsub2(asH2(S[4 * kk + 0]), p0));
        const uint32_t d1 = asU32(__hsub2(asH2(S[4 * kk + 1]), p1));
        const uint32_t d2 = asU32(__hsub2(asH2(S[4 * kk + 2]), p0));
        const uint32_t d3 = asU32(__hsub2(asH2(S[4 * kk + 3]), p1));
        S[4 * kk + 0] = evalExpH2<EXP_FMA, kk, 0>(d0);
        S[4 * kk + 2] = evalExpH2<EXP_FMA, kk, 2>(d2);
        S[4 * kk + 1] = evalExpH2<EXP_FMA, kk, 1>(d1);
        S[4 * kk + 3] = evalExpH2<EXP_FMA, kk, 3>(d3);
        asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
        wgFence();
        const uint64_t vd = (3ull << 62) | (16ull << 32) | (start + (uint32_t)kk * (32u - (32u << 16)));
        mmaOL16(l, o, S + 4 * kk, vd);
      };
      doKk(std::integral_constant<int, 0>{});
      if constexpr (N >= 32) doKk(std::integral_constant<int, 1>{});
      if constexpr (N >= 48) doKk(std::integral_constant<int, 2>{});
      if constexpr (N >= 64) doKk(std::integral_constant<int, 3>{});
      wgCommit();
    };
    uint32_t carry[16], next[16];
    constexpr auto W64 = std::integral_constant<int, 64>{};
    constexpr auto WL  = std::integral_constant<int, LAST>{};
    int curS = (int)(u & 3u);
    uint32_t curPh = (u >> 2) & 1u;
    loadQK_Q(0, 0, curS, curPh, carry, W64, std::false_type{});
    wgWait0();
    fenceR(carry);
    auto runStep = [&](int t, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) {
      softmaxPV(curS, carry, o0, l0, peaks0, thresh0, bFold0, ovfBad0, firstTag, curW);
      loadQK_Q(1, t, curS, curPh, next, curW, curLast);
      wgWait0();
      fenceR(carry); fenceR(next); fenceF(o0); fenceF(l0);
      softmaxPV(curS, next, o1, l1, peaks1, thresh1, bFold1, ovfBad1, firstTag, curW);
      if constexpr (decltype(hasNext)::value) {
        const int nxtS = (curS + 1) & 3;
        const uint32_t nxtPh = curPh ^ (uint32_t)(nxtS == 0);
        loadQK_Q(0, t + 1, nxtS, nxtPh, carry, nxtW, nxtLast);
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        fenceR(next); fenceF(o1); fenceF(l1);
        if (lane == 0) barArrive(empty + curS);
        wgWait0();
        fenceR(carry);
        curS = nxtS; curPh = nxtPh;
      } else {
        wgWait0();
        fenceR(next); fenceF(o1); fenceF(l1);
        if (lane == 0) barArrive(empty + curS);
      }
    };
    runStep(0, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
    ++u;
#pragma unroll 1
    for (int t = 1; t < tiles - 2; ++t, ++u)
      runStep(t, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
    runStep(tiles - 2, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{});
    ++u;
    runStep(tiles - 1, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{});
    ++u;
    const bool live = row0 + wg < p.rows;
    auto writeOut = [&](int qOff, const float (&o)[8], const float (&l)[4], const uint32_t (&ga)[2], const uint32_t (&gb)[2], uint32_t ovfBad) {
      if constexpr ((EXP_FMA == 25 || EXP_FMA == 27)) {
        const int i0 = qOff + warp * 16 + g, i1 = i0 + 8;
        if (live && ((i0 < n && (ovfBad & 0x00008000u)) || (i1 < n && (ovfBad & 0x80000000u))))
          atomicExch(p.pvOvf, 1u);
      }
      const float inv0 = 1.f / l[0], inv1 = 1.f / l[2];
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float inv = side ? inv1 : inv0;
        const int i = qOff + warp * 16 + side * 8 + g;
        uint32_t r[2];
#pragma unroll
        for (int et = 0; et < 2; ++et) {
          const int pos = 4 * et + 2 * side;
          auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
          if (p.noGate) {
            r[et] = asU32(__floats2half2_rn(o[pos] * inv, o[pos + 1] * inv));
          } else {
            const float2 gv = __half22float2(asH2(side ? gb[et] : ga[et]));
            r[et] = asU32(__floats2half2_rn(o[pos] * inv * sg(gv.x), o[pos + 1] * inv * sg(gv.y)));
          }
        }
        const uint32_t ex = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
        if (live && i < n) {
          const uint2 out2 = (tig & 1) ? make_uint2(ex, r[1]) : make_uint2(r[0], ex);
          *reinterpret_cast<uint2*>(reinterpret_cast<half*>(p.out) + (size_t)(row0 + wg) * p.outRowStride
                                    + (size_t)i * p.outPosStride + h * D + 4 * (tig >> 1) + 8 * (tig & 1)) = out2;
        }
      }
    };
    writeOut(q0,      o0, l0, ga0, gb0, ovfBad0);
    writeOut(q0 + BQ, o1, l1, ga1, gb1, ovfBad1);
  }
#endif
}
// Template-stack D=16 R=4 rows x TQ=4/3 query tiles (4x4/4x3 mixed with fillTailBal + rotMode, 3 producer warps,
// bias L2::evict_last, NST=3, 1-slot Q + 1-slot G = 215,120 B SMEM, FP16 mmaOL16h + 0x0300 fold + LF_FL_PVOVF guard;
// 4x4 schedule concept credited to CARBON Wave 4, retaining WARP proxy fences on both Q and G release paths).
template <int LAST, int EXP_FMA>
__global__ void __launch_bounds__(640, 1) streamRows16_D16_4x4K(const __grid_constant__ Params p) {
#if LF_FL90
  constexpr int D = 16, NST = 3;
  constexpr int KV_ROW = BK * D * 4;              // 4096 B (2048 K + 2048 V)
  constexpr int STG = 4 * BIAS_B + 4 * KV_ROW;    // 49152 B/stage (4 bias + 4 rows K/V)
  constexpr int Q_TILE = 4 * BQ * D * 2;          // 8192 B (4 rows x 64x16 half)
  constexpr int Q_QUAD = 4 * Q_TILE;              // 32768 B (4 query tiles)
  constexpr int G_QUAD = 4 * Q_TILE;              // 32768 B (4 gate tiles)
  constexpr int O_ONES = NST * STG;               // 147456
  constexpr int O_Q = O_ONES + 2048;              // 149504
  constexpr int O_G = O_Q + Q_QUAD;               // 182272
  constexpr int O_BARS = O_G + G_QUAD;            // 215040
  constexpr int TOTAL_B = O_BARS + (2 * NST + 4) * 8; // 215120 <= 232448
  static_assert(TOTAL_B <= 232448, "streamRows16_D16_4x4K smem");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full   = reinterpret_cast<uint64_t*>(smem + O_BARS);
  uint64_t* empty  = full + NST;
  uint64_t* qFull  = empty + NST;
  uint64_t* qEmpty = qFull + 1;
  uint64_t* gFull  = qEmpty + 1;
  uint64_t* gEmpty = gFull + 1;
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  const int n = p.n, heads = p.heads, Wd = heads * D, tiles = (n + BK - 1) / BK;
  const int qt1 = (n + BQ - 1) / BQ;
  const int nTrip = (4 - (qt1 & 3)) & 3;
  const int nQuad = (qt1 - 3 * nTrip) >> 2;
  const int qtp = nQuad + nTrip;
  const int G = (int)gridDim.x, c = (int)blockIdx.x;
  const int rotMode = ((G % qtp) == 0) ? 1 : 0;
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 2); barInit(empty + s, 16); }
    barInit(qFull, 1); barInit(qEmpty, 16);
    barInit(gFull, 1); barInit(gEmpty, 16);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (tid < 512) reinterpret_cast<uint32_t*>(smem + O_ONES)[tid] = 0x3c003c00u;
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  auto itemAt = [&](int k, int& q0, int& row0, int& h, bool& isTri) -> bool {
    int item;
    if (k < p.tailP) {
      const int b = (rotMode == 0) ? c : ((c + k) % G);
      item = b + k * G;
      if (item >= p.items) return false;
    } else {
      if (c + k * G >= p.items) return false;
      item = tailBalItem(p, k, c, G, qtp, nQuad);
    }
    const int rg = item / (heads * qtp), rem = item - rg * (heads * qtp);
    h = rem / qtp;
    const int qi = rem - h * qtp;
    row0 = rg * 4;
    isTri = (qi >= nQuad);
    q0 = (isTri ? (nQuad * 4 + (qi - nQuad) * 3) : (qi * 4)) * BQ;
    return true;
  };
  if (wg == 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    const int pt = tid & 127;
    if (pt == 0) {
      auto tma3B = [&](uint32_t dst, uint64_t* bar, int c0, int c1, int c2) {
        asm volatile("{\n .reg .b64 pol;\n createpolicy.fractional.L2::evict_last.b64 pol, 1.0;\n"
                     " cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], pol;\n}\n"
                     :: "r"(dst), "l"(&p.mb), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
      };
      uint32_t u = 0;
      int q0, row0, h; bool isTri;
      for (int k = 0; itemAt(k, q0, row0, h, isTri); ++k) {
        const uint32_t bBytes = (isTri ? 3u : 4u) * (uint32_t)BIAS_B;
#pragma unroll 1
        for (int t = 0; t < tiles; ++t, ++u) {
          const int s = (int)(u % NST);
          if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
          const uint32_t st = su(smem) + (uint32_t)s * STG;
          barExpect(full + s, bBytes);
          tma3B(st + 0 * BIAS_B, full + s, t * BK, q0,          h);
          tma3B(st + 1 * BIAS_B, full + s, t * BK, q0 + BQ,     h);
          tma3B(st + 2 * BIAS_B, full + s, t * BK, q0 + 2 * BQ, h);
          if (!isTri) tma3B(st + 3 * BIAS_B, full + s, t * BK, q0 + 3 * BQ, h);
        }
      }
    } else if (pt == 32) {
      uint32_t u = 0;
      int q0, row0, h; bool isTri;
      for (int k = 0; itemAt(k, q0, row0, h, isTri); ++k) {
#pragma unroll 1
        for (int t = 0; t < tiles; ++t, ++u) {
          const int s = (int)(u % NST);
          if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
          const uint32_t st = su(smem) + (uint32_t)s * STG;
          barExpect(full + s, 4u * (uint32_t)KV_ROW);
          asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
                       "[%0], [%1, {%3, %4, %5, %6}], [%2];\n"
                       :: "r"(st + 4 * BIAS_B), "l"(&p.mk8), "r"(su(full + s)),
                          "r"(h * D), "r"(t * BK), "r"(1), "r"(row0) : "memory");
        }
      }
    } else if (pt == 64) {
      int q0, row0, h; bool isTri;
      for (int k = 0; itemAt(k, q0, row0, h, isTri); ++k) {
        const uint32_t qBytes = (isTri ? 3u : 4u) * (uint32_t)Q_TILE;
        if (k > 0) barWait(qEmpty, (uint32_t)(k - 1) & 1u);
        const uint32_t qDst = su(smem) + O_Q;
        barExpect(qFull, qBytes);
        tma3(qDst + 0 * Q_TILE, &p.mq8, qFull, h * D, q0,          row0);
        tma3(qDst + 1 * Q_TILE, &p.mq8, qFull, h * D, q0 + BQ,     row0);
        tma3(qDst + 2 * Q_TILE, &p.mq8, qFull, h * D, q0 + 2 * BQ, row0);
        if (!isTri) tma3(qDst + 3 * Q_TILE, &p.mq8, qFull, h * D, q0 + 3 * BQ, row0);
        if (!p.noGate) {
          if (k > 0) barWait(gEmpty, (uint32_t)(k - 1) & 1u);
          const uint32_t gDst = su(smem) + O_G;
          barExpect(gFull, qBytes);
          tma3(gDst + 0 * Q_TILE, &p.mq8, gFull, 3 * Wd + h * D, q0,          row0);
          tma3(gDst + 1 * Q_TILE, &p.mq8, gFull, 3 * Wd + h * D, q0 + BQ,     row0);
          tma3(gDst + 2 * Q_TILE, &p.mq8, gFull, 3 * Wd + h * D, q0 + 2 * BQ, row0);
          if (!isTri) tma3(gDst + 3 * Q_TILE, &p.mq8, gFull, 3 * Wd + h * D, q0 + 3 * BQ, row0);
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const int ql = warp * 16 + g, qe = tig * 2;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 15), bkb = lane >> 4;
  const uint32_t smBase = su(smem);
  const uint32_t bBase0 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(0 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t k0Stage = __shfl_sync(~0u, smBase + (uint32_t)(4 * BIAS_B + wg * KV_ROW), 0);
  const uint32_t v0Stage = k0Stage + 2048u;
  const uint32_t kd0Lo = (uint32_t)desc32(k0Stage);
  const uint32_t startBaseS = __shfl_sync(~0u, (v0Stage >> 4) + ((su(smem + O_ONES) - v0Stage) << 12), 0);
  const uint32_t startStepS = ((uint32_t)STG >> 4) - ((uint32_t)STG << 12);
  constexpr uint64_t KD32_HI = ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
  auto foldB16H = [](uint32_t x) -> uint32_t {
    uint32_t b;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(b) : "r"(x), "r"(0x80408040u), "r"(0x03000300u));
    return b;
  };
  auto mmaOL16H = [](uint32_t (&l)[2], uint32_t (&o)[4], const uint32_t* a, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5}, {%6,%7,%8,%9}, %10, 1, 1, 1, 1;\n"
                 : "+r"(o[0]), "+r"(o[1]), "+r"(o[2]), "+r"(o[3]), "+r"(l[0]), "+r"(l[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  };
  uint32_t u = 0;
  int q0, row0, h; bool isTri;
  for (int k = 0; itemAt(k, q0, row0, h, isTri); ++k) {
    barWait(qFull, (uint32_t)k & 1u);
    auto q2 = [&](const half* Qp, int r, int e) -> uint32_t {
      float2 f = __half22float2(*reinterpret_cast<const half2*>(Qp + r * D + e));
      if (p.qBias) { f.x += p.qBias[h * D + e]; f.y += p.qBias[h * D + e + 1]; }
      return pack2(f.x * qs, f.y * qs);
    };
    uint32_t qa0[4], qa1[4], qa2[4], qa3[4];
    auto prepQ = [&](int tq, uint32_t (&qa)[4]) {
      const half* Qs = reinterpret_cast<const half*>(smem + O_Q + (uint32_t)tq * Q_TILE + (uint32_t)wg * 2048u);
      qa[0] = q2(Qs, ql, qe);     qa[1] = q2(Qs, ql + 8, qe);
      qa[2] = q2(Qs, ql, qe + 8); qa[3] = q2(Qs, ql + 8, qe + 8);
    };
    prepQ(0, qa0);
    prepQ(1, qa1);
    prepQ(2, qa2);
    if (!isTri) prepQ(3, qa3);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) barArrive(qEmpty);
    auto loadQK_Q = [&](int tq, int t, int s, uint32_t ph, uint32_t (&S)[16], auto widthTag, auto lastTag) {
      constexpr int N = decltype(widthTag)::value;
      constexpr bool IS_LAST = decltype(lastTag)::value;
      if (tq == 0) barWait(full + s, ph);
      const uint32_t b0 = bBase0 + (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
      auto loadB = [&](int off, uint32_t addr) {
        uint32_t r4[4]; ldsm4x(r4, addr);
        S[off] = r4[0]; S[off + 1] = r4[1]; S[off + 2] = r4[2]; S[off + 3] = r4[3];
      };
      loadB(0, b0);
      if constexpr (N >= 32) loadB(4, b0 ^ 0x20u);
      if constexpr (N >= 48) loadB(8, b0 ^ 0x40u);
      if constexpr (N >= 64) loadB(12, b0 ^ 0x60u);
      if constexpr (IS_LAST) {
        const int baseJ = t * BK + 2 * tig;
#pragma unroll
        for (int nb = 0; nb < N / 8; ++nb) {
          const int j = baseJ + nb * 8;
          if (j + 1 >= n) {
            if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
            else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
          }
        }
      }
      const uint32_t* qaPtr = (tq == 0) ? qa0 : (tq == 1) ? qa1 : (tq == 2) ? qa2 : qa3;
      fenceR(S); wgFence();
      const uint64_t kd = KD32_HI | (uint64_t)(kd0Lo + (uint32_t)s * (STG >> 4));
      if constexpr (N == 16) mmaSTail(reinterpret_cast<uint32_t(&)[4]>(S), qaPtr, kd);
      else if constexpr (N == 32) mmaSHalf(reinterpret_cast<uint32_t(&)[8]>(S), qaPtr, kd);
      else if constexpr (N == 48) mmaS48(reinterpret_cast<uint32_t(&)[12]>(S), qaPtr, kd);
      else mmaS(S, qaPtr, kd);
      wgCommit();
    };
    auto softmaxPVH = [&](int tqIdx, int s, uint32_t (&S)[16], uint32_t (&o)[4], uint32_t (&l)[2],
                          __half2& threshold, uint32_t& bFold, uint32_t& ovfPack, auto firstTag, auto widthTag) {
      constexpr bool IS_FIRST = decltype(firstTag)::value;
      constexpr int N = decltype(widthTag)::value;
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < N / 8; ++nb) {
        x0 = __hmax2_nan(x0, asH2(S[2 * nb]));
        x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1]));
      }
      if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
        __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
        both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
        both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
        const __half2 kOff = __float2half2_rn(5.5f), kLow = __float2half2_rn(-1025.f);
        __half2 cOld = kLow;
        if constexpr (!IS_FIRST) { cOld = __hsub2(threshold, kOff); both = __hmax2_nan(both, cOld); }
        const float2 nf = __half22float2(both);
        if ((nf.x != -INFINITY) && !(nf.x >= -1024.f && nf.x <= 1000.f)) ovfPack |= (1u << (2 * tqIdx));
        if ((nf.y != -INFINITY) && !(nf.y >= -1024.f && nf.y <= 1000.f)) ovfPack |= (2u << (2 * tqIdx));
        const __half2 cNew = __floats2half2_rn(ceilf(nf.x), ceilf(nf.y));
        if constexpr (!IS_FIRST) {
          uint32_t sc;
          asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
              : "r"(asU32(__hsub2(__hmax2(cOld, kLow), __hmax2(cNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
          asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
          const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
          const __half2 c0h = __low2half2(sch), c1h = __high2half2(sch);
          o[0] = asU32(__hmul2(asH2(o[0]), c0h)); o[1] = asU32(__hmul2(asH2(o[1]), c1h));
          o[2] = asU32(__hmul2(asH2(o[2]), c0h)); o[3] = asU32(__hmul2(asH2(o[3]), c1h));
          l[0] = asU32(__hmul2(asH2(l[0]), c0h)); l[1] = asU32(__hmul2(asH2(l[1]), c1h));
        }
        threshold = __hadd2(cNew, kOff);
        bFold = foldB16H(asU32(__hmax2(cNew, kLow)));
      }
      const uint32_t b0 = asU32(__low2half2(asH2(bFold))), b1 = asU32(__high2half2(asH2(bFold)));
      const uint32_t start = startBaseS + (uint32_t)s * startStepS;
      asm volatile("" : "+r"(o[0]), "+r"(o[1]), "+r"(o[2]), "+r"(o[3]), "+r"(l[0]), "+r"(l[1]));
      auto doExp = [&](auto kkTag) {
        constexpr int kk = decltype(kkTag)::value;
        S[4 * kk + 0] = ex2h2Fold192s(S[4 * kk + 0], b0);
        S[4 * kk + 2] = ex2h2Fold192s(S[4 * kk + 2], b0);
        S[4 * kk + 1] = ex2h2Fold192s(S[4 * kk + 1], b1);
        S[4 * kk + 3] = ex2h2Fold192s(S[4 * kk + 3], b1);
        asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
      };
      doExp(std::integral_constant<int, 0>{});
      if constexpr (N >= 32) doExp(std::integral_constant<int, 1>{});
      if constexpr (N >= 48) doExp(std::integral_constant<int, 2>{});
      if constexpr (N >= 64) doExp(std::integral_constant<int, 3>{});
      wgFence();
      auto issue16 = [&](int kk) {
        const uint64_t vd = (3ull << 62) | (16ull << 32) | (start + (uint32_t)kk * (32u - (32u << 16)));
        mmaOL16H(l, o, S + 4 * kk, vd);
      };
      issue16(0);
      if constexpr (N >= 32) issue16(1);
      if constexpr (N >= 48) issue16(2);
      if constexpr (N >= 64) issue16(3);
      wgCommit();
    };
    const bool live = row0 + wg < p.rows;
    auto writeOutH = [&](int tq, int qOff, const uint32_t (&o)[4], const uint32_t (&l)[2], uint32_t ovfPack) {
      const half* Gs = reinterpret_cast<const half*>(smem + O_G + (uint32_t)tq * Q_TILE + (uint32_t)wg * 2048u);
      uint32_t bad = 0u;
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float inv = 1.f / __low2float(asH2(side ? l[1] : l[0]));
        const int i = qOff + warp * 16 + side * 8 + g;
        uint32_t r[2];
#pragma unroll
        for (int et = 0; et < 2; ++et) {
          const float2 ov = __half22float2(asH2(o[2 * et + side]));
          auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
          if (p.noGate) {
            r[et] = asU32(__floats2half2_rn(ov.x * inv, ov.y * inv));
          } else {
            const uint32_t gw = *reinterpret_cast<const uint32_t*>(Gs + (ql + side * 8) * D + et * 8 + qe);
            const float2 gv = __half22float2(asH2(gw));
            r[et] = asU32(__floats2half2_rn(ov.x * inv * sg(gv.x), ov.y * inv * sg(gv.y)));
          }
        }
        if (live && i < n) {
          bad |= expCarry2(asU32(__hadd2(__hadd2(asH2(r[0]), asH2(r[1])), asH2(l[side]))));
          bad |= expCarry2(o[side]) | expCarry2(o[2 + side]);
          if (ovfPack & ((side ? 2u : 1u) << (2 * tq))) bad |= 0x80008000u;
        }
        const uint32_t ex = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
        if (live && i < n) {
          const uint2 out2 = (tig & 1) ? make_uint2(ex, r[1]) : make_uint2(r[0], ex);
          *reinterpret_cast<uint2*>(reinterpret_cast<half*>(p.out) + (size_t)(row0 + wg) * p.outRowStride
                                    + (size_t)i * p.outPosStride + h * D + 4 * (tig >> 1) + 8 * (tig & 1)) = out2;
        }
      }
      if (bad & 0x80008000u) atomicExch(p.pvOvf, 1u);
    };
    constexpr auto W64 = std::integral_constant<int, 64>{};
    constexpr auto WL  = std::integral_constant<int, LAST>{};
    uint32_t carry[16], next[16];
    int curS = (int)(u % NST);
    uint32_t curPh = (u / NST) & 1u;
    if (isTri) {
      uint32_t o0[4] = {}, l0[2] = {}, o1[4] = {}, l1[2] = {}, o2[4] = {}, l2[2] = {};
      __half2 th0 = __float2half2_rn(-65504.f), th1 = __float2half2_rn(-65504.f), th2 = __float2half2_rn(-65504.f);
      uint32_t bf0 = 0u, bf1 = 0u, bf2 = 0u, ovfPack = 0u;
      loadQK_Q(0, 0, curS, curPh, carry, W64, std::false_type{});
      wgWait0(); fenceR(carry);
      auto runStep3 = [&](int t, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) {
        softmaxPVH(0, curS, carry, o0, l0, th0, bf0, ovfPack, firstTag, curW);
        loadQK_Q(1, t, curS, curPh, next, curW, curLast);
        wgWait0(); fenceR(carry); fenceR(next);
        softmaxPVH(1, curS, next, o1, l1, th1, bf1, ovfPack, firstTag, curW);
        loadQK_Q(2, t, curS, curPh, carry, curW, curLast);
        wgWait0(); fenceR(next); fenceR(carry);
        softmaxPVH(2, curS, carry, o2, l2, th2, bf2, ovfPack, firstTag, curW);
        if constexpr (decltype(hasNext)::value) {
          int nxtS = curS + 1; uint32_t nxtPh = curPh;
          if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; }
          loadQK_Q(0, t + 1, nxtS, nxtPh, next, nxtW, nxtLast);
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          fenceR(carry);
          if (lane == 0) barArrive(empty + curS);
          wgWait0(); fenceR(next);
#pragma unroll
          for (int i = 0; i < 16; ++i) carry[i] = next[i];
          curS = nxtS; curPh = nxtPh;
        } else {
          wgWait0(); fenceR(carry);
          if (lane == 0) barArrive(empty + curS);
        }
      };
      runStep3(0, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{}); ++u;
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t, ++u)
        runStep3(t, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
      runStep3(tiles - 2, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{}); ++u;
      runStep3(tiles - 1, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{}); ++u;
      if (!p.noGate) barWait(gFull, (uint32_t)k & 1u);
      writeOutH(0, q0,          o0, l0, ovfPack);
      writeOutH(1, q0 + BQ,     o1, l1, ovfPack);
      writeOutH(2, q0 + 2 * BQ, o2, l2, ovfPack);
      if (!p.noGate) {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp();
        if (lane == 0) barArrive(gEmpty);
      }
    } else {
      uint32_t o0[4] = {}, l0[2] = {}, o1[4] = {}, l1[2] = {}, o2[4] = {}, l2[2] = {}, o3[4] = {}, l3[2] = {};
      __half2 th0 = __float2half2_rn(-65504.f), th1 = __float2half2_rn(-65504.f);
      __half2 th2 = __float2half2_rn(-65504.f), th3 = __float2half2_rn(-65504.f);
      uint32_t bf0 = 0u, bf1 = 0u, bf2 = 0u, bf3 = 0u, ovfPack = 0u;
      loadQK_Q(0, 0, curS, curPh, carry, W64, std::false_type{});
      wgWait0(); fenceR(carry);
      auto runStep4 = [&](int t, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) {
        softmaxPVH(0, curS, carry, o0, l0, th0, bf0, ovfPack, firstTag, curW);
        loadQK_Q(1, t, curS, curPh, next, curW, curLast);
        wgWait0(); fenceR(carry); fenceR(next);
        softmaxPVH(1, curS, next, o1, l1, th1, bf1, ovfPack, firstTag, curW);
        loadQK_Q(2, t, curS, curPh, carry, curW, curLast);
        wgWait0(); fenceR(next); fenceR(carry);
        softmaxPVH(2, curS, carry, o2, l2, th2, bf2, ovfPack, firstTag, curW);
        loadQK_Q(3, t, curS, curPh, next, curW, curLast);
        wgWait0(); fenceR(carry); fenceR(next);
        softmaxPVH(3, curS, next, o3, l3, th3, bf3, ovfPack, firstTag, curW);
        if constexpr (decltype(hasNext)::value) {
          int nxtS = curS + 1; uint32_t nxtPh = curPh;
          if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; }
          loadQK_Q(0, t + 1, nxtS, nxtPh, carry, nxtW, nxtLast);
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          fenceR(next);
          if (lane == 0) barArrive(empty + curS);
          wgWait0(); fenceR(carry);
          curS = nxtS; curPh = nxtPh;
        } else {
          wgWait0(); fenceR(next);
          if (lane == 0) barArrive(empty + curS);
        }
      };
      runStep4(0, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{}); ++u;
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t, ++u)
        runStep4(t, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
      runStep4(tiles - 2, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{}); ++u;
      runStep4(tiles - 1, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{}); ++u;
      if (!p.noGate) barWait(gFull, (uint32_t)k & 1u);
      writeOutH(0, q0,          o0, l0, ovfPack);
      writeOutH(1, q0 + BQ,     o1, l1, ovfPack);
      writeOutH(2, q0 + 2 * BQ, o2, l2, ovfPack);
      writeOutH(3, q0 + 3 * BQ, o3, l3, ovfPack);
      if (!p.noGate) {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp();
        if (lane == 0) barArrive(gEmpty);
      }
    }
  }
#endif
}
}  // namespace fl90
