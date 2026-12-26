// goutw90_kern.cuh - the goutw90 kernel body, split out of goutw90.cuh so that iterating on it
// costs a ~30-second rebuild of goutw90_tu.cu instead of a ~25-minute rebuild of every unit that
// reaches fusedtriangle.cuh. Same split, same reason, as flash90_kern.cuh against flash90.cuh.
// Include goutw90.cuh first: this file needs LayW, Shape and Params from it.
#pragma once
#if !defined(LF_AF3_MAIN_TU)
namespace goutw90 {

// Moved here from goutw90.cuh: LayWT is used only by this file and goutw90_tu.cu, and while it
// lived in goutw90.cuh every layout experiment cost a rebuild of every unit that reaches
// fusedtriangle.cuh - 8.5 minutes against the ~40 seconds this translation unit takes. The kernel
// body was split out for exactly this reason; the layout it is templated on belongs with it.
// LayW, Shape and Params stay in goutw90.cuh - other units do use those.
// ---------------------------------------------------------------------------------------------
// The fused transition.
//
// gout90's goutTrans3K folds the pair transition into the grid-attention output at C == 128, and
// that fusion is worth -9.6% of whole kernel time at n=800 and -9.8% at n=1200 (measured against
// LF_FUSE_TRANS=0, 1140 calls either way). No wider model can reach it: LayT3E8 holds its weights
// resident and is quadratic in C. LayWT is the same fusion over a layout that streams them.
//
// Why the pair tile grows. The transition LayerNorms across the whole of C, so a row must be whole
// before any of it can start. At C == 256 a row passes through the m64n128 accumulator NBLK == 2
// times, so the pair tile goes from one column block (ROWS*128*2) to the whole row (ROWS*CP*2).
// That is +16,384 bytes a warpgroup, and it is what decides RG.
//
// What the gathered tile can and cannot hold once the projection is done. XT is the A operand of
// EVERY column block's MMA, so it stays live to the end of the nb loop - which is exactly when the
// whole row first exists. The row tile therefore cannot overlay it, and RG == 3 does not close:
// at RG == 3 the tiles and the output weight are 212,992 bytes alone, leaving 19,456 against a
// transition that needs 22,664 at its absolute minimum. RG is 2.
//
// What XT CAN hold, for free, is the LayerNormed rows. The transition's first MMA wants its A
// operand as e4m3 at ROWS*C bytes; XT is ROWS*WDP*EB, which at Wd >= C is at least that much, and
// it falls dead at the very instant those bytes are needed. So the normalised tile costs nothing
// and needs no budget line - ALIAS below asserts the size rather than reserving space.
//
//   RG=2  NSLOT=3   98,304 tiles + 65,536 weight + 49,152 ring + 4,096 moments + 1,024 bias = 219,208
//
// 13,240 bytes spare. NSLOT=4 is 235,592 and does not fit, so three is the ring.
template <class OT, int C, int WD, int ROWS, int RG, int STG, int NSLOT, bool ALIAS, bool WRES = true, bool CHECK = true,
          bool TRA = false>
struct LayWT {
  using B = LayW<OT, C, WD, ROWS, RG, STG, WRES, CHECK>;
  static constexpr int EB = B::EB, KPS = B::KPS, WDP = B::WDP, CP = B::CP, KSL = B::KSL;
  static constexpr int NBLK = B::NBLK, KLIVE = B::KLIVE;
  static constexpr bool KHALF = B::KHALF;
  // The transition's hidden width. OpenBind-0 is 2*128*512, i.e. I == 4*C, and every model in the
  // set keeps that ratio; a model that does not simply fails the gate at the call site rather than
  // silently computing the wrong shape.
  static constexpr int I = 4 * C;
  static constexpr int XT = ROWS * WDP * EB;          // gathered tile, as the projection's
  static constexpr int PT = ROWS * CP * 2;            // the WHOLE row now, bf16, not one block
  static constexpr int TILE = XT + PT;
  static constexpr int W_O = RG * STG * TILE;
  static constexpr int WCOL = WRES ? CP : 128;
  static constexpr int WONE = WCOL * WDP * EB;
  static constexpr int WBYTES = WRES ? WONE : RG * WONE;
  // The transition weight ring. A slot is one 128k x 128n e4m3 block = 16,384 bytes WHATEVER C is:
  // LayT3E8's slot is the same size at C == 128. Width does not widen the ring, it only sends the
  // kernel round it more often - k is C instead of 128 and I is 4C instead of 512, so C == 256
  // makes four times as many trips. That granularity being already width-generic is the reason
  // this fusion is a layout problem and not a new weight path.
  static constexpr int SLOT = 16384;
  // TRA: the ring lives INSIDE warpgroup 0's pair tile instead of in budget of its own.
  //
  // PT is dead for exactly the hidden loop. The fold at the end of the projection consumes the
  // BF16 residual out of sP into acc (the SEEDED form - see goutw90_kern.cuh), and the epilogue
  // writes acc back over the same bytes; nothing reads sP in between. The ring is live for
  // exactly that span and nothing else. So the two can share, and TRBYTES stops being a budget
  // line - which is what pays for the third warpgroup at C == 256:
  //
  //   RG=3 NSLOT=2  147,456 tiles + 65,536 weight + 0 ring + 4,096 moments + 1,024 bias = 219,200
  //
  // Correctness needs one thing the unaliased layout does not: a CTA-wide barrier between the
  // fold and the first ring tile, because tid 0 would otherwise TMA into bytes another warpgroup
  // (or another thread of its own) is still reading. goutwTransK issues that barrier under TRA.
  // The ring is drained at hidden-loop exit (tcur == TTOT, every issued tile waited) and there is
  // a __syncthreads() there already, so the epilogue's write-back is safe without a second one.
  static constexpr int TRRES = TRA ? 0 : NSLOT * SLOT;     // what the ring costs the BUDGET
  static constexpr int TR_O = TRA ? XT : W_O + WBYTES;     // warpgroup 0's pair tile is at 0*TILE + XT
  static constexpr int TRBYTES = NSLOT * SLOT;
  static constexpr int F_O = W_O + WBYTES + TRRES;    // per-row LayerNorm moments and the two biases
  static constexpr int FBYTES = 4 * C * 4;
  static constexpr int OB_O = F_O + FBYTES;
  static constexpr int BAR_O = OB_O + CP * 4;
  static constexpr int SMEM = BAR_O + (RG * STG + 1 + 2 * NSLOT + (WRES ? 0 : RG)) * 8 + 1024;
  static constexpr int NTHR = RG * 128;
  // The LayerNormed rows, e4m3, one warpgroup's 64 x C. They overlay that warpgroup's gathered
  // tile, which is dead the moment they are needed: see the fence in goutw90_kern.cuh, which does
  // not let them be written until every column block's MMA has finished reading XT.
  static constexpr int LNT = ROWS * C;
  static_assert(!ALIAS || XT >= LNT,
                "LayWT: Wd < C, so the gathered tile cannot hold the normalised rows - give LNT its own space");
  static_assert(ALIAS, "LayWT v1 always overlays the normalised rows on the gathered tile");
  // CHECK=false instantiates the layout for its size ALONE, so a negative assertion below can
  // state that a shape does not fit without the class refusing to exist first.
  static_assert(!CHECK || SMEM <= 232448, "LayWT shared memory - this (C, RG, NSLOT) does not close");
  static_assert(!TRA || NSLOT * SLOT <= PT,
                "LayWT: the aliased ring does not fit in one warpgroup's pair tile - lower NSLOT");
  static_assert(I % 128 == 0, "LayWT: the hidden width is a whole number of 128-column blocks");
  static_assert(ROWS == 64, "LayWT: 64-row tiles, as goutw90K");
};
// The budget arithmetic, checked by the compiler rather than by me - by hand I had RG=3 closing
// twice, and it does not.
static_assert(LayWT<__nv_fp8_e4m3, 256, 256, 64, 2, 1, 3, true>::SMEM <= 232448, "fused 256 RG=2 NSLOT=3");
static_assert(LayWT<__nv_fp8_e4m3, 256, 256, 64, 2, 1, 4, true, true, false>::SMEM > 232448, "NSLOT=4 unexpectedly fits");
static_assert(LayWT<__nv_fp8_e4m3, 256, 256, 64, 3, 1, 1, true, true, false>::SMEM > 232448, "RG=3 unexpectedly fits");

// The reduction as a compile-time chain: slab KS contributes four m64n128k16 products at the
// gathered slab's 8,192-byte stride and the weight slab's 16,384. KS == 0 opens the accumulator
// (SD = 0); the rest add to it. At KSL == 2 this emits exactly gout90K's eight calls.
#if LF_GIN90
// OT selects the wgmma operand type: half -> .f32.f16.f16, __nv_bfloat16 -> .f32.bf16.bf16.
// Shape, k and the shared-memory descriptors are identical for both (two-byte elements), so only
// the instruction differs. e4m3 is NOT a member of this family: FP8 wgmma is m64n128k32 and its
// operands are one byte, which changes the slab layout - it needs its own chain.
// One k slab: four k-steps, at BYTE offsets 0/32/64/96 inside the slab's 128-byte swizzled rows
// (mmaSS takes a byte offset and shifts it into the descriptor's 16-byte units). SD0 opens the
// accumulator. HALF emits only the first two steps - k 0..63 of the slab - which is all that is
// live when the width was padded up to this slab, the rest being TMA zero fill whose product is
// exactly 0. Skipping it is bit-exact, not an approximation.
template <class OT, int KS, bool SD0, bool HALF> struct Slab {
  static __device__ __forceinline__ void go(float (&acc)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
    constexpr int A = KS * XSLAB, B = KS * WSLAB;
    if constexpr (std::is_same_v<OT, __nv_fp8_e4m3>) {
      if constexpr (SD0) gin90e8::mmaSS<A, B, 0>(acc, alo, ahi, blo, bhi);
      else               gin90e8::mmaSS<A, B>(acc, alo, ahi, blo, bhi);
      gin90e8::mmaSS<A + 32, B + 32>(acc, alo, ahi, blo, bhi);
      if constexpr (!HALF) {
        gin90e8::mmaSS<A + 64, B + 64>(acc, alo, ahi, blo, bhi);
        gin90e8::mmaSS<A + 96, B + 96>(acc, alo, ahi, blo, bhi);
      }
    } else if constexpr (std::is_same_v<OT, half>) {
      if constexpr (SD0) gin90::mmaSS<A, B, 0>(acc, alo, ahi, blo, bhi);
      else               gin90::mmaSS<A, B>(acc, alo, ahi, blo, bhi);
      gin90::mmaSS<A + 32, B + 32>(acc, alo, ahi, blo, bhi);
      if constexpr (!HALF) {
        gin90::mmaSS<A + 64, B + 64>(acc, alo, ahi, blo, bhi);
        gin90::mmaSS<A + 96, B + 96>(acc, alo, ahi, blo, bhi);
      }
    } else {
      if constexpr (SD0) gin90bf::mmaSS<A, B, 0>(acc, alo, ahi, blo, bhi);
      else               gin90bf::mmaSS<A, B>(acc, alo, ahi, blo, bhi);
      gin90bf::mmaSS<A + 32, B + 32>(acc, alo, ahi, blo, bhi);
      if constexpr (!HALF) {
        gin90bf::mmaSS<A + 64, B + 64>(acc, alo, ahi, blo, bhi);
        gin90bf::mmaSS<A + 96, B + 96>(acc, alo, ahi, blo, bhi);
      }
    }
  }
};
// KHALF applies to the TOP slab only; every slab below it is whole. At KHALF == false the emission
// order is gout90K's own, call for call, which is what test_goutw90.cu checks byte for byte.
template <class OT, int KS, bool KHALF = false> struct Chain {
  static __device__ __forceinline__ void go(float (&acc)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
    Chain<OT, KS - 1, false>::go(acc, alo, ahi, blo, bhi);
    Slab<OT, KS, false, KHALF>::go(acc, alo, ahi, blo, bhi);
  }
};
template <class OT, bool KHALF> struct Chain<OT, 0, KHALF> {
  static __device__ __forceinline__ void go(float (&acc)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
    Slab<OT, 0, true, KHALF>::go(acc, alo, ahi, blo, bhi);
  }
};
#endif

// v1 is single-buffered on purpose. Byte identity with gout90K does not depend on the staging - only
// on the MMA chain and the order the residual is added - so correctness is settled first and the
// double buffering gout90K carries is put back afterwards, measured.
template <class OT, int C, int WD, int ROWS, int RG, int STG, bool WRES = true>
__global__ void __launch_bounds__(RG * 128, 1) goutw90K(const __grid_constant__ Params p) {
#if LF_GIN90
  using namespace tr90;
  using L = LayW<OT, C, WD, ROWS, RG, STG, WRES>;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint8_t* sW = smem + L::W_O;
  float* sOb = reinterpret_cast<float*>(smem + L::OB_O);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BAR_O);     // one per warpgroup
  uint64_t* wBar = full + RG;                                       // blocked: one per warpgroup
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;

  // CP, not C: the last column block of a padded width reads bias past the real end. Those columns
  // are dropped by the store, but they must not be read uninitialised.
  for (int i = tid; i < L::CP; i += L::NTHR) sOb[i] = (p.ob && i < C) ? p.ob[i] : 0.f;
  if (tid == 0) {
    for (int s = 0; s < RG; ++s) barInit(full + s, 1);
    for (int s = 0; s < (WRES ? 1 : RG); ++s) barInit(wBar + s, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if constexpr (WRES) {
      barExpect(wBar, L::WONE);
      // the whole output weight, once per CTA: NBLK column blocks of KSL k-slabs each
#pragma unroll
      for (int nb = 0; nb < L::NBLK; ++nb)
#pragma unroll
        for (int ks = 0; ks < L::KSL; ++ks)
          tma3(su(sW) + (nb * L::KSL + ks) * WSLAB, &p.mw, wBar, ks * L::KPS, nb * 128);
    }
  }
  __syncthreads();
  if constexpr (WRES) barWait(wBar, 0);

  const int stride = (int)gridDim.x * RG, first = (int)blockIdx.x * RG + wg;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
  const bool issuer = wiw == 0 && lane == 0;
  uint8_t* st = smem + (size_t)wg * L::TILE;        // this warpgroup's tile: gathered then one pair block
  uint8_t* sP = st + L::XT;
  uint8_t* sWg = sW + (WRES ? 0 : wg * L::WONE);   // blocked: this warpgroup's own weight block
  uint32_t phase = 0, wphase = 0;

  for (int k = 0; k < nIter; ++k) {
    const int t = first + k * stride, ar = t / p.tilesRow, b0 = (t % p.tilesRow) * ROWS;
    // the gathered rows, KSL slabs of 64 channels
    if (issuer) {
      barExpect(full + wg, L::XT);
#pragma unroll
      for (int ks = 0; ks < L::KSL; ++ks)
        tma3(su(st) + ks * XSLAB, &p.mx, full + wg, ks * L::KPS, ar * p.n + b0);
    }
    barWait(full + wg, phase & 1); ++phase;
    barSync(1 + wg);

#pragma unroll 1
    for (int nb = 0; nb < L::NBLK; ++nb) {
      if constexpr (!WRES) {        // this block's 128 output columns of weight, from L2
        if (issuer) {
          barExpect(wBar + wg, L::WONE);
#pragma unroll
          for (int ks = 0; ks < L::KSL; ++ks)
            tma3(su(sWg) + ks * WSLAB, &p.mw, wBar + wg, ks * L::KPS, nb * 128);
        }
        barWait(wBar + wg, wphase & 1); ++wphase;
        barSync(1 + wg);
      }
      // this column block's pair rows, for the residual and the store
      if (issuer) {
        barExpect(full + wg, L::PT);
#pragma unroll
        for (int sl = 0; sl < 2; ++sl)
          asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                       :: "r"(su(sP) + sl * 8192), "l"(&p.mp), "r"(su(full + wg)),
                          "r"(nb * 128 + 64 * sl), "r"(p.tr ? p.a0 + ar : b0), "r"(p.tr ? b0 : p.a0 + ar) : "memory");
      }
      barWait(full + wg, phase & 1); ++phase;
      barSync(1 + wg);

      float acc[64];
      wgFence();
      {
        const uint64_t dx = desc(su(st)), dw = desc(su(sWg) + (WRES ? nb * L::KSL * WSLAB : 0));
        const uint32_t alo = (uint32_t)dx, ahi = (uint32_t)(dx >> 32), blo = (uint32_t)dw, bhi = (uint32_t)(dw >> 32);
        // k = 0..Wd-1 as KSL slabs of 64, four m64n128k16 chains each.
        // At KSL == 2 this is gout90K's eight calls, in its order.
        Chain<OT, L::KSL - 1, L::KHALF>::go(acc, alo, ahi, blo, bhi);
      }
      wgCommit();
      wgWait0();
      fenceF(acc);

      const uint32_t rl = 16 * wiw + g;
      const float* ob = sOb + nb * 128;
      const float al = p.alpha;
#pragma unroll
      for (int nbb = 0; nbb < 16; ++nbb) {
        const float2 b = *reinterpret_cast<const float2*>(ob + 8 * nbb + 2 * q);
        uint32_t* r0 = reinterpret_cast<uint32_t*>(sP + (nbb >> 3) * 8192 + swz(rl, (uint32_t)((nbb & 7) * 16)) + 4 * q);
        uint32_t* r1 = r0 + 8 * 128 / 4;
        const uint32_t x0 = *r0, x1 = *r1;
        *r0 = packB(bflo(x0) + (acc[4 * nbb] * al + b.x), bfhi(x0) + (acc[4 * nbb + 1] * al + b.y));
        *r1 = packB(bflo(x1) + (acc[4 * nbb + 2] * al + b.x), bfhi(x1) + (acc[4 * nbb + 3] * al + b.y));
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      barSync(1 + wg);
      if (issuer) {
#pragma unroll
        for (int sl = 0; sl < 2; ++sl)
          asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                       :: "l"(&p.mp), "r"(su(sP) + sl * 8192), "r"(nb * 128 + 64 * sl),
                          "r"(p.tr ? p.a0 + ar : b0), "r"(p.tr ? b0 : p.a0 + ar) : "memory");
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      }
      barSync(1 + wg);
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}


// ---------------------------------------------------------------------------------------------
// goutwTransK - the projection with the pair transition fused in, width-generic.
//
// Stage 1 of 3. This one does the projection into a WHOLE-ROW pair tile and the LayerNorm, and
// stops there, writing the normalised rows out in place of the pair so the host reference can check
// them. The transition's own MMAs come next; splitting it this way costs one extra 30-second build
// and settles the two things most likely to be wrong - the register budget and the cross-column-
// block reduction - before any of the arithmetic that depends on them.
//
// The reduction, and why it reads no shared memory. LayerNorm needs the sum and the sum of squares
// across the whole of C, and at C == 256 a row's values are produced by NBLK == 2 separate m64n128
// accumulators. Rather than write both blocks out and read the row back through the swizzle, each
// thread reduces the values IT holds: acc[4*nbb + e] belongs to row rl (and rl+8 for the second
// half) and column 8*nbb + 2*q + (e&1). The four threads of a quad differ only in q, so a quad
// shuffle gives the whole row's partial sum with no shared traffic and no __syncthreads.
//
// The price of the whole-row tile is that both column blocks' accumulators are live at once -
// 128 floats a thread against the projection's 64. That is the number to watch in -Xptxas -v.
template <class OT, int C, int WD, int ROWS, int RG, int STG, int NSLOT, int STOP = 0, bool WRES = true,
          bool TRA = false>
__global__ void __launch_bounds__(RG * 128, 1) goutwTransK(const __grid_constant__ ParamsT p) {
#if LF_GIN90
  using namespace tr90;
  using L = LayWT<OT, C, WD, ROWS, RG, STG, NSLOT, true, WRES, true, TRA>;
  // NBLK column blocks of accumulator are live at once - 64 floats a thread each. 3 is the most
  // that leaves room for ln8, act8 and addressing inside 255 registers; 4 (C=448, 512) is over the
  // file with the accumulator alone and wants a different shape, not a bigger assert.
  static_assert(L::NBLK <= 3, "goutwTransK: at most three column blocks live at once");
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint8_t* sW = smem + L::W_O;
  float* sF = reinterpret_cast<float*>(smem + L::F_O);
  float* sGm = sF;                       // LayerNorm gamma, C
  float* sBt = sGm + L::CP;              // LayerNorm beta, CP
  float* sMo = sBt + L::CP;                  // per-row moments: RG * ROWS * 2, sum then sum of squares
  float* sOb = reinterpret_cast<float*>(smem + L::OB_O);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t* wBar = full + RG * STG;
  // The transition gets its OWN barrier. Sharing wBar with the output weight load would leave the
  // transition's first wait looking for phase 0 on a barrier the Wout TMA had already flipped to 1,
  // which is the kind of off-by-one phase bug that shows up as a hang and not as a wrong number.
  uint64_t* tBar = wBar + (WRES ? 1 : RG);
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;

  for (int i = tid; i < L::CP; i += L::NTHR) sOb[i] = (p.ob && i < C) ? p.ob[i] : 0.f;
  // The LayerNorm scale is pre-multiplied into gamma and beta here, exactly as goutTrans3K does it
  // with actScT (gout90.cuh:2014). It is not a separate multiply per element: folding it at load
  // makes the per-element form two FMAs, fmaf(fmaf(x, i0, n0), gm, bt), which is both what the
  // shipped kernel computes bit for bit and strictly cheaper than normalising and then scaling.
  // ZERO past C. The padded columns carry acc = 0 (the weight and pair TMAs zero-fill past the
  // tensor), and gamma = beta = 0 turns fmaf(fmaf(0, i0, n0), gm, bt) into an exact 0 - so the
  // padded channels contribute nothing to the A operand and nothing to the moments, which are
  // still divided by C. That is the whole of the k-padding correctness argument.
  for (int i = tid; i < L::CP; i += L::NTHR) {
    sGm[i] = (i < C) ? p.lnSc * (p.gmT ? p.gmT[i] : 1.f) : 0.f;
    sBt[i] = (i < C) ? p.lnSc * (p.btT ? p.btT[i] : 0.f) : 0.f;
  }
  if (tid == 0) {
    for (int s = 0; s < RG * STG; ++s) barInit(full + s, 1);
    for (int s = 0; s < (WRES ? 1 : RG); ++s) barInit(wBar + s, 1);
#pragma unroll
    for (int sB = 0; sB < NSLOT; ++sB) barInit(tBar + sB, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if constexpr (WRES) {
      barExpect(wBar, L::WONE);
#pragma unroll
      for (int nb = 0; nb < L::NBLK; ++nb)
#pragma unroll
        for (int ks = 0; ks < L::KSL; ++ks)
          tma3(su(sW) + (nb * L::KSL + ks) * WSLAB, &p.mw, wBar, ks * L::KPS, nb * 128);
    }
  }
  __syncthreads();
  if constexpr (WRES) barWait(wBar, 0);

  const int stride = (int)gridDim.x * RG, first = (int)blockIdx.x * RG + wg;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
  const bool issuer = wiw == 0 && lane == 0;
  uint8_t* st = smem + (size_t)wg * L::TILE;
  uint8_t* sP = st + L::XT;                      // the WHOLE row now: NBLK blocks of 16,384
  uint8_t* sWg = sW + (WRES ? 0 : wg * L::WONE); // blocked: this warpgroup's own output-weight block
  uint32_t wphase = 0;
  float* mo = sMo + wg * ROWS * 2;
  uint32_t phase = 0;

  for (int k = 0; k < nIter; ++k) {
    const int t = first + k * stride, ar = t / p.tilesRow, b0 = (t % p.tilesRow) * ROWS;
    if (issuer) {
      barExpect(full + wg, L::XT);
#pragma unroll
      for (int ks = 0; ks < L::KSL; ++ks)
        tma3(su(st) + ks * XSLAB, &p.mx, full + wg, ks * L::KPS, ar * p.n + b0);
    }
    barWait(full + wg, phase & 1); ++phase;
    barSync(1 + wg);

    // every column block's pair rows at once - the transition cannot start on a partial row
    if (issuer) {
      barExpect(full + wg, L::PT);
#pragma unroll
      for (int nb = 0; nb < L::NBLK; ++nb)
#pragma unroll
        for (int sl = 0; sl < 2; ++sl)
          asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                       :: "r"(su(sP) + (nb * 2 + sl) * 8192), "l"(&p.mp), "r"(su(full + wg)),
                          "r"(nb * 128 + 64 * sl), "r"(p.tr ? p.a0 + ar : b0), "r"(p.tr ? b0 : p.a0 + ar) : "memory");
    }
    barWait(full + wg, phase & 1); ++phase;
    barSync(1 + wg);

    // ---- the projection, both column blocks, accumulators kept live for the reduction
    float acc[L::NBLK][64];
    float s1 = 0.f, s2 = 0.f, t1 = 0.f, t2 = 0.f;   // moments for row rl and for row rl+8
    const uint32_t rl = 16 * wiw + g;
#pragma unroll
    for (int nb = 0; nb < L::NBLK; ++nb) {
      if constexpr (!WRES) {      // this block's 128 output columns of weight, from L2 (goutw90K's idiom)
        if (issuer) {
          barExpect(wBar + wg, L::WONE);
#pragma unroll
          for (int ks = 0; ks < L::KSL; ++ks)
            tma3(su(sWg) + ks * WSLAB, &p.mw, wBar + wg, ks * L::KPS, nb * 128);
        }
        barWait(wBar + wg, wphase & 1); ++wphase;
        barSync(1 + wg);
      }
      wgFence();
      {
        const uint64_t dx = desc(su(st)), dw = desc(su(sWg) + (WRES ? nb * L::KSL * WSLAB : 0));
        Chain<OT, L::KSL - 1, L::KHALF>::go(acc[nb], (uint32_t)dx, (uint32_t)(dx >> 32),
                                            (uint32_t)dw, (uint32_t)(dw >> 32));
      }
      wgCommit();
      wgWait0();
      fenceF(acc[nb]);
      // fold the residual and the bias in, in place, and take this block's share of the moments
      const float* ob = sOb + nb * 128;
      const float al = p.alpha;
      uint8_t* sPb = sP + nb * 16384;
#pragma unroll
      for (int nbb = 0; nbb < 16; ++nbb) {
        const float2 b = *reinterpret_cast<const float2*>(ob + 8 * nbb + 2 * q);
        const uint32_t* r0 = reinterpret_cast<const uint32_t*>(sPb + (nbb >> 3) * 8192 + swz(rl, (uint32_t)((nbb & 7) * 16)) + 4 * q);
        const uint32_t x0 = *r0, x1 = *(r0 + 8 * 128 / 4);
        const float v0 = bflo(x0) + (acc[nb][4 * nbb]     * al + b.x);
        const float v1 = bfhi(x0) + (acc[nb][4 * nbb + 1] * al + b.y);
        const float v2 = bflo(x1) + (acc[nb][4 * nbb + 2] * al + b.x);
        const float v3 = bfhi(x1) + (acc[nb][4 * nbb + 3] * al + b.y);
        acc[nb][4 * nbb] = v0; acc[nb][4 * nbb + 1] = v1; acc[nb][4 * nbb + 2] = v2; acc[nb][4 * nbb + 3] = v3;
        s1 += v0 + v1; s2 = fmaf(v0, v0, fmaf(v1, v1, s2));
        t1 += v2 + v3; t2 = fmaf(v2, v2, fmaf(v3, v3, t2));
      }
    }
    // the quad holds one row between its four lanes: q = 0..3 are lanes 4g..4g+3
#pragma unroll
    for (int d = 1; d < 4; d <<= 1) {
      s1 += __shfl_xor_sync(0xffffffffu, s1, d); s2 += __shfl_xor_sync(0xffffffffu, s2, d);
      t1 += __shfl_xor_sync(0xffffffffu, t1, d); t2 += __shfl_xor_sync(0xffffffffu, t2, d);
    }
    const float rc = 1.f / (float)C;
    const float m0 = s1 * rc, i0 = rsqrtf(fmaxf(fmaf(s2, rc, -m0 * m0), 0.f) + p.eps);
    const float m1 = t1 * rc, i1 = rsqrtf(fmaxf(fmaf(t2, rc, -m1 * m1), 0.f) + p.eps);
    if (STOP == 1 && q == 0) { mo[2 * rl] = m0; mo[2 * rl + 1] = i0; mo[2 * (rl + 8)] = m1; mo[2 * (rl + 8) + 1] = i1; }

    // ---- the normalised rows, as the transition's A operand, in registers.
    //
    // The accumulator-to-A-fragment mapping is gout90's, extended across column blocks. Flatten the
    // two blocks' nbb into one index nb = 16*block + nbb; then acc element nb covers columns
    // 8*nb .. 8*nb+7, a wgmma k32 step covers 32 columns, so step s = nb >> 2, exactly as at C=128
    // where nb never leaves one block. Within a step the four registers are selected by nb & 3:
    // bit 1 picks the register pair, bit 0 picks the half-word. Rows rl and rl+8 are the two
    // registers of a pair. Nothing here is new arithmetic - it is the same permutation gout90
    // already works out, with a wider nb.
    // The rows go to SHARED, not to registers. ln8[KT][4] was 32 registers live across the whole
    // hidden loop (KT = CP/32 = 8 at C == 256), and -Xptxas -v attributes the entire residual frame
    // to them: masking half of them away moved C=256 152 -> 72 bytes and C=320 648 -> 424, while
    // C=128 - where KT is already 4, so the mask is a no-op - did not move one byte. Staging them in
    // XT costs nothing the layout does not already reserve (XT >= LNT is asserted above; the
    // gathered tile is dead once the projection's wgmma has retired at wgWait0) and the MMA then
    // reads its A operand straight from shared, so the registers are not relocated, they are gone.
    // swz is the same SWIZZLE_128B this file already writes acc-shaped data through at :267, and it
    // is what desc() decodes, so no new layout is introduced.
    constexpr int KT = L::CP / 32;           // k32 steps spanning the PADDED reduction
    {
      // ln8 is built exactly as the mmaRS path built it, then stored and dropped. Its live range
      // is now build-then-store rather than the whole hidden loop, which is where the registers
      // were going; the byte order is the one W1 already expects, so the result is unchanged.
      uint32_t ln8[KT][4];
#pragma unroll
      for (int s = 0; s < KT; ++s) { ln8[s][0] = 0u; ln8[s][1] = 0u; ln8[s][2] = 0u; ln8[s][3] = 0u; }
      // goutTrans3K's own form (gout90.cuh:2437-2441): the mean folds into an offset so the whole
      // normalisation is fmaf(fmaf(x, i, n), gm, bt), and the scale is already inside gm and bt.
      const float n0 = -m0 * i0, nn1 = -m1 * i1;
#pragma unroll
      for (int nb = 0; nb < L::NBLK * 16; ++nb) {
        const int blk = nb >> 4, nbb = nb & 15;
        const float2 gv = *reinterpret_cast<const float2*>(sGm + blk * 128 + 8 * nbb + 2 * q);
        const float2 bv = *reinterpret_cast<const float2*>(sBt + blk * 128 + 8 * nbb + 2 * q);
        const __half2 h0 = __floats2half2_rn(fmaf(fmaf(acc[blk][4 * nbb],     i0, n0),  gv.x, bv.x),
                                             fmaf(fmaf(acc[blk][4 * nbb + 1], i0, n0),  gv.y, bv.y));
        const __half2 h1 = __floats2half2_rn(fmaf(fmaf(acc[blk][4 * nbb + 2], i1, nn1), gv.x, bv.x),
                                             fmaf(fmaf(acc[blk][4 * nbb + 3], i1, nn1), gv.y, bv.y));
        const int ks = nb >> 2, hh = (nb >> 1) & 1, sh = 16 * (nb & 1);
        ln8[ks][2 * hh]     |= gin90e8::e8x2h(*reinterpret_cast<const uint32_t*>(&h0)) << sh;
        ln8[ks][2 * hh + 1] |= gin90e8::e8x2h(*reinterpret_cast<const uint32_t*>(&h1)) << sh;
      }
      // W1 is packE8K-permuted (gout90.cuh:760, ch = (k&~15) + 8*((k&3)>>1) + 2*((k>>2)&3) + (k&1)),
      // so for k = 16*g16 + 4q + i the four channels are 16*g16 + {2q, 2q+1, 8+2q, 8+2q+1} - exactly
      // the four bytes one ln8 word already holds, in that order. The word therefore stores
      // CONTIGUOUSLY: one STS.32, no shuffle, no bank conflict, bit-identical to mmaRS. A natural
      // K-order store instead gives deterministic wrong output (md5 0c34851fd33e, pLDDT 90.04 ->
      // 74.00) - measured, not assumed. Credit BIO-RAT, issue 5 #8083955803.
      // regs [0]/[2] carry row rl, [1]/[3] carry rl+8; g16 = 2*(ks&3) + 0 for [0]/[1], +1 for [2]/[3].
#pragma unroll
      for (int ks = 0; ks < KT; ++ks) {
        uint8_t* ab = st + (ks >> 2) * XSLAB;
        const uint32_t cA = (uint32_t)(((2 * (ks & 3)) << 4) + 4 * q);
        const uint32_t cB = (uint32_t)(((2 * (ks & 3) + 1) << 4) + 4 * q);
        *reinterpret_cast<uint32_t*>(ab + swz(rl,     cA)) = ln8[ks][0];
        *reinterpret_cast<uint32_t*>(ab + swz(rl + 8, cA)) = ln8[ks][1];
        *reinterpret_cast<uint32_t*>(ab + swz(rl,     cB)) = ln8[ks][2];
        *reinterpret_cast<uint32_t*>(ab + swz(rl + 8, cB)) = ln8[ks][3];
      }
    }
    // Generic STS -> async-proxy wgmma read. Without the proxy fence Hopper may read stale XT
    // (BIO-RAT, issue 5 #8083050834); without the barrier a warpgroup may read rows another warp
    // has not written yet. Both are needed, fence first.
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();

    // ---- the transition.
    //
    // v1 loads each weight block and waits for it: the ring is sized and allocated but not yet
    // pipelined. Correctness first, and a synchronous version keeps a wrong result from being
    // ambiguous between the arithmetic and the barriers. The pipelining is the next change and it
    // cannot alter a single output value, which is what makes it safe to do second.
    const int I = p.iDim ? p.iDim : 4 * C;
    const int HB = I / 128, KC = L::CP / 128;   // CP, not C: the padded k axis tiles the 128-wide boxes
    // TRA: the ring is warpgroup 0's pair tile. No thread may still be reading those bytes - the
    // fold above is the last reader and it is only warp-synchronous - before tid 0 TMAs over them.
    if constexpr (TRA) __syncthreads();
    uint8_t* sTr = smem + L::TR_O;
    // The residual is SEEDED into the output accumulator instead of being carried beside it.
    // acc is dead from here until the final store - but it had to SURVIVE the hidden loop, and
    // holding it there cost a second NBLK x 64 floats a thread: 256 registers at C=256, which is
    // the whole of the spill, and 384 at C=320 which is simply impossible.
    //
    // io = 1 / (2 * lnSc * s1 * s2) is a power of two by construction - both pack scales are
    // exp2f(floorf(log2f(448/max))), and lnSc is actScT = fminf(16, 8192 * inv1) = min(16, 512/s1),
    // also a power of two - so acc * (1/io) is exact and the closing multiply by io undoes it
    // exactly. Seeding costs nothing in conditioning either: the MMA's own contributions carry the
    // SAME rio factor (act8 is scaled by lnSc*s1, W2 by s2, and the SwiGLU doubles), so the sum is
    // formed entirely in the scaled domain. It is rounded ONCE here instead of twice.
    {
      const float rio = 1.f / p.io;
#pragma unroll
      for (int nb = 0; nb < L::NBLK; ++nb) {
#pragma unroll
        for (int e = 0; e < 64; ++e) acc[nb][e] *= rio;
        fenceF(acc[nb]);
      }
    }
    // ---- the weight ring, finally used as a ring ------------------------------------------
    // Every weight tile this kernel reads is a pure function of its index: mw1 at (kc, side*I +
    // hb*128), mw2 at (hb*128, ob). Nothing in the stream depends on the LayerNorm, the SwiGLU or
    // any accumulator, so the producer may run as far ahead as there are free slots. Tile t lives
    // in slot t % NSLOT, and that slot's barrier is on its (t / NSLOT)-th use, so the phase to wait
    // on is (t / NSLOT) & 1. The whole schedule is those two lines of arithmetic.
    //
    // Refill safety is NOT new arithmetic and no new protocol: a slot is reissued only after the
    // group that read it has passed its own wgWait0 and the CTA-wide __syncthreads, exactly as
    // before. That is why this cannot alter an output value, as the note above promised - the
    // fused arm must still print pLDDT 90.18 / pTM 0.5151 to the digit.
    //
    // Depth: the invariant is simply "keep NSLOT tiles in flight". With NBLK == KC == 2 and
    // NSLOT == 3 that is ONE tile of lookahead per group, so half of each group's tile latency is
    // hidden, not all of it. At C == 320 (NBLK == 3) it degenerates to no lookahead and the exact
    // synchronous behaviour this replaced - correct, just no faster.
    const int TPH  = 2 * KC + L::NBLK;        // weight tiles per hidden block
    const int TTOT = HB * TPH;                // the whole data-independent tile stream
    auto issueTile = [&](int t) {             // tid 0 only
      const int sS = t % NSLOT;
      const int hbi = t / TPH, r = t - hbi * TPH;
      barExpect(tBar + sS, L::SLOT);
      if (r < 2 * KC) {
        const int side = r / KC, kc = r - side * KC;
        tma3(su(sTr) + sS * L::SLOT, &p.mw1, tBar + sS, kc * 128, side * I + hbi * 128);
      } else {
        const int ob = r - 2 * KC;
        tma3(su(sTr) + sS * L::SLOT, &p.mw2, tBar + sS, hbi * 128, ob * 128);
      }
    };
    auto waitTile = [&](int t) { barWait(tBar + (t % NSLOT), (uint32_t)((t / NSLOT) & 1)); };
    auto slotOf   = [&](int t) { return su(sTr) + (t % NSLOT) * L::SLOT; };
    int tcur = 0, tnext = 0;
    if (tid == 0) while (tnext < TTOT && tnext - tcur < NSLOT) issueTile(tnext++);
    __syncthreads();
#pragma unroll 1
    for (int hb = 0; hb < HB; ++hb) {
      // gate and up: one 128-column block of hidden each, over the whole of C
      // The gate and the up projection, one 128-column block of hidden each, over the whole of C.
      //
      // They are no longer BOTH held as 64 floats a lane. The gate's SiLU depends on the gate and
      // nothing else, so it is applied and packed to f16x2 the moment the gate chain retires - 32
      // words instead of 64 floats - and ga is dead before the up chain opens its own 64. That is
      // 32 registers off the peak of a kernel measured at REG 255 with a 696-byte frame, and the
      // frame is what costs: RG=3 took the frame to 1672 and the fold from +17.79% to +80.1%.
      //
      // The arithmetic is untouched. Each element sees the same multiply, the same tanh and the
      // same fma in the same order; only the moment of consumption moves earlier. Byte-identity
      // against the unsplit kernel is therefore the acceptance test, not a tolerance.
      uint32_t sa[32];
      // The up projection is packed the moment ITS chain retires too, exactly as the gate is below.
      // ua[64] is a wgmma accumulator so it has to exist as 64 registers when the MMA lands, but it
      // does not have to survive into the SwiGLU: that block's first act was always to convert it to
      // f16x2 with the same rounding and the same uiv scale, so packing here is bit-exact and lets
      // the 64 floats die before act8 is built. Peak goes 240 -> 208 registers a lane at C == 256.
      uint32_t up[32];
      // The transition weights are the SAME for every warpgroup - they differ only in rows - so
      // they are loaded once for the whole CTA into one buffer, by thread 0, behind a CTA-wide
      // barrier. Issuing them per warpgroup would both double the traffic and race wBar's
      // transaction count, which is what the first version did.
      auto chainC = [&](float (&d)[64]) {
        for (int kc = 0; kc < KC; ++kc) waitTile(tcur + kc);
        __syncthreads();
        // one chain over the whole of C: KC slots of four k32 steps each
        wgFence();
#pragma unroll
        for (int kc = 0; kc < KC; ++kc) {
          const uint64_t dw = desc(slotOf(tcur + kc));
          const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
          // The slab offset rides in the A descriptor's base rather than in mmaSS's template
          // argument, so kc stays a runtime index. mmaSS adds OFFA to that base, so the two are the
          // same address arithmetic - and it is how the weights already reach their slab at :420.
          const uint64_t da = desc(su(st) + (uint32_t)(kc * XSLAB));
          const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32);
          if (kc == 0) gin90e8::mmaSS<0, 0, 0>(d, alo, ahi, lo, hi);
          else         gin90e8::mmaSS<0, 0>(d, alo, ahi, lo, hi);
          gin90e8::mmaSS<32, 32>(d, alo, ahi, lo, hi);
          gin90e8::mmaSS<64, 64>(d, alo, ahi, lo, hi);
          gin90e8::mmaSS<96, 96>(d, alo, ahi, lo, hi);
        }
        wgCommit();
        wgWait0();
        fenceF(d);
        __syncthreads();   // nobody may refill sTr until every warpgroup's MMA has read it
        tcur += KC;
        if (tid == 0) while (tnext < TTOT && tnext - tcur < NSLOT) issueTile(tnext++);
      };
      {
        float ga[64];                       // scoped: it must not outlive the packing below
        chainC(ga);
        const float hgv = p.hg;
#pragma unroll
        for (int nbb = 0; nbb < 16; ++nbb) {
          const __half2 v0 = __floats2half2_rn(ga[4 * nbb]     * hgv, ga[4 * nbb + 1] * hgv);
          const __half2 v1 = __floats2half2_rn(ga[4 * nbb + 2] * hgv, ga[4 * nbb + 3] * hgv);
          uint32_t t0, t1;
          asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t0) : "r"(*reinterpret_cast<const uint32_t*>(&v0)));
          asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t1) : "r"(*reinterpret_cast<const uint32_t*>(&v1)));
          // v is a/2, so v*(1+tanh(v)) is a*sigma(a) = SiLU(a). Unchanged from the fused form.
          asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(sa[2 * nbb])
              : "r"(*reinterpret_cast<const uint32_t*>(&v0)), "r"(t0));
          asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(sa[2 * nbb + 1])
              : "r"(*reinterpret_cast<const uint32_t*>(&v1)), "r"(t1));
        }
      }
      {
        float ua[64];                     // scoped: it must not outlive the packing below
        chainC(ua);
        const float uiv = p.uInv;         // the LN and W1 scales come out HERE, before e4m3
#pragma unroll
        for (int nbb = 0; nbb < 16; ++nbb) {
          const __half2 u0 = __floats2half2_rn(ua[4 * nbb]     * uiv, ua[4 * nbb + 1] * uiv);
          const __half2 u1 = __floats2half2_rn(ua[4 * nbb + 2] * uiv, ua[4 * nbb + 3] * uiv);
          up[2 * nbb]     = *reinterpret_cast<const uint32_t*>(&u0);
          up[2 * nbb + 1] = *reinterpret_cast<const uint32_t*>(&u1);
        }
      }
      // SwiGLU, then straight back to e4m3 as the next MMA's A operand. The activation never
      // reaches shared memory: 16 registers a thread hold this hidden block's whole 64 x 128 share.
      uint32_t act8[4][4];
#pragma unroll
      for (int s = 0; s < 4; ++s) { act8[s][0] = 0u; act8[s][1] = 0u; act8[s][2] = 0u; act8[s][3] = 0u; }
      {
#pragma unroll
        for (int nbb = 0; nbb < 16; ++nbb) {
          // up was packed with uiv already folded in, the moment the up chain retired
          // SwiGLU, and the GATE FACTOR is part of it. v is a/2, so v*(1+tanh(v)) is
          // a*sigma(a) = SiLU(a) - gout90.cuh:2596 computes a2[e]*(hsi1*th + hsi1) = 4*inv1*a*sigma(a).
          // I had u*(1+t) = 2*u*sigma(a), dropping the a. Both this kernel AND the test's reference
          // dropped it, so they agreed with each other and with a wrong model of the chain. KITE's
          // zero-gate control separates the two forms with no reference to any scale: SiLU(0) = 0
          // leaves the residual alone, while sigma-only leaves u/2 behind. (8078516332.)
          // the gate was SiLU'd and packed the moment its chain retired, above
          uint32_t g0, g1;
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(g0) : "r"(sa[2 * nbb]),     "r"(up[2 * nbb]));
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(g1) : "r"(sa[2 * nbb + 1]), "r"(up[2 * nbb + 1]));
          const int st = nbb >> 2, hh = (nbb >> 1) & 1, sh = 16 * (nbb & 1);
          act8[st][2 * hh]     |= gin90e8::e8x2h(g0) << sh;
          act8[st][2 * hh + 1] |= gin90e8::e8x2h(g1) << sh;
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) fenceR4(act8[s]);
      }
      // W2: this hidden block's 128 columns against every output column block.
      //
      // All NBLK weight tiles go out as ONE TMA batch into NBLK distinct ring slots, and a single
      // wgCommit/wgWait0 then covers every column block. Before this, each block issued one tile,
      // waited for it, ran its MMAs, waited for THOSE, and block-synced twice - so a tile latency
      // and an MMA latency sat in series, NBLK times per hidden block, while the NSLOT ring that
      // was already allocated for exactly this went unused. NBLK == KC == CP/128 <= NSLOT.
      static_assert(L::NBLK <= NSLOT, "goutwTransK: the W2 group needs one ring slot per column block");
#pragma unroll
      for (int ob = 0; ob < L::NBLK; ++ob) waitTile(tcur + ob);
      __syncthreads();
      wgFence();
#pragma unroll
      for (int ob = 0; ob < L::NBLK; ++ob) {
        const uint64_t dw = desc(slotOf(tcur + ob));
        const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
        // always accumulate - acc already carries the residual, pre-scaled by 1/io
        gin90e8::mmaRS<0,  1>(acc[ob], act8[0], lo, hi);
        gin90e8::mmaRS<32, 1>(acc[ob], act8[1], lo, hi);
        gin90e8::mmaRS<64, 1>(acc[ob], act8[2], lo, hi);
        gin90e8::mmaRS<96, 1>(acc[ob], act8[3], lo, hi);
      }
      wgCommit();
      wgWait0();
#pragma unroll
      for (int ob = 0; ob < L::NBLK; ++ob) fenceF(acc[ob]);
      __syncthreads();   // nobody may refill sTr until every warpgroup's MMA has read it
      tcur += L::NBLK;
      if (tid == 0) while (tnext < TTOT && tnext - tcur < NSLOT) issueTile(tnext++);
    }

    // ---- the residual, written back over the pair tile that is about to be stored
    {
      const float io = p.io;
#pragma unroll
      for (int nb = 0; nb < L::NBLK; ++nb) {
        uint8_t* sPb = sP + nb * 16384;
#pragma unroll
        for (int nbb = 0; nbb < 16; ++nbb) {
          uint32_t* r0 = reinterpret_cast<uint32_t*>(sPb + (nbb >> 3) * 8192 + swz(rl, (uint32_t)((nbb & 7) * 16)) + 4 * q);
          *r0 = packB(acc[nb][4 * nbb] * io, acc[nb][4 * nbb + 1] * io);
          *(r0 + 8 * 128 / 4) = packB(acc[nb][4 * nbb + 2] * io, acc[nb][4 * nbb + 3] * io);
        }
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (issuer) {
#pragma unroll
      for (int nb = 0; nb < L::NBLK; ++nb)
#pragma unroll
        for (int sl = 0; sl < 2; ++sl)
          asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                       :: "l"(&p.mp), "r"(su(sP) + (nb * 2 + sl) * 8192), "r"(nb * 128 + 64 * sl),
                          "r"(p.tr ? p.a0 + ar : b0), "r"(p.tr ? b0 : p.a0 + ar) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
    }
    barSync(1 + wg);
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}

}  // namespace goutw90
#endif
