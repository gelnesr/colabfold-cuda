// goutw90_kern.cuh - the FUSED TRANSITION kernel (goutwTransK) and its layout, split out of
// goutw90.cuh so that iterating on it costs a ~40-second rebuild of goutw90_tu.cu instead of a
// rebuild of every unit that reaches fusedtriangle.cuh. goutw90K, LayW, Shape, Slab and Chain
// stay in goutw90.cuh - this file uses them. Include goutw90.cuh first.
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
  // WBUF and KSP explicitly, NOT defaulted past: upstream added them at positions 8 and 9 and this
  // line used to pass CHECK as the 8th argument. bool converts to int, so CHECK == true silently
  // became WBUF == 1, which turns WSHARE on wherever WRES is false - at C == 320, the only such
  // trans case - and recomputes WBYTES as WSEG instead of WONE. It compiled without a word.
  // The transition kernel loads its own weight blocks (see the !WRES arm in the hidden loop); it
  // does not use the projection's shared-block path, so WBUF is 0 and KSP is 1 here by design.
  using B = LayW<OT, C, WD, ROWS, RG, STG, WRES, 0, 1, CHECK>;
  static constexpr int EB = B::EB, KPS = B::KPS, WDP = B::WDP, CP = B::CP, KSL = B::KSL;
  static constexpr int NBLK = B::NBLK, KLIVE = B::KLIVE;
  static constexpr bool KHALF = B::KHALF;
  // The transition's hidden width. OpenBind-0 is 2*128*512, i.e. I == 4*C, and every model in the
  // set keeps that ratio; a model that does not simply fails the gate at the call site rather than
  // silently computing the wrong shape.
  static constexpr int I = 4 * C;
  static constexpr int XT = ROWS * WDP * EB;          // gathered tile, as the projection's
  static constexpr int PT = ROWS * CP * 2;            // the WHOLE row now, bf16, not one block
  // GENIE 2026-12-26: ring DEPTH is what this kernel is short of, measured, not aliasing.
  // n=1400, goutwTransK, 1040 calls, identical output md5: NSLOT=3 aliased 4413.67 ms,
  // NSLOT=3 unaliased 4432.35 ms (+0.42%, noise), NSLOT=4 aliased 3228.69 ms. So 3 -> 4 slots
  // is -26.8% and the alias itself costs nothing. The aliased ring is capped at RG*STG*PT/SLOT
  // slots (4 at C=256 RG=2, 3 at C=320 RG=1) because it lives in the dead pair tiles, and the
  // remaining +8.0% against standalone transIn90SRK is that cap.
  //
  // XTRA buys more. The tiles are [XT_0..][PT_0..] and the weights begin immediately after, so
  // slots placed at exactly RG*STG*TILE are CONTIGUOUS with the aliased ones and the flat
  // (gt % NSLOT)*SLOT addressing in the kernel body is unchanged. They cost budget, which is
  // what the spare 62,376 bytes at C=256 are for. NSLOT alone states total depth; ALIASED is
  // how much of it is free, XTRA how much is paid, and SMEM <= 232448 is the referee.
  static constexpr int SLOTB = 16384;                 // one 128k x 128n e4m3 block, width-independent
  static constexpr int ALIASED = TRA ? (RG * STG * PT) / SLOTB : 0;
  static constexpr int XTRA = (TRA && NSLOT > ALIASED) ? NSLOT - ALIASED : 0;
  static constexpr int TILE = XT + PT;
  static constexpr int W_O = RG * STG * TILE + XTRA * SLOTB;   // XTRA ring slots sit between tiles and weights
  static constexpr int WCOL = WRES ? CP : 128;
  static constexpr int WONE = WCOL * WDP * EB;
  static constexpr int WBYTES = WRES ? WONE : RG * WONE;
  // The transition weight ring. A slot is one 128k x 128n e4m3 block = 16,384 bytes WHATEVER C is:
  // LayT3E8's slot is the same size at C == 128. Width does not widen the ring, it only sends the
  // kernel round it more often - k is C instead of 128 and I is 4C instead of 512, so C == 256
  // makes four times as many trips. That granularity being already width-generic is the reason
  // this fusion is a layout problem and not a new weight path.
  static constexpr int SLOT = SLOTB;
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
  // GENIE 2026-12-26: layout is [XT_0..XT_{RG-1}][PT_0..PT_{RG-1}], so every warpgroup's dead
  // pair tile forms ONE contiguous region and the ring spans all of them. NSLOT*SLOT == RG*PT
  // identically, so NSLOT = RG*KC is free at EVERY width and gives RG-1 whole groups of
  // lookahead independent of C. NSLOT=3 gave 0.5 of a group at C=256 and 0 at C=320. #5/8086634602
  static constexpr int TR_O = TRA ? RG * STG * XT : W_O + WBYTES;
  static constexpr int TRBYTES = NSLOT * SLOT;
  static constexpr int F_O = W_O + WBYTES + TRRES;    // per-row LayerNorm moments and the two biases
  static constexpr int FBYTES = 4 * C * 4;
  static constexpr int OB_O = F_O + FBYTES;
  static constexpr int BAR_O = OB_O + CP * 4;
  // ... + 2: rBar, the ring-writable barrier, and xBar, the end-of-row rendezvous.
  static constexpr int SMEM = BAR_O + (RG * STG + 1 + 2 * NSLOT + 2 + (WRES ? 0 : RG)) * 8 + 1024;
  // GENIE 2026-12-26: one extra warpgroup that computes NOTHING. It owns the transition weight
  // ring's TMA issue, exactly as transIn90SRK's does (BIO-RAT #8094455598, WARP #8094512951):
  // 24 registers for it, 240 for each of the RG math warpgroups, so RG*128*240 + 128*24 =
  // 64,512 <= 65,536 at RG == 2. The MATH warp count is unchanged - this is not an occupancy
  // play. It takes the issue work, its integer divides and its tensormap addressing out of the
  // consumers' register footprint and off their critical path, which is what separated the two
  // kernels at 34.9% against 53.6-63.1% of FP8 peak. It costs no shared memory: the producer
  // owns no pair tile and no gathered tile, so RG, and every budget line above, is untouched.
  // Whether the producer is AFFORDABLE, which is not the same as whether it is wanted. The CTA
  // register pool is 65,536. A producer costs 128 threads at 24, and every math thread then wants
  // 240:  RG*128*240 + 128*24  =  64,512 at RG == 2, but 95,232 at RG == 3, which does not exist.
  // Forcing it anyway would drive the C == 128 consumers from their present 168 registers down to
  // 160 - and C == 128 at RG == 3 is the width this fusion already WINS at (-9.6% at n=800). So
  // the producer is taken only where it is free, and the widths that cannot have it are untouched.
  // Affordability is necessary, not sufficient. At RG == 2 the consumers are ALREADY over -
  // REG 255, STACK 24, 28 bytes spilled both ways - so 240 with the issue work and its integer
  // divides removed is the trade actually on offer.
  //
  // GENIE 2026-12-27: RG == 1 (C == 320, NBLK == 3) now has its number. Rebased onto ba044a3c and
  // compiled with -Xptxas -v, that instantiation reports REG 255, a 528-byte frame and 868/1008
  // bytes spilled - not the 240-vs-255 trade the note here used to weigh, but a kernel a kilobyte
  // a thread over what it can hold. The earlier text said this width "keeps what it has until
  // there is a number saying otherwise"; this is that number.
  //
  // The cap at RG == 1 is the ARCHITECTURAL 255 a thread, not the CTA pool: one math warpgroup
  // plus a 24-register producer is 128*256 + 128*24 = 35,840 of 65,536. So unlike RG == 2 the
  // producer costs the consumers no registers at all here - they keep the hardware maximum and
  // simply stop carrying the TMA issue, the integer divides and the tensormap addressing. That
  // is why MAXNREG is derived rather than fixed at 240: the same expression gives 240 at RG == 2,
  // leaving that width bit-for-bit as it was, and 256 at RG == 1.
  static constexpr int MAXNREG_RAW = (65536 - 128 * 24) / (RG * 128) / 8 * 8;
  static constexpr int MAXNREG = MAXNREG_RAW > 256 ? 256 : MAXNREG_RAW;
  static constexpr bool PROD = (RG <= 2) && ((RG * 128 * MAXNREG + 128 * 24) <= 65536);
  static constexpr int NPROD = PROD ? 128 : 0;
  static constexpr int NTHR = RG * 128 + NPROD;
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
  // The ring is one flat array spanning [aliased pair tiles][XTRA budgeted slots], so the
  // aliased part must be a whole number of slots or the two halves would not abut.
  static_assert(!TRA || (RG * STG * PT) % SLOT == 0,
                "LayWT: the pair tiles are not a whole number of ring slots - the ring would not abut");
  static_assert(!TRA || NSLOT >= ALIASED,
                "LayWT: NSLOT below the free aliased depth throws away slots that cost nothing");
  static_assert(I % 128 == 0, "LayWT: the hidden width is a whole number of 128-column blocks");
  static_assert(ROWS == 64, "LayWT: 64-row tiles, as goutw90K");
};
// The budget arithmetic, checked by the compiler rather than by me - by hand I had RG=3 closing
// twice, and it does not.
static_assert(LayWT<__nv_fp8_e4m3, 256, 256, 64, 2, 1, 3, true>::SMEM <= 232448, "fused 256 RG=2 NSLOT=3");
static_assert(LayWT<__nv_fp8_e4m3, 256, 256, 64, 2, 1, 4, true, true, false>::SMEM > 232448, "NSLOT=4 unexpectedly fits");
static_assert(LayWT<__nv_fp8_e4m3, 256, 256, 64, 3, 1, 1, true, true, false>::SMEM > 232448, "RG=3 unexpectedly fits");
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
// GENIE Stage 2: plain arrive, no transaction count. atomatt90.cuh gives barInit/barExpect/
// barWait but no barArrive, and goutw90_tu.cu does not include flash90_kern.cuh, so the
// same one-line idiom as flash90_kern.cuh:98 is repeated here rather than cross-included.
__device__ __forceinline__ void barArriveE(uint64_t* b) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n"
               :: "r"((uint32_t)__cvta_generic_to_shared(b)) : "memory");
}
template <class OT, int C, int WD, int ROWS, int RG, int STG, int NSLOT, int STOP = 0, bool WRES = true,
          bool TRA = false>
__global__ void __launch_bounds__(LayWT<OT, C, WD, ROWS, RG, STG, NSLOT, true, WRES, true, TRA>::NTHR, 1) goutwTransK(const __grid_constant__ ParamsT p) {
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
  // GENIE Stage 2: the matching EMPTY barrier per slot. A warpgroup that has finished
  // reading slot s arrives here; the issuer waits on it before refilling s. This is what
  // the second CTA-wide __syncthreads() used to do, except it no longer stops the OTHER
  // warpgroups. L::SMEM already reserves 2*NSLOT barriers, so these are free.
  uint64_t* eBar = tBar + NSLOT;
  // GENIE 2026-12-26: "the ring may be written". Under TRA the ring IS warpgroup 0's pair tile,
  // so the producer may not touch it until every consumer has finished the fold that reads sP,
  // and not before the previous row's epilogue has written sP back and stored it. One arrival
  // per consumer warpgroup per tile row; the producer waits once per row. This replaces the
  // `if constexpr (TRA) __syncthreads()` that used to stand in the same place, which a producer
  // that has left the CTA-wide barrier set can no longer take part in.
  uint64_t* rBar = eBar + NSLOT;
  // GENIE 2026-12-26, after BIO-RAT #8094799469 and WARP #8094804572: the REVERSE WAR edge.
  // Under TRA the ring's bytes are the consumers' pair tiles, and at NSLOT == 4 the ring is
  // 4*16,384 = 65,536 while one pair tile is 64*256*2 = 32,768 - so the ring spans RG*PT, i.e.
  // EVERY consumer's pair tile, not just warpgroup 0's. If one warpgroup finished row t's
  // epilogue and looped round to TMA its next pair tile in, it would overwrite ring bytes
  // another warpgroup was still draining its last W2 wgmma out of. The CTA __syncthreads()
  // used to cover this; the producer cannot take part in one, so it becomes an mbarrier.
  // All RG consumers arrive at the end of a row, and all RG wait before the next row's load.
  uint64_t* xBar = rBar + 1;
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
#pragma unroll
    for (int sB = 0; sB < NSLOT; ++sB) barInit(eBar + sB, RG);   // one arrival per warpgroup
    barInit(rBar, RG);
    barInit(xBar, RG);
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
  // ---- the TMA producer warpgroup ------------------------------------------------------
  //
  // It streams the ENTIRE transition weight tile stream, for every tile row this CTA will run,
  // and then leaves. Nothing in that stream depends on a LayerNorm, a SwiGLU or an accumulator -
  // mw1 at (kc, side*I + hb*128) and mw2 at (hb*128, ob) are pure functions of the tile index -
  // so the only things that can hold it up are the ring being full (eBar) and, under TRA, the
  // ring's bytes still being somebody's pair tile (rBar).
  //
  // gt is monotonic across tile rows. That is the whole reason the per-row re-arm disappears:
  // a slot's phase is (gt / NSLOT) & 1 for the lifetime of the kernel and is never reset, so
  // KITE's "re-arming is exact for ANY iDim" (#5/8086600572) is got for free by arithmetic
  // instead of by two CTA barriers a tile row.
  if constexpr (L::PROD) if (wg == RG) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if (wiw == 0 && lane == 0) {
      const int Ip = p.iDim ? p.iDim : 4 * C;
      const int HBp = Ip / 128, KCp = L::CP / 128;
      const int TPHp = 2 * KCp + L::NBLK, TTOTp = HBp * TPHp;
      const int strideP = (int)gridDim.x * RG;
      // warpgroup 0 has the smallest `first`, so its nIter is the largest: it is the number of
      // tile rows the CTA runs, and every consumer marches to it (dry tail below).
      const int firstP = (int)blockIdx.x * RG;
      const int nIterP = firstP < p.tiles ? (p.tiles - firstP + strideP - 1) / strideP : 0;
      uint8_t* sTrP = smem + L::TR_O;
      long long gt = 0;
      uint32_t rph = 0;
      for (int k = 0; k < nIterP; ++k) {
        barWait(rBar, rph & 1); ++rph;          // the ring's bytes are ours again
        for (int t = 0; t < TTOTp; ++t, ++gt) {
          const int sS = (int)(gt % NSLOT), u = (int)(gt / NSLOT);
          if (u) barWait(eBar + sS, (uint32_t)((u - 1) & 1));   // drained by every consumer
          const int hbi = t / TPHp, r = t - hbi * TPHp;
          barExpect(tBar + sS, L::SLOT);
          if (r < 2 * KCp) {
            const int side = r / KCp, kc = r - side * KCp;
            tma3(su(sTrP) + sS * L::SLOT, &p.mw1, tBar + sS, kc * 128, side * Ip + hbi * 128);
          } else {
            const int ob = r - 2 * KCp;
            tma3(su(sTrP) + sS * L::SLOT, &p.mw2, tBar + sS, hbi * 128, ob * 128);
          }
        }
      }
    }
    return;
  }
  // Literal per case rather than an operand: setmaxnreg takes an immediate. RG == 2 -> 240 (what
  // it has always been), RG == 1 -> 256, the hardware maximum, because the pool is nearly empty.
  if constexpr (L::PROD) {
    if constexpr (L::MAXNREG >= 256) asm volatile("setmaxnreg.inc.sync.aligned.u32 256;\n" ::: "memory");
    else                             asm volatile("setmaxnreg.inc.sync.aligned.u32 240;\n" ::: "memory");
  }

  if constexpr (WRES) barWait(wBar, 0);

  const int stride = (int)gridDim.x * RG, first = (int)blockIdx.x * RG + wg;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
  const bool issuer = wiw == 0 && lane == 0;
  // [XT_0..XT_{RG-1}][PT_0..PT_{RG-1}]: gathered tiles first, then the pair tiles, so the pair
  // tiles are contiguous and the aliased ring addresses them as one flat array of SLOTs.
  uint8_t* st = smem + (size_t)wg * L::XT;
  uint8_t* sP = smem + (size_t)(RG * STG) * L::XT + (size_t)wg * L::PT;   // NBLK blocks of 16,384
  uint8_t* sWg = sW + (WRES ? 0 : wg * L::WONE); // blocked: this warpgroup's own output-weight block
  uint32_t wphase = 0;
  float* mo = sMo + wg * ROWS * 2;
  uint32_t phase = 0, xph = 0;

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
    // Warpgroup-local, not CTA-wide. The rows being published here are this warpgroup's own:
    // they overlay ITS gathered tile at smem + wg*L::XT, and the moments they were built from
    // are its own slice of sMo. BIO-RAT's hazard (#8083050834) is between the WARPS of one
    // warpgroup, which is exactly what barrier 1+wg covers - and a CTA-wide barrier here would
    // now deadlock against a producer warpgroup that is parked on rBar.
    barSync(1 + wg);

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
    // The fold above was the last reader of sP, and under TRA sP IS the ring. Tell the producer
    // the bytes are free; it has been waiting here since it finished the previous row.
    if (issuer) barArriveE(rBar);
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
    // The consumer no longer issues anything: the producer warpgroup has been streaming this
    // row's tiles since it cleared rBar. What is left is the three readers, all of them indexed
    // by gt0 + t, the MONOTONIC tile number, so that a slot's phase is never reset.
    const long long gt0 = (long long)k * TTOT;
    auto waitTile = [&](int t) { const long long G = gt0 + t;
                                 barWait(tBar + (int)(G % NSLOT), (uint32_t)((G / NSLOT) & 1)); };
    auto slotOf   = [&](int t) { return su(sTr) + (int)((gt0 + t) % NSLOT) * L::SLOT; };
    // "this warpgroup is done reading slot t". The RG-th arrival frees it for the producer.
    auto doneTile = [&](int t) { barArriveE(eBar + (int)((gt0 + t) % NSLOT)); };
    // KITE's re-arm (#5/8086600572) is gone, and with it the two CTA barriers a tile row it
    // cost. It existed because tcur restarted at 0 every row, so a slot's use count - and hence
    // its phase - depended on whether TTOT happened to be a multiple of NSLOT (iDim 768 -> 9
    // uses, every phase inverted on row two; 640 -> 8/8/7/7). gt0 + t never restarts, so the
    // phase is exact for ANY iDim by arithmetic. Nothing is re-armed and nothing is prefilled.
    int tcur = 0;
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
        barSync(1 + wg);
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
        // GENIE Stage 2: no CTA-wide barrier here. This warpgroup is done with its KC slots;
        // say so and keep going. The issuer blocks on eBar instead of on all of us.
        if (issuer)
#pragma unroll
          for (int kc = 0; kc < KC; ++kc) doneTile(tcur + kc);
        tcur += KC;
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
      barSync(1 + wg);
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
      if (issuer)
#pragma unroll
        for (int ob = 0; ob < L::NBLK; ++ob) doneTile(tcur + ob);
      tcur += L::NBLK;
    }

    // ---- the cross-group drain -----------------------------------------------------------
    //
    // WARP, #8095136972: "if the epilogue stages its bulk store inside either aliased sP tile,
    // the cross-group drain must precede that staging too." It does. The epilogue below writes
    // acc back over sP, and under TRA sP IS the weight ring - the ring is NSLOT*SLOT = 65,536
    // bytes at C == 256 against a 32,768-byte pair tile, so it spans RG*PT and every consumer's
    // sP is ring. So this warpgroup staging its own epilogue can land on bytes ANOTHER
    // warpgroup's last W2 wgmma is still reading.
    //
    // I had this rendezvous after the bulk store, where it ordered nothing that was not already
    // ordered. Here, between the last wgmma of the hidden loop and the first byte of the
    // epilogue, it is the only barrier that covers the hazard - and having it here is also what
    // lets the gate before the next row's pair-in TMA disappear, since the epilogue and its
    // store are between the two and are warpgroup-ordered already.
    //
    // barSync first: all four warps must be past their own wgWait0 before the elected thread
    // arrives for the group (BIO-RAT, #8095118115). barInit(xBar, RG) depends on that pairing.
    if constexpr (TRA) {
      barSync(1 + wg);
      if (issuer) barArriveE(xBar);
      barWait(xBar, xph & 1); ++xph;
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
  // ---- the dry tail ---------------------------------------------------------------------
  //
  // nIter is not the same for every warpgroup: first = blockIdx.x*RG + wg, so warpgroup 0 can
  // own one more tile row than warpgroup RG-1. eBar and rBar are initialised to RG arrivals, so
  // a warpgroup that simply stopped would leave the producer waiting for an arrival that is
  // never coming. It therefore keeps releasing - and nothing else - for the rows it does not
  // own. WARP, #8094512951: "both release even on a dry tail."
  //
  // Arriving early is safe and needs no ordering: an mbarrier counts arrivals, so a warpgroup
  // that runs its whole tail at once simply banks its releases ahead of the rows they belong to.
  {
    const int firstMax = (int)blockIdx.x * RG;
    const int nIterMax = firstMax < p.tiles ? (p.tiles - firstMax + stride - 1) / stride : 0;
    const int Id = p.iDim ? p.iDim : 4 * C;
    const int HBd = Id / 128, KCd = L::CP / 128;
    const int TPHd = 2 * KCd + L::NBLK, TTOTd = HBd * TPHd;
    for (int k = nIter; k < nIterMax; ++k) {
      if (issuer) barArriveE(rBar);
      long long gt = (long long)k * TTOTd;
      for (int hb = 0; hb < HBd; ++hb) {
        for (int grp = 0; grp < 3; ++grp) {           // gate, up, then the W2 group
          const int cnt = (grp < 2) ? KCd : L::NBLK;
          // WARP #8094804572: a dry group is still a PACE SETTER. It may not fire consecutive
          // eBar arrivals for one slot without waiting on that slot's full phase in between -
          // PTX requires a successful wait on a completed phase before the next phase's first
          // arrival, and a group that banked its releases could lap a live reader and let the
          // producer refill a slot somebody was still in. So it waits exactly as a real
          // consumer waits, and only then releases. It does no math; it keeps time.
          if (issuer)
            for (int i = 0; i < cnt; ++i) {
              const long long G = gt + i;
              barWait(tBar + (int)(G % NSLOT), (uint32_t)((G / NSLOT) & 1));
              barArriveE(eBar + (int)(G % NSLOT));
            }
          gt += cnt;
        }
      }
      // the same rendezvous, in the same position in the sequence, for a row it does not own
      if constexpr (TRA) {
        if (issuer) barArriveE(xBar);
        barWait(xBar, xph & 1); ++xph;
      }
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}

}  // namespace goutw90
#endif
