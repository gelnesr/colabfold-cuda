// goutw90_gin.cuh - STAGE 2 of the wide fused pairformer block: the layout for folding the COLUMN
// projection into the wide row projection, so `ginw90::ginw90ManyK` stops being a separate launch.
//
// Split out of goutw90.cuh for the same reason goutw90_kern.cuh was: iterating costs a ~40-second
// rebuild of goutw90_tu.cu instead of every unit that reaches fusedtriangle.cuh. The shipped
// `LayW` is not touched by this file, so a mistake here cannot reach a working kernel.
//
// ---------------------------------------------------------------------------------------------
// WHY THIS FUSION, AND WHAT IT IS WORTH
//
// Measured on Mol-1 with --fp8 --approx, one profiled fold a length, before any of this was
// written (the ceiling-before-kernel rule):
//
//            n=600                                  n=1000
//   ginw90ManyK<320>  706.40 ms  12.4%  1600     1902.26 ms  12.1%  1600
//   ginw90ManyK<448>              2.2%   175                  2.1%   175
//   goutw90K<320>     361.69 ms   6.3%  1600      969.64 ms   6.2%  1600
//   trunk                      5228.8 ms                   14604.2 ms
//
// So the column projection is ~14% of the trunk and the ceiling for removing its launch entirely.
// The call counts are the structural point: 1600 column calls against 1600 row calls, one to one.
// Every column projection has a row projection it could ride along with, which is exactly the
// pairing gout90::FUSE_GIN exploits at C == 128.
//
// ---------------------------------------------------------------------------------------------
// WHY THE OBVIOUS LAYOUT WOULD REPEAT STAGE 1'S MISTAKE
//
// The wide row projection already costs 215,280 B at 320 (RG=4, WBUF=1), 215,552 at 384, 215,808
// at 448 and 216,064 at 512, against a 232,448 B budget. Folding a streamed weight ring into what
// is left:
//
//   320  margin 17,168 -> ONE 16,384 B slot, 784 bytes over
//   384  margin 16,896 -> ONE slot
//   448  margin 16,640 -> ONE slot
//   512  margin 16,384 -> ONE slot, and not one byte spare
//
// One slot is a ring the producer can never run ahead of. That is precisely the configuration
// that cost stage 1 (the fused transition) +12.12% at this width: NSLOT == NBLK == 3 at C=320 is
// zero groups of lookahead, and no amount of tuning inside the kernel recovers it. Building the
// naive fold would have reproduced that result three days from now.
//
// ---------------------------------------------------------------------------------------------
// WHAT MAKES IT FIT: PT IS ONE SLOT, AND IT IS DEAD IN THE RIGHT WINDOW
//
// LayW::PT is ROWS * 128 * 2 = 16,384 bytes - one column block's pair rows, bf16. That is the
// SAME size as a weight slot, at every width, because both are "one 128-column block of 64 rows"
// and neither widens with C. So RG * STG pair tiles are exactly RG * STG slots:
//
//   RG=4 STG=1   65,536 B   4 slots      (320, 384)
//   RG=3 STG=1   49,152 B   3 slots      (448, 512)
//
// and the pair tile is dead across exactly the window the gin MMAs need it for: the fold at the
// end of the row pass consumes the bf16 residual out of the pair tile into the accumulator, and
// the epilogue writes the accumulator back over those same bytes. Nothing reads them in between.
// That is the same dead window LayWT::TRA aliases the transition ring into, and it is the reason
// stage 1's ring could be deepened for forty-eight bytes.
//
// So GRA (gin-ring aliased) buys 3 or 4 slots where the budget alone buys 1.
//
// CORRECTNESS NOTE, inherited from stage 1 and not to be rediscovered: aliasing the ring over the
// pair tile means the ring overlaps bytes the epilogue writes. The handshake before the epilogue
// must be a CONSUMERS-ONLY rendezvous, never a full CTA sync, because a full CTA sync deadlocks
// against a warp-specialised producer that has already left the loop. That exact mistake hung the
// transition kernel at C == 128 (KITE, issue 8 #8120955583), and the shape of it is identical here.
#pragma once

namespace goutw90 {

// The fused row+column layout. Every field the row half needs comes from B, the shipped LayW, so
// this cannot drift from the kernel that is actually running; only the gin ring is new.
//
// GNSLOT  total ring depth, in 16,384-byte slots.
// GRA     put the ring in the dead pair tiles (free) instead of in fresh budget (paid).
// CHECK   false instantiates the layout for its SIZE alone, so a probe may ask whether a shape
//         fits without the class refusing to exist first - LayWT's convention, same reason.
template <class OT, int C, int WD, int ROWS, int RG, int STG, int GNSLOT,
          bool WRES = false, int WBUF = 1, int KSP = 1, bool GRA = true, bool CHECK = true>
struct LayWG {
  // WBUF and KSP spelled out rather than defaulted, because LayW's parameter list grew upstream
  // and a positional argument that still compiles is not the same as one that still means what it
  // did. CHECK is passed false: this layout does its OWN budget assertion below, over a total the
  // row half alone does not know about.
  using B = LayW<OT, C, WD, ROWS, RG, STG, WRES, WBUF, KSP, false>;

  static constexpr int PT    = B::PT;        // 16,384 at every width: one column block, 64 rows, bf16
  static constexpr int GSLOT = 16384;        // one 128k x 128n e4m3 weight block - width-independent,
                                             // exactly as LayWT::SLOT is. Width does not widen the
                                             // ring; it only sends the kernel round it more often.
  static_assert(PT == GSLOT, "goutw90_gin: the pair tile is no longer one ring slot - "
                             "the aliasing below assumes ROWS*128*2 == 16,384");

  // How much depth the dead pair tiles give away for nothing, and how much is bought.
  static constexpr int ALIASED = GRA ? (RG * STG * PT) / GSLOT : 0;
  static constexpr int XTRA    = (GRA && GNSLOT > ALIASED) ? GNSLOT - ALIASED : 0;
  static constexpr int GRES    = GRA ? XTRA * GSLOT : GNSLOT * GSLOT;   // what the ring costs BUDGET

  // The ring sits immediately after the row half, so the flat (g % GNSLOT) * GSLOT addressing in
  // the kernel body is one base plus an index - the same arithmetic LayWT uses, for the same
  // reason: a slot's phase is then (g / GNSLOT) & 1 for the lifetime of the kernel and never has
  // to be re-armed per tile row.
  // ALIGNED, not just "after the row layout". B::SMEM ends with barrier words and a 960-byte
  // alignment pad, so it is an arbitrary byte offset - at C=128/RG=3/STG=2 it is 165,368, which is
  // not even 16-byte aligned. A ring slot placed there is a misaligned cp.async.bulk destination
  // and the kernel dies with `misaligned address`. 128 because that is what the TMA's swizzle
  // wants, not merely the 16 the bulk copy needs.
  //
  // 1024, not 128, and only WHEN NEEDED.
  //
  // 1024 because every aliased slot is 1024-aligned for free - XT and TILE are both multiples of
  // 1024 at every shipped width - so the spill region is the only place a slot can land on a
  // weaker boundary. At C=128 the seventh slot landed on 512 mod 1024 and the kernel died with
  // `misaligned address`. The whole smem block is declared __align__(1024) precisely so the TMA
  // destinations inherit it; a region carved out of it with a 128-byte round-up quietly opts out.
  //
  // Conditional because nothing is placed at G_O at all unless the ring outgrows the aliased
  // region - GRES is 0 otherwise - and a pad for an empty region is not free. Applying the 1024
  // round-up unconditionally cost C=384/RG=2 its ring outright: that shape sits 48 bytes under
  // the 232,448 budget, and a pad it had no use for put it 48 bytes over. Where GRES is 0 the
  // only thing that follows G_O is the barrier array, which needs 8.
  //
  // So the alignment is paid exactly where a slot is addressed from it, and nowhere else.
  static constexpr int G_O = (GRES > 0) ? ((B::SMEM + 1023) & ~1023) : ((B::SMEM + 7) & ~7);
  // Two barriers a slot (filled / drained), plus rBar for "the ring's bytes are ours again" and
  // xBar for the end-of-row rendezvous before the epilogue overwrites the aliased bytes.
  static constexpr int GBAR_O = G_O + GRES;
  static constexpr int SMEM   = GBAR_O + (2 * GNSLOT + 2) * 8;
  static constexpr int NTHR   = B::NTHR + 128;        // + the TMA producer warpgroup

  static_assert(!CHECK || SMEM <= 232448,
                "goutw90_gin: this (C, RG, GNSLOT) does not close - deepen GRA or drop a warpgroup");
  // A ring shallower than the free depth throws away slots that cost nothing, which is never what
  // was meant: LayWT learned this the same way.
  static_assert(!CHECK || !GRA || GNSLOT >= ALIASED,
                "goutw90_gin: GNSLOT below the free aliased depth discards slots that are already paid for");
  // Lookahead is the whole point of the exercise. One slot is what the budget alone affords and
  // is exactly stage 1's zero-lookahead failure; refuse to build it by accident.
  static_assert(!CHECK || GNSLOT >= 2,
                "goutw90_gin: a one-slot ring has no lookahead - that is the configuration that cost stage 1 +12.12%");

  // The consumer register cap, derived rather than chosen - and derived from the CTA's OWN
  // register allocation, not from the SM's 65,536.
  //
  // setmaxnreg REDISTRIBUTES registers inside the block's allocation; it does not draw on the
  // SM's spare. Under __launch_bounds__(NTHR, 1) ptxas gives every thread
  // A = (65536 / NTHR) rounded down to a multiple of 8, so the pool to divide up is NTHR * A,
  // which is strictly less than 65,536 whenever NTHR does not divide it evenly:
  //
  //    RG  NTHR    A   CTA pool    65536-based cap   true cap
  //     1   256  256     65,536          256            256
  //     2   384  168     64,512          240            240
  //     3   512  128     65,536          160            160
  //     4   640   96     61,440          120            112   <- over by one warpgroup
  //     5   768   80     61,440           96             88   <- over by one warpgroup
  //
  // Measured, not reasoned: at RG=5 with the 65,536-based cap of 96, the probe reported
  // `reached the register fork: 0x1f, got registers: 0x15` - all five consumers asked, exactly
  // THREE were served, and the other two parked inside setmaxnreg.inc forever. Three is what the
  // pool predicts: 61,440 - 5*128*80 - 128*24 = 7,168 free, and each warpgroup's 80 -> 96 step
  // costs 128*16 = 2,048, so 7,168 / 2,048 = 3. A request the pool cannot serve does not fail,
  // it blocks, and the CTA hangs with no wrong number anywhere.
  //
  // LayWT::MAXNREG has the 65,536 form. It has never been wrong in practice only because the
  // transition kernel ships at RG=1, where the two agree; stage 2 wants RG=4 and RG=5, where
  // they do not.
  static constexpr int NTHR_ALL = (RG + 1) * 128;             // consumers + the TMA producer
  static constexpr int ALLOC    = (65536 / NTHR_ALL) / 8 * 8; // ptxas's per-thread allocation
  static constexpr int POOL     = NTHR_ALL * ALLOC;           // what setmaxnreg has to divide up
  static constexpr int MAXNREG_RAW = (POOL - 128 * 24) / (RG * 128) / 8 * 8;
  static constexpr int MAXNREG = MAXNREG_RAW > 256 ? 256 : MAXNREG_RAW;
  static constexpr bool PROD = (RG * 128 * MAXNREG + 128 * 24) <= POOL;
  static_assert(!CHECK || MAXNREG >= ALLOC,
                "goutw90_gin: setmaxnreg.inc below the launch allocation is not an increase");

  // ---- where the consumer's e4m3 staging lives -----------------------------------------------
  //
  // Before the projection MMAs, ginw90ManyK stages ROWS x CP bytes of e4m3 per 64-row group - the
  // LayerNormed, packed, swizzled pair rows that become the A operand. Stage 2 has to put that
  // somewhere, and the ring has already taken the pair halves.
  //
  // It goes in the GATHERED half, which is dead the moment the epilogue has consumed it. And the
  // fit is exact rather than lucky: XT is ROWS * WDP and the need is ROWS * CP, and WDP == CP
  // whenever WD == C, because both are that number padded up to a multiple of 128. So at every
  // shape where the reduction width equals the pair width - 256/256, 320/320, 384/384, 512/512 -
  // the dead gathered tile is EXACTLY the staging buffer, to the byte, with nothing left over and
  // nothing borrowed.
  //
  //    C    WD   RG  STG |    XT   dead total   need CP*ROWS*RG   short
  //   128  128    3   2  |  8192       49,152           24,576       0
  //   256  128    5   1  |  8192       40,960           81,920  40,960   <- WD < C
  //   256  256    5   1  | 16384       81,920           81,920       0
  //   256  384    3   1  | 24576       73,728           49,152       0
  //   256  512    2   1  | 32768       65,536           32,768       0
  //   320  320    4   1  | 24576       98,304           98,304       0
  //   384  384    2   1  | 24576       49,152           49,152       0
  //   512  512    3   1  | 32768       98,304           98,304       0
  //
  // Only WD < C comes up short, and there the ring gives slots back: a slot is 16,384 bytes of
  // pair half, and handing GIVEBACK of them to staging still leaves GNSLOT - GIVEBACK of
  // lookahead. At 256/WD=128 that is 5 - 3 = 2, which is the minimum that is not stage 1's
  // zero-lookahead trap.
  static constexpr int XNEED  = B::CP * ROWS;            // staging bytes one warpgroup needs
  static constexpr int XHAVE  = B::XT * STG;           // dead gathered bytes one warpgroup owns
  static constexpr int XSHORT = (XNEED > XHAVE) ? (XNEED - XHAVE) * RG : 0;
  static constexpr int GIVEBACK = (XSHORT + GSLOT - 1) / GSLOT;
  static constexpr int LOOKAHEAD = GNSLOT - GIVEBACK;
  static_assert(!CHECK || LOOKAHEAD >= 2,
                "goutw90_gin: staging ate the ring - fewer than two slots of lookahead left");

  // Reported, not used, so a probe can print what a shape would actually get.
  static constexpr int FREE_SLOTS = ALIASED;
  static constexpr int PAID_SLOTS = XTRA;
  static constexpr int NSLOT      = GNSLOT;
  static constexpr int SLOT       = GSLOT;
  // Where slot s lives. The aliased slots are NOT contiguous: each one is the PAIR half of one
  // tile, so they sit at `s * TILE + XT`, stride TILE, not stride GSLOT. That is the whole of
  // why the `PT == GSLOT` assert above is load-bearing and not decoration - a pair half that
  // were any other size would leave a slot straddling two tiles, and the TMA would write across
  // a gathered tile that a consumer is still reading its A operand out of.
  // Checked rather than trusted: both arms of slot() must land on 1024 at every shape.
  static_assert(!CHECK || B::XT % 1024 == 0, "goutw90_gin: the gathered tile is not 1024-aligned, so the aliased slots are not either");
  static_assert(!CHECK || B::TILE % 1024 == 0, "goutw90_gin: the tile stride is not 1024-aligned");
  static_assert(!CHECK || GRES == 0 || G_O % 1024 == 0,
                "goutw90_gin: the spill region is not 1024-aligned");

  static __device__ __forceinline__ unsigned char* slot(unsigned char* smem, int s) {
    return (GRA && s < ALIASED) ? smem + s * B::TILE + B::XT
                                : smem + G_O + (s - (GRA ? ALIASED : 0)) * GSLOT;
  }
};


// Barrier helpers, local to this header on purpose. The goutw90 kernels reach for the ones that
// happen to be visible at their instantiation point, which works only because nvcc defers lookup
// inside kernel templates; a member function of a class template does not get that latitude, and
// the first build of this file failed on exactly that. Spelling the three instructions out here
// costs nothing and makes the header includable at any point in the TU.
__device__ __forceinline__ void gbInit(uint64_t* b, uint32_t n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"((uint32_t)__cvta_generic_to_shared(b)), "r"(n) : "memory");
}
// NOTE the name. This ARRIVES as well as declaring the byte count: `mbarrier.arrive.expect_tx`,
// not a bare `mbarrier.expect_tx`. A full barrier is initialised with an arrival count of 1, and
// that one arrival is this instruction - the TMA completion supplies the transaction bytes but
// arrives for nobody. Using the bare form left every `full[s]` one arrival short and the probe
// hung on its first case, with the producer happily issuing copies into a ring no consumer could
// ever see completed. th16::barExpect and atomatt90::barExpect are both the arriving form; the
// name they carry is what made it easy to get wrong.
__device__ __forceinline__ void gbArriveExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n.reg .b64 st;\nmbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" ::"r"(
                   (uint32_t)__cvta_generic_to_shared(b)), "r"(bytes) : "memory");
}
// The predicate-loop form, not a `bra` to a fixed label: two inlined copies in one function would
// define the same label twice.
__device__ __forceinline__ void gbWait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"((uint32_t)__cvta_generic_to_shared(b)), "r"(phase) : "memory");
}
__device__ __forceinline__ void gbArrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"((uint32_t)__cvta_generic_to_shared(b)) : "memory");
}

// ---------------------------------------------------------------------------------------------
// GinRing - the ring's barriers, and the producer skeleton that drives them.
//
// This is goutwTransK's producer, lifted out so stage 2 does not re-derive a topology that took
// three reviews to get right (KITE #8120955583 on the hang, BIO-RAT #8095118115 on the barSync
// that must precede the elected arrival, WARP #8094804572 on the reverse WAR edge). The shape it
// encodes, verbatim from the transition:
//
//   * `gt` is MONOTONIC ACROSS TILE ROWS. Slot = gt % NSLOT, phase = (gt / NSLOT) & 1, never
//     reset. That is what removes the per-row re-arm, and it is exact for any tile count.
//   * A slot is refilled only after EVERY consumer has arrived on its empty barrier, so eBar is
//     initialised to RG arrivals and the producer waits on phase ((u - 1) & 1).
//   * Under aliasing the ring IS the consumers' pair tiles, so two extra edges are needed:
//     rBar  - the producer may not touch the ring until the previous row's epilogue has written
//             every pair tile back (forward WAR), and
//     xBar  - no consumer may load its NEXT pair tile until every consumer has finished draining
//             this row's ring (reverse WAR). The ring spans RG*STG tiles, i.e. every warpgroup's
//             pair half, so this is not warpgroup-local and cannot be a barSync.
//   * The handshake before the epilogue is a CONSUMERS-ONLY rendezvous. A full CTA __syncthreads
//     deadlocks against a warp-specialised producer that has already returned - that is exactly
//     what hung the transition at C == 128.
//
// A consumer never calls into the producer path and vice versa; every barrier below has its
// arrival sites and its wait sites gated by the SAME condition, which is the invariant to check
// when this is next changed.
template <class L>
struct GinRing {
  static constexpr int NSLOT = L::NSLOT;
  uint64_t *full, *empty, *rBar, *xBar;

  __device__ __forceinline__ explicit GinRing(unsigned char* smem)
      : full(reinterpret_cast<uint64_t*>(smem + L::GBAR_O)),
        empty(full + NSLOT), rBar(empty + NSLOT), xBar(rBar + 1) {}

  // tid == 0 only, before the __syncthreads that publishes the init.
  __device__ __forceinline__ void init(int RG) const {
#pragma unroll
    for (int s = 0; s < NSLOT; ++s) gbInit(full + s, 1);     // one TMA completes it
#pragma unroll
    for (int s = 0; s < NSLOT; ++s) gbInit(empty + s, RG);   // one arrival per consumer
    gbInit(rBar, RG);
    gbInit(xBar, RG);
  }
};

// The producer loop. `fill(dst, t)` issues the TMAs for tile `t` of a row into `dst`; it must
// deposit exactly L::SLOT bytes, which is what barExpect is told. `nRow` is the number of tile
// rows THIS CTA runs - warpgroup 0's nIter, because it has the smallest `first` and therefore the
// largest count, and every consumer marches to it (the dry tail).
//
// Call from the elected lane of the producer warpgroup only.
template <class L, class F>
__device__ __forceinline__ void ginProduce(unsigned char* smem, const GinRing<L>& r, int nRow,
                                           int nTile, F&& fill) {
  constexpr int NSLOT = L::NSLOT;
  long long gt = 0;
  uint32_t rph = 0;
  for (int k = 0; k < nRow; ++k) {
    gbWait(r.rBar, rph & 1); ++rph;            // the ring's bytes are ours again
    for (int t = 0; t < nTile; ++t, ++gt) {
      const int s = (int)(gt % NSLOT), u = (int)(gt / NSLOT);
      if (u) gbWait(r.empty + s, (uint32_t)((u - 1) & 1));   // drained by every consumer
      gbArriveExpect(r.full + s, L::SLOT);
      fill(L::slot(smem, s), r.full + s, t);
    }
  }
}

}  // namespace goutw90
