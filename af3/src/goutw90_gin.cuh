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
  static constexpr int G_O = B::SMEM;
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

  // Reported, not used, so a probe can print what a shape would actually get.
  static constexpr int FREE_SLOTS = ALIASED;
  static constexpr int PAID_SLOTS = XTRA;
};

}  // namespace goutw90
