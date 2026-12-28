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
// WHAT MAKES IT FIT: THE WHOLE TILE REGION IS DEAD, BUT ONLY AFTER THE COLUMN LOOP
//
// An earlier revision of this header aliased the ring onto LayW::PT (the pair half of each tile)
// and staged the e4m3 A operand in LayW::XT (the gathered half), on the theory that each was dead
// in a window the other was not. That theory was WRONG and the probe could not catch it, because
// the probe drives the ring with no tiles in use. Inside goutw90K's `nbi` loop over the CP/128
// column blocks, `desc(su(st))` is the MMA A operand on EVERY block and `sP` is TMA-loaded at the
// top and stored at the bottom of EVERY block. Both halves are live for the whole loop. Aliasing
// either one during it corrupts the row half.
//
// WARP's correction (issue 8 #8124062605) is that the TIMING was the bug, not the layout. Defer
// the first gin weight TMA until outside the `nbi` loop - after the final store's
// `wait_group.read 0` and the warpgroup sync - and the ENTIRE contiguous `RG * STG * TILE` is
// dead, both halves, with nothing to interleave around:
//
//    C    WD   RG  STG |     DEAD   staging RG*ROWS*CP   left for the ring   slots
//   128  128    3   2  |  147,456             24,576             122,880       7
//   256  128    5   1  |  122,880             81,920              40,960       2
//   256  256    5   1  |  163,840             81,920              81,920       5
//   256  384    3   1  |  122,880             49,152              73,728       4
//   256  512    2   1  |   98,304             32,768              65,536       4
//   320  320    4   1  |  163,840             81,920              81,920       5
//   384  384    2   1  |   81,920             49,152              32,768       2
//   512  512    3   1  |  147,456             98,304              49,152       3
//
// Every shape affords a two-slot ring out of dead bytes alone, 384 exactly so (WARP predicted
// "two 16,384 B slots fit" at 384 RG1 from the same arithmetic). Nothing about the ring or the
// staging is charged to the budget, which is why this closes at every width at the warpgroup
// count the row kernel already ships - no RG cut, and no C=384 wall.
//
// What IS charged to the budget: the streamed H and B vectors and the per-block row means. Those
// are per OUTPUT column and there are 4C of them, so holding them resident costs 8,192 B at 256
// rising to 32,768 at 512 - enough to lose C=512 RG=3 on its own. They are read only in the
// epilogue of the output block being finished, so one block's worth rides with each weight slot:
// GNSLOT * ((NBLK-1)*128 + 128) * 4, which is 3,072 B at 384 and 4,096 at 512.
//
// The gout weights at [W_O, OB_O) are NOT in the dead pool. They persist across tile rows - that
// is what WRES and WBUF are for - so reusing them would break the next row, and WARP's "keep
// WRES/BOUS weights intact" is exactly that point.
//
// THE PRICE, both named by WARP: a cold ring fill per tile row, since no gin work overlaps the
// gout tail any more; and a CTA handoff with proxy ordering in both directions, the producer
// included, with uniform nLoop and dry arrivals at RG > 1.
//
// ---------------------------------------------------------------------------------------------
// THE READ-BEFORE-WRITE HAZARD: THE DESTINATIONS ARE DISJOINT, THE SOURCES ARE NOT
//
// WARP, issue 8 #8124573341. The ring and the packed last blocks are laid out disjointly from one
// another, and a static_assert below holds that. It is not the dangerous overlap. The dangerous
// one is that both of them land on top of SOME warpgroup's sP - the very bytes a group still has
// to read its own last block out of.
//
// With st = base + wg*TILE and sP = st + XT, at C=384 RG2 NSLOT=4:
//
//   sP(wg=0) = [24,576, 40,960)   overlaps ring slots 1 and 2
//   sP(wg=1) = [65,536, 81,920)   is EXACTLY the packed-last area of BOTH groups
//
// So wg0 writing its packed last block destroys wg1's source before wg1 has read it, and the
// producer refilling slot 1 destroys wg0's. Verified at every shipped shape, not just 384 - 320
// RG3 has sP(wg=0) overlapping both ring slot 1 and its own packed area, and 256/WD128 RG5 has
// four separate collisions. There is no placement that avoids this, because the dead pool IS the
// tile region: every byte of it is some group's st or sP.
//
// THE ORDER IS THEREFORE, AND A PER-WARPGROUP SYNC IS NOT ENOUGH:
//
//   1. every live group reads its final rounded sP and packs it to e4m3 IN REGISTERS
//      (16 u32 a thread: 16,384 B of bf16 becomes 8,192 B of e4m3 over 128 threads)
//   2. ONE CTA-WIDE rendezvous, including dry groups and the producer
//   3. only then may any group store its packed block, and only then may the first weight TMA fly
//
// barSync(1 + wg) after wait_group.read protects a group from itself and from nothing else.
//
// And the packed last block is NOT transient: every output block's MMA reads all NBLK column
// blocks, so it has to survive the whole gin phase alongside the A region. That is what makes the
// ring/packed-last disjointness constraint real rather than a scheduling detail, and it is why
// C=384 RG2 closes at exactly zero spare.
//
// CORRECTNESS NOTE, inherited from stage 1 and not to be rediscovered: the ring overlaps bytes
// the epilogue writes. The handshake before the epilogue must be a CONSUMERS-ONLY rendezvous,
// never a full CTA sync, because a full CTA sync deadlocks against a warp-specialised producer
// that has already left the loop. That exact mistake hung the transition kernel at C == 128
// (KITE, issue 8 #8120955583), and the shape of it is identical here.
#pragma once

namespace goutw90 {

// The fused row+column layout. Every field the row half needs comes from B, the shipped LayW, so
// this cannot drift from the kernel that is actually running; only the gin ring is new.
//
// GNSLOT  total ring depth, in 16,384-byte slots.
// NSLOT values are per-shape; see the table in test_ginring.cu.
// CHECK   false instantiates the layout for its SIZE alone, so a probe may ask whether a shape
//         fits without the class refusing to exist first - LayWT's convention, same reason.
template <class OT, int C, int WD, int ROWS, int RG, int STG, int GNSLOT,
          bool WRES = false, int WBUF = 1, int KSP = 1, bool CHECK = true>
struct LayWG {
  // WBUF and KSP spelled out rather than defaulted, because LayW's parameter list grew upstream
  // and a positional argument that still compiles is not the same as one that still means what it
  // did. LayW takes nine and has no CHECK of its own; the budget assertion below is this layout's,
  // over a total the row half alone does not know about.
  using B = LayW<OT, C, WD, ROWS, RG, STG, WRES, WBUF, KSP>;

  static constexpr int PT    = B::PT;        // 16,384 at every width: one column block, 64 rows, bf16
  static constexpr int GSLOT = 16384;        // one 128k x 128n e4m3 weight block - width-independent,
                                             // exactly as LayWT::SLOT is. Width does not widen the
                                             // ring; it only sends the kernel round it more often.
  static_assert(PT == GSLOT, "goutw90_gin: the pair tile is no longer one ring slot - "
                             "the aliasing below assumes ROWS*128*2 == 16,384");

  // ---- the dead-tile pool: the RING, and only the ring -------------------------------------
  //
  // An earlier revision put the e4m3 staging in here too. WARP (#8124157775) asked where the
  // centred A is actually held, which is the question that settles it: block b's centred rows are
  // produced at nbi == b and the gin MMAs do not read them until after the loop, so they have to
  // survive while st, sP AND the weights are all still live at nbi == b+1. The dead pool is not
  // dead yet at that moment. A gets its own region; only the ring, which nothing touches until
  // the loop is over, comes out of the dead bytes.
  static constexpr int DEAD    = RG * STG * B::TILE;
  static constexpr int MAXSLOT = DEAD / GSLOT;

  static constexpr int NBLK = B::CP / 128;    // column blocks - 1 ONLY at C == 128

  // THE LAST COLUMN BLOCK IS NEVER STAGED. When the nbi loop ends, block NBLK-1's output is still
  // sitting in sP - the pair half is written by the epilogue, TMA'd to global, and then not
  // touched again until the NEXT tile row's nbi == 0. So the last block can be centred and packed
  // straight into the dead pool after the loop, and only NBLK-1 blocks have to survive it.
  //
  // (It is sP, not the accumulator registers. The distinction is not cosmetic: see the e4m3
  // sourcing note below.)
  //
  // At C == 128 that is NBLK-1 == 0 and A VANISHES. Which is the width lock stated exactly:
  // gout90::FUSE_GIN is free at 128 not because 128 is small but because one column block means
  // there is no earlier block to keep. Every wider pair width pays RG*ROWS*(CP-128) bytes for the
  // privilege, and that is what costs three of the eight shapes a warpgroup.
  static constexpr int ASZ = RG * ROWS * (B::CP - 128);

  // ... and where the last block lands once the loop is over: the dead pool, after the ring.
  // ROWS * 128 of e4m3 per warpgroup.
  static constexpr int LAST_O = GNSLOT * GSLOT;
  static constexpr int LASTSZ = RG * ROWS * 128;
  static_assert(!CHECK || LAST_O + LASTSZ <= DEAD,
                "goutw90_gin: the ring plus the last block's packed rows overrun the dead pool");

  // THE e4m3 MUST BE PACKED FROM THE STORED bf16, NOT FROM THE f32 ACCUMULATOR.
  //
  // ginw90ManyK reads this pair back from global, where it is bf16, and LayerNorms what it finds
  // there. Packing the fused A operand from the f32 accumulator instead would LayerNorm values
  // that are half an ulp better than the ones the separate kernel sees, and the fused and unfused
  // paths would disagree on every element for no stated reason. The epilogue's own STATS moments
  // already take this care - they are accumulated from the rounded bf16 actually stored, not from
  // the accumulator - and this is the same requirement for the same reason.
  //
  // So the centring reads sP after the store, costing an extra smem read of 16,384 B a block, and
  // the fusion stays bit-comparable against the unfused arm.

  // H and B are per-LAYER constants - they depend on the weights, gamma and beta and on nothing
  // in the data - so they are precomputed once and streamed a block at a time with the weight
  // slot they belong to, rather than held resident for all 4C output columns.
  //
  //    colsum_b[j] = sum_{c in b} gamma_c W[c][j]        NBLK blocks of 128
  //    G[j]        = sum_b colsum_b[j]
  //    H_b[j]      = colsum_b[j] - (n_b/C) G[j]          sum_b H_b == 0
  //    B[j]        = sum_c beta_c W[c][j]                one block of 128
  //
  // NBLK + 1, not NBLK: the bias block is a separate reduction over all C, not one of the
  // per-block column sums.
  static constexpr int NQ = 4 * C, NB = NQ / 128;   // the column gin's QKVG output: NB blocks of 128
  static constexpr int STB    = RG * 2 * 8192;      // the epilogue's two 8 KB staging buffers, a warpgroup
  static constexpr int MEANS  = RG * ROWS * NBLK * 4;           // per-row, per-block mean m_b
  // ... and the per-row, per-block power-of-two scale that the drain multiplies back in. These
  // live in shared memory rather than in registers for one specific reason: they are indexed by
  // the column block, which BOUS makes a RUNTIME value, and a register array under a runtime
  // index is local memory. Holding them per thread would buy a spill per block, not save a store.
  static constexpr int SCALES = RG * ROWS * NBLK * 4;

  // B::SMEM ends in barrier words and a 960-byte pad - 165,368 at C=128/RG=3/STG=2, not even
  // 16-byte aligned - so everything after it is rounded up explicitly. 1024 rather than the 16 a
  // bulk copy needs, because A is an MMA operand read through a swizzled descriptor and the whole
  // smem block is declared __align__(1024) precisely so its TMA destinations inherit that.
  static constexpr int A_O    = (B::SMEM + 1023) & ~1023;
  static constexpr int ST_O   = A_O + ASZ;
  static constexpr int M_O    = ST_O + STB;
  static constexpr int S_O    = M_O + MEANS;
  static constexpr int RS_O   = S_O + SCALES;              // per-key 1/sigma, RG * ROWS floats
  static constexpr int GBAR_O = RS_O + RG * ROWS * 4;
  // the mean-correction table, held for the whole kernel: [NBLK + 1][NQ + 16] floats, transposed
  // from launchGinHB's [NQ + 16][NBLK + 1] so a thread's two adjacent columns are one 8-byte load
  static constexpr int HBC    = NQ + 16;
  static constexpr int HBS_O  = (GBAR_O + (2 * GNSLOT + 2 + 4) * 8 + 15) & ~15;
  static constexpr int SMEM   = HBS_O + HBC * (NBLK + 1) * 4;
  static __device__ __forceinline__ float* hbs(unsigned char* smem) { return (float*)(smem + HBS_O); }
  static constexpr int NTHR   = B::NTHR + 128;        // + the TMA producer warpgroup

  // ASZ is RG*ROWS*(CP-128) with CP a multiple of 128, so it is a multiple of 64*128 = 8,192 and
  // G_O inherits A_O's alignment rather than needing its own round-up.
  static_assert(ASZ % 1024 == 0, "goutw90_gin: the A region is not a whole number of 1024-byte units");

  static_assert(!CHECK || SMEM <= 232448,
                "goutw90_gin: this (C, RG, GNSLOT) does not close");
  // The ring must come out of dead bytes. If it does not fit there the fusion is not free any
  // more and the shape wants rethinking, not a quiet spill into budget.
  static_assert(!CHECK || GNSLOT <= MAXSLOT,
                "goutw90_gin: the ring does not fit in the dead tile pool");
  // Lookahead is the whole point of the exercise. One slot is a ring the producer can never run
  // ahead of, which is exactly the configuration that cost stage 1 +12.12% at this width.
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

  // Reported, not used, so a probe can print what a shape would actually get.
  static constexpr int NSLOT = GNSLOT;
  static constexpr int SLOT  = GSLOT;

  // Warpgroup wg's centred e4m3 A operand, blocks 0 .. NBLK-2. Block NBLK-1 is not here: it comes
  // out of the live accumulators after the loop.
  static __device__ __forceinline__ unsigned char* aStage(unsigned char* smem, int wg) {
    return smem + A_O + wg * ROWS * (B::CP - 128);
  }
  // Ring slot i: one 128k x 128n e4m3 weight block, flat stride, entirely inside the dead pool.
  static __device__ __forceinline__ unsigned char* slot(unsigned char* smem, int i) {
    return smem + i * GSLOT;
  }
  // The H and B columns riding with slot i: (NBLK-1) blocks of H then one of B, 128 floats each.
  static __device__ __forceinline__ unsigned char* stage(unsigned char* smem, int wg) {
    return smem + ST_O + wg * 2 * 8192;
  }
  // Row means, [wg*ROWS + r] * NBLK + b.
  static __device__ __forceinline__ float* means(unsigned char* smem) {
    return (float*)(smem + M_O);
  }
  // Row scales, same indexing as means: [wg*ROWS + r] * NBLK + b.
  static __device__ __forceinline__ float* rss(unsigned char* smem) { return (float*)(smem + RS_O); }
  static __device__ __forceinline__ float* scales(unsigned char* smem) {
    return (float*)(smem + S_O);
  }
};


// Barrier helpers, local to this header on purpose. The goutw90 kernels reach for the ones that
// happen to be visible at their instantiation point, which works only because nvcc defers lookup
// inside kernel templates; a member function of a class template does not get that latitude, and
// the first build of this file failed on exactly that. Spelling the three instructions out here
// costs nothing and makes the header includable at any point in the TU.
// ===============================================================================================
// THE TRANSPOSE TRAP, and what the shape of phase B has to be. (WARP #8125477058, KITE #8125446285)
//
// This is recorded here rather than in a note somewhere because it is the one thing that will
// silently produce a plausible wrong answer rather than a crash or a visible error.
//
// pairtrack calls the row pass and then the column pass. Today's goutw90K with gp.tr == false
// owns ONE i and 64 consecutive j. The packed gin the next pass consumes needs the opposite:
// 64 i at ONE j, addressed as tok*n + prow. The gin projection itself does not care -- it is
// elementwise in (i, j) and mixes only channels, so any 64 pair elements may be the MMA's M
// dimension and the arithmetic is identical. What cares is WHERE the results land. Packing this
// producer's tile as a column tile exchanges the two axes and does so silently, even at n = 640
// where the two have the same extent and no bounds check can notice.
//
// KITE put a number on the scatter that the naive version implies: at n=600, i=599, j=0..63, every
// output has kt=9 and logical key 23, and per head they touch 64 different 2 KiB K slices in 16
// groups. Reusing the existing 2 KiB bulk store directly would overwrite other producers' keys.
//
// So the candidate is to RETILE the producer for the column pass -- fixed ar = prow, varying
// b0 + r = tok -- leaving global storage unchanged, with both the g8 and pair TMA maps given
// dimensions [channels, n, n], boxes [128, 1, 64] and [64, 1, 64], and coordinates
// [channel, ar, b0]. The g8 load currently flattens two axes and would have to stop. rowPass
// stays true. The cost is strided reads on the input side, which has to be priced, not assumed:
// this trade can go either way and it is the reason both reviewers said to prototype the stores
// before building any of the ring.
//
// The rest of the shape is settled:
//   - Output blocks OUTER, k inner, one accumulator tile. (Both reviewers; it is also the only
//     ordering whose working set fits, since A is e4m3 and an accumulator is f32.)
//   - heads == 4 is NOT a constraint on the projection. ginw90.cuh:2208 checks heads*32 == C for
//     PACK and the stores stride by the actual head count, so C=256 with heads=8 qualifies and
//     Protenix-2 is reachable. The C=128 gate's heads==4 belongs to the attention that kernel
//     also fuses, not to the C -> 4C projection.
//   - The 16-wide bias projection is SEPARATE, after the 12 QKVG blocks at C=384, and G's bias
//     stays separate from it.
//   - BOUS may stay. WARP's "disable BOUS" is conditional on reclaiming ITS weights for the ring;
//     this ring comes from the dead tile pool instead, so the weight reuse is untouched.
//   - The final sP source must be staged in registers with a rendezvous BEFORE any in-place
//     overwrite, which is what phase A does.
//   - The comparison at the end is gout+gin TOGETHER, including bias, scratch moves and the
//     transpose -- not projection time, which would flatter the fusion by hiding its own costs.
// ===============================================================================================

// The A operand's two primitives, spelled out here rather than reached for across headers. They
// are three lines each and transcribed from ginw90.cuh:99 and :114, and the fused kernel's
// translation unit does not otherwise include that header. Copying three lines is cheaper than an
// include that drags a second kernel family into every build of this one, and the names are
// prefixed so neither can be confused with goutw90's own `swz`.
//
// swz128 XORs the byte offset with (r & 7) << 4, a multiple of 16, which leaves the low four bits
// untouched. That is why an even column and the one above it stay a 2-byte aligned pair and the
// pack can store them together.
__device__ __forceinline__ uint32_t gswz128(uint32_t r, uint32_t cb) {
  return r * 128u + (cb ^ ((r & 7u) << 4));
}
// The destination is .b16, not .b32, and the operand order is (b, a): `a` lands in the LOW byte.
__device__ __forceinline__ uint32_t gcvt_e4x2(float a, float b) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  uint16_t e;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(e) : "f"(b), "f"(a));
  return (uint32_t)e;
#else
  (void)a; (void)b; return 0u;
#endif
}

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
// A three-coordinate TMA load: the column-tiled gathered read, box {128, 1, 64} at (k, j, i0).
__device__ __forceinline__ void gtma3c(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(m), "r"((uint32_t)__cvta_generic_to_shared(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
// ginw90's scaleOf, which both weight packs use: 2^floor(log2(448 / max|W|)).
__device__ __forceinline__ float gScaleOf(const unsigned* bits) {
  const float mx = __uint_as_float(__ldg(bits));
  return mx > 0.f ? exp2f(floorf(log2f(448.f / mx))) : 1.f;
}
// m64n16k32 e4m3 for the 16-wide pair-bias projection (ginw90's mma16s8, written out here).
template <int OA, int OB>
__device__ __forceinline__ void gmma16(float (&d)[8], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi, uint32_t sd) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  asm volatile(
    "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\n.reg .pred p;\nsetp.ne.u32 p, %12, 0;\n"
    "add.u32 la, %8, %13;\nadd.u32 lb, %10, %14;\nmov.b64 da, {la, %9};\nmov.b64 db, {lb, %11};\n"
    "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7}, da, db, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
    : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "r"(sd), "n"(OA >> 4), "n"(OB >> 4));
#endif
}
__device__ __forceinline__ void gstsm_x4(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ void gbulk_store(uint64_t d, uint32_t s, uint32_t bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;\n" :: "l"(d), "r"(s), "r"(bytes) : "memory");
}
__device__ __forceinline__ void gtma_store3(const CUtensorMap* tm, uint32_t src, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group [%0, {%2, %3, %4}], [%1];\n"
               :: "l"(tm), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
}

// ginw90's stmatrix V form: key k sits at tile row packSlot(k), so accumulator row r is key packRow(r),
// and packV/storeV write V transposed with one stmatrix.trans. Copied, not re-derived.
__device__ __forceinline__ int gPackRow(int r) { return (r & ~9) | ((r & 1) << 3) | ((r ^ (r >> 3)) & 1); }
__device__ __forceinline__ int gPackSlot(int r) { return (r & ~9) | ((r >> 3) & 1) | (((r << 3) ^ r) & 8); }
__device__ __forceinline__ uint32_t gPackV(const float* a, float scale, int g) {
  const uint32_t lo = gcvt_e4x2(a[0] * scale, a[1] * scale);
  const uint32_t hi = gcvt_e4x2(a[2] * scale, a[3] * scale);
  return __byte_perm(lo | (hi << 16), 0u, (g & 1) ? 0x1302u : 0x3120u);
}
__device__ __forceinline__ void gStoreV(uint32_t sb, int wiw, int lane, const uint32_t* v) {
  const uint32_t at = sb + lane * 64u + ((wiw ^ ((lane >> 1) & 3)) << 4);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint32_t* x = v + 4 * h;
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
                 :: "r"(at + h * 2048u), "r"(x[0]), "r"(x[1]), "r"(x[2]), "r"(x[3]) : "memory");
  }
}

template <class L>
struct GinRing {
  static constexpr int NSLOT = L::NSLOT;
  uint64_t *full, *empty, *rBar, *xBar, *ord;

  __device__ __forceinline__ explicit GinRing(unsigned char* smem)
      : full(reinterpret_cast<uint64_t*>(smem + L::GBAR_O)),
        empty(full + NSLOT), rBar(empty + NSLOT), xBar(rBar + 1), ord(xBar + 1) {}

  // tid == 0 only, before the __syncthreads that publishes the init.
  __device__ __forceinline__ void init(int RG, int perWg = 1) const {
#pragma unroll
    for (int s = 0; s < NSLOT; ++s) gbInit(full + s, 1);     // one TMA completes it
#pragma unroll
    for (int s = 0; s < NSLOT; ++s) gbInit(empty + s, RG * perWg);   // one arrival per consumer
    gbInit(rBar, RG);
    gbInit(xBar, RG);
    for (int w = 0; w < RG; ++w) gbInit(ord + w, 1);   // one arrival: the previous warpgroup has issued
    gbArrive(ord);                                      // warpgroup 0 goes first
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

// The per-layer centring terms, in the packed weight's own units and row order (the pack permutes
// output rows only, never k, so a k-block sum is read straight off a packed row). Row n gets
//   hb[n][b] = G_b[n] - (n_b / C) * G[n]   for b < NBLK, with G_b[n] = sum_{k in b} gamma_k w8[n][k]
//   hb[n][NBLK] = sum_k beta_k w8[n][k]
// so the column gin's output is r * (tot + sum_{b>=1} (m_b - m_0) hb[n][b]) + hb[n][NBLK], times 16.
#if defined(LF_GOUTW90_TU)
__global__ void ginHBK(const uint8_t* __restrict__ w8, int rows, int C, int nblk, const float* __restrict__ gm,
                       const float* __restrict__ bt, float* __restrict__ hb) {
  const int row = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5), lane = (int)(threadIdx.x & 31);
  if (row >= rows) return;
  const uint8_t* r = w8 + (size_t)row * C;
  float G0 = 0.f, G1 = 0.f, G2 = 0.f, G3 = 0.f, Bs = 0.f;
  for (int k = lane; k < C; k += 32) {
    __nv_fp8_e4m3 e; e.__x = r[k];
    const float w = (float)e, gw = gm[k] * w;
    const int b = k >> 7;
    if (b == 0) G0 += gw; else if (b == 1) G1 += gw; else if (b == 2) G2 += gw; else G3 += gw;
    Bs = fmaf(bt[k], w, Bs);
  }
  for (int o = 16; o; o >>= 1) {
    G0 += __shfl_xor_sync(0xffffffffu, G0, o); G1 += __shfl_xor_sync(0xffffffffu, G1, o);
    G2 += __shfl_xor_sync(0xffffffffu, G2, o); G3 += __shfl_xor_sync(0xffffffffu, G3, o);
    Bs += __shfl_xor_sync(0xffffffffu, Bs, o);
  }
  if (lane == 0) {
    const float Gb[4] = {G0, G1, G2, G3}, Gt = G0 + G1 + G2 + G3;
    for (int b = 0; b < nblk; ++b) {
      const int nb = (C - 128 * b) < 128 ? (C - 128 * b) : 128;
      hb[(size_t)row * (nblk + 1) + b] = Gb[b] - ((float)nb / (float)C) * Gt;
    }
    hb[(size_t)row * (nblk + 1) + nblk] = Bs;
  }
}
inline void launchGinHB(const uint8_t* w8, int rows, int C, const float* gm, const float* bt, float* hb, cudaStream_t st) {
  const int nblk = (C + 127) / 128;
  ginHBK<<<(rows * 32 + 255) / 256, 256, 0, st>>>(w8, rows, C, nblk, gm, bt, hb);
}
#endif
}  // namespace goutw90
