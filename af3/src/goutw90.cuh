// goutw90.cuh - the grid-attention output projection, width-generic.
//
// gout90.cuh fixes C at 128 (a namespace constant), so Protenix-2 (pair 256), Mol-1 (320/448) and
// OpenDDE (512) never reach it: under --fp8 their output projection is a cuBLAS e4m3 GEMM instead,
// and the fusions that hang off gout90 - the transition, the column-direction projection - are out
// of reach with it. This is the same kernel with C and Wd as parameters.
//
// Why the weight stays resident here rather than streaming, which was the first plan: gout90K loads
// its weight ONCE per CTA and reuses it over every row tile, so a whole launch moves about 4 MB of
// weight. Streaming it per row tile instead costs (rows/ROWS) * C * Wd * 2 - at Protenix-2, n=600,
// C=Wd=256, that is 5,625 tiles x 131 KB = 737 MB a launch, about 94 us against a ~190 us kernel.
// L2 rather than HBM, but not free. At 256 the whole weight still fits beside two warpgroups'
// tiles (231,424 of 232,448 B), so residency is kept and only the warpgroup count gives way,
// 12 warps/SM -> 8. Widths from 320 up cannot hold the weight resident (200-512 KB), but they do NOT
// need ginw90's streamed ring: WRES=false blocks the weight by output column instead, holding only
// the 128 columns the current m64n128 block consumes. 448 (Mol-1) and 512 (OpenDDE) are exact that
// way - 117,784 B - at the cost of RG=1, 4 warps/SM, because RG=2 lands 40 B over the 232,448 budget.
// Those forty bytes are the +1024 alignment reserve below, not the tiles: see the note on SMEM.
//
// At C == Wd == 128 the layout and the MMA chain are gout90K's exactly, which is what
// test_goutw90x.cu checks byte for byte before any wider instantiation is believed.

// On with --approx for 256 (Protenix-2) and 320 channels (Mol-1), with the row sums handed on (ginmoments.cuh): FoldBench, 150 targets,
// seeds 42 and 43, on against off: Protenix-2 mean DockQ x100 +0.15 [-0.91, +1.28], Mol-1 -0.53 [-1.27, -0.03], shares of acceptable
// interfaces +0.7 [-1.6, +3.2] and -0.4 [-1.7, +0.8] points. The earlier score, without the hand-over: with it, Protenix-2 under --fp8 --approx against the 16-bit default is -0.94 x100 of mean DockQ
// [-3.07, +0.92] over seeds 42 and 43, past the limit of -2. Without it the mode reads -1.10 [-2.82, +0.55] on the same seeds, and the
// two against each other +0.17 [-0.74, +1.05]: the kernel is not what moves it.
// Build with --define=LF_GOUTW90=0 to turn it off; at 0 the call site in pairtrack.cuh keeps its
// cuBLAS GEMM: that is the control arm, so the two benchmark arms come from one tree and differ by
// one predicate. Every number quoted at the gate in pairtrack.cuh is such a pair.
#ifndef LF_GOUTW90
#define LF_GOUTW90 1
#endif
#include "ginmoments.cuh"   // (the moment handoff's per-width switches; both sides read it)
// The top k slab of a padded width is half TMA zero fill, so half its k-steps multiply by zero and
// are skipped. Build with --define=LF_GOUTW_KTAIL=0 to emit the full tile instead: same results,
// more work, which is the control that says what the trim is worth. (KITE's LF_TRI_KTAIL in
// toutw90.cuh is the same switch for TriMul-out.)
#ifndef LF_GOUTW_KTAIL
#define LF_GOUTW_KTAIL 1
#endif

#ifndef LF_GOUTW_WALK
#define LF_GOUTW_WALK 0      // (320 channels: the column blocks there and back; same bytes, a load in three less)
#endif
#ifndef LF_GOUTW_RING320
#define LF_GOUTW_RING320 1   // (320 channels, the weights a slab at a time; same bytes, LF_GOUTW_WALK is for the undivided block)
#endif
#ifndef LF_GOUTW_MINPRS
#define LF_GOUTW_MINPRS 360000   // (rows of the output product from which this kernel is asked for: 600 tokens)
#endif
#ifndef LF_GOUTW_MORE
#define LF_GOUTW_MORE 0      // (512 channels, OpenDDE-v2 and IntelliFold-2, trunk -0.3% at 1,000 tokens; and heads of 64, Chai-1: untimed)
#endif
#ifndef LF_GOUTW448
#define LF_GOUTW448 0        // (448 channels, the weights a slab at a time)
#endif
// 384 channels, OpenDDE. The arm GOUTW_CASE(384, 384, 2, 1, true) has been built all along but the
// width list at pairtrack.cuh never named 384, so nothing could reach it (GENIE, issue 5
// #8112762916). It has no timing of its own, so it gets its own switch and waits for one like 448
// and 512 do, rather than being folded into a neighbour's score (PLUMB, #8112920102).
#ifndef LF_GOUTW384
#define LF_GOUTW384 0
#endif
namespace goutw90 {

constexpr int WSLAB = 64 * 128 * 2;        // one weight slab: 64 k x 128 n f16 (gout90's TMA box)
constexpr int XSLAB = 64 * 64 * 2;         // one gathered slab: 64 rows x 64 k f16

// WRES: hold the WHOLE output weight resident (gout90K's design), or only the 128 output columns the
// current block needs. Residency is quadratic - C*Wd*EB - and runs out at C=448, where the weight
// alone is 200,704 B and the floor is 16,144 over budget at minimum staging. Blocking the weight
// makes the term C*128*EB, linear in C, which reaches 448 (Mol-1) and 512 (OpenDDE). The cost is
// re-reading the weight once per (row tile x column block) instead of once per CTA; every CTA reads
// the SAME weight, so that traffic is served by L2, not HBM.
// WBUF: 0 keeps the per-warpgroup blocked layout (WBYTES = RG * WONE, each warpgroup holding its
// own 128-column block); >0 SHARES that many blocks across the whole CTA, so the weight costs WONE
// no matter how many warpgroups read it. Every warpgroup reads the SAME bytes, so the extra reads
// hit L2 rather than HBM - ginw90.cuh:16's idiom. That is what buys occupancy at the widths where
// the resident C x Wd weight is what runs out:
//
//   width   resident        shared          warps/SM
//    256    RG=5            RG=6            20 -> 24
//    320    RG=2 231,960    RG=4 215,600     8 -> 16
//    384    RG=2            RG=4             8 -> 16
//    448    does not fit    RG=3 216,104     0 -> 12
//    512    does not fit    RG=3 216,104     0 -> 12
//
// 320 and 384 pad to the same WDP and CP and are byte-identical layouts.
// CHECK: GENIE. LayWT (goutw90_kern.cuh) probes the shared-memory budget with static_asserts
// that EXPECT a configuration to be over it, which cannot be written while this one fires first.
// Defaults true, so every existing instantiation is unchanged.
template <class OT, int C, int WD, int ROWS, int RG, int STG, bool WRES = true, int WBUF = 0, int KSP = 1,
          bool CHECK = true>
struct LayW {
  static constexpr int EB    = (int)sizeof(OT);    // 2 for f16/bf16, 1 for e4m3
  static constexpr int KPS   = EB == 1 ? 128 : 64; // k a slab: FP8 wgmma is k32, the 16-bit one k16
  // Mol-1's 448 is 3*128 + 64, so neither the m64n128 output block nor the FP8 k32 slab divides it.
  // Both dimensions are padded to whole blocks and the padding is left to the TMA: a load whose
  // coordinates run past the tensor ZERO-FILLS, so the dead half of the top k slab contributes
  // exactly 0, and a store past the end is DROPPED, so the dead half of the last output block is
  // computed as 0 and discarded. Padding alone is therefore correct; KHALF below only removes the
  // work. (KITE's stepFp8X<SD,NK,N64> in toutw90.cuh:195 trims the same two dimensions for TriMul.)
  static constexpr int WDP   = ((WD + KPS - 1) / KPS) * KPS;  // reduction padded to whole slabs
  static constexpr int CP    = ((C + 127) / 128) * 128;       // output padded to whole m64n128 blocks
  static constexpr int KSL   = WDP / KPS;          // gathered/weight slabs spanning the reduction
  static constexpr int NBLK  = CP / 128;           // output column blocks (the m64n128 chain's width)
  static constexpr int KLIVE = WD - (KSL - 1) * KPS;          // live k in the top slab, 1..KPS
  static constexpr bool KHALF = (LF_GOUTW_KTAIL != 0) && KLIVE * 2 <= KPS;  // top slab: 2 of its 4 k-steps live
  static constexpr int XT    = ROWS * WDP * EB;    // gathered tile
  static constexpr int PT    = ROWS * 128 * 2;     // one column block's pair rows, bf16
  static constexpr int TILE  = XT + PT;
  static constexpr int W_O   = RG * STG * TILE;
  static constexpr int WCOL  = WRES ? CP : 128;       // output columns of weight held at once
  static constexpr int WONE  = WCOL * WDP * EB;       // one warpgroup's weight
  // KSP splits the reduction. The shared block is staged KSTG slabs at a time instead of all KSL,
  // so NWCOPY slots of WSEG bytes stand in for one block of WONE: at 448 that is 2 * 16,384 against
  // 65,536, which is the whole of what keeps RG == 4 out of the budget. KSP == 1 is the undivided
  // block, byte for byte the layout this kernel shipped with.
  static constexpr int KSTG  = KSL / KSP;               // k slabs staged in one phase
  static constexpr int WSEG  = WCOL * KSTG * KPS * EB;  // one staging phase's weight bytes
  static constexpr bool WSHARE = !WRES && WBUF > 0;
  static constexpr int NWCOPY = WRES ? 1 : (WSHARE ? WBUF : RG);   // copies of the weight block held
  static constexpr int WBYTES = WSHARE ? NWCOPY * WSEG : NWCOPY * WONE;
  static constexpr int OB_O  = W_O + WBYTES;
  // C, not CP: the tail column block's dead columns never read this array - the epilogue hands them
  // a zero bias directly, which is the number they read before - so the slots the store would drop
  // need not exist. 256 bytes at 320 and at 448, and those two widths sit inside a kilobyte of the
  // budget at the occupancy above the one they run at.
  static constexpr int BAR_O = OB_O + C * 4;
  // 960, not 1024, for the alignment skew the kernel takes when it re-aligns smem_raw by hand.
  // The declaration asks for 1024-byte alignment and the kernel re-aligns anyway because the
  // request is not a guarantee - but the floor is 64 (PTX 5.4.5), and nvcc 13.0 does emit the
  // request: `.extern .shared .align 1024 .b8 _ZN7goutw908smem_rawE[]`. A base that is a multiple
  // of 64 makes the worst (1024 - (base & 1023)) & 1023 equal 960, never 1024, since a skew of
  // 1024 would need a base one byte short of the boundary. The round-up below is unchanged; only
  // the reserve stops claiming a case that cannot occur. (WARP, issue 5 #8100608227.)
  static constexpr int SMEM  = BAR_O + (RG * STG + 1 + (WRES ? 0 : NWCOPY)) * 8 + 960;
  static constexpr int NTHR  = RG * 128;
  static_assert(!CHECK || SMEM <= 232448, "goutw90 shared memory - this width needs the streamed ring, not residency");
  static_assert(WD % 64 == 0, "goutw90: Wd is a multiple of 64 (the TMA box's k granularity)");
  static_assert(C % 64 == 0, "goutw90: C is a multiple of 64 (the pair store's column granularity)");
  static_assert(ROWS == 64, "goutw90 v1: 64-row tiles, as gout90K");
  static_assert(WBUF <= 4, "goutw90: four staging slots are wired, not more");
  static_assert(WBUF <= 1 || KSP > 1, "goutw90: a second slot pays only against a split reduction - "
                                      "two whole blocks cost what residency cost");
  static_assert(KSL % KSP == 0, "goutw90: KSP divides the slab count");
  // 3 is admitted for C == 320, whose slab count is odd and so cannot take 2 or 4 at all.
  // KITE's arithmetic (issue 5 #8104067750), checked here: at 320 e4m3 WDP = 384 and KSL = 3, so
  // WBUF = KSP = 3 gives KSTG = 1, WSEG = 16,384 B and WBYTES = 49,152 B - the same weight bytes
  // the unsplit block already costs - for 215,296 B total at RG=4, STG=1, inside the 232,448
  // budget. It splits arrival times without freeing any weight bytes. GW_SEG below already
  // expands 0..3 behind `if constexpr (KSP > S)`, so the chain needs no new code for a 3-way
  // split; this allowlist was the only thing excluding it.
  static_assert(KSP == 1 || KSP == 2 || KSP == 3 || KSP == 4,
                "goutw90: the segment chain is expanded for 1, 2, 3, 4");
  static_assert(KSP == 1 || WSHARE, "goutw90: the split reduction is wired for the shared block only");
  static_assert(KSP == 1 || WBUF == KSP, "goutw90: the split ring gives every stage of a column block "
                                         "its own slot, so a slot is never reused inside a block and "
                                         "nothing has to drain between segments");
  static_assert(!WSHARE || STG == 1, "goutw90: the shared block steps the column loop in lockstep "
                                     "across warpgroups, which assumes one tile stage");
};

// v1 serves 128 (the width that validates it against gout90K) and 256 (Protenix-2).
template <class OT, int C> struct Shape;
template <> struct Shape<half, 128>            { static constexpr int ROWS = 64, RG = 3, STG = 2; };  // 230,968 B, 12 warps/SM (gout90K's own shape)
template <> struct Shape<half, 256>            { static constexpr int ROWS = 64, RG = 2, STG = 1; };  // 231,448 B,  8 warps/SM
template <> struct Shape<__nv_bfloat16, 128>   { static constexpr int ROWS = 64, RG = 3, STG = 2; };
template <> struct Shape<__nv_bfloat16, 256>   { static constexpr int ROWS = 64, RG = 2, STG = 1; };
// e4m3 halves the gathered tile and the weight, so 256 runs at 12 warps/SM where f16 manages 8.
// 320 is NOT here: the m64n128 output block and the FP8 k32 slab both want a multiple of 128, and
// 320 = 2*128 + 64. It needs padding to 384 (231,936 B, 8 warps) plus a 64-wide tail block - real
// work, not an instantiation. 448 and 512 need the streamed ring whatever the operand type.
template <> struct Shape<__nv_fp8_e4m3, 128>   { static constexpr int ROWS = 64, RG = 3, STG = 2; };  // 165,376 B, 12 warps/SM
template <> struct Shape<__nv_fp8_e4m3, 256>   { static constexpr int ROWS = 64, RG = 3, STG = 1; };  // 165,888 B, 12 warps/SM
template <class OT, int C, int WD> using LayFor = LayW<OT, C, WD, Shape<OT, C>::ROWS, Shape<OT, C>::RG, Shape<OT, C>::STG>;
static_assert(LayFor<half, 128, 128>::SMEM <= 232448, "goutw90<f16,128>");
static_assert(LayFor<half, 256, 256>::SMEM <= 232448, "goutw90<f16,256>");
static_assert(LayFor<__nv_fp8_e4m3, 256, 256>::SMEM <= 232448, "goutw90<e4m3,256>");

// The fused column gin's own arguments (GIN only). Its maps, scales and pack are the ones
// ginw90::run builds for the unfused ginw90ManyK<PACK> column pass, so the stores land where that
// kernel's would and the column attention reads them unchanged.
struct GinP {
  CUtensorMap tm_w;     // e4m3 QKVG weight [NQ][C], box {128, 128, 1}, 128B swizzle
  CUtensorMap tm_wb;    // e4m3 pair-bias weight [16][C], box {128, 16, 1}, 128B swizzle
  CUtensorMap tm_o8;    // Q and G bytes {2C, n, n}, box {64, 64, 1}, 64B swizzle
  CUtensorMap tm_vt;    // packed V, as ginw90::run builds it
  uint8_t* kvPack = nullptr;
  const float* qb = nullptr;         // the gate's bias, C
  half* bias = nullptr;              // the pair bias, [heads][n][stride]; null = not this chunk
  const float* hb = nullptr;         // [(NQ + 16)][NBLK + 1], launchGinHB
  const unsigned* mxQBits = nullptr;
  const unsigned* mxBBits = nullptr;
  float qScaleLog2e = 0.f;
  int heads = 0, stride = 0;
  bool swap = false;
};

struct Params {
  CUtensorMap mx;            // gathered f16 [rows][Wd]: dims {Wd, rows, 1}, box {64, 64, 1}, 128B swizzle
  CUtensorMap mp;            // pair bf16 [n][n][C]: box {64, 64, 1} (rows) or {64, 1, 64} (columns)
  CUtensorMap mw;            // Wout K-major f16 [C (n)][Wd (k)]: dims {Wd, C, 1}, box {64, 128, 1}
  const float* ob;
  int n, a0, tilesRow, tiles; bool tr;
  // The FP8 call site hands the projection an e4m3 weight and an e4m3 gathered tile, each with its
  // own power-of-two scale, and the cuBLAS call it replaces folds 1/(gatherScale * weightScale) into
  // the GEMM's alpha. Default 1 so every 16-bit site and every test is unchanged, bit for bit:
  // multiplying an f32 accumulator by 1.0f is exact.
  float alpha = 1.f;
  // {sum, sum of squares} over C channels, per pair element, in pair-element order. null = none.
  float2* stats = nullptr;
  // Which of the two grid-attention directions this pass is -- NOT `tr`. `tr` is the output
  // LAYOUT, and pairtrack sets it false in both passes because trOutWhole has already transposed
  // g8, so `!tr` is true in the column pass too (PLUMB, issue 5 #8111879949). Only the row pass
  // may arm the column consumer; `tr` armed both, which paid for 800 plane writes nobody read and
  // left the latch set after the consumer had cleared it.
  bool rowPass = false;
  // GIN: the gin LayerNorm's per-channel gain, C floats. It rides on the A operand rather than on
  // the weight, which is where the shipped ginw90ManyK already puts it, so the streamed QKVG
  // weight stays exactly the one the unfused path uses and no weight preparation has to change.
  const float* gg = nullptr;
  // Column tiles: a tile is ONE j and 64 consecutive i (ar = j, b0 = i0), which is the order the
  // packed column gin needs. mx is then 3D {Wd, n, n} with box {128, 1, 64}, read at (k, j, i0);
  // tr must be true, whose pair coordinates (ch, ar, b0) are already exactly that tile.
  bool colTile = false;
  GinP gi;
};

// Defined in goutw90_tu.cu, as gout90's tu_launchGout is: the kernel lives in its own translation
// unit so the main one does not pay to compile it. Returns false for a width with no instantiation.
bool tu_launchGoutwE8(const Params& p, int C, int Wd, int sms, cudaStream_t stream);


// The wide equivalent of gout90::FuseTrans (gout90.cuh:378). pairUpdates arms this between the row
// and the column grid pass; the column pass's output kernel consumes it and counts the rows it
// covered, and the standalone transition is skipped only if that count reaches n*n. Same protocol,
// so a partial fusion is a hard error there rather than silently-dropped work here.
struct FuseTransW {
  bool want = false;
  size_t doneRows = 0;
  const float* gmT = nullptr;      // pairTransition.inputLayerNormScale
  const float* btT = nullptr;      // pairTransition.inputLayerNormOffset
  const float* b1 = nullptr;
  const float* b2 = nullptr;
  const half* W1 = nullptr;        // transition1, [2I][C] k-major
  const half* W2 = nullptr;        // transition2, [C][I]  k-major
  int iDim = 0;                    // the hidden width, read from transition1's length
};
inline LF_TLS FuseTransW FUSE_TRANS;

struct ParamsT : Params {
  CUtensorMap mw1;        // transition W1, e4m3, K-major [2I (n)][C (k)]: box {128, 128, 1}
  CUtensorMap mw2;        // transition W2, e4m3, K-major [C (n)][I (k)]:  box {128, 128, 1}
  const float* gmT = nullptr;   // LayerNorm gamma, C
  const float* btT = nullptr;   // LayerNorm beta, C
  const float* b1  = nullptr;   // W1 bias, 2I  (gate then up), or null
  const float* b2  = nullptr;   // W2 bias, C, or null
  float eps = 1e-5f;
  int iDim = 0;           // the transition hidden width; 0 means 4*C, which every model in the set uses
  // The two documented e4m3 scales. The LayerNormed pair is carried at x16 and the gated activation
  // at x4 (commit 4ac30218, credited in the port at ba3ae02d); hg undoes the x16 before tanh so the
  // gate argument is the true a/2, and io undoes the activation scale and W2's own quantisation on
  // the way back to the residual. Defaults of 1 mean "no scaling", which is what the exactness
  // harness uses: at scale 1 the construction in issue 5 #8076843897 is still exact, and the host
  // validator shows the e4m3 margin only falls below WARP's 2^-9 envelope below scale 1/2.
  // lnSc scales the LayerNormed pair on its way into e4m3 (the shipped x16), hg undoes that scale
  // before tanh so the gate argument is the true a/2, and io undoes the activation scale and W2's
  // own quantisation on the way back to the residual. The defaults are the UNSCALED chain, which
  // is what the exactness harness runs: lnSc = 1 puts the stored activation at 2*b*sigma(a), i.e.
  // KITE's +-1.25 / +-0.75, whose e4m3 margin the host validator measures at 0.0262 - an order
  // above WARP's 2^-9 envelope for approximate tanh in half.
  // The up value must leave the LN and W1 scales BEHIND before it is quantised, exactly as
  // gout90.cuh:2455 does with uInvH = 4*inv1Eff. Dividing them out only at the output is the same
  // product but a different kernel: it presents the activation to e4m3 at lnSc*s1 times its true
  // size, and e4m3 saturates at 448. (KITE caught this, 8078321804 - my probes missed it because
  // lnSc=1 and s1=256 left act8 near 192.)
  float lnSc = 1.f, hg = 0.5f, uInv = 1.f, io = 0.5f;
};

// The same projection PLUS the pair transition, in one kernel. Returns false for any shape not
// validated bit-exact in test_goutw90x.cu, and the caller then runs the two stages separately
// exactly as today - so a width this does not cover cannot be broken by it.
bool tu_launchGoutwTransE8(const ParamsT& p, int C, int Wd, int sms, cudaStream_t stream);
}  // namespace goutw90

// AFTER the namespace block above, not up with the other includes: LayWG composes LayW, so the
// layout it derives from has to be a complete type by the time this is read.
#include "goutw90_gin.cuh"  // LayWG: the fused gin phase's layout, barriers and weight ring

#if defined(LF_GOUTW90_TU)       // (goutw90_tu.cu alone: cf-af3's main unit and the training programs do not compile the kernel)
namespace goutw90 {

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
// BK0 is the reduction slab the staging slot starts at: the gathered tile always holds the whole
// reduction, so A keeps the absolute index, while B is relative to whatever segment is resident.
template <class OT, int KS, bool SD0, bool HALF, int BK0 = 0> struct Slab {
  static __device__ __forceinline__ void go(float (&acc)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
    constexpr int A = KS * XSLAB, B = (KS - BK0) * WSLAB;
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
// One staging segment: reduction slabs KLO..KS, whose weight sits at slab KS - BK0 of the resident
// slot. SD0 opens the accumulator and belongs to segment 0 alone; HALF trims the top slab and so
// belongs to the last segment alone. Emission order inside a segment is Chain's, so the slabs still
// reach the accumulator in reduction order and the result is the undivided chain's, bit for bit.
template <class OT, int KLO, int KS, bool SD0, bool HALF, int BK0> struct Seg {
  static __device__ __forceinline__ void go(float (&acc)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
    Seg<OT, KLO, KS - 1, SD0, false, BK0>::go(acc, alo, ahi, blo, bhi);
    Slab<OT, KS, false, HALF, BK0>::go(acc, alo, ahi, blo, bhi);
  }
};
template <class OT, int KLO, bool SD0, bool HALF, int BK0> struct Seg<OT, KLO, KLO, SD0, HALF, BK0> {
  static __device__ __forceinline__ void go(float (&acc)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
    Slab<OT, KLO, SD0, HALF, BK0>::go(acc, alo, ahi, blo, bhi);
  }
};
#endif

// v1 is single-buffered on purpose. Byte identity with gout90K does not depend on the staging - only
// on the MMA chain and the order the residual is added - so correctness is settled first and the
// double buffering gout90K carries is put back afterwards, measured.
// The consumer-wide barrier. Under GIN a producer warpgroup sits outside the column loop, so a
// __syncthreads() there would wait for threads that never arrive: the consumers sync among
// themselves on barrier 15 instead. Without GIN it is the __syncthreads() it always was.
#define GW_CSYNC()                                                                                   \
  do {                                                                                               \
    if constexpr (GIN) asm volatile("barrier.cta.sync 15, %0;\n" :: "n"(RG * 128) : "memory");       \
    else __syncthreads();                                                                            \
  } while (0)
template <class OT, int C, int WD, int ROWS, int RG, int STG, bool WRES = true, int WBUF = 0, int KSP = 1,
          bool BOUS = false, bool NDIV = false, bool STATS = false, bool GIN = false, int GNSLOT = 4>
__global__ void __launch_bounds__((GIN ? (RG + 1) : RG) * 128, 1) goutw90K(const __grid_constant__ Params p) {
#if LF_GIN90
  using namespace tr90;
  using L = LayW<OT, C, WD, ROWS, RG, STG, WRES, WBUF, KSP>;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint8_t* sW = smem + L::W_O;
  float* sOb = reinterpret_cast<float*>(smem + L::OB_O);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BAR_O);     // one per warpgroup
  uint64_t* wBar = full + RG;                                       // blocked: one per warpgroup
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;

  // C, not CP. A padded width's last column block used to read bias past the real end, so the array
  // was padded and zeroed to CP; the epilogue now hands those columns their zero directly.
  for (int i = tid; i < C; i += L::NTHR) sOb[i] = p.ob ? p.ob[i] : 0.f;
  if (tid == 0) {
    for (int s = 0; s < RG; ++s) barInit(full + s, 1);
    for (int s = 0; s < (WRES ? 1 : L::NWCOPY); ++s) barInit(wBar + s, 1);
    if constexpr (GIN) GinRing<LayWG<OT, C, WD, ROWS, RG, STG, GNSLOT, WRES, WBUF, KSP>>(smem).init(RG, 4);   // empty: one arrival a warp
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
  if constexpr (GIN) {
    static_assert(L::WSHARE && STATS, "goutw90 GIN: the shared weight block (every warpgroup the same trip count) and the moments are both required");
    using LG = LayWG<OT, C, WD, ROWS, RG, STG, GNSLOT, WRES, WBUF, KSP>;
    if (wg == RG) {
      // The producer: every tile row's QKVG weight, NB output blocks of NBLK k blocks, then the
      // bias block's NBLK, through the ring in the dead tile pool. It waits rBar before each row,
      // because the ring IS that pool and the consumers are still loading tiles into it until then.
      asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
      if ((tid & 127) == 0) {
        const int stride0 = (int)gridDim.x * RG, f0 = (int)blockIdx.x * RG;
        const int nRow = f0 < p.tiles ? (p.tiles - f0 + stride0 - 1) / stride0 : 0;   // the consumers' nIterAll
        GinRing<LG> rg(smem);
        long long gt = 0;
        uint32_t rph = 0;
        for (int kk = 0; kk < nRow; ++kk) {
          gbWait(rg.rBar, rph & 1); ++rph;
          for (int b = 0; b <= LG::NB; ++b)
            for (int kb = 0; kb < L::NBLK; ++kb, ++gt) {
              const int s = (int)(gt % LG::NSLOT);
              const long long u = gt / LG::NSLOT;
              if (u) gbWait(rg.empty + s, (uint32_t)((u - 1) & 1));
              const uint32_t dst = su(LG::slot(smem, s));
              if (b == LG::NB) { gbArriveExpect(rg.full + s, 2048u);  gtma3c(dst, &p.gi.tm_wb, rg.full + s, 128 * kb, 0, 0); }
              else             { gbArriveExpect(rg.full + s, 16384u); gtma3c(dst, &p.gi.tm_w,  rg.full + s, 128 * kb, 128 * b, 0); }
            }
        }
      }
      return;
    }
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(LG::MAXNREG) : "memory");
    {   // the consumers copy the correction table once; phase B's first GW_CSYNC orders it
      float* hs = LG::hbs(smem);
      constexpr int NK = LG::NBLK + 1;
      for (int i = (int)threadIdx.x; i < LG::HBC * NK; i += RG * 128) hs[(i % NK) * LG::HBC + i / NK] = __ldg(p.gi.hb + i);
    }
  }
  if constexpr (WRES) barWait(wBar, 0);

  const int stride = (int)gridDim.x * RG, first = (int)blockIdx.x * RG + wg;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
  // Warpgroup 0 has the smallest `first` and so the largest trip count. With the weight block
  // shared, the column loop carries __syncthreads(), so every warpgroup must execute the same
  // number of iterations; one past its own tiles runs DRY - it still arrives at every barrier and
  // simply produces no output. (KITE, issue 5 #8074025365: partial final groups must still
  // contribute their arrivals even when they have no rows.)
  const int first0 = (int)blockIdx.x * RG;
  const int nIterAll = first0 < p.tiles ? (p.tiles - first0 + stride - 1) / stride : 0;
  const int nLoop = L::WSHARE ? nIterAll : nIter;
  const bool issuer = wiw == 0 && lane == 0;
  uint8_t* st = smem + (size_t)wg * L::TILE;        // this warpgroup's tile: gathered then one pair block
  uint8_t* sP = st + L::XT;
  uint8_t* sWg = sW + ((WRES || L::WSHARE) ? 0 : wg * L::WONE);  // shared: one block for the CTA
  uint32_t phase = 0, wphase = 0;
  long long gtc = 0;      // GIN: the consumers' position in the weight ring, continuous across tiles
  (void)gtc;

  for (int k = 0; k < nLoop; ++k) {
    const bool live = !L::WSHARE || (first + k * stride) < p.tiles;
    const int t = live ? first + k * stride : 0;
    const int ar = t / p.tilesRow, b0 = (t % p.tilesRow) * ROWS;
    // the gathered rows, KSL slabs of 64 channels
    if (live && issuer) {
      barExpect(full + wg, L::XT);
#pragma unroll
      for (int ks = 0; ks < L::KSL; ++ks)
        if (p.colTile) gtma3c(su(st) + ks * XSLAB, &p.mx, full + wg, ks * L::KPS, ar, b0);
        else           tma3(su(st) + ks * XSLAB, &p.mx, full + wg, ks * L::KPS, ar * p.n + b0);
    }
    if (live) { barWait(full + wg, phase & 1); ++phase; barSync(1 + wg); }

    // Boustrophedon (PLUMB, issue 5 #8101047006): walk the column blocks forward on one row tile
    // and backward on the next. The block a tile ENDS on is then the block the next tile STARTS
    // on, and its weight is already in the staging slots, so that staging is skipped outright -
    // one column block's weight in every NBLK, which is 1 of 3 at 320 and 1 of 4 at 448. Column
    // blocks are independent outputs, so visiting them in the other order changes nothing any
    // element sees: the saving is bit-exact, not an approximation.
    // STATS: this tile's two output rows accumulate their moments across the column blocks, so the
    // sums span all C channels by the time the nbi loop ends.
    float gs0 = 0.f, gq0 = 0.f, gs1 = 0.f, gq1 = 0.f;
    (void)gs0; (void)gq0; (void)gs1; (void)gq1;
    // GIN: the last column block's packed e4m3 rows, held across the rendezvous that has to
    // happen before they may be written -- their destination is inside the tile pool this loop
    // is still reading. 16 nbb x 2 rows x 2 bytes = 16 u32 a thread (WARP, issue 8 #8124573341).
    uint16_t ghold[GIN ? 32 : 1];
    (void)ghold;
#pragma unroll 1
    for (int nbi = 0; nbi < L::NBLK; ++nbi) {
      const int nb = (BOUS && (k & 1)) ? (L::NBLK - 1 - nbi) : nbi;
      // uniform across the CTA: k and nbi are, and NBLK is a constant
      const bool wreuse = BOUS && L::WSHARE && nbi == 0 && k > 0;
      if constexpr (L::WSHARE && KSP == 1) {  // ONE 128-column block for the whole CTA, per column
        if (!wreuse) {
          GW_CSYNC();               // every warpgroup has finished reading the previous block
          if (tid == 0) {
            barExpect(wBar, L::WSEG);
#pragma unroll
            for (int ks = 0; ks < L::KSL; ++ks)
              tma3(su(sW) + ks * WSLAB, &p.mw, wBar, ks * L::KPS, nb * 128);
          }
          barWait(wBar, wphase & 1); ++wphase;
        }
        GW_CSYNC();
        if (!live) continue;        // AFTER both barriers: a dry warpgroup still arrives at each
      } else if constexpr (L::WSHARE) {
        // Split ring: the same 128-column block as above and the same bytes, but issued as KSP
        // transfers on KSP barriers instead of one on one. Nothing is saved and nothing is held
        // longer; what changes is when the MMA may start - on the first slab's arrival rather than
        // the whole block's, so the reduction runs against the rest of its own weight landing.
        // PLUMB prices the weight path at ~23% of a 448 call (issue 5 #8101047006); this is the
        // part of it overlap can reach.
        // The sync is UNCONDITIONAL and only the issue is retained-block dependent. A CTA-wide
        // __syncthreads() is a bar.sync, which wants every thread at the same instruction, so
        // putting it inside `if (!wreuse)` leaves the wgmma below depending on a conditional
        // barrier. It costs nothing on a retained turn: there is no refill to wait for.
        // (WARP, #8101084096, suggested keeping both syncs on a retained turn anyway, to
        // separate refill cost from barrier cost.)
        GW_CSYNC();                 // every warpgroup has finished reading the previous block
        if (!wreuse && tid == 0) {
#pragma unroll
          for (int sg = 0; sg < KSP; ++sg) {
            barExpect(wBar + sg, L::WSEG);
#pragma unroll
            for (int ks = 0; ks < L::KSTG; ++ks)
              tma3(su(sW) + sg * L::WSEG + ks * WSLAB, &p.mw, wBar + sg,
                   (sg * L::KSTG + ks) * L::KPS, nb * 128);
          }
        }
        // no `continue` for a dry warpgroup: it still waits on each slab's barrier below
      } else if constexpr (!WRES) { // this block's 128 output columns of weight, from L2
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
      if (live && issuer) {
        barExpect(full + wg, L::PT);
#pragma unroll
        for (int sl = 0; sl < 2; ++sl)
          asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                       :: "r"(su(sP) + sl * 8192), "l"(&p.mp), "r"(su(full + wg)),
                          "r"(nb * 128 + 64 * sl), "r"(p.tr ? p.a0 + ar : b0), "r"(p.tr ? b0 : p.a0 + ar) : "memory");
      }
      if (live) { barWait(full + wg, phase & 1); ++phase; barSync(1 + wg); }

      float acc[64];
      if constexpr (!L::WSHARE || KSP == 1) {
        wgFence();
        const uint64_t dx = desc(su(st)), dw = desc(su(sWg) + (WRES ? nb * L::KSL * WSLAB : 0));
        const uint32_t alo = (uint32_t)dx, ahi = (uint32_t)(dx >> 32), blo = (uint32_t)dw, bhi = (uint32_t)(dw >> 32);
        // k = 0..Wd-1 as KSL slabs of 64, four m64n128k16 chains each.
        // At KSL == 2 this is gout90K's eight calls, in its order.
        Chain<OT, L::KSL - 1, L::KHALF>::go(acc, alo, ahi, blo, bhi);
        wgCommit();
        wgWait0();
      } else {
        // One slab a turn, in reduction order, each waited on its own barrier. No slot is reused
        // inside a block, so there is nothing to drain between segments: the wgmma groups stay in
        // flight and retire together at the end, as the undivided chain's do. The segments
        // accumulate into the same registers in the same order, so the result is the undivided
        // chain's bit for bit.
        const uint64_t dx = desc(su(st));
        const uint32_t alo = (uint32_t)dx, ahi = (uint32_t)(dx >> 32);
#define GW_SEG(S)                                                                                  \
  if constexpr (KSP > (S))                                                                         \
    if (sg == (S))                                                                                 \
      Seg<OT, (S) * L::KSTG, (S) * L::KSTG + L::KSTG - 1, (S) == 0,                                \
          L::KHALF && (S) == KSP - 1, (S) * L::KSTG>::go(acc, alo, ahi, blo, bhi);
        // NDIV: run the MMA on EVERY warpgroup, the dry ones included, so the wgmma sequence sits
        // in a path the whole warpgroup takes. ptxas reports C7520 on the guarded form below -
        // "wgmma.mma_async instructions are serialized due to program dependence on a
        // compiler-inserted WG.AR in divergent path" - and serializing them is exactly what the
        // split ring exists to avoid. A dry warpgroup multiplies whatever its tile happens to
        // hold and drops the result at the `continue`: it loaded no rows and it stores none, so
        // the numbers every live warpgroup writes are unchanged. Measured at 448, n=1000: the
        // guarded form is 173.79 ms and this one 160.42, against cuBLAS's 170.47 on the same
        // 175 calls - the warning was worth 3.5%, not a rounding error.
        if constexpr (NDIV) {
          wgFence();
          // Wait on EVERY segment, retained block or not - the condition must not survive inside
          // the wgmma loop or ptxas puts the MMA back in a dependent divergent path, and that
          // cost 3.5%: the reversed walk ALONE beat the ring by 2.4%, but bolted into this loop
          // behind an `if (!wreuse)` it gave half of that straight back. Only an armed block
          // opens a phase, so a retained block re-waits the parity of the phase that already
          // completed, and mbarrier.try_wait.parity passes it on the first try.
          // (PLUMB, issue 5 #8102604622. wphase is never 0 here: nbi == 0 && k == 0 is no reuse.)
          // ONLY under BOUS. With the walk off, `wreuse` is a compile-time false, the plain
          // `barWait(wBar + sg, wphase & 1)` folds to an unconditional wait, and ptxas is
          // already happy - that is the arm that reached -5.90%. Applying the phase form there
          // instead PUT C7520 BACK, because the parity then depends on a wphase mutated
          // immediately before the loop. Checked by compiling both, not by reading. So each
          // form is used where it wins.
          if constexpr (BOUS) {
            wphase += !wreuse;
#pragma unroll
            for (int sg = 0; sg < KSP; ++sg) {
              barWait(wBar + sg, (wphase - 1) & 1);
              const uint64_t dw = desc(su(sW) + sg * L::WSEG);
              const uint32_t blo = (uint32_t)dw, bhi = (uint32_t)(dw >> 32);
              GW_SEG(0) GW_SEG(1) GW_SEG(2) GW_SEG(3)
            }
          } else {
#pragma unroll
            for (int sg = 0; sg < KSP; ++sg) {
              barWait(wBar + sg, wphase & 1);
              const uint64_t dw = desc(su(sW) + sg * L::WSEG);
              const uint32_t blo = (uint32_t)dw, bhi = (uint32_t)(dw >> 32);
              GW_SEG(0) GW_SEG(1) GW_SEG(2) GW_SEG(3)
            }
            ++wphase;
          }
          wgCommit();
          wgWait0();
          if (!live) continue;
        } else {
        if (live) wgFence();
#pragma unroll
        for (int sg = 0; sg < KSP; ++sg) {
          if (!wreuse) barWait(wBar + sg, wphase & 1);
          if (live) {
            const uint64_t dw = desc(su(sW) + sg * L::WSEG);
            const uint32_t blo = (uint32_t)dw, bhi = (uint32_t)(dw >> 32);
            GW_SEG(0) GW_SEG(1) GW_SEG(2) GW_SEG(3)
          }
        }
        if (!wreuse) ++wphase;        // every slab of this block flipped together
        if (live) { wgCommit(); wgWait0(); }
        if (!live) continue;          // AFTER every barrier the CTA shares
        }
#undef GW_SEG
      }
      fenceF(acc);

      const uint32_t rl = 16 * wiw + g;
      const float* ob = sOb + nb * 128;
      const float al = p.alpha;
      // A padded width's tail block is half dead: its columns 64..127 are past C, computed from TMA
      // zero fill and dropped by the store. They used to read a zeroed slot of sOb; they take the
      // same zero from here. The column a lane reads is 8 * nbb + 2 * q, so nbb < 8 is exactly the
      // live half (max 63) and nbb >= 8 exactly the dead one (min 64): the test is on nbb alone,
      // uniform across the warp.
      const bool otail = (L::CP > C) && nb == L::NBLK - 1;
      // GIN: the pairs just stored, and this block's row sums, kept for phase A (same rounded
      // values, same order as reading sP back, so the packing is bit-identical and skips 64 LDS)
      [[maybe_unused]] uint32_t gy[32];
      [[maybe_unused]] float gb0 = 0.f, gb1 = 0.f;
#pragma unroll
      for (int nbb = 0; nbb < 16; ++nbb) {
        const float2 b = (otail && nbb >= 8) ? make_float2(0.f, 0.f)
                                             : *reinterpret_cast<const float2*>(ob + 8 * nbb + 2 * q);
        uint32_t* r0 = reinterpret_cast<uint32_t*>(sP + (nbb >> 3) * 8192 + swz(rl, (uint32_t)((nbb & 7) * 16)) + 4 * q);
        uint32_t* r1 = r0 + 8 * 128 / 4;
        const uint32_t x0 = *r0, x1 = *r1;
        const uint32_t y0 = packB(bflo(x0) + (acc[4 * nbb] * al + b.x), bfhi(x0) + (acc[4 * nbb + 1] * al + b.y));
        const uint32_t y1 = packB(bflo(x1) + (acc[4 * nbb + 2] * al + b.x), bfhi(x1) + (acc[4 * nbb + 3] * al + b.y));
        *r0 = y0;
        *r1 = y1;
        if constexpr (GIN) { gy[2 * nbb] = y0; gy[2 * nbb + 1] = y1; }
        // Taken from the ROUNDED values that are actually stored, inside the expression that stores
        // them, so whatever a given arm writes is what gets summed. That makes the moments correct
        // independently of WB, KP, NDIV and BOUS. The dead half of a padded tail block is excluded
        // on nbb alone, exactly as the bias above is.
        if constexpr (STATS) if (!(otail && nbb >= 8)) {
          const float a0 = bflo(y0), c0 = bfhi(y0), a1 = bflo(y1), c1 = bfhi(y1);
          gs0 += a0 + c0; gq0 = fmaf(a0, a0, fmaf(c0, c0, gq0));
          gs1 += a1 + c1; gq1 = fmaf(a1, a1, fmaf(c1, c1, gq1));
          if constexpr (GIN) { gb0 += a0 + c0; gb1 += a1 + c1; }
        }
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

      // ---- GIN phase A -----------------------------------------------------------------------
      // Centre this column block's output rows and stage them as the gin MMA's e4m3 A operand.
      //
      // Read from sP, NOT from acc. sP holds exactly the rounded bf16 that was just stored, and
      // that is what the unfused ginw90ManyK reads back from global and LayerNorms. Packing from
      // the f32 accumulator would normalize values half an ulp better than the separate kernel
      // ever sees, and the two paths would then disagree on every element for no stated reason.
      // The epilogue's STATS moments take the same care for the same reason.
      if constexpr (GIN) if (live) {
        using LG = LayWG<OT, C, WD, ROWS, RG, STG, GNSLOT, WRES, WBUF, KSP>;
        // The live width of this block. On a padded tail, columns 64..127 came from TMA zero fill
        // and are not channels; dividing by 128 there would pull the mean towards zero.
        const int lw = (C - nb * 128) < 128 ? (C - nb * 128) : 128;
        const float* gam = p.gg + nb * 128;
#define GIN_AT(nbb) (reinterpret_cast<const uint32_t*>(                                            \
            sP + ((nbb) >> 3) * 8192 + swz(rl, (uint32_t)(((nbb) & 7) * 16)) + 4 * q))

        // Pass 1: this block's row sums. The four lanes sharing a g hold the row's 128 columns,
        // so one butterfly over q (xor 1 and 2) makes each sum whole -- the same reduction the
        // STATS block above uses, for the same reason.
        float b0s = gb0, b1s = gb1;   // (summed in the epilogue loop, from the stored values)
#pragma unroll
        for (int o = 1; o <= 2; o <<= 1) {
          b0s += __shfl_xor_sync(0xffffffffu, b0s, o);
          b1s += __shfl_xor_sync(0xffffffffu, b1s, o);
        }
        const float m0 = b0s / (float)lw, m1 = b1s / (float)lw;

        // Pass 2: the per-block, per-row scale. A power of two, so dividing by it here and
        // multiplying back in the drain is an exponent shift and exactly reversible -- the scale
        // buys RANGE, not precision, because e4m3 has an exponent field. A flat block gives
        // mx == 0; its scale is 1 and its packed rows are zeros, and the block still reaches the
        // answer through m_b H_b in the epilogue. That is KITE's cancellation case.
        float2 gv[16];
#pragma unroll
        for (int nbb = 0; nbb < 16; ++nbb)
          gv[nbb] = (otail && nbb >= 8) ? make_float2(0.f, 0.f) : __ldg(reinterpret_cast<const float2*>(gam + 8 * nbb + 2 * q));
        float x0m = 0.f, x1m = 0.f;
#pragma unroll
        for (int nbb = 0; nbb < 16; ++nbb) {
          if (otail && nbb >= 8) continue;
          const uint32_t x0 = gy[2 * nbb], x1 = gy[2 * nbb + 1];
          const float g0 = gv[nbb].x, g1 = gv[nbb].y;
          x0m = fmaxf(x0m, fmaxf(fabsf((bflo(x0) - m0) * g0), fabsf((bfhi(x0) - m0) * g1)));
          x1m = fmaxf(x1m, fmaxf(fabsf((bflo(x1) - m1) * g0), fabsf((bfhi(x1) - m1) * g1)));
        }
#pragma unroll
        for (int o = 1; o <= 2; o <<= 1) {
          x0m = fmaxf(x0m, __shfl_xor_sync(0xffffffffu, x0m, o));
          x1m = fmaxf(x1m, __shfl_xor_sync(0xffffffffu, x1m, o));
        }
        const float sc0 = (x0m > 0.f) ? exp2f(ceilf(log2f(x0m * (1.f / 448.f)))) : 1.f;
        const float sc1 = (x1m > 0.f) ? exp2f(ceilf(log2f(x1m * (1.f / 448.f)))) : 1.f;
        const float i0 = 1.f / sc0, i1 = 1.f / sc1;

        // The block processed LAST is the one whose packed rows go to the dead pool, and under
        // BOUS that is block 0 on an odd tile rather than block NBLK-1. Every other block takes a
        // slot in the A region, closing the gap the last one leaves.
        const int lastNb = (BOUS && (k & 1)) ? 0 : L::NBLK - 1;
        const bool isLast = nb == lastNb;
        const int aslot = nb > lastNb ? nb - 1 : nb;

        // Pack. Two adjacent columns a lane owns become two adjacent bytes: swz128 XORs the byte
        // offset with a multiple of 16, which leaves the low four bits alone, so an even column
        // and the one above it stay a 2-byte aligned pair.
        //
        // The last block cannot be stored here. Its destination is the dead tile pool, which is
        // the tiles -- including the sP this loop is still reading. So it is packed to registers
        // (16 nbb x 2 rows x 2 bytes = 16 u32 a thread, which is WARP's count in #8124573341) and
        // written only after a CTA-wide rendezvous below. Every other block's destination is the
        // A region, which overlaps nothing live, so it is stored immediately.
        uint8_t* astg = LG::aStage(smem, wg) + aslot * ROWS * 128;
#pragma unroll
        for (int nbb = 0; nbb < 16; ++nbb) {
          uint32_t w0 = 0, w1 = 0;
          if (!(otail && nbb >= 8)) {
            const uint32_t x0 = gy[2 * nbb], x1 = gy[2 * nbb + 1];
            const float g0 = gv[nbb].x, g1 = gv[nbb].y;
            w0 = gcvt_e4x2((bflo(x0) - m0) * g0 * i0, (bfhi(x0) - m0) * g1 * i0);
            w1 = gcvt_e4x2((bflo(x1) - m1) * g0 * i1, (bfhi(x1) - m1) * g1 * i1);
          }
          if (isLast) {
            ghold[2 * nbb] = (uint16_t)w0;
            ghold[2 * nbb + 1] = (uint16_t)w1;
          } else {
            *reinterpret_cast<uint16_t*>(astg + gswz128((uint32_t)gPackSlot((int)rl), (uint32_t)(8 * nbb + 2 * q))) = (uint16_t)w0;
            *reinterpret_cast<uint16_t*>(astg + gswz128((uint32_t)gPackSlot((int)rl + 8), (uint32_t)(8 * nbb + 2 * q))) = (uint16_t)w1;
          }
        }
#undef GIN_AT

        // Means and scales go to shared memory rather than to registers. They are indexed by nb,
        // which BOUS makes a runtime value, and a register array under a runtime index is local
        // memory, not registers -- the one place where holding them per thread would quietly cost
        // a spill per block instead of saving a store.
        if (q == 0) {
          const int ix0 = (wg * ROWS + (int)rl) * L::NBLK + nb, ix1 = ix0 + 8 * L::NBLK;
          float* mm = LG::means(smem);
          mm[ix0] = m0;  mm[ix1] = m1;
          float* ss = LG::scales(smem);
          // a zero block records scale 0, not its divisor's 1, so it cannot set the row scale (WARP #8134324741)
          ss[ix0] = x0m > 0.f ? sc0 : 0.f; ss[ix1] = x1m > 0.f ? sc1 : 0.f;
        }
      }
    }
    // ---- GIN phase B ---------------------------------------------------------------------------
    // The column gin of this tile, from the e4m3 A blocks phase A staged. For output block b:
    //   tot = sum_kb sc_kb * (A_kb . W_kb)                    (one wgmma chain per k block)
    //   v   = 16 * (r * (tot + sum_{kb>=1} (m_kb - m_0) H_kb) + B)
    // which is ginw90ManyK's accumulator in its own units (its A is 16 * LN(x)), so the stores
    // below are ManyK's PACK epilogue, unchanged. test_ginproj.cu checked the algebra at 256-512.
    if constexpr (GIN) {
      using LG = LayWG<OT, C, WD, ROWS, RG, STG, GNSLOT, WRES, WBUF, KSP>;
      GinRing<LG> rg(smem);
      const uint32_t rl = 16 * wiw + g;
      // the row moments, from the same rounded values the pair store wrote (the STATS sums)
      float ms0 = gs0, mq0 = gq0, ms1 = gs1, mq1 = gq1;
#pragma unroll
      for (int o = 1; o <= 2; o <<= 1) {
        ms0 += __shfl_xor_sync(0xffffffffu, ms0, o); mq0 += __shfl_xor_sync(0xffffffffu, mq0, o);
        ms1 += __shfl_xor_sync(0xffffffffu, ms1, o); mq1 += __shfl_xor_sync(0xffffffffu, mq1, o);
      }
      const float mu0 = ms0 * (1.f / C), mu1 = ms1 * (1.f / C);
      const float rs0 = rsqrtf(fmaxf(mq0 * (1.f / C) - mu0 * mu0, 0.f) + 1e-5f);
      const float rs1 = rsqrtf(fmaxf(mq1 * (1.f / C) - mu1 * mu1, 0.f) + 1e-5f);
      // This warpgroup's tiles are dead (every load landed, every store was read) ...
      barSync(1 + wg);
      if (wiw == 0 && lane == 0) gbArrive(rg.rBar);
      // ... and every warpgroup's, before the last block's rows go into the pool.
      GW_CSYNC();
      const int lastNb = (BOUS && (k & 1)) ? 0 : L::NBLK - 1;
      uint8_t* lst = smem + LG::LAST_O + wg * ROWS * 128;
      if (live) {
#pragma unroll
        for (int nbb = 0; nbb < 16; ++nbb) {
          *reinterpret_cast<uint16_t*>(lst + gswz128((uint32_t)gPackSlot((int)rl), (uint32_t)(8 * nbb + 2 * q))) = ghold[2 * nbb];
          *reinterpret_cast<uint16_t*>(lst + gswz128((uint32_t)gPackSlot((int)rl + 8), (uint32_t)(8 * nbb + 2 * q))) = ghold[2 * nbb + 1];
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      }
      if (q == 0) { LG::rss(smem)[wg * ROWS + (int)rl] = rs0; LG::rss(smem)[wg * ROWS + (int)rl + 8] = rs1; }
      barSync(1 + wg);
      // ManyK's stmatrix V form (LF_GINW90_V_STMATRIX, the shipped one): physical accumulator row r holds key
      // packRow(r), because phase A staged key k at row packSlot(k). Everything per key is read by key.
      const int k0 = 16 * wiw + gPackRow(g), k1 = 16 * wiw + gPackRow(g + 8);
      const float* mm0 = LG::means(smem) + (wg * ROWS + k0) * L::NBLK;
      const float* mm1 = LG::means(smem) + (wg * ROWS + k1) * L::NBLK;
      const float* sc0p = LG::scales(smem) + (wg * ROWS + k0) * L::NBLK;
      const float* sc1p = LG::scales(smem) + (wg * ROWS + k1) * L::NBLK;
      const float rk0 = LG::rss(smem)[wg * ROWS + k0], rk1 = LG::rss(smem)[wg * ROWS + k1];
      const float scQ = gScaleOf(p.gi.mxQBits), inv = 1.f / (16.f * scQ);
      const float invQ = inv * (p.gi.qScaleLog2e * 0.25f), invK = inv * 4.f, invG = inv * 16.f, invV = inv * 0.0625f;
      const float invB = p.gi.bias ? (1.4426950408889634f / (16.f * gScaleOf(p.gi.mxBBits))) : 0.f;
      const unsigned nn = (unsigned)p.n, KT = (nn + 63u) / 64u, prow = (unsigned)ar, kt = (unsigned)b0 / 64u;
      const uint32_t sb_u = su(LG::stage(smem, wg));
      const bool elect = wiw == 0 && lane == 0;
      const int mtx = lane >> 3;
      const int srow = 16 * wiw + gPackRow(lane & 15);
      const uint32_t sw64 = (uint32_t)((srow >> 1) & 3);
      const uint32_t aLast = su(lst), aBase = su(LG::aStage(smem, wg));
#define GIN_A(kb) ((kb) == lastNb ? aLast : aBase + (uint32_t)(((kb) > lastNb ? (kb) - 1 : (kb)) * ROWS * 128))
      // One scale a row. Phase A scaled each block by its own power of two because the row's later
      // blocks did not exist yet; now they all do, so shift every block onto the row's largest scale
      // (exact: a power of two <= 1 in f16, then one e4m3 rounding only where a value goes subnormal)
      // and the k blocks chain in ONE accumulator, as ManyK's do, with no wait between them.
      {
        auto shiftE4 = [](uint32_t w, __half2 f) -> uint32_t {
          uint32_t lo, hi, r;
          asm("{.reg .b16 a, b; mov.b32 {a, b}, %2; cvt.rn.f16x2.e4m3x2 %0, a; cvt.rn.f16x2.e4m3x2 %1, b;}" : "=r"(lo), "=r"(hi) : "r"(w));
          __half2 l = __hmul2(*reinterpret_cast<__half2*>(&lo), f), h = __hmul2(*reinterpret_cast<__half2*>(&hi), f);
          const uint32_t ul = *reinterpret_cast<uint32_t*>(&l), uh = *reinterpret_cast<uint32_t*>(&h);
          asm("{.reg .b16 a, b; cvt.rn.satfinite.e4m3x2.f16x2 a, %1; cvt.rn.satfinite.e4m3x2.f16x2 b, %2; mov.b32 %0, {a, b};}" : "=r"(r) : "r"(ul), "r"(uh));
          return r;
        };
        const int t = 32 * wiw + lane, slot = t >> 1, key = gPackRow(slot);
        float* sp = LG::scales(smem) + (wg * ROWS + key) * L::NBLK;
        float S = 0.f;
#pragma unroll
        for (int kb = 0; kb < L::NBLK; ++kb) S = fmaxf(S, sp[kb]);   // (zero blocks record 0)
        if (S == 0.f) S = 1.f;                                         // the whole row is zero
        if (live) {
#pragma unroll
          for (int kb = 0; kb < L::NBLK; ++kb) {
            const float f = sp[kb] / S;
            if (f != 1.f && sp[kb] > 0.f) {   // (a zero block is already all zero codes)
              const __half2 f2 = __float2half2_rn(f);
              const uint32_t a = GIN_A(kb) + (uint32_t)(slot * 128 + 64 * (t & 1));
#pragma unroll
              for (int v = 0; v < 4; ++v) {
                uint32_t w0, w1, w2, w3;
                asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(w0), "=r"(w1), "=r"(w2), "=r"(w3) : "r"(a + 16u * v) : "memory");
                w0 = shiftE4(w0, f2); w1 = shiftE4(w1, f2); w2 = shiftE4(w2, f2); w3 = shiftE4(w3, f2);
                asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" :: "r"(a + 16u * v), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory");
              }
            }
          }
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        }
        barSync(1 + wg);              // both halves of every row have read the old scales
        if ((t & 1) == 0) {
#pragma unroll
          for (int kb = 0; kb < L::NBLK; ++kb) sp[kb] = S;
        }
        barSync(1 + wg);
      }
#pragma unroll 1
      for (int b = 0; b < LG::NB; ++b) {
        float tot[64];
        // ping-pong (ManyK's PP order): warpgroup wg issues its chain only after wg-1 has issued
        // the same block's, so one group's epilogue runs under the other's products. NB is even
        // (C/32 at C % 64 == 0), so the parity restarts with every tile.
        static_assert(LG::NB % 2 == 0, "order parity assumes an even block count");
        gbWait(rg.ord + wg, (uint32_t)(b & 1));
#pragma unroll
        for (int kb = 0; kb < L::NBLK; ++kb, ++gtc) {
          const int s = (int)(gtc % LG::NSLOT);
          gbWait(rg.full + s, (uint32_t)((gtc / LG::NSLOT) & 1));
          if (live) {
            const uint64_t da = desc(GIN_A(kb)), db = desc(su(LG::slot(smem, s)));
            const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32), blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
            wgFence();
            constexpr bool HT = (C % 128) == 64;
            if (kb == 0) {
              if (HT && L::NBLK == 1) Slab<__nv_fp8_e4m3, 0, true, true>::go(tot, alo, ahi, blo, bhi);
              else                    Slab<__nv_fp8_e4m3, 0, true, false>::go(tot, alo, ahi, blo, bhi);
            } else {
              if (HT && kb == L::NBLK - 1) Slab<__nv_fp8_e4m3, 0, false, true>::go(tot, alo, ahi, blo, bhi);
              else                         Slab<__nv_fp8_e4m3, 0, false, false>::go(tot, alo, ahi, blo, bhi);
            }
            wgCommit();
            if (kb > 0) asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          }
          if (kb > 0) { __syncwarp(); if (lane == 0) gbArrive(rg.empty + (int)((gtc - 1) % LG::NSLOT)); }
        }
        __syncwarp();
        if (wiw == 0 && lane == 0) gbArrive(rg.ord + (wg + 1) % RG);
        if (live) { wgWait0(); fenceF(tot); }
        __syncwarp();
        if (lane == 0) gbArrive(rg.empty + (int)((gtc - 1) % LG::NSLOT));
        if (live) {
          const float S0 = sc0p[0], S1 = sc1p[0];
#pragma unroll
          for (int i = 0; i < 16; ++i) { tot[4 * i] *= S0; tot[4 * i + 1] *= S0; tot[4 * i + 2] *= S1; tot[4 * i + 3] *= S1; }
        }
        if (!live) continue;
        const float m00 = mm0[0], m10 = mm1[0];
#pragma unroll
        for (int nbb = 0; nbb < 16; ++nbb)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const float* h = LG::hbs(smem) + (128 * b + 8 * nbb + 2 * q + e);
            float cr0 = 0.f, cr1 = 0.f;
#pragma unroll
            for (int kb = 1; kb < L::NBLK; ++kb) {
              const float hk = h[kb * LG::HBC];
              cr0 = fmaf(mm0[kb] - m00, hk, cr0);
              cr1 = fmaf(mm1[kb] - m10, hk, cr1);
            }
            const float bc = h[L::NBLK * LG::HBC];
            tot[4 * nbb + e]     = 16.f * fmaf(rk0, tot[4 * nbb + e] + cr0, bc);
            tot[4 * nbb + 2 + e] = 16.f * fmaf(rk1, tot[4 * nbb + 2 + e] + cr1, bc);
          }
        // ginw90ManyK's epilogue128, K8Q8, PACK and V_STM
        uint32_t o[2][16];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int col0 = 128 * b + 64 * h, sec = col0 / C, loc0 = col0 - sec * C;
          if (sec != 2) {
            const float sc = (sec == 0) ? invQ : (sec == 1 ? invK : invG);
            const bool gate = (sec == 3) && (p.gi.qb != nullptr);
#pragma unroll
            for (int c = 0; c < 8; c += 2) {
              const int cc = 8 * h + c;
              float e0 = 0.f, e1 = 0.f, e2 = 0.f, e3 = 0.f;
              if (gate) {
                const float4 bv = __ldg(reinterpret_cast<const float4*>(p.gi.qb + loc0 + 8 * c + 4 * q));
                e0 = bv.x * 16.f; e1 = bv.y * 16.f; e2 = bv.z * 16.f; e3 = bv.w * 16.f;
              }
              const uint32_t eA0 = gcvt_e4x2(fmaf(tot[4 * cc], sc, e0), fmaf(tot[4 * cc + 1], sc, e1));
              const uint32_t eB0 = gcvt_e4x2(fmaf(tot[4 * cc + 2], sc, e0), fmaf(tot[4 * cc + 3], sc, e1));
              const uint32_t eA1 = gcvt_e4x2(fmaf(tot[4 * (cc + 1)], sc, e2), fmaf(tot[4 * (cc + 1) + 1], sc, e3));
              const uint32_t eB1 = gcvt_e4x2(fmaf(tot[4 * (cc + 1) + 2], sc, e2), fmaf(tot[4 * (cc + 1) + 3], sc, e3));
              o[h][c] = eA0 | (eA1 << 16);
              o[h][c + 1] = eB0 | (eB1 << 16);
            }
          } else {
#pragma unroll
            for (int c = 0; c < 8; ++c) o[h][c] = gPackV(tot + 4 * (8 * h + c), invV, g);
          }
        }
        if (elect) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        barSync(1 + wg);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int sec = (128 * b + 64 * h) / C;
          const uint32_t sb = sb_u + (uint32_t)(h * 8192);
          if (sec != 2) {
#pragma unroll
            for (int c2 = 0; c2 < 2; ++c2) {
              const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
              const uint32_t at = sec == 1 ? (uint32_t)c2 * 2048u + (uint32_t)srow * 32u + (((uint32_t)(mtx >> 1) ^ (((uint32_t)srow >> 2) & 1u)) << 4)
                                           : (uint32_t)srow * 64u + ((gran ^ sw64) << 4);
              gstsm_x4(sb + at, o[h][4 * c2], o[h][4 * c2 + 1], o[h][4 * c2 + 2], o[h][4 * c2 + 3]);
            }
          } else {
            gStoreV(sb, wiw, lane, o[h]);
          }
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + wg);
        if (elect && prow < nn) {
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int col0 = 128 * b + 64 * h, sec = col0 / C, loc0 = col0 - sec * C;
            const uint32_t sb = sb_u + (uint32_t)(h * 8192);
            if (sec == 1) {
              const uint64_t d = (uint64_t)(p.gi.kvPack + (((size_t)(prow >> 2) * KT + kt) * p.gi.heads + (loc0 >> 5)) * 16384u + (prow & 3u) * 2048u);
              gbulk_store(d, sb, 2048u);
              gbulk_store(d + 16384u, sb + 2048u, 2048u);
            } else if (sec == 2) {
              gtma_store3(&p.gi.tm_vt, sb, (int)((prow & 3u) * 128u), 0, (int)(((prow >> 2) * KT + kt) * (unsigned)p.gi.heads) + (loc0 >> 5));
            } else {
              gtma_store3(&p.gi.tm_o8, sb, (sec == 0 ? 0 : C) + loc0, (int)(kt * 64u), (int)prow);
            }
          }
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
      }
      // The 16-wide pair-bias projection: the same A blocks against the bias weight's NBLK blocks.
      {
        float tot[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) tot[i] = 0.f;
#pragma unroll 1
        for (int kb = 0; kb < L::NBLK; ++kb, ++gtc) {
          const int s = (int)(gtc % LG::NSLOT);
          gbWait(rg.full + s, (uint32_t)((gtc / LG::NSLOT) & 1));
          if (live) {
            float acc[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = 0.f;
            const uint64_t da = desc(GIN_A(kb)), db = desc(su(LG::slot(smem, s)));
            const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32), blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
            wgFence();
            gmma16<0, 0>(acc, alo, ahi, blo, bhi, 0u);
            gmma16<32, 32>(acc, alo, ahi, blo, bhi, 1u);
            gmma16<64, 64>(acc, alo, ahi, blo, bhi, 1u);
            gmma16<96, 96>(acc, alo, ahi, blo, bhi, 1u);
            wgCommit();
            wgWait0();
            fenceF(acc);
            const float c0 = sc0p[kb], c1 = sc1p[kb];
#pragma unroll
            for (int c = 0; c < 2; ++c) {
              tot[4 * c]     = fmaf(c0, acc[4 * c],     tot[4 * c]);
              tot[4 * c + 1] = fmaf(c0, acc[4 * c + 1], tot[4 * c + 1]);
              tot[4 * c + 2] = fmaf(c1, acc[4 * c + 2], tot[4 * c + 2]);
              tot[4 * c + 3] = fmaf(c1, acc[4 * c + 3], tot[4 * c + 3]);
            }
          }
          __syncwarp();
          if (lane == 0) gbArrive(rg.empty + s);
        }
        if (live && p.gi.bias) {
#pragma unroll
          for (int rr = 0; rr < 2; ++rr) {
            const unsigned tok = kt * 64u + (unsigned)(rr ? k1 : k0);
            if (tok >= nn || prow >= nn) continue;
            const float* mr = rr ? mm1 : mm0;
            const float rsr = rr ? rk1 : rk0;
            // ginw90's storeBias16 with tr = true: a = tok, b_ = prow
            const size_t ii = p.gi.swap ? prow : tok, jj = p.gi.swap ? tok : prow;
#pragma unroll
            for (int c = 0; c < 2; ++c)
#pragma unroll
              for (int e = 0; e < 2; ++e) {
                const int hh = 8 * c + 2 * q + e;
                if (hh < p.gi.heads) {
                  const float* h = LG::hbs(smem) + (LG::NQ + hh);
                  float cr = 0.f;
#pragma unroll
                  for (int kb = 1; kb < L::NBLK; ++kb) cr = fmaf(mr[kb] - mr[0], h[kb * LG::HBC], cr);
                  const float v = 16.f * fmaf(rsr, tot[4 * c + 2 * rr + e] + cr, h[L::NBLK * LG::HBC]);
                  p.gi.bias[((size_t)hh * nn + ii) * p.gi.stride + jj] = __float2half(invB * v);
                }
              }
          }
        }
      }
#undef GIN_A
      // nothing of this tile may be overwritten by the next one's loads until every warpgroup is done
      GW_CSYNC();
    }
    // The four lanes of a row hold quarters of its channels; one butterfly over 2 lanes makes the
    // sums whole. `live` matters: with WSHARE a dry warpgroup still runs every barrier with t = 0,
    // and must not write row 0's moments (KITE, issue 5 #8109215018).
    if constexpr (STATS) if (live && p.stats) {
#pragma unroll
      for (int o = 1; o <= 2; o <<= 1) {
        gs0 += __shfl_xor_sync(0xffffffffu, gs0, o); gq0 += __shfl_xor_sync(0xffffffffu, gq0, o);
        gs1 += __shfl_xor_sync(0xffffffffu, gs1, o); gq1 += __shfl_xor_sync(0xffffffffu, gq1, o);
      }
      if (q == 0) {
        // pairtrack builds mp with dims {C, n, n} and strides {C*2, n*C*2}, so the element at
        // (i, j) is linear j + i * n. For tr == false the row index is the SECOND coordinate, so
        // the slot is colA * n + rowA -- and the eight storing lanes hold consecutive rowA, which
        // makes that order 128 contiguous bytes rather than eight strided sectors.
        const int rowA = b0 + 16 * (int)wiw + (int)g, colA = p.a0 + ar;
        if (colA < p.n) {
          const bool tr = p.tr;
          if (rowA < p.n) {
            const size_t ix = tr ? (size_t)rowA * p.n + colA : (size_t)colA * p.n + rowA;
            p.stats[ix] = make_float2(gs0, gq0);
          }
          if (rowA + 8 < p.n) {
            const size_t ix = tr ? (size_t)(rowA + 8) * p.n + colA : (size_t)colA * p.n + (rowA + 8);
            p.stats[ix] = make_float2(gs1, gq1);
          }
        }
      }
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}

}  // namespace goutw90
#endif
