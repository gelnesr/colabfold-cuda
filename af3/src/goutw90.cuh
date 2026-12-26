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

// On by default. Build with --define=LF_GOUTW90=0 and the call site in pairtrack.cuh keeps its
// cuBLAS GEMM: that is the control arm, so the two benchmark arms come from one tree and differ by
// one predicate. Every number quoted at the gate in pairtrack.cuh is such a pair.
#ifndef LF_GOUTW90
#define LF_GOUTW90 1
#endif
// The top k slab of a padded width is half TMA zero fill, so half its k-steps multiply by zero and
// are skipped. Build with --define=LF_GOUTW_KTAIL=0 to emit the full tile instead: same results,
// more work, which is the control that says what the trim is worth. (KITE's LF_TRI_KTAIL in
// toutw90.cuh is the same switch for TriMul-out.)
#ifndef LF_GOUTW_KTAIL
#define LF_GOUTW_KTAIL 1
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
template <class OT, int C, int WD, int ROWS, int RG, int STG, bool WRES = true, bool CHECK = true>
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
  static constexpr int WBYTES = WRES ? WONE : RG * WONE;
  static constexpr int OB_O  = W_O + WBYTES;
  static constexpr int BAR_O = OB_O + CP * 4;
  static constexpr int SMEM  = BAR_O + (RG * STG + 1 + (WRES ? 0 : RG)) * 8 + 1024;
  static constexpr int NTHR  = RG * 128;
  static_assert(!CHECK || SMEM <= 232448, "goutw90 shared memory - this width needs the streamed ring, not residency");
  static_assert(WD % 64 == 0, "goutw90: Wd is a multiple of 64 (the TMA box's k granularity)");
  static_assert(C % 64 == 0, "goutw90: C is a multiple of 64 (the pair store's column granularity)");
  static_assert(ROWS == 64, "goutw90 v1: 64-row tiles, as gout90K");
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
};

// The fused transition's extra inputs. Derived rather than added to Params so that every existing
// instantiation - and PR #320's measured behaviour - is untouched: a kernel templated on Params
// cannot see any of this, and the projection-only path compiles to the same code it does today.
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

// Defined in goutw90_tu.cu, as gout90's tu_launchGout is: the kernel lives in its own translation
// unit so the main one does not pay to compile it. Returns false for a width with no instantiation.
bool tu_launchGoutwE8(const Params& p, int C, int Wd, int sms, cudaStream_t stream);
// The same projection PLUS the pair transition, in one kernel. Returns false for any shape not
// validated bit-exact in test_goutw90x.cu, and the caller then runs the two stages separately
// exactly as today - so a width this does not cover cannot be broken by it.
bool tu_launchGoutwTransE8(const ParamsT& p, int C, int Wd, int sms, cudaStream_t stream);

}  // namespace goutw90


// The kernel body lives in goutw90_kern.cuh, included only by goutw90_tu.cu (and the tests through
// it), so that editing the kernel does not rebuild every unit that reaches fusedtriangle.cuh.
