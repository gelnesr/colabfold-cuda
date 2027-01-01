// tout90_decl.cuh - tout90's parameter blocks, layouts and kernel declarations. The bodies: tout90_kernels.cuh, compiled in tout90_tu.cu alone; the launchers: tout90.cuh
#pragma once
#include "gin90_dev.cuh"
#include "flash_tc5_dev.cuh"
namespace tout90 {
constexpr int C = 128, KS = C / 16, STG = 49152;                    // a stage: the product tile 16 KB, the gate tile 16 KB, the pair tile 16 KB
template <int R, int NST> struct Lay {
  static constexpr int W_O = R * NST * STG, GB_O = W_O + 32768, BAR_O = GB_O + 2 * C * 4, SMEM = BAR_O + (R * NST + 1) * 8 + 1024, NTHR = R * 128;
};
static_assert(Lay<4, 1>::SMEM <= 232448 && Lay<2, 2>::SMEM <= 232448, "tout90 shared memory");

struct Params {
  CUtensorMap mprod;         // the product bf16 [C][Lp][Lp]: dims {Lp, Lp, C}, box {64, 1, 128}, 128B swizzle
  CUtensorMap mt2;           // the gate f16 [Lp Lp][C]: dims {C, Lp Lp, 1}, box {64, 64, 1}, 128B swizzle
  CUtensorMap mp;            // the pair bf16 [L][L][C]: dims {C, L, L}, box {64, 64, 1}, 128B swizzle
  CUtensorMap mw;            // Wout K-major f16 [C (n)][C (k)]: dims {C, C, 1}, box {64, 128, 1}, 128B swizzle
  const float* gamma; const float* beta;
  const float* ob;           // (the output projection's bias, AlphaFold 2's; or null)
  int L, Lp, tilesRow, tiles;
};
template <int R, int NST>
__global__ void __launch_bounds__(R * 128, 1) tout90K(const __grid_constant__ Params p);

// ---- gated output kernel: computes sigmoid(LN_in(pair) Wg + gb) from the pair tile already loaded for the residual,
// eliminating tin90's t2 write & read (134 MB/call at 512 tokens, 536 MB/call at 1,024). Each of R warpgroups streams
// 64-position tiles through NST private 32 KB stages (prod 16 KB + pair 16 KB); Wout (32 KB) and Wg (32 KB) stay resident.
constexpr int STGG = 32768;
template <int R, int NST> struct LayG {
  static constexpr int WO_O = R * NST * STGG, WG_O = WO_O + 32768, F_O = WG_O + 32768;
  static constexpr int BAR_O = F_O + 4 * C * 4, SMEM = BAR_O + (R * NST + 1) * 8, NTHR = R * 128;
};
static_assert(LayG<2, 2>::SMEM <= 232448, "toutg90 shared memory");
__global__ void foldLnK(const half* __restrict__ w, const float* __restrict__ g, const float* __restrict__ b, const float* __restrict__ bias0,
 half* __restrict__ t, float* __restrict__ bias, int rnd = 0);
struct Folded { const half* w; const float* bias; };
__global__ void toutPackE8K(const half* w, uint8_t* out, float scale, int trim = 0);
__global__ void toutAbsMaxK(const half* w, int n, unsigned* out);

// (opus: every reader of the contraction's product is bounded at L - its padding rows and columns >= L are never read, the
// tensor maps zero-filling there - so the contraction may leave them unwritten (Fable's clipped store). Physical strides stay Lp)
struct ParamsG {
  CUtensorMap mprod, mp, mwo, mwg;
  const float *gc, *bc, *gi, *bi, *ob, *gb;
  int L, Lp, tilesRow, tiles;
  // (claude, AF3_TOUT_TAIL: a row's last w <= 8 positions are tiled ACROSS rows - 8 rows of 8 positions a tile, the tensor maps
  // mprodT / mpT with those boxes - instead of one mostly-empty 64-wide tile a row. Each position's arithmetic is its own, so the
  // bytes are the same; the tiles are fewer: 200 tokens 800 -> 625. tilesRow is then the FULL tiles a row and tailRows the rows a
  // tail tile holds, 0 for none. The general mechanism takes w' = 16 / 32 too; they measured flat, so the host takes only 8)
  CUtensorMap mprodT, mpT;
  int tailRows;
  uint32_t e8kg = zs::HALF2; float e8io = 1.f;   // (E8: 0.5 x 2^-swg as bf16x2, 2^-swo)
};
template <int R, int NST, bool FOLD = false, bool E8 = false>
__global__ void __launch_bounds__(R * 128, 1) toutg90K(const __grid_constant__ ParamsG p);

// ---- fused toutg90K(in) + gin90K(row) (128-ch pairformer, 8-bit K8+Q8 & 16-bit --no-fp8):
// computes pair_new = pair + (LN_c(prod) Wo) * sigmoid(LN_in(pair) Wg), stores pair_new via TMA,
// then LayerNorms rounded bf16 pair_new directly in registers (exact mmaRS A-fragment layout, zero SMEM sX),
// runs Wq, Wk, Wv (m64n128k16 RS) and 4-head Wb (m64n8k16 RS, 2 KB resident), stages Q/K/V in the dead
// sProd buffer (16 KB/WG), and hides next-tile sP/sProd TMA loads behind Wk/Wv/Wb and LN_in+Wg.
// Packs 4x16 right-edge tiles when 1 <= L % 64 <= 16 (261, 522, 783, ...).
struct FuseGin {
  bool want = false, done = false, k8 = false, q8 = false;
  const float *g_gin = nullptr, *b_gin = nullptr;
  const half *Wq = nullptr, *Wb = nullptr;
  half *out = nullptr, *bias = nullptr;
  int heads = 0, stride = 0;
  float qs = 0.f;
  float vScale = 1.f;   // (V written as vScale x V: flash90's half P[V|1] accumulators' headroom, undone in its write-out;
                        // 1 whenever the consumer is not a half-accumulator flash90 form - fl90::GATE_OUT decides both)
  float qhs = 0.f; bool qh = false;   // (QH, flash90.cuh: qhs armed by the caller = the f16 queries' scale; qh = they were written so)
  float vShift = 0.f;   // (V shift, gout90::qkvVShift: set by toutGin where its folded q|k|v rows carried it; last, the caller's initializer is positional)
};

// (#1237 K1, AF3_ROWCOL1=1, 16a2 level 2, default off) Dual Row+Col Q/K/V/B emission from one LN(z) in toutGinBoth90K_16_3WG.
struct FuseGinCol {
  bool want = false, done = false, swapBias = false;
  const float *g_gin = nullptr, *b_gin = nullptr;
  const half *Wq = nullptr, *Wb = nullptr;
  half *out = nullptr, *bias = nullptr;
  uint8_t *blk32k = nullptr;
  int heads = 0, stride = 0, T = 0;
  float vScale = 1.f, qhs = 0.f, vShift = 0.f;
  bool qh = false, qPk = false, qCompact = false, q8_16 = false, blk32kOnly = false, biasT16 = false;
};

struct ParamsTGB16_3 {
  CUtensorMap mprod, mp, mwo, mwg, mwqkv_row, mwqkv_col;
  CUtensorMap mo8_row, mk8t_row;
  const half *wbRowKm, *wbColKm;
  const float *bc, *bi;
  float *dAmax;
  const float *dEpsScaled;
  half *bias_row, *bias_col;
  uint8_t *col_q8;
  uint8_t *col_blk32k;
  int L, tiles, stride, T;
  float qhs, vs_row, vs_col;
  bool qPk, swapColBias;
  unsigned* pvOvf;
  const unsigned* orbitRowLive;   // null => dense; else [L4] 64-key bitmasks per (row-group, head)
  const unsigned* orbitColLive;   // null => dense; else [L4] 64-key bitmasks per (col-group, head)
  CUtensorMap orbitRowKv;         // single-head 4D Blk32K view of mk8t_row ({32, 64, 1, 1})
};

template <int P8>
struct LayTGB16_3 {
  static constexpr int RW = 3, NTHR = 384;
  static constexpr int PROD_STRIDE = (P8 == 2) ? 8192 : 16384;
  static constexpr int P_O     = 0;
  static constexpr int PROD_O  = 49152;
  static constexpr int WO_O    = PROD_O + 3 * PROD_STRIDE;
  static constexpr int WG_O    = WO_O + 32768;
  static constexpr int WRING_O = WG_O + 32768;
  static constexpr int WBR_O   = WRING_O + 65536;
  static constexpr int WBC_O   = WBR_O + 1024;
  static constexpr int FB_O    = WBC_O + 1024;
  static constexpr int BAR_O   = FB_O + 512;
  static constexpr int SMEM    = BAR_O + 128;
};
static_assert(LayTGB16_3<0>::SMEM <= 232448, "LayTGB16_3<0> SMEM");
static_assert(LayTGB16_3<2>::SMEM <= 232448, "LayTGB16_3<2> SMEM");
template <int P8, bool KVRND, bool SH = false, bool SEL = false>
__global__ void __launch_bounds__(384, 1) toutGinBoth90K_16_3WG(const __grid_constant__ ParamsTGB16_3 p);
struct E8W { const uint8_t* w = nullptr; float inv = 0.f; };

struct LayTG {
  static constexpr int R = 2, STG = 32768;          // per WG: 16 KB sProd/sY + 16 KB sP
  static constexpr int WO_O = R * STG;              // 65,536
  static constexpr int WG_O = WO_O + 32768;         // 98,304
  static constexpr int WQKV_O = WG_O + 32768;       // 131,072 (96 KB = 2 k-chunks x 3 x 16 KB)
  static constexpr int WB_O = WQKV_O + 98304;       // 229,376 (2 KB = 2 k-chunks x 1 KB, m64n8k16)
  static constexpr int BAR_O = WB_O + 2048;         // 231,424
  static constexpr int FB_O = BAR_O + 64;           // the folded biases: the output's f32 [128], then the gate's 0.5 x bias f16x2 [64]
  static constexpr int SMEM = FB_O + 768;           // 232,256 <= 232,448
  static constexpr int NTHR = R * 128;
};
template <int RW = 2, bool E8_COMPACT = false, bool QKV8 = false, int STG_EXTRA = 0> struct LayTG_ {
  static constexpr int R = RW, STG = 32768 + STG_EXTRA;          // per WG: 16 KB sProd/sY + 16 KB sP (+ optional sV)
  static constexpr int WO_O   = R * STG;
  static constexpr int WG_O   = WO_O + ((E8_COMPACT || QKV8) ? 16384 : 32768);
  static constexpr int WQKV_O = WG_O + ((E8_COMPACT || QKV8) ? 16384 : 32768);
  static constexpr int BAR_O  = WQKV_O + (QKV8 ? 50176 : 100352);     // HACC embeds B inside [WQKV_O .. WQKV_O + 100352] (or 50176 for QKV8 int8)
  static constexpr int FB_O   = BAR_O + ((E8_COMPACT || QKV8) ? 96 : 64);
  static constexpr int SMEM   = FB_O + (QKV8 ? 576 : (E8_COMPACT ? 512 : 768));
  static constexpr int NTHR   = R * 128;
};
static_assert(LayTG::SMEM <= 232448, "toutGin90 shared memory");
static_assert(LayTG_<3, true>::SMEM <= 232448, "toutGin90 3WG E8 shared memory");
static_assert(LayTG_<3, true, true>::SMEM <= 232448, "toutGin90 3WG QKV8 shared memory");
static_assert(LayTG_<3, true, true, 8192>::SMEM + 256 <= 232448, "toutGin90 3WG QKV8 SV shared memory");

struct ProdP8Cfg {
  int mode = 0; // 0 = BF16, 1 = BF16 + pass-0 amax out, 2 = E4M3 prod read, 3 = int8 prod read and int8 planes out (#727)
  float* dAmax = nullptr;
  const float* dEpsScaled = nullptr;
  bool ran = false;
  const float *i8A = nullptr, *i8B = nullptr, *i8D = nullptr;      // (#727, mode 3: float[128] each - code = plane value x i8A / i8B; prod value = code x i8D)
  bool i8Able = false;      // (#727, fable: set by any launch that went through the branch holding the int8 instance - pass 1 learns it)
};

struct ParamsTG {
  CUtensorMap mprod, mprodE, mp, mpE, mwo, mwg, mwqkv, mwb, mo, moE, mo8, mo8E;
  float* dAmax = nullptr;
  const float* dEpsScaled = nullptr;
  const float *gc, *bc, *gi, *bi, *g_gin, *b_gin;
  half* bias;
  int L, Lp, bodyCols, bodyTiles, edgeTiles, tiles, heads, stride;
  float q8s;
  float qhs = 0.f;   // QH: the f16 queries' scale (0 = unscaled; flash90.cuh's QH)
  float vs = 1.f;   // (FUSE_GIN.vScale: the V epilogue's factor, a power of two)
  int pf = 0;   // (AF3_TG_PF: the next tile's product loaded as soon as this one is in registers, and into registers before the
                // q / k / v / g epilogues take its buffer - its latency was 16% of the kernel's stall samples)
  uint32_t e8kg = zs::HALF2; float e8io = 1.f;   // (E8: 0.5 x 2^-swg as bf16x2, 2^-swo)
  bool edgeFirst = false;   // (AF3_TG_EDGE: tiles in reverse, the edge tiles first - H100A bd77ccd3 via neon 95d11b3a)
  CUtensorMap mv8t;          // (PV8T, #323) e4m3 V^T tiles: bytes {64, T * 128, L}, box {64, 128, 1}, 64B swizzle
  bool v8t = false; uint32_t v8sc = 0x4c004c00u;   // (the f16 V's factor to V/16, a power of two as f16x2)
  bool v8only = false;   // (AF3_V8ONLY: no f16 V store - fl90::V8T_ONLY; with it no qkvg K8 store either)
  CUtensorMap mk8t;          // (K8T: e4m3 K; Blk32K when !K8: f16 [rg4*4+h][8*T][64][32] SW64)
  int k8tT = 0; bool k8tOn = false, kv8p = false, qPk = false;
  bool blk32kOn = false, blk32kOnly = false;
  const float* i8D = nullptr;      // (#727, PROD_MODE 3: product value = code x i8D of its channel)
  bool q8_16 = false;              // (#1122 BIO-RAT Q8E4: store pre-scaled 16a2 Q in E4M3, decoded to FP16 in flash90)
  uint8_t kvrnd8 = 0;              // (#1163: 8a2 QKV8 analytic scaled truncation: 0=off, 1=q1k2v0, 2=q1k2v1, 3=q1k1v1)
  unsigned* pvOvf = nullptr;
  // (#1223b Stage 2: fused XOR4/XOR8 4:1 K/V store for regular interior tiles)
  const int* tkTileSlot = nullptr;
  uint8_t* tkKvDst = nullptr;
  int tkTilesM = 0, tkRg4 = 0, tkG = 0;
  CUtensorMap mtkK;
  uint8_t* lmKvDst = nullptr;
  int lmRg4 = 0;
  // One bit per 64-key tile for each (four-row group, head). Null means dense.
  const unsigned* orbitLive = nullptr;
  CUtensorMap orbitK, orbitV;   // single-head views of mk8t and mv8t
};
static_assert(sizeof(ParamsTG) <= 4096, "producer argument size");
template <bool K8, bool Q8, int LM = 0, bool E8 = false, bool NE = false, int SP = 0, bool KVRND = false, bool HACC = false, int RW = 2, int PROD_MODE = 0, bool QPK16 = false, bool TK = false, bool TG_OPT = false, bool LM64 = true, bool QPK8 = false, int KR = -1>
__global__ void __launch_bounds__(RW * 128, 1) toutGin90K(const __grid_constant__ ParamsTG p);
struct QkvS8W {
  const int8_t* wQkv = nullptr;
  const int8_t* wB   = nullptr;
  const float*  dSc  = nullptr;
};

// ---- fused toutg90K(out, prod_T = triContractTN(b, a)) + tin90K(in, T=true, bf16 planes) for 16-bit --no-fp8 (AF3_TOUT_TIN16=0 off):
// Eliminates the full pair_new HBM read (70 MB/call at 522 tokens) between triangleOutgoing and triangleIncoming!
// Uses full 64 KB stages (sP[2] 32 KB + sProd/sY[2] 32 KB) + 160 KB resident sWo+sWin = 224 KB <= 227 KB,
// streaming only sWg (32 KB shared by both WGs = 16 KB/tile from L2) into sWgAll during LN_in(sP). 0 spills, bit-identical!
struct FuseTin16 {
  bool want = false, done = false;
  const float *g_in = nullptr, *b_in = nullptr, *mask = nullptr;
  const half *packedWin = nullptr;
  __nv_bfloat16 *a16 = nullptr, *b16 = nullptr;
  int L = 0, Lp = 0;
  bool use3wg = false;
};

struct LayTT16 {
  static constexpr int R = 2, WCH = 4 * 16384;
  static constexpr int SPROD_O = 0;            // 32,768 (WG0: 0..16K, WG1: 16K..32K; also shared sWg 32 KB)
  static constexpr int SP_O    = 32768;        // 32,768 (WG0: 32K..48K, WG1: 48K..64K)
  static constexpr int WO_O    = 65536;        // 32,768 (resident)
  static constexpr int WIN_O   = 98304;        // 131,072 (resident interleaved [512][128])
  static constexpr int BAR_O   = 229376;       // barriers
  static constexpr int SMEM    = 229504;       // <= 232,448
  static constexpr int NTHR    = R * 128;
};
static_assert(LayTT16::SMEM <= 232448, "toutgTin90K16 shared memory");

struct ParamsTT16 {
  CUtensorMap mprod, mprodE, mp, mpE, mwo, mwg, mwin, ma, mb, maE, mbE;
  const float *gc, *bc, *gi, *bi, *g_in, *b_in, *mask, *multSqrt;
  const uint8_t* prodPtr;
  uint16_t *a, *b;
  int L, Lp, bodyCols, bodyTiles, edgeTiles, tiles;
};
template <bool EDGE>
__global__ void __launch_bounds__(256, 1) toutgTin90K16(const __grid_constant__ ParamsTT16 p);

// ---- (Gemini/ChatGPT) fused 3-WG 16-bit toutg90K(out, prod_T = triContractTN(b16, a16)) + tin90K(in, T=true, P16 HACC HALF_G):
// Double-buffered per-WG slabs (3 x 16 KB sP + 3 x 16 KB sXY) + resident sWo (32 KB) + sWg (32 KB) + 4-slot Win ring (64 KB) + 15 mbarriers = 230,560 B <= 232,448 B.
// 100% pure 16-bit and bit-exact with separate toutg90K(FOLD) + tin90K(P16,3wg,fold,n64pp,pk,hacc,hg) in both 16p and 16a!
// AF3_TOUT_TIN16_3WG=0: off (separate 16-bit toutg90K + tin90K).
struct LayTT16_3 {
  static constexpr int R = 3;
  static constexpr int F_O    = 229376;            // 1,024 (128 f32 sOb + 64 u32 sGb; slabs/weights/Win ring offsets at kernel top)
  static constexpr int BAR_O  = 230400;            // 15 mbarriers = 120 B (<= 160 B before SMEM)
  static constexpr int SMEM   = 230560;            // <= 232,448
  static constexpr int NTHR   = (R + 1) * 128;
};
static_assert(LayTT16_3::SMEM <= 232448, "toutgTin90K16_3WG shared memory");

struct ParamsTT16_3 {
  CUtensorMap mprod, mp, mwo, mwg, mwin, ma, mb;
  const float *ob, *gb, *mask, *multSqrt;
  int L, Lp, tilesRow, tiles;
  uint8_t ptrimBits = 0;     // (#1171: 16a2 PTRIM16 1-AND dropped-bit count 3..6)
};
template <bool PTRIM = false, bool HACC = false, bool LNTR = false>
__global__ void __launch_bounds__(LayTT16_3::NTHR, 1) toutgTin90K16_3WG(const __grid_constant__ ParamsTT16_3 p);

// ---- (16a2 pb8): sibling 3-WG fused toutg+tin kernel (separate ParamsTT16P8 struct) ----
struct ParamsTT16P8 {
  CUtensorMap mprod, mp, mwo, mwg, mwin, ma, mb;
  const float *ob, *gb, *mask, *multSqrt, *dEpsScaled;
  float* dAmax;
  int L, Lp, tilesRow, tiles;
  uint8_t ptrimBits = 0;
};
template <int PROD_MODE, bool LNTR = false>
__global__ void __launch_bounds__(LayTT16_3::NTHR, 1) toutgTin90K16_3WgPb8(const __grid_constant__ ParamsTT16P8 p);

// ---- (#288, Gemini/ChatGPT) fused 3-WG E8 toutg90K(out, prod_T = triContractTN(b8, a8)) + tin90K(in, T=true, E8 HACC):
// 96 KB resident E8 weights (sWo 16K + sWg 16K + sWin 64K) + 3 x 40 KB independent WG buffers (sP 16K + sProd 16K + sOut 8K)
// = 222,288 B <= 232,448 B. Zero CTA __syncthreads() in loop, zero weight reloads, both sP(k+1) and sProd(k+1) prefetched,
// incoming LN_in stats fused into residual loop, 2x m64n64k32.f32 (REG:149 STACK:0, 0 C7512). Real pair/a8/b8 bytes exact!
// AF3_TOUT_TIN8=0: off (separate toutg90K E8 + tin90K E8).
struct FuseTin8 {
  bool want = false, done = false;
  const float* mask = nullptr;
  const uint8_t* win8 = nullptr;
  uint8_t *a8 = nullptr, *b8 = nullptr;
  int L = 0, Lp = 0;
};

struct LayTT8 {
  static constexpr int R = 3, WG_SZ = 40960;     // 16K sP + 16K sProd + 8K sOut
  static constexpr int WO_O  = R * WG_SZ;        // 122,880
  static constexpr int WG_O  = WO_O + 16384;     // 139,264
  static constexpr int WIN_O = WG_O + 16384;     // 155,648
  static constexpr int F_O   = WIN_O + 65536;    // 221,184 (128 f32 ob + 64 u32 gb_bf16, or 64 u32 ob_f16 + 64 u32 gb_f16)
  static constexpr int BAR_O = F_O + 1024;       // 222,208
  static constexpr int SMEM  = BAR_O + (2 * R + 2) * 8 + 16;  // 222,288 <= 232,448
  static constexpr int I8_O = SMEM, SMEM_I8 = SMEM + 768;      // (#727: 128 + 64 words of channel scales)
  static constexpr int NTHR  = R * 128;
};
static_assert(LayTT8::SMEM <= 232448, "toutgTin90K8 shared memory");
// (GENIE, AF3_TT8_DZ=1: R=2 warpgroups, each with a second z tile at P1_O, so the next tile's z load is issued a whole tile ahead)
struct LayTT8D {
  static constexpr int R = 2, WG_SZ = 57344;     // 16K sP + 16K sProd + 8K sOut + 16K sP1
  static constexpr int P1_O  = 40960;
  static constexpr int WO_O  = R * WG_SZ;        // 114,688
  static constexpr int WG_O  = WO_O + 16384;
  static constexpr int WIN_O = WG_O + 16384;
  static constexpr int F_O   = WIN_O + 65536;
  static constexpr int BAR_O = F_O + 1024;
  static constexpr int SMEM  = BAR_O + (3 * R + 2) * 8 + 16;
  static constexpr int I8_O = SMEM, SMEM_I8 = SMEM + 768;
  static constexpr int NTHR  = R * 128;
};
static_assert(LayTT8D::SMEM_I8 <= 232448, "toutgTin90K8H DZ shared memory");

struct ParamsTT8 {
  CUtensorMap mprod, mp, mwo, mwg, mwin, ma, mb;
  float* dAmax = nullptr;
  const float* dEpsScaled = nullptr;
  const float *ob, *gb, *mask, *multSqrt;
  int L, Lp, tilesRow, tiles;
  uint32_t e8kg; float e8io;
  const float *i8A = nullptr, *i8B = nullptr, *i8D = nullptr;      // (#727)
};
template <int PROD_MODE = 0>
__global__ void __launch_bounds__(LayTT8::NTHR, 1) toutgTin90K8(const __grid_constant__ ParamsTT8 p);
template <int PROD_MODE = 0, int I8T = 0, int DZ = 0>
__global__ void __launch_bounds__(LayTT8::NTHR, 1) toutgTin90K8H(const __grid_constant__ ParamsTT8 p);

// ---- (16a2 pb8): standalone toutg90K sibling for L=400 Outgoing (R=2, NST=2, FOLD=true, 100% FP16/FP32 HGMMA) ----
struct ParamsGPb8 {
  CUtensorMap mprod, mp, mwo, mwg;
  const float *ob, *gb, *dEpsScaled;
  float* dAmax;
  int L, Lp, tilesRow, tiles;
};
template <int PROD_MODE, bool LNTR = false>
__global__ void __launch_bounds__(256, 1) toutg90Pb8K(const __grid_constant__ ParamsGPb8 p);
}  // namespace tout90
