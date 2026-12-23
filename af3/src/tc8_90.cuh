// tc8_90.cuh - Hopper e4m3 triangle contraction (adapted from OPUS 9abdfce with zero-C7520 single-barrier bFull hoist
// and general ldA/ldC support for both C=128 AF3/Boltz-2/OB-0/OpenDDE/RF3 and C=256 Chai-1):
//   p[c][r][s] = alpha sum_k a[c][r][k] b[c][s][k]  (a, b e4m3 [C][np][ldA], K contiguous; p bf16 [C][np][ldC]; f32 accum)
// One CTA per channel (np <= 288): b's whole plane resident in SMEM (K tiled 128 + 128 + 32 bytes), a streamed in 64-row
// blocks through a 2-stage ring per warpgroup pair, 4 consumer WGs (m64n144k32, 72 acc), TMA stores overlapped with next
// block's WGMMA, PDL on both sides, 0 spills, 0 C7512/C7520.
#pragma once
#include <cuda.h>
#include <cuda_bf16.h>
#include "flash_tc5.cuh"   // tc5a::map3

inline int pdlTrigMode(const char*, int def = 0) { return def; }

namespace tc8 {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define LF_TC8 1
#else
#define LF_TC8 0
#endif
constexpr int NPMAX = 288, BROWS = 144, NWG = 4, NTHR = 128 * NWG;
constexpr int B_T = NPMAX * 128, B_T2 = NPMAX * 32, B_ALL = 2 * B_T + B_T2;
constexpr int A_T = 64 * 128, A_T2 = 64 * 32, A_STAGE = 2 * A_T + A_T2;
constexpr int C_BUF = 64 * BROWS * 2;
constexpr int SMEM = B_ALL + 4 * A_STAGE + NWG * C_BUF + 16 * 8 + 1024;
static_assert(SMEM <= 232448, "tc8 shared memory");
struct Params { CUtensorMap ma, ma2, mb, mb2, mp; int np; float alpha; int trig, k3; };
#define TC8_DEVI __device__ __forceinline__
#if LF_TC8
TC8_DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
TC8_DEVI void barInit(uint64_t* b, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(c) : "memory"); }
TC8_DEVI void barArrive(uint64_t* b) { asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(su(b)) : "memory"); }
TC8_DEVI void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(su(b)), "r"(bytes) : "memory");
}
TC8_DEVI void barWait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(su(b)), "r"(phase) : "memory");
}
TC8_DEVI void tma3(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
TC8_DEVI uint64_t desc128(uint32_t a) { return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62); }
TC8_DEVI uint64_t desc32(uint32_t a) { return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)1 << 16) | ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62); }
TC8_DEVI uint32_t packB(float lo, float hi) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
TC8_DEVI void pfTmap(const CUtensorMap* m) { asm volatile("prefetch.tensormap [%0];\n" :: "l"(m)); }
template <class... M>
TC8_DEVI void pfTmaps(const M*... ms) { (pfTmap(ms), ...); }
TC8_DEVI void mma0(float (&d)[72], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n144k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71}, %72, %73, 0, 1, 1;\n"
    : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]), "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]), "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63]), "=f"(d[64]), "=f"(d[65]), "=f"(d[66]), "=f"(d[67]), "=f"(d[68]), "=f"(d[69]), "=f"(d[70]), "=f"(d[71])
    : "l"(da), "l"(db));
}
TC8_DEVI void mma1(float (&d)[72], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n144k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71}, %72, %73, 1, 1, 1;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71])
    : "l"(da), "l"(db));
}
template <int SD>
TC8_DEVI void mma176(float (&d)[88], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n176k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
    "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
    "%80,%81,%82,%83,%84,%85,%86,%87}, %88, %89, %90, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),
      "+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),
      "+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),
      "+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87])
    : "l"(da), "l"(db), "n"(SD));
}
template <int SD>
TC8_DEVI void mma136(float (&d)[68], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n136k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67}, %68, %69, %70, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),"+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67])
    : "l"(da), "l"(db), "n"(SD));
}
#endif

__global__ void __launch_bounds__(NTHR, 1) contractK(const __grid_constant__ Params p) {
#if LF_TC8
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint8_t* sB = smem;
  uint8_t* sA = sB + B_ALL;
  uint8_t* sC = sA + 4 * A_STAGE;
  uint64_t* bFull = reinterpret_cast<uint64_t*>(sC + NWG * C_BUF);
  uint64_t* aFull = bFull + 4;
  uint64_t* aEmpty = aFull + 4;
  const int tid = threadIdx.x, wg = tid >> 7, c = blockIdx.x;
  const int R = (p.np + 63) / 64;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n prefetch.tensormap [%2];\n prefetch.tensormap [%3];\n prefetch.tensormap [%4];\n"
                 :: "l"(&p.ma), "l"(&p.ma2), "l"(&p.mb), "l"(&p.mb2), "l"(&p.mp));
    barInit(bFull, 1);
    for (int i = 0; i < 4; ++i) { barInit(aFull + i, 1); barInit(aEmpty + i, 2); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  PDL_WAIT();
  if (p.trig == 1) { PDL_TRIGGER(); }
  auto issueA = [&](int rb) {
    const int pr = rb & 1, idx = rb >> 1, st = idx & 1;
    if (idx >= 2) barWait(aEmpty + 2 * pr + st, ((idx >> 1) - 1) & 1);
    uint64_t* bar = aFull + 2 * pr + st;
    barExpect(bar, (uint32_t)(p.k3 ? A_STAGE : 2 * A_T));
    const uint32_t dst = su(sA) + (uint32_t)((2 * pr + st) * A_STAGE);
    tma3(dst, &p.ma, bar, 0, rb * 64, c);
    tma3(dst + A_T, &p.ma, bar, 128, rb * 64, c);
    if (p.k3) tma3(dst + 2 * A_T, &p.ma2, bar, 256, rb * 64, c);
  };
  if (tid == 0) {
    barExpect(bFull, (uint32_t)(p.k3 ? B_ALL : 2 * B_T));
    const int nk = p.k3 ? 3 : 2;
    for (int kt = 0; kt < nk; ++kt) {
      const uint32_t rowB = kt < 2 ? 128u : 32u;
      const CUtensorMap* m = kt < 2 ? &p.mb : &p.mb2;
      tma3(su(sB) + kt * B_T, m, bFull, kt * 128, 0, c);
      tma3(su(sB) + kt * B_T + BROWS * rowB, m, bFull, kt * 128, BROWS, c);
    }
    for (int rb = 0; rb < R && rb < 4; ++rb) issueA(rb);
  }
  const int pr = wg >> 1, h = wg & 1, lane = tid & 31, wiw = (tid >> 5) & 3, g = lane >> 2, q = lane & 3;
  const bool issuer = (tid & 127) == 0;
  uint8_t* myC = sC + wg * C_BUF;
  const uint32_t bh = su(sB) + (uint32_t)(h * BROWS * 128), bh2 = su(sB) + (uint32_t)(2 * B_T + h * BROWS * 32);
  const int colOk = p.np - h * BROWS;
  // Single hoisted bFull wait before the rb loop eliminates ptxas C7520 WGMMA serialization (-0.68 us/call).
  barWait(bFull, 0);
  for (int idx = 0, rb = pr; rb < R; ++idx, rb += 2) {
    const int st = idx & 1;
    barWait(aFull + 2 * pr + st, (idx >> 1) & 1);
    const uint32_t a0 = su(sA) + (uint32_t)((2 * pr + st) * A_STAGE);
    float d[72];
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    mma0(d, desc128(a0), desc128(bh));
#pragma unroll
    for (int ks = 1; ks < 4; ++ks) mma1(d, desc128(a0 + ks * 32), desc128(bh + ks * 32));
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) mma1(d, desc128(a0 + A_T + ks * 32), desc128(bh + B_T + ks * 32));
    if (p.k3) mma1(d, desc32(a0 + 2 * A_T), desc32(bh2));
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    if (idx > 0) {
      if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
#pragma unroll
    for (int i = 0; i < 72; ++i) { asm volatile("" : "+f"(d[i]) :: "memory"); }
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
    if (issuer) barArrive(aEmpty + 2 * pr + st);
    if (p.trig == 2 && rb + 1 == R) { PDL_TRIGGER(); }
    if (tid == 0 && idx == 0 && R > 4) issueA(4);
    const uint32_t rr = (uint32_t)(16 * wiw + g);
#pragma unroll
    for (int j = 0; j < 18; ++j) {
      *reinterpret_cast<uint32_t*>(myC + rr * 288 + (8 * j + 2 * q) * 2) = packB(p.alpha * d[4 * j], p.alpha * d[4 * j + 1]);
      *reinterpret_cast<uint32_t*>(myC + (rr + 8) * 288 + (8 * j + 2 * q) * 2) = packB(p.alpha * d[4 * j + 2], p.alpha * d[4 * j + 3]);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
    if (issuer) {
      if (colOk > 0)
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                     :: "l"(&p.mp), "r"(su(myC)), "r"(h * BROWS), "r"(rb * 64), "r"(c) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}

// Wave-balanced split-tail resident-B Hopper e4m3 triangle contraction for np in (384, 528]:
// BN=176 (3 x 176 = 528), BM=192 (3 consumer WGs + 1 producer WG = 512 thr, setmaxnreg 40/152, REG:128 STACK:0),
// B[kt] combined onto aFull[slot] on rb==rb0 so WGMMA starts after chunk 0 (46 KB), ZeroY direct STG.128/STG.64 BF16,
// fullItems = ((3*C)/sms)*sms run rb=0..2 (0 idle SMs in main waves) while remainder splits 3-way into 1-rb CTAs, PDL both sides.
struct Params528 {
  CUtensorMap ma128, ma32, mb128, mb32;
  __nv_bfloat16* out;
  int np, rowLim, colLim, ldC, fullItems;
  size_t csC;
  float alpha;
  bool pdlTrig = false;
};
constexpr int BN528 = 176, BM528 = 192, ST528 = 4;
constexpr int BT128_5 = BN528 * 128, BT32_5 = BN528 * 32, B_ALL5 = 4 * BT128_5 + BT32_5;
constexpr int AT128_5 = BM528 * 128, AT32_5 = BM528 * 32;
constexpr int SMEM528 = B_ALL5 + ST528 * AT128_5 + 16 * 8 + 1024;
static_assert(SMEM528 <= 232448, "tc8::contract528K shared memory");

template <int NKT128, bool HAS32>
__global__ void __launch_bounds__(512, 1) contract528K(const __grid_constant__ Params528 p) {
#if LF_TC8
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint8_t* sB = smem;
  uint8_t* sA = sB + B_ALL5;
  uint64_t* aFull = reinterpret_cast<uint64_t*>(sA + ST528 * AT128_5);
  uint64_t* aEmpty = aFull + ST528;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const int bid = (int)blockIdx.x;
  int item, rb0, rbEnd;
  if (bid < p.fullItems) {
    item = bid; rb0 = 0; rbEnd = 3;
  } else {
    const int sid = bid - p.fullItems;
    item = p.fullItems + sid / 3;
    rb0 = sid % 3; rbEnd = rb0 + 1;
  }
  const int c = item / 3, nb = item - c * 3;
  const int n0 = nb * BN528;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(&p.ma128));
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(&p.mb128));
    if constexpr (HAS32) {
      asm volatile("prefetch.tensormap [%0];\n" :: "l"(&p.ma32));
      asm volatile("prefetch.tensormap [%0];\n" :: "l"(&p.mb32));
    }
#pragma unroll
    for (int s = 0; s < ST528; ++s) { barInit(aFull + s, 1); barInit(aEmpty + s, 3); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  PDL_WAIT();
  if (p.pdlTrig) PDL_TRIGGER();

  constexpr int NKT = NKT128 + (HAS32 ? 1 : 0);
  if (wg == 3) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid == 384) {
      int seq = 0;
      for (int rb = rb0; rb < rbEnd; ++rb) {
        const bool firstRb = (rb == rb0);
#pragma unroll
        for (int kt = 0; kt < NKT; ++kt, ++seq) {
          const int slot = seq & 3;
          if (seq >= ST528) { barWait(aEmpty + slot, ((seq - ST528) >> 2) & 1); }
          if (kt < NKT128) {
            barExpect(aFull + slot, (uint32_t)(AT128_5 + (firstRb ? BT128_5 : 0)));
            tma3(su(sA) + (uint32_t)(slot * AT128_5), &p.ma128, aFull + slot, kt * 128, rb * BM528, c);
            if (firstRb) { tma3(su(sB) + (uint32_t)(kt * BT128_5), &p.mb128, aFull + slot, kt * 128, n0, c); }
          } else {
            barExpect(aFull + slot, (uint32_t)(AT32_5 + (firstRb ? BT32_5 : 0)));
            tma3(su(sA) + (uint32_t)(slot * AT128_5), &p.ma32, aFull + slot, NKT128 * 128, rb * BM528, c);
            if (firstRb) { tma3(su(sB) + (uint32_t)(NKT128 * BT128_5), &p.mb32, aFull + slot, NKT128 * 128, n0, c); }
          }
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 152;\n" ::: "memory");
  const uint32_t sA_wg = su(sA) + (uint32_t)(wg * 64 * 128);
  const uint32_t sA_wg32 = su(sA) + (uint32_t)(wg * 64 * 32);
  const uint32_t sB_u = su(sB);
  const float al = p.alpha;
  const bool wgLead = (wiw == 0 && lane == 0);
  const bool fullN = (n0 + BN528 <= p.colLim);
  __nv_bfloat16* cBase = p.out + (size_t)c * p.csC + n0;

  int seq = 0;
  for (int rb = rb0; rb < rbEnd; ++rb) {
    float acc[88];
#pragma unroll
    for (int kt = 0; kt < NKT; ++kt, ++seq) {
      const int slot = seq & 3, ph = (seq >> 2) & 1;
      barWait(aFull + slot, ph);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      if (kt < NKT128) {
        const uint32_t a0 = sA_wg + (uint32_t)(slot * AT128_5);
        const uint32_t b0 = sB_u + (uint32_t)(kt * BT128_5);
        const uint64_t da = desc128(a0), db = desc128(b0);
        if (kt == 0) { mma176<0>(acc, da, db); }
        else         { mma176<1>(acc, da, db); }
        mma176<1>(acc, da + 2ull, db + 2ull);
        mma176<1>(acc, da + 4ull, db + 4ull);
        mma176<1>(acc, da + 6ull, db + 6ull);
      } else {
        const uint32_t a0 = sA_wg32 + (uint32_t)(slot * AT128_5);
        const uint32_t b0 = sB_u + (uint32_t)(NKT128 * BT128_5);
        mma176<1>(acc, desc32(a0), desc32(b0));
      }
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      if (kt >= 1) {
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        if (wgLead) { barArrive(aEmpty + ((seq - 1) & 3)); }
      }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    if (wgLead) { barArrive(aEmpty + ((seq - 1) & 3)); }
    const int r0 = rb * BM528 + wg * 64 + wiw * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int gg = 0; gg < 5; ++gg) {
      const int b = gg * 16;
      const int cOff = gg * 32 + tig * 8;
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const int row = side ? r1 : r0, o = side ? 2 : 0;
        const uint32_t w0 = packB(acc[b+o+0]*al,  acc[b+o+1]*al);
        const uint32_t w1 = packB(acc[b+o+4]*al,  acc[b+o+5]*al);
        const uint32_t w2 = packB(acc[b+o+8]*al,  acc[b+o+9]*al);
        const uint32_t w3 = packB(acc[b+o+12]*al, acc[b+o+13]*al);
        const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? w0 : w1, 1);
        const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? w2 : w3, 1);
        const uint32_t p0 = (tig & 1) ? s01 : w0, p1 = (tig & 1) ? w1 : s01;
        const uint32_t q0 = (tig & 1) ? s23 : w2, q1 = (tig & 1) ? w3 : s23;
        const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0, 2);
        const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1, 2);
        if (row < p.rowLim && (fullN || n0 + cOff < p.colLim)) {
          const uint4 out4 = (tig & 2) ? make_uint4(u0, u1, q0, q1) : make_uint4(p0, p1, u0, u1);
          *reinterpret_cast<uint4*>(cBase + (size_t)row * p.ldC + cOff) = out4;
        }
      }
    }
    {
      const int b = 80;
      const int cOff = 160 + (tig & 1) * 8 + (tig >> 1) * 4;
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const int row = side ? r1 : r0, o = side ? 2 : 0;
        const uint32_t w0 = packB(acc[b+o+0]*al, acc[b+o+1]*al);
        const uint32_t w1 = packB(acc[b+o+4]*al, acc[b+o+5]*al);
        const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? w0 : w1, 1);
        const uint32_t p0 = (tig & 1) ? s01 : w0, p1 = (tig & 1) ? w1 : s01;
        if (row < p.rowLim && (fullN || n0 + cOff < p.colLim)) {
          *reinterpret_cast<uint2*>(cBase + (size_t)row * p.ldC + cOff) = make_uint2(p0, p1);
        }
      }
    }
  }
#endif
}

// Persistent 136-col TMA-epilogue e4m3 triangle contraction for np in (512, 544] (OPUS 0361cc67 + a2b909ef, AF3_TC544_N=1).
struct Params544N {
  CUtensorMap ma128, ma32, mb128, mb32, mp;
  int np, items, trig;
  float alpha;
};
constexpr int BN5N = 136, BM544 = 192, ST544 = 4;
constexpr int BT128_N = BN5N * 128, BT32_N = BN5N * 32, B_ALLN = (4 * BT128_N + BT32_N + 1023) & ~1023;
constexpr int AT128_6 = BM544 * 128, AT32_6 = BM544 * 32;
constexpr int CBN = 64 * BN5N * 2;
constexpr int SMEM544N = B_ALLN + ST544 * AT128_6 + 3 * CBN + 16 * 8 + 1024;
static_assert(SMEM544N <= 232448 && (BT128_N % 1024) == 0 && (CBN % 128) == 0, "tc8::contract544NK shared memory");

__global__ void __launch_bounds__(512, 1) contract544NK(const __grid_constant__ Params544N p) {
#if LF_TC8
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint8_t* sB = smem;
  uint8_t* sA = sB + B_ALLN;
  uint8_t* sC = sA + ST544 * AT128_6;
  uint64_t* aFull = reinterpret_cast<uint64_t*>(sC + 3 * CBN);
  uint64_t* aEmpty = aFull + ST544;
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const int bid = (int)blockIdx.x, gridN = (int)gridDim.x;
  const int nItems = (p.items - bid + gridN - 1) / gridN;
  if (tid == 0) {
    pfTmaps(&p.ma128, &p.ma32, &p.mb128, &p.mb32, &p.mp);
#pragma unroll
    for (int s = 0; s < ST544; ++s) { barInit(aFull + s, 1); barInit(aEmpty + s, 3); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  PDL_WAIT();
  if (p.trig == 1) { PDL_TRIGGER(); }

  constexpr int NKT = 5;
  if (wg == 3) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid == 384) {
      int seq = 0;
      for (int it = 0; it < nItems; ++it) {
        const int item = bid + it * gridN, c = item >> 2, n0 = (item & 3) * BN5N;
        for (int rb = 0; rb < 3; ++rb) {
#pragma unroll
          for (int kt = 0; kt < NKT; ++kt, ++seq) {
            const int slot = seq & 3;
            if (seq >= ST544) { barWait(aEmpty + slot, ((seq - ST544) >> 2) & 1); }
            if (kt < 4) {
              barExpect(aFull + slot, (uint32_t)(AT128_6 + (rb == 0 ? BT128_N : 0)));
              tma3(su(sA) + (uint32_t)(slot * AT128_6), &p.ma128, aFull + slot, kt * 128, rb * BM544, c);
              if (rb == 0) { tma3(su(sB) + (uint32_t)(kt * BT128_N), &p.mb128, aFull + slot, kt * 128, n0, c); }
            } else {
              barExpect(aFull + slot, (uint32_t)(AT32_6 + (rb == 0 ? BT32_N : 0)));
              tma3(su(sA) + (uint32_t)(slot * AT128_6), &p.ma32, aFull + slot, 512, rb * BM544, c);
              if (rb == 0) { tma3(su(sB) + (uint32_t)(4 * BT128_N), &p.mb32, aFull + slot, 512, n0, c); }
            }
          }
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 152;\n" ::: "memory");
  const uint32_t sA_wg = su(sA) + (uint32_t)(wg * 64 * 128);
  const uint32_t sA_wg32 = su(sA) + (uint32_t)(wg * 64 * 32);
  const uint32_t sB_u = su(sB);
  const float al = p.alpha;
  const bool wgLead = (wiw == 0 && lane == 0);
  uint8_t* myC = sC + wg * CBN;
  const uint32_t rr = (uint32_t)(16 * wiw + g);
  bool stored = false;

  int seq = 0;
  for (int it = 0; it < nItems; ++it) {
    const int item = bid + it * gridN, c = item >> 2, n0 = (item & 3) * BN5N;
    for (int rb = 0; rb < 3; ++rb) {
      float acc[68]{};
#pragma unroll
      for (int kt = 0; kt < NKT; ++kt, ++seq) {
        const int slot = seq & 3, ph = (seq >> 2) & 1;
        barWait(aFull + slot, ph);
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        if (kt < 4) {
          const uint32_t a0 = sA_wg + (uint32_t)(slot * AT128_6);
          const uint32_t b0 = sB_u + (uint32_t)(kt * BT128_N);
          if (kt == 0) { mma136<0>(acc, desc128(a0), desc128(b0)); }
          else         { mma136<1>(acc, desc128(a0), desc128(b0)); }
          mma136<1>(acc, desc128(a0 + 32), desc128(b0 + 32));
          mma136<1>(acc, desc128(a0 + 64), desc128(b0 + 64));
          mma136<1>(acc, desc128(a0 + 96), desc128(b0 + 96));
        } else {
          const uint32_t a0 = sA_wg32 + (uint32_t)(slot * AT128_6);
          const uint32_t b0 = sB_u + (uint32_t)(4 * BT128_N);
          mma136<1>(acc, desc32(a0), desc32(b0));
        }
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
        if (kt >= 1) {
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          if (wgLead) { barArrive(aEmpty + ((seq - 1) & 3)); }
        }
      }
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      if (wgLead) { barArrive(aEmpty + ((seq - 1) & 3)); }
      if (p.trig == 2 && rb == 2 && it + 1 == nItems) { PDL_TRIGGER(); }
#pragma unroll
      for (int i = 0; i < 68; ++i) { asm volatile("" : "+f"(acc[i]) :: "memory"); }
      if (stored) {
        if (wgLead) { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
      }
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
      auto stage = [&](auto sc) {
#pragma unroll
        for (int j = 0; j < 17; ++j) {
          *reinterpret_cast<uint32_t*>(myC + rr * (BN5N * 2) + (8 * j + 2 * tig) * 2) = packB(sc(acc[4 * j]), sc(acc[4 * j + 1]));
          *reinterpret_cast<uint32_t*>(myC + (rr + 8) * (BN5N * 2) + (8 * j + 2 * tig) * 2) = packB(sc(acc[4 * j + 2]), sc(acc[4 * j + 3]));
        }
      };
      if (al == 1.f) { stage([](float x) { return x; }); }
      else { stage([al](float x) { return x * al; }); }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
      if (wgLead) {
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                     :: "l"(&p.mp), "r"(su(myC)), "r"(n0), "r"(rb * BM544 + wg * 64), "r"(c) : "memory");
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
      stored = true;
    }
  }
  if (wgLead) { asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory"); }
#endif
}

inline CUtensorMap map3L256(const void* ptr, int np, int ldA, size_t csA, int C,
                            uint32_t boxC, uint32_t boxR, CUtensorMapSwizzle sw, int rows = 0) {
  return tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, ptr,
                    { (uint64_t)np, (uint64_t)(rows > 0 ? rows : np), (uint64_t)C },
                    { (uint64_t)ldA, (uint64_t)csA },
                    { boxC, boxR, 1u }, sw);
}

inline bool contract(int np, int ldA, size_t csA, int ldC, size_t csC, int C, float alpha,
                     const void* a, const void* b, __nv_bfloat16* p, int L = 0) {
  static const int env = 1;
  static const int env528 = 1;
  static const bool hopper = hopperKernels();
  if (!env || !hopper || (np & 15) || (ldA & 15) || (ldC & 7) || (csA & 15) || (csC & 7) || ldA < np || ldC < np) return false;
  if (env == 3 && C > 128) return false;
#ifndef LF_TC8_LT_MOL1
#define LF_TC8_LT_MOL1 1
#endif
  // (GENIE: Mol-1's 320- and 448-channel contractions on planes up to 528 go to cuBLASLt (fp8GemmTN, its timed pick) - the same
  // bytes, and faster in the fold. H100 SXM, f8a, fold timer, calls 2-3, A B B A, one binary with the kernel on | off: 200 tokens
  // (contractK) 1251 -> 1235 / 1256 -> 1244 ms on two cards; 400 (contract528K) 3851 -> 3827 / 3856 -> 3836; 450 4942 -> 4912;
  // 500 5930 -> 5920; 250 level (+4), and every cif byte-identical. 544 (contract544NK) still wins (530: 6332 against 6347) and
  // stays, as do all other channel counts, which were not measured. LF_TC8_LT_MOL1=0: the kernels as before)
  if (LF_TC8_LT_MOL1 && (C == 320 || C == 448) && np <= 528) return false;
  static const int sms = [] {
    int dev = 0, s = 114;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev));
    return s;
  }();
  static const int envL = 1;
  if (np > NPMAX) {
    // contract544NK (4 x 136 = 544) wins when np > 528 (e.g. np=544); at np == 528 on 114-SM PCIe, wave-balanced
    // contract528K (3 x 176 = 528) is 21 ms faster (3 vs 4 A-plane reads and no 58-SM idle tail wave).
    static const int envN = -1;
    const bool use544N = (envN >= 0) ? (envN != 0) : (np > 528);
    if (use544N && env528 && np > 512 && np <= 544 && (((uintptr_t)p & 15) == 0)) {
      const int rows544 = (envL && L > 512 && L < np) ? L : np;
      static const int envLS5 = 1;
      const int pdr5 = (envLS5 && rows544 < np) ? rows544 : np, pdc5 = std::min(np, (pdr5 + 15) / 16 * 16);
      Params544N pr{};
      pr.ma128 = map3L256(a, np, ldA, csA, C, 128u, (uint32_t)BM544, CU_TENSOR_MAP_SWIZZLE_128B, rows544);
      pr.ma32  = map3L256(a, np, ldA, csA, C, 32u,  (uint32_t)BM544, CU_TENSOR_MAP_SWIZZLE_32B, rows544);
      pr.mb128 = map3L256(b, np, ldA, csA, C, 128u, (uint32_t)BN5N,  CU_TENSOR_MAP_SWIZZLE_128B, rows544);
      pr.mb32  = map3L256(b, np, ldA, csA, C, 32u,  (uint32_t)BN5N,  CU_TENSOR_MAP_SWIZZLE_32B, rows544);
      pr.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, p, { (uint64_t)pdc5, (uint64_t)pdr5, (uint64_t)C },
                         { (uint64_t)ldC * 2, (uint64_t)csC * 2 }, { (uint32_t)BN5N, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
      pr.np = np; pr.items = 4 * C; pr.alpha = alpha;
      static const int trig544 = pdlTrigMode("AF3_TC544_TRIG", 0);
      pr.trig = trig544;
      const unsigned gridN = (unsigned)std::min(pr.items, sms);
      static LF_TLS bool attrN = false;
      if (!attrN) { smemAttrNamed(contract544NK, (size_t)SMEM544N, "tc8::contract544NK"); attrN = true; }
      if (env == 2 || env528 == 2) contract544NK<<<gridN, 512, (size_t)SMEM544N, STREAM>>>(pr);
      else pdlLaunch(contract544NK, dim3(gridN), dim3(512), (size_t)SMEM544N, pr);
      return true;
    }
    if (!env528 || np <= 384 || np > 528 || (((uintptr_t)p & 15) != 0)) return false;
    static const int envL528 = 1;
    const int rows528 = (envL528 && L > 384 && L < np) ? L : np;
    static const int envLS528 = 1;
    const int pdr528 = (envLS528 && rows528 < np) ? rows528 : np;
    const int pdc528 = std::min(np, (pdr528 + 7) / 8 * 8);
    Params528 pr{};
    pr.ma128 = map3L256(a, np, ldA, csA, C, 128u, (uint32_t)BM528, CU_TENSOR_MAP_SWIZZLE_128B, rows528);
    pr.ma32  = map3L256(a, np, ldA, csA, C, 32u,  (uint32_t)BM528, CU_TENSOR_MAP_SWIZZLE_32B, rows528);
    pr.mb128 = map3L256(b, np, ldA, csA, C, 128u, (uint32_t)BN528, CU_TENSOR_MAP_SWIZZLE_128B, rows528);
    pr.mb32  = map3L256(b, np, ldA, csA, C, 32u,  (uint32_t)BN528, CU_TENSOR_MAP_SWIZZLE_32B, rows528);
    pr.out = p; pr.np = np; pr.rowLim = pdr528; pr.colLim = pdc528; pr.ldC = ldC; pr.csC = csC; pr.alpha = alpha;
    static const bool trig528 = false;
    pr.pdlTrig = trig528;
    const int totalItems = C * 3;
    pr.fullItems = (totalItems / sms) * sms;
    const unsigned grid = (unsigned)(pr.fullItems + (totalItems - pr.fullItems) * 3);
    static LF_TLS bool attr5 = false;
    if (!attr5) {
      smemAttrNamed((contract528K<4, true>),  (size_t)SMEM528, "tc8::contract528K<4,true>");
      smemAttrNamed((contract528K<4, false>), (size_t)SMEM528, "tc8::contract528K<4,false>");
      smemAttrNamed((contract528K<3, true>),  (size_t)SMEM528, "tc8::contract528K<3,true>");
      attr5 = true;
    }
    auto k = (np > 512) ? contract528K<4, true> : (np <= 416 ? contract528K<3, true> : contract528K<4, false>);
    if (env == 2 || env528 == 2) k<<<grid, 512, (size_t)SMEM528, STREAM>>>(pr);
    else pdlLaunch(k, dim3(grid), dim3(512), (size_t)SMEM528, pr);
    return true;
  }
  if (np < 160) return false;
  Params pr;
  static const int envL8 = 1;
  const int rows = (envL8 && L < np && L > BROWS && L > 64 * ((np + 63) / 64 - 1)) ? L : np;
  static const int envLS = 1;
  const int pdr = (envLS && rows < np) ? rows : np, pdc = std::min(np, (pdr + 15) / 16 * 16);
  const std::array<uint64_t, 3> dimsA = { (uint64_t)np, (uint64_t)rows, (uint64_t)C };
  const std::array<uint64_t, 3> dimsC = { (uint64_t)pdc, (uint64_t)pdr, (uint64_t)C };
  const std::array<uint64_t, 2> strA = { (uint64_t)ldA, (uint64_t)csA };
  const std::array<uint64_t, 2> strC = { (uint64_t)ldC * 2, (uint64_t)csC * 2 };
  pr.ma = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, a, dimsA, strA, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  pr.ma2 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, a, dimsA, strA, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
  pr.mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, b, dimsA, strA, { 128, (uint32_t)BROWS, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  pr.mb2 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, b, dimsA, strA, { 32, (uint32_t)BROWS, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
  pr.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, p, dimsC, strC, { (uint32_t)BROWS, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  pr.np = np; pr.alpha = alpha;
  static const int trigEnv = pdlTrigMode("AF3_TC8_TRIG", sms >= 128 ? 0 : 1);
  pr.trig = trigEnv; pr.k3 = np > 256;
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed(contractK, (size_t)SMEM, "tc8::contractK"); attr = true; }
  if (env == 2) contractK<<<(unsigned)C, NTHR, (size_t)SMEM, STREAM>>>(pr);
  else pdlLaunch(contractK, dim3((unsigned)C), dim3(NTHR), (size_t)SMEM, pr);
  return true;
}
}  // namespace tc8

// Hopper BF16 resident-B triangle contraction (ne <= 272, 3 consumer WGs: 96|96|80 cols, TMA staged output, PDL).
namespace tc16 {
using namespace tc8;
constexpr int NEMAX = 272, BRP = 288, NWG = 3, NTHR = 128 * NWG;
constexpr int B_T = BRP * 128, B_T4 = BRP * 32, B_ALL = 4 * B_T + B_T4;
constexpr int A_T = 64 * 128, A_T4 = 64 * 32, A_STAGE = 4 * A_T + A_T4;
constexpr int SMEM = B_ALL + 2 * A_STAGE + 8 * 8 + 1024;
static_assert(SMEM <= 232448 && 64 * (96 + 96 + 80) * 2 == A_STAGE, "tc16 shared memory");
struct Params { CUtensorMap ma, ma4, mb, mb4, mp96, mp80; int ne; float alpha; int trig; };
#if LF_TC8
TC8_DEVI void m96a(float (&d)[48], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, %48, %49, 0, 1, 1, 0, 0;\n"
    : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47])
    : "l"(da), "l"(db));
}
TC8_DEVI void m96b(float (&d)[48], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, %48, %49, 1, 1, 1, 0, 0;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
    : "l"(da), "l"(db));
}
TC8_DEVI void m80a(float (&d)[40], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39}, %40, %41, 0, 1, 1, 0, 0;\n"
    : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39])
    : "l"(da), "l"(db));
}
TC8_DEVI void m80b(float (&d)[40], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39}, %40, %41, 1, 1, 1, 0, 0;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39])
    : "l"(da), "l"(db));
}

template <int N>
TC8_DEVI void unit16(const Params& p, uint32_t a0, uint32_t bw, uint32_t bw4, uint8_t* myC, int wiw, int g, int q) {
  constexpr int NR = N / 2;
  float d[NR];
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
  for (int kt = 0; kt < 4; ++kt) {
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint64_t da = desc128(a0 + kt * A_T + ks * 32), db = desc128(bw + kt * B_T + ks * 32);
      if constexpr (N == 96) { if (kt == 0 && ks == 0) { m96a(d, da, db); } else { m96b(d, da, db); } }
      else { if (kt == 0 && ks == 0) { m80a(d, da, db); } else { m80b(d, da, db); } }
    }
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  }
  if constexpr (N == 96) m96b(d, desc32(a0 + 4 * A_T), desc32(bw4)); else m80b(d, desc32(a0 + 4 * A_T), desc32(bw4));
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
#pragma unroll
  for (int i = 0; i < NR; ++i) { asm volatile("" : "+f"(d[i]) :: "memory"); }
  asm volatile("barrier.cta.sync 1, 384;\n" ::: "memory");
  const uint32_t rr = (uint32_t)(16 * wiw + g);
#pragma unroll
  for (int j = 0; j < NR / 4; ++j) {
    *reinterpret_cast<uint32_t*>(myC + rr * (N * 2) + (8 * j + 2 * q) * 2) = packB(p.alpha * d[4 * j], p.alpha * d[4 * j + 1]);
    *reinterpret_cast<uint32_t*>(myC + (rr + 8) * (N * 2) + (8 * j + 2 * q) * 2) = packB(p.alpha * d[4 * j + 2], p.alpha * d[4 * j + 3]);
  }
}
#endif

__global__ void __launch_bounds__(NTHR, 1) contractK(const __grid_constant__ Params p) {
#if LF_TC8
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint8_t* sB = smem;
  uint8_t* sA = sB + B_ALL;
  uint64_t* bFull = reinterpret_cast<uint64_t*>(sA + 2 * A_STAGE);
  uint64_t* aFull = bFull + 5;
  uint64_t* aEmpty = aFull + 2;
  const int tid = threadIdx.x, wg = tid >> 7, c = blockIdx.x;
  const int R = (p.ne + 63) / 64;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n prefetch.tensormap [%2];\n prefetch.tensormap [%3];\n prefetch.tensormap [%4];\n prefetch.tensormap [%5];\n"
                 :: "l"(&p.ma), "l"(&p.ma4), "l"(&p.mb), "l"(&p.mb4), "l"(&p.mp96), "l"(&p.mp80));
    for (int i = 0; i < 5; ++i) barInit(bFull + i, 1);
    for (int i = 0; i < 2; ++i) barInit(aFull + i, 1);
    barInit(aEmpty, NWG);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  PDL_WAIT();
  if (p.trig == 1) { PDL_TRIGGER(); }
  const int lane = tid & 31, wiw = (tid >> 5) & 3, g = lane >> 2, q = lane & 3;
  const bool issuer = (tid & 127) == 0;
  auto issueA = [&](int rb) {
    const int st = rb & 1;
    barExpect(aFull + st, (uint32_t)A_STAGE);
    const uint32_t dst = su(sA) + (uint32_t)(st * A_STAGE);
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) tma3(dst + kt * A_T, &p.ma, aFull + st, kt * 64, rb * 64, c);
    tma3(dst + 4 * A_T, &p.ma4, aFull + st, 256, rb * 64, c);
  };
  if (tid == 0) {
    issueA(0);
    for (int kt = 0; kt < 5; ++kt) {
      const uint32_t tb = kt < 4 ? (uint32_t)B_T : (uint32_t)B_T4, rowB = kt < 4 ? 128u : 32u;
      barExpect(bFull + kt, tb);
#pragma unroll
      for (int w = 0; w < 3; ++w) tma3(su(sB) + kt * B_T + w * 96 * rowB, kt < 4 ? &p.mb : &p.mb4, bFull + kt, kt * 64, 96 * w, c);
    }
    if (R > 1) issueA(1);
  }
  const int col0 = 96 * wg;
  const uint32_t bw = su(sB) + (uint32_t)(col0 * 128), bw4 = su(sB) + (uint32_t)(4 * B_T + col0 * 32);
  for (int kt = 0; kt < 5; ++kt) barWait(bFull + kt, 0);
  for (int rb = 0; rb < R; ++rb) {
    const int st = rb & 1;
    barWait(aFull + st, (rb >> 1) & 1);
    if (p.trig == 2 && rb + 1 == R) { PDL_TRIGGER(); }
    uint8_t* stg = sA + st * A_STAGE;
    uint8_t* myC = stg + 64 * col0 * 2;
    if (wg < 2) unit16<96>(p, su(stg), bw, bw4, myC, wiw, g, q);
    else unit16<80>(p, su(stg), bw, bw4, myC, wiw, g, q);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(2 + wg) : "memory");
    if (issuer) {
      if (col0 < p.ne)
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                     :: "l"(wg < 2 ? &p.mp96 : &p.mp80), "r"(su(myC)), "r"(col0), "r"(rb * 64), "r"(c) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      if (rb + 2 < R) {
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        barArrive(aEmpty);
      }
    }
    if (tid == 0 && rb + 2 < R) {
      barWait(aEmpty, rb & 1);
      issueA(rb + 2);
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}

// (fable/opus-55-opt-h100) contractRK: contractK's products - byte-identical - with 6-stage a ring and swizzled stmatrix.x4 staging
constexpr int RA_T = 64 * 128, RST = 6;
constexpr int RB_T = NEMAX * 128, RB_T4 = NEMAX * 32, RB_USED = 4 * RB_T + RB_T4;
constexpr int RB_ALL = (RB_USED + 2 * RST * 8 + 1023) & ~1023;
constexpr int RC = 64 * NEMAX * 2;
constexpr int SMEMR = RB_ALL + RST * RA_T + RC;
static_assert(SMEMR <= 232448 && (RB_T % 1024) == 0 && ((NEMAX / 2 * 128) % 1024) == 0 && ((NEMAX / 2 * 32) % 256) == 0,
              "tc16::contractRK shared memory");
struct ParamsR { CUtensorMap ma, ma4, mb, mb4, mp96, mp80, mpA, mpB, mpC; int items, R, fullItems; float alpha; int trig, sw, nst; };
#if LF_TC8
template <int N, int KT = 5>
TC8_DEVI void ringWg(const ParamsR& p, uint32_t sA_u, uint32_t bw, uint32_t bw4, uint64_t* aFull, uint64_t* aEmpty, uint8_t* myC,
                     int wg, int col0, int wiw, int g, int q, bool lead) {
  constexpr int NR = N / 2;
  const int bid = (int)blockIdx.x, gridN = (int)gridDim.x;
  const bool splitMode = p.fullItems > 0;
  const int nItems = splitMode ? 1 : (p.items - bid + gridN - 1) / gridN;
  const float al = p.alpha;
  const uint32_t rr = (uint32_t)(16 * wiw + g);
  bool stored = false;
  const int nst = p.nst;
  int seq = 0, slot = 0, lap = 0, prev = 0;
  for (int it = 0; it < nItems; ++it) {
    int c, rb0, rbEnd;
    if (splitMode) {
      if (bid < p.fullItems) { c = bid; rb0 = 0; rbEnd = p.R; }
      else { const int sid = bid - p.fullItems; c = p.fullItems + sid / p.R; rb0 = sid % p.R; rbEnd = rb0 + 1; }
    } else {
      c = bid + it * gridN; rb0 = 0; rbEnd = p.R;
    }
    for (int rb = rb0; rb < rbEnd; ++rb) {
      float d[NR];
#pragma unroll
      for (int kt = 0; kt < KT; ++kt, ++seq, prev = slot, slot = (slot + 1 == nst ? 0 : slot + 1), lap += (slot == 0)) {
        barWait(aFull + slot, lap & 1);
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        const uint32_t a0 = sA_u + (uint32_t)(slot * RA_T);
        if (kt < 4) {
          const uint32_t b0 = bw + (uint32_t)(kt * RB_T);
#pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            const uint64_t da = desc128(a0 + ks * 32), db = desc128(b0 + ks * 32);
            if constexpr (N == 96) { if (kt == 0 && ks == 0) { m96a(d, da, db); } else { m96b(d, da, db); } }
            else { if (kt == 0 && ks == 0) { m80a(d, da, db); } else { m80b(d, da, db); } }
          }
        } else {
          if constexpr (N == 96) { m96b(d, desc32(a0), desc32(bw4)); } else { m80b(d, desc32(a0), desc32(bw4)); }
        }
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
        if (kt >= 1) {
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          if (lead) { barArrive(aEmpty + prev); }
        }
      }
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      if (lead) { barArrive(aEmpty + prev); }
      if (p.trig == 2 && rb + 1 == rbEnd && it + 1 == nItems) { PDL_TRIGGER(); }
#pragma unroll
      for (int i = 0; i < NR; ++i) { asm volatile("" : "+f"(d[i]) :: "memory"); }
      if (stored) {
        if (lead) { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
      }
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
      auto stage = [&](auto sc) {
#pragma unroll
        for (int j = 0; j < NR / 4; ++j) {
          *reinterpret_cast<uint32_t*>(myC + rr * (N * 2) + (8 * j + 2 * q) * 2) = packB(sc(d[4 * j]), sc(d[4 * j + 1]));
          *reinterpret_cast<uint32_t*>(myC + (rr + 8) * (N * 2) + (8 * j + 2 * q) * 2) = packB(sc(d[4 * j + 2]), sc(d[4 * j + 3]));
        }
      };
      auto stageSw = [&](auto sc) {
        const int L = 4 * g + q, mi = L & 7, mj = L >> 4;
        const uint32_t row = (uint32_t)(16 * wiw + 8 * ((L >> 3) & 1) + mi);
        const uint32_t rowA = su(myC) + row * 128u, rowB = su(myC) + 8192u + row * (N == 96 ? 64u : 32u);
#pragma unroll
        for (int j = 0; j < NR / 4; j += 2) {
          const int jj = j + mj;
          uint32_t addr;
          if (j < 8) { addr = rowA + (uint32_t)(((jj & 7) ^ mi) << 4); }
          else {
            if constexpr (N == 96) { addr = rowB + (uint32_t)(((jj & 3) ^ (mi >> 1)) << 4); }
            else { addr = rowB + (uint32_t)(((jj & 1) ^ (mi >> 2)) << 4); }
          }
          const uint32_t r0 = packB(sc(d[4 * j]), sc(d[4 * j + 1])), r1 = packB(sc(d[4 * j + 2]), sc(d[4 * j + 3]));
          const uint32_t r2 = packB(sc(d[4 * j + 4]), sc(d[4 * j + 5])), r3 = packB(sc(d[4 * j + 6]), sc(d[4 * j + 7]));
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                       :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
        }
      };
      if (p.sw) {
        if (al == 1.f) { stageSw([](float x) { return x; }); }
        else { stageSw([al](float x) { return al * x; }); }
      } else {
        if (al == 1.f) { stage([](float x) { return x; }); }
        else { stage([al](float x) { return al * x; }); }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + wg) : "memory");
      if (lead) {
        if (p.sw) {
          asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                       :: "l"(&p.mpA), "r"(su(myC)), "r"(col0), "r"(rb * 64), "r"(c) : "memory");
          asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                       :: "l"(N == 96 ? &p.mpB : &p.mpC), "r"(su(myC) + 8192u), "r"(col0 + 64), "r"(rb * 64), "r"(c) : "memory");
        } else {
          asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                       :: "l"(N == 96 ? &p.mp96 : &p.mp80), "r"(su(myC)), "r"(col0), "r"(rb * 64), "r"(c) : "memory");
        }
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
      stored = true;
    }
  }
  if (lead) { asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory"); }
}
#endif
template <int KT = 5>
__global__ void __launch_bounds__(512, 1) contractRK(const __grid_constant__ ParamsR p) {
#if LF_TC8
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sB = smem;
  uint8_t* sA = sB + RB_ALL;
  uint8_t* sC = sA + RST * RA_T;
  uint64_t* aFull = reinterpret_cast<uint64_t*>(sB + RB_USED);
  uint64_t* aEmpty = aFull + RST;
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  if (tid == 0) {
    pfTmaps(&p.ma, &p.ma4, &p.mb, &p.mb4, &p.mp96, &p.mp80, &p.mpA, &p.mpB, &p.mpC);
#pragma unroll
    for (int s = 0; s < RST; ++s) { barInit(aFull + s, 1); barInit(aEmpty + s, 3); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  PDL_WAIT();
  if (p.trig == 1) { PDL_TRIGGER(); }
  if (wg == 3) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid == 384) {
      const int bid = (int)blockIdx.x, gridN = (int)gridDim.x;
      const bool splitMode = p.fullItems > 0;
      const int nItems = splitMode ? 1 : (p.items - bid + gridN - 1) / gridN;
      const int nst = p.nst;
      int seq = 0, slot = 0, lap = 0;
      for (int it = 0; it < nItems; ++it) {
        int c, rb0, rbEnd;
        if (splitMode) {
          if (bid < p.fullItems) { c = bid; rb0 = 0; rbEnd = p.R; }
          else { const int sid = bid - p.fullItems; c = p.fullItems + sid / p.R; rb0 = sid % p.R; rbEnd = rb0 + 1; }
        } else {
          c = bid + it * gridN; rb0 = 0; rbEnd = p.R;
        }
        for (int rb = rb0; rb < rbEnd; ++rb) {
          const bool firstRb = (rb == rb0);
#pragma unroll
          for (int kt = 0; kt < KT; ++kt, ++seq, slot = (slot + 1 == nst ? 0 : slot + 1), lap += (slot == 0)) {
            if (it > 0 && firstRb && nst > KT) { const int t = seq - KT; barWait(aEmpty + t % nst, (uint32_t)((t / nst) & 1)); }
            if (seq >= nst) { barWait(aEmpty + slot, (uint32_t)((lap - 1) & 1)); }
            const uint32_t dst = su(sA) + (uint32_t)(slot * RA_T);
            if (kt < 4) {
              barExpect(aFull + slot, (uint32_t)(RA_T + (firstRb ? RB_T : 0)));
              tma3(dst, &p.ma, aFull + slot, kt * 64, rb * 64, c);
              if (firstRb) {
                tma3(su(sB) + (uint32_t)(kt * RB_T), &p.mb, aFull + slot, kt * 64, 0, c);
                tma3(su(sB) + (uint32_t)(kt * RB_T + NEMAX / 2 * 128), &p.mb, aFull + slot, kt * 64, NEMAX / 2, c);
              }
            } else {
              barExpect(aFull + slot, (uint32_t)(64 * 32 + (firstRb ? RB_T4 : 0)));
              tma3(dst, &p.ma4, aFull + slot, 256, rb * 64, c);
              if (firstRb) {
                tma3(su(sB) + (uint32_t)(4 * RB_T), &p.mb4, aFull + slot, 256, 0, c);
                tma3(su(sB) + (uint32_t)(4 * RB_T + NEMAX / 2 * 32), &p.mb4, aFull + slot, 256, NEMAX / 2, c);
              }
            }
          }
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 152;\n" ::: "memory");
  const int col0 = 96 * wg;
  const uint32_t bw = su(sB) + (uint32_t)(col0 * 128), bw4 = su(sB) + (uint32_t)(4 * RB_T + col0 * 32);
  uint8_t* myC = sC + 64 * col0 * 2;
  const bool lead = (wiw == 0 && lane == 0);
  if (wg < 2) { ringWg<96, KT>(p, su(sA), bw, bw4, aFull, aEmpty, myC, wg, col0, wiw, lane >> 2, lane & 3, lead); }
  else { ringWg<80, KT>(p, su(sA), bw, bw4, aFull, aEmpty, myC, wg, col0, wiw, lane >> 2, lane & 3, lead); }
#endif
}

inline bool contract(int ne, int ldA, size_t csA, int ldC, size_t csC, int C, float alpha,
                     const __nv_bfloat16* x, const __nv_bfloat16* y, __nv_bfloat16* p) {
  static const int env = 1;
  static const bool hopper = hopperKernels();
  if (!env || !hopper || ne > NEMAX || ne < 160 || (ldA & 7) || (ldC & 7) || (csA & 7) || (csC & 7) || ldA < ne || ldC < ne) return false;
  Params pr;
  const std::array<uint64_t, 3> dims = { (uint64_t)ne, (uint64_t)ne, (uint64_t)C };
  const std::array<uint64_t, 2> strA = { (uint64_t)ldA * 2, (uint64_t)csA * 2 };
  const std::array<uint64_t, 2> strC = { (uint64_t)ldC * 2, (uint64_t)csC * 2 };
  pr.ma = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, x, dims, strA, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  pr.ma4 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, x, dims, strA, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
  pr.mp96 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, p, dims, strC, { 96, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  pr.mp80 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, p, dims, strC, { 80, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  pr.ne = ne; pr.alpha = alpha;
  static const int trigEnv = pdlTrigMode("AF3_TC16_TRIG");
  pr.trig = trigEnv;
  static const int envR = 1;
  static const int envSplit = 0;
  if (envR && ne >= 193) {
    static const int sms = [] { int dev = 0, n = 114; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev)); return n; }();
    ParamsR q;
    q.ma = pr.ma; q.ma4 = pr.ma4; q.mp96 = pr.mp96; q.mp80 = pr.mp80;
    static const int envSw = 1;
    q.mpA = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, p, dims, strC, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    q.mpB = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, p, dims, strC, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_64B);
    q.mpC = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, p, dims, strC, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
    q.sw = envSw;
    static const int envNst = RST;
    q.nst = envNst;
    q.mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, y, dims, strA, { 64, (uint32_t)(NEMAX / 2), 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    q.mb4 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, y, dims, strA, { 16, (uint32_t)(NEMAX / 2), 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
    q.items = C; q.R = (ne + 63) / 64; q.alpha = alpha; q.trig = trigEnv;
    const bool doSplit = envSplit && C > sms && (C - sms) * q.R <= sms;
    q.fullItems = doSplit ? sms : 0;
    const unsigned grid = (unsigned)(doSplit ? (sms + (C - sms) * q.R) : std::min(C, sms));
    static LF_TLS bool attrR = false;
    if (!attrR) {
      smemAttrNamed(contractRK<5>, (size_t)SMEMR, "tc16::contractRK<5>");
      smemAttrNamed(contractRK<4>, (size_t)SMEMR, "tc16::contractRK<4>");
      attrR = true;
    }
    if (ne > 256) pdlLaunch(contractRK<5>, dim3(grid), dim3(512), (size_t)SMEMR, q);
    else          pdlLaunch(contractRK<4>, dim3(grid), dim3(512), (size_t)SMEMR, q);
    return true;
  }
  pr.mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, y, dims, strA, { 64, 96, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  pr.mb4 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, y, dims, strA, { 16, 96, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed(contractK, (size_t)SMEM, "tc16::contractK"); attr = true; }
  pdlLaunch(contractK, dim3((unsigned)C), dim3(NTHR), (size_t)SMEM, pr);
  return true;
}
}  // namespace tc16
