#include "glu90_wide.h"
// glu90.cuh - the pair transition's widening on Hopper (sm_90a) as a wgmma GEMM, in place of transitionUpK (fused256.cuh) for a bf16
// pair (PAIR16) at 256 channels and up: gated = silu(LN(x) W1a) * (LN(x) W1b), [rows, I] bf16, which linear() then takes through W2.
//
// The LayerNorm is FOLDED rather than computed in the kernel: LN(x) W = rstd (x (gamma W) - mean colsum(gamma W)) + beta W, so the
// widening is a plain GEMM of the raw pair against gamma W (bf16, made once a weight), its rows' mean and rstd from a statistics pass,
// the correction, silu and the product in the epilogue. A row-owning kernel holds a normalised [rows, C] tile in registers or shared
// memory and runs out of either at 512 channels; folded, the K loop streams. Measured against JAX's Mosaic GPU form of the same
// (colabfold-kernels' hopper_glu.py): IntelliFold-2's transition (512 channels) took 823 ms of a GH200 fold in transitionUpK
// against JAX's ~700 for the whole transition.
//
// Persistent CTAs of three warpgroups: a producer issuing TMA (a 64-row pair chunk and a 256-column weight chunk of 64 channels a
// stage, a ring of NST), two consumers ping-ponging 64-row tiles (wgmma m64n256k16 bf16 from shared memory, one group in flight; their
// main loops take turns, so one's epilogue runs under the other's MMAs). A 256-column tile is 128 columns of W1a and the matching 128
// of W1b, so every thread holds a and b for the same hidden element and the product is formed in registers; the result is staged in
// shared memory and stored by TMA. (Direct 4-byte stores of the [rows, I] result cost 5% of an IntelliFold-2 trunk; ping-pong with a
// ring a consumer and 128-column tiles was slower than one ring and 256.)
#pragma once
#ifndef LF_GLU90_OPT
#define LF_GLU90_OPT 1
#endif
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#if !defined(LF_GLU90_TU)
#include "flash_tc5.cuh"   // tc5a::map3
#endif

namespace glu90 {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define LF_GLU90 1
#else
#define LF_GLU90 0
#endif
constexpr int BM = 64, BN = 256, HN = BN / 2, KC = 64, NST = 4, NTHR = 384;
constexpr int STAGE = (BM + BN) * KC * 2;                 // a pair chunk and a weight chunk, bf16: 40 KB
constexpr int OUTB = 64 * HN * 2;                         // a consumer's staged output: [2 halves][64 rows][64 hidden] bf16, 16 KB
constexpr int SMEM = NST * STAGE + 2 * OUTB + 1024 + 256; // (1024: the 128-byte swizzle's alignment; barriers after)
static_assert((2 * NST + 2) * 8 <= 256, "glu90 barriers");
static_assert(SMEM <= 232448, "glu90 shared memory");

struct Params {
  CUtensorMap tm_x;          // the pair bf16 [rows][C]: dims {C, rows, 1}, box {64, 64, 1}, SW128
  CUtensorMap tm_o;          // the gated rows bf16 [rows][I]: dims {I, rows, 1}, box {64, 64, 1}, no swizzle
  CUtensorMap tm_w;          // gamma W1 bf16 [2I][C] (tiles of 128 a columns then their 128 b): dims {C, 2I, 1}, box {64, 256, 1}, SW128
  const float2* stats;       // [rows] (mean, rstd)
  const float* colsum;       // [2I] sum_k (gamma W1)[k][n], of the bf16 values the GEMM reads
  const float* bias;         // [2I] beta W1
  __nv_bfloat16* out;        // [rows][I]
  long long rows; int I, kc, tiles_n, tiles_m, num_tiles;
};

#define G90_DEVI __device__ __forceinline__
#if LF_GLU90
G90_DEVI uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
G90_DEVI void mbar_init(uint64_t* b, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su32(b)), "r"(c) : "memory"); }
G90_DEVI void mbar_arrive(uint64_t* b) { asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(su32(b)) : "memory"); }
G90_DEVI void mbar_expect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(su32(b)), "r"(bytes) : "memory");
}
G90_DEVI void mbar_wait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(su32(b)), "r"(phase) : "memory");
}
G90_DEVI void tma3(void* dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(su32(dst)), "l"(m), "r"(su32(bar)), "r"(c0), "r"(c1), "r"(0) : "memory");
}
G90_DEVI uint64_t desc(uint32_t a) {   // K-major, 128-byte swizzle: rows of 128 B, 8-row groups 1024 B apart
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
G90_DEVI void fence_regs(float (&a)[128]) {
#pragma unroll
  for (int i = 0; i < 128; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
G90_DEVI float sigm(float g) { float t; asm("tanh.approx.f32 %0, %1;\n" : "=f"(t) : "f"(0.5f * g)); return fmaf(0.5f, t, 0.5f); }
G90_DEVI uint32_t pack_bf16(float lo, float hi) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
// D[64x256 f32] += A[64x16 bf16] B[16x256 bf16], both from shared memory descriptors
template <int SD = 1>
G90_DEVI void mma256(float (&d)[128], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\nwgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, %128, %129, 0, 1, 1, 0, 0;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]), "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]), "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63]), "=f"(d[64]), "=f"(d[65]), "=f"(d[66]), "=f"(d[67]), "=f"(d[68]), "=f"(d[69]), "=f"(d[70]), "=f"(d[71]), "=f"(d[72]), "=f"(d[73]), "=f"(d[74]), "=f"(d[75]), "=f"(d[76]), "=f"(d[77]), "=f"(d[78]), "=f"(d[79]), "=f"(d[80]), "=f"(d[81]), "=f"(d[82]), "=f"(d[83]), "=f"(d[84]), "=f"(d[85]), "=f"(d[86]), "=f"(d[87]), "=f"(d[88]), "=f"(d[89]), "=f"(d[90]), "=f"(d[91]), "=f"(d[92]), "=f"(d[93]), "=f"(d[94]), "=f"(d[95]), "=f"(d[96]), "=f"(d[97]), "=f"(d[98]), "=f"(d[99]), "=f"(d[100]), "=f"(d[101]), "=f"(d[102]), "=f"(d[103]), "=f"(d[104]), "=f"(d[105]), "=f"(d[106]), "=f"(d[107]), "=f"(d[108]), "=f"(d[109]), "=f"(d[110]), "=f"(d[111]), "=f"(d[112]), "=f"(d[113]), "=f"(d[114]), "=f"(d[115]), "=f"(d[116]), "=f"(d[117]), "=f"(d[118]), "=f"(d[119]), "=f"(d[120]), "=f"(d[121]), "=f"(d[122]), "=f"(d[123]), "=f"(d[124]), "=f"(d[125]), "=f"(d[126]), "=f"(d[127])
      : "l"(da), "l"(db));
  } else {
    asm volatile(
      "{\nwgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, %128, %129, 1, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
      : "l"(da), "l"(db));
  }
}
G90_DEVI void tma_store3(const CUtensorMap* m, const void* src, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
               :: "l"(m), "r"(su32(src)), "r"(c0), "r"(c1), "r"(0) : "memory");
}
G90_DEVI void tma3Mcast(void* dst, const CUtensorMap* tm, uint64_t* bar, int c0, int c1, uint16_t mask) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster "
               "[%0], [%1, {%3, %4, 0}], [%2], %5;\n"
               :: "r"(su32(dst)), "l"(tm), "r"(su32(bar)), "r"(c0), "r"(c1), "h"(mask) : "memory");
}
G90_DEVI void mbar_arrive_remote(uint64_t* bar, uint32_t peerRank) {
  uint32_t rb;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(rb) : "r"(su32(bar)), "r"(peerRank));
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];\n" :: "r"(rb) : "memory");
}
#endif

#if !defined(LF_AF3_MAIN_TU)
__global__ void __launch_bounds__(NTHR, 1) glu90K(const __grid_constant__ Params p) {
#if LF_GLU90
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + NST * STAGE + 2 * OUTB);
  uint64_t* empty = full + NST;
  uint64_t* order = empty + NST;      // [consumer]: its turn at the main loop
  const int wg = threadIdx.x / 128, t = threadIdx.x % 128;
  if (threadIdx.x == 0) {
    for (int i = 0; i < NST; ++i) { mbar_init(&full[i], 1); mbar_init(&empty[i], 1); }
    mbar_init(&order[0], 1); mbar_init(&order[1], 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (wg == 0) {
    // the producer: every tile's K chunks through the ring
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (t == 0) {
      int s = 0; uint32_t ph = 0;
      for (int tile = blockIdx.x; tile < p.num_tiles; tile += gridDim.x) {
        const int m0 = (tile / p.tiles_n) * BM, n0 = (tile % p.tiles_n) * BN;
        for (int k = 0; k < p.kc; ++k) {
          mbar_wait(&empty[s], ph ^ 1);
          uint8_t* st = smem + s * STAGE;
          mbar_expect(&full[s], STAGE);
          tma3(st, &p.tm_x, &full[s], k * KC, m0);
          tma3(st + BM * KC * 2, &p.tm_w, &full[s], k * KC, n0);
          if (++s == NST) { s = 0; ph ^= 1; }
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  const int cw = wg - 1, w = t / 32, l = t % 32;
  __nv_bfloat16* outs = reinterpret_cast<__nv_bfloat16*>(smem + NST * STAGE + cw * OUTB);   // [2][64 rows][64 hidden]
  // ping-pong: consumer c takes the CTA's tiles c, c + 2, ..., and their main loops take turns (order[]), so the ring is read in its
  // own order - a wait is never more than a phase ahead - while one consumer's epilogue runs under the other's main loop
  uint32_t tl = 0, mine = 0;
  for (int tile = blockIdx.x; tile < p.num_tiles; tile += gridDim.x, ++tl) {
    if ((int)(tl & 1) != cw) continue;
    const int m0 = (tile / p.tiles_n) * BM, n0 = (tile % p.tiles_n) * BN;
    float acc[128];
#pragma unroll
    for (int i = 0; i < 128; ++i) acc[i] = 0.f;
    fence_regs(acc);    // zeroed before the first wgmma reads them (an accumulator defined by other instructions serialises wgmma: C7515)
    mbar_wait(&order[cw], (mine & 1) ^ (cw == 0 ? 1u : 0u));
    int prev = -1;
    for (int k = 0; k < p.kc; ++k) {
      const uint32_t seq = tl * p.kc + k, s = seq % NST;
      mbar_wait(&full[s], (seq / NST) & 1);
      const uint32_t a = su32(smem + s * STAGE), b = su32(smem + s * STAGE + BM * KC * 2);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
      for (int kk = 0; kk < KC / 16; ++kk) mma256(acc, desc(a + kk * 32), desc(b + kk * 32));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      // one group in flight: the previous chunk's MMAs are done, so its stage goes back to the producer
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      if (prev >= 0 && t == 0) mbar_arrive(&empty[prev]);
      prev = (int)s;
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    if (t == 0) { mbar_arrive(&empty[prev]); mbar_arrive(&order[1 - cw]); }
    ++mine;
    fence_regs(acc);
    // the epilogue: rows rl and rl + 8 of this warpgroup's 64, columns (8 j + 2 (l % 4)) and + 1 of the tile; j < 16 the a half, j + 16
    // its b. Staged in shared memory and stored by TMA (the previous tile's store must have read it first)
    const int rl = w * 16 + l / 4;
    const long long r = m0 + rl;
    const float2 s0 = r < p.rows ? p.stats[r] : make_float2(0.f, 0.f);
    const float2 s1 = r + 8 < p.rows ? p.stats[r + 8] : make_float2(0.f, 0.f);
    if (t == 0) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
    asm volatile("bar.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
#pragma unroll
    for (int j = 0; j < HN / 8; ++j) {
      const int c = 8 * j + 2 * (l % 4);
      const float2 ca = *reinterpret_cast<const float2*>(p.colsum + n0 + c), cb = *reinterpret_cast<const float2*>(p.colsum + n0 + HN + c);
      const float2 ba = *reinterpret_cast<const float2*>(p.bias + n0 + c), bb = *reinterpret_cast<const float2*>(p.bias + n0 + HN + c);
      float h[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 st = e < 2 ? s0 : s1;
        const float csa = (e & 1) ? ca.y : ca.x, csb = (e & 1) ? cb.y : cb.x, bia = (e & 1) ? ba.y : ba.x, bib = (e & 1) ? bb.y : bb.x;
        const float ya = fmaf(st.y, acc[4 * j + e] - st.x * csa, bia), yb = fmaf(st.y, acc[4 * (j + HN / 8) + e] - st.x * csb, bib);
        h[e] = ya * sigm(ya) * yb;
      }
      __nv_bfloat16* half_ = outs + (c / 64) * 64 * 64;
      *reinterpret_cast<uint32_t*>(half_ + rl * 64 + c % 64) = pack_bf16(h[0], h[1]);
      *reinterpret_cast<uint32_t*>(half_ + (rl + 8) * 64 + c % 64) = pack_bf16(h[2], h[3]);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("bar.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
    if (t == 0) {
      const int hcol = (n0 / BN) * HN, row = m0;
      tma_store3(&p.tm_o, outs, hcol, row);              // (rows past the end are clipped by the map)
      tma_store3(&p.tm_o, outs + 64 * 64, hcol + 64, row);
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
  }
  if (t == 0) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}

// Upgraded 3-WG ping-pong BM=64 BN=256 glu90K: scaleD=0, MG=8 L2 swizzle, SWIZZLE_128B tm_o, early order[] release, __ldg.
template <bool SWZ = true>
__global__ void __launch_bounds__(NTHR, 1) glu90KOpt(const __grid_constant__ Params p) {
#if LF_GLU90
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + NST * STAGE + 2 * OUTB);
  uint64_t* empty = full + NST;
  uint64_t* order = empty + NST;
  const int wg = threadIdx.x / 128, t = threadIdx.x % 128;
  auto decodeTile = [&](int tile, int& m0, int& n0) {
    if constexpr (SWZ) {
      constexpr int MG = 8;
      const int grpTiles = MG * p.tiles_n;
      const int g = tile / grpTiles, rem = tile - g * grpTiles;
      const int mBase = g * MG;
      const int mRem = min(MG, p.tiles_m - mBase);
      m0 = (mBase + (rem % mRem)) * BM;
      n0 = (rem / mRem) * BN;
    } else {
      m0 = (tile / p.tiles_n) * BM;
      n0 = (tile % p.tiles_n) * BN;
    }
  };
  if (threadIdx.x == 0) {
    for (int i = 0; i < NST; ++i) { mbar_init(&full[i], 1); mbar_init(&empty[i], 1); }
    mbar_init(&order[0], 1); mbar_init(&order[1], 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (t == 0) {
      int s = 0; uint32_t ph = 0;
      for (int tile = blockIdx.x; tile < p.num_tiles; tile += gridDim.x) {
        int m0, n0; decodeTile(tile, m0, n0);
        for (int k = 0; k < p.kc; ++k) {
          mbar_wait(&empty[s], ph ^ 1);
          uint8_t* st = smem + s * STAGE;
          mbar_expect(&full[s], STAGE);
          tma3(st, &p.tm_x, &full[s], k * KC, m0);
          tma3(st + BM * KC * 2, &p.tm_w, &full[s], k * KC, n0);
          if (++s == NST) { s = 0; ph ^= 1; }
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  const int cw = wg - 1, w = t / 32, l = t % 32;
  __nv_bfloat16* outs = reinterpret_cast<__nv_bfloat16*>(smem + NST * STAGE + cw * OUTB);
  uint32_t tl = 0, mine = 0;
  for (int tile = blockIdx.x; tile < p.num_tiles; tile += gridDim.x, ++tl) {
    if ((int)(tl & 1) != cw) continue;
    int m0, n0; decodeTile(tile, m0, n0);
    float acc[128];
    mbar_wait(&order[cw], (mine & 1) ^ (cw == 0 ? 1u : 0u));
    const uint32_t seq0 = tl * p.kc, s0 = seq0 % NST;
    mbar_wait(&full[s0], (seq0 / NST) & 1);
    const uint32_t a0 = su32(smem + s0 * STAGE), b0 = su32(smem + s0 * STAGE + BM * KC * 2);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    mma256<0>(acc, desc(a0), desc(b0));
    mma256<1>(acc, desc(a0 + 32), desc(b0 + 32));
    mma256<1>(acc, desc(a0 + 64), desc(b0 + 64));
    mma256<1>(acc, desc(a0 + 96), desc(b0 + 96));
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    int prev = (int)s0;
    for (int k = 1; k < p.kc; ++k) {
      const uint32_t seq = seq0 + k, s = seq % NST;
      mbar_wait(&full[s], (seq / NST) & 1);
      const uint32_t a = su32(smem + s * STAGE), b = su32(smem + s * STAGE + BM * KC * 2);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
      for (int kk = 0; kk < KC / 16; ++kk) mma256<1>(acc, desc(a + kk * 32), desc(b + kk * 32));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      if (t == 0) mbar_arrive(&empty[prev]);
      prev = (int)s;
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    if (t == 0) { mbar_arrive(&empty[prev]); mbar_arrive(&order[1 - cw]); }
    ++mine;
    fence_regs(acc);
    const int rl = w * 16 + l / 4;
    const long long r = m0 + rl;
    const float2 s0v = r < p.rows ? __ldg(p.stats + r) : make_float2(0.f, 0.f);
    const float2 s1v = r + 8 < p.rows ? __ldg(p.stats + r + 8) : make_float2(0.f, 0.f);
    const uint32_t sw0 = (uint32_t)(rl & 7) << 3;
    const uint32_t sw1 = (uint32_t)((rl + 8) & 7) << 3;
    if (t == 0) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
    asm volatile("bar.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
#pragma unroll
    for (int j = 0; j < HN / 8; ++j) {
      const int c = 8 * j + 2 * (l % 4);
      const float2 ca = __ldg(reinterpret_cast<const float2*>(p.colsum + n0 + c));
      const float2 cb = __ldg(reinterpret_cast<const float2*>(p.colsum + n0 + HN + c));
      const float2 ba = __ldg(reinterpret_cast<const float2*>(p.bias + n0 + c));
      const float2 bb = __ldg(reinterpret_cast<const float2*>(p.bias + n0 + HN + c));
      float h[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 st = e < 2 ? s0v : s1v;
        const float csa = (e & 1) ? ca.y : ca.x, csb = (e & 1) ? cb.y : cb.x, bia = (e & 1) ? ba.y : ba.x, bib = (e & 1) ? bb.y : bb.x;
        const float ya = fmaf(st.y, acc[4 * j + e] - st.x * csa, bia), yb = fmaf(st.y, acc[4 * (j + HN / 8) + e] - st.x * csb, bib);
        h[e] = ya * sigm(ya) * yb;
      }
      __nv_bfloat16* half_ = outs + (c / 64) * 64 * 64;
      *reinterpret_cast<uint32_t*>(half_ + rl * 64 + ((uint32_t)(c & 63) ^ sw0)) = pack_bf16(h[0], h[1]);
      *reinterpret_cast<uint32_t*>(half_ + (rl + 8) * 64 + ((uint32_t)(c & 63) ^ sw1)) = pack_bf16(h[2], h[3]);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("bar.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
    if (t == 0) {
      const int hcol = (n0 / BN) * HN, row = m0;
      tma_store3(&p.tm_o, outs, hcol, row);
      tma_store3(&p.tm_o, outs + 64 * 64, hcol + 64, row);
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
  }
  if (t == 0) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}
#endif

#if !defined(LF_GLU90_TU)
// Fast templated LayerNorm stats: 8 lanes/row (4 rows/warp, 32 rows/CTA), coalesced LDG.128, 1-pass sum+sumsq, 0 spill.
template <int C>
__global__ void rowStatsFastK(const __nv_bfloat16* __restrict__ x, float2* __restrict__ st, long long rows, float eps) {
  static_assert(C % 64 == 0, "C multiple of 64");
  constexpr int SL = C / 64;
  const int sub = threadIdx.x >> 3, lane8 = threadIdx.x & 7;
  const long long row = (long long)blockIdx.x * 32 + sub;
  if (row >= rows) return;
  const __nv_bfloat16* rp = x + row * C;
  float sum = 0.f, ss = 0.f;
#pragma unroll
  for (int sl = 0; sl < SL; ++sl) {
    const uint4 u = __ldg(reinterpret_cast<const uint4*>(rp + sl * 64 + (lane8 << 3)));
    const float a0 = __uint_as_float(u.x << 16), a1 = __uint_as_float(u.x & 0xffff0000u);
    const float a2 = __uint_as_float(u.y << 16), a3 = __uint_as_float(u.y & 0xffff0000u);
    const float a4 = __uint_as_float(u.z << 16), a5 = __uint_as_float(u.z & 0xffff0000u);
    const float a6 = __uint_as_float(u.w << 16), a7 = __uint_as_float(u.w & 0xffff0000u);
    sum += ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
    ss = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3,
         fmaf(a4, a4, fmaf(a5, a5, fmaf(a6, a6, fmaf(a7, a7, ss))))))));
  }
  sum += __shfl_xor_sync(0xffffffffu, sum, 4);
  sum += __shfl_xor_sync(0xffffffffu, sum, 2);
  sum += __shfl_xor_sync(0xffffffffu, sum, 1);
  ss  += __shfl_xor_sync(0xffffffffu, ss,  4);
  ss  += __shfl_xor_sync(0xffffffffu, ss,  2);
  ss  += __shfl_xor_sync(0xffffffffu, ss,  1);
  if (lane8 == 0) {
    const float invC = 1.f / (float)C;
    const float mean = sum * invC;
    const float var  = fmaxf(fmaf(-mean, mean, ss * invC), 0.f);
    st[row] = make_float2(mean, rsqrtf(var + eps));
  }
}

// the rows' LayerNorm statistics: a warp a row, (mean, rstd)
__global__ void rowStatsK(const __nv_bfloat16* __restrict__ x, float2* __restrict__ st, long long rows, int C, float eps) {
  const long long row = (long long)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int l = threadIdx.x % 32;
  if (row >= rows) return;
  const uint4* xr = reinterpret_cast<const uint4*>(x + row * C);
  float s = 0.f, q = 0.f;
  float v[16];      // C / 8 / 32 <= 2 chunks of 8 a lane at 512 channels
  int nv = 0;
  for (int c = l; c < C / 8; c += 32) {
    uint4 u = xr[c];
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float lo = __uint_as_float(w[i] << 16), hi = __uint_as_float(w[i] & 0xffff0000u);
      if (nv < 16) { v[nv++] = lo; v[nv++] = hi; }
      s += lo + hi;
    }
  }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  const float mean = s / C;
  for (int i = 0; i < nv; ++i) { const float d = v[i] - mean; q += d * d; }
  for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
  if (l == 0) st[row] = make_float2(mean, rsqrtf(q / C + eps));
}

// gamma W1 in the kernel's tile order, bf16, and its column sums (of those bf16 values) and beta W1: a thread an output column
__global__ void foldK(const half* __restrict__ W1, const float* __restrict__ gamma, const float* __restrict__ beta, int C, int I,
                      __nv_bfloat16* __restrict__ wt, float* __restrict__ colsum, float* __restrict__ bias) {
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= 2 * I) return;
  const int tile = n / BN, q = n % BN;
  const int col = q < HN ? tile * HN + q : I + tile * HN + (q - HN);   // W1 [C][2I]: the a (silu) half, then b
  float cs = 0.f, bs = 0.f;
  for (int k = 0; k < C; ++k) {
    const float wv = __half2float(W1[(size_t)k * 2 * I + col]);
    const __nv_bfloat16 g = __float2bfloat16(gamma[k] * wv);
    wt[(size_t)n * C + k] = g;
    cs += __bfloat162float(g);
    bs += beta[k] * wv;
  }
  colsum[n] = cs; bias[n] = bs;
}

// Where it runs: a compute capability 9.0 card built for sm_90a, the 64-channel K chunks and 64-column hidden halves whole, and a pair
// big enough to fill the persistent grid
inline bool use(int C, int I, size_t rows) {
  static const bool hopper = hopperKernels();
  return hopper && C % 64 == 0 && C <= 512 && I % HN == 0 && rows >= 16384;
}

struct Folded { __nv_bfloat16* w; float* colsum; float* bias; };
inline Folded folded(const std::string& pre, int C, int I) {
  static LF_TLS std::map<std::string, Folded> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : cache) { CK(cudaFreeAsync(kv.second.w, STREAM)); CK(cudaFreeAsync(kv.second.colsum, STREAM)); CK(cudaFreeAsync(kv.second.bias, STREAM)); }
      cache.clear();
    });
    hooked = true;
  }
  auto it = cache.find(pre);
  if (it != cache.end()) return it->second;
  Folded f{poolAllocT<__nv_bfloat16>((size_t)2 * I * C), poolAllocT<float>((size_t)2 * I), poolAllocT<float>((size_t)2 * I)};
  foldK<<<(unsigned)((2 * I + 127) / 128), 128, 0, STREAM>>>(Wh(pre + ".transition1"), W(pre + ".inputLayerNormScale"),
                                                               W(pre + ".inputLayerNormOffset"), C, I, f.w, f.colsum, f.bias);
  return cache[pre] = f;
}

// gated [rows][I] bf16 = silu(LN(x) W1a) * (LN(x) W1b), x the bf16 pair rows [rows][C]
inline void upFromBf16(const __nv_bfloat16* x, const float2* st, size_t rows, int C, int I, const std::string& pre, __nv_bfloat16* gated) {
  const Folded f = folded(pre, C, I);
  static const int optEnv = -1;
  const int opt = optEnv >= 0 ? optEnv : (rows >= 100000 ? 1 : 0);
  Params p;
  p.tm_x = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, x, {(uint64_t)C, rows, 1}, {(uint64_t)C * 2, rows * C * 2}, {KC, BM, 1},
                      CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, f.w, {(uint64_t)C, (uint64_t)2 * I, 1}, {(uint64_t)C * 2, (uint64_t)2 * I * C * 2},
                      {KC, BN, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_o = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, gated, {(uint64_t)I, rows, 1}, {(uint64_t)I * 2, rows * I * 2}, {64, 64, 1},
                      opt > 0 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE);
  p.stats = st; p.colsum = f.colsum; p.bias = f.bias; p.out = gated;
  p.rows = (long long)rows; p.I = I; p.kc = C / KC; p.tiles_n = 2 * I / BN;
  p.tiles_m = (int)((rows + BM - 1) / BM);
  p.num_tiles = p.tiles_m * p.tiles_n;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
#if defined(LF_AF3_MAIN_TU)
  void tu_launchBf16(int opt, const Params& p, int sms, cudaStream_t stream);
  tu_launchBf16(opt, p, sms, STREAM);
#else
  if (opt == 1) {
    static LF_TLS bool attr = false;
    if (!attr) { smemAttrNamed((glu90KOpt<true>), (size_t)SMEM, "glu90::glu90KOpt<swz>"); attr = true; }
    glu90KOpt<true><<<(unsigned)std::min(p.num_tiles, sms), NTHR, SMEM, STREAM>>>(p);
  } else if (opt >= 2) {
    static LF_TLS bool attr = false;
    if (!attr) { smemAttrNamed((glu90KOpt<false>), (size_t)SMEM, "glu90::glu90KOpt<plain>"); attr = true; }
    glu90KOpt<false><<<(unsigned)std::min(p.num_tiles, sms), NTHR, SMEM, STREAM>>>(p);
  } else {
    static LF_TLS bool attr = false;
    if (!attr) { smemAttrNamed(glu90K, (size_t)SMEM, "glu90::glu90K"); attr = true; }
    glu90K<<<(unsigned)std::min(p.num_tiles, sms), NTHR, SMEM, STREAM>>>(p);
  }
#endif
}

inline void up(const __nv_bfloat16* x, size_t rows, int C, int I, const std::string& pre, __nv_bfloat16* gated) {
  float2* st = scratch<float2>("glu90.stats", rows);
  static const bool fastLn = true;
  const unsigned nb32 = (unsigned)((rows + 31) / 32);
  if (fastLn && C == 256)      rowStatsFastK<256><<<nb32, 256, 0, STREAM>>>(x, st, (long long)rows, 1e-5f);
  else if (fastLn && C == 320) rowStatsFastK<320><<<nb32, 256, 0, STREAM>>>(x, st, (long long)rows, 1e-5f);
  else if (fastLn && C == 384) rowStatsFastK<384><<<nb32, 256, 0, STREAM>>>(x, st, (long long)rows, 1e-5f);
  else if (fastLn && C == 448) rowStatsFastK<448><<<nb32, 256, 0, STREAM>>>(x, st, (long long)rows, 1e-5f);
  else if (fastLn && C == 512) rowStatsFastK<512><<<nb32, 256, 0, STREAM>>>(x, st, (long long)rows, 1e-5f);
  else                         rowStatsK<<<(unsigned)((rows + 7) / 8), 256, 0, STREAM>>>(x, st, (long long)rows, C, 1e-5f);
  upFromBf16(x, st, rows, C, I, pre, gated);
}

// Convert f32 rows [rows][C] -> bf16 rows + exact bf16-rounded (mean, rstd) in one pass (16 lanes/row, coalesced float4/uint2).
template <int C>
__global__ void floatToBf16StatsK(const float* __restrict__ x, __nv_bfloat16* __restrict__ xbf,
                                  float2* __restrict__ st, long long rows, float eps) {
  static_assert(C % 64 == 0, "C multiple of 64");
  constexpr int SL = C / 64;
  const long long row = (long long)blockIdx.x * 16 + (threadIdx.x >> 4);
  const int l = threadIdx.x & 15;
  if (row >= rows) return;
  const unsigned hwMask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
  const float4* xr = reinterpret_cast<const float4*>(x + row * C);
  uint2* ob = reinterpret_cast<uint2*>(xbf + row * C);
  float v[SL * 4];
  float s = 0.f;
#pragma unroll
  for (int sl = 0; sl < SL; ++sl) {
    const float4 f = __ldg(xr + sl * 16 + l);
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(f.x, f.y);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(f.z, f.w);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&b0);
    u.y = *reinterpret_cast<const uint32_t*>(&b1);
    ob[sl * 16 + l] = u;
    const float v0 = __uint_as_float(u.x << 16), v1 = __uint_as_float(u.x & 0xffff0000u);
    const float v2 = __uint_as_float(u.y << 16), v3 = __uint_as_float(u.y & 0xffff0000u);
    v[sl * 4 + 0] = v0; v[sl * 4 + 1] = v1; v[sl * 4 + 2] = v2; v[sl * 4 + 3] = v3;
    s += (v0 + v1) + (v2 + v3);
  }
#pragma unroll
  for (int o = 8; o; o >>= 1) { s += __shfl_xor_sync(hwMask, s, o); }
  const float mean = s * (1.f / (float)C);
  float q = 0.f;
#pragma unroll
  for (int i = 0; i < SL * 4; ++i) { const float d = v[i] - mean; q += d * d; }
#pragma unroll
  for (int o = 8; o; o >>= 1) { q += __shfl_xor_sync(hwMask, q, o); }
  if (l == 0) st[row] = make_float2(mean, rsqrtf(q * (1.f / (float)C) + eps));
}

inline bool use16Float(int C, int I, size_t rows) {
  static const bool on = hopperKernels() && !fp8TriHopper();
  static const bool on384 = true;
  return on && (C == 192 || (on384 && C == 384)) && I % HN == 0 && rows >= 16384;
}

inline void upDown16Float(const float* x, float* dst, size_t rows, int C, int I, const std::string& pre,
                          __nv_bfloat16* xbf, __nv_bfloat16* gated) {
  float2* st = scratch<float2>("glu90.stats", rows);
  const unsigned nb = (unsigned)((rows + 15) / 16);
  if (C == 192)      floatToBf16StatsK<192><<<nb, 256, 0, STREAM>>>(x, xbf, st, (long long)rows, 1e-5f);
  else if (C == 384) floatToBf16StatsK<384><<<nb, 256, 0, STREAM>>>(x, xbf, st, (long long)rows, 1e-5f);
  else               floatToBf16StatsK<256><<<nb, 256, 0, STREAM>>>(x, xbf, st, (long long)rows, 1e-5f);
  upFromBf16(xbf, st, rows, C, I, pre, gated);
  linear<__nv_bfloat16, float>(gated, dst, rows, I, C, pre + ".transition2", false, 1.f);
}
#endif

// ============================================================================================================================
// FP8 wide-pair transition (Hopper sm_90a, C in {256, 384, 512}, I % 128 == 0):
//   1. lnPairE4K<C>: bf16 pair -> LN(x)*gamma+beta quantized to e4m3 at F8_XSC = 16 (range +-28, matching pair90.cuh's tr90).
//   2. glu90Fp8K<OUT8>: persistent 3-WG ping-pong wgmma m64n256k32.f32.e4m3.e4m3 (M-group=8 L2 tile swizzle, SWIZZLE_128B TMA
//      output staging -> 0 bank conflicts, 0 spills, 0 C751x).
//      - OUT8 = false (bf16 gated -> exact bf16 linear<B16, B16> down-projection): 4-stage 40 KB ring + 2x16 KB output (193 KB).
//      - OUT8 = true  (e4m3 gated at hsc -> cuBLASLt fp8GemmTN down-projection): 5-stage 40 KB ring + 2x8 KB output (217 KB).
// Controlled by AF3_GLU90_FP8=0 (off -> bf16 glu90::up + linear), AF3_GLU90_DOWN8=0/1 (default 0/1), AF3_GLU90_HSC (default 2).
// ============================================================================================================================
constexpr int F8_KC = 128;
constexpr int F8_STAGE = (BM + BN) * F8_KC;                   // (64 + 256) * 128 = 40 KB (40 * 1024)
constexpr int F8_NST8 = 5, F8_OUTB8 = 64 * HN;                // 5x40 KB + 2x8 KB = 216 KB
constexpr int F8_SMEM8 = F8_NST8 * F8_STAGE + 2 * F8_OUTB8 + 1024 + 256;
constexpr int F8_NST16 = 4, F8_OUTB16 = 64 * HN * 2;          // 4x40 KB + 2x16 KB = 192 KB
constexpr int F8_SMEM16 = F8_NST16 * F8_STAGE + 2 * F8_OUTB16 + 1024 + 256;
static_assert((2 * F8_NST8 + 2) * 8 <= 256, "glu90 fp8 barriers");
static_assert(F8_SMEM8 <= 232448 && F8_SMEM16 <= 232448, "glu90 fp8 shared memory");
constexpr float F8_XSC = 16.f;

#ifndef LF_GLU_KTAIL
#define LF_GLU_KTAIL 1   // (--define=LF_GLU_KTAIL=0: every K chunk in full - the control)
#endif
struct Params8 {
  CUtensorMap tm_x;          // LN(pair) e4m3 [rows][C]: box {128, 64, 1}, SW128
  CUtensorMap tm_w;          // W1 e4m3 [2I][C] (128a|128b tiles): box {128, 256, 1}, SW128
  CUtensorMap tm_o;          // gated [rows][I]: e4m3 box {128, 64, 1} or bf16 box {64, 64, 1}, SW128
  float inv1;                // 1 / (F8_XSC * s1)
  float hsc;                 // e4m3 output scale (OUT8=true only)
  long long rows;
  int I, kc, tiles_n, tiles_m, num_tiles;
  int halfLast;              // C % 128 == 64 (Mol-1's 320 and 448, and 192: its MSA transition): the last K chunk's upper 64 channels are zero fill
};

#if LF_GLU90
G90_DEVI float bflo(uint32_t u) { return __uint_as_float(u << 16); }
G90_DEVI float bfhi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }
G90_DEVI uint32_t pack_e4x2(float lo, float hi) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo));
  return (uint32_t)r;
}
G90_DEVI uint64_t desc128(uint32_t a) { return ((uint64_t)(a >> 4) & 0x3fffULL) | (64ULL << 32) | (1ULL << 62); }
template <int OA, int OB, int SD>
G90_DEVI void mma256s8(float (&d)[128], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
    "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %128, %132;\nadd.u32 lb, %130, %133;\n"
    "mov.b64 da, {la, %129};\nmov.b64 db, {lb, %131};\n"
    "wgmma.mma_async.sync.aligned.m64n256k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
    "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
    "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
    "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,"
    "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, da, db, %134, 1, 1;\n}\n"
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
      "+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),
      "+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),
      "+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),
      "+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]),
      "+f"(d[112]),"+f"(d[113]),"+f"(d[114]),"+f"(d[115]),"+f"(d[116]),"+f"(d[117]),"+f"(d[118]),"+f"(d[119]),
      "+f"(d[120]),"+f"(d[121]),"+f"(d[122]),"+f"(d[123]),"+f"(d[124]),"+f"(d[125]),"+f"(d[126]),"+f"(d[127])
    : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4), "n"(SD));
}
template <int FIRST>
G90_DEVI void chunk256s8(float (&acc)[128], uint64_t da, uint64_t db) {
  const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32);
  const uint32_t blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mma256s8<0,  0,  FIRST ? 0 : 1>(acc, alo, ahi, blo, bhi);
  mma256s8<32, 32, 1>(acc, alo, ahi, blo, bhi);
  mma256s8<64, 64, 1>(acc, alo, ahi, blo, bhi);
  mma256s8<96, 96, 1>(acc, alo, ahi, blo, bhi);
}
// (the K tail of a C % 128 == 64 width - Mol-1's 320 and 448, and 192 in its MSA transition: the TMA boxes past C fill both operands with zeros, so the
// chunk's upper two k32 steps add exact zeros; skipped)
G90_DEVI void chunk256s8Half(float (&acc)[128], uint64_t da, uint64_t db) {
  const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32);
  const uint32_t blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mma256s8<0,  0,  1>(acc, alo, ahi, blo, bhi);
  mma256s8<32, 32, 1>(acc, alo, ahi, blo, bhi);
}
G90_DEVI void decodeTile8(int tile, int tiles_m, int tiles_n, int& m0, int& n0) {
  constexpr int MG = 8;
  const int grpTiles = MG * tiles_n;
  const int g = tile / grpTiles;
  const int rem = tile % grpTiles;
  const int mBase = g * MG;
  const int mRem = min(MG, tiles_m - mBase);
  m0 = (mBase + (rem % mRem)) * BM;
  n0 = (rem / mRem) * BN;
}
#endif

#if !defined(LF_GLU90_TU)
template <int C>
__global__ void lnPairE4K(const __nv_bfloat16* __restrict__ x, const float* __restrict__ gamma, const float* __restrict__ beta,
                          uint8_t* __restrict__ out, long long rows) {
#if LF_GLU90
  constexpr int EPL = C / 32;
  const long long row = (long long)blockIdx.x * 8 + (threadIdx.x >> 5);
  const int l = threadIdx.x & 31;
  if (row >= rows) return;
  float v[EPL];
  float s = 0.f, ss = 0.f;
  const __nv_bfloat16* rp = x + row * C;
  if constexpr (C == 512) {
    const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(rp + (l << 3)));
    const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(rp + 256 + (l << 3)));
    v[0] = bflo(x0.x); v[1] = bfhi(x0.x); v[2] = bflo(x0.y); v[3] = bfhi(x0.y);
    v[4] = bflo(x0.z); v[5] = bfhi(x0.z); v[6] = bflo(x0.w); v[7] = bfhi(x0.w);
    v[8] = bflo(x1.x); v[9] = bfhi(x1.x); v[10] = bflo(x1.y); v[11] = bfhi(x1.y);
    v[12] = bflo(x1.z); v[13] = bfhi(x1.z); v[14] = bflo(x1.w); v[15] = bfhi(x1.w);
  } else if constexpr (C == 384) {
    const uint2 x0 = __ldg(reinterpret_cast<const uint2*>(rp + (l << 2)));
    const uint2 x1 = __ldg(reinterpret_cast<const uint2*>(rp + 128 + (l << 2)));
    const uint2 x2 = __ldg(reinterpret_cast<const uint2*>(rp + 256 + (l << 2)));
    v[0] = bflo(x0.x); v[1] = bfhi(x0.x); v[2] = bflo(x0.y); v[3] = bfhi(x0.y);
    v[4] = bflo(x1.x); v[5] = bfhi(x1.x); v[6] = bflo(x1.y); v[7] = bfhi(x1.y);
    v[8] = bflo(x2.x); v[9] = bfhi(x2.x); v[10] = bflo(x2.y); v[11] = bfhi(x2.y);
  } else if constexpr (C == 320 || C == 448) {
    constexpr int NSL64 = C / 64;
#pragma unroll
    for (int sl = 0; sl < NSL64; ++sl) {
      const uint32_t u = __ldg(reinterpret_cast<const uint32_t*>(rp + sl * 64 + (l << 1)));
      v[2 * sl] = bflo(u); v[2 * sl + 1] = bfhi(u);
    }
  } else {
    const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(rp + (l << 3)));
    v[0] = bflo(x0.x); v[1] = bfhi(x0.x); v[2] = bflo(x0.y); v[3] = bfhi(x0.y);
    v[4] = bflo(x0.z); v[5] = bfhi(x0.z); v[6] = bflo(x0.w); v[7] = bfhi(x0.w);
  }
#pragma unroll
  for (int e = 0; e < EPL; ++e) { s += v[e]; }
#pragma unroll
  for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(0xffffffffu, s, o); }
  const float mean = s * (1.f / C);
#pragma unroll
  for (int e = 0; e < EPL; ++e) { const float d = v[e] - mean; ss = fmaf(d, d, ss); }
#pragma unroll
  for (int o = 16; o; o >>= 1) { ss += __shfl_xor_sync(0xffffffffu, ss, o); }
  const float r = rsqrtf(ss * (1.f / C) + 1e-5f);
  const float nmr = -mean * r;
  uint8_t* op = out + row * C;
  if constexpr (C == 512) {
    const int c0 = l << 3, c1 = 256 + c0;
    uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int ch = (i < 2) ? (c0 + i * 4) : (c1 + (i - 2) * 4);
      const float4 g4 = __ldg(reinterpret_cast<const float4*>(gamma + ch));
      const float4 b4 = __ldg(reinterpret_cast<const float4*>(beta + ch));
      const float* vp = v + i * 4;
      w[i] = pack_e4x2(fmaf(fmaf(vp[0], r, nmr), g4.x, b4.x) * F8_XSC, fmaf(fmaf(vp[1], r, nmr), g4.y, b4.y) * F8_XSC) |
             (pack_e4x2(fmaf(fmaf(vp[2], r, nmr), g4.z, b4.z) * F8_XSC, fmaf(fmaf(vp[3], r, nmr), g4.w, b4.w) * F8_XSC) << 16);
    }
    *reinterpret_cast<uint2*>(op + c0) = make_uint2(w[0], w[1]);
    *reinterpret_cast<uint2*>(op + c1) = make_uint2(w[2], w[3]);
  } else if constexpr (C == 384) {
#pragma unroll
    for (int sl = 0; sl < 3; ++sl) {
      const int ch = sl * 128 + (l << 2);
      const float4 g4 = __ldg(reinterpret_cast<const float4*>(gamma + ch));
      const float4 b4 = __ldg(reinterpret_cast<const float4*>(beta + ch));
      const float* vp = v + sl * 4;
      const uint32_t wv =
          pack_e4x2(fmaf(fmaf(vp[0], r, nmr), g4.x, b4.x) * F8_XSC, fmaf(fmaf(vp[1], r, nmr), g4.y, b4.y) * F8_XSC) |
          (pack_e4x2(fmaf(fmaf(vp[2], r, nmr), g4.z, b4.z) * F8_XSC, fmaf(fmaf(vp[3], r, nmr), g4.w, b4.w) * F8_XSC) << 16);
      *reinterpret_cast<uint32_t*>(op + ch) = wv;
    }
  } else if constexpr (C == 320 || C == 448) {
    constexpr int NSL64 = C / 64;
#pragma unroll
    for (int sl = 0; sl < NSL64; ++sl) {
      const int ch = sl * 64 + (l << 1);
      const float2 g2 = __ldg(reinterpret_cast<const float2*>(gamma + ch));
      const float2 b2 = __ldg(reinterpret_cast<const float2*>(beta + ch));
      *reinterpret_cast<uint16_t*>(op + ch) = (uint16_t)pack_e4x2(
          fmaf(fmaf(v[2 * sl], r, nmr), g2.x, b2.x) * F8_XSC,
          fmaf(fmaf(v[2 * sl + 1], r, nmr), g2.y, b2.y) * F8_XSC);
    }
  } else {
    const int c0 = l << 3;
    uint32_t w[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int ch = c0 + i * 4;
      const float4 g4 = __ldg(reinterpret_cast<const float4*>(gamma + ch));
      const float4 b4 = __ldg(reinterpret_cast<const float4*>(beta + ch));
      const float* vp = v + i * 4;
      w[i] = pack_e4x2(fmaf(fmaf(vp[0], r, nmr), g4.x, b4.x) * F8_XSC, fmaf(fmaf(vp[1], r, nmr), g4.y, b4.y) * F8_XSC) |
             (pack_e4x2(fmaf(fmaf(vp[2], r, nmr), g4.z, b4.z) * F8_XSC, fmaf(fmaf(vp[3], r, nmr), g4.w, b4.w) * F8_XSC) << 16);
    }
    *reinterpret_cast<uint2*>(op + c0) = make_uint2(w[0], w[1]);
  }
#endif
}

// Float32 input -> e4m3 LayerNorm for wide float MSA tracks (Mol-1 C=192, Chai-1 C=256).
template <int C>
__global__ void lnFloatE4K(const float* __restrict__ x, const float* __restrict__ gamma,
                           const float* __restrict__ beta, uint8_t* __restrict__ out, long long rows) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  static_assert(C == 192 || C == 256 || C == 384, "lnFloatE4K width");
  const long long row = (long long)blockIdx.x * 8 + (threadIdx.x >> 5);
  if (row >= rows) return;
  const int l = threadIdx.x & 31;
  const float* rp = x + row * C;
  constexpr int K = C / 32;
  float v[K];
  if constexpr (C == 192) {
#pragma unroll
    for (int sl = 0; sl < 3; ++sl) {
      const float2 u = __ldg(reinterpret_cast<const float2*>(rp + sl * 64 + (l << 1)));
      v[2 * sl] = u.x; v[2 * sl + 1] = u.y;
    }
  } else if constexpr (C == 384) {
#pragma unroll
    for (int sl = 0; sl < 3; ++sl) {
      const float4 a = __ldg(reinterpret_cast<const float4*>(rp + sl * 128 + (l << 2)));
      v[4 * sl + 0] = a.x; v[4 * sl + 1] = a.y; v[4 * sl + 2] = a.z; v[4 * sl + 3] = a.w;
    }
  } else {
    const float4 a = __ldg(reinterpret_cast<const float4*>(rp + (l << 3)));
    const float4 b = __ldg(reinterpret_cast<const float4*>(rp + (l << 3) + 4));
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
    v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
  }
  float s = 0.f, ss = 0.f;
#pragma unroll
  for (int i = 0; i < K; ++i) { s += v[i]; ss = fmaf(v[i], v[i], ss); }
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    s += __shfl_xor_sync(0xffffffffu, s, o);
    ss += __shfl_xor_sync(0xffffffffu, ss, o);
  }
  constexpr float invC = 1.f / (float)C;
  const float m = s * invC;
  const float r = rsqrtf(fmaxf(ss * invC - m * m, 0.f) + 1e-5f);
  const float nmr = -m * r;
  uint8_t* op = out + row * C;
  if constexpr (C == 192) {
#pragma unroll
    for (int sl = 0; sl < 3; ++sl) {
      const int ch = sl * 64 + (l << 1);
      const float2 g2 = __ldg(reinterpret_cast<const float2*>(gamma + ch));
      const float2 b2 = __ldg(reinterpret_cast<const float2*>(beta + ch));
      *reinterpret_cast<uint16_t*>(op + ch) = (uint16_t)pack_e4x2(
          fmaf(fmaf(v[2 * sl], r, nmr), g2.x, b2.x) * F8_XSC,
          fmaf(fmaf(v[2 * sl + 1], r, nmr), g2.y, b2.y) * F8_XSC);
    }
  } else if constexpr (C == 384) {
#pragma unroll
    for (int sl = 0; sl < 3; ++sl) {
      const int ch = sl * 128 + (l << 2);
      const float4 g4 = __ldg(reinterpret_cast<const float4*>(gamma + ch));
      const float4 b4 = __ldg(reinterpret_cast<const float4*>(beta + ch));
      const float* vp = v + 4 * sl;
      *reinterpret_cast<uint32_t*>(op + ch) =
          pack_e4x2(fmaf(fmaf(vp[0], r, nmr), g4.x, b4.x) * F8_XSC, fmaf(fmaf(vp[1], r, nmr), g4.y, b4.y) * F8_XSC) |
          (pack_e4x2(fmaf(fmaf(vp[2], r, nmr), g4.z, b4.z) * F8_XSC, fmaf(fmaf(vp[3], r, nmr), g4.w, b4.w) * F8_XSC) << 16);
    }
  } else {
    const int c0 = l << 3;
    uint32_t w[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int ch = c0 + i * 4;
      const float4 g4 = __ldg(reinterpret_cast<const float4*>(gamma + ch));
      const float4 b4 = __ldg(reinterpret_cast<const float4*>(beta + ch));
      const float* vp = v + i * 4;
      w[i] = pack_e4x2(fmaf(fmaf(vp[0], r, nmr), g4.x, b4.x) * F8_XSC, fmaf(fmaf(vp[1], r, nmr), g4.y, b4.y) * F8_XSC) |
             (pack_e4x2(fmaf(fmaf(vp[2], r, nmr), g4.z, b4.z) * F8_XSC, fmaf(fmaf(vp[3], r, nmr), g4.w, b4.w) * F8_XSC) << 16);
    }
    *reinterpret_cast<uint2*>(op + c0) = make_uint2(w[0], w[1]);
  }
#endif
}
#endif

#if !defined(LF_AF3_MAIN_TU)
template <bool OUT8>
__global__ void __launch_bounds__(NTHR, 1) glu90Fp8K(const __grid_constant__ Params8 p) {
#if LF_GLU90
  constexpr int NST8 = OUT8 ? F8_NST8 : F8_NST16;
  constexpr int OUTB8 = OUT8 ? F8_OUTB8 : F8_OUTB16;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + NST8 * F8_STAGE + 2 * OUTB8);
  uint64_t* empty = full + NST8;
  uint64_t* order = empty + NST8;
  const int wg = threadIdx.x / 128, t = threadIdx.x % 128;
  if (threadIdx.x == 0) {
    for (int i = 0; i < NST8; ++i) { mbar_init(&full[i], 1); mbar_init(&empty[i], 1); }
    mbar_init(&order[0], 1); mbar_init(&order[1], 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (t == 0) {
      int s = 0; uint32_t ph = 0;
      for (int tile = blockIdx.x; tile < p.num_tiles; tile += gridDim.x) {
        int m0, n0;
        decodeTile8(tile, p.tiles_m, p.tiles_n, m0, n0);
        for (int k = 0; k < p.kc; ++k) {
          mbar_wait(&empty[s], ph ^ 1);
          uint8_t* st = smem + s * F8_STAGE;
          mbar_expect(&full[s], F8_STAGE);
          tma3(st, &p.tm_x, &full[s], k * F8_KC, m0);
          tma3(st + BM * F8_KC, &p.tm_w, &full[s], k * F8_KC, n0);
          if (++s == NST8) { s = 0; ph ^= 1; }
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  const int cw = wg - 1, w = t / 32, l = t % 32;
  uint8_t* outs = smem + NST8 * F8_STAGE + cw * OUTB8;
  const float inv1 = p.inv1;
  const float hsc = p.hsc;
  uint32_t tl = 0, mine = 0;
  for (int tile = blockIdx.x; tile < p.num_tiles; tile += gridDim.x, ++tl) {
    if ((int)(tl & 1) != cw) continue;
    int m0, n0;
    decodeTile8(tile, p.tiles_m, p.tiles_n, m0, n0);
    float acc[128];
    mbar_wait(&order[cw], (mine & 1) ^ (cw == 0 ? 1u : 0u));
    const uint32_t seq0 = tl * p.kc, s0 = seq0 % NST8;
    mbar_wait(&full[s0], (seq0 / NST8) & 1);
    const uint32_t a0 = su32(smem + s0 * F8_STAGE), b0 = a0 + BM * F8_KC;
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    chunk256s8<1>(acc, desc128(a0), desc128(b0));
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    int prev = (int)s0;
    for (int k = 1; k < p.kc; ++k) {
      const uint32_t seq = seq0 + k, s = seq % NST8;
      mbar_wait(&full[s], (seq / NST8) & 1);
      const uint32_t a = su32(smem + s * F8_STAGE), b = a + BM * F8_KC;
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      chunk256s8<0>(acc, desc128(a), desc128(b));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      if (t == 0) mbar_arrive(&empty[prev]);
      prev = (int)s;
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    if (t == 0) { mbar_arrive(&empty[prev]); mbar_arrive(&order[1 - cw]); }
    ++mine;
    fence_regs(acc);
    const int rl = w * 16 + l / 4, q = l & 3;
    if (t == 0) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
    asm volatile("bar.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
    if constexpr (OUT8) {
      const uint32_t sw0 = (uint32_t)(rl & 7) << 4;
      const uint32_t sw1 = (uint32_t)((rl + 8) & 7) << 4;
#pragma unroll
      for (int j = 0; j < HN / 8; ++j) {
        const int c = 8 * j + 2 * q;
        const float ya0 = acc[4 * j + 0] * inv1, yb0 = acc[4 * (j + HN / 8) + 0] * inv1;
        const float ya1 = acc[4 * j + 1] * inv1, yb1 = acc[4 * (j + HN / 8) + 1] * inv1;
        const float ya2 = acc[4 * j + 2] * inv1, yb2 = acc[4 * (j + HN / 8) + 2] * inv1;
        const float ya3 = acc[4 * j + 3] * inv1, yb3 = acc[4 * (j + HN / 8) + 3] * inv1;
        *reinterpret_cast<uint16_t*>(outs + rl * HN + ((uint32_t)c ^ sw0)) =
            (uint16_t)pack_e4x2(ya0 * sigm(ya0) * yb0 * hsc, ya1 * sigm(ya1) * yb1 * hsc);
        *reinterpret_cast<uint16_t*>(outs + (rl + 8) * HN + ((uint32_t)c ^ sw1)) =
            (uint16_t)pack_e4x2(ya2 * sigm(ya2) * yb2 * hsc, ya3 * sigm(ya3) * yb3 * hsc);
      }
    } else {
      __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(outs);
      const uint32_t sw0 = (uint32_t)(rl & 7) << 3;
      const uint32_t sw1 = (uint32_t)((rl + 8) & 7) << 3;
#pragma unroll
      for (int j = 0; j < HN / 8; ++j) {
        const int c = 8 * j + 2 * q;
        const float ya0 = acc[4 * j + 0] * inv1, yb0 = acc[4 * (j + HN / 8) + 0] * inv1;
        const float ya1 = acc[4 * j + 1] * inv1, yb1 = acc[4 * (j + HN / 8) + 1] * inv1;
        const float ya2 = acc[4 * j + 2] * inv1, yb2 = acc[4 * (j + HN / 8) + 2] * inv1;
        const float ya3 = acc[4 * j + 3] * inv1, yb3 = acc[4 * (j + HN / 8) + 3] * inv1;
        __nv_bfloat16* half_ = ob + (c / 64) * 64 * 64;
        *reinterpret_cast<uint32_t*>(half_ + rl * 64 + ((uint32_t)(c & 63) ^ sw0)) =
            pack_bf16(ya0 * sigm(ya0) * yb0, ya1 * sigm(ya1) * yb1);
        *reinterpret_cast<uint32_t*>(half_ + (rl + 8) * 64 + ((uint32_t)(c & 63) ^ sw1)) =
            pack_bf16(ya2 * sigm(ya2) * yb2, ya3 * sigm(ya3) * yb3);
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("bar.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
    if (t == 0) {
      const int hcol = (n0 / BN) * HN;
      if constexpr (OUT8) {
        tma_store3(&p.tm_o, outs, hcol, m0);
      } else {
        tma_store3(&p.tm_o, outs, hcol, m0);
        tma_store3(&p.tm_o, outs + 64 * 64 * 2, hcol + 64, m0);
      }
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
  }
  if (t == 0) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}

template <bool OUT8, bool CL2 = false>
__global__ void __launch_bounds__(NTHR, 1) glu90Fp8CoopK(const __grid_constant__ Params8 p) {
#if LF_GLU90
  constexpr int BM_C = 128, NST_C = 4, STG_C = (BM_C + BN) * F8_KC;
  constexpr int OUTB8 = OUT8 ? F8_OUTB8 : F8_OUTB16;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + NST_C * STG_C + 2 * OUTB8);
  uint64_t* empty = full + NST_C;
  const int wg = threadIdx.x / 128, t = threadIdx.x % 128;
  const uint32_t rank = CL2 ? (blockIdx.x & 1u) : 0u;
  const uint32_t peer = rank ^ 1u;
  const int clId = CL2 ? ((int)blockIdx.x >> 1) : (int)blockIdx.x;
  const int clStride = CL2 ? ((int)gridDim.x >> 1) : (int)gridDim.x;
  if (threadIdx.x == 0) {
    for (int i = 0; i < NST_C; ++i) { mbar_init(&full[i], 1); mbar_init(&empty[i], CL2 ? 4 : 2); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if constexpr (CL2) {
    asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  }
  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (t == 0) {
      uint32_t seq = 0;
      for (int tile = clId; tile < p.num_tiles; tile += clStride) {
        const int m0 = CL2 ? (((tile / p.tiles_n) * 2 + (int)rank) * BM_C) : ((tile / p.tiles_n) * BM_C);
        const int n0 = (tile % p.tiles_n) * BN;
        for (int k = 0; k < p.kc; ++k, ++seq) {
          const uint32_t s = seq % NST_C, ph = (seq / NST_C) & 1;
          if (seq >= (uint32_t)NST_C) mbar_wait(&empty[s], ph ^ 1);
          uint8_t* st = smem + s * STG_C;
          mbar_expect(&full[s], STG_C);
          tma3(st,        &p.tm_x, &full[s], k * F8_KC, m0);
          tma3(st + 8192, &p.tm_x, &full[s], k * F8_KC, m0 + 64);
          if constexpr (CL2) {
            if (rank == 0u) tma3Mcast(st + 16384, &p.tm_w, &full[s], k * F8_KC, n0, 3u);
          } else {
            tma3(st + 16384, &p.tm_w, &full[s], k * F8_KC, n0);
          }
        }
      }
    }
    if constexpr (CL2) {
      asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  const int cw = wg - 1, w = t / 32, l = t % 32;
  uint8_t* outs = smem + NST_C * STG_C + cw * OUTB8;
  const float inv1 = p.inv1;
  const float hsc = p.hsc;
  uint32_t tl = 0;
  for (int tile = clId; tile < p.num_tiles; tile += clStride, ++tl) {
    const int myM0 = (CL2 ? (((tile / p.tiles_n) * 2 + (int)rank) * BM_C) : ((tile / p.tiles_n) * BM_C)) + cw * 64;
    const int n0 = (tile % p.tiles_n) * BN;
    float acc[128];
    const uint32_t seq0 = tl * (uint32_t)p.kc, s0 = seq0 % NST_C;
    mbar_wait(&full[s0], (seq0 / NST_C) & 1);
    const uint32_t st0 = su32(smem + s0 * STG_C);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    chunk256s8<1>(acc, desc128(st0 + (uint32_t)(cw * 8192)), desc128(st0 + 16384u));
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    int prev = (int)s0;
    for (int k = 1; k < p.kc; ++k) {
      const uint32_t seq = seq0 + (uint32_t)k, s = seq % NST_C;
      mbar_wait(&full[s], (seq / NST_C) & 1);
      const uint32_t st = su32(smem + s * STG_C);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      if (p.halfLast && k == p.kc - 1) chunk256s8Half(acc, desc128(st + (uint32_t)(cw * 8192)), desc128(st + 16384u));
      else chunk256s8<0>(acc, desc128(st + (uint32_t)(cw * 8192)), desc128(st + 16384u));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      if (t == 0) {
        mbar_arrive(&empty[prev]);
        if constexpr (CL2) mbar_arrive_remote(&empty[prev], peer);
      }
      prev = (int)s;
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    if (t == 0) {
      mbar_arrive(&empty[prev]);
      if constexpr (CL2) mbar_arrive_remote(&empty[prev], peer);
    }
    fence_regs(acc);
    const int rl = w * 16 + l / 4, q = l & 3;
    if (t == 0) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
    asm volatile("bar.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
    if constexpr (OUT8) {
      const uint32_t sw0 = (uint32_t)(rl & 7) << 4;
      const uint32_t sw1 = (uint32_t)((rl + 8) & 7) << 4;
#pragma unroll
      for (int j = 0; j < HN / 8; ++j) {
        const int c = 8 * j + 2 * q;
        const float ya0 = acc[4 * j + 0] * inv1, yb0 = acc[4 * (j + HN / 8) + 0] * inv1;
        const float ya1 = acc[4 * j + 1] * inv1, yb1 = acc[4 * (j + HN / 8) + 1] * inv1;
        const float ya2 = acc[4 * j + 2] * inv1, yb2 = acc[4 * (j + HN / 8) + 2] * inv1;
        const float ya3 = acc[4 * j + 3] * inv1, yb3 = acc[4 * (j + HN / 8) + 3] * inv1;
        *reinterpret_cast<uint16_t*>(outs + rl * HN + ((uint32_t)c ^ sw0)) =
            (uint16_t)pack_e4x2(ya0 * sigm(ya0) * yb0 * hsc, ya1 * sigm(ya1) * yb1 * hsc);
        *reinterpret_cast<uint16_t*>(outs + (rl + 8) * HN + ((uint32_t)c ^ sw1)) =
            (uint16_t)pack_e4x2(ya2 * sigm(ya2) * yb2 * hsc, ya3 * sigm(ya3) * yb3 * hsc);
      }
    } else {
      __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(outs);
      const uint32_t sw0 = (uint32_t)(rl & 7) << 3;
      const uint32_t sw1 = (uint32_t)((rl + 8) & 7) << 3;
#pragma unroll
      for (int j = 0; j < HN / 8; ++j) {
        const int c = 8 * j + 2 * q;
        const float ya0 = acc[4 * j + 0] * inv1, yb0 = acc[4 * (j + HN / 8) + 0] * inv1;
        const float ya1 = acc[4 * j + 1] * inv1, yb1 = acc[4 * (j + HN / 8) + 1] * inv1;
        const float ya2 = acc[4 * j + 2] * inv1, yb2 = acc[4 * (j + HN / 8) + 2] * inv1;
        const float ya3 = acc[4 * j + 3] * inv1, yb3 = acc[4 * (j + HN / 8) + 3] * inv1;
        __nv_bfloat16* half_ = ob + (c / 64) * 64 * 64;
        *reinterpret_cast<uint32_t*>(half_ + rl * 64 + ((uint32_t)(c & 63) ^ sw0)) =
            pack_bf16(ya0 * sigm(ya0) * yb0, ya1 * sigm(ya1) * yb1);
        *reinterpret_cast<uint32_t*>(half_ + (rl + 8) * 64 + ((uint32_t)(c & 63) ^ sw1)) =
            pack_bf16(ya2 * sigm(ya2) * yb2, ya3 * sigm(ya3) * yb3);
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("bar.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
    if (t == 0) {
      const int hcol = (n0 / BN) * HN;
      if constexpr (OUT8) {
        tma_store3(&p.tm_o, outs, hcol, myM0);
      } else {
        tma_store3(&p.tm_o, outs, hcol, myM0);
        tma_store3(&p.tm_o, outs + 64 * 64 * 2, hcol + 64, myM0);
      }
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
  }
  if (t == 0) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
  if constexpr (CL2) {
    asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  }
#endif
}

template <bool OUT8>
inline void launchFp8Up(Params8& p, size_t rows, int sms) {
  static const int coopMode = 2;
  if (coopMode >= 1) {
    constexpr int BM_C = 128, NST_C = 4, OUTB8 = OUT8 ? F8_OUTB8 : F8_OUTB16;
    constexpr int SM_C = NST_C * (BM_C + BN) * F8_KC + 2 * OUTB8 + 256;
    static_assert(SM_C <= 232448, "glu90Fp8CoopK smem");
    p.tiles_m = (int)((rows + BM_C - 1) / BM_C);
    if (coopMode >= 2) {
      const int mPairs = (p.tiles_m + 1) / 2;
      p.num_tiles = mPairs * p.tiles_n;
      static LF_TLS int cl2Ok = -1;
      if (cl2Ok < 0) {
        int dev = 0, clSup = 0; CK(cudaGetDevice(&dev));
        CK(cudaDeviceGetAttribute(&clSup, cudaDevAttrClusterLaunch, dev));
        cl2Ok = 0;
        if (clSup) {
          smemAttrNamed((glu90Fp8CoopK<OUT8, true>), (size_t)SM_C, OUT8 ? "glu90::glu90Fp8CoopK<e4m3,CL2>" : "glu90::glu90Fp8CoopK<bf16,CL2>");
          cl2Ok = 1;
        }
      }
      if (cl2Ok == 1) {
        const unsigned grid = (unsigned)std::min(p.num_tiles * 2, sms & ~1);
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(grid); cfg.blockDim = dim3(NTHR);
        cfg.dynamicSmemBytes = SM_C; cfg.stream = STREAM;
        cudaLaunchAttribute attr[1]{};
        attr[0].id = cudaLaunchAttributeClusterDimension;
        attr[0].val.clusterDim.x = 2; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
        cfg.attrs = attr; cfg.numAttrs = 1;
        CK(cudaLaunchKernelEx(&cfg, (glu90Fp8CoopK<OUT8, true>), p));
        return;
      }
    }
    p.num_tiles = p.tiles_m * p.tiles_n;
    static LF_TLS bool attrC = false;
    if (!attrC) { smemAttrNamed((glu90Fp8CoopK<OUT8, false>), (size_t)SM_C, OUT8 ? "glu90::glu90Fp8CoopK<e4m3>" : "glu90::glu90Fp8CoopK<bf16>"); attrC = true; }
    glu90Fp8CoopK<OUT8, false><<<(unsigned)std::min(p.num_tiles, sms), NTHR, SM_C, STREAM>>>(p);
    return;
  }
  constexpr int SM_OLD = OUT8 ? F8_SMEM8 : F8_SMEM16;
  static LF_TLS bool attrOld = false;
  if (!attrOld) { smemAttrNamed((glu90Fp8K<OUT8>), (size_t)SM_OLD, OUT8 ? "glu90::glu90Fp8K<e4m3>" : "glu90::glu90Fp8K<bf16>"); attrOld = true; }
  glu90Fp8K<OUT8><<<(unsigned)std::min(p.num_tiles, sms), NTHR, SM_OLD, STREAM>>>(p);
}
#else
void tu_launchBf16(int opt, const Params& p, int sms, cudaStream_t stream);
void tu_launchFp8Up(bool out8, int C, Params8& p, size_t rows, int sms, cudaStream_t stream);
template <bool OUT8>
inline void launchFp8Up(Params8& p, int C, size_t rows, int sms) {   // (C: the unit sets halfLast - KITE)
  tu_launchFp8Up(OUT8, C, p, rows, sms, STREAM);
}
#endif

#if !defined(LF_GLU90_TU)
// W1 [C][2I] half -> [2I][C] e4m3 in glu90 tile order (128a | 128b), scaled by s1
__global__ void packW1e4K(const half* __restrict__ W1, uint8_t* __restrict__ out, float s1, int C, int I) {
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t tot = (size_t)2 * I * C;
  if (idx >= tot) return;
  const int n = (int)(idx / C), k = (int)(idx % C);
  const int tile = n / BN, q = n % BN;
  const int col = q < HN ? tile * HN + q : I + tile * HN + (q - HN);
  const __nv_fp8_e4m3 v(__half2float(W1[(size_t)k * 2 * I + col]) * s1);
  out[idx] = *reinterpret_cast<const uint8_t*>(&v);
}

// W2 [I][C] half -> [C][I] e4m3 (K-major for fp8GemmTN), scaled by s2
__global__ void packW2e4K(const half* __restrict__ W2, uint8_t* __restrict__ out, float s2, int I, int C) {
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t tot = (size_t)I * C;
  if (idx >= tot) return;
  const int c = (int)(idx / I), k = (int)(idx % I);
  const __nv_fp8_e4m3 v(__half2float(W2[(size_t)k * C + c]) * s2);
  out[idx] = *reinterpret_cast<const uint8_t*>(&v);
}

inline bool use8(int C, int I, size_t rows) {
  static const bool on = fp8TriHopper();
  return on && (C == 256 || C == 320 || C == 384 || C == 448 || C == 512) && I % HN == 0 && rows >= 16384;
}
inline bool use8Float(int C, int I, size_t rows) {
  // Mode 1 (default): Mol-1 C=192 MSA track + OpenDDE C=384 confidence; Mode 2: also C=256 (Chai-1 MSA).
  static const int mode = fp8TriHopper() ? (1) : 0;
  static const bool on384 = true;
  return mode > 0 && (C == 192 || (on384 && C == 384) || (mode >= 2 && C == 256)) && I % HN == 0 && rows >= 16384;
}
// Hopper e4m3 pair transition down-projection: C==384 (OpenDDE) uses hsc=0.25 (range +-1792, 0 ppm clipping across 545B+ bytes at 783 tok).
inline bool down8On(int C) {
  static const int forced = -1;
  return forced >= 0 ? forced != 0 : true;
}

struct Packed8 { uint8_t* w1; uint8_t* w2; float s1; float s2; };
inline Packed8 packed8(const std::string& pre, int C, int I, bool needW2) {
  static LF_TLS std::map<std::string, Packed8> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : cache) {
        if (kv.second.w1) CK(cudaFreeAsync(kv.second.w1, STREAM));
        if (kv.second.w2) CK(cudaFreeAsync(kv.second.w2, STREAM));
      }
      cache.clear();
    });
    hooked = true;
  }
  auto& p = cache[pre];
  if (!p.w1) {
    const half* W1 = Wh(pre + ".transition1");
    const size_t e1 = (size_t)2 * I * C;
    const float mx1 = tri90::absMaxH(W1, e1);
    p.s1 = mx1 > 0.f ? exp2f(floorf(log2f(448.f / mx1))) : 1.f;
    p.w1 = poolAllocT<uint8_t>(e1);
    packW1e4K<<<(unsigned)((e1 + 255) / 256), 256, 0, STREAM>>>(W1, p.w1, p.s1, C, I);
    pdlMarkPack();
  }
  if (needW2 && !p.w2) {
    const half* W2 = Wh(pre + ".transition2");
    const size_t e2 = (size_t)I * C;
    const float mx2 = tri90::absMaxH(W2, e2);
    p.s2 = mx2 > 0.f ? exp2f(floorf(log2f(448.f / mx2))) : 1.f;
    p.w2 = poolAllocT<uint8_t>(e2);
    packW2e4K<<<(unsigned)((e2 + 255) / 256), 256, 0, STREAM>>>(W2, p.w2, p.s2, I, C);
    pdlMarkPack();
  }
  return p;
}

// e4m3 widening writing bf16 gated [rows][I] (OUT8=false) or e4m3 gated + fp8GemmTN down-proj (OUT8=true)
inline void up8Bf16(const __nv_bfloat16* x, size_t rows, int C, int I, const std::string& pre,
                    uint8_t* x8, __nv_bfloat16* gated) {
  const Packed8 w = packed8(pre, C, I, false);
  const float* gamma = W(pre + ".inputLayerNormScale");
  const float* beta = W(pre + ".inputLayerNormOffset");
  const unsigned nb = (unsigned)((rows + 7) / 8);
  if (C == 512) lnPairE4K<512><<<nb, 256, 0, STREAM>>>(x, gamma, beta, x8, (long long)rows);
  else if (C == 448) lnPairE4K<448><<<nb, 256, 0, STREAM>>>(x, gamma, beta, x8, (long long)rows);
  else if (C == 384) lnPairE4K<384><<<nb, 256, 0, STREAM>>>(x, gamma, beta, x8, (long long)rows);
  else if (C == 320) lnPairE4K<320><<<nb, 256, 0, STREAM>>>(x, gamma, beta, x8, (long long)rows);
  else lnPairE4K<256><<<nb, 256, 0, STREAM>>>(x, gamma, beta, x8, (long long)rows);
  Params8 p{};
  p.tm_x = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, x8, {(uint64_t)C, rows, 1}, {(uint64_t)C, rows * C},
                      {F8_KC, BM, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w.w1, {(uint64_t)C, (uint64_t)2 * I, 1},
                      {(uint64_t)C, (uint64_t)2 * I * C}, {F8_KC, BN, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_o = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, gated, {(uint64_t)I, rows, 1}, {(uint64_t)I * 2, rows * I * 2},
                      {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.inv1 = 1.f / (F8_XSC * w.s1); p.hsc = 0.f;
  p.rows = (long long)rows; p.I = I; p.kc = (C + F8_KC - 1) / F8_KC;
  p.tiles_n = 2 * I / BN; p.tiles_m = (int)((rows + BM - 1) / BM);
  p.num_tiles = p.tiles_m * p.tiles_n;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  launchFp8Up<false>(p, C, rows, sms);
}

inline void upDown8(const __nv_bfloat16* x, __nv_bfloat16* dst, size_t rows, int C, int I, const std::string& pre,
                    uint8_t* x8, uint8_t* gated8) {
  static const float hscEnv = 0.f;
  const float hsc = hscEnv > 0.f ? hscEnv : ((C == 384) ? 0.25f : 2.f);
  const Packed8 w = packed8(pre, C, I, true);
  const float* gamma = W(pre + ".inputLayerNormScale");
  const float* beta = W(pre + ".inputLayerNormOffset");
  const unsigned nb = (unsigned)((rows + 7) / 8);
  if (C == 512) lnPairE4K<512><<<nb, 256, 0, STREAM>>>(x, gamma, beta, x8, (long long)rows);
  else if (C == 448) lnPairE4K<448><<<nb, 256, 0, STREAM>>>(x, gamma, beta, x8, (long long)rows);
  else if (C == 384) lnPairE4K<384><<<nb, 256, 0, STREAM>>>(x, gamma, beta, x8, (long long)rows);
  else if (C == 320) lnPairE4K<320><<<nb, 256, 0, STREAM>>>(x, gamma, beta, x8, (long long)rows);
  else lnPairE4K<256><<<nb, 256, 0, STREAM>>>(x, gamma, beta, x8, (long long)rows);
  Params8 p{};
  p.tm_x = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, x8, {(uint64_t)C, rows, 1}, {(uint64_t)C, rows * C},
                      {F8_KC, BM, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w.w1, {(uint64_t)C, (uint64_t)2 * I, 1},
                      {(uint64_t)C, (uint64_t)2 * I * C}, {F8_KC, BN, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_o = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gated8, {(uint64_t)I, rows, 1}, {(uint64_t)I, rows * I},
                      {HN, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.inv1 = 1.f / (F8_XSC * w.s1); p.hsc = hsc;
  p.rows = (long long)rows; p.I = I; p.kc = (C + F8_KC - 1) / F8_KC;
  p.tiles_n = 2 * I / BN; p.tiles_m = (int)((rows + BM - 1) / BM);
  p.num_tiles = p.tiles_m * p.tiles_n;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  launchFp8Up<true>(p, C, rows, sms);
  fp8GemmTN(C, (int)rows, I, 1.f / (hsc * w.s2), w.w2, I, 0, gated8, I, 0, dst, C, 0, 1, CUDA_R_16BF, 1.f);
}

inline void upDown8Float(const float* x, float* dst, size_t rows, int C, int I, const std::string& pre,
                         uint8_t* x8, uint8_t* gated8) {
  static const float hsc = 1.f;
  const Packed8 w = packed8(pre, C, I, true);
  const float* gamma = W(pre + ".inputLayerNormScale");
  const float* beta = W(pre + ".inputLayerNormOffset");
  const unsigned nb = (unsigned)((rows + 7) / 8);
  if (C == 192)      lnFloatE4K<192><<<nb, 256, 0, STREAM>>>(x, gamma, beta, x8, (long long)rows);
  else if (C == 384) lnFloatE4K<384><<<nb, 256, 0, STREAM>>>(x, gamma, beta, x8, (long long)rows);
  else               lnFloatE4K<256><<<nb, 256, 0, STREAM>>>(x, gamma, beta, x8, (long long)rows);
  Params8 p{};
  p.tm_x = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, x8, {(uint64_t)C, rows, 1}, {(uint64_t)C, rows * C},
                      {F8_KC, BM, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w.w1, {(uint64_t)C, (uint64_t)2 * I, 1},
                      {(uint64_t)C, (uint64_t)2 * I * C}, {F8_KC, BN, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_o = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, gated8, {(uint64_t)I, rows, 1}, {(uint64_t)I, rows * I},
                      {HN, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.inv1 = 1.f / (F8_XSC * w.s1); p.hsc = hsc;
  p.rows = (long long)rows; p.I = I; p.kc = (C + F8_KC - 1) / F8_KC;
  p.tiles_n = 2 * I / BN; p.tiles_m = (int)((rows + BM - 1) / BM);
  p.num_tiles = p.tiles_m * p.tiles_n;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  launchFp8Up<true>(p, C, rows, sms);
  fp8GemmTN(C, (int)rows, I, 1.f / (hsc * w.s2), w.w2, I, 0, gated8, I, 0, dst, C, 0, 1, CUDA_R_32F, 1.f);
}
#endif

// ============================================================================================================================
// Round-2 Pure 16-bit Hopper FP16-accum 2-WG Cooperative-M (BM=128, shared B/W, nTile-inner L2 order, pre-wait LDG.128)
// wide-pair transition (2x FP16 Tensor Core peak, 0 8-bit operands). AF3_GLU16_HACC=0/1 (def 1), AF3_GLU16_DOWN=0/1 (def 1).
// ============================================================================================================================
struct Params16H {
  CUtensorMap tm_x;
  CUtensorMap tm_w;
  CUtensorMap tm_o;
  __nv_bfloat16* dst;
  float hsc;
  long long rows;
  int C, I, kc, tiles_n, tiles_m, num_tiles;
};

#if LF_GLU90
G90_DEVI uint32_t pack_h2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
G90_DEVI uint32_t siluMulH2(uint32_t a, uint32_t b) {
  uint32_t h, t, r;
  asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h) : "r"(a), "r"(0x38003800u));
  asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(h));
  asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(t) : "r"(t), "r"(0x38003800u));
  asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(t));
  asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(r), "r"(b));
  return r;
}
G90_DEVI uint4 transpose4x4_g(uint4 v, int q) {
  const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (q & 1) ? v.x : v.y, 1);
  const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (q & 1) ? v.z : v.w, 1);
  const uint32_t p0 = (q & 1) ? s01 : v.x, p1 = (q & 1) ? v.y : s01;
  const uint32_t q0 = (q & 1) ? s23 : v.z, q1 = (q & 1) ? v.w : s23;
  const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (q & 2) ? p0 : q0, 2);
  const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (q & 2) ? p1 : q1, 2);
  return (q & 2) ? make_uint4(u0, u1, q0, q1) : make_uint4(p0, p1, u0, u1);
}
G90_DEVI uint32_t addH2ToBf16(uint32_t px, uint32_t ax, float sc) {
  const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&ax));
  return pack_bf16(fmaf(a.x, sc, bflo(px)), fmaf(a.y, sc, bfhi(px)));
}
template <int OA, int OB, int SD>
G90_DEVI void mma160s16h(uint32_t (&d)[40], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %40, %44;\nadd.u32 lb, %42, %45;\n"
      "mov.b64 da, {la, %41};\nmov.b64 db, {lb, %43};\n"
      "wgmma.mma_async.sync.aligned.m64n160k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39}, da, db, 0, 1, 1, 0, 0;\n}\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),"=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),"=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23]),"=r"(d[24]),"=r"(d[25]),"=r"(d[26]),"=r"(d[27]),"=r"(d[28]),"=r"(d[29]),"=r"(d[30]),"=r"(d[31]),"=r"(d[32]),"=r"(d[33]),"=r"(d[34]),"=r"(d[35]),"=r"(d[36]),"=r"(d[37]),"=r"(d[38]),"=r"(d[39])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %40, %44;\nadd.u32 lb, %42, %45;\n"
      "mov.b64 da, {la, %41};\nmov.b64 db, {lb, %43};\n"
      "wgmma.mma_async.sync.aligned.m64n160k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39}, da, db, 1, 1, 1, 0, 0;\n}\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),"+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),"+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),"+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]),"+r"(d[32]),"+r"(d[33]),"+r"(d[34]),"+r"(d[35]),"+r"(d[36]),"+r"(d[37]),"+r"(d[38]),"+r"(d[39])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
  }
}
template <int OA, int OB, int SD>
G90_DEVI void mma192s16h(uint32_t (&d)[48], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %48, %52;\nadd.u32 lb, %50, %53;\n"
      "mov.b64 da, {la, %49};\nmov.b64 db, {lb, %51};\n"
      "wgmma.mma_async.sync.aligned.m64n192k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, da, db, 0, 1, 1, 0, 0;\n}\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),"=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),"=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23]),"=r"(d[24]),"=r"(d[25]),"=r"(d[26]),"=r"(d[27]),"=r"(d[28]),"=r"(d[29]),"=r"(d[30]),"=r"(d[31]),"=r"(d[32]),"=r"(d[33]),"=r"(d[34]),"=r"(d[35]),"=r"(d[36]),"=r"(d[37]),"=r"(d[38]),"=r"(d[39]),"=r"(d[40]),"=r"(d[41]),"=r"(d[42]),"=r"(d[43]),"=r"(d[44]),"=r"(d[45]),"=r"(d[46]),"=r"(d[47])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %48, %52;\nadd.u32 lb, %50, %53;\n"
      "mov.b64 da, {la, %49};\nmov.b64 db, {lb, %51};\n"
      "wgmma.mma_async.sync.aligned.m64n192k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, da, db, 1, 1, 1, 0, 0;\n}\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),"+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),"+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),"+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]),"+r"(d[32]),"+r"(d[33]),"+r"(d[34]),"+r"(d[35]),"+r"(d[36]),"+r"(d[37]),"+r"(d[38]),"+r"(d[39]),"+r"(d[40]),"+r"(d[41]),"+r"(d[42]),"+r"(d[43]),"+r"(d[44]),"+r"(d[45]),"+r"(d[46]),"+r"(d[47])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
  }
}
template <int OA, int OB, int SD>
G90_DEVI void mma224s16h(uint32_t (&d)[56], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %56, %60;\nadd.u32 lb, %58, %61;\n"
      "mov.b64 da, {la, %57};\nmov.b64 db, {lb, %59};\n"
      "wgmma.mma_async.sync.aligned.m64n224k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55}, da, db, 0, 1, 1, 0, 0;\n}\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),"=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),"=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23]),"=r"(d[24]),"=r"(d[25]),"=r"(d[26]),"=r"(d[27]),"=r"(d[28]),"=r"(d[29]),"=r"(d[30]),"=r"(d[31]),"=r"(d[32]),"=r"(d[33]),"=r"(d[34]),"=r"(d[35]),"=r"(d[36]),"=r"(d[37]),"=r"(d[38]),"=r"(d[39]),"=r"(d[40]),"=r"(d[41]),"=r"(d[42]),"=r"(d[43]),"=r"(d[44]),"=r"(d[45]),"=r"(d[46]),"=r"(d[47]),"=r"(d[48]),"=r"(d[49]),"=r"(d[50]),"=r"(d[51]),"=r"(d[52]),"=r"(d[53]),"=r"(d[54]),"=r"(d[55])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %56, %60;\nadd.u32 lb, %58, %61;\n"
      "mov.b64 da, {la, %57};\nmov.b64 db, {lb, %59};\n"
      "wgmma.mma_async.sync.aligned.m64n224k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55}, da, db, 1, 1, 1, 0, 0;\n}\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),"+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),"+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),"+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]),"+r"(d[32]),"+r"(d[33]),"+r"(d[34]),"+r"(d[35]),"+r"(d[36]),"+r"(d[37]),"+r"(d[38]),"+r"(d[39]),"+r"(d[40]),"+r"(d[41]),"+r"(d[42]),"+r"(d[43]),"+r"(d[44]),"+r"(d[45]),"+r"(d[46]),"+r"(d[47]),"+r"(d[48]),"+r"(d[49]),"+r"(d[50]),"+r"(d[51]),"+r"(d[52]),"+r"(d[53]),"+r"(d[54]),"+r"(d[55])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
  }
}
template <int OA, int OB, int SD>
G90_DEVI void mma256s16h(uint32_t (&d)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
      "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, da, db, 0, 1, 1, 0, 0;\n}\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),"=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),"=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23]),"=r"(d[24]),"=r"(d[25]),"=r"(d[26]),"=r"(d[27]),"=r"(d[28]),"=r"(d[29]),"=r"(d[30]),"=r"(d[31]),"=r"(d[32]),"=r"(d[33]),"=r"(d[34]),"=r"(d[35]),"=r"(d[36]),"=r"(d[37]),"=r"(d[38]),"=r"(d[39]),"=r"(d[40]),"=r"(d[41]),"=r"(d[42]),"=r"(d[43]),"=r"(d[44]),"=r"(d[45]),"=r"(d[46]),"=r"(d[47]),"=r"(d[48]),"=r"(d[49]),"=r"(d[50]),"=r"(d[51]),"=r"(d[52]),"=r"(d[53]),"=r"(d[54]),"=r"(d[55]),"=r"(d[56]),"=r"(d[57]),"=r"(d[58]),"=r"(d[59]),"=r"(d[60]),"=r"(d[61]),"=r"(d[62]),"=r"(d[63])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
      "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, da, db, 1, 1, 1, 0, 0;\n}\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),"+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),"+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),"+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]),"+r"(d[32]),"+r"(d[33]),"+r"(d[34]),"+r"(d[35]),"+r"(d[36]),"+r"(d[37]),"+r"(d[38]),"+r"(d[39]),"+r"(d[40]),"+r"(d[41]),"+r"(d[42]),"+r"(d[43]),"+r"(d[44]),"+r"(d[45]),"+r"(d[46]),"+r"(d[47]),"+r"(d[48]),"+r"(d[49]),"+r"(d[50]),"+r"(d[51]),"+r"(d[52]),"+r"(d[53]),"+r"(d[54]),"+r"(d[55]),"+r"(d[56]),"+r"(d[57]),"+r"(d[58]),"+r"(d[59]),"+r"(d[60]),"+r"(d[61]),"+r"(d[62]),"+r"(d[63])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
  }
}
template <int BN_D, int FIRST>
G90_DEVI void chunkS16h(uint32_t (&acc)[BN_D / 4], uint64_t da, uint64_t db) {
  const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32);
  const uint32_t blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  if constexpr (BN_D == 160) {
    mma160s16h<0,  0,  FIRST ? 0 : 1>(acc, alo, ahi, blo, bhi);
    mma160s16h<32, 32, 1>(acc, alo, ahi, blo, bhi);
    mma160s16h<64, 64, 1>(acc, alo, ahi, blo, bhi);
    mma160s16h<96, 96, 1>(acc, alo, ahi, blo, bhi);
  } else if constexpr (BN_D == 192) {
    mma192s16h<0,  0,  FIRST ? 0 : 1>(acc, alo, ahi, blo, bhi);
    mma192s16h<32, 32, 1>(acc, alo, ahi, blo, bhi);
    mma192s16h<64, 64, 1>(acc, alo, ahi, blo, bhi);
    mma192s16h<96, 96, 1>(acc, alo, ahi, blo, bhi);
  } else if constexpr (BN_D == 224) {
    mma224s16h<0,  0,  FIRST ? 0 : 1>(acc, alo, ahi, blo, bhi);
    mma224s16h<32, 32, 1>(acc, alo, ahi, blo, bhi);
    mma224s16h<64, 64, 1>(acc, alo, ahi, blo, bhi);
    mma224s16h<96, 96, 1>(acc, alo, ahi, blo, bhi);
  } else {
    mma256s16h<0,  0,  FIRST ? 0 : 1>(acc, alo, ahi, blo, bhi);
    mma256s16h<32, 32, 1>(acc, alo, ahi, blo, bhi);
    mma256s16h<64, 64, 1>(acc, alo, ahi, blo, bhi);
    mma256s16h<96, 96, 1>(acc, alo, ahi, blo, bhi);
  }
}
#endif

#if !defined(LF_GLU90_TU)
template <int C>
__global__ void lnPairF16K(const __nv_bfloat16* __restrict__ x, const float* __restrict__ gamma, const float* __restrict__ beta,
                           half* __restrict__ out, long long rows) {
#if LF_GLU90
  constexpr int EPL = C / 32;
  const long long row = (long long)blockIdx.x * 8 + (threadIdx.x >> 5);
  const int l = threadIdx.x & 31;
  if (row >= rows) return;
  float v[EPL];
  float s = 0.f, ss = 0.f;
  const __nv_bfloat16* rp = x + row * C;
  if constexpr (C == 512) {
    const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(rp + (l << 3)));
    const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(rp + 256 + (l << 3)));
    v[0] = bflo(x0.x); v[1] = bfhi(x0.x); v[2] = bflo(x0.y); v[3] = bfhi(x0.y);
    v[4] = bflo(x0.z); v[5] = bfhi(x0.z); v[6] = bflo(x0.w); v[7] = bfhi(x0.w);
    v[8] = bflo(x1.x); v[9] = bfhi(x1.x); v[10] = bflo(x1.y); v[11] = bfhi(x1.y);
    v[12] = bflo(x1.z); v[13] = bfhi(x1.z); v[14] = bflo(x1.w); v[15] = bfhi(x1.w);
  } else if constexpr (C == 384) {
    const uint2 x0 = __ldg(reinterpret_cast<const uint2*>(rp + (l << 2)));
    const uint2 x1 = __ldg(reinterpret_cast<const uint2*>(rp + 128 + (l << 2)));
    const uint2 x2 = __ldg(reinterpret_cast<const uint2*>(rp + 256 + (l << 2)));
    v[0] = bflo(x0.x); v[1] = bfhi(x0.x); v[2] = bflo(x0.y); v[3] = bfhi(x0.y);
    v[4] = bflo(x1.x); v[5] = bfhi(x1.x); v[6] = bflo(x1.y); v[7] = bfhi(x1.y);
    v[8] = bflo(x2.x); v[9] = bfhi(x2.x); v[10] = bflo(x2.y); v[11] = bfhi(x2.y);
  } else if constexpr (C == 320 || C == 448) {
    constexpr int NSL64 = C / 64;
#pragma unroll
    for (int sl = 0; sl < NSL64; ++sl) {
      const uint32_t u = __ldg(reinterpret_cast<const uint32_t*>(rp + sl * 64 + (l << 1)));
      v[2 * sl] = bflo(u); v[2 * sl + 1] = bfhi(u);
    }
  } else {
    const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(rp + (l << 3)));
    v[0] = bflo(x0.x); v[1] = bfhi(x0.x); v[2] = bflo(x0.y); v[3] = bfhi(x0.y);
    v[4] = bflo(x0.z); v[5] = bfhi(x0.z); v[6] = bflo(x0.w); v[7] = bfhi(x0.w);
  }
#pragma unroll
  for (int e = 0; e < EPL; ++e) { s += v[e]; }
#pragma unroll
  for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(0xffffffffu, s, o); }
  const float mean = s * (1.f / C);
#pragma unroll
  for (int e = 0; e < EPL; ++e) { const float d = v[e] - mean; ss = fmaf(d, d, ss); }
#pragma unroll
  for (int o = 16; o; o >>= 1) { ss += __shfl_xor_sync(0xffffffffu, ss, o); }
  const float r = rsqrtf(ss * (1.f / C) + 1e-5f);
  const float nmr = -mean * r;
  half* op = out + row * C;
  if constexpr (C == 512) {
    const int c0 = l << 3, c1 = 256 + c0;
    uint32_t w[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int ch = (i < 2) ? (c0 + i * 4) : (c1 + (i - 2) * 4);
      const float4 g4 = __ldg(reinterpret_cast<const float4*>(gamma + ch));
      const float4 b4 = __ldg(reinterpret_cast<const float4*>(beta + ch));
      const float* vp = v + i * 4;
      w[2 * i + 0] = pack_h2(fmaf(fmaf(vp[0], r, nmr), g4.x, b4.x), fmaf(fmaf(vp[1], r, nmr), g4.y, b4.y));
      w[2 * i + 1] = pack_h2(fmaf(fmaf(vp[2], r, nmr), g4.z, b4.z), fmaf(fmaf(vp[3], r, nmr), g4.w, b4.w));
    }
    *reinterpret_cast<uint4*>(op + c0) = make_uint4(w[0], w[1], w[2], w[3]);
    *reinterpret_cast<uint4*>(op + c1) = make_uint4(w[4], w[5], w[6], w[7]);
  } else if constexpr (C == 384) {
#pragma unroll
    for (int sl = 0; sl < 3; ++sl) {
      const int ch = sl * 128 + (l << 2);
      const float4 g4 = __ldg(reinterpret_cast<const float4*>(gamma + ch));
      const float4 b4 = __ldg(reinterpret_cast<const float4*>(beta + ch));
      const float* vp = v + sl * 4;
      const uint32_t w0 = pack_h2(fmaf(fmaf(vp[0], r, nmr), g4.x, b4.x), fmaf(fmaf(vp[1], r, nmr), g4.y, b4.y));
      const uint32_t w1 = pack_h2(fmaf(fmaf(vp[2], r, nmr), g4.z, b4.z), fmaf(fmaf(vp[3], r, nmr), g4.w, b4.w));
      *reinterpret_cast<uint2*>(op + ch) = make_uint2(w0, w1);
    }
  } else if constexpr (C == 320 || C == 448) {
    constexpr int NSL64 = C / 64;
#pragma unroll
    for (int sl = 0; sl < NSL64; ++sl) {
      const int ch = sl * 64 + (l << 1);
      const float2 g2 = __ldg(reinterpret_cast<const float2*>(gamma + ch));
      const float2 b2 = __ldg(reinterpret_cast<const float2*>(beta + ch));
      *reinterpret_cast<uint32_t*>(op + ch) = pack_h2(
          fmaf(fmaf(v[2 * sl], r, nmr), g2.x, b2.x),
          fmaf(fmaf(v[2 * sl + 1], r, nmr), g2.y, b2.y));
    }
  } else {
    const int c0 = l << 3;
    uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int ch = c0 + i * 4;
      const float4 g4 = __ldg(reinterpret_cast<const float4*>(gamma + ch));
      const float4 b4 = __ldg(reinterpret_cast<const float4*>(beta + ch));
      const float* vp = v + i * 4;
      w[2 * i + 0] = pack_h2(fmaf(fmaf(vp[0], r, nmr), g4.x, b4.x), fmaf(fmaf(vp[1], r, nmr), g4.y, b4.y));
      w[2 * i + 1] = pack_h2(fmaf(fmaf(vp[2], r, nmr), g4.z, b4.z), fmaf(fmaf(vp[3], r, nmr), g4.w, b4.w));
    }
    *reinterpret_cast<uint4*>(op + c0) = make_uint4(w[0], w[1], w[2], w[3]);
  }
#endif
}

__global__ void packW1f16K(const half* __restrict__ W1, half* __restrict__ out, int C, int I) {
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t tot = (size_t)2 * I * C;
  if (idx >= tot) return;
  const int n = (int)(idx / C), k = (int)(idx % C);
  const int tile = n / BN, q = n % BN;
  const int col = q < HN ? tile * HN + q : I + tile * HN + (q - HN);
  out[idx] = W1[(size_t)k * 2 * I + col];
}

__global__ void packW2f16K(const half* __restrict__ W2, half* __restrict__ out, int I, int C) {
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t tot = (size_t)I * C;
  if (idx >= tot) return;
  const int c = (int)(idx / I), k = (int)(idx % I);
  out[idx] = W2[(size_t)k * C + c];
}
#endif

#if !defined(LF_AF3_MAIN_TU)
template <bool OUT_BF16, bool CL2 = false>
__global__ void __launch_bounds__(NTHR, 1) glu90F16HaccCoopK(const __grid_constant__ Params16H p) {
#if LF_GLU90
  constexpr int BM_C = 128, STG_U = (BM_C + BN) * KC * 2, NST_U = 4;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + NST_U * STG_U + 2 * OUTB);
  uint64_t* empty = full + NST_U;
  const int wg = threadIdx.x / 128, t = threadIdx.x % 128;
  const uint32_t rank = CL2 ? (blockIdx.x & 1u) : 0u;
  const uint32_t peer = rank ^ 1u;
  const int clId = CL2 ? ((int)blockIdx.x >> 1) : (int)blockIdx.x;
  const int clStride = CL2 ? ((int)gridDim.x >> 1) : (int)gridDim.x;
  if (threadIdx.x == 0) {
    for (int i = 0; i < NST_U; ++i) { mbar_init(&full[i], 1); mbar_init(&empty[i], CL2 ? 4 : 2); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if constexpr (CL2) {
    asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  }
  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (t == 0) {
      uint32_t seq = 0;
      for (int tile = clId; tile < p.num_tiles; tile += clStride) {
        const int m0 = CL2 ? (((tile / p.tiles_n) * 2 + (int)rank) * BM_C) : ((tile / p.tiles_n) * BM_C);
        const int n0 = (tile % p.tiles_n) * BN;
        for (int k = 0; k < p.kc; ++k, ++seq) {
          const uint32_t s = seq % NST_U, ph = (seq / NST_U) & 1;
          if (seq >= (uint32_t)NST_U) mbar_wait(&empty[s], ph ^ 1);
          uint8_t* st = smem + s * STG_U;
          mbar_expect(&full[s], STG_U);
          tma3(st,        &p.tm_x, &full[s], k * KC, m0);
          tma3(st + 8192, &p.tm_x, &full[s], k * KC, m0 + 64);
          if constexpr (CL2) {
            if (rank == 0u) tma3Mcast(st + 16384, &p.tm_w, &full[s], k * KC, n0, 3u);
          } else {
            tma3(st + 16384, &p.tm_w, &full[s], k * KC, n0);
          }
        }
      }
    }
    if constexpr (CL2) {
      asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 168;\n");
  const int cw = wg - 1, w = t / 32, l = t % 32;
  uint16_t* outs = reinterpret_cast<uint16_t*>(smem + NST_U * STG_U + cw * OUTB);
  const uint32_t hscH2 = pack_h2(p.hsc, p.hsc);
  uint32_t tl = 0;
  for (int tile = clId; tile < p.num_tiles; tile += clStride, ++tl) {
    const int myM0 = (CL2 ? (((tile / p.tiles_n) * 2 + (int)rank) * BM_C) : ((tile / p.tiles_n) * BM_C)) + cw * 64;
    const int n0 = (tile % p.tiles_n) * BN;
    uint32_t acc[64];
    const uint32_t seq0 = tl * (uint32_t)p.kc, s0 = seq0 % NST_U;
    mbar_wait(&full[s0], (seq0 / NST_U) & 1);
    const uint32_t st0 = su32(smem + s0 * STG_U);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    chunkS16h<256, 1>(acc, desc128(st0 + (uint32_t)(cw * 8192)), desc128(st0 + 16384u));
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    int prev = (int)s0;
    for (int k = 1; k < p.kc; ++k) {
      const uint32_t seq = seq0 + (uint32_t)k, s = seq % NST_U;
      mbar_wait(&full[s], (seq / NST_U) & 1);
      const uint32_t st = su32(smem + s * STG_U);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      chunkS16h<256, 0>(acc, desc128(st + (uint32_t)(cw * 8192)), desc128(st + 16384u));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      if (t == 0) {
        mbar_arrive(&empty[prev]);
        if constexpr (CL2) mbar_arrive_remote(&empty[prev], peer);
      }
      prev = (int)s;
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    if (t == 0) {
      mbar_arrive(&empty[prev]);
      if constexpr (CL2) mbar_arrive_remote(&empty[prev], peer);
    }
#pragma unroll
    for (int i = 0; i < 64; ++i) { asm volatile("" : "+r"(acc[i]) :: "memory"); }
    const int rl = w * 16 + l / 4, q = l & 3;
    if (t == 0) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
    asm volatile("bar.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
    const uint32_t sw0 = (uint32_t)(rl & 7) << 3;
    const uint32_t sw1 = (uint32_t)((rl + 8) & 7) << 3;
#pragma unroll
    for (int j = 0; j < HN / 8; ++j) {
      const int c = 8 * j + 2 * q;
      const uint32_t r0 = siluMulH2(acc[2 * j + 0], acc[2 * (j + HN / 8) + 0]);
      const uint32_t r1 = siluMulH2(acc[2 * j + 1], acc[2 * (j + HN / 8) + 1]);
      uint16_t* half_ = outs + (c / 64) * 64 * 64;
      if constexpr (OUT_BF16) {
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&r0));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&r1));
        *reinterpret_cast<uint32_t*>(half_ + rl * 64 + ((uint32_t)(c & 63) ^ sw0)) = pack_bf16(f0.x, f0.y);
        *reinterpret_cast<uint32_t*>(half_ + (rl + 8) * 64 + ((uint32_t)(c & 63) ^ sw1)) = pack_bf16(f1.x, f1.y);
      } else {
        uint32_t s0, s1;
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(s0) : "r"(r0), "r"(hscH2));
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(s1) : "r"(r1), "r"(hscH2));
        *reinterpret_cast<uint32_t*>(half_ + rl * 64 + ((uint32_t)(c & 63) ^ sw0)) = s0;
        *reinterpret_cast<uint32_t*>(half_ + (rl + 8) * 64 + ((uint32_t)(c & 63) ^ sw1)) = s1;
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("bar.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
    if (t == 0) {
      const int hcol = (n0 / BN) * HN;
      tma_store3(&p.tm_o, outs, hcol, myM0);
      tma_store3(&p.tm_o, outs + 64 * 64, hcol + 64, myM0);
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
  }
  if (t == 0) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
  if constexpr (CL2) {
    asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  }
#endif
}

template <int C>
__global__ void __launch_bounds__(NTHR, 1) glu90DownF16HaccCoopK(const __grid_constant__ Params16H p) {
#if LF_GLU90
  constexpr int BM_C = 128;
  constexpr int BN_D = (C == 256) ? 256 : (C / 2);
  constexpr int NST_D = (BN_D == 160) ? 6 : (BN_D <= 224 ? 5 : 4);
  constexpr int STG_D = (BM_C + BN_D) * KC * 2;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + NST_D * STG_D);
  uint64_t* empty = full + NST_D;
  const int wg = threadIdx.x / 128, t = threadIdx.x % 128;
  if (threadIdx.x == 0) {
    for (int i = 0; i < NST_D; ++i) { mbar_init(&full[i], 1); mbar_init(&empty[i], 2); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (t == 0) {
      uint32_t seq = 0;
      for (int tile = blockIdx.x; tile < p.num_tiles; tile += gridDim.x) {
        const int m0 = (tile / p.tiles_n) * BM_C;
        const int n0 = (tile % p.tiles_n) * BN_D;
        for (int k = 0; k < p.kc; ++k, ++seq) {
          const uint32_t s = seq % NST_D, ph = (seq / NST_D) & 1;
          if (seq >= (uint32_t)NST_D) mbar_wait(&empty[s], ph ^ 1);
          uint8_t* st = smem + s * STG_D;
          mbar_expect(&full[s], STG_D);
          tma3(st,         &p.tm_x, &full[s], k * KC, m0);
          tma3(st + 8192,  &p.tm_x, &full[s], k * KC, m0 + 64);
          tma3(st + 16384, &p.tm_w, &full[s], k * KC, n0);
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 168;\n");
  const int cw = wg - 1, w = t / 32, l = t % 32, q = l & 3;
  const int rl = w * 16 + (l >> 2);
  const float invHsc = p.hsc;
  constexpr int NG = BN_D / 32;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  uint32_t tl = 0;
  for (int tile = blockIdx.x; tile < p.num_tiles; tile += gridDim.x, ++tl) {
    const int myM0 = (tile / p.tiles_n) * BM_C + cw * 64;
    const int n0 = (tile % p.tiles_n) * BN_D;
    uint32_t acc[BN_D / 4];
    const uint32_t seq0 = tl * (uint32_t)p.kc, s0 = seq0 % NST_D;
    mbar_wait(&full[s0], (seq0 / NST_D) & 1);
    const uint32_t st0 = su32(smem + s0 * STG_D);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    chunkS16h<BN_D, 1>(acc, desc128(st0 + (uint32_t)(cw * 8192)), desc128(st0 + 16384u));
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    int prev = (int)s0;
    for (int k = 1; k < p.kc; ++k) {
      const uint32_t seq = seq0 + (uint32_t)k, s = seq % NST_D;
      mbar_wait(&full[s], (seq / NST_D) & 1);
      const uint32_t st = su32(smem + s * STG_D);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      chunkS16h<BN_D, 0>(acc, desc128(st + (uint32_t)(cw * 8192)), desc128(st + 16384u));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      if (t == 0) mbar_arrive(&empty[prev]);
      prev = (int)s;
    }
    const long long r0 = (long long)myM0 + rl, r1 = r0 + 8;
    const bool v0 = (r0 < p.rows), v1 = (r1 < p.rows);
    __nv_bfloat16* p_r0 = v0 ? (p.dst + r0 * C + n0 + q * 8) : nullptr;
    __nv_bfloat16* p_r1 = v1 ? (p.dst + r1 * C + n0 + q * 8) : nullptr;
    uint4 d0[NG], d1[NG];
#pragma unroll
    for (int gg = 0; gg < NG; ++gg) {
      const size_t off = (size_t)gg * 32;
      d0[gg] = v0 ? *reinterpret_cast<const uint4*>(p_r0 + off) : z4;
      d1[gg] = v1 ? *reinterpret_cast<const uint4*>(p_r1 + off) : z4;
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    if (t == 0) mbar_arrive(&empty[prev]);
#pragma unroll
    for (int i = 0; i < BN_D / 4; ++i) { asm volatile("" : "+r"(acc[i]) :: "memory"); }
#pragma unroll
    for (int gg = 0; gg < NG; ++gg) {
      const int b = gg * 8;
      const size_t off = (size_t)gg * 32;
      const uint4 pg0 = transpose4x4_g(d0[gg], q);
      uint4 o0;
      o0.x = addH2ToBf16(pg0.x, acc[b + 0], invHsc);
      o0.y = addH2ToBf16(pg0.y, acc[b + 2], invHsc);
      o0.z = addH2ToBf16(pg0.z, acc[b + 4], invHsc);
      o0.w = addH2ToBf16(pg0.w, acc[b + 6], invHsc);
      const uint4 out0 = transpose4x4_g(o0, q);
      if (v0) { *reinterpret_cast<uint4*>(p_r0 + off) = out0; }
    }
#pragma unroll
    for (int gg = 0; gg < NG; ++gg) {
      const int b = gg * 8;
      const size_t off = (size_t)gg * 32;
      const uint4 pg1 = transpose4x4_g(d1[gg], q);
      uint4 o1;
      o1.x = addH2ToBf16(pg1.x, acc[b + 1], invHsc);
      o1.y = addH2ToBf16(pg1.y, acc[b + 3], invHsc);
      o1.z = addH2ToBf16(pg1.z, acc[b + 5], invHsc);
      o1.w = addH2ToBf16(pg1.w, acc[b + 7], invHsc);
      const uint4 out1 = transpose4x4_g(o1, q);
      if (v1) { *reinterpret_cast<uint4*>(p_r1 + off) = out1; }
    }
  }
#endif
}
#endif

#if !defined(LF_GLU90_TU)
inline bool use16Hacc(int C, int I, size_t rows) {
  static const bool on = hopperKernels() && haccAllowed();
  return on && (C == 256 || C == 320 || C == 384 || C == 448 || C == 512) && I % HN == 0 && rows >= 16384;
}

struct Packed16H { half* w1; half* w2; };
inline Packed16H packed16H(const std::string& pre, int C, int I, bool needW2) {
  static LF_TLS std::map<std::string, Packed16H> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : cache) {
        if (kv.second.w1) CK(cudaFreeAsync(kv.second.w1, STREAM));
        if (kv.second.w2) CK(cudaFreeAsync(kv.second.w2, STREAM));
      }
      cache.clear();
    });
    hooked = true;
  }
  auto& p = cache[pre];
  if (!p.w1) {
    const half* W1 = Wh(pre + ".transition1");
    const size_t e1 = (size_t)2 * I * C;
    p.w1 = poolAllocT<half>(e1);
    packW1f16K<<<(unsigned)((e1 + 255) / 256), 256, 0, STREAM>>>(W1, p.w1, C, I);
    pdlMarkPack();
  }
  if (needW2 && !p.w2) {
    const half* W2 = Wh(pre + ".transition2");
    const size_t e2 = (size_t)I * C;
    p.w2 = poolAllocT<half>(e2);
    packW2f16K<<<(unsigned)((e2 + 255) / 256), 256, 0, STREAM>>>(W2, p.w2, I, C);
    pdlMarkPack();
  }
  return p;
}
#endif

#if !defined(LF_AF3_MAIN_TU)
template <int C>
inline void launchDown16H(const half* gated16, const half* w2, __nv_bfloat16* dst, size_t rows, int I, float invHsc, int sms) {
  constexpr int BM_C = 128;
  constexpr int BN_D = (C == 256) ? 256 : (C / 2);
  constexpr int NST_D = (BN_D == 160) ? 6 : (BN_D <= 224 ? 5 : 4);
  constexpr int SMEM_D = NST_D * (BM_C + BN_D) * KC * 2 + 256;
  static_assert(SMEM_D <= 232448, "glu90DownF16HaccCoopK smem");
  Params16H pd{};
  pd.tm_x = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gated16, {(uint64_t)I, rows, 1}, {(uint64_t)I * 2, rows * I * 2},
                       {KC, BM, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  pd.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, w2, {(uint64_t)I, (uint64_t)C, 1}, {(uint64_t)I * 2, (uint64_t)C * I * 2},
                       {KC, BN_D, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  pd.dst = dst; pd.hsc = invHsc; pd.rows = (long long)rows; pd.C = C; pd.I = I;
  pd.kc = I / KC; pd.tiles_n = C / BN_D; pd.tiles_m = (int)((rows + BM_C - 1) / BM_C);
  pd.num_tiles = pd.tiles_m * pd.tiles_n;
  static LF_TLS bool attrD = false;
  if (!attrD) { smemAttrNamed((glu90DownF16HaccCoopK<C>), (size_t)SMEM_D, "glu90::glu90DownF16HaccCoopK"); attrD = true; }
  glu90DownF16HaccCoopK<C><<<(unsigned)std::min(pd.num_tiles, sms), NTHR, SMEM_D, STREAM>>>(pd);
}
#else
void tu_launchF16HaccUp(bool outBf16, Params16H& p, int sms, cudaStream_t stream);
void tu_launchDown16H(int C, const half* gated16, const half* w2, __nv_bfloat16* dst, size_t rows, int I, float invHsc, int sms, cudaStream_t stream);
template <int C>
inline void launchDown16H(const half* gated16, const half* w2, __nv_bfloat16* dst, size_t rows, int I, float invHsc, int sms) {
  tu_launchDown16H(C, gated16, w2, dst, rows, I, invHsc, sms, STREAM);
}
#endif

#if !defined(LF_GLU90_TU)
inline void up16HaccBf16(const __nv_bfloat16* x, size_t rows, int C, int I, const std::string& pre,
                         half* x16, __nv_bfloat16* gated) {
  constexpr int BM_C = 128, SMEM_U = 4 * (BM_C + BN) * KC * 2 + 2 * OUTB + 256;
  static_assert(SMEM_U <= 232448, "glu90F16HaccCoopK smem");
  const Packed16H w = packed16H(pre, C, I, false);
  const float* gamma = W(pre + ".inputLayerNormScale");
  const float* beta = W(pre + ".inputLayerNormOffset");
  const unsigned nb = (unsigned)((rows + 7) / 8);
  if (C == 512)      lnPairF16K<512><<<nb, 256, 0, STREAM>>>(x, gamma, beta, x16, (long long)rows);
  else if (C == 448) lnPairF16K<448><<<nb, 256, 0, STREAM>>>(x, gamma, beta, x16, (long long)rows);
  else if (C == 384) lnPairF16K<384><<<nb, 256, 0, STREAM>>>(x, gamma, beta, x16, (long long)rows);
  else if (C == 320) lnPairF16K<320><<<nb, 256, 0, STREAM>>>(x, gamma, beta, x16, (long long)rows);
  else               lnPairF16K<256><<<nb, 256, 0, STREAM>>>(x, gamma, beta, x16, (long long)rows);
  Params16H p{};
  p.tm_x = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x16, {(uint64_t)C, rows, 1}, {(uint64_t)C * 2, rows * C * 2},
                      {KC, BM, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, w.w1, {(uint64_t)C, (uint64_t)2 * I, 1},
                      {(uint64_t)C * 2, (uint64_t)2 * I * C * 2}, {KC, BN, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_o = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, gated, {(uint64_t)I, rows, 1}, {(uint64_t)I * 2, rows * I * 2},
                      {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.hsc = 1.f; p.rows = (long long)rows; p.C = C; p.I = I; p.kc = C / KC;
  p.tiles_n = 2 * I / BN; p.tiles_m = (int)((rows + BM_C - 1) / BM_C);
  p.num_tiles = p.tiles_m * p.tiles_n;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
#if defined(LF_AF3_MAIN_TU)
  tu_launchF16HaccUp(true, p, sms, STREAM);
#else
  static const bool useCl2 = true;
  if (useCl2) {
    static LF_TLS int cl2Ok = -1;
    if (cl2Ok < 0) {
      int dev = 0, clSup = 0; CK(cudaGetDevice(&dev));
      CK(cudaDeviceGetAttribute(&clSup, cudaDevAttrClusterLaunch, dev));
      cl2Ok = 0;
      if (clSup) { smemAttrNamed((glu90F16HaccCoopK<true, true>), (size_t)SMEM_U, "glu90::glu90F16HaccCoopK<bf16,CL2>"); cl2Ok = 1; }
    }
    if (cl2Ok == 1) {
      p.num_tiles = ((p.tiles_m + 1) / 2) * p.tiles_n;
      const unsigned grid = (unsigned)std::min(p.num_tiles * 2, sms & ~1);
      cudaLaunchConfig_t cfg{};
      cfg.gridDim = dim3(grid); cfg.blockDim = dim3(NTHR);
      cfg.dynamicSmemBytes = SMEM_U; cfg.stream = STREAM;
      cudaLaunchAttribute attr[1]{};
      attr[0].id = cudaLaunchAttributeClusterDimension;
      attr[0].val.clusterDim.x = 2; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
      cfg.attrs = attr; cfg.numAttrs = 1;
      CK(cudaLaunchKernelEx(&cfg, (glu90F16HaccCoopK<true, true>), p));
      return;
    }
  }
  static LF_TLS bool attrB = false;
  if (!attrB) { smemAttrNamed((glu90F16HaccCoopK<true, false>), (size_t)SMEM_U, "glu90::glu90F16HaccCoopK<bf16>"); attrB = true; }
  glu90F16HaccCoopK<true, false><<<(unsigned)std::min(p.num_tiles, sms), NTHR, SMEM_U, STREAM>>>(p);
#endif
}

inline void upDown16Hacc(const __nv_bfloat16* x, __nv_bfloat16* dst, size_t rows, int C, int I, const std::string& pre,
                         half* x16, half* gated16) {
  constexpr int BM_C = 128, SMEM_U = 4 * (BM_C + BN) * KC * 2 + 2 * OUTB + 256;
  static_assert(SMEM_U <= 232448, "glu90F16HaccCoopK smem");
  static const float hsc = 0.25f;
  const Packed16H w = packed16H(pre, C, I, true);
  const float* gamma = W(pre + ".inputLayerNormScale");
  const float* beta = W(pre + ".inputLayerNormOffset");
  const unsigned nb = (unsigned)((rows + 7) / 8);
  if (C == 512)      lnPairF16K<512><<<nb, 256, 0, STREAM>>>(x, gamma, beta, x16, (long long)rows);
  else if (C == 448) lnPairF16K<448><<<nb, 256, 0, STREAM>>>(x, gamma, beta, x16, (long long)rows);
  else if (C == 384) lnPairF16K<384><<<nb, 256, 0, STREAM>>>(x, gamma, beta, x16, (long long)rows);
  else if (C == 320) lnPairF16K<320><<<nb, 256, 0, STREAM>>>(x, gamma, beta, x16, (long long)rows);
  else               lnPairF16K<256><<<nb, 256, 0, STREAM>>>(x, gamma, beta, x16, (long long)rows);
  Params16H p{};
  p.tm_x = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x16, {(uint64_t)C, rows, 1}, {(uint64_t)C * 2, rows * C * 2},
                      {KC, BM, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, w.w1, {(uint64_t)C, (uint64_t)2 * I, 1},
                      {(uint64_t)C * 2, (uint64_t)2 * I * C * 2}, {KC, BN, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_o = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gated16, {(uint64_t)I, rows, 1}, {(uint64_t)I * 2, rows * I * 2},
                      {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.hsc = hsc; p.rows = (long long)rows; p.C = C; p.I = I; p.kc = C / KC;
  p.tiles_n = 2 * I / BN; p.tiles_m = (int)((rows + BM_C - 1) / BM_C);
  p.num_tiles = p.tiles_m * p.tiles_n;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
#if defined(LF_AF3_MAIN_TU)
  tu_launchF16HaccUp(false, p, sms, STREAM);
#else
  static LF_TLS bool attrU = false;
  if (!attrU) { smemAttrNamed((glu90F16HaccCoopK<false>), (size_t)SMEM_U, "glu90::glu90F16HaccCoopK<f16>"); attrU = true; }
  glu90F16HaccCoopK<false><<<(unsigned)std::min(p.num_tiles, sms), NTHR, SMEM_U, STREAM>>>(p);
#endif
  const float invHsc = 1.f / hsc;
  if (C == 512)      launchDown16H<512>(gated16, w.w2, dst, rows, I, invHsc, sms);
  else if (C == 448) launchDown16H<448>(gated16, w.w2, dst, rows, I, invHsc, sms);
  else if (C == 384) launchDown16H<384>(gated16, w.w2, dst, rows, I, invHsc, sms);
  else if (C == 320) launchDown16H<320>(gated16, w.w2, dst, rows, I, invHsc, sms);
  else               launchDown16H<256>(gated16, w.w2, dst, rows, I, invHsc, sms);
}

// Single-Pass Fused Wide-Pair 16-bit SwiGLU (separate TU: af3/src/glu90_wide.cu, ZERO FP8 ops).
template <int C>
inline void launchFusedWide16R3(const __nv_bfloat16* x, __nv_bfloat16* dst, size_t rows, int I, const std::string& pre) {
  static LF_TLS std::map<std::string, std::pair<half*, half*>> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : cache) {
        if (kv.second.first) CK(cudaFreeAsync(kv.second.first, STREAM));
        if (kv.second.second) CK(cudaFreeAsync(kv.second.second, STREAM));
      }
      cache.clear();
    });
    hooked = true;
  }
  auto& pw = cache[pre];
  if (!pw.first) {
    const half* W1 = Wh(pre + ".transition1");
    const half* W2 = Wh(pre + ".transition2");
    pw.first = poolAllocT<half>((size_t)2 * I * C);
    pw.second = poolAllocT<half>((size_t)I * C);
    launchPackFusedR3F16(W1, pw.first, W2, pw.second, C, I, STREAM);
  }
  constexpr int HW = C / 2;
  static const float hsc = 0.25f;
  CUtensorMap tm_w1 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, pw.first, {(uint64_t)C, (uint64_t)2 * I, 1},
                                 {(uint64_t)C * 2, (uint64_t)2 * I * C * 2}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  CUtensorMap tm_w2 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, pw.second, {(uint64_t)I, (uint64_t)C, 1},
                                 {(uint64_t)I * 2, (uint64_t)C * I * 2}, {64, (uint32_t)HW, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  launchFusedWide16R3TU(C, tm_w1, tm_w2, x, dst, W(pre + ".inputLayerNormScale"), W(pre + ".inputLayerNormOffset"),
                        hsc, 1.f / hsc, (long long)rows, I / 64, STREAM);
}

inline bool tryFusedWide16(const __nv_bfloat16* x, __nv_bfloat16* dst, size_t rows, int C, int I, const std::string& pre) {
  static const bool on = true;
  static const bool on448 = false;
  static const bool on256 = false;
  if (!on || (I % 64 != 0)) return false;
  if (C == 384) { launchFusedWide16R3<384>(x, dst, rows, I, pre); return true; }
  if (C == 320) { launchFusedWide16R3<320>(x, dst, rows, I, pre); return true; }
  if (C == 448 && on448) { launchFusedWide16R3<448>(x, dst, rows, I, pre); return true; }
  if (C == 256 && on256) { launchFusedWide16R3<256>(x, dst, rows, I, pre); return true; }
  return false;
}
#endif

}  // namespace glu90
