// msaatt8.cuh - fused MSA pair-weighted-averaging front-end and back-end for AF3 (Cm=64, heads=8, d=8, Wd=64, f16).
// 1) vgToHeadsK: fuses [v, gate] = ln @ [Wv, Wg] + msaVToHeadsV (eliminates intermediate v [S][n][64] read+write = 68.4 MB/call).
//    Tiles BT=4 adjacent tokens x R=64 MSA rows per CTA: loads Wv+Wg once (16 KB), double-buffers ln, and writes full 512B
//    contiguous head bursts to vh[h][j][s][0..7] and 128B aligned lines to gate[s][j][0..63] (zero-filling padded j in [n, ldw)).
// 2) fromHeadsOutK: fuses msaFromHeadsV (oh * sigmoid(gate)) + outputProjection (64 -> 64) + msa += (eliminates gated = 68.4 MB/call).
//    Loads Wout once (8 KB), double-buffers oh (512B contiguous bursts transposed in SMEM via cpAsync16) + gate (128B bursts),
//    applies sigmH in-place, runs mma16816, and updates f32 msa in 256B coalesced half-warp bursts.
#pragma once
namespace msa8 {

constexpr int R = 64, C = 64, LDA = C * 2 + 16, LDB = C * 2 + 16;
constexpr size_t SMEM_VG  = (size_t)2 * C * LDB + (size_t)2 * R * LDA + (size_t)R * LDA;   // 46,080 B <= 48 KB
constexpr size_t SMEM_OUT = (size_t)C * LDB + (size_t)2 * (2 * R * LDA);                   // 46,080 B <= 48 KB

// (LNIN, AF3_VGL: the LayerNorm in the kernel from the f32 MSA - layerNormK<float, half, 64>'s own arithmetic, one warp a
// row, lane holding channels lane and lane + 32 - so the halves in As are the ones its HBM round trip carried)
template <bool LNIN = false>
__global__ void __launch_bounds__(128, 4)
vgToHeadsK(const half* __restrict__ ln, const half* __restrict__ Wv, const half* __restrict__ Wg,
           half* __restrict__ vh, half* __restrict__ gate,
           int sc, int n, int ldw,
           const float* __restrict__ msaIn, const float* __restrict__ lnScale, const float* __restrict__ lnOffset) {
  constexpr int BT = 4;
  const int j0 = (int)blockIdx.x * BT, s0 = (int)blockIdx.y * R;
  const int nj = min(BT, ldw - j0);
  if (nj <= 0) return;
  const int nReal = max(0, min(BT, n - j0));
  const int tid = threadIdx.x;

  extern __shared__ __align__(16) unsigned char sm[];
  unsigned char* Bv   = sm;
  unsigned char* Bg   = Bv + (size_t)C * LDB;
  unsigned char* As   = Bg + (size_t)C * LDB;
  unsigned char* sOut = As + (size_t)2 * R * LDA;

  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  const int sa = warp * 16 + g, sb = sa + 8;

  if (nReal > 0) {
#pragma unroll
    for (int p = tid; p < C * (C / 8); p += 128) {
      const int k = p >> 3, q = p & 7;
      cpAsync16(Bv + k * LDB + q * 16, Wv + k * C + q * 8, true);
      cpAsync16(Bg + k * LDB + q * 16, Wg + k * C + q * 8, true);
    }
  }
  PDL_WAIT();

  // Zero-fill any padded token columns [n, ldw) directly in vh.
  for (int t = nReal; t < nj; ++t) {
    const int j = j0 + t;
    const uint4 z = make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int p = tid; p < 8 * R; p += 128) {
      const int h = p >> 6, r = p & 63;
      if (s0 + r < sc)
        *reinterpret_cast<uint4*>(vh + (((size_t)h * ldw + j) * sc + (s0 + r)) * 8) = z;
    }
  }
  if (nReal == 0) { PDL_TRIGGER(); return; }

  auto loadAs = [&](unsigned char* dst, int t) {
    const int j = j0 + t;
#pragma unroll
    for (int p = tid; p < R * (C / 8); p += 128) {
      const int lr = p >> 3, q = p & 7;
      const int s = s0 + lr;
      cpAsync16(dst + lr * LDA + q * 16, ln + ((size_t)(s < sc ? s : 0) * n + j) * C + q * 8, s < sc);
    }
  };
  float xn[16][2];
  float lsc0 = 0.f, lsc1 = 0.f, lof0 = 0.f, lof1 = 0.f;
  auto loadX = [&](int t) {
    const int j = j0 + t;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int s = s0 + warp * 16 + i;
      const float* x = msaIn + ((size_t)(s < sc ? s : 0) * n + j) * C;
      xn[i][0] = s < sc ? x[lane] : 0.f;
      xn[i][1] = s < sc ? x[lane + 32] : 0.f;
    }
  };
  auto lnStore = [&](unsigned char* dst) {
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      float xv[2] = { xn[i][0], xn[i][1] }, sm1 = 0, ss = 0;
#pragma unroll
      for (int k = 0; k < 2; ++k) { sm1 += xv[k]; ss += xv[k] * xv[k]; }
#pragma unroll
      for (int o = 16; o; o >>= 1) { sm1 += __shfl_xor_sync(~0u, sm1, o); ss += __shfl_xor_sync(~0u, ss, o); }
      float mean = sm1 / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
      xv[0] = (xv[0] - mean) * inv * lsc0 + lof0;
      xv[1] = (xv[1] - mean) * inv * lsc1 + lof1;
      unsigned char* row = dst + (warp * 16 + i) * LDA;
      *reinterpret_cast<half*>(row + lane * 2) = fromF<half>(xv[0]);
      *reinterpret_cast<half*>(row + (lane + 32) * 2) = fromF<half>(xv[1]);
    }
  };
  if constexpr (LNIN) {
    lsc0 = __ldg(lnScale + lane); lsc1 = __ldg(lnScale + lane + 32);
    lof0 = __ldg(lnOffset + lane); lof1 = __ldg(lnOffset + lane + 32);
    loadX(0);
    lnStore(As);
  } else {
    loadAs(As, 0);
  }
  cpCommit();

  for (int t = 0; t < nReal; ++t) {
    const int j = j0 + t;
    unsigned char* curAs = As + (size_t)(t & 1) * R * LDA;
    if constexpr (LNIN) {
      if (t + 1 < nReal) loadX(t + 1);     // (in flight under this token's products; stored after them)
      cpWait<0>();
    } else {
    if (t + 1 < nReal) {
      loadAs(As + (size_t)((t + 1) & 1) * R * LDA, t + 1);
      cpCommit();
      cpWait<1>();
    } else {
      cpWait<0>();
    }
    }
    __syncthreads();

    // 1) v = ln @ Wv -> vh[h][j][s0..s0+63][0..7]
    float acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) { acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f; }
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint32_t a[4];
      ldsm4(a, curAs + (warp * 16 + (lane & 15)) * LDA + ks * 32 + (lane >> 4) * 16);
#pragma unroll
      for (int nt = 0; nt < 8; nt += 2) {
        uint32_t vb[4];
        ldsm4t(vb, Bv + (ks * 16 + kl) * LDB + (nt * 8 + cl) * 2);
        mma16816(acc[nt], a, vb[0], vb[1]); mma16816(acc[nt + 1], a, vb[2], vb[3]);
      }
    }
    // Stage transposed [h=0..7][r=0..63][e=0..7] (8,192 B inside 9,216 B sOut): nt == head h!
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      *reinterpret_cast<half2*>(sOut + (nt * R + sa) * 16 + tig * 4) = __floats2half2_rn(acc[nt][0], acc[nt][1]);
      *reinterpret_cast<half2*>(sOut + (nt * R + sb) * 16 + tig * 4) = __floats2half2_rn(acc[nt][2], acc[nt][3]);
    }
    __syncthreads();
#pragma unroll
    for (int p = tid; p < 8 * R; p += 128) {
      const int h = p >> 6, r = p & 63;
      if (s0 + r < sc)
        *reinterpret_cast<uint4*>(vh + (((size_t)h * ldw + j) * sc + (s0 + r)) * 8) =
            *reinterpret_cast<const uint4*>(sOut + p * 16);
    }
    __syncthreads();

    // 2) gate = ln @ Wg -> gate[s0..s0+63][j][0..63]
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) { acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f; }
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint32_t a[4];
      ldsm4(a, curAs + (warp * 16 + (lane & 15)) * LDA + ks * 32 + (lane >> 4) * 16);
#pragma unroll
      for (int nt = 0; nt < 8; nt += 2) {
        uint32_t vb[4];
        ldsm4t(vb, Bg + (ks * 16 + kl) * LDB + (nt * 8 + cl) * 2);
        mma16816(acc[nt], a, vb[0], vb[1]); mma16816(acc[nt + 1], a, vb[2], vb[3]);
      }
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      *reinterpret_cast<half2*>(sOut + sa * LDA + nt * 16 + tig * 4) = __floats2half2_rn(acc[nt][0], acc[nt][1]);
      *reinterpret_cast<half2*>(sOut + sb * LDA + nt * 16 + tig * 4) = __floats2half2_rn(acc[nt][2], acc[nt][3]);
    }
    __syncthreads();
    if (t + 1 == nReal) PDL_TRIGGER();
#pragma unroll
    for (int p = tid; p < R * 8; p += 128) {
      const int r = p >> 3, q = p & 7;
      if (s0 + r < sc)
        *reinterpret_cast<uint4*>(gate + ((size_t)(s0 + r) * n + j) * C + q * 8) =
            *reinterpret_cast<const uint4*>(sOut + r * LDA + q * 16);
    }
    if constexpr (LNIN) { if (t + 1 < nReal) lnStore(As + (size_t)((t + 1) & 1) * R * LDA); }
    if (t + 1 < nReal) __syncthreads();
  }
}

__global__ void __launch_bounds__(128, 4)
fromHeadsOutK(const half* __restrict__ oh, const half* __restrict__ gate,
              const half* __restrict__ Wout, float* __restrict__ msa,
              int sc, int n) {
  constexpr int BT = 4, STAGE_B = 2 * R * LDA;
  const int i0 = (int)blockIdx.x * BT, s0 = (int)blockIdx.y * R;
  const int ni = min(BT, n - i0);
  if (ni <= 0) return;

  extern __shared__ __align__(16) unsigned char sm[];
  unsigned char* Bw     = sm;
  unsigned char* sStage = Bw + (size_t)C * LDB;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  const int sa = warp * 16 + g, sb = sa + 8;

#pragma unroll
  for (int p = tid; p < C * (C / 8); p += 128) {
    const int k = p >> 3, q = p & 7;
    cpAsync16(Bw + k * LDB + q * 16, Wout + k * C + q * 8, true);
  }
  PDL_WAIT();
  auto loadStage = [&](unsigned char* st, int t) {
    const int i = i0 + t;
    unsigned char* sO = st;
    unsigned char* sG = st + (size_t)R * LDA;
#pragma unroll
    for (int p = tid; p < 8 * R; p += 128) {
      const int h = p >> 6, r = p & 63;
      const int s = s0 + r;
      cpAsync16(sO + r * LDA + h * 16, oh + (((size_t)h * n + i) * sc + (s < sc ? s : 0)) * 8, s < sc);
    }
#pragma unroll
    for (int p = tid; p < R * 8; p += 128) {
      const int r = p >> 3, q = p & 7;
      const int s = s0 + r;
      cpAsync16(sG + r * LDA + q * 16, gate + ((size_t)(s < sc ? s : 0) * n + i) * C + q * 8, s < sc);
    }
  };
  loadStage(sStage, 0);
  cpCommit();

  for (int t = 0; t < ni; ++t) {
    const int i = i0 + t;
    unsigned char* curSt = sStage + (size_t)(t & 1) * STAGE_B;
    if (t + 1 < ni) {
      loadStage(sStage + (size_t)((t + 1) & 1) * STAGE_B, t + 1);
      cpCommit();
      cpWait<1>();
    } else {
      cpWait<0>();
    }
    __syncthreads();

    unsigned char* sO = curSt;
    unsigned char* sG = curSt + (size_t)R * LDA;
#pragma unroll
    for (int p = tid; p < R * 8; p += 128) {
      const int r = p >> 3, q = p & 7;
      uint4 ov = *reinterpret_cast<const uint4*>(sO + r * LDA + q * 16);
      uint4 gv = *reinterpret_cast<const uint4*>(sG + r * LDA + q * 16);
      const half2* op2 = reinterpret_cast<const half2*>(&ov);
      const half2* gp2 = reinterpret_cast<const half2*>(&gv);
      uint4 rv;
      half2* rp2 = reinterpret_cast<half2*>(&rv);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 of = __half22float2(op2[k]), gf = __half22float2(gp2[k]);
        rp2[k] = __floats2half2_rn(of.x * sigmH(gf.x), of.y * sigmH(gf.y));
      }
      *reinterpret_cast<uint4*>(sO + r * LDA + q * 16) = rv;
    }
    __syncthreads();

    float acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) { acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f; }
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint32_t a[4];
      ldsm4(a, sO + (warp * 16 + (lane & 15)) * LDA + ks * 32 + (lane >> 4) * 16);
#pragma unroll
      for (int nt = 0; nt < 8; nt += 2) {
        uint32_t vb[4];
        ldsm4t(vb, Bw + (ks * 16 + kl) * LDB + (nt * 8 + cl) * 2);
        mma16816(acc[nt], a, vb[0], vb[1]); mma16816(acc[nt + 1], a, vb[2], vb[3]);
      }
    }
    __syncthreads();

    // Reuse dead sStage[stage] (18,432 B) as float sF[64][68] (17,408 B) for 256B coalesced msa += update.
    float* sF = reinterpret_cast<float*>(curSt);
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int c = nt * 8 + tig * 2;
      *reinterpret_cast<float2*>(sF + sa * 68 + c) = make_float2(acc[nt][0], acc[nt][1]);
      *reinterpret_cast<float2*>(sF + sb * 68 + c) = make_float2(acc[nt][2], acc[nt][3]);
    }
    __syncthreads();

    const int rBase = tid >> 4, c4 = tid & 15;
    // Batch 4 rows' msa loads up front before storing to break the LDG->STG aliasing chain.
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      float4 cur[4], add[4];
      const int rb0 = b * 32 + rBase;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int r = rb0 + k * 8;
        if (s0 + r < sc) {
          cur[k] = reinterpret_cast<const float4*>(msa + ((size_t)(s0 + r) * n + i) * C)[c4];
          add[k] = reinterpret_cast<const float4*>(sF + r * 68)[c4];
        }
      }
      if (b == 1 && t + 1 == ni) PDL_TRIGGER();
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int r = rb0 + k * 8;
        if (s0 + r < sc) {
          cur[k].x += add[k].x; cur[k].y += add[k].y; cur[k].z += add[k].z; cur[k].w += add[k].w;
          reinterpret_cast<float4*>(msa + ((size_t)(s0 + r) * n + i) * C)[c4] = cur[k];
        }
      }
    }
    if (t + 1 < ni) __syncthreads();
  }
}

inline void runVgToHeads(const half* ln, const half* Wv, const half* Wg,
                         half* vh, half* gate, int sc, int n, int ldw) {
  dim3 grid((unsigned)((ldw + 3) / 4), (unsigned)((sc + R - 1) / R));
  pdlLaunch(vgToHeadsK<false>, grid, dim3(128), SMEM_VG, ln, Wv, Wg, vh, gate, sc, n, ldw,
            (const float*)nullptr, (const float*)nullptr, (const float*)nullptr);
  CK(cudaGetLastError());
}

// (AF3_VGL: the LayerNorm from the f32 MSA in the same kernel - msaAttention's own layerNorm2 and its round trip skipped)
inline void runVgToHeadsLn(const float* msa, const float* lnScale, const float* lnOffset, const half* Wv, const half* Wg,
                           half* vh, half* gate, int sc, int n, int ldw) {
  dim3 grid((unsigned)((ldw + 3) / 4), (unsigned)((sc + R - 1) / R));
  pdlLaunch(vgToHeadsK<true>, grid, dim3(128), SMEM_VG, (const half*)nullptr, Wv, Wg, vh, gate, sc, n, ldw, msa, lnScale, lnOffset);
  CK(cudaGetLastError());
}

inline void runFromHeadsOut(const half* oh, const half* gate, const half* Wout,
                            float* msa, int sc, int n) {
  dim3 grid((unsigned)((n + 3) / 4), (unsigned)((sc + R - 1) / R));
  pdlLaunch(fromHeadsOutK, grid, dim3(128), SMEM_OUT, oh, gate, Wout, msa, sc, n);
  CK(cudaGetLastError());
}

}  // namespace msa8
