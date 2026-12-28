#pragma once
#include <cstdio>
// The transition's e4m3 weight pack, width-generic.
//
// gout90.cuh's E8 block does this already and is written in terms of C and tr90::I - but both are
// compile-time constants pinned at 128 and 512, and it slices W2 into 128-hidden chunks because
// goutTrans3K wants it that way. goutwTransK wants W2 whole ([C][I] k-major) and W1 whole
// ([2I][CP] k-major), so this is the same three steps with C and I as ordinary arguments.
//
// packE8Kw / absMaxBitsKw are gout90.cuh:754 / :766 verbatim, duplicated because goutw90_tu.cu is
// deliberately independent of gout90.cuh. When this lands they should be hoisted into a shared
// header and this copy deleted - they are not a variant, they are the same kernels.
//
// The one thing that is new: CP = round-up(C, 128) pads W1's k axis, so the 128-wide TMA boxes
// always tile it exactly. packE8K's own rowBytes argument does the zero-fill, so the padding costs
// a kernel argument and nothing else. C = 320 and 448 need it; 128/256/384/512 get CP == C.
// (Padding k with zeros cannot change a dot product as long as the A operand is zero there too -
// which is the kernel's side of the bargain, not this file's.)
#include <cmath>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace goutw90 {
// Everything here is `static`: these are included by BOTH goutw90_tu.cu and pairtrack's translation
// unit, and a __global__ has external linkage, so a shared copy would be a duplicate symbol at link
// time. Each unit gets its own; the kernels are a few instructions and run once per weight.

// w [N][K] f16 (k-major) -> out [N rows of rowBytes]: row n holds K e4m3 bytes of w[n][k0 + perm(k)]
// x scale, zero-padded to rowBytes. perm is the register-source wgmma A fragment's k order.
static __global__ void packE8Kw(const half* w, uint8_t* out, float scale, int N, int K, int ldK, int k0, int rowBytes) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N * rowBytes) return;
  const int n = i / rowBytes, k = i % rowBytes;
  uint8_t v = 0;
  if (k < K) {
    const int ch = (k & ~15) + 8 * ((k & 3) >> 1) + 2 * ((k >> 2) & 3) + (k & 1);
    const __nv_fp8_e4m3 e(__half2float(w[(size_t)n * ldK + k0 + ch]) * scale);
    v = *reinterpret_cast<const uint8_t*>(&e);
  }
  out[i] = v;
}

static __global__ void absMaxBitsKw(const half* w, size_t n, int* out) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  atomicMax(out, __float_as_int(fabsf(__half2float(w[i]))));
}

struct TransW8 {
  uint8_t* w1 = nullptr;    // [2I][CP] e4m3, gate rows [0, I), up rows [I, 2I)
  uint8_t* w2 = nullptr;    // [C][I]  e4m3
  float s1 = 1.f, s2 = 1.f; // the pack scales; the kernel divides them back out through hg and io
  int cp = 0;               // W1's padded k extent
};

// W1k: [2I][C] f16 k-major.  W2k: [C][I] f16 k-major.  Both device pointers.
static inline TransW8 packTransE8(const half* W1k, const half* W2k, int C, int I, cudaStream_t st) {
  // Every CUDA call here is checked. It used to check none, and a failed allocation left w1 or w2
  // null while packE8Kw wrote through it - which surfaces as corruption in a LATER kernel, not
  // here (KITE, issue 8 #8120917827). On any failure this returns an empty pack and the caller
  // runs the transition unfused, which is correct, merely slower.
  TransW8 m;
  m.cp = (C + 127) & ~127;
  const int n1 = 2 * I;
  int* mx = nullptr;
  auto give_up = [&](const char* what) {
    if (m.w1) cudaFree(m.w1);
    if (m.w2) cudaFree(m.w2);
    if (mx) cudaFree(mx);
    fprintf(stderr, "goutw90: transition weight pack failed (%s); running it unfused\n", what);
    return TransW8{};
  };
  if (cudaMalloc(&mx, 4) != cudaSuccess) { mx = nullptr; return give_up("scratch alloc"); }
  const char* why = nullptr;
  auto scaleOf = [&](const half* w, size_t cnt) -> float {
    if (why) return 1.f;
    if (cudaMemsetAsync(mx, 0, 4, st) != cudaSuccess) { why = "absmax memset"; return 1.f; }
    absMaxBitsKw<<<(unsigned)((cnt + 255) / 256), 256, 0, st>>>(w, cnt, mx);
    if (cudaGetLastError() != cudaSuccess) { why = "absmax launch"; return 1.f; }
    int bits = 0;
    if (cudaMemcpyAsync(&bits, mx, 4, cudaMemcpyDeviceToHost, st) != cudaSuccess) { why = "absmax copy"; return 1.f; }
    if (cudaStreamSynchronize(st) != cudaSuccess) { why = "absmax sync"; return 1.f; }
    float v;
    std::memcpy(&v, &bits, 4);
    return v > 0.f ? exp2f(floorf(log2f(448.f / v))) : 1.f;   // a power of two: it divides back out exactly
  };
  m.s1 = scaleOf(W1k, (size_t)n1 * C);
  m.s2 = scaleOf(W2k, (size_t)C * I);
  if (why) return give_up(why);
  if (cudaMalloc(&m.w1, (size_t)n1 * m.cp) != cudaSuccess) { m.w1 = nullptr; return give_up("W1 alloc"); }
  if (cudaMalloc(&m.w2, (size_t)C * I) != cudaSuccess)     { m.w2 = nullptr; return give_up("W2 alloc"); }
  packE8Kw<<<(unsigned)(((size_t)n1 * m.cp + 255) / 256), 256, 0, st>>>(W1k, m.w1, m.s1, n1, C, C, 0, m.cp);
  if (cudaGetLastError() != cudaSuccess) return give_up("W1 pack launch");
  packE8Kw<<<(unsigned)(((size_t)C * I + 255) / 256), 256, 0, st>>>(W2k, m.w2, m.s2, C, I, I, 0, I);
  if (cudaGetLastError() != cudaSuccess) return give_up("W2 pack launch");
  if (cudaStreamSynchronize(st) != cudaSuccess) return give_up("pack sync");
  cudaFree(mx);
  return m;
}

// The three scales, derived from the shipped kernel's rather than from my own algebra:
//   gout90.cuh:3388  inv1 = 1/(16*s1),  inv2 = 1/(4*s2)
//   gout90.cuh:2011  actScT  = fminf(16, 8192*inv1)
//   gout90.cuh:2453  inv1Eff = 16*inv1/actScT,  hInvH = 0.5*inv1Eff,  uInvH = 4*inv1Eff
// which reduce to lnSc*s1 under the hg and uInv below. Writing them in gout90's form rather than
// the reduced one is deliberate: the reduced form is what hid two bugs.
struct TransScales { float lnSc, hg, uInv, io; };
static inline TransScales transScales(const TransW8& m) {
  const float inv1 = 1.f / (16.f * m.s1);
  const float lnSc = fminf(16.f, 8192.f * inv1);
  const float inv1Eff = 16.f * inv1 / lnSc;
  return TransScales{ lnSc, 0.5f * inv1Eff, 4.f * inv1Eff, 1.f / (4.f * m.s2) };
}

}  // namespace goutw90
