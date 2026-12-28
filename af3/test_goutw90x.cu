// goutw90K on EXACT arithmetic: every input an integer small enough that the f32 reduction is exact
// in any order and the bf16 result is exactly representable. Summation order then cannot explain a
// difference, so the kernel must match the reference BIT FOR BIT. Any mismatch is a real defect.
//   nvcc -std=c++17 -arch=sm_90a -O2 --default-stream per-thread af3/test_goutw90x.cu -o test-goutw90x -ldl
#include <vector>
#include <cmath>
#include "src/goutw90_tu.cu"

template <int C, int WD, int RG, int STG>
static int exact(int n, int sms, int tr) {
  const size_t rows = (size_t)n * n;
  uint64_t s = 1234567 + C + tr; auto u = [&] { s = s * 6364136223846793005ull + 1442695040888963407ull; return (uint32_t)(s >> 33); };
  auto tern = [&](int oneIn) { uint32_t v = u(); return (v % oneIn) ? 0.f : ((v >> 8) & 1 ? 1.f : -1.f); };
  std::vector<half> hx(rows * WD);      for (auto& v : hx) v = __float2half(tern(16));
  std::vector<half> hw((size_t)C * WD); for (auto& v : hw) v = __float2half(tern(4));
  std::vector<__nv_bfloat16> hp(rows * C); for (auto& v : hp) v = __float2bfloat16((float)((int)(u() % 65) - 32));
  std::vector<float> hob(C);            for (auto& v : hob) v = (float)((int)(u() % 17) - 8);

  half *x, *w; float* ob; __nv_bfloat16* pr;
  cudaMalloc(&x, hx.size() * 2); cudaMalloc(&w, hw.size() * 2); cudaMalloc(&ob, C * 4); cudaMalloc(&pr, hp.size() * 2);
  cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(w, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(ob, hob.data(), C * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(pr, hp.data(), hp.size() * 2, cudaMemcpyHostToDevice);

  using L = goutw90::LayW<half, C, WD, 64, RG, STG>;
  goutw90::Params p{};
  p.mx = lf_tu::makeMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x, {(uint64_t)WD, rows, 1}, {(uint64_t)WD * 2, rows * WD * 2}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mp = lf_tu::makeMap3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pr, {(uint64_t)C, (uint64_t)n, (uint64_t)n}, {(uint64_t)C * 2, (uint64_t)n * C * 2},
                         tr ? std::array<uint32_t,3>{64,1,64} : std::array<uint32_t,3>{64,64,1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mw = lf_tu::makeMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, w, {(uint64_t)WD, (uint64_t)C, 1}, {(uint64_t)WD * 2, (uint64_t)C * WD * 2}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.ob = ob; p.n = n; p.a0 = 0; p.tilesRow = (n + 63) / 64; p.tiles = n * p.tilesRow; p.tr = (bool)tr;
  static bool at = false;
  lf_tu::setSmemOnce((goutw90::goutw90K<half, C, WD, 64, RG, STG>), at, (size_t)L::SMEM, "goutw90K");
  goutw90::goutw90K<half, C, WD, 64, RG, STG><<<(unsigned)std::min((p.tiles + RG - 1) / RG, sms), L::NTHR, L::SMEM, cudaStreamPerThread>>>(p);
  cudaStreamSynchronize(cudaStreamPerThread);
  if (cudaError_t e = cudaGetLastError()) { printf("C=%-4d tr=%d CUDA %s\n", C, tr, cudaGetErrorString(e)); return 1; }

  std::vector<__nv_bfloat16> got(hp.size());
  cudaMemcpy(got.data(), pr, hp.size() * 2, cudaMemcpyDeviceToHost);
  size_t bad = 0, firstR = 0; int firstC = 0; float fw = 0, fh = 0; float maxMag = 0;
  for (size_t r = 0; r < rows; ++r) for (int c = 0; c < C; ++c) {
    const size_t rt = tr ? (r % (size_t)n) * (size_t)n + r / (size_t)n : r;   // tr stores source row (i, j) at pair (j, i)
    float acc = 0.f;
    for (int k = 0; k < WD; ++k) acc += __half2float(hx[r * WD + k]) * __half2float(hw[(size_t)c * WD + k]);
    const float want = __bfloat162float(hp[rt * C + c]) + acc + hob[c];
    const float have = __bfloat162float(got[rt * C + c]);
    maxMag = fmaxf(maxMag, fabsf(want));
    if (want != have) { if (!bad) { firstR = rt; firstC = c; fw = want; fh = have; } ++bad; }
  }
  printf("C=%-4d Wd=%-4d tr=%d smem=%6d  max|value| %.0f (exact below 256)  mismatches %zu of %zu",
         C, WD, tr, L::SMEM, maxMag, bad, rows * (size_t)C);
  if (bad) printf("   first at row %zu (i=%zu j=%zu) col %d: want %+.0f have %+.0f  <-- BUG", firstR, firstR / n, firstR % n, firstC, fw, fh);
  printf("%s\n", bad ? "" : "   EXACT");
  cudaFree(x); cudaFree(w); cudaFree(ob); cudaFree(pr);
  return bad ? 1 : 0;
}

// A VERBATIM copy of exact() above with only the operand types changed (f16 -> bf16). The reference
// formula is untouched; {0,+-1} inputs are exactly representable in bf16 too, so it stays exact.
template <int C, int WD, int RG, int STG>
static int exactBf(int n, int sms, int tr) {
  const size_t rows = (size_t)n * n;
  uint64_t s = 1234567 + C + tr; auto u = [&] { s = s * 6364136223846793005ull + 1442695040888963407ull; return (uint32_t)(s >> 33); };
  auto tern = [&](int oneIn) { uint32_t v = u(); return (v % oneIn) ? 0.f : ((v >> 8) & 1 ? 1.f : -1.f); };
  std::vector<__nv_bfloat16> hx(rows * WD);      for (auto& v : hx) v = __float2bfloat16(tern(16));
  std::vector<__nv_bfloat16> hw((size_t)C * WD); for (auto& v : hw) v = __float2bfloat16(tern(4));
  std::vector<__nv_bfloat16> hp(rows * C); for (auto& v : hp) v = __float2bfloat16((float)((int)(u() % 65) - 32));
  std::vector<float> hob(C);            for (auto& v : hob) v = (float)((int)(u() % 17) - 8);

  __nv_bfloat16 *x, *w; float* ob; __nv_bfloat16* pr;
  cudaMalloc(&x, hx.size() * 2); cudaMalloc(&w, hw.size() * 2); cudaMalloc(&ob, C * 4); cudaMalloc(&pr, hp.size() * 2);
  cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(w, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(ob, hob.data(), C * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(pr, hp.data(), hp.size() * 2, cudaMemcpyHostToDevice);

  using L = goutw90::LayW<__nv_bfloat16, C, WD, 64, RG, STG>;
  goutw90::Params p{};
  p.mx = lf_tu::makeMap3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, x, {(uint64_t)WD, rows, 1}, {(uint64_t)WD * 2, rows * WD * 2}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mp = lf_tu::makeMap3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pr, {(uint64_t)C, (uint64_t)n, (uint64_t)n}, {(uint64_t)C * 2, (uint64_t)n * C * 2},
                         tr ? std::array<uint32_t,3>{64,1,64} : std::array<uint32_t,3>{64,64,1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mw = lf_tu::makeMap3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, w, {(uint64_t)WD, (uint64_t)C, 1}, {(uint64_t)WD * 2, (uint64_t)C * WD * 2}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.ob = ob; p.n = n; p.a0 = 0; p.tilesRow = (n + 63) / 64; p.tiles = n * p.tilesRow; p.tr = (bool)tr;
  static bool at = false;
  lf_tu::setSmemOnce((goutw90::goutw90K<__nv_bfloat16, C, WD, 64, RG, STG>), at, (size_t)L::SMEM, "goutw90K<bf16>");
  goutw90::goutw90K<__nv_bfloat16, C, WD, 64, RG, STG><<<(unsigned)std::min((p.tiles + RG - 1) / RG, sms), L::NTHR, L::SMEM, cudaStreamPerThread>>>(p);
  cudaStreamSynchronize(cudaStreamPerThread);
  if (cudaError_t e = cudaGetLastError()) { printf("C=%-4d tr=%d CUDA %s\n", C, tr, cudaGetErrorString(e)); return 1; }

  std::vector<__nv_bfloat16> got(hp.size());
  cudaMemcpy(got.data(), pr, hp.size() * 2, cudaMemcpyDeviceToHost);
  size_t bad = 0, firstR = 0; int firstC = 0; float fw = 0, fh = 0; float maxMag = 0;
  for (size_t r = 0; r < rows; ++r) for (int c = 0; c < C; ++c) {
    const size_t rt = tr ? (r % (size_t)n) * (size_t)n + r / (size_t)n : r;   // tr stores source row (i, j) at pair (j, i)
    float acc = 0.f;
    for (int k = 0; k < WD; ++k) acc += __bfloat162float(hx[r * WD + k]) * __bfloat162float(hw[(size_t)c * WD + k]);
    const float want = __bfloat162float(hp[rt * C + c]) + acc + hob[c];
    const float have = __bfloat162float(got[rt * C + c]);
    maxMag = fmaxf(maxMag, fabsf(want));
    if (want != have) { if (!bad) { firstR = rt; firstC = c; fw = want; fh = have; } ++bad; }
  }
  printf("bf16 C=%-4d Wd=%-4d tr=%d smem=%6d  max|value| %.0f (exact below 256)  mismatches %zu of %zu",
         C, WD, tr, L::SMEM, maxMag, bad, rows * (size_t)C);
  if (bad) printf("   first at row %zu (i=%zu j=%zu) col %d: want %+.0f have %+.0f  <-- BUG", firstR, firstR / n, firstR % n, firstC, fw, fh);
  printf("%s\n", bad ? "" : "   EXACT");
  cudaFree(x); cudaFree(w); cudaFree(ob); cudaFree(pr);
  return bad ? 1 : 0;
}


// A check that uses no host reference at all: run the SAME inputs in both directions and require
// out_tr1[j][i] - pair_in[j][i] == out_tr0[i][j] - pair_in[i][j]. Both are the same dot + bias, only
// the destination differs, so this holds whatever the arithmetic is - and it is independent of the
// reference indexing I had to correct. It is the only tr=1 evidence at C=256, where no shipped
// kernel exists to compare against.
template <class OT, int C, int WD, int RG, int STG, bool WRES = true>
static int transposeConsistent(int n, int sms) {
  const size_t rows = (size_t)n * n;
  constexpr int EB = (int)sizeof(OT);
  constexpr CUtensorMapDataType DT = EB == 1 ? CU_TENSOR_MAP_DATA_TYPE_UINT8 : (std::is_same_v<OT,half> ? CU_TENSOR_MAP_DATA_TYPE_FLOAT16 : CU_TENSOR_MAP_DATA_TYPE_BFLOAT16);
  constexpr uint32_t KBOX = EB == 1 ? 128u : 64u;
  uint64_t s = 909090 + C; auto u = [&] { s = s * 6364136223846793005ull + 1442695040888963407ull; return (uint32_t)(s >> 33); };
  auto tern = [&](int oneIn) { uint32_t v = u(); return (v % oneIn) ? 0.f : ((v >> 8) & 1 ? 1.f : -1.f); };
  std::vector<OT> hx(rows * WD);      for (auto& v : hx) v = (OT)tern(16);
  std::vector<OT> hw((size_t)C * WD); for (auto& v : hw) v = (OT)tern(4);
  std::vector<__nv_bfloat16> hp(rows * C); for (auto& v : hp) v = __float2bfloat16((float)((int)(u() % 65) - 32));
  std::vector<float> hob(C);            for (auto& v : hob) v = (float)((int)(u() % 17) - 8);
  OT *x, *w; float* ob; __nv_bfloat16* pr[2];
  cudaMalloc(&x, hx.size() * EB); cudaMalloc(&w, hw.size() * EB); cudaMalloc(&ob, C * 4);
  for (int i = 0; i < 2; ++i) cudaMalloc(&pr[i], hp.size() * 2);
  cudaMemcpy(x, hx.data(), hx.size() * EB, cudaMemcpyHostToDevice);
  cudaMemcpy(w, hw.data(), hw.size() * EB, cudaMemcpyHostToDevice);
  cudaMemcpy(ob, hob.data(), C * 4, cudaMemcpyHostToDevice);
  using L = goutw90::LayW<OT, C, WD, 64, RG, STG, WRES>;
  for (int tr = 0; tr < 2; ++tr) {
    cudaMemcpy(pr[tr], hp.data(), hp.size() * 2, cudaMemcpyHostToDevice);
    goutw90::Params p{};
    p.mx = lf_tu::makeMap3(DT, x, {(uint64_t)WD, rows, 1}, {(uint64_t)WD * EB, rows * WD * EB}, {KBOX, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mp = lf_tu::makeMap3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pr[tr], {(uint64_t)C, (uint64_t)n, (uint64_t)n}, {(uint64_t)C * 2, (uint64_t)n * C * 2},
                           tr ? std::array<uint32_t,3>{64,1,64} : std::array<uint32_t,3>{64,64,1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mw = lf_tu::makeMap3(DT, w, {(uint64_t)WD, (uint64_t)C, 1}, {(uint64_t)WD * EB, (uint64_t)C * WD * EB}, {KBOX, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.ob = ob; p.n = n; p.a0 = 0; p.tilesRow = (n + 63) / 64; p.tiles = n * p.tilesRow; p.tr = (bool)tr;
    static bool at2 = false;
    lf_tu::setSmemOnce((goutw90::goutw90K<OT, C, WD, 64, RG, STG, WRES>), at2, (size_t)L::SMEM, "goutw90K");
    goutw90::goutw90K<OT, C, WD, 64, RG, STG, WRES><<<(unsigned)std::min((p.tiles + RG - 1) / RG, sms), L::NTHR, L::SMEM, cudaStreamPerThread>>>(p);
  }
  cudaStreamSynchronize(cudaStreamPerThread);
  if (cudaError_t e = cudaGetLastError()) { printf("C=%-4d CUDA %s\n", C, cudaGetErrorString(e)); return 1; }
  std::vector<__nv_bfloat16> a(hp.size()), b(hp.size());
  cudaMemcpy(a.data(), pr[0], hp.size() * 2, cudaMemcpyDeviceToHost);
  cudaMemcpy(b.data(), pr[1], hp.size() * 2, cudaMemcpyDeviceToHost);
  size_t bad = 0;
  for (size_t i = 0; i < (size_t)n; ++i) for (size_t j = 0; j < (size_t)n; ++j) for (int c = 0; c < C; ++c) {
    const float d0 = __bfloat162float(a[(i * n + j) * C + c]) - __bfloat162float(hp[(i * n + j) * C + c]);
    const float d1 = __bfloat162float(b[(j * n + i) * C + c]) - __bfloat162float(hp[(j * n + i) * C + c]);
    if (d0 != d1) ++bad;
  }
  printf("%-5s C=%-4d Wd=%-4d transpose consistency: %zu of %zu differ   %s\n", (std::is_same_v<OT,half> ? "f16" : (EB == 1 ? "e4m3" : "bf16")), C, WD, bad, rows * (size_t)C, bad ? "<-- BUG" : "consistent");
  cudaFree(x); cudaFree(w); cudaFree(ob); for (int i = 0; i < 2; ++i) cudaFree(pr[i]);
  return bad ? 1 : 0;
}


// E4M3 operands. Same exact-integer trick: {0,+-1} is exactly representable in e4m3 too, and the f32
// accumulation of small integers is exact, so bit equality is still the right demand. The TMA boxes
// differ: a 128-byte swizzle row is 128 e4m3 elements, not 64 f16 ones.
template <int C, int WD, int RG, int STG, bool WRES = true, int WBUF = 0, int KSP = 1, bool BOUS = false,
          bool NDIV = false>
static int exactE8(int n, int sms, int tr) {
  const size_t rows = (size_t)n * n;
  uint64_t s = 4242 + C + tr; auto u = [&] { s = s * 6364136223846793005ull + 1442695040888963407ull; return (uint32_t)(s >> 33); };
  auto tern = [&](int oneIn) { uint32_t v = u(); return (v % oneIn) ? 0.f : ((v >> 8) & 1 ? 1.f : -1.f); };
  std::vector<__nv_fp8_e4m3> hx(rows * WD);      for (auto& v : hx) v = __nv_fp8_e4m3(tern(16));
  std::vector<__nv_fp8_e4m3> hw((size_t)C * WD); for (auto& v : hw) v = __nv_fp8_e4m3(tern(4));
  std::vector<__nv_bfloat16> hp(rows * C); for (auto& v : hp) v = __float2bfloat16((float)((int)(u() % 65) - 32));
  std::vector<float> hob(C);               for (auto& v : hob) v = (float)((int)(u() % 17) - 8);
  __nv_fp8_e4m3 *x, *w; float* ob; __nv_bfloat16* pr;
  cudaMalloc(&x, hx.size()); cudaMalloc(&w, hw.size()); cudaMalloc(&ob, C * 4); cudaMalloc(&pr, hp.size() * 2);
  cudaMemcpy(x, hx.data(), hx.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(w, hw.data(), hw.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(ob, hob.data(), C * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(pr, hp.data(), hp.size() * 2, cudaMemcpyHostToDevice);
  using L = goutw90::LayW<__nv_fp8_e4m3, C, WD, 64, RG, STG, WRES, WBUF, KSP>;
  goutw90::Params p{};
  p.mx = lf_tu::makeMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, x, {(uint64_t)WD, rows, 1}, {(uint64_t)WD, rows * WD}, {128, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mp = lf_tu::makeMap3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pr, {(uint64_t)C, (uint64_t)n, (uint64_t)n}, {(uint64_t)C * 2, (uint64_t)n * C * 2},
                         tr ? std::array<uint32_t,3>{64,1,64} : std::array<uint32_t,3>{64,64,1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mw = lf_tu::makeMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w, {(uint64_t)WD, (uint64_t)C, 1}, {(uint64_t)WD, (uint64_t)C * WD}, {128, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.ob = ob; p.n = n; p.a0 = 0; p.tilesRow = (n + 63) / 64; p.tiles = n * p.tilesRow; p.tr = (bool)tr;
  static bool at = false;
  if (WBUF) printf("   [shared] C=%-4d Wd=%-4d RG=%d WBUF=%d  smem %7d  warps/SM %2d\n", C, WD, RG, WBUF, (int)L::SMEM, 4 * RG);
  lf_tu::setSmemOnce((goutw90::goutw90K<__nv_fp8_e4m3, C, WD, 64, RG, STG, WRES, WBUF, KSP, BOUS, NDIV>), at, (size_t)L::SMEM, "goutw90K<e4m3>");
  goutw90::goutw90K<__nv_fp8_e4m3, C, WD, 64, RG, STG, WRES, WBUF, KSP, BOUS, NDIV><<<(unsigned)std::min((p.tiles + RG - 1) / RG, sms), L::NTHR, L::SMEM, cudaStreamPerThread>>>(p);
  cudaStreamSynchronize(cudaStreamPerThread);
  if (cudaError_t e = cudaGetLastError()) { printf("e4m3 C=%-4d tr=%d CUDA %s\n", C, tr, cudaGetErrorString(e)); return 1; }
  std::vector<__nv_bfloat16> got(hp.size());
  cudaMemcpy(got.data(), pr, hp.size() * 2, cudaMemcpyDeviceToHost);
  size_t bad = 0; float maxMag = 0; float fw = 0, fh = 0; size_t firstR = 0; int firstC = 0;
  for (size_t r = 0; r < rows; ++r) for (int c = 0; c < C; ++c) {
    const size_t rt = tr ? (r % (size_t)n) * (size_t)n + r / (size_t)n : r;   // tr stores source row (i, j) at pair (j, i)
    float acc = 0.f;
    for (int k = 0; k < WD; ++k) acc += (float)hx[r * WD + k] * (float)hw[(size_t)c * WD + k];
    const float want = __bfloat162float(hp[rt * C + c]) + acc + hob[c];
    const float have = __bfloat162float(got[rt * C + c]);
    maxMag = fmaxf(maxMag, fabsf(want));
    if (want != have) { if (!bad) { firstR = rt; firstC = c; fw = want; fh = have; } ++bad; }
  }
  printf("e4m3 C=%-4d Wd=%-4d tr=%d smem=%6d  max|value| %.0f  mismatches %zu of %zu", C, WD, tr, L::SMEM, maxMag, bad, rows * (size_t)C);
  if (bad) printf("   first row %zu col %d: want %+.0f have %+.0f  <-- BUG", firstR, firstC, fw, fh);
  printf("%s\n", bad ? "" : "   EXACT");
  cudaFree(x); cudaFree(w); cudaFree(ob); cudaFree(pr);
  return bad ? 1 : 0;
}

// WARP's asymmetric placement case (issue 8 #8126353394).
//
// exactE8 structurally CANNOT catch a transposed store. Its own reference transposes when
// tr is set -- `rt = (r % n) * n + r / n`, commented "tr stores source row (i, j) at pair
// (j, i)" -- so reference and kernel agree by construction and it prints EXACT whichever of
// the two places the data landed in. Eight exact tr=1 cases say the addressing is
// self-consistent. They do not say it is the layout the trunk wants, and I read them as if
// they did.
//
// This asks the absolute question instead. One nonzero input channel at (i=1, j=65),
// identity weights, zero residual, zero output bias: exactly one output element can be
// nonzero and the only question is WHERE. The real writer puts GridRow and GridCol both at
// i*n + j -- it addresses row*ors + pos*ops, and on GridCol trOutWhole swaps the strides so
// the direction swap cancels (WARP, #8126607461) -- so i*n + j is the contract, for both.
//
// j = 65 deliberately: i != j, and 65 is in the SECOND 64-wide tile, so a swap displaces the
// value both between tiles and within one. A symmetric or first-tile probe would miss it.
template <int C, int WD, int RG, int STG, bool WRES = true, int WBUF = 0, int KSP = 1>
static int placementE8(int n, int sms, int tr) {
  static_assert(C == WD, "identity weights need a square projection");
  const int I = 1, J = 65, K = 3;
  if (n <= J) { printf("placement C=%-4d skipped (n=%d <= j=%d)\n", C, n, J); return 0; }
  const size_t rows = (size_t)n * n;
  std::vector<__nv_fp8_e4m3> hx(rows * WD, __nv_fp8_e4m3(0.f));
  hx[((size_t)I * n + J) * WD + K] = __nv_fp8_e4m3(1.f);
  std::vector<__nv_fp8_e4m3> hw((size_t)C * WD, __nv_fp8_e4m3(0.f));
  for (int c = 0; c < C; ++c) hw[(size_t)c * WD + c] = __nv_fp8_e4m3(1.f);
  std::vector<__nv_bfloat16> hp(rows * C, __float2bfloat16(0.f));
  std::vector<float> hob(C, 0.f);
  __nv_fp8_e4m3 *x, *w; float* ob; __nv_bfloat16* pr;
  cudaMalloc(&x, hx.size()); cudaMalloc(&w, hw.size()); cudaMalloc(&ob, C * 4); cudaMalloc(&pr, hp.size() * 2);
  cudaMemcpy(x, hx.data(), hx.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(w, hw.data(), hw.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(ob, hob.data(), C * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(pr, hp.data(), hp.size() * 2, cudaMemcpyHostToDevice);
  using L = goutw90::LayW<__nv_fp8_e4m3, C, WD, 64, RG, STG, WRES, WBUF, KSP>;
  goutw90::Params p{};
  p.mx = lf_tu::makeMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, x, {(uint64_t)WD, rows, 1}, {(uint64_t)WD, rows * WD}, {128, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mp = lf_tu::makeMap3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pr, {(uint64_t)C, (uint64_t)n, (uint64_t)n}, {(uint64_t)C * 2, (uint64_t)n * C * 2},
                         tr ? std::array<uint32_t,3>{64,1,64} : std::array<uint32_t,3>{64,64,1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mw = lf_tu::makeMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w, {(uint64_t)WD, (uint64_t)C, 1}, {(uint64_t)WD, (uint64_t)C * WD}, {128, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.ob = ob; p.n = n; p.a0 = 0; p.tilesRow = (n + 63) / 64; p.tiles = n * p.tilesRow; p.tr = (bool)tr;
  static bool at = false;
  lf_tu::setSmemOnce((goutw90::goutw90K<__nv_fp8_e4m3, C, WD, 64, RG, STG, WRES, WBUF, KSP, false, false>), at, (size_t)L::SMEM, "goutw90K<e4m3>");
  goutw90::goutw90K<__nv_fp8_e4m3, C, WD, 64, RG, STG, WRES, WBUF, KSP, false, false><<<(unsigned)std::min((p.tiles + RG - 1) / RG, sms), L::NTHR, L::SMEM, cudaStreamPerThread>>>(p);
  cudaStreamSynchronize(cudaStreamPerThread);
  if (cudaError_t e = cudaGetLastError()) { printf("placement C=%-4d tr=%d CUDA %s\n", C, tr, cudaGetErrorString(e)); cudaFree(x); cudaFree(w); cudaFree(ob); cudaFree(pr); return 1; }
  std::vector<__nv_bfloat16> got(hp.size());
  cudaMemcpy(got.data(), pr, hp.size() * 2, cudaMemcpyDeviceToHost);
  size_t nz = 0, atR = 0; int atC = 0; float atV = 0;
  for (size_t r = 0; r < rows; ++r) for (int c = 0; c < C; ++c) {
    const float v = __bfloat162float(got[r * (size_t)C + c]);
    if (v != 0.f) { if (!nz) { atR = r; atC = c; atV = v; } ++nz; }
  }
  const size_t want = (size_t)I * n + J, swapped = (size_t)J * n + I;
  const char* where = nz == 0 ? "NOTHING WRITTEN"
                    : atR == want ? "at (i,j) -- the contract"
                    : atR == swapped ? "at (j,i) -- DISPLACED by a transpose"
                    : "at neither (i,j) nor (j,i)";
  printf("placement C=%-4d tr=%d  nonzeros %zu  first (%zu,%d)=%+.0f  i*n+j=%zu  %s\n",
         C, tr, nz, atR, atC, atV, want, where);
  int fail = 0;
  // tr=0 is the shipped row producer: it must satisfy the contract exactly, one element, right place.
  if (!tr && (nz != 1 || atR != want || atC != K || atV != 1.f)) { printf("   <-- BUG: the shipped row store moved\n"); fail = 1; }
  // tr=1 is not used by the trunk today, so a displacement is a FINDING, not a failure: it is the
  // precise reason flipping gp.tr alone cannot be the fusion's route.
  if (tr && nz && atR == swapped) printf("   (expected: flipping the pair box alone transposes the store, so the writer's strides must move with it)\n");
  cudaFree(x); cudaFree(w); cudaFree(ob); cudaFree(pr);
  return fail;
}

// ---------------------------------------------------------------------------------------------
// The fused transition, on arithmetic that is EXACT through the e4m3 quantisation.
//
// Construction by KITE (issue 5 #8076843897, #8076867076) and WARP (#8076865930), validated on
// host first (#8077009571) at every internal scale from 1/4 to 64 before a line of this was run.
//
// Why it can be exact at all, when the chain contains a sigmoid. The gated activation is converted
// to e4m3 anyway, and e4m3's cells are coarse. Choose inputs whose SwiGLU lands well inside a cell
// and the quantised result is exactly predictable without evaluating a transcendental:
//
//   a = +1/2  ->  4*SiLU(+0.5) = +1.24491866   e4m3 cell [1.1875, 1.3125]     ->  +1.25  exactly
//   a = -1/2  ->  4*SiLU(-0.5) = -0.75508134   e4m3 cell [-0.78125, -0.71875] ->  -0.75  exactly
// SiLU(a) = a*sigma(a), gate factor included. At a = +-1/2 the magnitudes coincide with 2*sigma(a),
// which is exactly why a sigma-only kernel checked against a sigma-only reference passed: only the
// SIGN of the negative branch differs.
//
// Margins 0.0262 and 0.0355 - an order above WARP's 2^-9 envelope for approximate tanh in half,
// which matters because the kernel uses tanh.approx.f16x2 and not a correctly rounded sigmoid.
//
// Two row sets, and BOTH are needed. KITE's rows are balanced +-1, which gives 1,024 distinct
// hidden signatures with no collisions, but their mean is exactly zero - so a kernel that never
// subtracted the mean at all would pass every one of them. WARP's rows carry a nonzero mean and a
// nonzero epsilon and catch exactly that. The host validator confirmed the split: KITE's set alone
// catches six of seven deliberate faults, the pair catches all seven.
template <int C, int WD, int RG, int STG, int NSLOT, bool WRES = true, bool TRA = false>
static int exactTrans(int n, int sms, int mode) {
  constexpr int I = 4 * C;
  // KITE's width sweep (8078702843): C >= 320 needs EIGHT rows, one sign row plus seven bits.
  // At 320 there are P = C/4 = 80 pairs per half, so six bits alias pair 64 with pair 0 and two
  // distinct hidden units become indistinguishable. 7 rows is correct at 128 and 256 only.
  constexpr int R = C >= 320 ? 8 : 7;
  const size_t rows = (size_t)n * n;
  // --- the probe's channel patterns. mode 0: KITE, balanced +-1, zero mean, eps 0.
  //     mode 1: WARP, a permutation of m-1 and m+1 with m varying by row, eps 3, gamma doubled.
  auto pat = [&](int r, int j) -> float {
    const int bit = r == 0 ? 0 : (((j / 2) >> (r - 1)) & 1);
    const float s = 1.f - 2.f * (float)(bit ^ (j & 1));
    return mode == 0 ? s : (float)(r % 9 - 4) + s;     // m = -4..4 across the rows
  };
  const float eps = mode == 0 ? 0.f : 3.f;
  const float gLo = mode == 0 ? 0.5f : 1.0f, gHi = mode == 0 ? 1.0f : 2.0f;  // doubled for inv sd 1/2

  std::vector<__nv_bfloat16> hp(rows * C);
  for (size_t r = 0; r < rows; ++r) for (int c = 0; c < C; ++c) hp[r * C + c] = __float2bfloat16(pat((int)(r % R), c));
  // the projection must contribute nothing, so the transition is the only thing under test
  std::vector<__nv_fp8_e4m3> hx(rows * WD, __nv_fp8_e4m3(0.f)), hw((size_t)C * WD, __nv_fp8_e4m3(0.f));
  std::vector<float> hob(C, 0.f), hgm(C), hbt(C, 0.f);
  for (int c = 0; c < C; ++c) hgm[c] = c < C / 2 ? gLo : gHi;

  // --- the weights go in as PLAIN k-major f16 and go through goutw90::packTransE8, which is the
  // shipped path: absMaxBitsK picks the power-of-two scale, then packE8K applies the
  // register-fragment k permutation. The test used to apply that permutation itself, which proved
  // only that I could invert it. Now a pass proves the pack.

  // --- W1: a unit pick per hidden unit. Every source channel and every hidden index is exercised.
  std::vector<int> gsrc(I), usrc(I);
  std::vector<half> hw1((size_t)2 * I * C, __float2half(0.f));
  for (int h = 0; h < I; ++h) {
    const int g = h % (C / 4), t = h / (C / 4);
    gsrc[h] = 2 * g + (t % 2);
    usrc[h] = C / 2 + 2 * ((17 * g + t) % (C / 4)) + ((t / 2) % 2);
    hw1[(size_t)h * C + gsrc[h]] = __float2half(1.f);
    hw1[(size_t)(I + h) * C + usrc[h]] = __float2half(1.f);
  }
  // --- W2: one signed tap per output channel, sign alternating, so the update READS BACK the
  // activation of one identified hidden unit. That is what makes the whole chain checkable.
  std::vector<int> pick(C);
  std::vector<half> hw2((size_t)C * I, __float2half(0.f));
  for (int c = 0; c < C; ++c) {
    // ((C+1)*j + C*case) % I - KITE's general form. 257 was the C=256 instance of it.
    pick[c] = ((C + 1) * c) % I;
    hw2[(size_t)c * I + pick[c]] = __float2half((c & 1) ? -1.f : 1.f);
  }

  __nv_fp8_e4m3 *x, *w; float *ob, *gm, *bt; __nv_bfloat16* pr;
  half *f1, *f2;
  cudaMalloc(&x, hx.size()); cudaMalloc(&w, hw.size());
  cudaMalloc(&f1, hw1.size() * 2); cudaMalloc(&f2, hw2.size() * 2);
  cudaMalloc(&ob, C * 4); cudaMalloc(&gm, C * 4); cudaMalloc(&bt, C * 4); cudaMalloc(&pr, hp.size() * 2);
  cudaMemcpy(x, hx.data(), hx.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(w, hw.data(), hw.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(f1, hw1.data(), hw1.size() * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(f2, hw2.data(), hw2.size() * 2, cudaMemcpyHostToDevice);
  const goutw90::TransW8 pk = goutw90::packTransE8(f1, f2, C, I, cudaStreamPerThread);
  // packTransE8 now returns an EMPTY TransW8 when it cannot pack, and this caller - unlike
  // pairtrack - goes straight on to build tensor maps. Both bases would be null and pk.cp zero,
  // so the W1 map would get a zero extent and a zero stride (KITE, issue 8 #8121207656). A pack
  // failure is a failure of this case, and it must be reported as that and not as a mismatch.
  if (!pk.w1 || !pk.w2 || !pk.cp) { printf("trans C=%-4d mode=%d PACK FAILED\n", C, mode); return 1; }
  __nv_fp8_e4m3* w1 = reinterpret_cast<__nv_fp8_e4m3*>(pk.w1);
  __nv_fp8_e4m3* w2 = reinterpret_cast<__nv_fp8_e4m3*>(pk.w2);
  cudaMemcpy(ob, hob.data(), C * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(gm, hgm.data(), C * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(bt, hbt.data(), C * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(pr, hp.data(), hp.size() * 2, cudaMemcpyHostToDevice);

  using L = goutw90::LayWT<__nv_fp8_e4m3, C, WD, 64, RG, STG, NSLOT, true, WRES, true, TRA>;
  goutw90::ParamsT p{};
  p.mx = lf_tu::makeMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, x, {(uint64_t)WD, rows, 1}, {(uint64_t)WD, rows * WD}, {128, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mp = lf_tu::makeMap3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pr, {(uint64_t)C, (uint64_t)n, (uint64_t)n}, {(uint64_t)C * 2, (uint64_t)n * C * 2}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mw = lf_tu::makeMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w, {(uint64_t)WD, (uint64_t)C, 1}, {(uint64_t)WD, (uint64_t)C * WD}, {128, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mw1 = lf_tu::makeMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w1, {(uint64_t)pk.cp, (uint64_t)2 * I, 1}, {(uint64_t)pk.cp, (uint64_t)2 * I * pk.cp}, {128, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mw2 = lf_tu::makeMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w2, {(uint64_t)I, (uint64_t)C, 1}, {(uint64_t)I, (uint64_t)C * I}, {128, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.ob = ob; p.gmT = gm; p.btT = bt; p.eps = eps; p.iDim = I;
  // lnSc is goutTrans3K's actScT, and it is 16, not 1. At 1 the normalised row reaches e4m3 with
  // about three bits of mantissa AND the activation never comes near saturation - so a probe at 1
  // cannot see a missing pre-quantisation scale. At 16 it can.
  p.lnSc = 16.f;
  p.hg   = 0.5f / (p.lnSc * pk.s1);     // tanh(a/2) at the gate's true scale
  p.uInv = 4.f / (p.lnSc * pk.s1);      // = gout90's uInvH = 4*inv1Eff: sheds both scales BEFORE e4m3
  p.io   = 1.f / (4.f * pk.s2);         // = gout90's inv2 = 1/(4*s2). All three constants now agree.
  p.n = n; p.a0 = 0; p.tilesRow = (n + 63) / 64; p.tiles = n * p.tilesRow; p.tr = false; p.alpha = 1.f;
  static bool at = false;
  lf_tu::setSmemOnce((goutw90::goutwTransK<__nv_fp8_e4m3, C, WD, 64, RG, STG, NSLOT, 0, WRES, TRA>), at, (size_t)L::SMEM, "goutwTransK");
  goutw90::goutwTransK<__nv_fp8_e4m3, C, WD, 64, RG, STG, NSLOT, 0, WRES, TRA>
      <<<(unsigned)std::min((p.tiles + RG - 1) / RG, sms), L::NTHR, L::SMEM, cudaStreamPerThread>>>(p);
  // Three distinct failures, reported as three (KITE, issue 8 #8121207656). A single
  // cudaGetLastError after the sync cannot tell a launch that was rejected from a kernel that ran
  // and faulted, and it reads the sync's own status as if it were the kernel's.
  if (cudaError_t e = cudaGetLastError())
  { printf("trans C=%-4d mode=%d LAUNCH %s\n", C, mode, cudaGetErrorString(e)); return 1; }
  if (cudaError_t e = cudaStreamSynchronize(cudaStreamPerThread))
  { printf("trans C=%-4d mode=%d EXEC %s\n", C, mode, cudaGetErrorString(e)); return 1; }

  std::vector<__nv_bfloat16> got(hp.size());
  cudaMemcpy(got.data(), pr, hp.size() * 2, cudaMemcpyDeviceToHost);
  // --- the reference. Not the frozen projection reference: a new one, for a new kernel.
  // The exact values the construction forces, derived rather than hard-coded.
  // 4*SiLU(+-1/2) = 4 * a * sigma(a), before quantisation. The NEGATIVE branch is negative:
  // sigma-only made both positive, which is the whole of the bug KITE found in 8078516332.
  const float aPos = 1.24491866f, aNeg = -0.75508134f;
  auto q4 = [](float v) { return (float)(__nv_fp8_e4m3)v; };
  const float vPos = q4(aPos), vNeg = q4(aNeg);
  size_t bad = 0, firstR = 0; int firstC = 0; float fw = 0, fh = 0;
  for (size_t r = 0; r < rows; ++r) {
    const int rr = (int)(r % R);
    float m = 0.f, s2 = 0.f;
    for (int c = 0; c < C; ++c) { const float v = pat(rr, c); m += v; s2 += v * v; }
    m /= C; s2 /= C;
    const float inv = 1.f / sqrtf(fmaxf(s2 - m * m, 0.f) + eps);
    for (int c = 0; c < C; ++c) {
      const int h = pick[c];
      const float a = (pat(rr, gsrc[h]) - m) * inv * hgm[gsrc[h]];
      const float b = (pat(rr, usrc[h]) - m) * inv * hgm[usrc[h]];
      const float act = (b >= 0 ? 1.f : -1.f) * (a > 0 ? vPos : vNeg);
      const float want = __bfloat162float(__float2bfloat16(pat(rr, c) + ((c & 1) ? -1.f : 1.f) * act * 0.25f));
      const float have = __bfloat162float(got[r * C + c]);
      if (want != have) { if (!bad) { firstR = r; firstC = c; fw = want; fh = have; } ++bad; }
    }
  }
  // --- diagnosis, not scoring. The reference above is the SPEC and does not move. When it fails,
  // this asks a narrow question: is the kernel computing the right formula over a PERMUTED channel
  // or hidden index? Each candidate is a one-line transform of the index the reference reads; the
  // one that explains every element names the bug. If none does, the fault is not a permutation.
  if (bad) {
    struct Cand { const char* name; int kind; };
    const Cand cs[] = {{"channel j^1", 0}, {"channel j^2", 1}, {"channel j+-8 (group)", 2},
                       {"channel halves swapped", 3}, {"hidden h^1", 4}, {"gate/up exchanged", 5},
                       {"row rl <-> rl+8", 6}};
    // What does the kernel actually ADD? With a one-hot W2 every update must be one of four
    // values. If it is not, the contraction is not reading W2 as one-hot and the fault is in the
    // operand layout, not in any index.
    {
      int inSet = 0, zero = 0, other = 0; float omin = 1e30f, omax = -1e30f;
      for (size_t r = 0; r < rows && r < 64; ++r)
        for (int c = 0; c < C; ++c) {
          const float u = __bfloat162float(got[r * C + c]) - pat((int)(r % R), c);
          if (u == 0.f) ++zero;
          else if (fabsf(fabsf(u) - 0.3125f) < 1e-6f || fabsf(fabsf(u) - 0.1875f) < 1e-6f) ++inSet;
          else { ++other; omin = fminf(omin, u); omax = fmaxf(omax, u); }
        }
      printf("       UPDATES over 64 rows: %d of the four legal values, %d zero, %d other", inSet, zero, other);
      if (other) printf(" (range %+.4f .. %+.4f)", omin, omax);
      printf("\n");
    }
    // Solve for what the kernel ACTUALLY read. Every update is a legal value, so for each output
    // channel the seven rows give seven (sign of a, sign of b) constraints. Search every candidate
    // (gate channel, up channel) pair for the one that satisfies all seven. That names the real
    // index without another kernel build, and without guessing which permutation it might be.
    {
      printf("       SOLVED index per output channel (expected -> actual):\n");
      float mm[R], iv[R];
      for (int rr = 0; rr < R; ++rr) {
        float m = 0.f, s2 = 0.f;
        for (int c = 0; c < C; ++c) { const float v = pat(rr, c); m += v; s2 += v * v; }
        m /= C; s2 /= C; mm[rr] = m; iv[rr] = 1.f / sqrtf(fmaxf(s2 - m * m, 0.f) + eps);
      }
      int shown = 0;
      for (int c = 0; c < C && shown < 6; ++c) {
        float obs[R];
        for (int rr = 0; rr < R; ++rr)
          obs[rr] = (__bfloat162float(got[(size_t)rr * C + c]) - pat(rr, c)) * ((c & 1) ? -2.f : 2.f);
        int fg = -1, fu = -1, nsol = 0;
        for (int gs = 0; gs < C && nsol < 3; ++gs)
          for (int us = 0; us < C; ++us) {
            bool ok = true;
            for (int rr = 0; rr < R && ok; ++rr) {
              const float a = (pat(rr, gs) - mm[rr]) * iv[rr] * hgm[gs];
              const float b = (pat(rr, us) - mm[rr]) * iv[rr] * hgm[us];
              const float e = (b >= 0 ? 1.f : -1.f) * (a > 0 ? vPos : vNeg);
              if (fabsf(e - obs[rr]) > 1e-5f) ok = false;
            }
            if (ok) { if (!nsol) { fg = gs; fu = us; } ++nsol; }
          }
        const int h = pick[c];
        if (fg >= 0 && (fg != gsrc[h] || fu != usrc[h])) {
          printf("         col %3d (hidden %4d): gate %3d -> %3d   up %3d -> %3d%s\n",
                 c, h, gsrc[h], fg, usrc[h], fu, nsol > 1 ? "   (ambiguous)" : "");
          ++shown;
        }
      }
      if (!shown) printf("         no single (gate, up) channel pair explains the data - not a channel permutation\n");
    }
    for (const Cand& cd : cs) {
      size_t bd = 0;
      for (size_t r = 0; r < rows && bd == 0; ++r) {
        const int rr0 = (int)(r % R);
        float m = 0.f, s2 = 0.f;
        for (int c = 0; c < C; ++c) { const float v = pat(rr0, c); m += v; s2 += v * v; }
        m /= C; s2 /= C;
        const float inv = 1.f / sqrtf(fmaxf(s2 - m * m, 0.f) + eps);
        const int rr = cd.kind == 6 ? (int)((r ^ 8) % R) : rr0;
        for (int c = 0; c < C; ++c) {
          int h = pick[c];
          if (cd.kind == 4) h ^= 1;
          int gs = gsrc[h], us = usrc[h];
          if (cd.kind == 5) { const int t2 = gs; gs = us; us = t2; }
          else if (cd.kind == 0) { gs ^= 1; us ^= 1; }
          else if (cd.kind == 1) { gs ^= 2; us ^= 2; }
          else if (cd.kind == 2) { gs ^= 8; us ^= 8; }
          else if (cd.kind == 3) { gs ^= (C / 2); us ^= (C / 2); }
          const float a = (pat(rr, gs) - m) * inv * hgm[gs];
          const float b = (pat(rr, us) - m) * inv * hgm[us];
          const float act = (b >= 0 ? 1.f : -1.f) * (a > 0 ? vPos : vNeg);
          const float want2 = __bfloat162float(__float2bfloat16(pat(rr0, c) + ((c & 1) ? -1.f : 1.f) * act * 0.5f));
          if (want2 != __bfloat162float(got[r * C + c])) { ++bd; break; }
        }
      }
      if (bd == 0) printf("       DIAGNOSIS: the kernel's result is explained exactly by %s\n", cd.name);
    }
  }
  printf("trans C=%-4d I=%-4d %s  smem=%6d  mismatches %zu of %zu", C, I,
         mode == 0 ? "KITE zero-mean eps=0 " : "WARP nonzero-mean eps=3", L::SMEM, bad, rows * (size_t)C);
  if (bad) printf("   first row %zu col %d: want %+.6f have %+.6f  <-- BUG", firstR, firstC, fw, fh);
  printf("%s\n", bad ? "" : "   EXACT");
  cudaFree(x); cudaFree(w); cudaFree(f1); cudaFree(f2); cudaFree(w1); cudaFree(w2); cudaFree(ob); cudaFree(gm); cudaFree(bt); cudaFree(pr);
  return bad ? 1 : 0;
}

int main(int argc, char** argv) {
  int dev, sms, bad = 0; cudaGetDevice(&dev); cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  const int n = argc > 1 ? atoi(argv[1]) : 128;
  printf("exact-arithmetic check, n=%d\n", n);
  for (int tr = 0; tr < 2; ++tr) bad += exact<128, 128, 3, 2>(n, sms, tr);   // the width validated against gout90K
  for (int tr = 0; tr < 2; ++tr) bad += exact<256, 256, 2, 1>(n, sms, tr);   // the new width
  printf("\n-- bf16 operands (same kernel, .f32.bf16.bf16) --\n");
  for (int tr = 0; tr < 2; ++tr) bad += exactBf<128, 128, 3, 2>(n, sms, tr);
  for (int tr = 0; tr < 2; ++tr) bad += exactBf<256, 256, 2, 1>(n, sms, tr);
  printf("\n-- e4m3 operands (m64n128k32, the FP8 path) --\n");
  for (int tr = 0; tr < 2; ++tr) bad += exactE8<256, 256, 3, 1>(n, sms, tr);
  // Occupancy probe: the resident budget admits far more warpgroups than Shape<> currently asks for.
  // RG=5 at C=256 is 231,472 B and 20 warps/SM against the shipped RG=3's 12 - if it is still exact
  // and does not spill, Shape<> is leaving occupancy on the table.
  bad += exactE8<256, 256, 4, 1>(n, sms, 0);
  bad += exactE8<256, 256, 5, 1>(n, sms, 0);
  // C=384: 231,960 B at RG=2. If this works, Mol-1 (320, padded to 384) needs NO streamed ring.
  bad += exactE8<384, 384, 2, 1>(n, sms, 0);
  // Every shape the launcher can now select. Wd = heads * D, so C=256 can arrive with any of these;
  // none of them ships without passing here first.
  printf("\n-- launcher shapes (C, Wd, RG, STG) --\n");
  bad += exactE8<256, 128, 5, 1>(n, sms, 0);
  bad += exactE8<256, 384, 3, 1>(n, sms, 0);
  bad += exactE8<256, 512, 2, 1>(n, sms, 0);
  // Column-blocked weight (WRES=false): the weight term becomes C*128*EB instead of C*Wd*EB, which
  // is what reaches OpenDDE's 512. Must reproduce the resident result exactly - same arithmetic,
  // only the residency of the weight differs.
  printf("\n-- column-blocked weight (WRES=false) --\n");
  // Blocked costs RG copies of a 128-column block, so it only saves where RG*128 < C. At C=256 with
  // RG=2 the two modes cost the same, which makes it the clean equivalence check: same arithmetic,
  // weight resident vs re-read per block.
  bad += exactE8<256, 256, 2, 1, true >(n, sms, 0);
  bad += exactE8<256, 256, 2, 1, false>(n, sms, 0);
  bad += exactE8<512, 512, 1, 1, false>(n, sms, 0);   // OpenDDE's width, unreachable when resident
  // Mol-1's width. 448 = 3*128 + 64, so the top k slab and the last output block are each half
  // padding: the weight and gathered loads past 448 zero-fill, the stores past 448 are dropped,
  // and the top slab's dead k-steps are not emitted at all (LayW::KHALF). The reference here is
  // exact integer arithmetic over the REAL 448, so it fails if any of those three is wrong.
  bad += exactE8<320, 320, 2, 1, true >(n, sms, 0);

  // SHARED weight block (WBUF=1): one 128-column block for the whole CTA instead of one per
  // warpgroup. Same arithmetic and the same reference - only who holds the bytes changes - so a
  // mismatch here is the lockstep column loop or the dry trailing warpgroup, not the math.
  // Measured SMEM, which is also the point: 256/RG2 100,384  320/RG4 215,600  448/RG3 216,104.
  printf("\n-- shared weight block (WBUF=1) --\n");
  bad += exactE8<256, 256, 2, 1, false, 1>(n, sms, 0);
  bad += exactE8<256, 256, 3, 1, false, 1>(n, sms, 0);
  bad += exactE8<320, 320, 4, 1, false, 1>(n, sms, 0);   // 8 -> 16 warps/SM, the one that matters
  bad += exactE8<384, 384, 4, 1, false, 1>(n, sms, 0);   // identical layout to 320
  bad += exactE8<448, 448, 3, 1, false, 1>(n, sms, 0);   // no resident form exists at this width
  bad += exactE8<512, 512, 3, 1, false, 1>(n, sms, 0);
  // The dry trailing warpgroup: a tile count that does not divide across the warpgroups, so at
  // least one runs with no rows of its own and must still arrive at every CTA-wide barrier.
  bad += exactE8<320, 320, 4, 1, false, 1>(n + 64, sms, 0);
  bad += exactE8<448, 448, 3, 1, false, 1>(n + 64, sms, 0);   // Mol-1's dominant width, padded to 384
  bad += exactE8<448, 448, 1, 1, false>(n, sms, 0);
  // TRANSPOSED OUTPUT AT THE WIDE SHAPES. tr == 1 was exercised at 256/256/RG3 and nowhere else,
  // which left the widths that matter untested in the one mode the gin fusion needs.
  //
  // Why it matters beyond coverage: with tr == 1 the pair box is {64, 1, 64} and the store's
  // coordinates are (channel, a0+ar, b0), so a tile owns 64 consecutive i at ONE j -- which is
  // exactly the tile the packed column gin consumes (ginw90many.cuh:151-168, src = tok*n + prow),
  // while the gathered read stays consecutive. The fan-out from producer tile to consumer tile is
  // 1 rather than 64 (af3/test_gin_store.py) with no strided read at all. If these are exact, the
  // producer can hand the gin a whole tile at the wide widths, and it is already written.
  //
  // Adding cases only. No reference arithmetic is touched: exactE8's tr branch computes
  // rt = (r % n)*n + r/n for the comparison and that line is unchanged.
  printf("\n-- transposed output (tr=1) at the wide shapes --\n");
  bad += exactE8<320, 320, 4, 1, false, 1>(n, sms, 1);
  bad += exactE8<384, 384, 4, 1, false, 1>(n, sms, 1);
  bad += exactE8<448, 448, 3, 1, false, 1>(n, sms, 1);
  bad += exactE8<512, 512, 3, 1, false, 1>(n, sms, 1);
  bad += exactE8<320, 320, 2, 1, true >(n, sms, 1);       // resident weights, the other holder
  bad += exactE8<384, 384, 2, 1, true >(n, sms, 1);
  bad += exactE8<320, 320, 4, 1, false, 1>(n + 64, sms, 1);   // and with a dry trailing warpgroup
  bad += exactE8<448, 448, 3, 1, false, 1>(n + 64, sms, 1);

  // WARP's asymmetric placement case (#8126353394): where does ONE value actually land?
  // The eight cases above cannot answer that -- exactE8's reference transposes with the kernel.
  printf("\n-- absolute placement: one nonzero at (i=1, j=65), identity W, zero residual --\n");
  for (int tr = 0; tr < 2; ++tr) bad += placementE8<320, 320, 4, 1, false, 1>(n, sms, tr);
  for (int tr = 0; tr < 2; ++tr) bad += placementE8<448, 448, 3, 1, false, 1>(n, sms, tr);
  for (int tr = 0; tr < 2; ++tr) bad += placementE8<256, 256, 3, 1>(n, sms, tr);

  printf("\n-- split ring: one slab a stage, a barrier each (WBUF == KSP) --\n");
  bad += exactE8<256, 256, 3, 1, false, 2, 2>(n, sms, 0);
  bad += exactE8<448, 448, 3, 1, false, 4, 4>(n, sms, 0);
  bad += exactE8<512, 512, 3, 1, false, 4, 4>(n, sms, 0);
  bad += exactE8<448, 448, 3, 1, false, 4, 4>(n + 64, sms, 0);
  bad += exactE8<512, 512, 2, 1, false, 2, 2>(n, sms, 0);

  // Boustrophedon. The reversal only pays from the SECOND row tile a CTA runs, so a grid wide
  // enough to give every CTA a single tile would pass these vacuously - the small sms below is
  // the point of the cases, not an accident. At n=128 the tile count is n*ceil(n/64) = 256, so
  // sms=4 with RG=3 gives a stride of 12 and 22 iterations a CTA: 21 tile boundaries, each one a
  // reuse, and the odd iterations walk the column blocks backwards.
  printf("\n-- boustrophedon: reversed column walk, weight reused across the tile boundary --\n");
  bad += exactE8<320, 320, 4, 1, false, 1, 1, true>(n, 4, 0);
  bad += exactE8<448, 448, 3, 1, false, 4, 4, true>(n, 4, 0);
  bad += exactE8<512, 512, 3, 1, false, 4, 4, true>(n, 4, 0);
  bad += exactE8<320, 320, 4, 1, false, 1, 1, true>(n + 64, 4, 0);   // + a dry trailing warpgroup
  bad += exactE8<448, 448, 3, 1, false, 4, 4, true>(n + 64, 4, 0);
  bad += exactE8<448, 448, 3, 1, false, 4, 4, true>(n, 4, 1);        // + the transposed store
  bad += exactE8<320, 320, 4, 1, false, 1, 1, true>(n, 1, 0);        // one CTA, many reuses
  // the same shapes with the walk NOT reversed, same small grid: isolates the reversal itself
  bad += exactE8<320, 320, 4, 1, false, 1, 1, false>(n, 4, 0);
  bad += exactE8<448, 448, 3, 1, false, 4, 4, false>(n, 4, 0);

  // Undivergent MMA: a dry warpgroup runs the wgmma too and drops the result. The cases that
  // matter are the ones with a dry warpgroup (n + 64) and a small grid, since that is the only
  // time a warpgroup is dry at all.
  printf("\n-- undivergent MMA: every warpgroup multiplies, dry ones included --\n");
  bad += exactE8<448, 448, 3, 1, false, 4, 4, false, true>(n, 4, 0);
  bad += exactE8<448, 448, 3, 1, false, 4, 4, false, true>(n + 64, 4, 0);
  bad += exactE8<448, 448, 3, 1, false, 4, 4, true,  true>(n + 64, 4, 0);
  bad += exactE8<448, 448, 3, 1, false, 4, 4, true,  true>(n, 4, 1);
  bad += exactE8<512, 512, 3, 1, false, 4, 4, true,  true>(n + 64, 4, 0);

  // KITE's final-round coverage (issue 5 #8103065911). The cases above do exercise a dry
  // warpgroup, but NOT the parity production ends on. For a whole 448 launch at RG=3 on 132 SMs
  // the last round holding inactive warpgroups is k = floor((tiles-1)/(3*G)): n=800 gives k=26
  // with two live groups and n=1000 gives k=40 with one, and BOTH re-wait panel 0 on parity 0.
  // At the test grid G=4 the n=64 and n=128 cases end at k=5 and k=21, both one live group on
  // panel 3, parity 1 - the other parity. These two one-CTA cases end at k=20 with one and two
  // live groups and so reach the parity a real launch ends on; four first-round fills and three
  // a round after make the retained wait parity (3*k)&1.
  printf("\n-- final-round parity a whole launch ends on (KITE #8103065911) --\n");
  bad += exactE8<448, 448, 3, 1, false, 4, 4, true, true>(61, 1, 0);
  bad += exactE8<448, 448, 3, 1, false, 4, 4, true, true>(62, 1, 0);
  bad += exactE8<448, 448, 3, 1, false, 4, 4, false, true>(61, 1, 0);
  bad += exactE8<448, 448, 3, 1, false, 4, 4, false, true>(62, 1, 0);

  // The 3-way ring at 320. KSL is 3 at this width, so this is the ONLY split it can take:
  // KSP must divide the slab count and must be in the expanded set, and 2 and 4 fail the first.
  // Small grids on purpose - a ring only shows across tile boundaries a CTA actually crosses.
  printf("\n-- 320, three-way ring (KSP == KSL == 3) --\n");
  bad += exactE8<320, 320, 4, 1, false, 3, 3, false, false>(n, sms, 0);
  bad += exactE8<320, 320, 4, 1, false, 3, 3, false, true>(n, sms, 0);
  bad += exactE8<320, 320, 4, 1, false, 3, 3, false, false>(n, 4, 0);
  bad += exactE8<320, 320, 4, 1, false, 3, 3, false, true>(n, 4, 0);
  bad += exactE8<320, 320, 4, 1, false, 3, 3, false, true>(n + 64, 4, 0);   // dry trailing warpgroup
  bad += exactE8<320, 320, 4, 1, false, 3, 3, false, true>(n, 4, 1);        // transposed store
  bad += exactE8<320, 320, 4, 1, false, 3, 3, false, true>(61, 1, 0);       // production end parity
  bad += exactE8<320, 320, 4, 1, false, 3, 3, false, true>(62, 1, 0);

  // 384 is OpenDDE (heads=12, D=32), the one wide model that passes the caller's D == 32 head
  // gate but is not yet in its width list. goutw90.cuh:64 states 320 and 384 pad to the same
  // WDP and CP and are byte-identical layouts; checked here rather than taken on the comment's
  // word. At e4m3, 384 gives WDP = 384, CP = 384, KSL = 3 - the same three slabs 320 gets - so
  // the KSP = 3 ring is the same ring, and the only layout difference is the C * 4 bias array:
  // 215,552 B against 320's 215,296, a 256-byte gap. If this block is exact, OpenDDE inherits
  // the 320 result with no new kernel.
  printf("\n-- 384 (OpenDDE), three-way ring: the 320 layout at a wider C --\n");
  bad += exactE8<384, 384, 4, 1, false, 3, 3, false, false>(n, sms, 0);
  bad += exactE8<384, 384, 4, 1, false, 3, 3, false, true>(n, sms, 0);
  bad += exactE8<384, 384, 4, 1, false, 3, 3, false, false>(n, 4, 0);
  bad += exactE8<384, 384, 4, 1, false, 3, 3, false, true>(n, 4, 0);
  bad += exactE8<384, 384, 4, 1, false, 3, 3, false, true>(n + 64, 4, 0);   // dry trailing warpgroup
  bad += exactE8<384, 384, 4, 1, false, 3, 3, false, true>(n, 4, 1);        // transposed store
  bad += exactE8<384, 384, 4, 1, false, 3, 3, false, true>(61, 1, 0);       // production end parity
  bad += exactE8<384, 384, 4, 1, false, 3, 3, false, true>(62, 1, 0);

  // The 512 arm goutw90_tu.cu now dispatches (OpenDDE-v2, IntelliFold-2). The cases above cover
  // 512 at WBUF=1, at KSP=2, at KSP=4 with NDIV=0, and at KSP=4 with BOUS=1 and NDIV=1 - every
  // combination EXCEPT the one the launcher actually selects, BOUS=0 with NDIV=1. That gap was
  // harmless while no 512 arm shipped. It is not harmless now, so it is closed here, with the
  // same situations the 448 and 320 rings are held to.
  printf("\n-- 512 (OpenDDE-v2, IntelliFold-2): the arm the launcher selects --\n");
  bad += exactE8<512, 512, 3, 1, false, 4, 4, false, true>(n, sms, 0);
  bad += exactE8<512, 512, 3, 1, false, 4, 4, false, true>(n, 4, 0);
  bad += exactE8<512, 512, 3, 1, false, 4, 4, false, true>(n + 64, 4, 0);   // dry trailing warpgroup
  bad += exactE8<512, 512, 3, 1, false, 4, 4, false, true>(n, 4, 1);        // transposed store
  bad += exactE8<512, 512, 3, 1, false, 4, 4, false, true>(61, 1, 0);       // production end parity
  bad += exactE8<512, 512, 3, 1, false, 4, 4, false, true>(62, 1, 0);

  printf("\n-- the fused transition, exact through the e4m3 quantisation --\n");
  // C=128 FIRST, and not as an afterthought. At 128 the row is ONE m64n128 block, so NBLK == 1 and
  // the flattening of nb across column blocks - the one piece of the A-operand packing I invented
  // rather than copied from gout90 - is not exercised at all. If 128 passes and 256 fails, the
  // flattening is the bug; if both pass with the same packE8K permutation, it is not.
  bad += exactTrans<128, 128, 3, 1, 3>(64, sms, 0);
  bad += exactTrans<128, 128, 3, 1, 3>(64, sms, 1);
  // C=320, Mol-1's dominant width: NBLK = 3 over a PADDED CP = 384, the streamed weight ring, and
  // KITE's 8 rows. Across the four cases 512 taps read up channels >= 256 and 256 outputs land in
  // the last PARTIAL block, so this is the case that exercises the padding (8078702843).
  bad += exactTrans<320, 320, 1, 1, 3, false>(64, sms, 0);
  bad += exactTrans<320, 320, 1, 1, 3, false>(64, sms, 1);
  bad += exactTrans<256, 256, 2, 1, 3>(64, sms, 0);   // KITE: zero mean, eps 0, 1024 signatures
  bad += exactTrans<256, 256, 2, 1, 3>(64, sms, 1);   // WARP: nonzero mean, eps 3 - catches a skipped centring
  // GENIE 2026-12-26: the SHIPPING C=256 config - NSLOT = RG*KC = 4 with the ring aliased across
  // both dead pair tiles. Added, not substituted: the NSLOT=3 cases above stay exactly as they
  // were, so a failure here is the new ring and a failure there is the relayout underneath it.
  bad += exactTrans<256, 256, 2, 1, 4, true, true>(64, sms, 0);
  bad += exactTrans<256, 256, 2, 1, 4, true, true>(64, sms, 1);
  // nIter > 1 is what re-arms the ring between tile rows, and at n=64 with the full grid every
  // warpgroup gets nIter == 1, so a stale mbarrier phase could never show. nIter is set by the
  // GRID, not by n: shrinking sms to 8 gives stride 16 over 64 tiles, i.e. nIter == 4, at n=64's
  // host-reference cost rather than n=192's nine times that. Both depths, to isolate the re-arm.
  bad += exactTrans<256, 256, 2, 1, 3>(64, 8, 1);
  bad += exactTrans<256, 256, 2, 1, 4, true, true>(64, 8, 0);
  bad += exactTrans<256, 256, 2, 1, 4, true, true>(64, 8, 1);
  // WARP 8120904507: the two 320 cases above both run n=64 on the full SM count, so every CTA
  // takes exactly one tile and no CTA ever re-enters. That leaves persistent reuse and the
  // partial-tile edge untested at the ONE width where the producer warpgroup holds all three
  // slots. sms=8 forces nIter > 1 at 320; n=65 puts a single row in a partial tile. Both are
  // cheap, and either failing locates the bug in the kernel before any fold-level bisect.
  bad += exactTrans<320, 320, 1, 1, 3, false>(64, 8, 0);
  bad += exactTrans<320, 320, 1, 1, 3, false>(64, 8, 1);
  bad += exactTrans<320, 320, 1, 1, 3, false>(65, sms, 0);
  bad += exactTrans<320, 320, 1, 1, 3, false>(65, 8, 1);
  // GENIE 2026-12-27: the two deeper 320 rings now reachable at runtime as LF_T320 1 and 2. The
  // shipping arm has ZERO groups of lookahead because NSLOT == NBLK == 3; these alias the ring
  // into the dead pair tiles, which is a layout the 320 width has never run. Aliasing is where a
  // depth change can go wrong - the ring now overlaps bytes the epilogue writes - so each arm gets
  // both probes, the re-arm (sms=8) and the partial tile (n=65) before it is timed, not after.
  // Arm 1, the DEPTH control KITE and WARP both asked for: six slots with the layout otherwise
  // unchanged, so a timing delta against 3/false is depth and nothing else.
  bad += exactTrans<320, 320, 1, 1, 6, false, false>(64, sms, 0);
  bad += exactTrans<320, 320, 1, 1, 6, false, false>(64, sms, 1);
  bad += exactTrans<320, 320, 1, 1, 6, false, false>(64, 8, 1);
  bad += exactTrans<320, 320, 1, 1, 6, false, false>(65, sms, 0);
  // Arms 2 and 3 add the aliasing on top.
  bad += exactTrans<320, 320, 1, 1, 6, false, true>(64, sms, 0);
  bad += exactTrans<320, 320, 1, 1, 6, false, true>(64, sms, 1);
  bad += exactTrans<320, 320, 1, 1, 6, false, true>(64, 8, 1);
  bad += exactTrans<320, 320, 1, 1, 6, false, true>(65, sms, 0);
  bad += exactTrans<320, 320, 1, 1, 8, false, true>(64, sms, 0);
  bad += exactTrans<320, 320, 1, 1, 8, false, true>(64, sms, 1);
  bad += exactTrans<320, 320, 1, 1, 8, false, true>(64, 8, 1);
  bad += exactTrans<320, 320, 1, 1, 8, false, true>(65, sms, 0);
  printf("\n-- transpose consistency (no host reference involved) --\n");
  bad += transposeConsistent<half, 128, 128, 3, 2>(n, sms);
  bad += transposeConsistent<half, 256, 256, 2, 1>(n, sms);
  bad += transposeConsistent<__nv_bfloat16, 128, 128, 3, 2>(n, sms);
  bad += transposeConsistent<__nv_bfloat16, 256, 256, 2, 1>(n, sms);
  bad += transposeConsistent<__nv_fp8_e4m3, 128, 128, 3, 2>(n, sms);
  bad += transposeConsistent<__nv_fp8_e4m3, 256, 256, 3, 1>(n, sms);
  bad += transposeConsistent<__nv_fp8_e4m3, 320, 320, 2, 1, true >(n, sms);
  bad += transposeConsistent<__nv_fp8_e4m3, 448, 448, 1, 1, false>(n, sms);
  printf(bad ? "\nDEFECT\n" : "\nall exact\n");
  return bad ? 1 : 0;
}
