// The wide gout -> column gin fusion against the two kernels it replaces.
//
//   reference: goutw90K row pass (flat rows), then ginw90ManyK<PACK> column pass on its output
//   fused:     goutw90K<GIN> on column tiles, which writes the same pair AND the column gin
//
// The pair must agree BIT FOR BIT: the retile changes which tile an element is in, not the chain
// that computes it. The gin outputs are not expected to: the fused A operand is centred per 128-
// channel block and scaled per block, where ManyK quantises 16 * LN(x) whole, so the e4m3 bytes
// can differ by a code. This prints the distribution, which is the honest comparison.
//
//   nvcc -std=c++17 -arch=sm_90a -O2 --default-stream per-thread af3/test_gingout.cu -o tgg -ldl -lcuda
#include <vector>
#include <cmath>
#include <algorithm>
#include "src/goutw90_tu.cu"
#include "src/ginw90_tu.cu"

static uint64_t S = 7;
static float rnd() { S = S * 6364136223846793005ull + 1442695040888963407ull; return (float)((S >> 40) / 16777216.0 - 0.5); }
#define CK(x) do { cudaError_t e_ = (x); if (e_) { printf("CUDA %s at %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

static float e4f(uint8_t b) { __nv_fp8_e4m3 e; e.__x = b; return (float)e; }

template <int C, int RG, bool BOUS>
static int run(int n, int sms) {
  constexpr int WD = C, NQ = 4 * C, heads = C / 32, WBUF = 3, KSP = 3, GNSLOT = 4;
  using LG = goutw90::LayWG<__nv_fp8_e4m3, C, WD, 64, RG, 1, GNSLOT, false, WBUF, KSP>;
  using L = goutw90::LayW<__nv_fp8_e4m3, C, WD, 64, RG, 1, false, WBUF, KSP>;
  const size_t N = n, rows = N * N, KT = (N + 63) / 64;
  const int stride = (n + 7) & ~7;
  printf("C=%d RG=%d BOUS=%d n=%d  smem fused %d (gout alone %d)  MAXNREG %d\n", C, RG, (int)BOUS, n, LG::SMEM, L::SMEM, LG::MAXNREG);

  // ---- inputs. The pair rows carry a per-row offset so the centring has something to remove,
  // and one block of channels a larger scale than the rest so the per-block scale is exercised.
  std::vector<__nv_bfloat16> hp(rows * C);
  for (size_t r = 0; r < rows; ++r) {
    const float off = 3.f * rnd(), big = (r % 7 == 0) ? 20.f : 1.f;
    for (int c = 0; c < C; ++c) hp[r * C + c] = __float2bfloat16(off + (c < 128 ? big : 1.f) * 2.f * rnd());
  }
  std::vector<__nv_fp8_e4m3> hx(rows * WD), hw((size_t)C * WD);
  for (auto& v : hx) v = __nv_fp8_e4m3(4.f * rnd());
  for (auto& v : hw) v = __nv_fp8_e4m3(4.f * rnd());
  std::vector<float> hob(C), hgm(C), hbt(C), hqb(C);
  for (int c = 0; c < C; ++c) { hob[c] = 0.1f * rnd(); hgm[c] = 1.f + 0.6f * rnd(); hbt[c] = 0.3f * rnd(); hqb[c] = rnd(); }
  std::vector<half> hWq((size_t)C * NQ), hWb((size_t)C * heads);
  for (auto& v : hWq) v = __float2half(0.12f * rnd());
  for (auto& v : hWb) v = __float2half(0.12f * rnd());

  __nv_fp8_e4m3 *x, *w; float *ob, *gm, *bt, *qb, *hb; __nv_bfloat16 *pr0, *pr1; half *Wq, *Wb, *bias[2];
  uint8_t *w8, *out[2]; unsigned* mx;
  const size_t qg = (rows * 2 * C + 1023) & ~(size_t)1023, kv = ((N + 3) / 4) * KT * heads * 16384, outB = qg + kv;
  const size_t nbias = (size_t)heads * N * stride, eQ = (size_t)NQ * C;
  CK(cudaMalloc(&x, hx.size())); CK(cudaMalloc(&w, hw.size()));
  CK(cudaMalloc(&ob, C * 4)); CK(cudaMalloc(&gm, C * 4)); CK(cudaMalloc(&bt, C * 4)); CK(cudaMalloc(&qb, C * 4));
  CK(cudaMalloc(&pr0, rows * C * 2)); CK(cudaMalloc(&pr1, rows * C * 2));
  CK(cudaMalloc(&Wq, hWq.size() * 2)); CK(cudaMalloc(&Wb, hWb.size() * 2));
  CK(cudaMalloc(&w8, eQ + 16 * (size_t)C)); CK(cudaMalloc(&mx, 8)); CK(cudaMalloc(&hb, (size_t)(NQ + 16) * (L::NBLK + 1) * 4));
  for (int i = 0; i < 2; ++i) { CK(cudaMalloc(&out[i], outB)); CK(cudaMalloc(&bias[i], nbias * 2)); CK(cudaMemset(out[i], 0x5a, outB)); CK(cudaMemset(bias[i], 0x5a, nbias * 2)); }
  CK(cudaMemcpy(x, hx.data(), hx.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(w, hw.data(), hw.size(), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(ob, hob.data(), C * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(gm, hgm.data(), C * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(bt, hbt.data(), C * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(qb, hqb.data(), C * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(pr0, hp.data(), rows * C * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(pr1, hp.data(), rows * C * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(Wq, hWq.data(), hWq.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(Wb, hWb.data(), hWb.size() * 2, cudaMemcpyHostToDevice));
  cudaStream_t st = cudaStreamPerThread;
  CK(cudaMemset(mx, 0, 8)); CK(cudaMemset(w8 + eQ, 0, 16 * (size_t)C));
  ginw90::launchPackE4TU(Wq, Wb, w8, mx, C, NQ, heads, C, eQ, eQ, true, st);
  goutw90::launchGinHB(w8, NQ + 16, C, gm, bt, hb, st);
  CK(cudaStreamSynchronize(st));

  auto m3 = [](CUtensorMapDataType t, void* p, std::array<uint64_t, 3> d, std::array<uint64_t, 2> s, std::array<uint32_t, 3> b, CUtensorMapSwizzle z) {
    return lf_tu::makeMap3(t, p, d, s, b, z);
  };
  const float qs = 0.17f * 1.4426950408889634f;
  // ---- the column gin's maps, exactly as ginw90::run builds them for the packed column pass
  auto ginMaps = [&](uint8_t* o, CUtensorMap& tw, CUtensorMap& twb, CUtensorMap& to8, CUtensorMap& tvt) {
    tw  = m3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w8, {(uint64_t)C, (uint64_t)NQ, 1}, {(uint64_t)C, (uint64_t)NQ * C}, {128, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    twb = m3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w8 + eQ, {(uint64_t)C, 16ULL, 1}, {(uint64_t)C, (uint64_t)16 * C}, {128, 16, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    to8 = m3(CU_TENSOR_MAP_DATA_TYPE_UINT8, o, {(uint64_t)(2 * C), N, N}, {(uint64_t)(2 * C), N * 2 * C}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_64B);
    tvt = m3(CU_TENSOR_MAP_DATA_TYPE_UINT32, o + qg + 8192, {512, 4, (uint64_t)((N + 3) / 4) * KT * heads}, {2048, 16384}, {128, 4, 2}, CU_TENSOR_MAP_SWIZZLE_NONE);
  };

  // ---- reference: row gout, then packed column gin
  auto gk0 = goutw90::goutw90K<__nv_fp8_e4m3, C, WD, 64, RG, 1, false, WBUF, KSP, BOUS, true, false, false>;
  goutw90::Params p0{};
  p0.mx = m3(CU_TENSOR_MAP_DATA_TYPE_UINT8, x, {(uint64_t)WD, rows, 1}, {(uint64_t)WD, rows * WD}, {128, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p0.mp = m3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pr0, {(uint64_t)C, N, N}, {(uint64_t)C * 2, N * C * 2}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p0.mw = m3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w, {(uint64_t)WD, (uint64_t)C, 1}, {(uint64_t)WD, (uint64_t)C * WD}, {128, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p0.ob = ob; p0.n = n; p0.a0 = 0; p0.tilesRow = (n + 63) / 64; p0.tiles = n * p0.tilesRow; p0.tr = false; p0.alpha = 0.25f;
  CK(cudaFuncSetAttribute(gk0, cudaFuncAttributeMaxDynamicSharedMemorySize, L::SMEM));
  const unsigned grid0 = (unsigned)std::min((p0.tiles + RG - 1) / RG, sms);
  ginw90::Params gp{};
  ginMaps(out[0], gp.tm_w, gp.tm_wb, gp.tm_o8, gp.tm_vt);
  gp.pair = pr0; gp.gamma = gm; gp.beta = bt; gp.qb = qb; gp.bias = bias[0];
  gp.mxQBits = mx; gp.mxBBits = mx + 1; gp.qScaleLog2e = qs; gp.vs = 0.25f;
  gp.q0 = 0; gp.rows = rows; gp.n = n; gp.heads = heads; gp.stride = stride; gp.tr = true; gp.swap = true;
  gp.kvPack = out[0] + qg; gp.tiles = (int)((N * KT + 1) / 2); gp.wRows = (size_t)gp.tiles * ginw90::BM;
  const unsigned gridG = (unsigned)std::min((int)((n * KT + 2) / 3), sms);

  // ---- fused
  auto gk1 = goutw90::goutw90K<__nv_fp8_e4m3, C, WD, 64, RG, 1, false, WBUF, KSP, BOUS, true, true, true, GNSLOT>;
  goutw90::Params p1 = p0;
  p1.mx = m3(CU_TENSOR_MAP_DATA_TYPE_UINT8, x, {(uint64_t)WD, N, N}, {(uint64_t)WD, N * WD}, {128, 1, 64}, CU_TENSOR_MAP_SWIZZLE_128B);
  p1.mp = m3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pr1, {(uint64_t)C, N, N}, {(uint64_t)C * 2, N * C * 2}, {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_128B);
  p1.tr = true; p1.colTile = true; p1.gg = gm;
  ginMaps(out[1], p1.gi.tm_w, p1.gi.tm_wb, p1.gi.tm_o8, p1.gi.tm_vt);
  p1.gi.kvPack = out[1] + qg; p1.gi.qb = qb; p1.gi.bias = bias[1]; p1.gi.hb = hb;
  p1.gi.mxQBits = mx; p1.gi.mxBBits = mx + 1; p1.gi.qScaleLog2e = qs; p1.gi.heads = heads; p1.gi.stride = stride; p1.gi.swap = true;
  CK(cudaFuncSetAttribute(gk1, cudaFuncAttributeMaxDynamicSharedMemorySize, LG::SMEM));

  // one of each for correctness, then timed repeats on fresh pair copies
  gk0<<<grid0, L::NTHR, L::SMEM, st>>>(p0);
  CK(cudaGetLastError());
  ginw90::launchE4_ManyTU(C, gridG, true, gp, st);
  CK(cudaGetLastError());
  gk1<<<grid0, LG::NTHR, LG::SMEM, st>>>(p1);
  CK(cudaGetLastError());
  if (cudaError_t e = cudaStreamSynchronize(st)) { printf("  CUDA %s\n", cudaGetErrorString(e)); return 1; }

  int bad = 0;
  {  // pair: bit for bit
    std::vector<uint16_t> a(rows * C), b(rows * C);
    CK(cudaMemcpy(a.data(), pr0, rows * C * 2, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b.data(), pr1, rows * C * 2, cudaMemcpyDeviceToHost));
    size_t d = 0, first = 0; for (size_t i = 0; i < a.size(); ++i) if (a[i] != b[i]) { if (!d) first = i; ++d; }
    printf("  pair     differing %zu of %zu%s", d, a.size(), d ? "" : "  EXACT\n");
    if (d) printf("  first at row %zu col %zu  <-- BUG\n", first / C, first % C);
    bad |= d != 0;
  }
  auto cmp8 = [&](const char* name, size_t off, size_t len) {
    std::vector<uint8_t> a(len), b(len);
    CK(cudaMemcpy(a.data(), out[0] + off, len, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b.data(), out[1] + off, len, cudaMemcpyDeviceToHost));
    size_t same = 0, one = 0, two = 0, more = 0, sign = 0, untouched = 0; double se = 0, sr = 0; float worst = 0; size_t wi = 0;
    for (size_t i = 0; i < len; ++i) {
      if (a[i] == 0x5a && b[i] == 0x5a) { ++untouched; continue; }
      const float fa = e4f(a[i]), fb = e4f(b[i]);
      se += (double)(fa - fb) * (fa - fb); sr += (double)fa * fa;
      if (a[i] == b[i]) { ++same; continue; }
      if ((a[i] ^ b[i]) & 0x80) { if (fa != 0.f || fb != 0.f) ++sign; else ++same; continue; }
      const int dc = std::abs((int)(a[i] & 0x7f) - (int)(b[i] & 0x7f));
      (dc == 1 ? one : dc == 2 ? two : more)++;
      if (std::fabs(fa - fb) > worst) { worst = std::fabs(fa - fb); wi = i; }
    }
    const size_t tot = len - untouched;
    printf("  %-8s %9zu bytes: same %.3f%%  1 code %.3f%%  2 codes %.4f%%  more %.4f%%  sign %.4f%%  rel-rms %.4f  worst %.4g (ref %.4g at %zu)\n",
           name, tot, 100.0 * same / tot, 100.0 * one / tot, 100.0 * two / tot, 100.0 * more / tot, 100.0 * sign / tot,
           std::sqrt(se / std::max(sr, 1e-30)), worst, e4f(a[wi]), wi);
    // a code in the same direction everywhere would mean a scale bug, not rounding: catch the gross ones
    return (more + sign) * 1000 > tot || std::sqrt(se / std::max(sr, 1e-30)) > 0.05;
  };
  cmp8("Q,G", 0, rows * 2 * C);   // (rounding differs from ManyK by design: judged against the truth below)
  // K and V share each 16 KB block: keys in the first 8 KB, values (tm_vt's base is +8192) in the second
  {
    std::vector<uint8_t> a(kv), b(kv);
    CK(cudaMemcpy(a.data(), out[0] + qg, kv, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b.data(), out[1] + qg, kv, cudaMemcpyDeviceToHost));
    for (int part = 0; part < 2; ++part) {
      double se = 0, sr = 0; size_t same = 0, cnt = 0, sign = 0;
      for (size_t i = 0; i < kv; ++i) {
        if (((i % 16384) >= 8192) != (part == 1)) continue;
        if (a[i] == 0x5a && b[i] == 0x5a) continue;
        const float fa = e4f(a[i]), fb = e4f(b[i]); ++cnt;
        se += (double)(fa - fb) * (fa - fb); sr += (double)fa * fa; same += a[i] == b[i];
        sign += ((a[i] ^ b[i]) & 0x80) && fa != 0.f && fb != 0.f;
      }
      printf("  %-8s %9zu bytes: same %.3f%%  sign %.4f%%  rel-rms %.4f\n", part ? "V" : "K", cnt, 100.0 * same / cnt, 100.0 * sign / cnt, std::sqrt(se / std::max(sr, 1e-30)));
      if (n % 64 == 0) bad |= std::sqrt(se / std::max(sr, 1e-30)) > 0.08;   // (else padded keys differ, and are masked)
    }
  }
  // The true answer on a sample: LayerNorm in double from the (bit-exact) pair, the f16 weights,
  // and the epilogue's own scales. Q = P * qs / 4, G = 16 (P + qb), bias = P_b * log2(e).
  {
    std::vector<__nv_bfloat16> hpr(rows * C);
    CK(cudaMemcpy(hpr.data(), pr0, rows * C * 2, cudaMemcpyDeviceToHost));
    std::vector<uint8_t> o0(rows * 2 * C), o1(rows * 2 * C);
    CK(cudaMemcpy(o0.data(), out[0], o0.size(), cudaMemcpyDeviceToHost)); CK(cudaMemcpy(o1.data(), out[1], o1.size(), cudaMemcpyDeviceToHost));
    std::vector<half> b0v(nbias), b1v(nbias);
    CK(cudaMemcpy(b0v.data(), bias[0], nbias * 2, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b1v.data(), bias[1], nbias * 2, cudaMemcpyDeviceToHost));
    double eq[2] = {0, 0}, eg[2] = {0, 0}, eb[2] = {0, 0}, rq = 0, rg = 0, rb = 0;
    std::vector<double> y(C);
    for (int smp = 0; smp < 4000; ++smp) {
      const size_t i = (size_t)((rnd() + 0.5f) * n) % N, j = (size_t)((rnd() + 0.5f) * n) % N;
      const __nv_bfloat16* xr = &hpr[(i * N + j) * C];
      double mu = 0, var = 0;
      for (int c = 0; c < C; ++c) mu += __bfloat162float(xr[c]);
      mu /= C;
      for (int c = 0; c < C; ++c) { const double d = __bfloat162float(xr[c]) - mu; var += d * d; }
      var /= C;
      const double r = 1.0 / std::sqrt(var + 1e-5);
      for (int c = 0; c < C; ++c) y[c] = (__bfloat162float(xr[c]) - mu) * r * hgm[c] + hbt[c];
      const uint8_t* q0 = &o0[(i + N * j) * 2 * C]; const uint8_t* q1 = &o1[(i + N * j) * 2 * C];
      for (int c = 0; c < C; ++c) {
        double pq = 0, pgt = 0;
        for (int kk = 0; kk < C; ++kk) { pq += y[kk] * __half2float(hWq[(size_t)kk * NQ + c]); pgt += y[kk] * __half2float(hWq[(size_t)kk * NQ + 3 * C + c]); }
        const double tq = pq * qs * 0.25, tg = 16.0 * (pgt + hqb[c]);
        const double dq0 = e4f(q0[c]) - tq, dq1 = e4f(q1[c]) - tq, dg0 = e4f(q0[C + c]) - tg, dg1 = e4f(q1[C + c]) - tg;
        eq[0] += dq0 * dq0; eq[1] += dq1 * dq1; rq += tq * tq;
        eg[0] += dg0 * dg0; eg[1] += dg1 * dg1; rg += tg * tg;
      }
      for (int h = 0; h < heads; ++h) {
        double pb = 0;
        for (int kk = 0; kk < C; ++kk) pb += y[kk] * __half2float(hWb[(size_t)kk * heads + h]);
        const double tb = pb * 1.4426950408889634;
        const size_t at = ((size_t)h * N + j) * stride + i;     // swap: ii = j, jj = i
        const double d0 = __half2float(b0v[at]) - tb, d1 = __half2float(b1v[at]) - tb;
        eb[0] += d0 * d0; eb[1] += d1 * d1; rb += tb * tb;
      }
    }
    printf("  vs TRUTH (4000 elements)   rel-rms error  unfused / fused:  Q %.4f / %.4f   G %.4f / %.4f   bias %.5f / %.5f\n",
           std::sqrt(eq[0] / rq), std::sqrt(eq[1] / rq), std::sqrt(eg[0] / rg), std::sqrt(eg[1] / rg), std::sqrt(eb[0] / rb), std::sqrt(eb[1] / rb));
    bad |= std::sqrt(eq[1] / rq) > 1.25 * std::sqrt(eq[0] / rq) || std::sqrt(eg[1] / rg) > 1.25 * std::sqrt(eg[0] / rg);
  }
  {
    std::vector<half> a(nbias), b(nbias);
    CK(cudaMemcpy(a.data(), bias[0], nbias * 2, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b.data(), bias[1], nbias * 2, cudaMemcpyDeviceToHost));
    double se = 0, sr = 0; float worst = 0; size_t cnt = 0;
    for (size_t i = 0; i < nbias; ++i) {
      const uint16_t ua = *reinterpret_cast<uint16_t*>(&a[i]), ub = *reinterpret_cast<uint16_t*>(&b[i]);
      if (ua == 0x5a5a && ub == 0x5a5a) continue;
      const float fa = __half2float(a[i]), fb = __half2float(b[i]);
      se += (double)(fa - fb) * (fa - fb); sr += (double)fa * fa; worst = std::max(worst, std::fabs(fa - fb)); ++cnt;
    }
    const double rr = std::sqrt(se / std::max(sr, 1e-30));
    printf("  bias     %9zu values: rel-rms %.5f  worst %.4g\n", cnt, rr, worst);
    bad |= cnt == 0;
  }
  // timing: 10 of each, median. Parts too: gout alone at this RG and at the shipped RG=4, gin alone.
  using L4 = goutw90::LayW<__nv_fp8_e4m3, C, WD, 64, 4, 1, false, WBUF, KSP>;
  auto gk4 = goutw90::goutw90K<__nv_fp8_e4m3, C, WD, 64, 4, 1, false, WBUF, KSP, BOUS, true, false, false>;
  CK(cudaFuncSetAttribute(gk4, cudaFuncAttributeMaxDynamicSharedMemorySize, L4::SMEM));
  const unsigned grid4 = (unsigned)std::min((p0.tiles + 3) / 4, sms);
  // KITE's layout control: phase A exactly as the fused kernel runs it (column gathers, tr, STATS),
  // with no phase B, so the gathered read and the moments are not charged to the gin
  auto gkc = goutw90::goutw90K<__nv_fp8_e4m3, C, WD, 64, RG, 1, false, WBUF, KSP, BOUS, true, true, false>;
  CK(cudaFuncSetAttribute(gkc, cudaFuncAttributeMaxDynamicSharedMemorySize, L::SMEM));
  goutw90::Params pc = p1;
  cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
  std::vector<float> t0, t1, ta, tb, t4, tc;
  auto tm = [&](std::vector<float>& v, auto&& f) { float ms; CK(cudaEventRecord(e0, st)); f(); CK(cudaEventRecord(e1, st)); CK(cudaEventSynchronize(e1)); cudaEventElapsedTime(&ms, e0, e1); v.push_back(ms); };
  for (int r = 0; r < 11; ++r) {
    tm(t0, [&] { gk0<<<grid0, L::NTHR, L::SMEM, st>>>(p0); ginw90::launchE4_ManyTU(C, gridG, true, gp, st); });
    tm(t1, [&] { gk1<<<grid0, LG::NTHR, LG::SMEM, st>>>(p1); });
    tm(ta, [&] { gk0<<<grid0, L::NTHR, L::SMEM, st>>>(p0); });
    tm(t4, [&] { gk4<<<grid4, L4::NTHR, L4::SMEM, st>>>(p0); });
    tm(tb, [&] { ginw90::launchE4_ManyTU(C, gridG, true, gp, st); });
    tm(tc, [&] { gkc<<<grid0, L::NTHR, L::SMEM, st>>>(pc); });
  }
  for (auto* v : {&t0, &t1, &ta, &tb, &t4, &tc}) std::sort(v->begin(), v->end());
  printf("  time     gout(RG=%d)+gin %.3f ms   fused %.3f ms   %+.1f%%\n", RG, t0[5], t1[5], 100.0 * (t1[5] / t0[5] - 1));
  printf("  parts    gout RG=%d %.3f   gout RG=4 %.3f   gin %.3f   ->  shipped pair %.3f ms, fused vs shipped %+.1f%%\n",
         RG, ta[5], t4[5], tb[5], t4[5] + tb[5], 100.0 * (t1[5] / (t4[5] + tb[5]) - 1));
  printf("  control  gout RG=%d with the fused kernel's gathers, tr, STATS, no GIN: %.3f ms  ->  phase B alone ~%.3f ms (ManyK %.3f)\n", RG, tc[5], t1[5] - tc[5], tb[5]);
  {  // padding must at least be finite: the consumer masks those keys, but 0 * NaN is NaN
    std::vector<uint8_t> b(kv); CK(cudaMemcpy(b.data(), out[1] + qg, kv, cudaMemcpyDeviceToHost));
    size_t nanc = 0; for (auto c : b) nanc += (c & 0x7f) == 0x7f;
    printf("  K,V NaN codes in fused: %zu%s\n", nanc, nanc ? "  <-- BUG" : "");
    bad |= nanc != 0;
  }
  printf("  %s\n", bad ? "FAIL" : "PASS");
  for (int i = 0; i < 2; ++i) { cudaFree(out[i]); cudaFree(bias[i]); }
  cudaFree(x); cudaFree(w); cudaFree(ob); cudaFree(gm); cudaFree(bt); cudaFree(qb); cudaFree(pr0); cudaFree(pr1);
  cudaFree(Wq); cudaFree(Wb); cudaFree(w8); cudaFree(mx); cudaFree(hb);
  return bad;
}

int main(int argc, char** argv) {
  int dev, sms; cudaGetDevice(&dev); cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  int bad = 0;
  const int n = argc > 1 ? atoi(argv[1]) : 200;
  bad += run<320, 2, false>(n, sms);
  bad += run<320, 2, true>(n, sms);
  if (argc <= 2) bad += run<384, 2, false>(n, sms);
  puts(bad ? "FAIL" : "ALL PASS");
  return bad;
}
