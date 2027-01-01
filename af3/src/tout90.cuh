// tout90.cuh - tout90's launchers and host state (the driver's side)
#pragma once
#include "gin90.cuh"
#include "tout90_decl.cuh"
#ifndef LF_TOUT90_TU_SPLIT          // a port without a unit of its own for these kernels (af2, msap, the tests) compiles them here, as before
#include "tout90_kernels.cuh"
#endif
namespace tout90 {

// where it runs: a Hopper card in a build that holds the kernel, a bf16 pair, at least 64 positions a row, no output bias, enough
// tiles to fill the persistent blocks
template <int R = 2, int NST = 2>
inline bool run(bool pair16, const __nv_bfloat16* prod, const float* sc, const float* of, const half* Wout, const half* t2, float* pair, int L, int Lp,
                const float* ob = nullptr) {
  static const bool hopper = hopperKernels();
  if (!hopper || !pair16 || L < h90TriMin() || Lp % 8) return false;
  using LY = Lay<R, NST>;
  const uint64_t plane = (uint64_t)Lp * Lp;
  Params p;
  p.mprod = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 }, { 64, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mt2 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, t2, { (uint64_t)C, plane, 1 }, { (uint64_t)C * 2, plane * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { (uint64_t)C * 2, (uint64_t)L * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(Wout, C, C, wRound16(16)), { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                    { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.gamma = sc; p.beta = of; p.ob = ob; p.L = L; p.Lp = Lp; p.tilesRow = (L + 63) / 64; p.tiles = L * p.tilesRow;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed((tout90K<R, NST>), (size_t)LY::SMEM, "tout90::tout90K"); attr = true; }
  tout90K<R, NST><<<(unsigned)std::min((p.tiles + R - 1) / R, sms), LY::NTHR, LY::SMEM, STREAM>>>(p);
  return true;
}
// made once a (weight, scale) pair and forgotten with the other derived weights (the weights are the model's, never a job's)
inline Folded foldLn(const half* w, const float* g, const float* b, const float* bias0) {
  struct Key { const half* w; const float* g; const float* b; const float* z; int rnd; bool operator<(const Key& o) const {
    return std::tie(w, g, b, z, rnd) < std::tie(o.w, o.g, o.b, o.z, o.rnd); } };
  static LF_TLS std::map<Key, std::pair<half*, float*>> made;       // (one allocation a pair: the weight, then its bias)
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { for (auto& e : made) CK(cudaFreeAsync(e.second.first, STREAM)); made.clear(); });
    hooked = true;
  }
  const int rnd = wRound16(16);
  const Key key{ w, g, b, bias0, rnd };
  auto it = made.find(key);
  if (it != made.end()) return { it->second.first, it->second.second };
  half* t;
  CK(cudaMalloc(&t, (size_t)C * C * 2 + (size_t)C * 4));
  float* bias = reinterpret_cast<float*>(t + C * C);
  // (outside a capture on the fold's stream, else on a stream of its own, waited for: ptc::kMajor's rule)
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  packMark();
  if (cap == cudaStreamCaptureStatusNone) foldLnK<<<C, C, 0, STREAM>>>(w, g, b, bias0, t, bias, rnd);
  else {
    static LF_TLS cudaStream_t side = nullptr;
    if (!side) CK(cudaStreamCreate(&side));
    foldLnK<<<C, C, 0, side>>>(w, g, b, bias0, t, bias, rnd);
    CK(cudaStreamSynchronize(side));
  }
  made[key] = { t, bias };
  return { t, bias };
}

template <int R = 2, int NST = 2>
inline bool runGated(bool pair16, const __nv_bfloat16* prod, const float* gc, const float* bc, const float* gi, const float* bi,
                     const half* Wout, const half* Wg, float* pair, int L, int Lp, const float* ob = nullptr, const float* gb = nullptr);
inline LF_TLS FuseGin FUSE_GIN;
inline LF_TLS FuseGinCol FUSE_GIN_COL;

template <int P8, bool KVRND, bool SH = false>
inline void launchTgb16One(const ParamsTGB16_3& p, int sms, const char* name) {
  constexpr size_t SM = (size_t)LayTGB16_3<P8>::SMEM;
  const unsigned grid = (unsigned)std::min((p.tiles + 2) / 3, sms);
  if constexpr (!SH) {
    if (p.orbitColLive != nullptr) {
      static LF_TLS bool attrSel = false;
      if (!attrSel) { smemAttrNamed((toutGinBoth90K_16_3WG<P8, KVRND, false, true>), SM, name); attrSel = true; }
      trunkPdlLaunch<1>((toutGinBoth90K_16_3WG<P8, KVRND, false, true>), dim3(grid), dim3(384), SM, p);
      return;
    }
  }
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed((toutGinBoth90K_16_3WG<P8, KVRND, SH, false>), SM, name); attr = true; }
  trunkPdlLaunch<1>((toutGinBoth90K_16_3WG<P8, KVRND, SH, false>), dim3(grid), dim3(384), SM, p);
}
// (claude, E8 - above toutg90K: the caller's 8-bit triangle sets E8_WANT around runGated; --approx only, AF3_TOUT_E8=0/1 overrides)
inline LF_TLS bool E8_WANT = false;
inline bool e8RetryOff();   // (pairtrack.cuh, after flash90.cuh: fl90::PV_HACC_OFF - a group run again runs without it)
inline bool e8On() {
  static const bool env = !getenv("AF3_TOUT_E8") || atoi(getenv("AF3_TOUT_E8")) != 0;   // (AF3_TOUT_E8=0: off; it never turns on without --approx)
  return E8_WANT && env && lfmath::allowApprox() && !e8RetryOff();
}
// a folded [128][128] K-major f16 weight -> e4m3, K permuted (toutPackE8K) at 2^e = the largest power of two keeping max|w| 2^e <= 448;
// made once a weight, outside a capture (none made inside one: the f16 form then)
inline E8W e8Weight(const half* w) {
  const int tr = w8TrimE8(2);
  static LF_TLS std::map<std::pair<const half*, int>, E8W> made;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { for (auto& e : made) if (e.second.w) CK(cudaFreeAsync(const_cast<uint8_t*>(e.second.w), STREAM)); made.clear(); });
    hooked = true;
  }
  const auto key = std::make_pair(w, tr);
  auto it = made.find(key);
  if (it != made.end()) return it->second;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  if (cap != cudaStreamCaptureStatusNone) return E8W{};
  unsigned* dmax; uint8_t* buf;
  CK(cudaMalloc(&dmax, 4)); CK(cudaMemsetAsync(dmax, 0, 4, STREAM));
  toutAbsMaxK<<<1, 1024, 0, STREAM>>>(w, C * C, dmax);
  unsigned bits = 0; CK(cudaMemcpyAsync(&bits, dmax, 4, cudaMemcpyDeviceToHost, STREAM)); CK(cudaStreamSynchronize(STREAM));
  CK(cudaFree(dmax));
  float mx; memcpy(&mx, &bits, 4);
  if (!std::isfinite(mx)) return made[key] = E8W{};   // (a non-finite folded weight: this weight stays on the f16 path)
  const int e = mx > 0.f ? (int)std::floor(std::log2(448.f / mx)) : 0;
  if (zs::F16 && (e > 23 || e < -15)) return made[key] = E8W{};   // (#875: the gate's packed constant 2^-(e+1) must be exact in the stream's format; else f16 weights)
  CK(cudaMalloc(&buf, (size_t)C * C));
  packMark();
  toutPackE8K<<<C, C, 0, STREAM>>>(w, buf, std::ldexp(1.f, e), tr);
  return made[key] = E8W{ buf, std::ldexp(1.f, -e) };
}
inline uint32_t bf16x2Pow2(float v) { return zs::pow2x2(v); }   // (a power of two: exact)
inline CUtensorMap e8Map(const uint8_t* w) {
  return tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w, { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C, (uint64_t)C * C }, { 128, 128, 1 },
                    CU_TENSOR_MAP_SWIZZLE_128B);
}
inline LF_TLS ProdP8Cfg PROD_P8;

inline int tgHaccEnv() {
  static const int v = getenv("AF3_TG_HACC") ? atoi(getenv("AF3_TG_HACC")) : 1;
  return v;
}
inline int tgQkv8Env() {
  static const int v = getenv("AF3_TG_QKV8") ? atoi(getenv("AF3_TG_QKV8")) : 1;
  return v;
}
inline int tgQkv8_3wgEnv() {
  static const int v = getenv("AF3_TG_QKV8_3WG") ? atoi(getenv("AF3_TG_QKV8_3WG")) : 1;
  return v;
}
// #692 host weight packer: 32-row group int8 + 512-step greedy row-sum compensation + K-permutation for wgmma.m64n128k32.s32.s8.s8
// Cached once per (wQkvFold, wBFold) pair; outside graph capture on STREAM, else on a side stream.
inline QkvS8W qkvS8Weight(const half* dQkv, const half* dB) {
  static LF_TLS std::map<std::pair<const half*, const half*>, QkvS8W> made;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& e : made) if (e.second.wQkv) CK(cudaFreeAsync(const_cast<int8_t*>(e.second.wQkv), STREAM));
      made.clear();
    });
    hooked = true;
  }
  const std::pair<const half*, const half*> key{ dQkv, dB };
  auto it = made.find(key);
  if (it != made.end()) return it->second;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  static LF_TLS cudaStream_t side = nullptr;
  cudaStream_t strm = STREAM;
  if (cap != cudaStreamCaptureStatusNone) {
    if (!side) CK(cudaStreamCreate(&side));
    strm = side;
  } else {
    CK(cudaStreamSynchronize(STREAM));
  }
  std::vector<half> hQkv(384 * 128), hB(8 * 128);
  CK(cudaMemcpyAsync(hQkv.data(), dQkv, hQkv.size() * 2, cudaMemcpyDeviceToHost, strm));
  CK(cudaMemcpyAsync(hB.data(), dB, hB.size() * 2, cudaMemcpyDeviceToHost, strm));
  CK(cudaStreamSynchronize(strm));
  auto quantRowComp = [](const half* srcRow, double st, int8_t* dstPerm) {
    double v[128], dl[128], S = 0.0;
    int t[128];
    for (int k = 0; k < 128; ++k) {
      v[k] = (double)__half2float(srcRow[k]) / st;
      int qv = (int)std::nearbyint(v[k]);
      if (qv < -127) qv = -127;
      if (qv > 127) qv = 127;
      t[k] = qv;
      dl[k] = (double)qv - v[k];
      S += dl[k];
    }
    const double kD = 128.0 / 127.0, kS = 1.0 / 16.0 - 1.0 / 127.0;
    for (int iter = 0; iter < 512; ++iter) {
      const int dir = S > 0.0 ? -1 : 1;
      double best = 0.0;
      int bk = -1;
      for (int k = 0; k < 128; ++k) {
        const int u = t[k] + dir;
        if (u < -127 || u > 127) continue;
        const double d2 = (double)u - v[k];
        const double nS = S - dl[k] + d2;
        const double dJ = kD * (d2 * d2 - dl[k] * dl[k]) + kS * (nS * nS - S * S);
        if (dJ < best) { best = dJ; bk = k; }
      }
      if (bk < 0) break;
      t[bk] += dir;
      const double d2 = (double)t[bk] - v[bk];
      S += d2 - dl[bk];
      dl[bk] = d2;
    }
    for (int k = 0; k < 128; ++k) {
      const int ch = (k & ~15) + 8 * ((k & 3) >> 1) + 2 * ((k >> 2) & 3) + (k & 1);
      dstPerm[k] = (int8_t)t[ch];
    }
  };
  std::vector<uint8_t> packed(384 * 128 + 8 * 128 + 16 * 4, 0);
  int8_t* pQkv = reinterpret_cast<int8_t*>(packed.data());
  int8_t* pB   = pQkv + 384 * 128;
  float*  pSc  = reinterpret_cast<float*>(packed.data() + 384 * 128 + 8 * 128);
  for (int grp = 0; grp < 12; ++grp) {
    double gmx = 0.0;
    for (int r = 0; r < 32; ++r) {
      const half* row = hQkv.data() + (size_t)(grp * 32 + r) * 128;
      for (int k = 0; k < 128; ++k) {
        const double av = std::fabs((double)__half2float(row[k]));
        if (!std::isfinite(av)) return made[key] = QkvS8W{};
        if (av > gmx) gmx = av;
      }
    }
    const double st = (gmx > 0.0) ? (gmx / 127.0) : 1.0;
    pSc[grp] = (gmx > 0.0) ? (float)st : 0.f;
    for (int r = 0; r < 32; ++r) {
      const int n = grp * 32 + r;
      if (gmx > 0.0) quantRowComp(hQkv.data() + (size_t)n * 128, st, pQkv + (size_t)n * 128);
    }
  }
  for (int r = 0; r < 4; ++r) {
    double rmx = 0.0;
    const half* row = hB.data() + (size_t)r * 128;
    for (int k = 0; k < 128; ++k) {
      const double av = std::fabs((double)__half2float(row[k]));
      if (!std::isfinite(av)) return made[key] = QkvS8W{};
      if (av > rmx) rmx = av;
    }
    const double st = (rmx > 0.0) ? (rmx / 127.0) : 1.0;
    pSc[12 + r] = (rmx > 0.0) ? (float)st : 0.f;
    if (rmx > 0.0) quantRowComp(row, st, pB + (size_t)r * 128);
  }
  uint8_t* dev = nullptr;
  CK(cudaMalloc(&dev, packed.size()));
  CK(cudaMemcpyAsync(dev, packed.data(), packed.size(), cudaMemcpyHostToDevice, strm));
  CK(cudaStreamSynchronize(strm));
  QkvS8W out{ reinterpret_cast<const int8_t*>(dev),
              reinterpret_cast<const int8_t*>(dev + 384 * 128),
              reinterpret_cast<const float*>(dev + 384 * 128 + 8 * 128) };
  return made[key] = out;
}

template <bool K8, bool Q8, int LM, bool E8, bool TK, int PM, bool QPK, int KR>
inline void tgLaunchNE_Q3(unsigned g3, const ParamsTG& p) {
  using L3 = LayTG_<3, true, true, 8192>;
  constexpr size_t extra = (PM == 3) ? 256 : 0;
  static LF_TLS bool attr = false;
  if (!attr) {
    smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 2, false, true, 3, PM, false, TK, true, false, QPK, KR>),
                  (size_t)L3::SMEM + extra, "tout90::toutGin90KSP_H3Q8_KDA");
    attr = true;
  }
  trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 2, false, true, 3, PM, false, TK, true, false, QPK, KR>),
                    dim3(g3), dim3(L3::NTHR), (size_t)L3::SMEM + extra, p);
}
template <bool K8, bool Q8, int LM, bool E8, bool TK, int PM, bool QPK>
inline void tgLaunchNE_Q3_kr(unsigned g3, const ParamsTG& p) {
  if      (p.kvrnd8 == 0u) tgLaunchNE_Q3<K8, Q8, LM, E8, TK, PM, QPK, 0>(g3, p);
  else if (p.kvrnd8 == 3u) tgLaunchNE_Q3<K8, Q8, LM, E8, TK, PM, QPK, 3>(g3, p);
  else if (p.kvrnd8 == 4u) tgLaunchNE_Q3<K8, Q8, LM, E8, TK, PM, QPK, 4>(g3, p);
  else                     tgLaunchNE_Q3<K8, Q8, LM, E8, TK, PM, QPK, -1>(g3, p);
}

template <bool K8, bool Q8, int LM, bool E8, bool TK = false>
inline void tgLaunchNE(unsigned grid, int sms, const ParamsTG& p, bool qkv8 = false) {   // (the no-edge form of toutGin90K, its own smem attribute once)
  const int tgH = (lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && !(K8 && p.v8t && !p.v8only)) ? tgHaccEnv() : 0;
  if constexpr (K8 && Q8 && LM == 3) {   // (#355: the packed 8a form with its flags as constants, AF3_TG_SP=0 off)
    static const bool spEnv = !(getenv("AF3_TG_SP") && !atoi(getenv("AF3_TG_SP")));
    if (spEnv && p.kv8p && p.v8t && p.k8tOn && p.v8only && !p.blk32kOn && !p.blk32kOnly && p.pf != 0 && p.edgeFirst && !(p.qhs > 0.f)) {
      if constexpr (E8) {
        if (qkv8 && tgH > 0) {
          const bool use3wg = (tgQkv8_3wgEnv() != 0);
          if (use3wg) {
            if constexpr (!TK) {
              static const int tgOpt = getenv("AF3_TG_OPT") ? atoi(getenv("AF3_TG_OPT")) : 1;
              if (tgOpt == 1 && !p.lmKvDst && PROD_P8.mode >= 1 && PROD_P8.mode <= 3) {
                const unsigned g3 = (unsigned)std::min((p.tiles + 2) / 3, sms);
                PROD_P8.i8Able = true;
                auto goMode = [&](auto pmTag) {
                  constexpr int PM = decltype(pmTag)::value;
                  auto goQpk = [&](auto qpkTag) {
                    constexpr bool QPK = decltype(qpkTag)::value;
                    tgLaunchNE_Q3_kr<K8, Q8, LM, E8, TK, PM, QPK>(g3, p);
                  };
                  if (p.qPk) goQpk(std::true_type{});
                  else       goQpk(std::false_type{});
                };
                if (PROD_P8.mode == 3)      goMode(std::integral_constant<int, 3>{});
                else if (PROD_P8.mode == 2) goMode(std::integral_constant<int, 2>{});
                else                        goMode(std::integral_constant<int, 1>{});
                PROD_P8.ran = true;
                return;
              }
            }
            using L3Q = LayTG_<3, true, true>;
            const unsigned g3 = (unsigned)std::min((p.tiles + 2) / 3, sms);
            PROD_P8.i8Able = true;
            if (PROD_P8.mode == 3) {      // (#727)
              static LF_TLS bool attrQ3P3 = false;
              if (!attrQ3P3) { smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 2, false, true, 3, 3, false, TK>), (size_t)L3Q::SMEM + 256, "tout90::toutGin90KSP_H3Q8_I8"); attrQ3P3 = true; }
              trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 2, false, true, 3, 3, false, TK>), dim3(g3), dim3(L3Q::NTHR), (size_t)L3Q::SMEM + 256, p);
              PROD_P8.ran = true;
              return;
            }
            if (PROD_P8.mode == 2) {
              static LF_TLS bool attrQ3P2 = false;
              if (!attrQ3P2) { smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 2, false, true, 3, 2, false, TK>), (size_t)L3Q::SMEM, "tout90::toutGin90KSP_H3Q8_P8"); attrQ3P2 = true; }
              trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 2, false, true, 3, 2, false, TK>), dim3(g3), dim3(L3Q::NTHR), (size_t)L3Q::SMEM, p);
              PROD_P8.ran = true;
              return;
            }
            if (PROD_P8.mode == 1) {
              static LF_TLS bool attrQ3P1 = false;
              if (!attrQ3P1) {
                smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 2, false, true, 3, 1, false, TK>), (size_t)L3Q::SMEM, "tout90::toutGin90KSP_H3Q8_AMAX");
                smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 2, false, true, 3, 2, false, TK>), (size_t)L3Q::SMEM, "tout90::toutGin90KSP_H3Q8_P8");
                attrQ3P1 = true;
              }
              trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 2, false, true, 3, 1, false, TK>), dim3(g3), dim3(L3Q::NTHR), (size_t)L3Q::SMEM, p);
              PROD_P8.ran = true;
              return;
            }
            static LF_TLS bool attrQ3 = false;
            if (!attrQ3) { smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 2, false, true, 3, 0, false, TK>), (size_t)L3Q::SMEM, "tout90::toutGin90KSP_H3Q8"); attrQ3 = true; }
            trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 2, false, true, 3, 0, false, TK>), dim3(g3), dim3(L3Q::NTHR), (size_t)L3Q::SMEM, p);
            return;
          } else {
            using L2Q = LayTG_<2, false, true>;
            if (PROD_P8.mode == 2) {
              static LF_TLS bool attrQ2P2 = false;
              if (!attrQ2P2) { smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 2, false, true, 2, 2, false, TK>), (size_t)L2Q::SMEM, "tout90::toutGin90KSP_H2Q8_P8"); attrQ2P2 = true; }
              trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 2, false, true, 2, 2, false, TK>), dim3(grid), dim3(L2Q::NTHR), (size_t)L2Q::SMEM, p);
              PROD_P8.ran = true;
              return;
            }
            if (PROD_P8.mode == 1) {
              static LF_TLS bool attrQ2P1 = false;
              if (!attrQ2P1) {
                smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 2, false, true, 2, 1, false, TK>), (size_t)L2Q::SMEM, "tout90::toutGin90KSP_H2Q8_AMAX");
                smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 2, false, true, 2, 2, false, TK>), (size_t)L2Q::SMEM, "tout90::toutGin90KSP_H2Q8_P8");
                attrQ2P1 = true;
              }
              trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 2, false, true, 2, 1, false, TK>), dim3(grid), dim3(L2Q::NTHR), (size_t)L2Q::SMEM, p);
              PROD_P8.ran = true;
              return;
            }
            static LF_TLS bool attrQ2 = false;
            if (!attrQ2) { smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 2, false, true, 2, 0, false, TK>), (size_t)L2Q::SMEM, "tout90::toutGin90KSP_H2Q8"); attrQ2 = true; }
            trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 2, false, true, 2, 0, false, TK>), dim3(grid), dim3(L2Q::NTHR), (size_t)L2Q::SMEM, p);
            return;
          }
        }
        if ((tgH == 1 && p.L <= 512 && PROD_P8.mode == 0) || tgH == 3) {      // (#933: an E4M3 product has its own three-warpgroup form below)
          using L3 = LayTG_<3, true>;
          static LF_TLS bool attrS3 = false;
          if (!attrS3) { smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 1, false, true, 3, 0, false, TK>), (size_t)L3::SMEM, "tout90::toutGin90KSP_H3"); attrS3 = true; }
          const unsigned g3 = (unsigned)std::min((p.tiles + 2) / 3, sms);
          trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 1, false, true, 3, 0, false, TK>), dim3(g3), dim3(L3::NTHR), (size_t)L3::SMEM, p);
          return;
        }
        if (tgH > 0) {
          static const bool h3p8 = !(getenv("AF3_TG_H3P8") && !atoi(getenv("AF3_TG_H3P8")));
          if (h3p8 && (PROD_P8.mode == 1 || PROD_P8.mode == 2)) {
            using L3 = LayTG_<3, true>;
            const unsigned g3 = (unsigned)std::min((p.tiles + 2) / 3, sms);
            if (PROD_P8.mode == 2) {
              static LF_TLS bool attrS3P2 = false;
              if (!attrS3P2) { smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 1, false, true, 3, 2, false, TK>), (size_t)L3::SMEM, "tout90::toutGin90KSP_H3_P8"); attrS3P2 = true; }
              trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 1, false, true, 3, 2, false, TK>), dim3(g3), dim3(L3::NTHR), (size_t)L3::SMEM, p);
              PROD_P8.ran = true;
              return;
            }
            static LF_TLS bool attrS3P1 = false;
            if (!attrS3P1) {
              smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 1, false, true, 3, 1, false, TK>), (size_t)L3::SMEM, "tout90::toutGin90KSP_H3_AMAX");
              smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 1, false, true, 3, 2, false, TK>), (size_t)L3::SMEM, "tout90::toutGin90KSP_H3_P8");
              attrS3P1 = true;
            }
            trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 1, false, true, 3, 1, false, TK>), dim3(g3), dim3(L3::NTHR), (size_t)L3::SMEM, p);
            PROD_P8.ran = true;
            return;
          }
          if (PROD_P8.mode == 2) {
            static LF_TLS bool attrS2P2 = false;
            if (!attrS2P2) { smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 1, false, true, 2, 2, false, TK>), (size_t)LayTG::SMEM, "tout90::toutGin90KSP_H2_P8"); attrS2P2 = true; }
            trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 1, false, true, 2, 2, false, TK>), dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
            PROD_P8.ran = true;
            return;
          }
          if (PROD_P8.mode == 1) {
            static LF_TLS bool attrS2P1 = false;
            if (!attrS2P1) {
              smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 1, false, true, 2, 1, false, TK>), (size_t)LayTG::SMEM, "tout90::toutGin90KSP_H2_AMAX");
              smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 1, false, true, 2, 2, false, TK>), (size_t)LayTG::SMEM, "tout90::toutGin90KSP_H2_P8");
              attrS2P1 = true;
            }
            trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 1, false, true, 2, 1, false, TK>), dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
            PROD_P8.ran = true;
            return;
          }
          static LF_TLS bool attrS2 = false;
          if (!attrS2) { smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 1, false, true, 2, 0, false, TK>), (size_t)LayTG::SMEM, "tout90::toutGin90KSP_H2"); attrS2 = true; }
          trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 1, false, true, 2, 0, false, TK>), dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
          return;
        }
      }
      static LF_TLS bool attrS = false;
      if (!attrS) { smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 1, false, false, 2, 0, false, TK>), (size_t)LayTG::SMEM, "tout90::toutGin90KSP"); attrS = true;
                    if (getenv("AF3_TG_SP_SHOW")) fprintf(stderr, "toutGin90K SP form taken (E8=%d)\n", (int)E8); }
      trunkPdlLaunch<1>(toutGin90K<K8, Q8, LM, E8, true, 1, false, false, 2, 0, false, TK>, dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
      return;
    }
  }
  if constexpr (!K8 && !Q8 && LM == 3 && !E8) {
    auto goNE16 = [&](auto qpkTag) {
      constexpr bool QPK = decltype(qpkTag)::value;
      if (kvRnd16On(p.L)) {
        if (tgH > 0) {
          if (PROD_P8.mode == 2) {
            static LF_TLS bool attrKvH2P2 = false;
            if (!attrKvH2P2) { smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 0, true, true, 2, 2, QPK, TK>), (size_t)LayTG::SMEM, "tout90::toutGin90KNE_KVH2_P8"); attrKvH2P2 = true; }
            trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 0, true, true, 2, 2, QPK, TK>), dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
            PROD_P8.ran = true;
            return true;
          }
          if (PROD_P8.mode == 1) {
            static LF_TLS bool attrKvH2P1 = false;
            if (!attrKvH2P1) {
              smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 0, true, true, 2, 1, QPK, TK>), (size_t)LayTG::SMEM, "tout90::toutGin90KNE_KVH2_AMAX");
              smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 0, true, true, 2, 2, QPK, TK>), (size_t)LayTG::SMEM, "tout90::toutGin90KNE_KVH2_P8");
              attrKvH2P1 = true;
            }
            trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 0, true, true, 2, 1, QPK, TK>), dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
            PROD_P8.ran = true;
            return true;
          }
          static LF_TLS bool attrKvH2 = false;
          if (!attrKvH2) { smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 0, true, true, 2, 0, QPK, TK>), (size_t)LayTG::SMEM, "tout90::toutGin90KNE_KVH2"); attrKvH2 = true; }
          trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 0, true, true, 2, 0, QPK, TK>), dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
          return true;
        }
        static LF_TLS bool attrKv = false;
        if (!attrKv) { smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 0, true, false, 2, 0, QPK, TK>), (size_t)LayTG::SMEM, "tout90::toutGin90KNE_KV"); attrKv = true; }
        trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 0, true, false, 2, 0, QPK, TK>), dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
        return true;
      }
      if (tgH > 0) {
        if (PROD_P8.mode == 2) {
          static LF_TLS bool attrH2P2 = false;
          if (!attrH2P2) { smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 0, false, true, 2, 2, QPK, TK>), (size_t)LayTG::SMEM, "tout90::toutGin90KNE_H2_P8"); attrH2P2 = true; }
          trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 0, false, true, 2, 2, QPK, TK>), dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
          PROD_P8.ran = true;
          return true;
        }
        if (PROD_P8.mode == 1) {
          static LF_TLS bool attrH2P1 = false;
          if (!attrH2P1) {
            smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 0, false, true, 2, 1, QPK, TK>), (size_t)LayTG::SMEM, "tout90::toutGin90KNE_H2_AMAX");
            smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 0, false, true, 2, 2, QPK, TK>), (size_t)LayTG::SMEM, "tout90::toutGin90KNE_H2_P8");
            attrH2P1 = true;
          }
          trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 0, false, true, 2, 1, QPK, TK>), dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
          PROD_P8.ran = true;
          return true;
        }
        static LF_TLS bool attrH2 = false;
        if (!attrH2) { smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 0, false, true, 2, 0, QPK, TK>), (size_t)LayTG::SMEM, "tout90::toutGin90KNE_H2"); attrH2 = true; }
        trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 0, false, true, 2, 0, QPK, TK>), dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
        return true;
      }
      if constexpr (QPK) {
        static LF_TLS bool attrPk = false;
        if (!attrPk) { smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 0, false, false, 2, 0, true, TK>), (size_t)LayTG::SMEM, "tout90::toutGin90KNE_PK"); attrPk = true; }
        trunkPdlLaunch<1>((toutGin90K<K8, Q8, LM, E8, true, 0, false, false, 2, 0, true, TK>), dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
        return true;
      }
      return false;
    };
    if (p.qPk ? goNE16(std::true_type{}) : goNE16(std::false_type{})) return;
  }
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed((toutGin90K<K8, Q8, LM, E8, true, 0, false, false, 2, 0, false, TK>), (size_t)LayTG::SMEM, "tout90::toutGin90KNE"); attr = true; }
  trunkPdlLaunch<1>(toutGin90K<K8, Q8, LM, E8, true, 0, false, false, 2, 0, false, TK>, dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
}
inline bool canProdP8Gin(int L, int Lp) {
  static const bool hopper = hopperKernels();
  static const int pv8 = getenv("AF3_PV8") ? atoi(getenv("AF3_PV8")) : 5;
  static const bool spEnv = !(getenv("AF3_TG_SP") && !atoi(getenv("AF3_TG_SP")));
  static const bool neEnv = !(getenv("AF3_TG_NE") && !atoi(getenv("AF3_TG_NE")));
  static const int pfEnv = getenv("AF3_TG_PF") ? atoi(getenv("AF3_TG_PF")) : 1;
  static const int efEnv = getenv("AF3_TG_EDGE") ? atoi(getenv("AF3_TG_EDGE")) : -1;
#if !defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST
  static const int lmRaw = getenv("AF3_TOUTGIN_LM") ? atoi(getenv("AF3_TOUTGIN_LM")) : 3;
  static const bool lmOk = (lmRaw == 3);
#else
  constexpr bool lmOk = false;
#endif
  if (!hopper || !FUSE_GIN.want || !FUSE_GIN.k8 || !FUSE_GIN.q8 || !e8On() || !lmOk || !spEnv || !neEnv || pfEnv == 0) return false;
  // (claude #933: 512 and below were kept out while the three-warpgroup reader those lengths take had no E4M3 product form; it has
  // one since C211 (H3_P8). GH200, 8a2 R10, trunk ms, old bound -> this: 400 332.8 -> 329.8, 430 387.9 -> 381.7, 490 500.9 -> 494.6.
  // AF3_TG_P8_MINL=513: as before. A length whose tail of 1..16 columns runs edge tiles stays out, those read the bf16 product
  // (ChatGPT: 449..464 under AF3_EDGE_V8T=0; at the default dials no length of the window has them))
  static const int minL = getenv("AF3_TG_P8_MINL") ? atoi(getenv("AF3_TG_P8_MINL")) : 384;
  if (L < minL || (Lp % 16) != 0 || FUSE_GIN.heads != 4) return false;
  if (L <= 512 && (L & 63) >= 1 && (L & 63) <= 16 && !fl90::flS8_400(L) && !fl90::edgeV8T(L)) return false;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  const bool edgeFirst = efEnv >= 0 ? (efEnv != 0) : (sms == 114 ? (L >= 257 && L <= 272) : true);
  if (!edgeFirst) return false;
  const int tgH = (lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD) ? tgHaccEnv() : 0;
  if (tgH <= 0 || tgH == 3) return false;
  return fl90::v8tWindow(L, pv8) && fl90::kv8pOn(L) && fl90::v8onlyEnv() && fl90::v8onlySafe(FUSE_GIN.vScale);
}
inline bool canProdP8Gin16(int L, int Lp) {
  static const bool hopper = hopperKernels();
  static const bool neEnv = !(getenv("AF3_TG_NE") && !atoi(getenv("AF3_TG_NE")));
#if !defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST
  static const int lmRaw = getenv("AF3_TOUTGIN_LM") ? atoi(getenv("AF3_TOUTGIN_LM")) : 3;
  static const bool lmOk = (lmRaw == 3);
#else
  constexpr bool lmOk = false;
#endif
  if (!hopper || !FUSE_GIN.want || FUSE_GIN.k8 || FUSE_GIN.q8 || !lmOk || !neEnv) return false;
  if (L < 384 || (Lp % 16) != 0 || FUSE_GIN.heads != 4) return false;
  const int tgH = (lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD) ? tgHaccEnv() : 0;
  return tgH > 0;
}
inline bool canProdP8Tout16(int L, int Lp) {
  static const bool hopper = hopperKernels();
#if !defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST
  static const bool fold = !getenv("AF3_TOUT_FOLD") || atoi(getenv("AF3_TOUT_FOLD"));
#else
  constexpr bool fold = false;
#endif
  if (!hopper || !fold || L < 384 || (Lp % 16) != 0) return false;
  // Exclude 8-wide tail packing mode (L % 64 in 1..8) so toutg90Pb8K only handles clean full-width tiles
  if ((L % 64) >= 1 && (L % 64) <= 8) return false;
  return true;
}
inline bool runGatedGin(const __nv_bfloat16* prod, const float* gc, const float* bc, const float* gi, const float* bi,
                        const half* Wout, const half* Wg, float* pair, int L, int Lp) {
  static const bool hopper = hopperKernels();
  if (!hopper || !FUSE_GIN.want || L < h90TriMin() || Lp % 8 || FUSE_GIN.heads != 4) return false;
  if (FUSE_GIN.k8 && !FUSE_GIN.q8) return false;
  const uint64_t plane = (uint64_t)Lp * Lp;
  static const int pv8_e = getenv("AF3_PV8") ? atoi(getenv("AF3_PV8")) : 5;
  const bool whole721 = (FUSE_GIN.k8 && FUSE_GIN.q8 && pv8_e >= 3 && fl90::edgeV8T(L) && fl90::pvHaccPlan(L, 4, 32, true, true).mode == 3) ||
                        (!FUSE_GIN.k8 && !FUSE_GIN.q8 && fl90::edgeB32(L) && fl90::pvHaccPlan(L, 4, 32, false, false).mode == 3);   // (#721, as in runGateGin)
  const bool useEdge = (PROD_P8.mode == 0) && ((L % 64) >= 1 && (L % 64) <= 16) && !(pv8_e >= 3 && FUSE_GIN.k8 && FUSE_GIN.q8 && fl90::flS8_400(L)) && !whole721;
  ParamsTG p{};
  p.dAmax = PROD_P8.dAmax;
  p.dEpsScaled = PROD_P8.dEpsScaled;
  p.i8D = PROD_P8.i8D;
  p.mprod = (PROD_P8.mode >= 2)
    ? tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, prod, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp, plane },
                 { 64, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_64B)
    : tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                 { 64, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mprodE = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                        { 16, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { (uint64_t)C * 2, (uint64_t)L * C * 2 },
                    { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mpE = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { (uint64_t)C * 2, (uint64_t)L * C * 2 },
                     { 64, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  // AF3_TOUTGIN_LM: 0 LN_in and LN_c in two passes, 1 in one (toutg90K's), 2 (the default) one, their scales and offsets folded
#if !defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST
  static const int lmRaw = getenv("AF3_TOUTGIN_LM") ? atoi(getenv("AF3_TOUTGIN_LM")) : 3;   // (3: the gin LayerNorm folded as well)
  static const int lm = lmRaw >= 0 && lmRaw <= 3 ? lmRaw : 0;                                   // (out of range: the two-pass kernel)
#else
  constexpr int lm = 0;
#endif
  Folded fo{ nullptr, nullptr }, fg{ nullptr, nullptr };
  if (lm >= 2) { fo = foldLn(Wout, gc, bc, nullptr); fg = foldLn(Wg, gi, bi, nullptr); }
  p.mwo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, lm >= 2 ? fo.w : ptc::kMajor(Wout, C, C), { (uint64_t)C, (uint64_t)C, 1 },
                     { (uint64_t)C * 2, (uint64_t)C * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, lm >= 2 ? fg.w : ptc::kMajor(Wg, C, C), { (uint64_t)C, (uint64_t)C, 1 },
                     { (uint64_t)C * 2, (uint64_t)C * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  const half* wQkvFold = nullptr;
  const half* wBFold = nullptr;
  if (lm == 3) {                  // (q|k|v: rows 0..383 of Wq, K-major, zero-sum folded; the bias heads' 8 rows likewise)
    static const int pv8V = getenv("AF3_PV8") ? atoi(getenv("AF3_PV8")) : 5;
    const bool v8tPlan = fl90::v8tWindow(L, pv8V) && FUSE_GIN.k8 && FUSE_GIN.q8 && !useEdge;
    FUSE_GIN.vShift = gout90::qkvVShift(FUSE_GIN.vScale, L, v8tPlan);   // (the folded 384-row path only: flash90 subtracts what was folded)
    wQkvFold = gout90::foldZeroSumRows(FUSE_GIN.Wq, gin90::NQ, 0, 384, FUSE_GIN.g_gin, FUSE_GIN.b_gin, gout90::qkvKShift(L, FUSE_GIN.vScale != 1.f), FUSE_GIN.vShift * (1.f / 32.f));
    wBFold   = gout90::foldZeroSumRows(FUSE_GIN.Wb, 16, 0, 8, FUSE_GIN.g_gin, FUSE_GIN.b_gin);
    p.mwqkv = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wQkvFold,
                         { (uint64_t)C, 384, 1 }, { (uint64_t)C * 2, (uint64_t)384 * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mwb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wBFold,
                       { (uint64_t)C, 8, 1 }, { (uint64_t)C * 2, (uint64_t)8 * C * 2 }, { 64, 8, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  } else {
  p.mwqkv = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(FUSE_GIN.Wq, C, gin90::NQ, wRound16(16)), { (uint64_t)C, (uint64_t)gin90::NQ, 1 },
                       { (uint64_t)C * 2, (uint64_t)gin90::NQ * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(FUSE_GIN.Wb, C, 16, wRound16(16)), { (uint64_t)C, 8, 1 },
                     { (uint64_t)C * 2, (uint64_t)8 * C * 2 }, { 64, 8, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  }
  p.mo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, FUSE_GIN.out, { (uint64_t)gin90::NQ, (uint64_t)L, (uint64_t)L },
                    { (uint64_t)gin90::NQ * 2, (uint64_t)L * gin90::NQ * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.moE = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, FUSE_GIN.out, { (uint64_t)gin90::NQ, (uint64_t)L, (uint64_t)L },
                     { (uint64_t)gin90::NQ * 2, (uint64_t)L * gin90::NQ * 2 }, { 64, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  if (FUSE_GIN.k8) {
    p.mo8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out, { (uint64_t)gin90::NQ * 2, (uint64_t)L, (uint64_t)L },
                       { (uint64_t)gin90::NQ * 2, (uint64_t)L * gin90::NQ * 2 }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mo8E = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out, { (uint64_t)gin90::NQ * 2, (uint64_t)L, (uint64_t)L },
                        { (uint64_t)gin90::NQ * 2, (uint64_t)L * gin90::NQ * 2 }, { 128, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  }
  bool e8 = lm >= 2 && FUSE_GIN.k8 && FUSE_GIN.q8 && e8On();
  if (e8) {
    const E8W eo = e8Weight(fo.w), eg = e8Weight(fg.w);
    e8 = eo.w && eg.w;
    if (e8) { p.mwo = e8Map(eo.w); p.mwg = e8Map(eg.w); p.e8io = eo.inv; p.e8kg = bf16x2Pow2(0.5f * eg.inv); }
  }
  p.gc = gc; p.bc = lm >= 2 ? fo.bias : bc; p.gi = gi; p.bi = lm >= 2 ? fg.bias : bi; p.g_gin = FUSE_GIN.g_gin; p.b_gin = FUSE_GIN.b_gin;
  p.bias = FUSE_GIN.bias; p.L = L; p.Lp = Lp;
  p.bodyCols = useEdge ? (L / 64) : ((L + 63) / 64);
  p.bodyTiles = L * p.bodyCols;
  p.edgeTiles = useEdge ? ((L + 3) / 4) : 0;
  p.tiles = p.bodyTiles + p.edgeTiles;
  p.heads = FUSE_GIN.heads; p.stride = FUSE_GIN.stride;
  p.q8s = 0.25f * FUSE_GIN.qs;
  FUSE_GIN.qh = false;
  if (!FUSE_GIN.k8 && FUSE_GIN.qhs > 0.f) { p.qhs = FUSE_GIN.qhs; FUSE_GIN.qh = true; }   // (QH)
  p.vs = FUSE_GIN.vScale;
  { static const int pf = getenv("AF3_TG_PF") ? atoi(getenv("AF3_TG_PF")) : 1; p.pf = pf; }
  // (PV8T, #323: AF3_PV8=3) the attention's V once more as e4m3 V^T tiles for the PV8 flash, whole 64-key tiles only (no edge form)
  {
    static const int pv8 = getenv("AF3_PV8") ? atoi(getenv("AF3_PV8")) : 5;
    fl90::V8T_BUF = nullptr;
    fl90::V8T_ONLY = false;
    fl90::LM64_KV_BUF = nullptr;
    fl90::LM64_KV_L = 0;
    fl90::LM64_BLK32K_BUF = nullptr;
    fl90::LM64_BLK32K_L = 0;
    fl90::BLK32K_BUF = nullptr;
    fl90::BLK32K_ONLY = false;
    fl90::TRI_KEY_FUSED_IRREG = nullptr;
    fl90::TRI_KEY_FUSED_NIRREG = 0;
    fl90::Q_COMPACT = false;
    fl90::Q_PACKED = false;
    fl90::Q8_16_ARMED = false;
    if (fl90::v8tWindow(L, pv8) && FUSE_GIN.k8 && FUSE_GIN.q8 && !useEdge && lfmath::allowApprox() && !fl90::PV_HACC_OFF) {
      const int T = (L + 63) / 64;
      const bool kv8p = fl90::kv8pOn(L);
      const bool k8t = kv8p || fl90::k8tOn(L);
      // (#342: only the e4m3 Q is left in the qkvg rows under KV8P + V^T-only - write it dense, 128 B a pair)
      const bool cq = fl90::compactQEnv() > 0 && kv8p && fl90::v8onlyEnv() && !fl90::PV_HACC_HOLD && fl90::v8onlySafe(p.vs) && L >= 256;
      const int L4 = kv8p ? fl90::kv8pRows(L) : L;      // (#722: the packed boxes are counted over whole groups of four rows)
      if (kv8p && cq && fl90::compactQEnv() >= 2) fl90::kv8pRoom(L, T);
      uint8_t* buf = (cq && fl90::compactQEnv() >= 2) ? reinterpret_cast<uint8_t*>(FUSE_GIN.out) + (size_t)128 * L * L
                   : fl90::v8tScratch(0, (size_t)(1 + (int)k8t) * L4 * T * 8192u);   // (V^T, plus K8T when AF3_K8T=1 or AF3_KV8P=1)
      if (buf) {
        if (kv8p) {
          const uint64_t RT = (uint64_t)(L4 >> 2) * (uint64_t)T;
          fl90::kv8pPadFill(buf, L, T);
          p.mk8t = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT32, buf, { 128, 32 * RT, 4 }, { 512, 16384 * RT },
                              { 128, 4, 4 }, CU_TENSOR_MAP_SWIZZLE_NONE);
          p.mv8t = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT32, buf, { 512, 8 * RT, 4 }, { 2048, 16384 * RT },
                              { 128, 4, 4 }, CU_TENSOR_MAP_SWIZZLE_NONE);
          p.kv8p = true;
          if (cq && L == L4 && !useEdge) {
            p.orbitLive = fl90::splist::orbit::bind(L, false);
            if (p.orbitLive) {
              p.orbitK = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT32, buf,
                  { 128, 32 * RT, 4 }, { 512, 16384 * RT }, { 128, 4, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
              p.orbitV = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT32, buf,
                  { 512, 8 * RT, 4 }, { 2048, 16384 * RT }, { 128, 4, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
            }
          }
          if (fl90::SPARSE_PASS && !fl90::TRI_KEY_PASS && fl90::spLm64Env() > 0 && fl90::spLm64FuseEnv() > 0 &&
              (fl90::spModeEnv() == 1 || fl90::spModeEnv() == 9) && L >= fl90::spMinNEnv() && T >= 4 && T <= 32) {
            const int rg4Lm = L4 >> 2;
            uint8_t* lmBuf = fl90::lm64Scratch(0, (size_t)4 * (size_t)rg4Lm * 16384u);
            fl90::lm64PadZero(lmBuf, L);
            p.lmKvDst = lmBuf; p.lmRg4 = rg4Lm;
            fl90::LM64_KV_BUF = lmBuf; fl90::LM64_KV_L = L;
          }
        } else {
          if (k8t)
            p.mk8t = tc5a::map4(CU_TENSOR_MAP_DATA_TYPE_UINT8, buf + (size_t)L * T * 8192u, { 32, 64, (uint64_t)4 * T, (uint64_t)L }, { 32, 2048, (uint64_t)8192 * T },
                                { 32, 64, 1, 4 }, CU_TENSOR_MAP_SWIZZLE_32B);
          p.mv8t = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, buf, { 64, (uint64_t)T * 128, (uint64_t)L }, { 64, (uint64_t)T * 8192 },
                              { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_64B);
        }
        p.k8tT = T; p.k8tOn = k8t;
        const __half2 sc = __float2half2_rn(0.0625f / p.vs);
        p.v8sc = *reinterpret_cast<const uint32_t*>(&sc);
        p.v8t = true;
        fl90::V8T_BUF = buf; fl90::V8T_L = L; fl90::V8T_T = T;
        p.v8only = fl90::v8onlyEnv() && !fl90::PV_HACC_HOLD && fl90::v8onlySafe(p.vs);
        fl90::V8T_ONLY = p.v8only;
        if (cq && p.v8only) {
          p.mo8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out, { 128, (uint64_t)L, (uint64_t)L },
                             { 128, (uint64_t)L * 128 }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
          fl90::Q_COMPACT = true;
          if (fl90::qPackedOn(L)) {   // (fable #664b)
            p.mo8 = tc5a::map4(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out, { 32, (uint64_t)L, (uint64_t)L, 4 },
                               { 32, (uint64_t)L * 32, (uint64_t)L * L * 32 }, { 32, 64, 1, 4 }, CU_TENSOR_MAP_SWIZZLE_32B);
            p.qPk = true; fl90::Q_PACKED = true;
          }
        }
      }
    } else if (!FUSE_GIN.k8 && !FUSE_GIN.q8 && !useEdge && FUSE_GIN.heads == 4 && fl90::blk32kOn(L) && !fl90::PV_HACC_OFF) {
      const int T = (L + 63) / 64;
      // (#342, 16-bit: only the f16 Q is left in the qkvg rows under Blk32K-only - write it dense, 256 B a pair)
      const bool cq = fl90::compactQEnv() >= 3 && fl90::blk32kOnlyEnv() && !fl90::PV_HACC_HOLD && L >= 256;
      uint8_t* buf = (cq && fl90::compactQEnv() >= 2) ? reinterpret_cast<uint8_t*>(FUSE_GIN.out) + (size_t)256 * L * L
                   : fl90::v8tScratch(0, (size_t)(fl90::blk32kPadOn(L) ? fl90::blk32kRows(L) : L) * (size_t)T * 32768u);
      if (buf) {
        fl90::blk32kPadPoison(buf, L, T);
        p.mk8t = tc5a::map4(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, buf,
                            { 32, 64, (uint64_t)8 * T, (uint64_t)(fl90::blk32kPadOn(L) ? fl90::blk32kRows(L) : L) },
                            { 64, 4096, (uint64_t)32768 * T },
                            { 32, 64, 1, 4 }, CU_TENSOR_MAP_SWIZZLE_64B);
        p.blk32kOn = true;
        p.blk32kOnly = fl90::blk32kOnlyEnv() && !fl90::PV_HACC_HOLD;
        fl90::BLK32K_BUF = buf; fl90::BLK32K_L = L; fl90::BLK32K_T = T; fl90::BLK32K_ONLY = p.blk32kOnly;
        if (fl90::SPARSE_PASS && !fl90::TRI_KEY_PASS && fl90::spLm64Env() > 0 && fl90::spLm64FuseEnv() > 0 &&
            (fl90::spModeEnv() == 1 || fl90::spModeEnv() == 9) && L >= fl90::spMinNEnv() && T >= 4 && T <= 32) {
          const int L4b = (L + 3) & ~3;
          uint8_t* lmBuf = fl90::lm64Scratch(0, (size_t)L4b * 32768u);
          fl90::lm64Blk32kPadZero(lmBuf, L);
          p.lmKvDst = lmBuf; p.lmRg4 = T;
          fl90::LM64_BLK32K_BUF = lmBuf; fl90::LM64_BLK32K_L = L;
        }
        if (cq && p.blk32kOnly) {
          if (lm == 3 && fl90::q16PackedOn(L)) {
            p.mo = tc5a::map4(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, FUSE_GIN.out, { 32, (uint64_t)L, (uint64_t)L, 4 },
                              { 64, (uint64_t)L * 64, (uint64_t)L * L * 64 }, { 32, 64, 1, 4 }, CU_TENSOR_MAP_SWIZZLE_64B);
            p.qPk = true; fl90::Q_PACKED = true;
          } else {
            p.mo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, FUSE_GIN.out, { 128, (uint64_t)L, (uint64_t)L },
                              { 256, (uint64_t)L * 256 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
          }
          fl90::Q_COMPACT = true;
        }
      }
    }
  }
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  { static const int ef = getenv("AF3_TG_EDGE") ? atoi(getenv("AF3_TG_EDGE")) : -1;
    p.edgeFirst = ef >= 0 ? (ef != 0) : (sms == 114 ? (L >= 257 && L <= 272) : true); }
  // (132 SMs, GH200 ABBA trunk ms: 261 8b -1.65, 261 16b -2.7, 257 -1.7, 522 -1.9, 387 -0.8 - no size lost; 114 SMs: neon's range)
  const unsigned grid = (unsigned)std::min((p.tiles + LayTG::R - 1) / LayTG::R, sms);
  static const bool neEnv = !(getenv("AF3_TG_NE") && !atoi(getenv("AF3_TG_NE")));   // (AF3_TG_NE=0: the generic kernel always)
  const bool ne = neEnv && p.edgeTiles == 0 && p.bodyTiles == p.tiles;
  const int tgH = (lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && !((FUSE_GIN.k8 && FUSE_GIN.q8) && p.v8t && !p.v8only)) ? tgHaccEnv() : 0;
  if (!FUSE_GIN.k8 && !FUSE_GIN.q8 && lm == 3 && tgH > 0 && p.qhs > 0.f && FUSE_GIN.heads == 4 && fl90::q8On16(L)) {
    if (p.qPk && !useEdge) {
      p.mo8 = tc5a::map4(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out, { 32, (uint64_t)L, (uint64_t)L, 4 },
                         { 32, (uint64_t)L * 32, (uint64_t)L * L * 32 }, { 32, 64, 1, 4 }, CU_TENSOR_MAP_SWIZZLE_32B);
    } else if (fl90::Q_COMPACT && !useEdge) {
      p.mo8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out, { 128, (uint64_t)L, (uint64_t)L },
                         { 128, (uint64_t)L * 128 }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    } else {
      p.mo8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out, { (uint64_t)gin90::NQ * 2, (uint64_t)L, (uint64_t)L },
                         { (uint64_t)gin90::NQ * 2, (uint64_t)L * gin90::NQ * 2 }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
      if (useEdge)
        p.mo8E = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out, { (uint64_t)gin90::NQ * 2, (uint64_t)L, (uint64_t)L },
                            { (uint64_t)gin90::NQ * 2, (uint64_t)L * gin90::NQ * 2 }, { 128, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    }
    p.q8_16 = true;
    p.pvOvf = fl90::pvOvfPtr();
    fl90::Q8_16_ARMED = true;
  }
  static const bool spEnvG = !(getenv("AF3_TG_SP") && !atoi(getenv("AF3_TG_SP")));
  const bool spOkG = spEnvG && p.kv8p && p.v8t && p.k8tOn && p.v8only && !p.blk32kOn && !p.blk32kOnly && p.pf != 0 && p.edgeFirst && !(p.qhs > 0.f);
  const int qkv8Env = tgQkv8Env();
  bool qkv8On = false;
  if (wQkvFold && wBFold && e8 && lm == 3 && FUSE_GIN.k8 && FUSE_GIN.q8 && tgH > 0 && (!ne || spOkG) &&
      ((qkv8Env == 1 && lfmath::allowApprox2() && L >= fl90::qkv8MinL()) || qkv8Env >= 2)) {
    const QkvS8W qs8 = qkvS8Weight(wQkvFold, wBFold);
    if (qs8.wQkv && qs8.wB && qs8.dSc) {
      p.mwqkv = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qs8.wQkv, { (uint64_t)C, 384, 1 },
                           { (uint64_t)C, (uint64_t)384 * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
      p.mwb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qs8.wB, { (uint64_t)C, 8, 1 },
                         { (uint64_t)C, (uint64_t)8 * C }, { 128, 8, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
      p.g_gin = qs8.dSc;
      p.kvrnd8 = kvRnd8Mode(L);
      if (p.kvrnd8) p.pvOvf = fl90::pvOvfPtr();
      qkv8On = true;
    }
  }
  // (#1223b Stage 2) Arm fused XOR4/XOR8 4:1 K/V store for regular interior tiles when launching RW==3 QKV8 (8a2) or RW==2 Blk32K (16a2)
  if (ne && fl90::TRI_KEY_PASS && fl90::TRI_KEY_PLAN.ready && fl90::TRI_KEY_PLAN.fusedReady && fl90::TRI_KEY_PLAN.n == L && !useEdge) {
    const auto& pl = fl90::TRI_KEY_PLAN;
    if (FUSE_GIN.k8 && FUSE_GIN.q8 && e8 && lm == 3 && qkv8On && tgH > 0 && tgQkv8_3wgEnv() != 0 && spOkG) {
      const int L4 = fl90::kv8pRows(L), rg4 = L4 >> 2;
      const uint64_t RT_dst = (uint64_t)rg4 * (uint64_t)pl.tM;
      const uint64_t RT_irr = (uint64_t)rg4 * (uint64_t)pl.nIrreg;
      uint8_t* bufDst = fl90::triKeyScratch(0, (size_t)4 * (size_t)RT_dst * 16384u);
      uint8_t* irrBuf = fl90::v8tScratch(0, (size_t)4 * (size_t)RT_irr * 16384u);
      if (bufDst && irrBuf) {
        fl90::kv8pPadFill(bufDst, L, pl.tM);
        p.mk8t = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT32, irrBuf, { 128, 32 * RT_irr, 4 }, { 512, 16384 * RT_irr },
                            { 128, 4, 4 }, CU_TENSOR_MAP_SWIZZLE_NONE);
        p.mv8t = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT32, irrBuf, { 512, 8 * RT_irr, 4 }, { 2048, 16384 * RT_irr },
                            { 128, 4, 4 }, CU_TENSOR_MAP_SWIZZLE_NONE);
        p.mtkK = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT32, bufDst, { 128, 32 * RT_dst, 4 }, { 512, 16384 * RT_dst },
                            { 128, 1, 4 }, CU_TENSOR_MAP_SWIZZLE_NONE);
        p.k8tT = pl.nIrreg;
        p.tkTileSlot = pl.d_tileSlot; p.tkKvDst = bufDst; p.tkTilesM = pl.tM; p.tkRg4 = rg4; p.tkG = pl.kg;
        fl90::V8T_BUF = bufDst; fl90::V8T_L = L; fl90::V8T_T = pl.tM;
        fl90::TRI_KEY_FUSED_IRREG = irrBuf; fl90::TRI_KEY_FUSED_NIRREG = pl.nIrreg;
      }
    } else if (!FUSE_GIN.k8 && !FUSE_GIN.q8 && lm == 3 && !e8 && p.blk32kOn && p.blk32kOnly) {
      const int n4 = (L + 3) & ~3;
      uint8_t* bufDst = fl90::triKeyScratch(0, (size_t)n4 * (size_t)pl.tM * 32768u);
      uint8_t* irrBuf = fl90::v8tScratch(0, (size_t)n4 * (size_t)pl.nIrreg * 32768u);
      if (bufDst && irrBuf) {
        p.mk8t = tc5a::map4(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, irrBuf,
                            { 32, 64, (uint64_t)(8 * pl.nIrreg), (uint64_t)L },
                            { 64, 4096, (uint64_t)(32768 * pl.nIrreg) },
                            { 32, 64, 1, 4 }, CU_TENSOR_MAP_SWIZZLE_64B);
        p.mtkK = tc5a::map4(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bufDst,
                            { 32, 64, (uint64_t)(8 * pl.tM), (uint64_t)L },
                            { 64, 4096, (uint64_t)(32768 * pl.tM) },
                            { 32, 16, 1, 4 }, CU_TENSOR_MAP_SWIZZLE_64B);
        p.tkTileSlot = pl.d_tileSlot; p.tkKvDst = bufDst; p.tkTilesM = pl.tM; p.tkRg4 = n4 >> 2; p.tkG = pl.kg;
        fl90::BLK32K_BUF = bufDst; fl90::BLK32K_L = L; fl90::BLK32K_T = pl.tM;
        fl90::TRI_KEY_FUSED_IRREG = irrBuf; fl90::TRI_KEY_FUSED_NIRREG = pl.nIrreg;
      }
    }
  }
  // (#1237 K1, AF3_ROWCOL1=1, 16a2 level 2, default off) Dual Row+Col Q8_16 + Blk32K + Bias from one LN(z)
  if (FUSE_GIN_COL.want && ne && !FUSE_GIN.k8 && !FUSE_GIN.q8 && lm == 3 && !e8 &&
      PROD_P8.mode >= 0 && PROD_P8.mode <= 2 &&
      ((p.blk32kOn && p.blk32kOnly && fl90::Q_COMPACT) || (!p.blk32kOn && !fl90::Q_COMPACT && !p.qPk && !p.v8t)) && p.q8_16 && !p.tkTileSlot && !p.lmKvDst && !useEdge && tgH > 0 &&
      wBFold && FUSE_GIN_COL.Wq && FUSE_GIN_COL.Wb && FUSE_GIN_COL.out && FUSE_GIN_COL.bias) {
    const bool sh = !p.blk32kOn;   // (claude: the short forms' plain f16 slots)
    const int Tcol = (L + 63) / 64;
    const size_t colQOff = ((size_t)128 * (size_t)L * (size_t)L + 4095u) & ~(size_t)4095u;
    const size_t colNeed = colQOff + (size_t)((L + 3) & ~3) * (size_t)Tcol * 32768u;
    const size_t colCap  = ((size_t)L * (size_t)L + 128u) * 1024u;
    if (sh || colNeed <= colCap) {
      FUSE_GIN_COL.vShift = gout90::qkvVShift(FUSE_GIN_COL.vScale, L, false);
      const half* wQkvColFold = gout90::foldZeroSumRows(FUSE_GIN_COL.Wq, gin90::NQ, 0, 384, FUSE_GIN_COL.g_gin, FUSE_GIN_COL.b_gin,
                                                        gout90::qkvKShift(L, FUSE_GIN_COL.vScale != 1.f), FUSE_GIN_COL.vShift * (1.f / 32.f));
      const half* wBColFold   = gout90::foldZeroSumRows(FUSE_GIN_COL.Wb, 16, 0, 8, FUSE_GIN_COL.g_gin, FUSE_GIN_COL.b_gin);
      ParamsTGB16_3 pb{};
      pb.mprod = p.mprod; pb.mp = p.mp; pb.mwo = p.mwo; pb.mwg = p.mwg;
      pb.mwqkv_row = p.mwqkv;
      pb.mwqkv_col = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wQkvColFold,
                                { (uint64_t)C, 384, 1 }, { (uint64_t)C * 2, (uint64_t)384 * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
      pb.mo8_row = p.mo8; pb.mk8t_row = sh ? p.mo : p.mk8t;
      pb.wbRowKm = wBFold; pb.wbColKm = wBColFold;
      pb.bc = p.bc; pb.bi = p.bi;
      pb.dAmax = p.dAmax; pb.dEpsScaled = p.dEpsScaled;
      pb.bias_row = p.bias; pb.bias_col = FUSE_GIN_COL.bias;
      pb.col_q8 = reinterpret_cast<uint8_t*>(FUSE_GIN_COL.out);
      pb.col_blk32k = sh ? nullptr : pb.col_q8 + colQOff;
      if (!sh) fl90::blk32kPadPoison(pb.col_blk32k, L, Tcol);   // (fable TEST AF3_BLK32K_PAD_FILL: the column's slab too - ChatGPT's review)
      pb.L = L; pb.tiles = p.tiles; pb.stride = p.stride; pb.T = Tcol;
      pb.qhs = p.qhs; pb.vs_row = p.vs; pb.vs_col = FUSE_GIN_COL.vScale;
      pb.qPk = p.qPk;
      const bool colBiasT16 = FUSE_GIN_COL.swapBias && fl90::biasT16Takes(L, 4);
      pb.swapColBias = FUSE_GIN_COL.swapBias && !colBiasT16;
      if (pb.swapColBias) CK(cudaMemsetAsync(pb.bias_col, 0, (size_t)4 * L * p.stride * 2, STREAM));
      pb.pvOvf = p.pvOvf;
      if (!sh && sms == 132 && !p.lmKvDst && !useEdge && (L & 7) == 0 && fl90::BLK32K_BUF) {
        const unsigned* rM = nullptr; const unsigned* cM = nullptr;
        fl90::splist::orbit::bindBoth16(L, rM, cM);
        if (cM) {
          pb.orbitColLive = cM;
          if (fl90::splist::orbit::rowSkip16()) {
            pb.orbitRowLive = rM;
            pb.orbitRowKv = tc5a::map4(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, fl90::BLK32K_BUF,
                                       { 32, 64, (uint64_t)8 * Tcol, (uint64_t)(fl90::blk32kPadOn(L) ? fl90::blk32kRows(L) : L) },
                                       { 64, 4096, (uint64_t)32768 * Tcol },
                                       { 32, 64, 1, 1 }, CU_TENSOR_MAP_SWIZZLE_64B);
          }
        }
      }
      const bool kvr = kvRnd16On(L);
      if (PROD_P8.mode == 2) {
        if (kvr) { if (sh) launchTgb16One<2, true, true>(pb, sms, "tout90::toutGinBoth90K_16_3WG short<P8,KV>"); else launchTgb16One<2, true>(pb, sms, "tout90::toutGinBoth90K_16_3WG<P8,KV>"); }
        else     { if (sh) launchTgb16One<2, false, true>(pb, sms, "tout90::toutGinBoth90K_16_3WG short<P8>"); else launchTgb16One<2, false>(pb, sms, "tout90::toutGinBoth90K_16_3WG<P8>"); }
        PROD_P8.ran = true;
      } else if (PROD_P8.mode == 1) {
        if (kvr) { if (sh) launchTgb16One<1, true, true>(pb, sms, "tout90::toutGinBoth90K_16_3WG short<AMAX,KV>"); else launchTgb16One<1, true>(pb, sms, "tout90::toutGinBoth90K_16_3WG<AMAX,KV>"); }
        else     { if (sh) launchTgb16One<1, false, true>(pb, sms, "tout90::toutGinBoth90K_16_3WG short<AMAX>"); else launchTgb16One<1, false>(pb, sms, "tout90::toutGinBoth90K_16_3WG<AMAX>"); }
        PROD_P8.ran = true;
      } else {
        if (kvr) { if (sh) launchTgb16One<0, true, true>(pb, sms, "tout90::toutGinBoth90K_16_3WG short<KV>"); else launchTgb16One<0, true>(pb, sms, "tout90::toutGinBoth90K_16_3WG<KV>"); }
        else     { if (sh) launchTgb16One<0, false, true>(pb, sms, "tout90::toutGinBoth90K_16_3WG short"); else launchTgb16One<0, false>(pb, sms, "tout90::toutGinBoth90K_16_3WG"); }
      }
      FUSE_GIN.done = true;
      FUSE_GIN_COL.done = true;
      FUSE_GIN_COL.blk32k = pb.col_blk32k;
      FUSE_GIN_COL.T = sh ? 0 : Tcol;
      FUSE_GIN_COL.blk32kOnly = !sh;
      FUSE_GIN_COL.qCompact = !sh;
      FUSE_GIN_COL.qPk = pb.qPk;
      FUSE_GIN_COL.q8_16 = true;
      FUSE_GIN_COL.biasT16 = colBiasT16;
      FUSE_GIN_COL.qh = true;
      FUSE_GIN_COL.qhs = pb.qhs;
      return true;
    }
  }
  if (ne) {
    if (FUSE_GIN.k8 && FUSE_GIN.q8) {
      if (e8 && lm == 3) p.tkTileSlot ? tgLaunchNE<true, true, 3, true, true>(grid, sms, p, qkv8On) : tgLaunchNE<true, true, 3, true>(grid, sms, p, qkv8On);
      else if (e8) tgLaunchNE<true, true, 2, true>(grid, sms, p);
      else if (lm == 3) tgLaunchNE<true, true, 3, false>(grid, sms, p);
      else if (lm == 2) tgLaunchNE<true, true, 2, false>(grid, sms, p);
      else if (lm == 1) tgLaunchNE<true, true, 1, false>(grid, sms, p);
      else tgLaunchNE<true, true, 0, false>(grid, sms, p);
    } else {
      if (lm == 3) p.tkTileSlot ? tgLaunchNE<false, false, 3, false, true>(grid, sms, p) : tgLaunchNE<false, false, 3, false>(grid, sms, p);
      else if (lm == 2) tgLaunchNE<false, false, 2, false>(grid, sms, p);
      else if (lm == 1) tgLaunchNE<false, false, 1, false>(grid, sms, p);
      else tgLaunchNE<false, false, 0, false>(grid, sms, p);
    }
    FUSE_GIN.done = true;
    return true;
  }
  if (FUSE_GIN.k8 && FUSE_GIN.q8) {
    static LF_TLS bool attr8 = false;
    if (!attr8) { smemAttrNamed((toutGin90K<true, true, 0>), (size_t)LayTG::SMEM, "tout90::toutGin90K8");
                  smemAttrNamed((toutGin90K<true, true, 1>), (size_t)LayTG::SMEM, "tout90::toutGin90K8");
                  smemAttrNamed((toutGin90K<true, true, 2>), (size_t)LayTG::SMEM, "tout90::toutGin90K8"); smemAttrNamed((toutGin90K<true, true, 3>), (size_t)LayTG::SMEM, "tout90::toutGin90K8"); attr8 = true; }
    static LF_TLS bool attrE8 = false;
    if (e8 && !attrE8) { smemAttrNamed((toutGin90K<true, true, 2, true>), (size_t)LayTG::SMEM, "tout90::toutGin90K8");
                         smemAttrNamed((toutGin90K<true, true, 3, true>), (size_t)LayTG::SMEM, "tout90::toutGin90K8"); attrE8 = true; }
    if (qkv8On) {
      if (tgQkv8_3wgEnv() != 0) {
        using L3Q = LayTG_<3, true, true>;
        static LF_TLS bool attrE8Q3 = false;
        if (!attrE8Q3) { smemAttrNamed((toutGin90K<true, true, 3, true, false, 3, false, true, 3, 0>), (size_t)L3Q::SMEM, "tout90::toutGin90K8_H3Q8"); attrE8Q3 = true; }
        const unsigned g3 = (unsigned)std::min((p.tiles + 2) / 3, sms);
        trunkPdlLaunch<1>((toutGin90K<true, true, 3, true, false, 3, false, true, 3, 0>), dim3(g3), dim3(L3Q::NTHR), (size_t)L3Q::SMEM, p);
      } else {
        using L2Q = LayTG_<2, false, true>;
        static LF_TLS bool attrE8Q2 = false;
        if (!attrE8Q2) { smemAttrNamed((toutGin90K<true, true, 3, true, false, 3, false, true, 2, 0>), (size_t)L2Q::SMEM, "tout90::toutGin90K8_H2Q8"); attrE8Q2 = true; }
        trunkPdlLaunch<1>((toutGin90K<true, true, 3, true, false, 3, false, true, 2, 0>), dim3(grid), dim3(L2Q::NTHR), (size_t)L2Q::SMEM, p);
      }
    } else if (e8 && lm == 3 && tgH > 0) {
      static LF_TLS bool attrE8H2 = false;
      if (!attrE8H2) { smemAttrNamed((toutGin90K<true, true, 3, true, false, 0, false, true, 2>), (size_t)LayTG::SMEM, "tout90::toutGin90K8_H2"); attrE8H2 = true; }
      trunkPdlLaunch<1>((toutGin90K<true, true, 3, true, false, 0, false, true, 2>), dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
    } else if (e8 && lm == 3) trunkPdlLaunch<1>(toutGin90K<true, true, 3, true>, dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
    else if (e8) trunkPdlLaunch<1>(toutGin90K<true, true, 2, true>, dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
    else if (lm == 3) trunkPdlLaunch<1>(toutGin90K<true, true, 3>, dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
    else if (lm == 2) trunkPdlLaunch<1>(toutGin90K<true, true, 2>, dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
    else if (lm == 1) trunkPdlLaunch<1>(toutGin90K<true, true, 1>, dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
    else trunkPdlLaunch<1>(toutGin90K<true, true, 0>, dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
  } else {
    static LF_TLS bool attr16 = false;
    if (!attr16) { smemAttrNamed((toutGin90K<false, false, 0>), (size_t)LayTG::SMEM, "tout90::toutGin90K16");
                   smemAttrNamed((toutGin90K<false, false, 1>), (size_t)LayTG::SMEM, "tout90::toutGin90K16");
                   smemAttrNamed((toutGin90K<false, false, 2>), (size_t)LayTG::SMEM, "tout90::toutGin90K16"); smemAttrNamed((toutGin90K<false, false, 3>), (size_t)LayTG::SMEM, "tout90::toutGin90K16"); attr16 = true; }
    auto goGen16 = [&](auto qpkTag) {
      constexpr bool QPK = decltype(qpkTag)::value;
      if (kvRnd16On(L)) {
        if (tgH > 0) {
          static LF_TLS bool attr16KvH2 = false;
          if (!attr16KvH2) { smemAttrNamed((toutGin90K<false, false, 3, false, false, 0, true, true, 2, 0, QPK>), (size_t)LayTG::SMEM, "tout90::toutGin90K16_KVH2"); attr16KvH2 = true; }
          trunkPdlLaunch<1>((toutGin90K<false, false, 3, false, false, 0, true, true, 2, 0, QPK>), dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
        } else {
          static LF_TLS bool attr16Kv = false;
          if (!attr16Kv) { smemAttrNamed((toutGin90K<false, false, 3, false, false, 0, true, false, 2, 0, QPK>), (size_t)LayTG::SMEM, "tout90::toutGin90K16_KV"); attr16Kv = true; }
          trunkPdlLaunch<1>((toutGin90K<false, false, 3, false, false, 0, true, false, 2, 0, QPK>), dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
        }
      } else if (tgH > 0) {
        static LF_TLS bool attr16H2 = false;
        if (!attr16H2) { smemAttrNamed((toutGin90K<false, false, 3, false, false, 0, false, true, 2, 0, QPK>), (size_t)LayTG::SMEM, "tout90::toutGin90K16_H2"); attr16H2 = true; }
        trunkPdlLaunch<1>((toutGin90K<false, false, 3, false, false, 0, false, true, 2, 0, QPK>), dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
      } else {
        if constexpr (QPK) {
          static LF_TLS bool attr16Pk = false;
          if (!attr16Pk) { smemAttrNamed((toutGin90K<false, false, 3, false, false, 0, false, false, 2, 0, true>), (size_t)LayTG::SMEM, "tout90::toutGin90K16_PK"); attr16Pk = true; }
        }
        trunkPdlLaunch<1>((toutGin90K<false, false, 3, false, false, 0, false, false, 2, 0, QPK>), dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
      }
    };
    if (lm == 3) { if (p.qPk) goGen16(std::true_type{}); else goGen16(std::false_type{}); }
    else if (lm == 2) trunkPdlLaunch<1>(toutGin90K<false, false, 2>, dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
    else if (lm == 1) trunkPdlLaunch<1>(toutGin90K<false, false, 1>, dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
    else trunkPdlLaunch<1>(toutGin90K<false, false, 0>, dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
  }
  FUSE_GIN.done = true;
  return true;
}
inline LF_TLS FuseTin16 FUSE_TIN16;

inline bool canFuseTin16(int L, int Lp) {
  static const bool hopper = hopperKernels();
  return hopper && FUSE_TIN16.want && FUSE_TIN16.L == L && FUSE_TIN16.Lp == Lp && L >= h90TriMin() && (Lp % 16) == 0;
}

inline bool tt16HaccOn() {
  static const bool on = !(getenv("AF3_TT16_HACC") && !atoi(getenv("AF3_TT16_HACC")));
  return on;
}

inline bool runGatedTin16_3WG(const __nv_bfloat16* prodT, const float* gc, const float* bc, const float* gi, const float* bi,
                              const half* Wout, const half* Wg, float* pair, int L, int Lp) {
  if (!canFuseTin16(L, Lp) || !FUSE_TIN16.use3wg || !FUSE_TIN16.a16 || !FUSE_TIN16.b16 || !FUSE_TIN16.packedWin) return false;
  const Folded fo = foldLn(Wout, gc, bc, nullptr);
  const Folded fg = foldLn(Wg, gi, bi, nullptr);
  const uint64_t plane = (uint64_t)Lp * Lp;
  if (L < Lp) {
    static LF_TLS std::set<std::tuple<const void*, const void*, int, int>> zeroed;
    static LF_TLS const bool hookZ = (FORGET_HOOKS.push_back([] { zeroed.clear(); }), GEOM_HOOKS.push_back([] { zeroed.clear(); }), true);
    (void)hookZ;
    if (zeroed.insert(std::make_tuple((const void*)FUSE_TIN16.a16, (const void*)FUSE_TIN16.b16, L, Lp)).second) {
      CK(cudaMemsetAsync(FUSE_TIN16.a16, 0, plane * C * 2, STREAM));
      CK(cudaMemsetAsync(FUSE_TIN16.b16, 0, plane * C * 2, STREAM));
    }
  }
  ParamsTT16_3 p{};
  p.mprod = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prodT, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                       { 64, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mp    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { (uint64_t)C * 2, (uint64_t)L * C * 2 },
                       { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwo   = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, fo.w, { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                       { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwg   = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, fg.w, { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                       { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwin  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, FUSE_TIN16.packedWin, { (uint64_t)C, 512, 1 }, { (uint64_t)C * 2, (uint64_t)512 * C * 2 },
                       { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.ma    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, FUSE_TIN16.a16, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                       { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mb    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, FUSE_TIN16.b16, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                       { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.ob = fo.bias; p.gb = fg.bias; p.mask = FUSE_TIN16.mask; p.multSqrt = TOMA_MULT_SQRT;
  p.L = L; p.Lp = Lp; p.tilesRow = (Lp + 63) / 64; p.tiles = L * p.tilesRow;
  p.ptrimBits = pTrim16Bits(L);
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  if (pTrim16On(L)) {
    if (tt16HaccOn()) {
      if (lnTrim16On(L)) {
        static LF_TLS bool attrPHL = false;
        if (!attrPHL) { smemAttrNamed((toutgTin90K16_3WG<true, true, true>), (size_t)LayTT16_3::SMEM, "tout90::toutgTin90K16_3WG<PTRIM,HACC,LNTR>"); attrPHL = true; }
        trunkPdlLaunch<1>((toutgTin90K16_3WG<true, true, true>), dim3((unsigned)std::min((p.tiles + LayTT16_3::R - 1) / LayTT16_3::R, sms)), dim3(LayTT16_3::NTHR), (size_t)LayTT16_3::SMEM, p);
      } else {
      static LF_TLS bool attrPH = false;
      if (!attrPH) { smemAttrNamed((toutgTin90K16_3WG<true, true>), (size_t)LayTT16_3::SMEM, "tout90::toutgTin90K16_3WG<PTRIM,HACC>"); attrPH = true; }
      trunkPdlLaunch<1>((toutgTin90K16_3WG<true, true>), dim3((unsigned)std::min((p.tiles + LayTT16_3::R - 1) / LayTT16_3::R, sms)), dim3(LayTT16_3::NTHR), (size_t)LayTT16_3::SMEM, p);
      }
    } else {
      if (lnTrim16On(L)) {
        static LF_TLS bool attrPL = false;
        if (!attrPL) { smemAttrNamed((toutgTin90K16_3WG<true, false, true>), (size_t)LayTT16_3::SMEM, "tout90::toutgTin90K16_3WG<PTRIM,LNTR>"); attrPL = true; }
        trunkPdlLaunch<1>((toutgTin90K16_3WG<true, false, true>), dim3((unsigned)std::min((p.tiles + LayTT16_3::R - 1) / LayTT16_3::R, sms)), dim3(LayTT16_3::NTHR), (size_t)LayTT16_3::SMEM, p);
      } else {
      static LF_TLS bool attrP = false;
      if (!attrP) { smemAttrNamed((toutgTin90K16_3WG<true, false>), (size_t)LayTT16_3::SMEM, "tout90::toutgTin90K16_3WG<PTRIM>"); attrP = true; }
      trunkPdlLaunch<1>((toutgTin90K16_3WG<true, false>), dim3((unsigned)std::min((p.tiles + LayTT16_3::R - 1) / LayTT16_3::R, sms)), dim3(LayTT16_3::NTHR), (size_t)LayTT16_3::SMEM, p);
      }
    }
  } else {
    static LF_TLS bool attr = false;
    if (!attr) { smemAttrNamed((toutgTin90K16_3WG<false, false>), (size_t)LayTT16_3::SMEM, "tout90::toutgTin90K16_3WG"); attr = true; }
    trunkPdlLaunch<1>((toutgTin90K16_3WG<false, false>), dim3((unsigned)std::min((p.tiles + LayTT16_3::R - 1) / LayTT16_3::R, sms)), dim3(LayTT16_3::NTHR), (size_t)LayTT16_3::SMEM, p);
  }
  FUSE_TIN16.done = true;
  return true;
}

inline bool canProdP8Tin16(int L, int Lp) {
  return canFuseTin16(L, Lp) && FUSE_TIN16.use3wg && FUSE_TIN16.packedWin != nullptr &&
         pTrim16On(L) && tt16HaccOn() && L >= 384 && (Lp % 16) == 0;
}

inline bool runGatedTin16_3WgPb8(const __nv_bfloat16* prodT, const float* gc, const float* bc, const float* gi, const float* bi,
                                 const half* Wout, const half* Wg, float* pair, int L, int Lp) {
  if (!canProdP8Tin16(L, Lp) || !FUSE_TIN16.a16 || !FUSE_TIN16.b16) return false;
  const Folded fo = foldLn(Wout, gc, bc, nullptr);
  const Folded fg = foldLn(Wg, gi, bi, nullptr);
  const uint64_t plane = (uint64_t)Lp * Lp;
  if (L < Lp) {
    static LF_TLS std::set<std::tuple<const void*, const void*, int, int>> zeroed;
    static LF_TLS const bool hookZ = (FORGET_HOOKS.push_back([] { zeroed.clear(); }), GEOM_HOOKS.push_back([] { zeroed.clear(); }), true);
    (void)hookZ;
    if (zeroed.insert(std::make_tuple((const void*)FUSE_TIN16.a16, (const void*)FUSE_TIN16.b16, L, Lp)).second) {
      CK(cudaMemsetAsync(FUSE_TIN16.a16, 0, plane * C * 2, STREAM));
      CK(cudaMemsetAsync(FUSE_TIN16.b16, 0, plane * C * 2, STREAM));
    }
  }
  ParamsTT16P8 p{};
  p.mprod = (PROD_P8.mode == 2)
    ? tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, prodT, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp, plane },
                 { 64, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_64B)
    : tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prodT, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                 { 64, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mp    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { (uint64_t)C * 2, (uint64_t)L * C * 2 },
                       { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwo   = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, fo.w, { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                       { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwg   = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, fg.w, { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                       { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwin  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, FUSE_TIN16.packedWin, { (uint64_t)C, 512, 1 }, { (uint64_t)C * 2, (uint64_t)512 * C * 2 },
                       { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.ma    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, FUSE_TIN16.a16, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                       { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mb    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, FUSE_TIN16.b16, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                       { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.ob = fo.bias; p.gb = fg.bias; p.mask = FUSE_TIN16.mask; p.multSqrt = TOMA_MULT_SQRT; p.dAmax = PROD_P8.dAmax; p.dEpsScaled = PROD_P8.dEpsScaled;
  p.L = L; p.Lp = Lp; p.tilesRow = (Lp + 63) / 64; p.tiles = L * p.tilesRow;
  p.ptrimBits = pTrim16Bits(L);
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  const unsigned gr = (unsigned)std::min((p.tiles + LayTT16_3::R - 1) / LayTT16_3::R, sms);
  if (lnTrim16On(L)) {
    if (PROD_P8.mode == 2) {
      static LF_TLS bool attrP2L = false;
      if (!attrP2L) { smemAttrNamed((toutgTin90K16_3WgPb8<2, true>), (size_t)LayTT16_3::SMEM, "tout90::toutgTin90K16_3WgPb8<2,LNTR>"); attrP2L = true; }
      trunkPdlLaunch<1>((toutgTin90K16_3WgPb8<2, true>), dim3(gr), dim3(LayTT16_3::NTHR), (size_t)LayTT16_3::SMEM, p);
    } else {
      static LF_TLS bool attrP1L = false;
      if (!attrP1L) {
        smemAttrNamed((toutgTin90K16_3WgPb8<1, true>), (size_t)LayTT16_3::SMEM, "tout90::toutgTin90K16_3WgPb8<1,LNTR>");
        smemAttrNamed((toutgTin90K16_3WgPb8<2, true>), (size_t)LayTT16_3::SMEM, "tout90::toutgTin90K16_3WgPb8<2,LNTR>");
        attrP1L = true;
      }
      trunkPdlLaunch<1>((toutgTin90K16_3WgPb8<1, true>), dim3(gr), dim3(LayTT16_3::NTHR), (size_t)LayTT16_3::SMEM, p);
    }
  } else if (PROD_P8.mode == 2) {
    static LF_TLS bool attrP2 = false;
    if (!attrP2) { smemAttrNamed((toutgTin90K16_3WgPb8<2, false>), (size_t)LayTT16_3::SMEM, "tout90::toutgTin90K16_3WgPb8<2>"); attrP2 = true; }
    trunkPdlLaunch<1>((toutgTin90K16_3WgPb8<2, false>), dim3(gr), dim3(LayTT16_3::NTHR), (size_t)LayTT16_3::SMEM, p);
  } else {
    static LF_TLS bool attrP1 = false;
    if (!attrP1) {
      smemAttrNamed((toutgTin90K16_3WgPb8<1, false>), (size_t)LayTT16_3::SMEM, "tout90::toutgTin90K16_3WgPb8<1>");
      smemAttrNamed((toutgTin90K16_3WgPb8<2, false>), (size_t)LayTT16_3::SMEM, "tout90::toutgTin90K16_3WgPb8<2>");
      attrP1 = true;
    }
    trunkPdlLaunch<1>((toutgTin90K16_3WgPb8<1, false>), dim3(gr), dim3(LayTT16_3::NTHR), (size_t)LayTT16_3::SMEM, p);
  }
  PROD_P8.ran = true;
  FUSE_TIN16.done = true;
  return true;
}

inline bool runGatedTin16(const __nv_bfloat16* prodT, const float* gc, const float* bc, const float* gi, const float* bi,
                          const half* Wout, const half* Wg, float* pair, int L, int Lp) {
  if (FUSE_TIN16.use3wg && PROD_P8.mode >= 1 && PROD_P8.mode <= 2 && runGatedTin16_3WgPb8(prodT, gc, bc, gi, bi, Wout, Wg, pair, L, Lp)) return true;
  if (FUSE_TIN16.use3wg) return runGatedTin16_3WG(prodT, gc, bc, gi, bi, Wout, Wg, pair, L, Lp);
  if (!canFuseTin16(L, Lp) || !FUSE_TIN16.a16 || !FUSE_TIN16.b16) return false;
  const uint64_t plane = (uint64_t)Lp * Lp;
  const bool useEdge = (L % 64) >= 1 && (L % 64) <= 16;
  ParamsTT16 p{};
  p.mprod  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prodT, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                        { 64, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mprodE = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prodT, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                        { 16, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.mp     = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { (uint64_t)C * 2, (uint64_t)L * C * 2 },
                        { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
  const uint64_t fast = C * 2, slow = fast * (uint64_t)L;
  p.mpE    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { slow, fast },
                        { 64, 16, 4 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwo    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(Wout, C, C, wRound16(16)), { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                        { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwg    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(Wg, C, C, wRound16(16)), { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                        { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwin   = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, FUSE_TIN16.packedWin, { (uint64_t)C, 512, 1 }, { (uint64_t)C * 2, (uint64_t)512 * C * 2 },
                        { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.ma     = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, FUSE_TIN16.a16, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                        { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.mb     = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, FUSE_TIN16.b16, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                        { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.maE    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, FUSE_TIN16.a16, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                        { 16, 4, 64 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.mbE    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, FUSE_TIN16.b16, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                        { 16, 4, 64 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.gc = gc; p.bc = bc; p.gi = gi; p.bi = bi; p.g_in = FUSE_TIN16.g_in; p.b_in = FUSE_TIN16.b_in; p.mask = FUSE_TIN16.mask; p.multSqrt = TOMA_MULT_SQRT;
  p.prodPtr = reinterpret_cast<const uint8_t*>(prodT);
  p.a = reinterpret_cast<uint16_t*>(FUSE_TIN16.a16); p.b = reinterpret_cast<uint16_t*>(FUSE_TIN16.b16);
  p.L = L; p.Lp = Lp;
  p.bodyCols = useEdge ? (L / 64) : ((Lp + 63) / 64);
  p.bodyTiles = L * p.bodyCols;
  p.edgeTiles = useEdge ? ((L + 3) / 4) : 0;
  p.tiles = p.bodyTiles + p.edgeTiles;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  const unsigned grid = (unsigned)std::min((p.tiles + LayTT16::R - 1) / LayTT16::R, sms);
  if (useEdge) {
    static LF_TLS bool attrE = false;
    if (!attrE) { smemAttrNamed((toutgTin90K16<true>), (size_t)LayTT16::SMEM, "tout90::toutgTin90K16<E>"); attrE = true; }
    trunkPdlLaunch<1>(toutgTin90K16<true>, dim3(grid), dim3(LayTT16::NTHR), (size_t)LayTT16::SMEM, p);
  } else {
    static LF_TLS bool attr = false;
    if (!attr) { smemAttrNamed((toutgTin90K16<false>), (size_t)LayTT16::SMEM, "tout90::toutgTin90K16"); attr = true; }
    trunkPdlLaunch<1>(toutgTin90K16<false>, dim3(grid), dim3(LayTT16::NTHR), (size_t)LayTT16::SMEM, p);
  }
  FUSE_TIN16.done = true;
  return true;
}
inline LF_TLS FuseTin8 FUSE_TIN8;

inline int tt8HaccEnv() {
  static const int v = [] { const char* s = getenv("AF3_TT8_HACC"); return s ? atoi(s) : 1; }();
  return v;
}
inline int tt8HaccMin() {
  static const int v = [] { const char* s = getenv("AF3_TT8_MIN"); return s ? atoi(s) : 192; }();
  return v;
}

// (GENIE: toutgTin90K8H with R=2 warpgroups and a double-buffered z tile - the next tile's z load goes out a whole tile ahead.
//  Same per-tile math, same bytes. Default on from L >= AF3_TT8_DZ_MIN (500; at 400 the 2-warpgroup grid has too few tiles per
//  warpgroup and loses); AF3_TT8_DZ=0 off, 1 on at every length)
inline bool tt8DzOn(int L) {
  static const int e = getenv("AF3_TT8_DZ") ? atoi(getenv("AF3_TT8_DZ")) : -1;
  static const int mn = getenv("AF3_TT8_DZ_MIN") ? atoi(getenv("AF3_TT8_DZ_MIN")) : 500;
  return e > 0 || (e < 0 && L >= mn);
}
inline bool canFuseTin8(int L, int Lp, const float* gc, const float* bc, const float* gi, const float* bi,
                        const half* Wout, const half* Wg) {
  static const bool hopper = hopperKernels();
#if !defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST
  static const bool fold = !getenv("AF3_TOUT_FOLD") || atoi(getenv("AF3_TOUT_FOLD"));
#else
  constexpr bool fold = false;
#endif
  if (!hopper || !fold || !FUSE_TIN8.want || !FUSE_TIN8.win8 || !e8On()) return false;
  if (FUSE_TIN8.L != L || FUSE_TIN8.Lp != Lp || L < h90TriMin() || (Lp % 16) != 0) return false;
  const Folded fo = foldLn(Wout, gc, bc, nullptr);
  const Folded fg = foldLn(Wg, gi, bi, nullptr);
  const E8W eo = e8Weight(fo.w), eg = e8Weight(fg.w);
  return eo.w && eg.w;
}

inline bool runGatedTin8(const __nv_bfloat16* prodT, const float* gc, const float* bc, const float* gi, const float* bi,
                         const half* Wout, const half* Wg, float* pair, int L, int Lp) {
  if (!FUSE_TIN8.want || !FUSE_TIN8.a8 || !FUSE_TIN8.b8 || !FUSE_TIN8.win8) return false;
  if (!canFuseTin8(L, Lp, gc, bc, gi, bi, Wout, Wg)) return false;
  const Folded fo = foldLn(Wout, gc, bc, nullptr);
  const Folded fg = foldLn(Wg, gi, bi, nullptr);
  const E8W eo = e8Weight(fo.w), eg = e8Weight(fg.w);
  if (!eo.w || !eg.w) return false;
  const uint64_t plane = (uint64_t)Lp * Lp;
  ParamsTT8 p{};
  p.dAmax = PROD_P8.dAmax;
  p.dEpsScaled = PROD_P8.dEpsScaled;
  p.i8A = PROD_P8.i8A; p.i8B = PROD_P8.i8B; p.i8D = PROD_P8.i8D;
  p.mprod = (PROD_P8.mode >= 2)
    ? tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, prodT, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp, plane },
                 { 64, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_64B)
    : tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prodT, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                 { 64, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mp    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { (uint64_t)C * 2, (uint64_t)L * C * 2 },
                       { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwo   = e8Map(eo.w);
  p.mwg   = e8Map(eg.w);
  p.mwin  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_TIN8.win8, { (uint64_t)C, 512, 1 },
                       { (uint64_t)C, (uint64_t)512 * C }, { 128, 256, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.ma    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_TIN8.a8, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp, plane },
                       { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_64B);
  p.mb    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_TIN8.b8, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp, plane },
                       { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_64B);
  p.ob = fo.bias; p.gb = fg.bias; p.mask = FUSE_TIN8.mask; p.multSqrt = TOMA_MULT_SQRT;
  p.L = L; p.Lp = Lp; p.tilesRow = (L + 63) / 64; p.tiles = L * p.tilesRow;
  p.e8io = eo.inv; p.e8kg = bf16x2Pow2(0.5f * eg.inv);
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  const bool useH = lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
                    tt8HaccEnv() > 0 && L >= tt8HaccMin();
  const dim3 gr((unsigned)std::min((p.tiles + LayTT8::R - 1) / LayTT8::R, sms));
  if (PROD_P8.mode == 3 && !(useH && p.i8A && p.i8B && p.i8D)) return false;
  if (useH) {
    PROD_P8.i8Able = true;
    if (PROD_P8.mode == 3) {
      static LF_TLS bool attrHP3 = false;
      if (!attrHP3) {
        smemAttrNamed((toutgTin90K8H<3>),    (size_t)LayTT8::SMEM_I8, "tout90::toutgTin90K8H<3>");
        smemAttrNamed((toutgTin90K8H<3, 2>), (size_t)LayTT8::SMEM_I8, "tout90::toutgTin90K8H<3,T2>");
        smemAttrNamed((toutgTin90K8H<3, 3>), (size_t)LayTT8::SMEM_I8, "tout90::toutgTin90K8H<3,T3>");
        smemAttrNamed((toutgTin90K8H<3, 4>), (size_t)LayTT8::SMEM_I8, "tout90::toutgTin90K8H<3,T4>");
        attrHP3 = true;
      }
      const int i8t = i8TrimMode();
      if (tt8DzOn(L) && i8t == 0) {
        static LF_TLS bool attrDZ = false;
        if (!attrDZ) { smemAttrNamed((toutgTin90K8H<3, 0, 1>), (size_t)LayTT8D::SMEM_I8, "tout90::toutgTin90K8H<3,DZ>"); attrDZ = true; }
        const dim3 grD((unsigned)std::min((p.tiles + LayTT8D::R - 1) / LayTT8D::R, sms));
        trunkPdlLaunch<1>((toutgTin90K8H<3, 0, 1>), grD, dim3(LayTT8D::NTHR), (size_t)LayTT8D::SMEM_I8, p);
      } else if (i8t == 4) trunkPdlLaunch<1>((toutgTin90K8H<3, 4>), gr, dim3(LayTT8::NTHR), (size_t)LayTT8::SMEM_I8, p);
      else if (i8t == 3) trunkPdlLaunch<1>((toutgTin90K8H<3, 3>), gr, dim3(LayTT8::NTHR), (size_t)LayTT8::SMEM_I8, p);
      else if (i8t == 2) trunkPdlLaunch<1>((toutgTin90K8H<3, 2>), gr, dim3(LayTT8::NTHR), (size_t)LayTT8::SMEM_I8, p);
      else               trunkPdlLaunch<1>((toutgTin90K8H<3>),    gr, dim3(LayTT8::NTHR), (size_t)LayTT8::SMEM_I8, p);
      PROD_P8.ran = true;
    } else if (PROD_P8.mode == 2) {
      static LF_TLS bool attrHP2 = false;
      if (tt8DzOn(L)) {
        static LF_TLS bool attrDZ2 = false;
        if (!attrDZ2) { smemAttrNamed((toutgTin90K8H<2, 0, 1>), (size_t)LayTT8D::SMEM, "tout90::toutgTin90K8H<2,DZ>"); attrDZ2 = true; }
        const dim3 grD((unsigned)std::min((p.tiles + LayTT8D::R - 1) / LayTT8D::R, sms));
        trunkPdlLaunch<1>((toutgTin90K8H<2, 0, 1>), grD, dim3(LayTT8D::NTHR), (size_t)LayTT8D::SMEM, p);
      } else {
      if (!attrHP2) { smemAttrNamed(toutgTin90K8H<2>, (size_t)LayTT8::SMEM, "tout90::toutgTin90K8H<2>"); attrHP2 = true; }
      trunkPdlLaunch<1>(toutgTin90K8H<2>, gr, dim3(LayTT8::NTHR), (size_t)LayTT8::SMEM, p);
      }
      PROD_P8.ran = true;
    } else if (PROD_P8.mode == 1) {
      static LF_TLS bool attrHP1 = false;
      if (!attrHP1) {
        smemAttrNamed(toutgTin90K8H<1>, (size_t)LayTT8::SMEM, "tout90::toutgTin90K8H<1>");
        smemAttrNamed(toutgTin90K8H<2>, (size_t)LayTT8::SMEM, "tout90::toutgTin90K8H<2>");
        attrHP1 = true;
      }
      trunkPdlLaunch<1>(toutgTin90K8H<1>, gr, dim3(LayTT8::NTHR), (size_t)LayTT8::SMEM, p);
      PROD_P8.ran = true;
    } else {
      static LF_TLS bool attrH = false;
      if (!attrH) { smemAttrNamed(toutgTin90K8H<0>, (size_t)LayTT8::SMEM, "tout90::toutgTin90K8H"); attrH = true; }
      trunkPdlLaunch<1>(toutgTin90K8H<0>, gr, dim3(LayTT8::NTHR), (size_t)LayTT8::SMEM, p);
    }
  } else {
    if (PROD_P8.mode == 2) {
      static LF_TLS bool attrP2 = false;
      if (!attrP2) { smemAttrNamed(toutgTin90K8<2>, (size_t)LayTT8::SMEM, "tout90::toutgTin90K8<2>"); attrP2 = true; }
      trunkPdlLaunch<1>(toutgTin90K8<2>, gr, dim3(LayTT8::NTHR), (size_t)LayTT8::SMEM, p);
      PROD_P8.ran = true;
    } else if (PROD_P8.mode == 1) {
      static LF_TLS bool attrP1 = false;
      if (!attrP1) {
        smemAttrNamed(toutgTin90K8<1>, (size_t)LayTT8::SMEM, "tout90::toutgTin90K8<1>");
        smemAttrNamed(toutgTin90K8<2>, (size_t)LayTT8::SMEM, "tout90::toutgTin90K8<2>");
        attrP1 = true;
      }
      trunkPdlLaunch<1>(toutgTin90K8<1>, gr, dim3(LayTT8::NTHR), (size_t)LayTT8::SMEM, p);
      PROD_P8.ran = true;
    } else {
      static LF_TLS bool attr = false;
      if (!attr) { smemAttrNamed(toutgTin90K8<0>, (size_t)LayTT8::SMEM, "tout90::toutgTin90K8"); attr = true; }
      trunkPdlLaunch<1>(toutgTin90K8<0>, gr, dim3(LayTT8::NTHR), (size_t)LayTT8::SMEM, p);
    }
  }
  FUSE_TIN8.done = true;
  return true;
}

template <int R, int NST>
inline bool runGated(bool pair16, const __nv_bfloat16* prod, const float* gc, const float* bc, const float* gi, const float* bi,
                     const half* Wout, const half* Wg, float* pair, int L, int Lp, const float* ob, const float* gb) {
  static const bool hopper = hopperKernels();
  if (!hopper || !pair16 || L < h90TriMin() || Lp % 8) return false;
  if (FUSE_TIN8.want && !FUSE_TIN8.done && !ob && !gb && runGatedTin8(prod, gc, bc, gi, bi, Wout, Wg, pair, L, Lp)) return true;
  if (FUSE_TIN16.want && !FUSE_TIN16.done && !ob && !gb && runGatedTin16(prod, gc, bc, gi, bi, Wout, Wg, pair, L, Lp)) return true;
  if (FUSE_GIN.want && !ob && !gb && runGatedGin(prod, gc, bc, gi, bi, Wout, Wg, pair, L, Lp)) return true;
  using LY = LayG<R, NST>;
  const uint64_t plane = (uint64_t)Lp * Lp;
#if !defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST
  static const bool fold = !getenv("AF3_TOUT_FOLD") || atoi(getenv("AF3_TOUT_FOLD"));
#else
  constexpr bool fold = false;                                             // (the slow form keeps the scale and offset in the kernel)
#endif
  if (R == 2 && NST == 2 && fold && !ob && !gb && !e8On() && PROD_P8.mode >= 1 && PROD_P8.mode <= 2 && canProdP8Tout16(L, Lp)) {
    const Folded fo = foldLn(Wout, gc, bc, nullptr);
    const Folded fg = foldLn(Wg, gi, bi, nullptr);
    ParamsGPb8 p{};
    p.mprod = (PROD_P8.mode == 2)
      ? tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, prod, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp, plane }, { 64, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_64B)
      : tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 }, { 64, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mp  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { (uint64_t)C * 2, (uint64_t)L * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mwo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, fo.w, { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, fg.w, { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.ob = fo.bias; p.gb = fg.bias; p.dAmax = PROD_P8.dAmax; p.dEpsScaled = PROD_P8.dEpsScaled;
    p.L = L; p.Lp = Lp; p.tilesRow = (L + 63) / 64; p.tiles = L * p.tilesRow;
    static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
    if (lnTrim16On(L)) {
      if (PROD_P8.mode == 2) {
        static LF_TLS bool attrP2L = false;
        if (!attrP2L) { smemAttrNamed((toutg90Pb8K<2, true>), (size_t)LY::SMEM, "tout90::toutg90Pb8K<2,LNTR>"); attrP2L = true; }
        trunkPdlLaunch<1>((toutg90Pb8K<2, true>), dim3((unsigned)std::min(p.tiles, sms)), dim3(LY::NTHR), (size_t)LY::SMEM, p);
      } else {
        static LF_TLS bool attrP1L = false;
        if (!attrP1L) {
          smemAttrNamed((toutg90Pb8K<1, true>), (size_t)LY::SMEM, "tout90::toutg90Pb8K<1,LNTR>");
          smemAttrNamed((toutg90Pb8K<2, true>), (size_t)LY::SMEM, "tout90::toutg90Pb8K<2,LNTR>");
          attrP1L = true;
        }
        trunkPdlLaunch<1>((toutg90Pb8K<1, true>), dim3((unsigned)std::min(p.tiles, sms)), dim3(LY::NTHR), (size_t)LY::SMEM, p);
      }
    } else if (PROD_P8.mode == 2) {
      static LF_TLS bool attrP2 = false;
      if (!attrP2) { smemAttrNamed((toutg90Pb8K<2, false>), (size_t)LY::SMEM, "tout90::toutg90Pb8K<2>"); attrP2 = true; }
      trunkPdlLaunch<1>((toutg90Pb8K<2, false>), dim3((unsigned)std::min(p.tiles, sms)), dim3(LY::NTHR), (size_t)LY::SMEM, p);
    } else {
      static LF_TLS bool attrP1 = false;
      if (!attrP1) {
        smemAttrNamed((toutg90Pb8K<1, false>), (size_t)LY::SMEM, "tout90::toutg90Pb8K<1>");
        smemAttrNamed((toutg90Pb8K<2, false>), (size_t)LY::SMEM, "tout90::toutg90Pb8K<2>");
        attrP1 = true;
      }
      trunkPdlLaunch<1>((toutg90Pb8K<1, false>), dim3((unsigned)std::min(p.tiles, sms)), dim3(LY::NTHR), (size_t)LY::SMEM, p);
    }
    PROD_P8.ran = true;
    return true;
  }
  ParamsG p;
  p.mprod = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 }, { 64, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { (uint64_t)C * 2, (uint64_t)L * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  Folded fo{ nullptr, nullptr }, fg{ nullptr, nullptr };
  if (fold) { fo = foldLn(Wout, gc, bc, ob); fg = foldLn(Wg, gi, bi, gb); }
  E8W eo, eg;
  bool e8 = fold && e8On();
  if (e8) { eo = e8Weight(fo.w); eg = e8Weight(fg.w); e8 = eo.w && eg.w; }
  p.mwo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, fold ? fo.w : ptc::kMajor(Wout, C, C), { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                     { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, fold ? fg.w : ptc::kMajor(Wg, C, C), { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                     { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.gc = gc; p.bc = bc; p.gi = gi; p.bi = bi; p.ob = fold ? fo.bias : ob; p.gb = fold ? fg.bias : gb; p.L = L; p.Lp = Lp; p.tilesRow = (L + 63) / 64; p.tiles = L * p.tilesRow;
  if (e8) { p.mwo = e8Map(eo.w); p.mwg = e8Map(eg.w); p.e8io = eo.inv; p.e8kg = bf16x2Pow2(0.5f * eg.inv); }
  p.tailRows = 0;
  static const bool tailOn = !(getenv("AF3_TOUT_TAIL") && !atoi(getenv("AF3_TOUT_TAIL")));
  // (GH200 C109, same binary, 3 rounds x 3 warm folds, bytes 19/19 equal everywhere: 200 (w 8) trunk -1.0 ms 8b and 16b, total
  // -0.41 / -0.44%; 400 (w 16), 600 (w 24 -> 32), 800 (w 32) flat to +0.3% - so only the 8-wide tails. AF3_TOUT_TAIL=0: off)
  if (const int w = L % 64; tailOn && w > 0 && w <= 8) {
    const int wp = 8, rows = 64 / wp;
    p.mprodT = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                          { (uint32_t)wp, (uint32_t)rows, 128 }, CU_TENSOR_MAP_SWIZZLE_NONE);   // (rows of wp < 64: see pswz)
    p.mpT = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { (uint64_t)C * 2, (uint64_t)L * C * 2 },
                       { 64, (uint32_t)wp, (uint32_t)rows }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tilesRow = L / 64; p.tailRows = rows; p.tiles = L * p.tilesRow + (L + rows - 1) / rows;
  }
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed((toutg90K<R, NST, false>), (size_t)LY::SMEM, "tout90::toutg90K"); smemAttrNamed((toutg90K<R, NST, true>), (size_t)LY::SMEM, "tout90::toutg90K"); attr = true; }
  static LF_TLS bool attrE8 = false;
  if (e8 && !attrE8) { smemAttrNamed((toutg90K<R, NST, true, true>), (size_t)LY::SMEM, "tout90::toutg90K"); attrE8 = true; }
  if (e8) trunkPdlLaunch<1>(toutg90K<R, NST, true, true>, dim3((unsigned)std::min(p.tiles, sms)), dim3(LY::NTHR), (size_t)LY::SMEM, p);
  else if (fold) trunkPdlLaunch<1>(toutg90K<R, NST, true>, dim3((unsigned)std::min(p.tiles, sms)), dim3(LY::NTHR), (size_t)LY::SMEM, p);
  else trunkPdlLaunch<1>(toutg90K<R, NST, false>, dim3((unsigned)std::min(p.tiles, sms)), dim3(LY::NTHR), (size_t)LY::SMEM, p);
  return true;
}
}  // namespace tout90
