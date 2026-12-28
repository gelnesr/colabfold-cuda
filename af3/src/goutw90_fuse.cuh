#pragma once
// goutw90_fuse.cuh - the PIPELINE side of the wide transition fusion: the weight-pack cache and its
// release hook. It lives here rather than in goutw90_pack.cuh because goutw90_tu.cu is deliberately
// independent of common.cuh, so the TU cannot see FORGET_HOOKS. The TU gets the pack kernels; the
// pipeline gets the caching. Include from pairtrack.cuh only.
#include <cstdlib>
#include <map>
// NOT goutw90.cuh: it carries no include guard by this codebase's convention, and fusedtriangle.cuh
// has already included it one line above. Re-including it redefines every template in it.
#include "goutw90_pack.cuh"

namespace goutw90 {

// GENIE: runtime arm switches, so control and treatment are ONE binary and the comparison carries
// no build-to-build difference at all. Read once; neither is on unless the variable is exactly "1".
//   LF_NOWIDE=1   nothing wide arms: the stock cuBLAS projection and a separate transition.
//   LF_NOFUSET=1  the wide projection still runs, the transition fusion does not. (At C == 320 the
//                 projection gate itself requires the fusion, so there this equals LF_NOWIDE.)
static inline bool envIs1(const char* k) { const char* v = getenv(k); return v && v[0] == '1' && v[1] == 0; }
static inline bool envOffWide()  { static const bool v = envIs1("LF_NOWIDE");  return v; }
static inline bool envOffTrans() { static const bool v = envOffWide() || envIs1("LF_NOFUSET"); return v; }
// The transition fusion is PARKED and off by default: measured +27.6% at n=800 and +23.7% at
// n=1200 on Protenix-2 (C=256) against stock, and it corrupts memory at C=320 (Mol-1 dies in a
// later kernel). It stays reachable with LF_FUSET=1 so the kernel can be worked on, never by
// default. The wide PROJECTION beside it is a win and is NOT gated by this.
static inline bool envOnTrans() { static const bool v = !envOffWide() && envIs1("LF_FUSET"); return v; }

// Cached by W1's pointer, exactly as gout90's w8made is, and released through the same hook: the
// pack is paid once per weight, not once per call.
static inline TransW8 packTransE8Cached(const half* W1, const half* W2, int C, int I, cudaStream_t st) {
  static LF_TLS std::map<const half*, TransW8> made;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : made) { if (kv.second.w1) cudaFree(kv.second.w1); if (kv.second.w2) cudaFree(kv.second.w2); }
      made.clear();
    });
    hooked = true;
  }
  TransW8& m = made[W1];
  // kMajor is already width-generic and cached by the same weight pointer upstream; the pack wants
  // k-major input, so take it here rather than asking every caller to remember.
  // BOTH pointers: w1 alone as the readiness test would cache a pack whose W2 allocation
  // failed, and hold that null for the life of the process (KITE, issue 8 #8120917827).
  if (!m.w1 || !m.w2) {
    if (m.w1) cudaFree(m.w1);
    if (m.w2) cudaFree(m.w2);
    m = packTransE8(ptc::kMajor(W1, C, 2 * I), ptc::kMajor(W2, I, C), C, I, st);
  }
  return m;
}

}  // namespace goutw90
