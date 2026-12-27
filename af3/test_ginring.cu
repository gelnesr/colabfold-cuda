// test_ginring.cu - a standalone exactness probe for the stage-2 ring (goutw90_gin.cuh).
//
// Why this exists as its own binary. The stage-2 fusion's risk is not its arithmetic, it is its
// barrier topology: stage 1 hung at C == 128 because one mbarrier had its arrival site gated by
// a condition its wait site did not share (KITE, issue 8 #8120955583), and that hang was found by
// reading, not by the test. A ring driven by a warp-specialised producer has four ways to go
// wrong - slot addressing, phase parity, the empty-barrier arrival count, and the consumers-only
// rendezvous - and every one of them is testable WITHOUT the projection MMAs. So they are tested
// here first, at every shipped width, and the fused kernel is written on top of a ring that has
// already run.
//
// What it checks, per (C, RG, NSLOT):
//   1. Every consumer sees every tile, with the right bytes, in the right order. The checksum is
//      position-weighted, so a slot read one early or one late does not cancel out.
//   2. The ring survives MANY more tiles than it has slots, across several tile rows, which is
//      what exercises the monotonic `gt` phase arithmetic and the per-row rBar/xBar edges.
//   3. It terminates. A topology bug in this family presents as a hang, not as a wrong number,
//      so the harness runs each case under a watchdog and reports HANG as a failure.
//
// It has already earned its keep twice, before the fused kernel exists:
//   * the first version put the consumers' rBar arrival at the BOTTOM of the tile row, which
//     deadlocks on row 0 - see the comment on that arrival below;
//   * a hard-coded `setmaxnreg.inc 160` for every shape. It is exactly right at RG=3 and asks for
//     102,400 of a 62,464-register budget at RG=5, where it hangs rather than failing;
//   * a bare `mbarrier.expect_tx` where the codebase's barExpect is `mbarrier.arrive.expect_tx`,
//     which leaves every full barrier one arrival short - a hang with no wrong number anywhere;
//   * the first case list assumed WD == C and bf16 weights, and every wide shape came out over
//     budget. The shapes below are read off the shipped binary with cuobjdump instead.
//
// Build:
//   nvcc -std=c++17 -gencode arch=compute_90a,code=sm_90a -O2 --default-stream per-thread \
//        af3/test_ginring.cu -o tgr -ldl
// (-arch=sm_90a did NOT reach ptxas here - the emitted PTX came out .target sm_90 and every
//  setmaxnreg failed to assemble. The -gencode form is unambiguous.)
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <thread>
#include <chrono>
#include <unistd.h>
#include <cuda_runtime.h>

// Same preamble as test_goutw90x.cu: the goutw90 headers are written to be included after the
// TU's own common headers, not standalone. Pulling the TU in gives bf16, the tensor-map types
// and the mbarrier helpers, and costs only compile time - the probe launches none of its kernels.
#include "src/goutw90_tu.cu"

using namespace goutw90;

__device__ __forceinline__ void barInitP(uint64_t* b, uint32_t c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"((uint32_t)__cvta_generic_to_shared(b)), "r"(c) : "memory");
}
// ARRIVES as well as declaring the bytes. See the note on gbArriveExpect in goutw90_gin.cuh:
// a bare `mbarrier.expect_tx` leaves the barrier's single arrival outstanding and the ring hangs.
__device__ __forceinline__ void barArriveExpectP(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n.reg .b64 st;\nmbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" ::"r"(
                   (uint32_t)__cvta_generic_to_shared(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void barWaitP(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"((uint32_t)__cvta_generic_to_shared(b)), "r"(phase) : "memory");
}
__device__ __forceinline__ void barArriveEP(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"((uint32_t)__cvta_generic_to_shared(b)) : "memory");
}
__device__ __forceinline__ void barSyncP(int name, int nthr) {
  asm volatile("barrier.sync %0, %1;\n" ::"r"(name), "r"(nthr) : "memory");
}
// A plain bulk copy is deliberate: this probe tests the PROTOCOL, not the tensor-map descriptors.
// The descriptors are covered by the fused kernel's own exactness cases, where a wrong extent
// shows up as a wrong number; here a wrong extent would only mask a phase bug.
__device__ __forceinline__ void bulkCopy(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(
                   (uint32_t)__cvta_generic_to_shared(dst)),
               "l"(src), "r"(bytes), "r"((uint32_t)__cvta_generic_to_shared(bar))
               : "memory");
}

// The probe's layout. CHECK=false so a shape that does not close can still be *reported* by the
// host rather than failing the build - the harness prints it as OVER and moves on.
template <int C, int WD, int RG, int STG, bool WRES, int WBUF, int KSP, int NSLOT>
using PL = LayWG<__nv_fp8_e4m3, C, WD, 64, RG, STG, NSLOT, WRES, WBUF, KSP, false>;

template <int C, int WD, int RG, int STG, bool WRES, int WBUF, int KSP, int NSLOT, bool SETREG = true>
__global__ void __launch_bounds__(PL<C, WD, RG, STG, WRES, WBUF, KSP, NSLOT>::NTHR, 1)
    ginRingProbeK(const uint8_t* __restrict__ src, uint32_t* __restrict__ out,
                  volatile unsigned* __restrict__ prog, int nRow, int nTile) {
  using L = PL<C, WD, RG, STG, WRES, WBUF, KSP, NSLOT>;
  extern __shared__ __align__(1024) unsigned char smem[];
  const int tid = (int)threadIdx.x, wg = tid / 128, lane = tid % 128;

  // The barriers live where the layout says they live; if GBAR_O were wrong this would corrupt
  // the ring and the checksum would move, which is the point of deriving it from L and not here.
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::GBAR_O);
  uint64_t* empty = full + NSLOT;
  uint64_t* rBar = empty + NSLOT;
  uint64_t* xBar = rBar + 1;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < NSLOT; ++s) barInitP(full + s, 1);
#pragma unroll
    for (int s = 0; s < NSLOT; ++s) barInitP(empty + s, RG);
    barInitP(rBar, RG);
    barInitP(xBar, RG);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  // ---- producer warpgroup -------------------------------------------------------------------
  // It streams every tile of every row and then RETURNS. From here on the CTA is RG warpgroups,
  // and anything that waits for RG*128 + 128 threads would never be satisfied. That is the whole
  // hazard this probe exists to pin down.
  if (wg == RG) {
    // Guarded twice over: setmaxnreg needs sm_90a, and SETREG=false makes it a control arm. The
    // ring's correctness does not depend on the register hint, so turning it off isolates
    // "the protocol is wrong" from "the CTA cannot afford this register split".
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    if constexpr (SETREG) asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
#endif
    if (lane == 0) {
      long long gt = 0;
      uint32_t rph = 0;
      for (int k = 0; k < nRow; ++k) {
        prog[0] = 1u; __threadfence_system();          // about to wait on rBar for row k
        barWaitP(rBar, rph & 1); ++rph;
        for (int t = 0; t < nTile; ++t, ++gt) {
          const int s = (int)(gt % NSLOT), u = (int)(gt / NSLOT);
          prog[0] = 2u; prog[1] = (unsigned)gt; __threadfence_system();   // waiting for slot s to drain
          if (u) barWaitP(empty + s, (uint32_t)((u - 1) & 1));
          prog[0] = 3u; __threadfence_system();                            // filling slot s
          barArriveExpectP(full + s, L::SLOT);
          bulkCopy(L::slot(smem, s), src + (size_t)((k * nTile + t) % 8) * L::SLOT, L::SLOT, full + s);
        }
      }
      prog[0] = 4u; __threadfence_system();            // producer done, leaving the CTA
    }
    return;
  }
  // Consumers reached the fork. The bitmask says which, so a warpgroup that never gets past the
  // register request is distinguishable from one the protocol stranded.
  if (lane == 0) atomicOr((unsigned*)prog + 2, 1u << wg);
  __threadfence_system();
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  // A literal per case: setmaxnreg takes an immediate. The value is L::MAXNREG, derived from RG,
  // never a constant - see the note on MAXNREG in goutw90_gin.cuh.
  if constexpr (SETREG) {
    if      constexpr (L::MAXNREG >= 256) asm volatile("setmaxnreg.inc.sync.aligned.u32 256;\n" ::: "memory");
    else if constexpr (L::MAXNREG == 240) asm volatile("setmaxnreg.inc.sync.aligned.u32 240;\n" ::: "memory");
    else if constexpr (L::MAXNREG == 160) asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
    else if constexpr (L::MAXNREG == 120) asm volatile("setmaxnreg.inc.sync.aligned.u32 120;\n" ::: "memory");
    else if constexpr (L::MAXNREG == 112) asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
    else if constexpr (L::MAXNREG == 96)  asm volatile("setmaxnreg.inc.sync.aligned.u32 96;\n" ::: "memory");
    else if constexpr (L::MAXNREG == 88)  asm volatile("setmaxnreg.inc.sync.aligned.u32 88;\n" ::: "memory");
    else static_assert(L::MAXNREG != L::MAXNREG, "test_ginring: no setmaxnreg literal for this RG");
  }
#endif
  // ... and which of them got the registers.
  if (lane == 0) atomicOr((unsigned*)prog + 3, 1u << wg);
  __threadfence_system();

  // ---- consumers ----------------------------------------------------------------------------
  uint32_t acc = 0;
  long long gt = 0;
  uint32_t xph = 0;
  for (int k = 0; k < nRow; ++k) {
    // "The ring's bytes are ours again" is asserted at the TOP of the row, not the bottom. At the
    // top of row k a consumer has finished row k-1's epilogue, which is exactly the claim rBar
    // makes; at k = 0 there is no previous epilogue and the arrival is trivially true. Putting it
    // at the BOTTOM instead deadlocks on the very first row - the producer's rBar wait precedes
    // its first fill, so no slot is ever filled, every consumer parks on full[0], and nobody ever
    // reaches the bottom of the row to arrive. The first run of this probe did exactly that.
    // goutwTransK has it at the top for the same reason (goutw90_kern.cuh, the issuer's
    // barArriveE(rBar) ahead of the per-tile reads).
    barSyncP(1 + wg, 128);
    if (lane == 0) barArriveEP(rBar);
    for (int t = 0; t < nTile; ++t, ++gt) {
      const int s = (int)(gt % NSLOT);
      if (lane == 0) { prog[4 + 2 * wg] = (unsigned)gt; prog[5 + 2 * wg] = 1u; __threadfence_system(); }
      barWaitP(full + s, (uint32_t)((gt / NSLOT) & 1));
      if (lane == 0) { prog[5 + 2 * wg] = 2u; __threadfence_system(); }
      // Position-weighted so a slot read one early or one late cannot cancel out.
      const uint32_t* w = reinterpret_cast<const uint32_t*>(L::slot(smem, s));
      for (int i = lane; i < L::SLOT / 4; i += 128) acc += w[i] * (uint32_t)(gt + 1);
      // Every warp must be past its own reads before the group's arrival is elected, or the
      // producer may refill a slot a straggler is still draining (BIO-RAT, #8095118115).
      barSyncP(1 + wg, 128);
      if (lane == 0) barArriveEP(empty + s);
    }
    // CONSUMERS-ONLY rendezvous. Not __syncthreads: the producer has left. This is the reverse
    // WAR edge - in the fused kernel no consumer may load its NEXT pair tile until every consumer
    // has finished draining this row's ring, because the ring spans every warpgroup's pair half
    // and a barSync is warpgroup-local.
    barSyncP(1 + wg, 128);
    if (lane == 0) { prog[5 + 2 * wg] = 3u; __threadfence_system(); }     // at the row rendezvous
    if (lane == 0) barArriveEP(xBar);
    barWaitP(xBar, xph & 1); ++xph;
  }
  atomicAdd(out, acc);
}

static int g_pass = 0, g_fail = 0;

template <int C, int WD, int RG, int STG, bool WRES, int WBUF, int KSP, int NSLOT, bool SETREG = true>
void runCase(const uint8_t* dSrc, const std::vector<uint8_t>& hSrc, int nRow, int nTile) {
  using L = PL<C, WD, RG, STG, WRES, WBUF, KSP, NSLOT>;
  const char* tag = "pool";
  if (L::SMEM > 232448) {
    printf("ring C=%-4d WD=%-4d RG=%d STG=%d NSLOT=%d %s  SMEM=%-7d OVER (skipped)\n", C, WD, RG, STG, NSLOT, tag, L::SMEM);
    return;
  }
  uint32_t* dOut = nullptr;
  cudaMalloc(&dOut, 4);
  cudaMemset(dOut, 0, 4);
  // Host-MAPPED progress, so the watchdog can read it WHILE the kernel is wedged. A hung kernel
  // cannot be interrupted to copy anything back, and that is exactly when its state matters;
  // mapped memory plus __threadfence_system() is the only way to see inside one. This turns
  // "case 2 hangs" into "warpgroup w is parked waiting for tile gt", which is the difference
  // between reading and guessing.
  unsigned* hProg = nullptr; unsigned* dProg = nullptr;
  cudaHostAlloc(&hProg, 64 * sizeof(unsigned), cudaHostAllocMapped);
  for (int i = 0; i < 64; ++i) hProg[i] = 0u;
  cudaHostGetDevicePointer(&dProg, hProg, 0);
  printf("ring C=%-4d WD=%-4d RG=%d STG=%d NSLOT=%d %s  SMEM=%-7d reg=%d  running...\n", C, WD, RG, STG,
         NSLOT, tag, L::SMEM, SETREG ? L::MAXNREG : 0);
  fflush(stdout);
  static const char* kProd[] = {"not started", "wait rBar", "wait empty", "filling", "done"};
  static const char* kCons[] = {"not started", "wait full", "reading", "row rendezvous"};
  std::thread wd([=]() {
    for (int i = 0; i < 100; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
      if (hProg[63] == 0xdeadu) return;
    }
    printf("  HANG after 10s. producer: %s (gt=%u)\n", kProd[hProg[0] < 5 ? hProg[0] : 0], hProg[1]);
    for (int w = 0; w < RG; ++w)
      printf("  HANG   consumer wg=%d: %s at gt=%u (slot %u, phase %u)\n", w,
             kCons[hProg[5 + 2 * w] < 4 ? hProg[5 + 2 * w] : 0], hProg[4 + 2 * w],
             hProg[4 + 2 * w] % NSLOT, (hProg[4 + 2 * w] / NSLOT) & 1);
    printf("  HANG   reached the register fork: 0x%x   got registers: 0x%x   (all = 0x%x)\n",
           hProg[2], hProg[3], (1u << RG) - 1u);
    printf("  (nRow=%d nTile=%d NSLOT=%d: the producer fills %d tiles a row)\n", nRow, nTile, NSLOT, nTile);
    fflush(stdout);
    _exit(2);
  });
  auto k = ginRingProbeK<C, WD, RG, STG, WRES, WBUF, KSP, NSLOT, SETREG>;
  cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, L::SMEM);
  k<<<1, L::NTHR, L::SMEM>>>(dSrc, dOut, dProg, nRow, nTile);
  cudaError_t le = cudaGetLastError();
  if (le != cudaSuccess) {
    printf("ring C=%-4d WD=%-4d RG=%d STG=%d NSLOT=%d %s  LAUNCH FAILED: %s\n", C, WD, RG, STG, NSLOT, tag, cudaGetErrorString(le));
    ++g_fail;
    hProg[63] = 0xdeadu; wd.join(); cudaFreeHost(hProg);
    cudaFree(dOut);
    return;
  }
  cudaError_t se = cudaStreamSynchronize(0);
  if (se != cudaSuccess) {
    printf("ring C=%-4d WD=%-4d RG=%d STG=%d NSLOT=%d %s  EXEC FAILED: %s\n", C, WD, RG, STG, NSLOT, tag, cudaGetErrorString(se));
    ++g_fail;
    hProg[63] = 0xdeadu; wd.join(); cudaFreeHost(hProg);
    cudaFree(dOut);
    return;
  }
  hProg[63] = 0xdeadu; wd.join(); cudaFreeHost(hProg);
  uint32_t got = 0;
  cudaMemcpy(&got, dOut, 4, cudaMemcpyDeviceToHost);
  cudaFree(dOut);

  // Host reference: every one of the RG consumers reads every tile of every row.
  uint32_t want = 0;
  for (long long gt = 0, k2 = 0; k2 < nRow; ++k2)
    for (int t = 0; t < nTile; ++t, ++gt) {
      const uint32_t* w = reinterpret_cast<const uint32_t*>(hSrc.data() + (size_t)((k2 * nTile + t) % 8) * L::SLOT);
      uint32_t row = 0;
      for (int i = 0; i < L::SLOT / 4; ++i) row += w[i] * (uint32_t)(gt + 1);
      want += row * (uint32_t)RG;
    }
  const bool ok = got == want;
  printf("  -> dead=%d stage=%d maxslot=%d smem=%d  %s\n", L::DEAD, L::XSTAGE, L::MAXSLOT, L::SMEM, ok ? "EXACT" : "MISMATCH");
  if (ok) ++g_pass; else ++g_fail;
}

int main() {
  // Eight distinct slot-sized patterns, cycled, so a slot delivered from the wrong tile shows up.
  const int SLOT = 16384;
  std::vector<uint8_t> hSrc((size_t)8 * SLOT);
  for (size_t i = 0; i < hSrc.size(); ++i) hSrc[i] = (uint8_t)((i * 31 + i / 97 + 7) & 0xff);
  uint8_t* dSrc = nullptr;
  cudaMalloc(&dSrc, hSrc.size());
  cudaMemcpy(dSrc, hSrc.data(), hSrc.size(), cudaMemcpyHostToDevice);

  // nTile deliberately coprime with every NSLOT under test, and several rows, so the monotonic
  // `gt` phase lands on a different slot at the start of each row. A ring that re-armed per row
  // instead of carrying `gt` would pass nTile % NSLOT == 0 and fail these.
  const int nRow = 5, nTile = 23;

  // The shapes below are the goutw90K instantiations the shipped TU actually builds, read off the
  // binary with cuobjdump rather than assumed. Two things that assumption gets wrong:
  //   * WD is heads*D and is INDEPENDENT of C - C=256 ships with WD 128, 256, 384 and 512.
  //   * STG is 2 at C=128 and 1 everywhere else, so ALIASED = RG*STG is 6 there and RG elsewhere.
  // Getting either wrong sizes a layout that is not the one that runs. (A first pass used bf16
  // and WD=128 throughout and every wide case came out over budget - a 2-byte weight with
  // NWCOPY=RG copies is a different kernel.)
  //
  //                    C    WD  ROWS RG STG WRES WBUF KSP
  // -------------------------------------------------------
  //                   128  128   64   3   2  yes   0    1
  //                   256  128   64   5   1  yes   0    1
  //                   256  256   64   5   1  yes   0    1
  //                   256  384   64   3   1  yes   0    1
  //                   256  512   64   2   1  yes   0    1
  //                   320  320   64   4   1   no   3    3
  //                   384  384   64   2   1  yes   0    1
  //                   512  512   64   3   1   no   4    4
  // Per-shape config for the fused kernel. NSLOT is the FULL dead-pool depth (DEAD - XSTAGE)
  // / 16,384, because a slot that comes out of dead bytes is free and leaving it unused is just
  // lookahead thrown away.
  //
  // Three shapes carry WRES 1 -> 0, the streamed-projection arm KITE (#8124050183) and WARP
  // (#8124062605, "arm2") both proposed. They are the three whose shipped LayW is already ~231 KB
  // resident - 256/256 at 231,408, 256/512 at 231,384, 384 at 231,896 - so even though the ring
  // and the staging are free, the H/B columns and the barrier array alone put them over. Streaming
  // the projection block costs refills and buys 60-98 KB. The other five are unchanged.
  //
  // 256/256 is WBUF=KSP=2, not 3: KSL is WDP/128 = 2 there, and KSL/KSP with KSP=3 is zero, which
  // sizes a weight segment of nothing and silently builds a kernel with no weights at all.
  printf("-- the eight shipped shapes at their fused config, full dead-pool ring depth --\n");
  runCase<128, 128, 3, 2, true,  0, 1, 7>(dSrc, hSrc, nRow, nTile);
  runCase<256, 128, 5, 1, true,  0, 1, 2>(dSrc, hSrc, nRow, nTile);
  runCase<256, 256, 5, 1, false, 2, 2, 5>(dSrc, hSrc, nRow, nTile);
  runCase<256, 384, 3, 1, true,  0, 1, 4>(dSrc, hSrc, nRow, nTile);
  runCase<256, 512, 2, 1, false, 4, 4, 4>(dSrc, hSrc, nRow, nTile);
  runCase<320, 320, 4, 1, false, 3, 3, 4>(dSrc, hSrc, nRow, nTile);
  runCase<384, 384, 2, 1, false, 3, 3, 2>(dSrc, hSrc, nRow, nTile);
  runCase<512, 512, 3, 1, false, 4, 4, 3>(dSrc, hSrc, nRow, nTile);

  // Control: the SAME shape with no setmaxnreg at all. If this passes where the setmaxnreg arm
  // hangs, the protocol is right and the register split is what RG=5 cannot afford. This is how
  // the CTA-pool register bug was isolated rather than guessed at.
  printf("-- control: RG=5 with no setmaxnreg --\n");
  runCase<256, 128, 5, 1, true,  0, 1, 2, false>(dSrc, hSrc, nRow, nTile);

  // 384 RG=2 affords EXACTLY two slots (DEAD 81,920 - staging 49,152 = 32,768). It is the shape
  // with no margin, so it is the one that catches an off-by-one in the pool arithmetic, and the
  // one WARP predicted "two 16,384 B slots fit" for from the same decomposition.
  printf("-- the tight shape: 384 at exactly its two slots, and one slot below --\n");
  runCase<384, 384, 2, 1, false, 3, 3, 2>(dSrc, hSrc, 1, 23);
  runCase<256, 128, 5, 1, true,  0, 1, 2>(dSrc, hSrc, 1, 23);

  printf("-- dry shapes: one tile row, and rows shorter than the ring --\n");
  runCase<320, 320, 4, 1, false, 3, 3, 4>(dSrc, hSrc, 1, 23);
  runCase<320, 320, 4, 1, false, 3, 3, 4>(dSrc, hSrc, 3, 1);
  runCase<320, 320, 4, 1, false, 3, 3, 4>(dSrc, hSrc, 3, 2);
  runCase<512, 512, 3, 1, false, 4, 4, 3>(dSrc, hSrc, 3, 2);
  runCase<128, 128, 3, 2, true,  0, 1, 7>(dSrc, hSrc, 7, 1);

  cudaFree(dSrc);
  printf("\n%d exact, %d failed -- %s\n", g_pass, g_fail, g_fail ? "FAILURES" : "all exact");
  return g_fail ? 1 : 0;
}
