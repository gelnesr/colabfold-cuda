// ginmoments.cuh - the LayerNorm moment handoff's switches: the producing goutw90K writes a row's
// {sum, sum of squares} over the C channels and the consuming ginw90ManyK of the OTHER direction
// takes them instead of re-deriving them (WARP, issue 5 #8106710556).
//
// ONE SWITCH A WIDTH, so a width can be scored and turned on by itself (PLUMB, issue 5 #8112920102);
// the handoff changes the order the channel sums come in, so each width needs an accuracy score of
// its own and none of them inherits another's. Compile-time, because shipped code carries no
// environment switches. Its own header so that flipping a width rebuilds the two units that read it
// rather than everything that includes pairtrack.cuh.
//
// Measured so far, H100 SXM, warm ABBA, three folds a process, first discarded:
//   320 (Mol-1)  n=1000  -0.2% to -0.3% of trunk; n=600 inside the null floor.
// 256 is building. 384 cannot run a wide producer at all yet (LF_GOUTW384). 512 has no score slot.
#pragma once

#ifndef LF_GIN_MOMENTS_256
#define LF_GIN_MOMENTS_256 0
#endif
#ifndef LF_GIN_MOMENTS_320
#define LF_GIN_MOMENTS_320 0
#endif
#ifndef LF_GIN_MOMENTS_384
#define LF_GIN_MOMENTS_384 0
#endif
#ifndef LF_GIN_MOMENTS_448
#define LF_GIN_MOMENTS_448 0
#endif
#ifndef LF_GIN_MOMENTS_512
#define LF_GIN_MOMENTS_512 0
#endif

// Diagnostic: write moments in BOTH directions. The column pass has no consumer, so this pays for
// n^2 plane writes nobody reads; it exists to tell an arming bug from a reading bug.
#ifndef LF_GIN_MOMENTS_BOTH
#define LF_GIN_MOMENTS_BOTH 0
#endif

// The VERIFY / SKIP_ROW / SWAP_ROW arms. OFF by default, so a shipped build contains no getenv for
// any of this; a measuring build adds --define=LF_GIN_MOMENTS_DEBUG=1.
#ifndef LF_GIN_MOMENTS_DEBUG
#define LF_GIN_MOMENTS_DEBUG 0
#endif

namespace ginmoments {
// Per width. Not a range test: a width is here only once somebody has scored it.
__host__ __device__ constexpr bool at(int C) {
  return C == 256   ? (bool)LF_GIN_MOMENTS_256
         : C == 320 ? (bool)LF_GIN_MOMENTS_320
         : C == 384 ? (bool)LF_GIN_MOMENTS_384
         : C == 448 ? (bool)LF_GIN_MOMENTS_448
         : C == 512 ? (bool)LF_GIN_MOMENTS_512
                    : false;
}
// For the sites that only need to know whether to size a buffer at all.
__host__ __device__ constexpr bool any() {
  return LF_GIN_MOMENTS_256 || LF_GIN_MOMENTS_320 || LF_GIN_MOMENTS_384 || LF_GIN_MOMENTS_448 ||
         LF_GIN_MOMENTS_512;
}
}  // namespace ginmoments
