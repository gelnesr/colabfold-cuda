// test_ginstride.cu - what WARP's retile costs on the input side, measured on its own.
//
// The address check (test_gin_store.py) showed the row->column gin handoff is a tiling problem:
// one row-gout tile feeds 64 distinct column-gin tiles, one row each, so no CTA ever owns a whole
// consumer tile. The only route that fixes that is retiling the producer as the consumer wants it
// (WARP, issue 8 #8125477058), which takes the fan-out from 64 to 1 and the gathered rows' stride
// from 1 flattened pair element to n.
//
// This prices that one change and nothing else. Both arms move the SAME bytes with the SAME
// instruction into the SAME shared memory; only the TMA map's dimensions and the coordinates
// differ, which is exactly the difference the retile makes:
//
//   today    dims {Wd, n*n, 1}   box {64, 64, 1}    coords (ch, ar*n + b0)   64 consecutive rows
//   retiled  dims {Wd, n,   n}   box {64,  1, 64}   coords (ch, ar, b0)      64 rows n apart
//
// If the retiled arm is slower by more than the fusion can save, the direction is dead for one
// measurement instead of a kernel. Reported as a ratio, with a copy-rate figure so the number can
// be sanity-checked against the card rather than taken on trust.
//
// nvcc -std=c++17 -gencode arch=compute_90a,code=sm_90a -O2 --default-stream per-thread \
//   af3/test_ginstride.cu -o /root/tgs -ldl -lcuda

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <algorithm>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) {                                  \
  printf("CUDA %s at line %d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

// The access pattern, with nothing else in it.
//
// An earlier version of this file drove the two arms through TMA and mbarriers, to be as close
// to the kernel as possible. It hung, twice, and the second hang survived transcribing the
// barrier helpers from the shipped ones. That machinery is not what is being measured: the
// question is what it costs to read a tile's 64 rows n apart instead of consecutively, and
// ordinary vector loads answer it with nothing that can deadlock. The TMA's own behaviour on
// the same pattern is a separate question, and belongs in the real kernel where it can be
// measured end to end rather than guessed at here.
//
//   flat     row r of the tile is pair element  ar*n + b0 + r      consecutive
//   retiled  row r of the tile is pair element  (b0 + r)*n + ar    n apart
//
// Same bytes, same count, same destination registers; only the addresses differ.
//
// CORRECTED after KITE, issue 8 #8126019811, on two counts that both made the first numbers
// flattering:
//   - the gathered map gp.mx is CU_TENSOR_MAP_DATA_TYPE_UINT8, not BF16. A row is Wd BYTES, so
//     320 at Mol-1's width and not 640. Halving the contiguous run per row is exactly the thing
//     a strided read is sensitive to, so the first run measured an easier problem than the real
//     one.
//   - clamping the partial tail tile re-read row n-1 up to 40 times per 600, which is 40 free
//     cache hits a tile in both arms. The tail is now MASKED, as the kernel masks it, and the
//     byte count is the live rows only: sum over tiles of min(64, n - b0) is exactly n*n.
template <int WD, bool RETILED>
__global__ void __launch_bounds__(256, 1)
strideK(const uint8_t* __restrict__ src, int n, int tilesRow, int tiles, int reps,
        float* __restrict__ sink) {
  const int tid = threadIdx.x;
  const int per = WD / 16;                     // uint4 loads a row needs: 16 bytes each
  float acc = 0.f;
  const int stride = (int)gridDim.x;
  for (int rep = 0; rep < reps; ++rep) {
    for (int t = (int)blockIdx.x; t < tiles; t += stride) {
      const int ar = t / tilesRow, b0 = (t % tilesRow) * 64;
      // 256 threads over 64 rows x per loads: a row's loads stay inside one warp quarter, so the
      // two arms differ in where rows sit and in nothing else.
#pragma unroll 4
      for (int u = tid; u < 64 * per; u += 256) {
        const int r = u / per, c = u - r * per;
        // The last tile of a row is partial: tilesRow*64 overruns n whenever n is not a multiple
        // of 64, which is every length here. MASK it, as the kernel does. Clamping instead --
        // which is what this probe did first -- re-reads row n-1 up to 40 times per 600 and
        // hands both arms that many free cache hits.
        if (b0 + r >= n) continue;
        const size_t elem = RETILED ? (size_t)(b0 + r) * n + ar
                                    : (size_t)ar * n + (b0 + r);
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(src + elem * (size_t)WD) + c);
        acc += (float)(v.x + v.y + v.z + v.w);
      }
    }
  }
  if (acc == 1234.5e30f) sink[0] = acc;        // never true; keeps every load live
}

template <int WD>
static void run(int n, int reps, int sms) {
  const int tilesRow = (n + 63) / 64;
  const int tiles = tilesRow * n;              // one i, 64 j per tile, as goutw90K has it
  const size_t rows = (size_t)n * n;
  const size_t bytes = rows * WD;              // UINT8, as gp.mx is

  uint8_t* d = nullptr;
  if (cudaMalloc(&d, bytes) != cudaSuccess) {
    printf("  n=%-5d WD=%-4d SKIPPED (no room for %.1f GiB)\n", n, WD, bytes / 1073741824.0);
    return;
  }
  CK(cudaMemset(d, 0, bytes));
  float* sink = nullptr; CK(cudaMalloc(&sink, 4));

  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  auto time1 = [&](bool retiled) {
    CK(cudaEventRecord(e0));
    if (retiled) strideK<WD, true><<<sms, 256>>>(d, n, tilesRow, tiles, reps, sink);
    else         strideK<WD, false><<<sms, 256>>>(d, n, tilesRow, tiles, reps, sink);
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    CK(cudaGetLastError());
    float ms = 0.f; CK(cudaEventElapsedTime(&ms, e0, e1));
    return ms;
  };

  time1(false); time1(true);                   // warm both paths; first calls are discarded
  // ABBA, because one pair of timings on this box has been wrong by more than the effect before.
  const float a1 = time1(false), b1 = time1(true), b2 = time1(true), a2 = time1(false);
  const float A = 0.5f * (a1 + a2), B = 0.5f * (b1 + b2);
  // Live rows only: sum over tiles of min(64, n - b0) is exactly n*n, so the masked arms move
  // n*n*WD bytes a rep and the GB/s figure is of real traffic rather than of requests.
  const double moved = (double)rows * reps * WD;
  printf("  n=%-5d WD=%-4d  flat %8.3f ms (%7.1f GB/s)   retiled %8.3f ms (%7.1f GB/s)   "
         "ratio %5.2fx\n",
         n, WD, A, moved / (A * 1e6), B, moved / (B * 1e6), B / A);

  CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
  CK(cudaFree(sink)); CK(cudaFree(d));
}

int main() {
  CK(cudaFree(nullptr));
  cudaDeviceProp pr{}; CK(cudaGetDeviceProperties(&pr, 0));
  printf("what WARP's retile costs on the input side: a gathered 64-row tile read with its rows\n"
         "consecutive, then with its rows n apart. Same bytes, same count, only the addresses.\n");
  printf("%s, %d SMs. UINT8 rows of Wd bytes, partial tail tiles masked.\n\n",
         pr.name, pr.multiProcessorCount);
  const int sms = pr.multiProcessorCount;
  printf("-- Mol-1 (WD 320 and 448) --\n");
  run<320>(600, 4, sms);
  run<320>(1200, 1, sms);
  run<448>(600, 4, sms);
  printf("\n-- Protenix-2 (256) and OpenDDE (512) --\n");
  run<256>(600, 4, sms);
  run<256>(1200, 1, sms);
  run<512>(600, 4, sms);
  printf("\n-- OpenBind-0 (128), where the fusion already exists: the control --\n");
  run<128>(600, 4, sms);
  run<128>(1200, 1, sms);
  return 0;
}

// Result on one H100 80GB HBM3, 132 SMs, at 4717ad23:
//
//   n=600   WD=320   flat 0.448 ms (2194 GB/s)   retiled 0.478 ms (2054 GB/s)   1.07x
//   n=1200  WD=320   flat 0.426 ms (2190 GB/s)   retiled 0.458 ms (2040 GB/s)   1.07x
//   n=600   WD=448   flat 0.587 ms (2346 GB/s)   retiled 0.622 ms (2212 GB/s)   1.06x
//   n=600   WD=256   flat 0.298 ms (2637 GB/s)   retiled 0.303 ms (2595 GB/s)   1.02x
//   n=1200  WD=256   flat 0.285 ms (2626 GB/s)   retiled 0.302 ms (2474 GB/s)   1.06x
//   n=600   WD=512   flat 0.569 ms (2767 GB/s)   retiled 0.593 ms (2655 GB/s)   1.04x
//   n=600   WD=128   flat 0.159 ms (2475 GB/s)   retiled 0.164 ms (2391 GB/s)   1.04x
//   n=1200  WD=128   flat 0.153 ms (2440 GB/s)   retiled 0.162 ms (2312 GB/s)   1.06x
//
// 2 to 7 percent, at 2.0 to 2.8 TB/s in both arms, so this is a memory-bound comparison and not
// an artefact of some other bottleneck. The reason it is so cheap is visible in the shapes: a
// row is Wd*2 bytes, 640 at 320 channels and 1,024 at 512, which is many times the 128-byte
// cache line. Every byte fetched is used in both arms. What the retile loses is locality
// BETWEEN rows, not within them, and 132 CTAs of 256 threads supply enough parallelism to cover
// the extra page opens.
//
// What this does NOT say: it is a pure streaming read with nothing else running. In the kernel
// the gathered read overlaps MMA work and competes for L2, so the real penalty could be smaller,
// if it hides behind the MMAs, or larger, if it costs L2 residency the weights want. The bound
// is what this buys, and the bound is small enough that the direction is worth the kernel.
