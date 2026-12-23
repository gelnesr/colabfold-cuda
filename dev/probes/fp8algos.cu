// nvcc -O2 -arch=sm_90a dev/probes/fp8algos.cu -lcublasLt -o /tmp/fp8algos && /tmp/fp8algos 320 419328 1280 1  320 1000000 320 1   (m n k beta ...)
// fp8algos: time every cuBLASLt FP8 TN algorithm the heuristic offers for Mol-1's beta=1 GEMMs
// (D = alpha * A^T B + beta * C, A e4m3 [k][m], B e4m3 [k][n], C/D bf16 [n][m]); C != D so timing never accumulates.
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA %s @%d\n", cudaGetErrorString(e), __LINE__); exit(1); } } while (0)
#define CB(x) do { cublasStatus_t s = (x); if (s != CUBLAS_STATUS_SUCCESS) { printf("cuBLAS %d @%d\n", (int)s, __LINE__); exit(1); } } while (0)

static void bench(cublasLtHandle_t lt, int m, int n, int k, float beta, int reps) {
  void *A, *B, *C, *D, *ws; size_t wsMax = 64 << 20;
  CK(cudaMalloc(&A, (size_t)k * m)); CK(cudaMalloc(&B, (size_t)k * n));
  CK(cudaMalloc(&C, (size_t)m * n * 2)); CK(cudaMalloc(&D, (size_t)m * n * 2)); CK(cudaMalloc(&ws, wsMax));
  CK(cudaMemset(A, 0x38, (size_t)k * m)); CK(cudaMemset(B, 0x30, (size_t)k * n)); CK(cudaMemset(C, 0, (size_t)m * n * 2));
  cublasLtMatmulDesc_t op; CB(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N; int8_t fa = 1;
  CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
  CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
  CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fa, sizeof(fa)));
  cublasLtMatrixLayout_t la, lb, lc;
  CB(cublasLtMatrixLayoutCreate(&la, CUDA_R_8F_E4M3, k, m, k)); CB(cublasLtMatrixLayoutCreate(&lb, CUDA_R_8F_E4M3, k, n, k));
  CB(cublasLtMatrixLayoutCreate(&lc, CUDA_R_16BF, m, n, m));
  cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
  for (size_t wl : { (size_t)0, wsMax }) {
    CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wl, sizeof(wl)));
    cublasLtMatmulHeuristicResult_t res[32]; int got = 0;
    cublasLtMatmulAlgoGetHeuristic(lt, op, la, lb, lc, lc, pref, 32, res, &got);
    printf("m=%d n=%d k=%d beta=%g ws<=%zuMB: %d algos\n", m, n, k, beta, wl >> 20, got);
    float alpha = 1.f, base = 0.f;
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    for (int i = 0; i < got; ++i) {
      if (res[i].state != CUBLAS_STATUS_SUCCESS) continue;
      uint32_t tile = 0, stages = 0; uint16_t splitk = 1; int32_t cta = 0; size_t sz = 0;
      cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &sz);
      cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stages, sizeof(stages), &sz);
      cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &sz);
      cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &cta, sizeof(cta), &sz);
      bool ok = true;
      for (int r = 0; r < 3 && ok; ++r)
        ok = cublasLtMatmul(lt, op, &alpha, A, la, B, lb, &beta, C, lc, D, lc, &res[i].algo, ws, res[i].workspaceSize, 0) == CUBLAS_STATUS_SUCCESS;
      if (!ok) { printf("  #%2d launch failed\n", i); continue; }
      CK(cudaEventRecord(e0));
      for (int r = 0; r < reps; ++r)
        CB(cublasLtMatmul(lt, op, &alpha, A, la, B, lb, &beta, C, lc, D, lc, &res[i].algo, ws, res[i].workspaceSize, 0));
      CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
      float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); ms /= reps;
      if (i == 0) base = ms;
      printf("  #%2d tile %3u stages %3u splitk %u cluster %d ws %7zu  %.4f ms  %+.1f%%\n", i, tile, stages, (unsigned)splitk, cta,
             res[i].workspaceSize, ms, 100.f * (ms / base - 1.f));
    }
    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
  }
  CB(cublasLtMatmulPreferenceDestroy(pref));
  CK(cudaFree(A)); CK(cudaFree(B)); CK(cudaFree(C)); CK(cudaFree(D)); CK(cudaFree(ws));
}

int main(int argc, char** argv) {
  cublasLtHandle_t lt; CB(cublasLtCreate(&lt));
  // argv: m n k beta ... (groups of 4)
  for (int a = 1; a + 3 < argc; a += 4) bench(lt, atoi(argv[a]), atoi(argv[a + 1]), atoi(argv[a + 2]), (float)atof(argv[a + 3]), 20);
  return 0;
}
