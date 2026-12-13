// gemm_v2 with PER-BLOCK error reporting.
//
// Every probe written before this one ran with grid = 1 and k0 = 0, which is the one
// configuration in which missing ctaid and k0 terms in the index arithmetic are zero and
// therefore invisible. This test exists so that class of bug cannot pass again: it runs a
// block grid over the matrix and reports accuracy for each block separately. The defect it
// caught (spec/oc-0020) was in fact present even at grid = 1: the fills used each
// thread's own C-tile origin (row0/col0) instead of the block origin (brow/bcol).
//
// usage: gemm_v2_blocks_test [m n k]     (default 64 64 64, column-major, lda=m ldb=k ldc=m)
//
// gemm_v2 has no store bounds checks and its .v4 fills must not cross a matrix
// edge, so a direct launch is only defined for m, n, k multiples of 32. Other
// shapes are cleanly refused here WITHOUT launching; libocblas makes the same
// gate and falls back to the register-blocked kernel for such shapes
// (tests/ocblas_abi_test.c covers a non-multiple shape through the library).
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "ocabi.h"
#include "ocrt.h"
#include "v2str.h"

int main(int argc, char **argv) {
  const int M = argc > 1 ? atoi(argv[1]) : 64;
  const int N = argc > 2 ? atoi(argv[2]) : 64;
  const int K = argc > 3 ? atoi(argv[3]) : 64;
  if (M % 32 || N % 32 || K % 32) {
    printf("REFUSED (clean): direct gemm_v2 launch requires m,n,k multiples of 32 "
           "(got m=%d n=%d k=%d); libocblas falls back to oc_gemm_ff for these shapes\n",
           M, N, K);
    return 0;
  }
  const int GX = N / 32, GY = M / 32;
  const size_t asz = (size_t)M * K * 4, bsz = (size_t)K * N * 4, csz = (size_t)M * N * 4;
  float *A = malloc(asz), *B = malloc(bsz), *C = malloc(csz), *R = malloc(csz);
  for (int i = 0; i < M * K; i++) {
    A[i] = (float)((i % 17) - 8) * 0.125f;
    C[i] = 0.f;
  }
  for (int i = 0; i < K * N; i++) B[i] = (float)((i % 11) - 5) * 0.25f;
  for (int c = 0; c < N; c++) for (int r = 0; r < M; r++) {
    float s = 0; for (int t = 0; t < K; t++) s += A[r + t * M] * B[t + c * K];
    R[r + c * M] = s;
  }
  oc_init(); oc_devptr da, db, dc;
  oc_alloc(&da, asz); oc_alloc(&db, bsz); oc_alloc(&dc, csz);
  oc_h2d(da, A, asz); oc_h2d(db, B, bsz); oc_memset(dc, 0, csz);
  oc_module *m = oc_module_load(OC_PTX, sizeof(OC_PTX) - 1);
  if (!m) { printf("load: %s\n", oc_last_error()); return 1; }
  void *f = oc_module_fn(m, "oc_gemm_v2");
  if (!f) { printf("fn: %s\n", oc_last_error()); return 1; }
  int mm = M, nn = N, kk = K, lda = M, ldb = K, ldc = M; float al = 1.f, be = 0.f;
  void *args[11] = {&da, &db, &dc, &mm, &nn, &kk, &lda, &ldb, &ldc, &al, &be};
  int rc = oc_run3(f, GX, GY, 1, 8, 8, 1, 0, args);
  oc_d2h(C, dc, csz);

  printf("rc=%d   gemm_v2 %dx%dx%d  per-block accuracy (32x32 blocks, 1024 cells each)\n",
         rc, M, N, K);
  int totalgood = 0;
  for (int by = 0; by < GY; by++) for (int bx = 0; bx < GX; bx++) {
    int good = 0; double worst = 0;
    for (int c = bx * 32; c < bx * 32 + 32; c++) for (int r = by * 32; r < by * 32 + 32; r++) {
      double e = fabs((double)C[r + c * M] - (double)R[r + c * M]);
      if (e < 1e-3) good++; if (e > worst) worst = e;
    }
    totalgood += good;
    printf("  block(ctaid.y=%d,ctaid.x=%d)  %4d/1024 correct  worst %.4e  C[%d,%d]=%.3f (want %.3f)\n",
           by, bx, good, worst, by * 32, bx * 32,
           C[(by * 32) + (bx * 32) * M], R[(by * 32) + (bx * 32) * M]);
  }
  printf("  total: %d/%d correct\n", totalgood, M * N);
  // A test that only checked block (0,0) would have reported this kernel healthy.
  printf((totalgood == M * N) ? "PASS\n" : "FAIL - see per-block breakdown\n");
  return totalgood == M * N ? 0 : 1;
}
