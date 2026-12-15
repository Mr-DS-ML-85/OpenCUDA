// cublasLtMatmul's validation ORDER, taken from the vendor assembly
// (spec/re/libcublaslt.md §7): handle, then compute descriptor, then alpha, then layouts.
//
// Every assertion here is a FAILURE path, so no GPU is needed and no kernel runs. The point is that
// a caller gets the same first failure cuBLAS would give it, in the same order.
#include <stdio.h>
#include <string.h>
#include "ocabi.h"
#include "ocrt.h"

static int fails = 0;
static void ck(const char *what, cublasStatus_t got, cublasStatus_t want) {
    if (got != want) { printf("  FAIL %-42s got %d want %d\n", what, got, want); fails++; }
    else printf("  ok   %-42s %d\n", what, got);
}

int main(void) {
    cublasLtHandle_t h = NULL;
    ck("cublasLtCreate", cublasLtCreate(&h), CUBLAS_STATUS_SUCCESS);

    cublasLtMatmulDesc_t d = NULL;
    ck("MatmulDescCreate", cublasLtMatmulDescCreate(&d, CUBLAS_COMPUTE_32F, CUDA_R_32F),
       CUBLAS_STATUS_SUCCESS);

    cublasLtMatrixLayout_t A, B, C, D, Dwrong;
    cublasLtMatrixLayoutCreate(&A, CUDA_R_32F, 16, 8, 16);
    cublasLtMatrixLayoutCreate(&B, CUDA_R_32F, 8, 4, 8);
    cublasLtMatrixLayoutCreate(&C, CUDA_R_32F, 16, 4, 16);
    cublasLtMatrixLayoutCreate(&D, CUDA_R_32F, 16, 4, 16);
    cublasLtMatrixLayoutCreate(&Dwrong, CUDA_R_32F, 4, 16, 4);   // transposed output

    float alpha = 1.0f, beta = 0.0f;
    void *a = (void *)0x1000, *b = (void *)0x2000, *c = (void *)0x3000, *dd = (void *)0x4000;

    printf("-- measured order: handle first --\n");
    ck("NULL handle rejected",
       cublasLtMatmul(NULL, d, &alpha, a, A, b, B, &beta, c, C, dd, D, NULL, NULL, 0, NULL),
       CUBLAS_STATUS_INVALID_VALUE);
    ck("destroyed handle rejected", ({ cublasLtDestroy(h); cublasLtMatmul(h, d, &alpha, a, A, b, B,
                                            &beta, c, C, dd, D, NULL, NULL, 0, NULL); }),
       CUBLAS_STATUS_INVALID_VALUE);

    cublasLtCreate(&h);
    printf("-- then descriptor, then alpha, then layouts --\n");
    ck("NULL desc rejected",
       cublasLtMatmul(h, NULL, &alpha, a, A, b, B, &beta, c, C, dd, D, NULL, NULL, 0, NULL),
       CUBLAS_STATUS_INVALID_VALUE);
    ck("NULL alpha rejected",
       cublasLtMatmul(h, d, NULL, a, A, b, B, &beta, c, C, dd, D, NULL, NULL, 0, NULL),
       CUBLAS_STATUS_INVALID_VALUE);
    ck("NULL Adesc rejected",
       cublasLtMatmul(h, d, &alpha, a, NULL, b, B, &beta, c, C, dd, D, NULL, NULL, 0, NULL),
       CUBLAS_STATUS_INVALID_VALUE);

    printf("-- Ddesc shape must be the product's (was ignored entirely) --\n");
    ck("transposed D layout rejected",
       cublasLtMatmul(h, d, &alpha, a, A, b, B, &beta, c, C, dd, Dwrong, NULL, NULL, 0, NULL),
       CUBLAS_STATUS_INVALID_VALUE);

    printf("\n%s (%d failures)\n", fails ? "FAILED" : "PASS", fails);
    return fails ? 1 : 0;
}
