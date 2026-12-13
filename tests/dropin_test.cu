// Drop-in test: this file is written against NVIDIA's headers and calls the
// vendor API. It is compiled ONCE, linked against the real -lcublas, and never
// mentions OpenCUDA. Running it with LD_PRELOAD=libocblas.so proves binary
// compatibility: same binary, different implementation, identical results.
//
//   ./dropin_test            -> vendor cuBLAS answers
//   LD_PRELOAD=libocblas.so ./dropin_test  -> our answers, same source
//
// Nothing here includes our header, and no #ifdef picks a code path. That is the
// whole point: software does not need to be modified.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <dlfcn.h>

static bool g_ours = false;

static int failures = 0;
static void expect(bool cond, const char *what) {
    printf("  %-46s %s\n", what, cond ? "ok" : "FAIL");
    if (!cond) failures++;
}

int main(void) {
    g_ours = dlsym(RTLD_DEFAULT, "ocblas_version") != nullptr;
    const char *ver = nullptr;
    if (g_ours) { const char *(*v)(void) = (const char *(*)(void))dlsym(RTLD_DEFAULT, "ocblas_version"); ver = v(); }
    printf("implementation : %s\n", g_ours ? ver : "vendor cuBLAS");

    const int m = 64, n = 48, k = 32;
    size_t aN = (size_t)m * k, bN = (size_t)k * n, cN = (size_t)m * n;
    float *hA = (float *)malloc(aN * 4), *hB = (float *)malloc(bN * 4);
    float *hC = (float *)calloc(cN, 4), *ref = (float *)calloc(cN, 4);
    for (size_t i = 0; i < aN; i++) hA[i] = (float)((int)(i % 17) - 8) * 0.125f;
    for (size_t i = 0; i < bN; i++) hB[i] = (float)((int)(i % 11) - 5) * 0.25f;
    // column-major reference
    for (int c = 0; c < n; c++)
        for (int r = 0; r < m; r++) {
            float s = 0;
            for (int t = 0; t < k; t++) s += hA[r + t * m] * hB[t + c * k];
            ref[r + c * m] = s;
        }

    float *dA, *dB, *dC;
    cudaMalloc(&dA, aN * 4); cudaMalloc(&dB, bN * 4); cudaMalloc(&dC, cN * 4);
    cudaMemcpy(dA, hA, aN * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB, bN * 4, cudaMemcpyHostToDevice);
    cudaMemset(dC, 0, cN * 4);

    float alpha = 1.0f, beta = 0.0f;
    auto close = [&](const float *got) {
        double worst = 0;
        for (size_t i = 0; i < cN; i++) {
            double d = fabs(got[i] - ref[i]);
            if (d > worst) worst = d;
        }
        return worst;
    };

    // ---- legacy path ----
    cublasHandle_t h;
    expect(cublasCreate(&h) == CUBLAS_STATUS_SUCCESS, "cublasCreate");
    int v = 0;
    expect(cublasGetVersion(h, &v) == CUBLAS_STATUS_SUCCESS && v > 0, "cublasGetVersion");
    expect(cublasSetStream(h, 0) == CUBLAS_STATUS_SUCCESS, "cublasSetStream(null)");
    void *ws = nullptr; cudaMalloc(&ws, 1 << 20);
    expect(cublasSetWorkspace(h, ws, 1 << 20) == CUBLAS_STATUS_SUCCESS, "cublasSetWorkspace");
    expect(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH) == CUBLAS_STATUS_SUCCESS, "cublasSetMathMode");

    cublasStatus_t r = cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k,
                                   &alpha, dA, m, dB, k, &beta, dC, m);
    expect(r == CUBLAS_STATUS_SUCCESS, "cublasSgemm");
    cudaMemcpy(hC, dC, cN * 4, cudaMemcpyDeviceToHost);
    double w1 = close(hC);
    printf("    Sgemm worst abs error %.3e\n", w1);
    expect(w1 < 1e-4, "cublasSgemm matches CPU reference");

    // ---- GemmEx path ----
    cudaMemset(dC, 0, cN * 4);
    r = cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
                     dA, CUDA_R_32F, m, dB, CUDA_R_32F, k, &beta,
                     dC, CUDA_R_32F, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    expect(r == CUBLAS_STATUS_SUCCESS, "cublasGemmEx");
    cudaMemcpy(hC, dC, cN * 4, cudaMemcpyDeviceToHost);
    expect(close(hC) < 1e-4, "cublasGemmEx matches CPU reference");

    // ---- cuBLASLt path: what llama.cpp actually uses ----
    cublasLtHandle_t lt;
    expect(cublasLtCreate(&lt) == CUBLAS_STATUS_SUCCESS, "cublasLtCreate");
    cublasLtMatmulDesc_t desc;
    expect(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS,
           "cublasLtMatmulDescCreate");
    cublasOperation_t opN = CUBLAS_OP_N;
    expect(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof opN) ==
           CUBLAS_STATUS_SUCCESS, "cublasLtMatmulDescSetAttribute(TRANSA)");
    cublasLtMatrixLayout_t la, lb, lc;
    cublasLtMatrixLayoutCreate(&la, CUDA_R_32F, m, k, m);
    cublasLtMatrixLayoutCreate(&lb, CUDA_R_32F, k, n, k);
    cublasLtMatrixLayoutCreate(&lc, CUDA_R_32F, m, n, m);
    cublasLtMatmulPreference_t pref;
    cublasLtMatmulPreferenceCreate(&pref);
    size_t maxws = 32u << 20;
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &maxws, sizeof maxws);
    cublasLtMatmulHeuristicResult_t heur[4];
    int returned = 0;
    expect(cublasLtMatmulAlgoGetHeuristic(lt, desc, la, lb, lc, lc, pref, 4, heur, &returned) ==
           CUBLAS_STATUS_SUCCESS && returned >= 1, "cublasLtMatmulAlgoGetHeuristic");

    cudaMemset(dC, 0, cN * 4);
    r = cublasLtMatmul(lt, desc, &alpha, dA, la, dB, lb, &beta, dC, lc, dC, lc,
                       &heur[0].algo, nullptr, 0, 0);
    expect(r == CUBLAS_STATUS_SUCCESS, "cublasLtMatmul");
    cudaMemcpy(hC, dC, cN * 4, cudaMemcpyDeviceToHost);
    double w3 = close(hC);
    printf("    LtMatmul worst abs error %.3e\n", w3);
    expect(w3 < 1e-4, "cublasLtMatmul matches CPU reference");

    // ---- strided batched ----
    const int batch = 3;
    float *dAs, *dBs, *dCs;
    cudaMalloc(&dAs, aN * 4 * batch); cudaMalloc(&dBs, bN * 4 * batch); cudaMalloc(&dCs, cN * 4 * batch);
    for (int i = 0; i < batch; i++) {
        cudaMemcpy(dAs + aN * i, hA, aN * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dBs + bN * i, hB, bN * 4, cudaMemcpyHostToDevice);
        cudaMemset(dCs + cN * i, 0, cN * 4);
    }
    r = cublasSgemmStridedBatched(h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
                                  dAs, m, aN, dBs, k, bN, &beta, dCs, m, cN, batch);
    expect(r == CUBLAS_STATUS_SUCCESS, "cublasSgemmStridedBatched");
    cudaMemcpy(hC, dCs, cN * 4, cudaMemcpyDeviceToHost);
    expect(close(hC) < 1e-4, "strided batched matches CPU reference");

    // ---- error reporting must not crash or lie ----
    const char *s = cublasGetStatusString(CUBLAS_STATUS_SUCCESS);
    expect(s != nullptr && s[0] != '\0', "cublasGetStatusString");

    printf("\nRESULT: %s\n", failures == 0 ? "PASS" : "FAIL");
    return failures ? 1 : 0;
}
