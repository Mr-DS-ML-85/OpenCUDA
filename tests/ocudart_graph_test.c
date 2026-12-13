// Graph capture -> instantiate -> replay. This is the path llama.cpp takes
// (spec/oc-0013 §2), and before this it was a hard gap.
#include <stdio.h>
#include <stdlib.h>
#include "ocudart.h"
#include "ocrt.h"

#define CHK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { \
    printf("FAIL %s -> %s\n", #x, cudaGetErrorString(_e)); return 1; } } while (0)

int main(void) {
    if (oc_init() != 0) { printf("oc_init failed\n"); return 1; }
    const int N = 1024;
    const size_t bytes = (size_t)N * sizeof(float);
    float *src = (float *)malloc(bytes), *back = (float *)malloc(bytes);
    void *d0 = NULL, *d1 = NULL;
    for (int i = 0; i < N; i++) src[i] = (float)(i % 97) * 0.25f;
    CHK(cudaMalloc(&d0, bytes));
    CHK(cudaMalloc(&d1, bytes));
    CHK(cudaMemset(d0, 0, bytes));

    cudaStream_t s; CHK(cudaStreamCreate(&s));
    int cap = -1;
    CHK(cudaStreamIsCapturing(s, &cap));
    printf("capturing before begin: %d\n", cap);

    cudaGraph_t g = NULL;
    CHK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    CHK(cudaStreamIsCapturing(s, &cap));
    CHK(cudaMemcpyAsync(d0, src, bytes, cudaMemcpyHostToDevice, s));  // recorded, not run
    CHK(cudaMemsetAsync(d1, 0, bytes, s));
    CHK(cudaStreamEndCapture(s, &g));

    // proof it recorded rather than executed: d0 is still zero
    CHK(cudaMemcpy(back, d0, bytes, cudaMemcpyDeviceToHost));
    int nonzero = 0; for (int i = 0; i < N; i++) if (back[i] != 0.0f) nonzero++;
    printf("during capture d0 changes: %d (expect 0)\n", nonzero);

    size_t nn = 0;
    CHK(cudaGraphGetNodes(g, NULL, &nn));
    printf("graph nodes captured: %zu (expect 2)\n", nn);

    cudaGraphExec_t ex = NULL;
    CHK(cudaGraphInstantiate(&ex, g, NULL, NULL, 0));
    CHK(cudaGraphDestroy(g));            // exec must survive this

    CHK(cudaGraphLaunch(ex, s));
    CHK(cudaMemcpy(back, d0, bytes, cudaMemcpyDeviceToHost));
    int bad = 0;
    for (int i = 0; i < N; i++) if (back[i] != src[i]) bad++;
    printf("after replay d0 wrong: %d of %d\n", bad, N);
    if (bad) return 1;

    float *b1 = (float *)malloc(bytes);
    CHK(cudaMemcpy(b1, d1, bytes, cudaMemcpyDeviceToHost));
    int nz = 0; for (int i = 0; i < N; i++) if (b1[i] != 0.0f) nz++;
    printf("after replay d1 nonzero: %d (expect 0)\n", nz);
    free(b1);

    // exec update: swap in a different capture, replay again
    cudaGraph_t g2 = NULL;
    for (int i = 0; i < N; i++) src[i] = 7.5f;
    CHK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    CHK(cudaMemcpyAsync(d0, src, bytes, cudaMemcpyHostToDevice, s));
    CHK(cudaMemsetAsync(d1, 0, bytes, s));
    CHK(cudaStreamEndCapture(s, &g2));
    int upd = -1;
    CHK(cudaGraphExecUpdate(ex, g2, &upd));
    printf("exec update result: %d (expect 0)\n", upd);
    CHK(cudaGraphDestroy(g2));
    CHK(cudaGraphLaunch(ex, s));
    CHK(cudaMemcpy(back, d0, bytes, cudaMemcpyDeviceToHost));
    int bad2 = 0; for (int i = 0; i < N; i++) if (back[i] != 7.5f) bad2++;
    printf("after update d0 wrong: %d of %d (expect 0)\n", bad2, N);

    // nested capture must be refused, not silently corrupt the outer one
    CHK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    cudaError_t e = cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
    printf("nested capture refused: %s\n", cudaGetErrorString(e));
    cudaGraph_t g3 = NULL;
    CHK(cudaStreamEndCapture(s, &g3));
    CHK(cudaGraphDestroy(g3));

    CHK(cudaGraphExecDestroy(ex));
    CHK(cudaStreamDestroy(s));
    CHK(cudaFree(d0)); CHK(cudaFree(d1));
    free(src); free(back);
    printf(bad2 ? "FAIL\n" : "PASS\n");
    return bad2 ? 1 : 0;
}
