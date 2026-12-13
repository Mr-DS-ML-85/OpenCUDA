// Kernel launches must be capturable and replayable, not only copies. This is the
// part of graph capture llama.cpp actually uses. Argument values are copied at
// capture time (ocudart_int.h), so the test also proves the copy is real: it
// overwrites the host variables before replay and expects the ORIGINAL values.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ocudart.h"
#include "ocrt.h"

#define CHK(x) do { cudaError_t _e=(x); if (_e!=cudaSuccess) { \
    printf("FAIL %s -> %s\n", #x, cudaGetErrorString(_e)); return 1; } } while (0)

int main(int argc, char **argv) {
    if (argc < 2) { printf("usage: %s vadd.ptx\n", argv[0]); return 1; }
    if (oc_init() != 0) { printf("oc_init failed\n"); return 1; }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { printf("cannot open %s\n", argv[1]); return 1; }
    static char ptx[65536];
    size_t n = fread(ptx, 1, sizeof ptx, f); fclose(f);
    oc_module *m = oc_module_load(ptx, n);
    if (!m) { printf("load: %s\n", oc_last_error()); return 1; }
    void *fn = oc_module_fn(m, "oc_vadd");
    if (!fn) { printf("fn: %s\n", oc_last_error()); return 1; }

    const int N = 32;
    const size_t bytes = (size_t)N * sizeof(float);
    float a[32], b[32], out[32];
    for (int i = 0; i < N; i++) { a[i] = (float)i; b[i] = (float)(100 + i); }
    void *dA = NULL, *dB = NULL, *dC = NULL;
    CHK(cudaMalloc(&dA, bytes)); CHK(cudaMalloc(&dB, bytes)); CHK(cudaMalloc(&dC, bytes));
    CHK(cudaMemcpy(dA, a, bytes, cudaMemcpyHostToDevice));
    CHK(cudaMemcpy(dB, b, bytes, cudaMemcpyHostToDevice));
    CHK(cudaMemset(dC, 0, bytes));

    cudaStream_t s; CHK(cudaStreamCreate(&s));
    unsigned gx = 1, bx = (unsigned)N, shared = 0;
    unsigned narg = (unsigned)N;
    void *args[4] = { &dA, &dB, &dC, &narg };

    cudaGraph_t g = NULL;
    CHK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    CHK(cudaLaunchKernel(fn, gx, 1, 1, bx, 1, 1, args, shared, s));
    CHK(cudaStreamEndCapture(s, &g));
    size_t nn = 0; CHK(cudaGraphGetNodes(g, NULL, &nn));
    printf("kernel nodes captured: %zu (expect 1)\n", nn);

    cudaGraphExec_t ex = NULL;
    CHK(cudaGraphInstantiate(&ex, g, NULL, NULL, 0));
    CHK(cudaGraphDestroy(g));

    // Scramble the host arguments: if capture copied the values, replay still works.
    unsigned saved = narg; narg = 0; gx = 99;
    CHK(cudaGraphLaunch(ex, s));
    narg = saved;

    CHK(cudaMemcpy(out, dC, bytes, cudaMemcpyDeviceToHost));
    int bad = 0;
    for (int i = 0; i < N; i++) if (out[i] != a[i] + b[i]) bad++;
    printf("captured kernel replay: %d of %d wrong (expect 0), out[5]=%.1f\n", bad, N, out[5]);
    if (bad) return 1;

    // Refusal: 17 arguments cannot be copied safely at unknown widths.
    void *many[18];
    unsigned v[17];
    for (int i = 0; i < 17; i++) { v[i] = 1; many[i] = &v[i]; }
    many[17] = NULL;
    CHK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    cudaError_t e = cudaLaunchKernel(fn, gx, 1, 1, bx, 1, 1, many, shared, s);
    printf("17-arg capture refused: %s\n", cudaGetErrorString(e));
    cudaGraph_t g2 = NULL; CHK(cudaStreamEndCapture(s, &g2)); CHK(cudaGraphDestroy(g2));

    CHK(cudaGraphExecDestroy(ex)); CHK(cudaStreamDestroy(s));
    CHK(cudaFree(dA)); CHK(cudaFree(dB)); CHK(cudaFree(dC));
    printf((bad == 0 && e != cudaSuccess) ? "PASS\n" : "FAIL\n");
    return (bad == 0 && e != cudaSuccess) ? 0 : 1;
}
