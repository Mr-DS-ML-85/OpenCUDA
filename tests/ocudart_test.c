// ocudart: events, streams, memory and occupancy over our own runtime.
#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include "ocudart.h"
#include "ocrt.h"

#define CHK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { \
    printf("FAIL %s -> %s\n", #x, cudaGetErrorString(_e)); return 1; } } while (0)

int main(void) {
    if (oc_init() != 0) { printf("oc_init failed\n"); return 1; }

    int nd = 0, dev = -1, ver = 0;
    CHK(cudaGetDeviceCount(&nd));
    CHK(cudaGetDevice(&dev));
    CHK(cudaRuntimeGetVersion(&ver));
    printf("devices=%d current=%d runtime=%d\n", nd, dev, ver);

    const int N = 4096;
    const size_t bytes = (size_t)N * sizeof(float);
    float *src = NULL, *pinned = NULL, *back = NULL;
    float *d0 = NULL, *d1 = NULL;
    CHK(cudaMalloc((void **)&d0, bytes));
    CHK(cudaMalloc((void **)&d1, bytes));
    CHK(cudaHostAlloc((void **)&pinned, bytes, cudaHostAllocDefault));
    back = (float *)malloc(bytes);
    if (!back) return 1;
    for (int i = 0; i < N; i++) pinned[i] = (float)i * 0.5f;

    cudaStream_t s; cudaEvent_t a, b;
    CHK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    CHK(cudaEventCreateWithFlags(&a, cudaEventDefault));
    CHK(cudaEventCreateWithFlags(&b, cudaEventDefault));

    CHK(cudaEventRecord(a, s));
    CHK(cudaMemcpyAsync(d0, pinned, bytes, cudaMemcpyHostToDevice, s));
    CHK(cudaMemcpy(d1, d0, bytes, cudaMemcpyDeviceToDevice));   // staged D2D
    CHK(cudaMemcpyAsync(back, d1, bytes, cudaMemcpyDeviceToHost, s));
    CHK(cudaEventRecord(b, s));
    CHK(cudaEventSynchronize(b));

    float ms = 0;
    CHK(cudaEventElapsedTime(&ms, a, b));
    int bad = 0;
    for (int i = 0; i < N; i++) if (fabsf(back[i] - pinned[i]) > 1e-6f) bad++;
    printf("h2d -> d2d -> d2h: %d of %d wrong, elapsed %.3f ms\n", bad, N, ms);
    if (bad) return 1;

    CHK(cudaMemset(d0, 0, bytes));
    CHK(cudaMemcpy(back, d0, bytes, cudaMemcpyDeviceToHost));
    int zeros = 1;
    for (int i = 0; i < N; i++) if (back[i] != 0.0f) zeros = 0;
    printf("memset zero: %s\n", zeros ? "yes" : "no");

    int occ = -1;
    CHK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, NULL, 256, 0));
    printf("occupancy at block=256: %d blocks/SM\n", occ);

    cudaError_t e = cudaMemcpy(NULL, pinned, 8, cudaMemcpyHostToDevice);
    printf("null-arg refusal: %s\n", cudaGetErrorString(e));
    printf("last error clear: %s\n", cudaGetErrorString(cudaGetLastError()));

    CHK(cudaEventDestroy(a)); CHK(cudaEventDestroy(b)); CHK(cudaStreamDestroy(s));
    CHK(cudaFree(d0)); CHK(cudaFree(d1)); CHK(cudaFreeHost(pinned));
    free(back);
    printf("PASS\n");
    return 0;
}
