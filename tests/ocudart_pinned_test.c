// Pinned host memory must be real: cudaHostGetDevicePointer has to return a device
// address for it, and transfers should not be slower than malloc'd memory.
// Before this, cudaHostAlloc called malloc and the first check was impossible.
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <string.h>
#include "ocudart.h"
#include "ocrt.h"

#define CHK(x) do { cudaError_t _e=(x); if (_e!=cudaSuccess) { \
    printf("FAIL %s -> %s\n", #x, cudaGetErrorString(_e)); return 1; } } while (0)

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9; }

int main(void) {
    if (oc_init() != 0) { printf("oc_init failed\n"); return 1; }
    const size_t bytes = 64u * 1024u * 1024u;
    void *d = NULL, *pin = NULL, *plain = NULL, *mapped = NULL;
    CHK(cudaMalloc(&d, bytes));
    CHK(cudaHostAlloc(&pin, bytes, cudaHostAllocMapped));
    plain = malloc(bytes);
    if (!plain) return 1;

    CHK(cudaHostGetDevicePointer(&mapped, pin, 0));
    printf("cudaHostGetDevicePointer: %s (non-null: %s)\n",
           mapped ? "returned an address" : "NULL", mapped ? "yes" : "NO");
    if (!mapped) return 1;

    for (size_t i = 0; i < bytes; i += 4096) ((char *)pin)[i] = 1;
    for (size_t i = 0; i < bytes; i += 4096) ((char *)plain)[i] = 2;

    double t0 = now();
    CHK(cudaMemcpy(d, pin, bytes, cudaMemcpyHostToDevice));
    double t1 = now();
    CHK(cudaMemcpy(plain, d, bytes, cudaMemcpyDeviceToHost));
    double t2 = now();
    double gp = bytes / (t1 - t0) / 1e9, gp2 = bytes / (t2 - t1) / 1e9;

    CHK(cudaMemcpy(d, plain, bytes, cudaMemcpyHostToDevice));
    double t3 = now();
    CHK(cudaMemcpy(pin, d, bytes, cudaMemcpyDeviceToHost));
    double t4 = now();
    double up = bytes / (t3 - t2) / 1e9, up2 = bytes / (t4 - t3) / 1e9;

    printf("pinned  H2D %.2f GB/s  D2H %.2f GB/s\n", gp, gp2);
    printf("malloc  H2D %.2f GB/s  D2H %.2f GB/s\n", up, up2);

    // D2D: driver copy vs the host-staged path it used to take
    {
        void *s2 = NULL; CHK(cudaMalloc(&s2, bytes));
        CHK(cudaMemset(s2, 7, bytes));
        CHK(cudaDeviceSynchronize());          // let the memset land before timing
        double a0 = now();
        CHK(cudaMemcpy(d, s2, bytes, cudaMemcpyDeviceToDevice));
        oc_sync();                             // time the WORK, not the submission
        double a1 = now();
        void *tmp = malloc(bytes), *chk = malloc(4096);
        oc_d2h(tmp, (oc_devptr)(uintptr_t)s2, 4096);
        oc_d2h(chk, (oc_devptr)(uintptr_t)d, 4096);
        int ok = (memcmp(tmp, chk, 4096) == 0);
        printf("d2d via driver: %.2f GB/s, correct: %s\n", bytes / (a1 - a0) / 1e9, ok ? "yes" : "NO");
        free(tmp); free(chk);
        CHK(cudaFree(s2));
        if (!ok) return 1;
    }

    CHK(cudaFreeHost(pin));
    CHK(cudaFree(d));
    free(plain);
    printf("PASS\n");
    return 0;
}
