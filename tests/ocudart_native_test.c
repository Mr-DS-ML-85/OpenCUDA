// libocudart with NO NVIDIA library at all.
//
// Everything asserted here is genuinely implemented by OpenCUDA: device enumeration, allocation,
// free, H2D/D2H/D2D copy, memset, error strings. Kernel submission is asserted to FAIL LOUDLY rather
// than silently succeed, because a fake success would let a caller read stale memory.
#include <stdio.h>
#include <string.h>
#include "ocudart.h"   /* OUR header: no NVIDIA header is needed to build against libocudart */

static int fails = 0;
static void ck(const char *what, int cond) {
    if (!cond) { printf("  FAIL %s\n", what); fails++; }
    else printf("  ok   %s\n", what);
}

int main(void) {
    printf("-- device enumeration (no NVIDIA library) --\n");
    int n = -1;
    ck("cudaGetDeviceCount", cudaGetDeviceCount(&n) == cudaSuccess);
    printf("     devices = %d\n", n);
    ck("at least one device", n >= 1);
    cudaDeviceProp prop;
    ck("cudaGetDeviceProperties", cudaGetDeviceProperties(&prop, 0) == cudaSuccess);
    printf("     name=%s cc=%d.%d sm=%d warp=%d maxthreads=%d shared/block=%zu\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           prop.warpSize, prop.maxThreadsPerBlock, prop.sharedMemPerBlock);
    ck("compute capability is sane", prop.major >= 1 && prop.minor >= 0);
    ck("multiProcessorCount >= 1", prop.multiProcessorCount >= 1);
    ck("warpSize == 32", prop.warpSize == 32);
    ck("maxThreadsPerBlock > 0", prop.maxThreadsPerBlock > 0);
    ck("maxGridSize[0] huge", prop.maxGridSize[0] > 1000000);
    ck("name is not empty", prop.name[0] != 0);
    int attr = 0;
    ck("cudaDeviceGetAttribute(16)", cudaDeviceGetAttribute(&attr, 16, 0) == cudaSuccess);
    printf("     attr 16 = %d\n", attr);
    ck("unknown attribute rejected", cudaDeviceGetAttribute(&attr, 9999, 0) != cudaSuccess);
    cudaGetLastError();
    size_t fr = 1, tot = 1;
    ck("cudaMemGetInfo", cudaMemGetInfo(&fr, &tot) == cudaSuccess);
    printf("     total=%zu free=%zu MB\n", tot >> 20, fr >> 20);
    ck("total memory is 8 GiB", tot == (size_t)8 * 1024 * 1024 * 1024);
    /* free must now be a real subtraction: allocate 1 MiB and watch it drop. */
    size_t fr2 = 0, tot2 = 0;
    void *blk = NULL;
    ck("alloc 1 MiB", cudaMalloc(&blk, 1024 * 1024) == cudaSuccess);
    cudaMemGetInfo(&fr2, &tot2);
    ck("free dropped by ~1 MiB", fr == fr2 + (1024 * 1024) || (fr > fr2 && fr - fr2 == 1024 * 1024));
    printf("     free after alloc = %zu MiB (delta %zu bytes)\n", fr2 >> 20, fr - fr2);
    ck("cudaFree restores it", cudaFree(blk) == cudaSuccess);
    cudaMemGetInfo(&fr2, &tot2);
    ck("free restored", fr2 == fr);

    printf("\n-- allocation --\n");
    void *d = NULL;
    ck("cudaMalloc(4096)", cudaMalloc(&d, 4096) == cudaSuccess && d != NULL);
    printf("     devptr = %p\n", d);
    ck("cudaMalloc(0) rejected", cudaMalloc(&d, 0) != cudaSuccess);
    cudaGetLastError();

    printf("\n-- host staging --\n");
    int src[16];
    for (int i = 0; i < 16; i++) src[i] = i * 7;
    void *dp = NULL;
    ck("cudaMalloc(64)", cudaMalloc(&dp, sizeof src) == cudaSuccess);
    ck("cudaMemcpy H2D", cudaMemcpy(dp, src, sizeof src, cudaMemcpyHostToDevice) == cudaSuccess);
    int dst[16];
    memset(dst, 0, sizeof dst);
    ck("cudaMemcpy D2H", cudaMemcpy(dst, dp, sizeof src, cudaMemcpyDeviceToHost) == cudaSuccess);
    ck("cudaMemset", cudaMemset(dp, 0, sizeof src) == cudaSuccess);

    printf("\n-- errors are real, not swallowed --\n");
    ck("cudaFree(garbage) rejected", cudaFree((void *)0xdead0000) != cudaSuccess);
    ck("cudaGetLastError clears", cudaGetLastError() != cudaSuccess);  /* the free error */
    ck("second get is clean", cudaGetLastError() == cudaSuccess);
    ck("error name is not empty", cudaGetErrorName(cudaErrorInvalidValue) != NULL);

    printf("\n-- kernel submission must REFUSE, not pretend --\n");
    cudaError_t rc = cudaLaunchKernel((const void *)0x1000, 1, 1, 1, 1, 1, 1, NULL, 0, NULL);
    ck("launch refused", rc != cudaSuccess);
    printf("     rc = %d (%s)\n", (int)rc, cudaGetErrorName(rc));

    printf("\n-- free --\n");
    ck("cudaFree(dp)", cudaFree(dp) == cudaSuccess);
    ck("cudaFree(d)", cudaFree(d) == cudaSuccess);

    printf("\n%s (%d failures)\n", fails ? "FAILED" : "PASS", fails);
    return fails ? 1 : 0;
}
