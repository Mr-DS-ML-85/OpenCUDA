// Does OUR cudaDeviceProp agree with NVIDIA's, field for field?
//
// This is the only way to know. The struct is passed by pointer from caller-compiled code, so a
// disagreement in any offset is silent memory corruption in the caller's frame, not a compile error.
// Both definitions are included here and every field is compared with offsetof.
#define cudaDeviceProp nvidia_prop_t
#include <cuda_runtime_api.h>
#undef cudaDeviceProp

#include "../libocudart/cuda_device_prop.h"

#include <stdio.h>
#include <stddef.h>

static int fails = 0;
#define CK(field) do { \
    size_t a = offsetof(struct nvidia_prop_t, field), b = offsetof(struct oc_cudaDeviceProp, field); \
    if (a != b) { printf("  FAIL %-40s nvidia=%-4zu ours=%-4zu\n", #field, a, b); fails++; } \
} while (0)

int main(void) {
    printf("sizeof: nvidia=%zu ours=%zu\n", sizeof(struct nvidia_prop_t), sizeof(struct oc_cudaDeviceProp));
    if (sizeof(struct nvidia_prop_t) != sizeof(struct oc_cudaDeviceProp)) { printf("  FAIL sizeof\n"); fails++; }
    CK(name); CK(uuid); CK(luid); CK(totalGlobalMem); CK(sharedMemPerBlock);
    CK(regsPerBlock); CK(warpSize); CK(maxThreadsPerBlock); CK(maxThreadsDim);
    CK(maxGridSize); CK(totalConstMem); CK(major); CK(minor);
    CK(textureAlignment); CK(texturePitchAlignment); CK(multiProcessorCount);
    CK(integrated); CK(canMapHostMemory); CK(maxTexture1D); CK(maxTexture2D);
    CK(maxTexture3D); CK(surfaceAlignment); CK(concurrentKernels); CK(ECCEnabled);
    CK(pciBusID); CK(pciDeviceID); CK(tccDriver); CK(asyncEngineCount);
    CK(memoryBusWidth); CK(l2CacheSize); CK(maxThreadsPerMultiProcessor);
    CK(sharedMemPerMultiprocessor); CK(regsPerMultiprocessor); CK(managedMemory);
    CK(cooperativeLaunch); CK(sharedMemPerBlockOptin); CK(maxBlocksPerMultiProcessor);
    CK(hostRegisterSupported); CK(memoryPoolsSupported); CK(clusterLaunch); CK(reserved);
    printf("%s (%d failures)\n", fails ? "MISMATCH" : "layout identical", fails);
    return fails ? 1 : 0;
}
