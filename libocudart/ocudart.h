// ocudart — a libcudart-compatible runtime over ocrt.
//
// The measured consumer set is 45 of libcudart's 373 exports (spec/oc-0013 §2).
// This header declares the subset implemented so far, with the same names and
// argument shapes libcudart has, so an unmodified binary can link against it.
//
// Honest limits, stated where a caller will hit them:
//   * execution is synchronous, so cudaEventSynchronize is immediate and
//     cudaEventElapsedTime measures host wall time between records;
//   * this is not an ABI clone of libcudart — it is the callable subset the
//     measured consumer needs, per the rule in spec/oc-0009 §3.
#ifndef OCUDART_H
#define OCUDART_H

#include <stddef.h>
#include "cuda_device_prop.h"   /* our cudaDeviceProp, layout-verified against NVIDIA's */
#include "oc_devattr.h"         /* attribute ids parsed from cuda.h */

typedef struct oc_cudaDeviceProp cudaDeviceProp;
#include <stdint.h>

typedef int cudaError_t;
typedef void *cudaStream_t;
typedef void *cudaEvent_t;
typedef struct oc_graph *cudaGraph_t;
typedef struct oc_graph *cudaGraphExec_t;
typedef void *cudaGraphNode_t;

#define cudaStreamCaptureStatusNone 0
#define cudaStreamCaptureStatusActive 1
#define cudaStreamCaptureModeGlobal 0
#define cudaStreamCaptureModeThreadLocal 1
#define cudaStreamCaptureModeRelaxed 2

#define cudaSuccess 0
#define cudaErrorInvalidValue 1
#define cudaErrorUnknown 30   /* matches cuda_runtime_api.h, so a caller switch still works */
#define cudaErrorMemoryAllocation 2
#define cudaErrorInvalidResourceHandle 3
#define cudaErrorNotSupported 9
#define cudaErrorNotReady 34

#define cudaMemcpyHostToHost 0
#define cudaMemcpyHostToDevice 1
#define cudaMemcpyDeviceToHost 2
#define cudaMemcpyDeviceToDevice 3

#define cudaHostAllocDefault 0
#define cudaHostAllocPortable 1
#define cudaHostAllocMapped 2
#define cudaHostAllocWriteCombined 4

#define cudaEventDefault 0
#define cudaEventBlockingSync 1
#define cudaEventDisableTiming 2

#define cudaStreamDefault 0
#define cudaStreamNonBlocking 1

// error handling
cudaError_t cudaGetLastError(void);
cudaError_t cudaPeekAtLastError(void);
const char *cudaGetErrorString(cudaError_t e);
const char *cudaGetErrorName(cudaError_t e);
cudaError_t cudaGetDeviceProperties(cudaDeviceProp *prop, int dev);
cudaError_t cudaDeviceGetAttribute(int *v, int attr, int dev);
cudaError_t cudaMemGetInfo(size_t *freeb, size_t *total);

// device
cudaError_t cudaGetDeviceCount(int *n);
cudaError_t cudaGetDevice(int *d);
cudaError_t cudaSetDevice(int d);
cudaError_t cudaDeviceSynchronize(void);
cudaError_t cudaDeviceReset(void);

// memory
cudaError_t cudaMalloc(void **p, size_t bytes);
cudaError_t cudaFree(void *p);
cudaError_t cudaMallocHost(void **p, size_t bytes);
cudaError_t cudaHostAlloc(void **p, size_t bytes, unsigned flags);
cudaError_t cudaFreeHost(void *p);
cudaError_t cudaHostGetDevicePointer(void **dev_ptr, void *host_ptr, unsigned flags);
cudaError_t cudaMemcpy(void *dst, const void *src, size_t bytes, int kind);
cudaError_t cudaMemcpyAsync(void *dst, const void *src, size_t bytes, int kind, cudaStream_t s);
cudaError_t cudaMemset(void *dst, int value, size_t bytes);
cudaError_t cudaMemsetAsync(void *dst, int value, size_t bytes, cudaStream_t s);

// streams
cudaError_t cudaStreamCreate(cudaStream_t *s);
cudaError_t cudaStreamCreateWithFlags(cudaStream_t *s, unsigned flags);
cudaError_t cudaStreamDestroy(cudaStream_t s);
cudaError_t cudaStreamSynchronize(cudaStream_t s);
cudaError_t cudaStreamWaitEvent(cudaStream_t s, cudaEvent_t e, unsigned flags);

// events
cudaError_t cudaEventCreate(cudaEvent_t *e);
cudaError_t cudaEventCreateWithFlags(cudaEvent_t *e, unsigned flags);
cudaError_t cudaEventDestroy(cudaEvent_t e);
cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t s);
cudaError_t cudaEventSynchronize(cudaEvent_t e);
cudaError_t cudaEventElapsedTime(float *ms, cudaEvent_t start, cudaEvent_t end);
cudaError_t cudaEventQuery(cudaEvent_t e);

// launch + introspection
cudaError_t cudaLaunchKernel(const void *func, unsigned gx, unsigned gy, unsigned gz,
                             unsigned bx, unsigned by, unsigned bz,
                             void **args, size_t shared, cudaStream_t s);
cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int *n, const void *func,
                                                          int block, size_t dyn_shared);
cudaError_t cudaRuntimeGetVersion(int *v);

// graph capture, instantiation and replay (oc-0013 §2: on the measured path)
cudaError_t cudaStreamBeginCapture(cudaStream_t s, int mode);
cudaError_t cudaStreamEndCapture(cudaStream_t s, cudaGraph_t *g);
cudaError_t cudaStreamIsCapturing(cudaStream_t s, int *status);
cudaError_t cudaGraphDestroy(cudaGraph_t g);
cudaError_t cudaGraphGetNodes(cudaGraph_t g, cudaGraphNode_t *nodes, size_t *n);
cudaError_t cudaGraphInstantiate(cudaGraphExec_t *exec, cudaGraph_t g,
                                 cudaGraphNode_t *err_node, char *log, size_t log_bytes);
cudaError_t cudaGraphExecUpdate(cudaGraphExec_t exec, cudaGraph_t g, int *result);
cudaError_t cudaGraphLaunch(cudaGraphExec_t exec, cudaStream_t s);
cudaError_t cudaGraphExecDestroy(cudaGraphExec_t exec);

#endif
