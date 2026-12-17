__global__ void k1(int *o, int v) { int i = threadIdx.x + blockIdx.x*blockDim.x; o[i] = v + 1; }
__global__ void k2(int *o, int v) { int i = threadIdx.x + blockIdx.x*blockDim.x; o[i] = v * 10; }
