// Exercises the .cu frontend additions: float subtraction, register-register
// integer multiply, `while` with a `<=` condition, and float reassignment.
// Compiled by OUR ocgen (no nvcc/clang); see tests/run_cu_ops_test.sh.
extern "C" __global__ void cuops(const float* a, const float* b, float* c, int n, int reps, int stride) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i < n) {
        float s = a[i] * b[i] - a[i];
        int t = 0;
        while (t <= reps) { s = s + b[i]; t = t + 1; }
        int j = i * stride;
        c[j] = s;
    }
}
