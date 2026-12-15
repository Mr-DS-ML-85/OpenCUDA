#!/bin/sh
# libocuda EXECUTES a kernel end to end: our driver API + our compiler, verified against a CPU reference.
#
# Prints the backend. If it says "shim", the executor is the vendor kernel driver and the run is NOT
# vendor-free-free; say so, do not imply otherwise.
set -e
cd "$(dirname "$0")/.."
bash libocuda/build.sh >/dev/null
./target/release/ocgen cu "${1:-/tmp/addk.cu}" -o /tmp/addk.ptx >/dev/null 2>&1 || true
[ -f /tmp/addk.cu ] || printf '__global__ void addk(float *a, float *b, float *c) {\n  int i = threadIdx.x + blockIdx.x * blockDim.x;\n  c[i] = a[i] + b[i];\n}\n' > /tmp/addk.cu
./target/release/ocgen cu /tmp/addk.cu -o /tmp/addk.ptx
gcc -O2 -o /tmp/libocuda_run tests/libocuda_run_test.c -ldl -lm
LD_LIBRARY_PATH="$PWD/target/release:${LD_LIBRARY_PATH}" OC_VENDOR_DRIVER=${OC_VENDOR_DRIVER:-1} /tmp/libocuda_run /tmp/addk.ptx
