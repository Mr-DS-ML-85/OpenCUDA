#!/bin/sh
# A real GEMM through libocuda: our kernel, our driver API, verified numbers.
set -e
cd "$(dirname "$0")/.."
bash libocuda/build.sh >/dev/null
[ -f /tmp/oc-blas-build/gemm_v2.ptx ] || bash tests/build_ocblas.sh >/dev/null 2>&1
gcc -O2 -o /tmp/libocuda_gemm tests/libocuda_gemm_test.c -ldl -lm
LD_LIBRARY_PATH="$PWD/target/release:${LD_LIBRARY_PATH}" OC_VENDOR_DRIVER=${OC_VENDOR_DRIVER:-1} /tmp/libocuda_gemm /tmp/oc-blas-build/gemm_v2.ptx
