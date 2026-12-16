#!/usr/bin/env bash
# The GEMM shape gate: every shape the fast kernel cannot honour must fall back to the exact kernel or
# refuse. It must never return a wrong answer. Built with ocgen only - no NVIDIA toolchain.
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
B=${BUILD:-/tmp/oc-shape-gate}
LIBDIR=${OCBLAS_BUILD:-/tmp/oc-blas-build}     # tests/build_ocblas.sh writes here
mkdir -p "$B"
bash tests/build_ocblas.sh >/dev/null 2>&1 || { echo "FAIL: libocblas build failed"; exit 1; }
[ -f "$LIBDIR/libocblas.so" ] || { echo "FAIL: no libocblas.so at $LIBDIR"; exit 1; }
gcc -O2 -o "$B/shape_gate" tests/ocblas_shape_gate_test.c libocblas/ocrt.c libocblas/ocblas_host.c \
    -I libocblas -L "$LIBDIR" -locblas -L "$ROOT/target/release" -lopen_furylibcuda -ldl -lm || exit 1
LD_LIBRARY_PATH="$LIBDIR:$ROOT/target/release:${LD_LIBRARY_PATH:-}" OC_VENDOR_DRIVER=${OC_VENDOR_DRIVER:-1} \
    "$B/shape_gate" 2>&1 | grep -vE "open-furylibcuda|loading native"
