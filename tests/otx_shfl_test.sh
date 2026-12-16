#!/usr/bin/env bash
# shfl.down: validate the new ISA instruction on silicon before any kernel depends on it.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
BUILD=${BUILD:-/tmp/oc-shfl-build}
mkdir -p "$BUILD"
cargo build --release -p ocgen >/dev/null 2>&1
"$ROOT/target/release/ocgen" compile "$ROOT/tests/otx_shfl_test.otx" -o "$BUILD/shfl.ptx"
gcc -O2 -o "$BUILD/shfl_test" "$ROOT/tests/otx_shfl_test.c" "$ROOT/libocblas/ocrt.c" \
    -I "$ROOT/libocblas" -L "$ROOT/target/release" -lopen_furylibcuda -ldl -lm
LD_LIBRARY_PATH="$ROOT/target/release:${LD_LIBRARY_PATH:-}" OC_VENDOR_DRIVER=${OC_VENDOR_DRIVER:-1} \
    "$BUILD/shfl_test" "$BUILD/shfl.ptx" 2>&1 | grep -vE "open-furylibcuda|loading native"
