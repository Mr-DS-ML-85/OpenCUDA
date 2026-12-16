#!/usr/bin/env bash
# q8_1 quantiser in our own ISA, byte-compared against a host reference implementation.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD; BUILD=${BUILD:-/tmp/oc-q4k-build}; mkdir -p "$BUILD"
cargo build --release -p ocgen >/dev/null 2>&1
export BUILD; OC_ARCH=${OC_ARCH:-sm_89} bash tests/build_q4k.sh >/dev/null
target/release/ocgen compile libocblas/q8_1.otx -o "$BUILD/q8_1.ptx" >/dev/null
gcc -O2 -o "$BUILD/q8_1_otx_test" tests/q8_1_otx_test.c libocblas/ocrt.c libocblas/ocq4k_host.c \
    -I libocblas -I "$BUILD" -L "$ROOT/target/release" -lopen_furylibcuda -lm
LD_LIBRARY_PATH="$ROOT/target/release:${LD_LIBRARY_PATH:-}" OC_VENDOR_DRIVER=${OC_VENDOR_DRIVER:-1} \
    "$BUILD/q8_1_otx_test" "$BUILD/q8_1.ptx" 2>&1 | grep -vE "open-furylibcuda|loading native"
