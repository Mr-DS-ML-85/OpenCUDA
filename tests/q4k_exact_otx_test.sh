#!/usr/bin/env bash
# Exact (float) Q4_K matvec in our own ISA, against the CPU oracle in ocquant.h, across four shapes.
# No NVIDIA toolchain takes part: the reference is our own double-precision dequantiser.
# The nb=1 / nb=2 pair is the one that caught a block-stride pointer bug: nb=1 was bit-exact while nb=2
# was 16/16 wrong, because the bug was `b*32` where the twin uses `b*OC_QK_K` (256).
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
BUILD=${BUILD:-/tmp/oc-q4k-build}
mkdir -p "$BUILD"
cargo build --release -p ocgen >/dev/null 2>&1
export BUILD
OC_CXXBIN=${OC_CXXBIN:-} OC_ARCH=${OC_ARCH:-sm_89} bash tests/build_q4k.sh >/dev/null
python3 tests/gen_q4k_exact_otx.py > "$BUILD/q4k_exact.otx"
target/release/ocgen compile "$BUILD/q4k_exact.otx" -o "$BUILD/q4k_exact.ptx" >/dev/null
gcc -O2 -o "$BUILD/q4k_exact_otx_test" tests/q4k_exact_otx_test.c \
    libocblas/ocrt.c libocblas/ocq4k_host.c -I libocblas -I "$BUILD" \
    -L "$ROOT/target/release" -lopen_furylibcuda -lm
rc=0
for shape in "16 1" "16 2" "64 4" "4096 16"; do
    LD_LIBRARY_PATH="$ROOT/target/release:${LD_LIBRARY_PATH:-}" OC_VENDOR_DRIVER=${OC_VENDOR_DRIVER:-1} \
        "$BUILD/q4k_exact_otx_test" "$BUILD/q4k_exact.ptx" $shape 2>&1 \
        | grep -vE "open-furylibcuda|loading native" || rc=1
done
exit $rc
