#!/usr/bin/env bash
# Gate B1 (runtime half): the intrinsics this subset accepts must RUN on hardware and match a CPU reference.
# Compiling is not the claim; a lowering that compiles but computes the wrong number has to fail here.
set -u
cd "$(dirname "$0")/.."
cargo build -q --release -p onvrtc && cargo build -q --release -p open-furylibcuda || { echo "FAIL: build"; exit 3; }
OUT=${OC_INTRINSICS_OUT:-/tmp/oc-intrinsics}
mkdir -p "$OUT" && cp target/release/libonvrtc.so "$OUT/" || exit 3
gcc -O2 -Ilibocblas -o "$OUT/intrinsics_test" tests/intrinsics_test.c libocblas/ocrt.c \
    -Ltarget/release -lopen_furylibcuda -Wl,-rpath,"$PWD/target/release" -ldl -lm || { echo "FAIL: gate build"; exit 3; }
LD_LIBRARY_PATH="$OUT" OC_VENDOR_DRIVER=${OC_VENDOR_DRIVER:-1} "$OUT/intrinsics_test"
