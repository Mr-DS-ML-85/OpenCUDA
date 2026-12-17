#!/usr/bin/env bash
# Gate B1: the CUDA C subset ocgen accepts is declared and enforced in both directions.
set -u
cd "$(dirname "$0")/.."
cargo build -q --release -p onvrtc 2>/dev/null || { echo "FAIL: libonvrtc did not build"; exit 3; }
OUT=${OC_CU_OUT:-/tmp/oc-cusubset}
mkdir -p "$OUT" && cp target/release/libonvrtc.so "$OUT/" || exit 3
gcc -O2 -o "$OUT/cu_subset_test" tests/cu_subset_test.c -ldl || { echo "FAIL: gate did not build"; exit 3; }
cd "$OUT" || exit 3
LD_LIBRARY_PATH="$OUT" ./cu_subset_test
