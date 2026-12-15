#!/bin/sh
# Build libonvrtc (clean-room libnvrtc) and run its test.
# The compilation nvrtc performs is done by OpenCUDA's OWN compiler (ocgen). No NVIDIA anything.
set -e
cd "$(dirname "$0")/.."
OUT=${OUT:-/tmp/onvrtc}
mkdir -p "$OUT"
cargo build --release -p onvrtc
cp target/release/libonvrtc.so "$OUT/"
echo "built: $OUT/libonvrtc.so ($(nm -D --defined-only "$OUT/libonvrtc.so" | awk '$2=="T"{print $3}' | grep -c '^nvrtc') nvrtc* exports)"
echo "--- NVIDIA linkage (expect 0) ---"
ldd "$OUT/libonvrtc.so" | grep -ci nvidia || true
gcc -O2 -o "$OUT/onvrtc_test" tests/onvrtc_test.c -ldl
LD_LIBRARY_PATH="$OUT:$LD_LIBRARY_PATH" "$OUT/onvrtc_test"
