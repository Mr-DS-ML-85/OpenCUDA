#!/bin/sh
# Build libocudart for the ZERO-NVIDIA path: libocuda (our driver) + od_submit_stub (refuses kernels).
# Proves the cuda* runtime surface works with no NVIDIA library loaded at all.
set -e
cd "$(dirname "$0")/.."
OUT=${OUT:-/tmp/ocud_native}
mkdir -p "$OUT"

bash libocuda/build.sh >/dev/null
cargo build --release -p ocudart-core

gcc -O2 -shared -fPIC -Wall -Ilibocblas -Ilibocudart \
    libocudart/ocudart.c libocudart/ocudart_graph.c libocblas/ocrt.c \
    libocudart/oc_submit_stub.c \
    -o "$OUT/libocudart.so" \
    -L/tmp/ocuda -locuda target/release/libocudart_core.a \
    -Wl,-rpath,/tmp/ocuda -lm -ldl

echo "built: $OUT/libocudart.so ($(nm -D --defined-only "$OUT/libocudart.so" | grep -c ' T cuda') cuda* exports)"
echo "--- NVIDIA linkage (expect 0) ---"
ldd "$OUT/libocudart.so" | grep -ci -e nvidia -e libcuda || true
echo "--- undefined symbols (expect only libc ones) ---"
nm -D --undefined-only "$OUT/libocudart.so" | grep -c -e nvidia -e ' cu[A-Z]' || true

gcc -O1 -Ilibocblas -Ilibocudart -o "$OUT/native_test" tests/ocudart_native_test.c \
    -L"$OUT" -locudart -Wl,-rpath,"$OUT"
"$OUT/native_test"
