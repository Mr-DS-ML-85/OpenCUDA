#!/bin/sh
# Build libocudart (the libcudart-compatible runtime) and its test. No nvcc, no NVIDIA
# user-space: ocrt reaches libcuda.so.1 only, for the 17 driver entry points oc-0012 §6
# measured.
set -e
cd "$(dirname "$0")/.."
OUT=${OUT:-/tmp/ocud}
mkdir -p "$OUT"
cargo build --release -q -p open-furylibcuda
gcc -O2 -shared -fPIC -Wall -Ilibocblas -Ilibocudart \
    libocudart/ocudart.c libocblas/ocrt.c \
    -o "$OUT/libocudart.so" \
    -Ltarget/release -lopen_furylibcuda -Wl,-rpath,"$PWD/target/release" -lm
if ldd "$OUT/libocudart.so" | grep -q libcudart; then
    echo "FATAL: libcudart linked"; exit 1
fi
echo "built: $OUT/libocudart.so ($(nm -D --defined-only "$OUT/libocudart.so" | grep -c ' T cuda') cuda* exports, no libcudart)"
gcc -O1 -Ilibocblas -Ilibocudart -o "$OUT/ocudart_test" tests/ocudart_test.c \
    -L"$OUT" -locudart -Ltarget/release -lopen_furylibcuda \
    -Wl,-rpath,"$OUT" -Wl,-rpath,"$PWD/target/release" -lm
"$OUT/ocudart_test"
