#!/bin/sh
# Build libocudart (libcudart-compatible runtime) and run its three tests.
# No nvcc, no NVIDIA user-space: ocrt reaches libcuda.so.1 only, for the 17 driver
# entry points spec/oc-0012 §6 measured.
set -e
cd "$(dirname "$0")/.."
OUT=${OUT:-/tmp/ocud}
mkdir -p "$OUT"
cargo build --release -p ocudart-core   # Rust core provides the gate rules
cargo build --release -q -p open-furylibcuda 2>/dev/null

gcc -O2 -shared -fPIC -Wall -Ilibocblas -Ilibocudart \
    libocudart/ocudart.c libocudart/ocudart_graph.c libocblas/ocrt.c \
    -o "$OUT/libocudart.so" \
    -Ltarget/release -lopen_furylibcuda target/release/libocudart_core.a -Wl,-rpath,"$PWD/target/release" -lm

if ldd "$OUT/libocudart.so" | grep -q libcudart; then
    echo "FATAL: libcudart linked"; exit 1
fi
# These tests execute real kernels, so they need a driver. The default path is the
# native backend, which is probe-only (spec/oc-0024), so the hardware tests opt in to
# the vendor shim EXPLICITLY. A test that silently used libcuda.so would make every
# green result a measurement of NVIDIA's driver rather than of our code.
export OC_VENDOR_DRIVER=1

echo "built: $OUT/libocudart.so ($(nm -D --defined-only "$OUT/libocudart.so" | grep -c ' T cuda') cuda* exports, no libcudart)"

CFLAGS_TEST="-O1 -Ilibocblas -Ilibocudart"
LIBS="-L$OUT -locudart -Ltarget/release -lopen_furylibcuda target/release/libocudart_core.a -Wl,-rpath,$OUT -Wl,-rpath,$PWD/target/release -lm"

echo "--- ocudart_test ---"
gcc $CFLAGS_TEST -o "$OUT/ocudart_test" tests/ocudart_test.c $LIBS
"$OUT/ocudart_test"

echo "--- ocudart_graph_test ---"
gcc $CFLAGS_TEST -o "$OUT/ocudart_graph_test" tests/ocudart_graph_test.c $LIBS
"$OUT/ocudart_graph_test"

echo "--- ocudart_kernel_capture_test ---"
./target/release/ocgen compile tests/vadd_capture.otx -o "$OUT/vadd.ptx" >/dev/null
gcc $CFLAGS_TEST -o "$OUT/ocudart_kcap_test" tests/ocudart_kernel_capture_test.c $LIBS
"$OUT/ocudart_kcap_test" "$OUT/vadd.ptx"

echo "--- ocudart_pinned_test ---"
gcc $CFLAGS_TEST -o "$OUT/ocudart_pinned_test" tests/ocudart_pinned_test.c $LIBS
"$OUT/ocudart_pinned_test"
