#!/bin/sh
# Build libocuda — the dependency-free CUDA driver API replacement.
# The C file is a symbol table; all rules live in ocuda-core (Rust).
set -e
cd "$(dirname "$0")/.."
OUT=${OUT:-/tmp/ocuda}
mkdir -p "$OUT"
cargo build --release -p ocuda-core
gcc -O2 -shared -fPIC -Wall -Wextra -o "$OUT/libocuda.so" libocuda/ocuda_abi.c libocuda/ocuda_exec.c libocuda/ocuda_escape_client.c \
    target/release/libocuda_core.a -Wl,-rpath,"$PWD/target/release" -lpthread -ldl -lm
echo "built: $OUT/libocuda.so"
echo "--- exports (expect 18: 17 cu* + backend name) ---"
nm -D --defined-only "$OUT/libocuda.so" | grep -cE " T (cu[A-Z]|ocuda_backend)"
echo "--- NVIDIA linkage (expect 0) ---"
ldd "$OUT/libocuda.so" | grep -ci nvidia || true
