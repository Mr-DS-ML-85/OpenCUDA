#!/bin/sh
# .cu frontend GPU test: our ocgen compiles tests/cu_ops.cu (float sub, int
# reg-reg mul, while, <=) to PTX; our runtime launches it. No nvcc/clang.
set -e
cd "$(dirname "$0")/.."
OUT=${OUT:-/tmp/oc-cuops}
mkdir -p "$OUT"
cargo build --release -q -p ocgen
./target/release/ocgen cu tests/cu_ops.cu -o "$OUT/cu_ops.ptx" --otx "$OUT/cu_ops.otx"
gcc -O1 -Ilibocblas -o "$OUT/cu_ops_test" tests/cu_ops_test.c libocblas/ocrt.c \
    -Ltarget/release -lopen_furylibcuda -Wl,-rpath,"$PWD/target/release" -lm
"$OUT/cu_ops_test" "$OUT/cu_ops.ptx"
