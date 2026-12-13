#!/usr/bin/env bash
# Build libocblas.so with NO NVIDIA toolchain anywhere.
#
#   code generator : ocgen   (ours, Rust)   .otx  -> PTX
#   runtime        : libopen_furylibcuda (ours)
#   host compiler  : gcc     (system)
#
# nvcc is not invoked. It is not a fallback. If a kernel cannot be expressed in
# .otx, it does not ship.
#
#   usage: tests/build_ocblas.sh [arch]
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
ARCH=${1:-${OC_ARCH:-sm_35}}
RT=${OC_RT_DIR:-$ROOT/target/release}
B=${OC_BUILD:-/tmp/oc-blas-build}
OCGEN=$ROOT/target/release/ocgen
mkdir -p "$B"

[ -x "$OCGEN" ] || { echo "build ocgen first: cargo build --release -p ocgen"; exit 1; }

echo "[1/5] .otx -> PTX with ocgen  (no nvcc)"
# Two kernels: the shared-memory tiled GEMM and the register-blocked fallback.
"$OCGEN" compile "$ROOT/libocblas/gemm.otx"       -o "$B/gemm_rb.ptx"
"$OCGEN" compile "$ROOT/libocblas/gemm_tiled.otx" -o "$B/gemm_tiled.ptx"
"$ROOT/target/release/ocgen" compile "$ROOT/libocblas/transform.otx" -o "$B/transform.ptx" >/dev/null
python3 "$ROOT/tests/link_ptx.py" "$B/ocblas.ptx" "$B/gemm_rb.ptx" "$B/gemm_tiled.ptx" "$B/transform.ptx"

echo "[2/5] embed PTX"
python3 "$ROOT/tests/embed_ptx.py" "$B/ocblas.ptx" "$B/ocblas_ptx.h" OC_BLAS_PTX

echo "[3/5] libocblas.so (gcc + our runtime)"
SRC="$ROOT/libocblas/ocblas_host.c $ROOT/libocblas/ocblas_lt.c $ROOT/libocblas/ocblas_launch.c $ROOT/libocblas/ocrt.c"
INC="-I$ROOT/libocblas -I$B"
LNK="-L$RT -lopen_furylibcuda -Wl,-rpath,$RT"
gcc -O2 -fPIC -shared $INC -o "$B/libocblas.so" $SRC $LNK

echo "[4/5] dependency check"
if ldd "$B/libocblas.so" | grep -qE "libcudart|libcublas|libcublasLt"; then
    echo "FAIL: vendor runtime linked"; ldd "$B/libocblas.so"; exit 1
fi
ldd "$B/libocblas.so" | grep -E "open_furylibcuda|libc\.so" | sed 's/^/      /'

echo "[5/5] tests"
gcc -O2 $INC -o "$B/ocblas_abi_test" "$ROOT/tests/ocblas_abi_test.c" $SRC $LNK -lm
# ABI constants vs the vendor's own headers. Test-only, host-only, compiled by g++
# (not nvcc) — it asserts OUR numbers equal THEIRS so drift cannot go unnoticed.
if [ -n "${CUDA_INC:-}" ] && [ -d "${CUDA_INC}" ]; then
    python3 "$ROOT/tests/abi_gen.py" "$ROOT/libocblas/ocabi.h" > "$B/abi_check.cpp"
    g++ -std=c++17 -I"$CUDA_INC" -c "$B/abi_check.cpp" -o "$B/abi_check.o"
    echo "      ok: enumerator values match the vendor ABI"
else
    echo "      skipped: set CUDA_INC to the CUDA include dir to verify ABI constants"
fi
echo
echo "built: $B/libocblas.so  (nvcc was never invoked)"
