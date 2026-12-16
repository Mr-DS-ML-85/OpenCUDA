#!/usr/bin/env bash
# Build the Q4_K matvec and its tests WITHOUT linking libcudart.
#
# nvcc appears here once, and only as an assembler: `-ptx` turns device code into
# PTX text. The host program is plain C, linked against libopen_furylibcuda (ours).
#
#   usage: tests/build_q4k.sh [arch]
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
# sm_35 is gone in CUDA 13.1; the default follows the local card.
ARCH=${1:-${OC_ARCH:-sm_89}}
RT=${OC_RT_DIR:-$ROOT/target/release}
# Host compiler for nvcc's property probe. CUDA 13.1 rejects several host compilers and drops sm_35
# entirely, so both are overridable and the default is whatever g++ actually exists.
for c in ${OC_CXXBIN:-} g++ g++-15 g++-13; do
    [ -n "$c" ] && command -v "$c" >/dev/null 2>&1 && { CXXBIN=$(command -v "$c"); break; }
done
CXXBIN=${CXXBIN:-g++}
BUILD=${OC_BUILD:-/tmp/oc-q4k-build}
mkdir -p "$BUILD"

echo "[1/4] decode kernels: .otx -> PTX with ocgen  (no nvcc anywhere)"
OCGEN="$ROOT/target/release/ocgen"
[ -x "$OCGEN" ] || OCGEN="$ROOT/target/debug/ocgen"
"$OCGEN" compile "$ROOT/libocblas/q4k_dp4a.otx" -o "$BUILD/ocq4k_otx.ptx"
"$OCGEN" compile "$ROOT/libocblas/q4k_exact.otx" -o "$BUILD/ocq4k_exact_otx.ptx"
"$OCGEN" compile "$ROOT/libocblas/q8_1.otx"      -o "$BUILD/ocq8_1_otx.ptx"
"$OCGEN" compile "$ROOT/libocblas/fp32_matvec.otx" -o "$BUILD/ocfp32_otx.ptx"

echo "[2/4] embed each PTX as a NUL-terminated C string"
python3 "$ROOT/tests/embed_ptx.py" "$BUILD/ocq4k_otx.ptx" "$BUILD/ocq4k_otx_ptx.h" OC_Q4K_OTX_PTX
python3 "$ROOT/tests/embed_ptx.py" "$BUILD/ocq4k_exact_otx.ptx" "$BUILD/ocq4k_exact_otx_ptx.h" OC_Q4K_EXACT_OTX_PTX
python3 "$ROOT/tests/embed_ptx.py" "$BUILD/ocq8_1_otx.ptx" "$BUILD/ocq8_1_otx_ptx.h" OC_Q8_1_OTX_PTX
python3 "$ROOT/tests/embed_ptx.py" "$BUILD/ocfp32_otx.ptx" "$BUILD/ocfp32_otx_ptx.h" OC_FP32_OTX_PTX

echo "[3/4] host C -> binaries (no libcudart, no CUDA headers)"
CFLAGS="-O2 -I$ROOT/libocblas -I$BUILD"
LDFLAGS="-L$RT -lopen_furylibcuda -Wl,-rpath,$RT -lm"
gcc $CFLAGS -o "$BUILD/q4k_gemv_test" "$ROOT/tests/q4k_gemv_test.c" \
    "$ROOT/libocblas/ocq4k_host.c" "$ROOT/libocblas/ocrt.c" $LDFLAGS
gcc $CFLAGS -o "$BUILD/q4k_bench" "$ROOT/tests/q4k_bench.c" \
    "$ROOT/libocblas/ocq4k_host.c" "$ROOT/libocblas/ocrt.c" $LDFLAGS

echo "[4/4] verify no NVIDIA runtime is linked"
if ldd "$BUILD/q4k_gemv_test" | grep -qE "libcudart|libcublas"; then
    echo "FAIL: a vendor runtime is linked"; ldd "$BUILD/q4k_gemv_test"; exit 1
fi
ldd "$BUILD/q4k_gemv_test" | grep -E "open_furylibcuda|libc\.so" | sed 's/^/      /'
echo "ok: no libcudart / libcublas in the link line"
