#!/usr/bin/env bash
# Does our runtime load a cubin (not PTX) for THIS GPU's arch?
#
# The image is extracted from a vendor library by tests/fatbin_extract.py and used as a test INPUT - it is
# not built by us and no vendor tool touches it. What is under test is ocrt -> cuModuleLoadData on a cubin,
# which is what an .oc container will carry on the sm_80+ path once our own encoder exists.
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
B=${BUILD:-/tmp/oc-cubin-test}
mkdir -p "$B"
LIB=${CUDA_LIB:-/home/irfan/cuda-re/libcublasLt.so.11.5.2.43}
if [ ! -f "$LIB" ]; then echo "SKIP: no vendor library at $LIB"; exit 0; fi

python3 tests/fatbin_extract.py "$LIB" "$B" >/dev/null 2>&1
# Try the extracted cubins largest-first. The driver decides which arch this GPU can run, so asking it is
# more reliable than inferring it from nvidia-smi text - and the largest image that loads is the one that
# actually has a .text worth testing.
gcc -O2 -o "$B/ocrt_cubin_test" tests/ocrt_cubin_test.c libocblas/ocrt.c \
    -I libocblas -L "$ROOT/target/release" -lopen_furylibcuda -lm || exit 1
ok=0
for f in $(ls -S "$B"/cubin_sm*.bin 2>/dev/null); do
    out=$(LD_LIBRARY_PATH="$ROOT/target/release:${LD_LIBRARY_PATH:-}" OC_VENDOR_DRIVER=${OC_VENDOR_DRIVER:-1} \
          "$B/ocrt_cubin_test" "$f" 2>&1 | grep -vE "open-furylibcuda|loading native")
    if echo "$out" | grep -q "PASS"; then
        echo "  $(basename "$f") ($(stat -c%s "$f") bytes)"
        echo "$out" | sed 's/^/  /'
        ok=1
        break
    fi
done
[ $ok -eq 1 ] || { echo "FAIL: our runtime accepted none of the extracted cubins"; exit 1; }
