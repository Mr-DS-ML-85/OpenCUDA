#!/bin/sh
# Verify oc_gemm_wide end to end. Run gemm_wide_tile.sh first when it fails: that says whether
# the fills or the product are at fault.
set -e
cd "$(dirname "$0")/.."
bash libocuda/build.sh >/dev/null
python3 tests/gen_gemm_wide_otx.py > /tmp/wide.otx
./target/release/ocgen compile /tmp/wide.otx -o /tmp/wide.ptx >/dev/null
gcc -O2 -o /tmp/gemm_wide_test tests/gemm_wide_test.c -ldl -lm
LD_LIBRARY_PATH="$PWD/target/release:${LD_LIBRARY_PATH}" OC_VENDOR_DRIVER=${OC_VENDOR_DRIVER:-1} \
    /tmp/gemm_wide_test /tmp/wide.ptx
