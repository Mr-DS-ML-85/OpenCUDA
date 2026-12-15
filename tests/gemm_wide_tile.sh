#!/bin/sh
# Localise oc_gemm_wide's error: dump the shared tiles and compare cell-by-cell.
set -e
cd "$(dirname "$0")/.."
bash libocuda/build.sh >/dev/null
python3 tests/gen_gemm_wide_dump.py > /tmp/wide_dump.otx
./target/release/ocgen compile /tmp/wide_dump.otx -o /tmp/wide_dump.ptx
gcc -O2 -o /tmp/gemm_wide_tile tests/gemm_wide_tile_test.c -ldl -lm
LD_LIBRARY_PATH="$PWD/target/release:${LD_LIBRARY_PATH}" OC_VENDOR_DRIVER=${OC_VENDOR_DRIVER:-1} \
    /tmp/gemm_wide_tile /tmp/wide_dump.ptx
