#!/bin/sh
# oc_gemm_wide_edge must be exact for ANY shape, including 1x1x1.
# The grid must be a CEILING: 100/64 is 1, and truncating it drops a tile while looking correct.
set -e
cd "$(dirname "$0")/.."
bash libocuda/build.sh >/dev/null
python3 tests/gen_gemm_wide_edge_otx.py > /tmp/edge.otx
./target/release/ocgen compile /tmp/edge.otx -o /tmp/edge.ptx >/dev/null
gcc -O2 -o /tmp/gemm_wide_test tests/gemm_wide_test.c -ldl -lm
for sz in "64 64 32" "100 76 100" "127 63 95" "33 65 97" "1 1 1" "128 128 128" "250 250 250"; do
    LD_LIBRARY_PATH="$PWD/target/release:${LD_LIBRARY_PATH}" OC_VENDOR_DRIVER=${OC_VENDOR_DRIVER:-1} \
        /tmp/gemm_wide_test /tmp/edge.ptx $sz oc_gemm_wide_edge | tail -2 | tr '\n' ' '
    echo
done
