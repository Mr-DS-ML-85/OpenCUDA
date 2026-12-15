#!/bin/sh
# oc_gemm_wide2: the vendor's 128x64 tile. Exactness first, then timing at a size where the
# measurement is stable (50 iterations x several runs - a single short run is pure noise here).
set -e
cd "$(dirname "$0")/.."
bash libocuda/build.sh >/dev/null
python3 tests/gen_gemm_wide2_otx.py > /tmp/wide2.otx
./target/release/ocgen compile /tmp/wide2.otx -o /tmp/wide2.ptx >/dev/null
gcc -O2 -o /tmp/gemm_wide_test tests/gemm_wide_test.c -ldl -lm
for sz in "128 64 32" "256 128 128" "1024 1024 1024"; do
    LD_LIBRARY_PATH="$PWD/target/release:${LD_LIBRARY_PATH}" OC_VENDOR_DRIVER=${OC_VENDOR_DRIVER:-1} \
        /tmp/gemm_wide_test /tmp/wide2.ptx $sz oc_gemm_wide2 128x64 | tail -2 | tr '\n' ' '
    echo
done
