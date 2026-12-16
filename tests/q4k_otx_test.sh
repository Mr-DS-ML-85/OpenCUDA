#!/bin/sh
# The Q4_K x q8_1 matvec built from our own ISA (.otx), measured against the CUDA/nvcc twin.
#
# It loads, launches and matches the reference EXACTLY on 4096 rows. The magnitude check comes first on
# purpose: "the two paths agree" is worthless if both are producing garbage, and this harness prints the
# exact kernel's value alongside so that can never happen silently again.
set -e
cd "$(dirname "$0")/.."
cargo build --release -p ocgen >/dev/null 2>&1
python3 tests/gen_q4k_otx.py > /tmp/q4k_otx.otx
./target/release/ocgen compile /tmp/q4k_otx.otx -o /tmp/q4k_otx.ptx
OC_CXXBIN=${OC_CXXBIN:-} OC_ARCH=sm_89 bash tests/build_q4k.sh >/dev/null 2>&1
gcc -O2 -o /tmp/oc-q4k-build/q4k_otx_test tests/q4k_otx_test.c libocblas/ocrt.c libocblas/ocq4k_host.c \
    -I libocblas -I /tmp/oc-q4k-build -L target/release -lopen_furylibcuda -ldl -lm
LD_LIBRARY_PATH="$PWD/target/release:${LD_LIBRARY_PATH}" OC_VENDOR_DRIVER=${OC_VENDOR_DRIVER:-1} OC_Q4K_FORCE_CUDA=1 \
    /tmp/oc-q4k-build/q4k_otx_test /tmp/q4k_otx.ptx
