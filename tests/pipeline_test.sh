#!/bin/sh
# The whole chain in one command:
#   CUDA C -> our nvrtc -> PTX -> our runtime -> load -> launch -> verified
#
# Prints the backend it used. If it says "nvidia-libcuda", the COMPILER is ours and the EXECUTOR is the
# vendor kernel driver - that distinction is the honest boundary (OPEN-CUDA-COMPLETE.md step 4).
set -e
cd "$(dirname "$0")/.."
bash tests/build_onvrtc.sh >/dev/null
cargo build --release -q -p open-furylibcuda
gcc -O2 -Ilibocblas -o /tmp/pipeline_test tests/pipeline_test.c libocblas/ocrt.c \
    -Ltarget/release -lopen_furylibcuda -Wl,-rpath,"$PWD/target/release" -ldl -lm
LD_LIBRARY_PATH=/tmp/onvrtc:$LD_LIBRARY_PATH OC_VENDOR_DRIVER=${OC_VENDOR_DRIVER:-1} /tmp/pipeline_test
