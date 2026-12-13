#!/bin/sh
# Build otxas. C only; links our runtime and nothing from NVIDIA.
set -e
cd "$(dirname "$0")/.."
RT=target/release
[ -f "$RT/libopen_furylibcuda.so" ] || cargo build --release -p open-furylibcuda
gcc -O2 -Wall -Wextra -Ilibocblas -o otxas/otxas otxas/otxas.c libocblas/ocrt.c \
    -L"$RT" -lopen_furylibcuda -Wl,-rpath,"$PWD/$RT" -lm
echo "built otxas/otxas"
