#!/usr/bin/env bash
# Build the load/resolve/attribute/launch harness into build/launch_params.
#
# It dlopen()s libcuda at run time, so this build needs a C compiler and nothing from the CUDA toolkit: no nvcc,
# no headers, no -lcuda. That is deliberate (R1) - the harness must not depend on the thing it is measuring.
#
# Exit 2 means "no C compiler", which is a refusal, not a pass.
set -u
cd "$(dirname "$0")/.."

CC_BIN=${OC_CC:-}
if [ -z "$CC_BIN" ]; then
    for c in cc gcc clang; do command -v "$c" >/dev/null && { CC_BIN=$c; break; }; done
fi
[ -n "$CC_BIN" ] || { echo "SKIP: no C compiler (set OC_CC)"; exit 2; }

mkdir -p build
"$CC_BIN" -O1 -std=c11 -Wall -Wextra -o build/launch_params tests/helpers/launch_params.c -ldl || {
    echo "FAIL: could not build tests/helpers/launch_params.c"; exit 1; }
echo "built build/launch_params with $CC_BIN"
