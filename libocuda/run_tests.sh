#!/bin/sh
# Build libocuda and run its contract test.
set -e
cd "$(dirname "$0")/.."
bash libocuda/build.sh
gcc -O2 -o /tmp/libocuda_test tests/libocuda_test.c -ldl
/tmp/libocuda_test
