#!/usr/bin/env bash
# Gate B3: every nvrtc option either CHANGES what is compiled, or is REFUSED BY NAME.
#
# The bug this closes: nvrtcCompileProgram used to log "options accepted: --gpu-architecture=sm_35" and then emit
# PTX for sm_80. That is a silent ignore with a receipt - the worst kind, because the log actively asserts the
# opposite of what happened. Now -arch sets `.target`, -D is substituted into the source before parsing, and
# everything this backend cannot honour (-I, --fmad, --std, -G, unknown flags) returns NVRTC_ERROR_INVALID_OPTION
# with a log line naming the option.
set -u
cd "$(dirname "$0")/.."
cargo build -q --release -p onvrtc 2>/dev/null || { echo "FAIL: libonvrtc did not build"; exit 3; }
OUT=${OC_ONVRTC_OUT:-/tmp/oc-onvrtc}
mkdir -p "$OUT"
cp target/release/libonvrtc.so "$OUT/" 2>/dev/null || { echo "FAIL: no libonvrtc.so"; exit 3; }
gcc -O2 -o "$OUT/onvrtc_options_test" tests/onvrtc_options_test.c -ldl || { echo "FAIL: the gate did not build"; exit 3; }
# LD_LIBRARY_PATH, because dlopen("libonvrtc.so") searches the loader path and NOT the current directory - the
# first version of this gate failed to find a library sitting in front of it.
cd "$OUT" || exit 3
LD_LIBRARY_PATH="$OUT" ./onvrtc_options_test
