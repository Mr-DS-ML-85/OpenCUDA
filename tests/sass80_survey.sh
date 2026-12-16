#!/usr/bin/env bash
# Reproducible sm_80 format survey: stride, control-field delineation, EXIT encoding.
# Needs an extracted cubin; produces one with tests/fatbin_extract.py if the vendor library is present.
set -uo pipefail
cd "$(dirname "$0")/.."
B=${BUILD:-/tmp/oc-sass80}
mkdir -p "$B"
CUBIN=${1:-}
if [ -z "$CUBIN" ]; then
    LIB=${CUDA_LIB:-/home/irfan/cuda-re/libcublasLt.so.11.5.2.43}
    [ -f "$LIB" ] || { echo "SKIP: no vendor library to extract from"; exit 0; }
    python3 tests/fatbin_extract.py "$LIB" "$B" >/dev/null 2>&1
    CUBIN=$(ls -S "$B"/cubin_sm80_*.bin 2>/dev/null | head -1)
fi
[ -n "$CUBIN" ] && [ -f "$CUBIN" ] || { echo "SKIP: no sm_80 cubin available"; exit 0; }
python3 tests/sass80_survey.py "$CUBIN" | tee "$B/survey.txt"
# The three findings are asserted, so a future vendor change makes this fail loudly instead of quietly.
grep -q "stride is 16 bytes" "$B/survey.txt" || { echo "FAIL: instruction stride is no longer 16"; exit 1; }
grep -q "distinct final instructions across .*: 1" "$B/survey.txt" || { echo "FAIL: kernels no longer end in one distinct instruction"; exit 1; }
grep -q "varies independently of the operation" "$B/survey.txt" || { echo "FAIL: control word is no longer independent of the operation"; exit 1; }
echo "PASS: 128-bit stride, independent control word, single EXIT encoding"
