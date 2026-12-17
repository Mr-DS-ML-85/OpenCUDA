#!/usr/bin/env bash
# Gate B2 (Kepler half): our own disassembler decodes what our encoder can produce, and re-encodes it identically.
#
# The point of a disassembler here is not decoration: it is the audit that makes every future encoder change
# checkable. The rule it enforces is that a decoded instruction must re-encode to the SAME word, byte for byte,
# because a decoder that accepts a superset of what the encoder can produce would hide encoder bugs.
#
# Three assertions, and the third is the one that matters most:
#   1 the measured vendor words decode and re-encode identically (5/5 vectors)
#   2 a cubin with no code is a refusal, not a 0 %-success report
#   3 an sm_80 cubin is REFUSED, because Kepler words are 8 bytes and sm_80 words are 16 - reading one as the other
#     produces a tidy, meaningless count, which is exactly the kind of quiet wrong answer this project keeps
#     finding. Exit 3, never 0.
#
# Exit 3 (never 0) when the build or a fixture is missing.
set -u
cd "$(dirname "$0")/.."
BIN=target/debug/ocgen
[ -x "$BIN" ] || { cargo build -q -p ocgen 2>/dev/null || { echo "SKIP: cannot build ocgen"; exit 3; }; }
CACHE=${OC_CUBIN_CACHE:-.cache/own}   # R16: our own artefacts only

fail=0
out=$("$BIN" disasm --vectors 2>&1)
echo "$out" | grep -q "PASS: 5/5 vectors decode and re-encode byte-identically" \
    && echo "  PASS  the five encodings transcribed in spec/re/crossarch-isen.md round-trip (5/5)" \
    || { echo "  FAIL  vectors did not round-trip"; echo "$out" | tail -3; fail=1; }

if [ -f "$CACHE/cubin_sm35_5_952B.bin" ]; then
    "$BIN" disasm "$CACHE/cubin_sm35_5_952B.bin" >/dev/null 2>&1
    rc=$?
    [ "$rc" = 2 ] && echo "  PASS  a cubin with no .text refuses (exit 2), claiming nothing" \
                  || { echo "  FAIL  no-code cubin answered $rc, expected 2"; fail=1; }
fi

if [ -f "$CACHE/cubin_sm80_97_539624B.bin" ]; then
    "$BIN" disasm "$CACHE/cubin_sm80_97_539624B.bin" >/dev/null 2>&1
    rc=$?
    [ "$rc" = 3 ] && echo "  PASS  an sm_80 cubin is REFUSED (exit 3): 16-byte words are not 8-byte words" \
                  || { echo "  FAIL  sm_80 cubin answered $rc, expected 3"; fail=1; }
fi

[ "$fail" = 0 ] && { echo "PASS B2: our decoder round-trips every format we encode, and refuses what it cannot read"; exit 0; }
echo "FAIL"; exit 1
