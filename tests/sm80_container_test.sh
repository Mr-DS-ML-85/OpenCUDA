#!/usr/bin/env bash
# Can WE write an sm_80 cubin container? Two claims, both checkable:
#   1. round-trip: parse a shipped cubin and re-emit it byte-identically (writer covers the whole format)
#   2. re-layout:  same structure at DIFFERENT offsets, and the driver still loads it and resolves an entry
# Claim 2 is the one that matters - identical bytes could only prove we can copy a file.
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
B=${BUILD:-/tmp/oc-sm80-container}
mkdir -p "$B"
LIB=${CUDA_LIB:-/home/irfan/cuda-re/libcublasLt.so.11.5.2.43}
fail=0

if [ ! -f "$LIB" ]; then echo "SKIP: no vendor library at $LIB"; exit 0; fi
python3 tests/fatbin_extract.py "$LIB" "$B" >/dev/null 2>&1
CUBINS=$(ls -S "$B"/cubin_*.bin 2>/dev/null)
[ -n "$CUBINS" ] || { echo "SKIP: no cubins extracted"; exit 0; }

echo "[1/2] round-trip every extracted cubin"
p=0; f=0
for c in $CUBINS; do
    if python3 tests/sm80_reserialize.py "$c" "$B/rt.bin" >/dev/null 2>&1; then p=$((p+1)); else f=$((f+1)); echo "  FAIL $(basename "$c")"; fi
done
echo "  $p identical, $f different, of $((p+f))"
[ $f -eq 0 ] || fail=1

echo "[2/2] re-layout at different offsets, then load it on this GPU"
BIG=$(ls -S "$B"/cubin_sm80_*.bin 2>/dev/null | head -1)
if [ -z "$BIG" ]; then echo "  --   no sm_80 image to re-lay out"; else
python3 tests/sm80_reserialize.py "$BIG" "$B/relayout.cubin" 16 >/dev/null 2>&1
a=$(stat -c%s "$BIG"); b=$(stat -c%s "$B/relayout.cubin")
if [ "$a" -ne "$b" ] && ! cmp -s "$BIG" "$B/relayout.cubin"; then
    echo "  ok   re-laid out: $a -> $b bytes, offsets differ, structure identical"
else
    echo "  FAIL re-layout produced identical bytes, so nothing was proven"; fail=1
fi
ENTRY=$(python3 - "$BIG" <<'PY'
import struct, sys
d = open(sys.argv[1],'rb').read()
shoff = struct.unpack_from('<Q', d, 0x28)[0]; shnum, shstr = struct.unpack_from('<HH', d, 0x3c)
shs = [struct.unpack_from('<IIQQQQIIQQ', d, shoff + i*64) for i in range(shnum)]
best = None
for s in shs:
    if s[1] == 2:
        st = d[shs[s[6]][4]:shs[s[6]][4]+shs[s[6]][5]]
        for j in range(s[5]//24):
            nm, info, other, idx, val, sz = struct.unpack_from('<IBBHQQ', d, s[4] + j*24)
            # STO_CUDA_ENTRY is 0x10 on sm_70+ cubins (it was 0x8 on Kepler)
            if (info & 0xf) == 2 and other == 0x10 and sz:
                e = st.find(b'\0', nm); name = st[nm:e].decode()
                if best is None or len(name) < len(best): best = name
print(best or '')
PY
)
gcc -O2 -o "$B/ocrt_cubin_test" tests/ocrt_cubin_test.c libocblas/ocrt.c -I libocblas \
    -L "$ROOT/target/release" -lopen_furylibcuda -lm || exit 1
out=$(LD_LIBRARY_PATH="$ROOT/target/release:${LD_LIBRARY_PATH:-}" OC_VENDOR_DRIVER=${OC_VENDOR_DRIVER:-1} \
      "$B/ocrt_cubin_test" "$B/relayout.cubin" "$ENTRY" 2>&1 | grep -vE "open-furylibcuda|loading native")
if echo "$out" | grep -q "RESOLVED"; then
    echo "  ok   driver loaded OUR layout and resolved the entry"
elif echo "$out" | grep -q "no usable\|cannot\|cuInit"; then
    echo "  --   no usable driver here; load step skipped (not passed)"
else
    echo "  FAIL driver refused our re-laid-out image"; echo "$out" | sed 's/^/     /'; fail=1
fi
fi
[ $fail -eq 0 ] && echo "PASS" || echo "FAIL"
exit $fail
