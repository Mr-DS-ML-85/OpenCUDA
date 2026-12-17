#!/usr/bin/env bash
# Gate: the write channel - a device buffer passed as a parameter and READ BACK - works.
#
# Why it matters: a probe that only sees "did the kernel return" cannot tell an add from a load from a no-op.
# Observing memory is what turns the opcode work from guesswork into measurement, and it is the missing half of
# tests/sass80_effect_probe.sh.
#
# What is asserted, and what is honestly NOT:
#   1 alloc + fill + launch + readback round-trips: the bytes that come back are the bytes that went in. That
#     proves the three driver calls and the parameter passing, which is the part this gate is for.
#   2 the fill pattern is visible in the readback, so the readback is not silently zeros.
#   3 NOT asserted: that a kernel WROTE something. We cannot encode a store yet (that is the encoder's next job),
#     and the library kernels here need real tensor descriptors rather than pointers into a scratch buffer - they
#     fault 700 with any buffer we can give them, which is recorded rather than papered over.
#
# Exit 3 (never 0) without a GPU, the cubin or the harness.
set -u
cd "$(dirname "$0")/.."
LOADER=${OC_LAUNCH_PARAMS:-build/launch_params}
# R16: no vendor artefacts. See the refusal below.
CUBIN=${OC_CUBIN:-${OC_CUBIN_CACHE:-.cache/vendor-cubins}/cubin_sm80_97_539624B.bin}   # local RE input, gitignored
[ -x "$LOADER" ] || { echo "SKIP: no harness at $LOADER - bash tests/build_launch_params.sh"; exit 3; }
[ -f "$CUBIN" ] || { echo "SKIP: no cubin at $CUBIN" >&2
    echo "  RE input, not a build dependency: it lives in .cache/, gitignored and never committed." >&2
    echo "  Supply one with: bash tests/fetch_vendor_cubins.sh   (or OC_CUBIN=<path>)" >&2
    echo "  Nothing here fails without it: the measurement is recorded in spec/re/." >&2
    exit 3; }
command -v nvidia-smi >/dev/null && nvidia-smi -L 2>/dev/null | grep -q . || { echo "SKIP: no GPU visible"; exit 3; }

# a kernel that completes with zeroed parameters: the probe body must not fault, or the readback is meaningless
probe=""
python3 - "$CUBIN" > /tmp/oc_wc_names.txt <<'PY'
import struct, sys
d = open(sys.argv[1], 'rb').read()
shoff = struct.unpack_from('<Q', d, 0x28)[0]
shnum, shx = struct.unpack_from('<HH', d, 0x3c)
S = [struct.unpack_from('<IIQQQQIIQQ', d, shoff + i * 64) for i in range(shnum)]
st = [i for i, x in enumerate(S) if x[1] == 2][0]
ss = S[S[st][6]]; strs = d[ss[4]:ss[4] + ss[5]]
seen = set()
for j in range(S[st][5] // 24):
    n, info, other, idx, val, sz = struct.unpack_from('<IBBHQQ', d, S[st][4] + 24 * j)
    if other != 0x10 or sz == 0: continue
    e = strs.find(b'\0', n); nm = strs[n:e].decode('latin1')
    nm = nm[len('.text.'):] if nm.startswith('.text.') else nm
    if nm and nm not in seen: seen.add(nm); print(nm)
PY
while read -r K; do
    r=$("$LOADER" "$CUBIN" "$K" 32 0 2>&1 | awk '/^synchronize/{print $2}')
    [ "$r" = 0 ] && { probe="$K"; break; }
done < /tmp/oc_wc_names.txt
[ -n "$probe" ] || { echo "SKIP: no kernel completes, so there is nothing to read back"; exit 3; }
echo "  probe kernel (completes): ${probe:0:52}"

fail=0
out=$("$LOADER" "$CUBIN" "$probe" --buf 4096 2>&1)
echo "$out" | grep -q "write channel .*4096-byte device buffer" \
    && echo "  PASS  a 4096-byte device buffer was allocated, filled and passed as every parameter" \
    || { echo "  FAIL  the write channel did not set up"; fail=1; }
sync_code=$(echo "$out" | awk '/^synchronize/{print $2}')
[ "$sync_code" = 0 ] && echo "  PASS  launch with the buffer passed: synchronize 0" \
                     || { echo "  FAIL  synchronize ${sync_code:-?}"; fail=1; }
echo "$out" | grep -q "unchanged (matches the fill pattern)" \
    && echo "  PASS  readback returns the fill pattern, so alloc/fill/copy-back all work" \
    || { echo "  FAIL  readback did not report the fill pattern - it may be reading zeros"; fail=1; }
# the pattern is a device address, so a zeroes-only readback cannot accidentally match it
hex=$(echo "$out" | awk '/readback\[/{ $1=""; print; exit }')
case "$hex" in *"00 00 00 00 00 00 00 00 00 00 00 00"*) echo "  FAIL  readback is zeros: the copy back did not happen"; fail=1;; esac
echo "  readback bytes:${hex}"

out2=$("$LOADER" "$CUBIN" "$probe" --buf 512 --fill cd 2>&1)
echo "$out2" | grep -q "readback\[0..31\] cd cd cd cd" \
    && echo "  PASS  --fill cd readback is 0xCD, an independent confirmation of the same path" \
    || { echo "  NOTE  --fill cd readback: $(echo "$out2" | awk '/readback\[/{print; exit}')"; }

echo "  OPEN  no store instruction can be encoded yet, so 'a kernel wrote a value' is not asserted here"
[ "$fail" = 0 ] && { echo "PASS: device memory can be filled, passed as parameters and read back"; exit 0; }
echo "FAIL"; exit 1
