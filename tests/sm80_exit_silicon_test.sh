#!/usr/bin/env bash
# Gate: which 16-byte word actually TERMINATES a kernel, decided by observation rather than by frequency.
#
# The probe is a kernel that faults. Half the kernels in a cubin dereference the parameters the harness passes
# zeroed, so they answer 700 ILLEGAL_ADDRESS. Put a real terminator at instruction 0 and the fault disappears
# (sync 0) because the kernel ends before touching anything. Put a non-terminator there and the fault stays.
#
# That probe overturns the claim this project had been carrying:
#   0x00007918 00000000 00000000 000fc000   <- the most common FINAL word in a kernel, and 63 kernels end in it
#                                              ... but it does NOT terminate. It is padding.
#   0x0000794d 00000000 00008003 000fea00   <- terminates: six of six faulting kernels go to sync 0
#
# Frequency chose the wrong word. A word being last in a kernel is evidence of where it sits, not of what it does.
# Exit 3 (never 0) without a GPU or the cubin.
set -u
cd "$(dirname "$0")/.."

LOADER=${OC_LAUNCH_PARAMS:-build/launch_params}
# R16: no vendor artefacts. See the refusal below.
CUBIN=${OC_CUBIN:-${OC_CUBIN_CACHE:-.cache/vendor-cubins}/cubin_sm80_97_539624B.bin}   # local RE input, gitignored
REAL="4d790000 00000000 00008003 00ea0f00"
FAKE="18790000 00000000 00000000 00c00f00"

[ -x "$LOADER" ] || { echo "SKIP: no harness at $LOADER - build it with: bash tests/build_launch_params.sh"; exit 3; }
[ -f "$CUBIN" ] || { echo "SKIP: no cubin at $CUBIN" >&2
    echo "  RE input, not a build dependency: it lives in .cache/, gitignored and never committed." >&2
    echo "  Supply one with: bash tests/fetch_vendor_cubins.sh   (or OC_CUBIN=<path>)" >&2
    echo "  Nothing here fails without it: the measurement is recorded in spec/re/." >&2
    exit 3; }
command -v nvidia-smi >/dev/null && nvidia-smi -L 2>/dev/null | grep -q . || { echo "SKIP: no GPU visible"; exit 3; }

python3 - "$CUBIN" > /tmp/oc_exit_names.txt <<'PY'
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

# a kernel that FAULTS is the probe: terminating it early is observable
probe=""; base=""
while read -r K; do
    r=$("$LOADER" "$CUBIN" "$K" 32 0 2>&1 | awk '/^synchronize/{print $2}')
    if [ "$r" = 700 ]; then probe="$K"; base=$r; break; fi
done < /tmp/oc_exit_names.txt
[ -n "$probe" ] || { echo "SKIP: no kernel in $CUBIN faults on zeroed parameters, so nothing to terminate"; exit 3; }
echo "  probe kernel (faults on null params): ${probe:0:56}"
echo "  baseline synchronize: $base"

fail=0
check() {  # check <label> <hex> <expected>
    python3 tests/sm80_patch_text_bytes.py "$CUBIN" /tmp/oc_exit_t.cubin ".text.$probe" "$2" >/dev/null || fail=1
    got=$("$LOADER" /tmp/oc_exit_t.cubin "$probe" 32 0 2>&1 | awk '/^synchronize/{print $2}')
    if [ "$got" = "$3" ]; then echo "  PASS  $1 -> synchronize $got"
    else echo "  FAIL  $1 -> synchronize '${got:-?}', expected $3"; fail=1; fi
}
check "0x794d first (real terminator)"            "$REAL" 0
check "0x7918 first (padding, NOT a terminator)"  "$FAKE" 700

[ "$fail" = 0 ] && { echo "PASS: 0x794d terminates a kernel and 0x7918 does not - measured, not assumed"; exit 0; }
echo "FAIL"; exit 1
