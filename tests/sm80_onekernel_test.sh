#!/usr/bin/env bash
# Gate: our tooling can assemble a single-kernel cubin that LOADS, RESOLVES, LAUNCHES and SYNCS 0 on the 4060,
# with OUR instruction word inside it.
#
# tests/sm80_extract_kernel.py cuts one kernel's sections out of a vendor image and re-emits a complete cubin:
# its own header, section table, symbol table, module .nv.info (filtered and rebased), and the kernel quad. That
# is a container WE construct, and the driver accepts it. Writing our EXIT word into its entry slot keeps
# sync at 0, so the instruction executes to completion in a module we assembled.
#
# What this does NOT yet prove, and the reason the hand-built quad is checked separately below: our own
# hand-written section layout still answers 715 for the same instruction. The difference is now bounded to the
# layout - section set and order - not to the instruction, the metadata pointers, or the loader.
#
# Exit 3 (never 0) without a GPU or the vendor cubin.
set -u
cd "$(dirname "$0")/.."

LOADER=${OC_LAUNCH_PARAMS:-build/launch_params}
# R16: no vendor artefacts. See the refusal below.
CUBIN=${OC_CUBIN:-${OC_CUBIN_CACHE:-.cache/vendor-cubins}/cubin_sm80_97_539624B.bin}   # local RE input, gitignored
EXIT_HEX="4d790000 00000000 00008003 00ea0f00"

[ -x "$LOADER" ] || { echo "SKIP: no harness at $LOADER - build it with: bash tests/build_launch_params.sh"; exit 3; }
[ -f "$CUBIN" ] || { echo "SKIP: no cubin at $CUBIN" >&2
    echo "  RE input, not a build dependency: it lives in .cache/, gitignored and never committed." >&2
    echo "  Supply one with: bash tests/fetch_vendor_cubins.sh   (or OC_CUBIN=<path>)" >&2
    echo "  Nothing here fails without it: the measurement is recorded in spec/re/." >&2
    exit 3; }
command -v nvidia-smi >/dev/null && nvidia-smi -L 2>/dev/null | grep -q . || { echo "SKIP: no GPU visible"; exit 3; }

# a kernel that synchronises cleanly in its own cubin is the one to cut out
GOOD=""
python3 - "$CUBIN" > /tmp/oc_one_names.txt <<'PY'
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
    [ "$r" = 0 ] && { GOOD="$K"; break; }
done < /tmp/oc_one_names.txt
[ -n "$GOOD" ] || { echo "SKIP: no kernel in $CUBIN synchronises cleanly"; exit 3; }

fail=0
python3 tests/sm80_extract_kernel.py "$CUBIN" /tmp/oc_one.cubin "$GOOD" >/dev/null || fail=1
out=$("$LOADER" /tmp/oc_one.cubin "$GOOD" 32 0 2>&1)
# the loader prints "<label> <code> <NAME>": the code is field 2 for launch/synchronize and field 3 for
# "module load"/"get function", which have a two-word label. Reading $NF yields the NAME and silently passes
# nothing, which is how this gate first reported FAIL on a working image.
# a two-word label pushes the code to field 3, a one-word label leaves it in field 2
code() { echo "$out" | awk -v k="$1" -v f="$([ "${1#* }" != "$1" ] && echo 3 || echo 2)" \
    'index($0,k)==1{print $f; exit}'; }
for key in "module load" "get function" "launch" "synchronize"; do
    got=$(code "$key")
    [ "$got" = 0 ] && echo "  PASS  single-kernel container we assembled: $key = $got" \
                  || { echo "  FAIL  $key = ${got:-?}, expected 0"; fail=1; }
done

python3 tests/sm80_patch_text_bytes.py /tmp/oc_one.cubin /tmp/oc_one_exit.cubin ".text.$GOOD" "$EXIT_HEX" >/dev/null || fail=1
s=$("$LOADER" /tmp/oc_one_exit.cubin "$GOOD" 32 0 2>&1 | awk '/^synchronize/{print $2}')
[ "$s" = 0 ] && echo "  PASS  our EXIT word inside that container: sync 0" \
             || { echo "  FAIL  our EXIT word inside that container: sync ${s:-?}"; fail=1; }

# our own hand-written layout, which used to answer 715 for the same instruction
python3 tests/sm80_minkernel.py /tmp/oc_own.cubin --shared --reloc "${OC_RELOC_BLOB:-tests/fixtures/rel16_zero.bin}" >/dev/null 2>&1
own=$("$LOADER" /tmp/oc_own.cubin oc_min_sm80 128 0 2>&1 | awk '/^synchronize/{print $2}')
[ "$own" = 0 ] && echo "  PASS  our own hand-written layout: sync 0 as well" \
              || { echo "  FAIL  our own hand-written layout: sync ${own:-?}"; fail=1; }

[ "$fail" = 0 ] && { echo "PASS: we can assemble a launchable single-kernel module and run our instruction in it"; exit 0; }
echo "FAIL"; exit 1
