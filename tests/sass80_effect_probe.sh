#!/usr/bin/env bash
# Classify sm_80 instruction words by OBSERVED BEHAVIOUR, not by frequency.
#
# The probe body is a kernel that faults: half the kernels in a cubin dereference the parameters the harness
# passes zeroed, so they answer 700 ILLEGAL_ADDRESS. Write a candidate word as instruction 0 and the outcome
# tells you something about the word, because the fault can only happen if execution reaches the body:
#
#   0    -> control flow changed: the kernel terminated, or the candidate sent it past the faulting code
#   700  -> no change to control flow: execution ran into the body and faulted, so the word is not a terminator
#   715  -> the word is not a valid instruction in that slot
#   HANG -> execution stayed inside the kernel and never returned (a loop, a barrier wait, or a self-branch)
#
# What this does NOT do: it does not name an opcode's *arithmetic* effect. That needs an observation channel - a
# device buffer passed as a parameter and read back - which is why a word classified 700 here may still be an
# add, a load, or anything else that is not a control transfer. The table is a first cut, and it is honest about
# being one.
#
# Usage: sass80_effect_probe.sh [candidates-file]   lines: "<opcode-hex> <frequency> <32-hex-word>"
# Exit 3 without a GPU, the cubin or the harness.
set -u
cd "$(dirname "$0")/.."

LOADER=${OC_LAUNCH_PARAMS:-build/launch_params}
# R16: no vendor artefacts. See the refusal below.
CUBIN=${OC_CUBIN:-${OC_CUBIN_CACHE:-.cache/vendor-cubins}/cubin_sm80_117_1169256B.bin}   # local RE input, gitignored
LIST=${1:-}
[ -x "$LOADER" ] || { echo "SKIP: no harness at $LOADER - bash tests/build_launch_params.sh"; exit 3; }
[ -f "$CUBIN" ] || { echo "SKIP: no cubin at $CUBIN" >&2
    echo "  RE input, not a build dependency: it lives in .cache/, gitignored and never committed." >&2
    echo "  Supply one with: bash tests/fetch_vendor_cubins.sh   (or OC_CUBIN=<path>)" >&2
    echo "  Nothing here fails without it: the measurement is recorded in spec/re/." >&2
    exit 3; }
command -v nvidia-smi >/dev/null && nvidia-smi -L 2>/dev/null | grep -q . || { echo "SKIP: no GPU visible"; exit 3; }

if [ -z "$LIST" ]; then
    LIST=/tmp/oc_candidates.txt
    python3 tests/sass80_harvest_words.py "$CUBIN" > "$LIST" || exit 1
fi

# a kernel that faults on zeroed parameters is the probe body
probe=$(python3 - "$CUBIN" <<'PY'
import struct, sys
d = open(sys.argv[1], 'rb').read()
shoff = struct.unpack_from('<Q', d, 0x28)[0]
shnum, shx = struct.unpack_from('<HH', d, 0x3c)
S = [struct.unpack_from('<IIQQQQIIQQ', d, shoff + i * 64) for i in range(shnum)]
st = [i for i, x in enumerate(S) if x[1] == 2][0]
ss = S[S[st][6]]; strs = d[ss[4]:ss[4] + ss[5]]
for j in range(S[st][5] // 24):
    n, info, other, idx, val, sz = struct.unpack_from('<IBBHQQ', d, S[st][4] + 24 * j)
    if other != 0x10 or sz == 0: continue
    e = strs.find(b'\0', n); nm = strs[n:e].decode('latin1')
    print(nm[len('.text.'):] if nm.startswith('.text.') else nm); break
PY
)
sec=".text.${probe:0:24}"
base=$("$LOADER" "$CUBIN" "$probe" 32 0 2>&1 | awk '/^synchronize/{print $2}')
echo "probe kernel: ${probe:0:52}"
echo "baseline synchronize: ${base:-none}  (700 expected: the kernel dereferences a null parameter)"
[ "$base" = 700 ] || { echo "SKIP: the probe kernel does not fault (${base:-none}), so this method cannot classify"; exit 3; }

code() { echo "$1" | awk -v k="$2" -v f="$([ "${2#* }" != "$2" ] && echo 3 || echo 2)" 'index($0,k)==1{print $f; exit}'; }

printf "  %-8s %-8s %-10s %s\n" "opcode" "freq" "outcome" "word"
printf "  %-8s %-8s %-10s %s\n" "------" "----" "-------" "----"
while read -r op freq word; do
    case "$op" in \#*|"") continue;; esac
    echo "$word" > /tmp/oc_w.hex
    hex=$(python3 -c "import sys;w=open('/tmp/oc_w.hex').read().strip();print(' '.join(w[i:i+8] for i in range(0,32,8)))")
    python3 tests/sm80_patch_text_bytes.py "$CUBIN" /tmp/oc_probe.cubin "$sec" "$hex" >/dev/null 2>&1 || continue
    out=$(timeout 20 "$LOADER" /tmp/oc_probe.cubin "$probe" 32 0 2>&1)
    got=$(code "$out" "synchronize")
    case "${got:-hang}" in
        0)   verdict="CONTROL";;
        700) verdict="no-op-like";;
        715) verdict="invalid";;
        hang) verdict="HANG";;
        *)   verdict="code $got";;
    esac
    printf "  %-8s %-8s %-10s %s\n" "$op" "$freq" "$verdict" "$word"
done < "$LIST"
echo
echo "Note: CONTROL means the fault disappeared, so the word changed control flow. It does not by itself say"
echo "      whether it terminated or jumped; distinguishing those needs a write channel, which is the next step."
