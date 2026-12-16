#!/usr/bin/env bash
# Gate: our own instruction word EXECUTES TO COMPLETION on the RTX 4060.
#
# Every earlier "our EXIT faults" reading was a misdiagnosis. The method that settled it is worth keeping:
#
#   1 take a vendor cubin and find which of its kernels synchronise cleanly at all (a SYNCHRONOUS baseline);
#      here 16 of 27 do, and the 11 that fault do so because the launcher passes zeroed parameters, so their
#      first global read is through a NULL pointer. That is the kernels' behaviour, not ours.
#   2 take one that syncs 0 and write OUR instruction word as its first instruction: sync 0 -> our encoding is
#      correct and it runs to completion.
#   3 write garbage in the same slot: 715 ILLEGAL_INSTRUCTION -> proof the slot we patched is the code that
#      actually executes, so step 2 was not a silent no-op.
#
# Step 3 is what makes step 2 mean anything (R3). Exit 3 without a GPU or without the vendor cubin: "cannot
# check here" must never print PASS.
set -u
cd "$(dirname "$0")/.."

LOADER=${OC_LAUNCH_PARAMS:-/tmp/launch_params}
CUBIN=${OC_EXIT_TEST_CUBIN:-/tmp/cubins_local/cubin_sm80_97_539624B.bin}
EXIT_HEX="18790000 00000000 00000000 00c00f00"

[ -x "$LOADER" ] || { echo "SKIP: no load/resolve/attribute/launch harness at $LOADER"; exit 3; }
[ -f "$CUBIN" ] || { echo "SKIP: no vendor cubin at $CUBIN"; exit 3; }
command -v nvidia-smi >/dev/null && nvidia-smi -L 2>/dev/null | grep -q . || { echo "SKIP: no GPU visible"; exit 3; }

# kernel names come from the SYMBOL string table (.symtab's sh_link), not from .shstrtab - using the section-name
# table yields mangled suffixes and every launch then fails to resolve.
python3 - "$CUBIN" > /tmp/oc_exit_names.txt <<'PY'
import struct, sys
d = open(sys.argv[1], 'rb').read()
shoff = struct.unpack_from('<Q', d, 0x28)[0]
shnum, shx = struct.unpack_from('<HH', d, 0x3c)
S = [struct.unpack_from('<IIQQQQIIQQ', d, shoff + i * 64) for i in range(shnum)]
st = [i for i, x in enumerate(S) if x[1] == 2][0]
ss = S[S[st][6]]
strs = d[ss[4]:ss[4] + ss[5]]
seen = set()
for j in range(S[st][5] // 24):
    n, info, other, idx, val, sz = struct.unpack_from('<IBBHQQ', d, S[st][4] + 24 * j)
    if other != 0x10 or sz == 0:
        continue
    e = strs.find(b'\0', n)
    nm = strs[n:e].decode('latin1')
    nm = nm[len('.text.'):] if nm.startswith('.text.') else nm
    if nm and nm not in seen:
        seen.add(nm); print(nm)
PY

total=$(wc -l < /tmp/oc_exit_names.txt)
clean=0; good=""
while read -r K; do
    r=$("$LOADER" "$CUBIN" "$K" 32 0 2>&1 | awk '/^synchronize/{print $2}')
    if [ "$r" = 0 ]; then clean=$((clean+1)); [ -z "$good" ] && good="$K"; fi
done < /tmp/oc_exit_names.txt

echo "  baseline: $clean of $total vendor kernels synchronise cleanly with zeroed parameters"
[ "$clean" -ge 1 ] || { echo "FAIL: not one kernel runs, so this harness proves nothing"; exit 1; }
echo "  harness kernel: ${good:0:64}"

"$LOADER" "$CUBIN" "$good" 32 0 2>&1 | awk '/^synchronize/{print "  baseline sync: " $2}'

fail=0
python3 tests/sm80_patch_text_bytes.py "$CUBIN" /tmp/oc_exit_ours.cubin ".text.$good" "$EXIT_HEX" >/dev/null || fail=1
ours=$("$LOADER" /tmp/oc_exit_ours.cubin "$good" 32 0 2>&1 | awk '/^synchronize/{print $2}')
[ "$ours" = 0 ] && echo "  PASS  our EXIT word, first instruction: sync 0 (our encoding is correct)" \
                || { echo "  FAIL  our EXIT word: sync ${ours:-?}, expected 0"; fail=1; }

python3 tests/sm80_patch_text_bytes.py "$CUBIN" /tmp/oc_exit_ff.cubin ".text.$good" \
    "ffffffff ffffffff ffffffff ffffffff" >/dev/null || fail=1
ff=$("$LOADER" /tmp/oc_exit_ff.cubin "$good" 32 0 2>&1 | awk '/^synchronize/{print $2}')
[ "$ff" = 715 ] && echo "  PASS  garbage in the same slot: 715 ILLEGAL_INSTRUCTION (we patched the live code)" \
                || { echo "  FAIL  garbage in the same slot: ${ff:-?}, expected 715"; fail=1; }

[ "$fail" = 0 ] && { echo "PASS: our instruction executes to completion on hardware, proven against a control"; exit 0; }
echo "FAIL"; exit 1
