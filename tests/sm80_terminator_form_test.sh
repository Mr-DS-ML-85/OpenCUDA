#!/usr/bin/env bash
# Gate: the terminator's exact form, and the correction that produced it.
#
# The probe is [candidate word] [0xFF..FF]: if the kernel ends before the bad word, synchronize returns 0; if
# execution reaches it, 715. That makes "does this word end the kernel" a measurement.
#
# The correction: this project described the terminator as "0x794d" and, separately, as an opcode-0x09
# instruction. Both were sloppy. Measured, it is
#
#     word0 = 0x0000794d   word1 = 0   word2 = 0x03800000   control = 0x000fea00
#
# and every part matters:
#   * word0 = 0x0000794d means opcode (bits 8-15) 0x79 and a destination byte of 0x4d. Writing "0x094d" was
#     writing the two bytes 4d 79 as if they were a word value, which reads back as opcode 0x79 - the label was
#     wrong, the bytes were right.
#   * word2 = 0x03800000 is REQUIRED. With word2 = 0 the same word does not terminate.
#   * the control word may be 0x000fea00 or 0x000fc000; both terminate.
#
# Exit 3 (never 0) without a GPU or the cubin.
set -u
cd "$(dirname "$0")/.."
LOADER=${OC_LAUNCH_PARAMS:-build/launch_params}
RELOC=${OC_RELOC_BLOB:-tests/fixtures/rel16_zero.bin}
[ -x "$LOADER" ] || { echo "SKIP: no harness at $LOADER - bash tests/build_launch_params.sh"; exit 3; }
[ -f "$RELOC" ] || { echo "SKIP: no relocation blob at $RELOC"; exit 3; }
command -v nvidia-smi >/dev/null && nvidia-smi -L 2>/dev/null | grep -q . || { echo "SKIP: no GPU visible"; exit 3; }

# field 2 is the result code for a one-word label like "synchronize    0 SUCCESS". The first version passed the
# label to awk's own $2, which is empty, so every probe read an empty code and the gate failed on all five rows.
code() { echo "$1" | awk -v k="$2" 'index($0,k)==1{print $2; exit}'; }
probe() {  # probe <label> <hex word> <expected sync>
    python3 tests/sm80_minkernel.py /tmp/oc_term.cubin --shared --reloc "$RELOC" \
        --word "$2" --word ffffffffffffffffffffffffffffffff >/dev/null 2>&1 || {
        echo "  FAIL  build failed for $1"; fail=1; return; }
    out=$("$LOADER" /tmp/oc_term.cubin oc_min_sm80 2>&1)
    got=$(code "$out" "synchronize")
    [ "$got" = "$3" ] && echo "  PASS  $1 -> synchronize $got" \
                      || { echo "  FAIL  $1 -> synchronize '${got:-?}', expected $3"; fail=1; }
}
fail=0
probe "the measured terminator form"           4d790000000000000000800300ea0f00 0
probe "same word, word2 = 0 (does NOT end it)" 4d790000000000000000000000ea0f00 715
probe "padding 0x00007918 does NOT end it"     "18790000000000000000000000c00f00" 715
probe "branch form 0x00007919 does NOT end it" 19790000000000000026000000240e00 715
probe "control word 0x000fc000 also ends it"   4d790000000000000000800300c00f00 0
[ "$fail" = 0 ] && { echo "PASS: the terminator's exact form is pinned, and the near-misses are refuted"; exit 0; }
echo "FAIL"; exit 1
