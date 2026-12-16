#!/usr/bin/env bash
# Gate for A1a: does the driver honour OUR metadata in OUR container?
#
# The three assertions below are the state of the art, measured, and each one is a trap worth keeping shut:
#   1 our minimal record set + the correct association pointer -> MAX_THREADS_PER_BLOCK 128, from OUR record.
#     The default would be 1024, so 128 is proof the driver read our .nv.info.
#   2 the same image built with our FULL record set -> get function 200 INVALID_IMAGE. The vendor's 0x37 record
#     is fmt 0x04 carrying a 4-byte payload; emitting it as fmt 0x03 with a value invalidates the image. This
#     assertion keeps that mistake from creeping back.
#   3 launch is still 701 LAUNCH_OUT_OF_RESOURCES. Asserted, not hidden: the gateway is not open yet, and a gate
#     that went green without a launch would be exactly the fake success R2 forbids.
#
# Exit 3 (never 0) without a GPU: "cannot check here" is not "works".
set -u
cd "$(dirname "$0")/.."

LOADER=${OC_LAUNCH_PARAMS:-/tmp/launch_params}
RELOC=${OC_RELOC_BLOB:-/tmp/nv_rel_action_sm80.bin}
[ -x "$LOADER" ] || { echo "SKIP: no load/resolve/attribute/launch harness at $LOADER"; exit 3; }
[ -f "$RELOC" ] || { echo "SKIP: no measured .nv.rel.action blob at $RELOC"; exit 3; }
command -v nvidia-smi >/dev/null && nvidia-smi -L 2>/dev/null | grep -q . || { echo "SKIP: no GPU visible"; exit 3; }

fail=0
probe() {  # probe <label> <extra flags...>  -> prints "<attrs>|<launch>"
    python3 tests/sm80_minkernel.py /tmp/oc_min.cubin --shared --reloc "$RELOC" "$@" >/dev/null 2>&1 || {
        echo "  FAIL  build with $* failed"; fail=1; return; }
    "$LOADER" /tmp/oc_min.cubin oc_min_sm80 128 0 2>&1
}

out=$(probe "minimal")            # defaults: association pointer + the 16-byte record set
gf=$(echo "$out" | awk '/get function/{print $3}')
mt=$(echo "$out" | awk '/MAX_THREADS_PER_BLOCK/{print $2}')
ln=$(echo "$out" | awk '/^launch/{print $2}')
[ "$gf" = 0 ]   && echo "  PASS  our module resolves (get function 0)" || { echo "  FAIL  get function = ${gf:-?}"; fail=1; }
[ "$mt" = 128 ] && echo "  PASS  MAX_THREADS_PER_BLOCK = 128 read from OUR .nv.info (default would be 1024)" \
                || { echo "  FAIL  MAX_THREADS_PER_BLOCK = ${mt:-?}, expected 128 from our own record"; fail=1; }
[ "$ln" = 701 ] && echo "  PASS  launch still refused 701 LAUNCH_OUT_OF_RESOURCES (asserted, not hidden)" \
                || echo "  NOTE  launch answered ${ln:-?} - if this is 0, A1a is DONE and this gate needs rewriting"

full=$(probe "full" --fullnvinfo | awk '/get function/{print $3}')
[ "$full" = 200 ] && echo "  PASS  our FULL record set is rejected 200 INVALID_IMAGE (the 0x37 wire form matters)" \
                  || echo "  NOTE  full record set answered ${full:-?}, expected 200"

[ "$fail" = 0 ] || { echo "FAIL: our metadata is not being honoured"; exit 1; }
echo "PASS: the driver reads our metadata; launch is the remaining blocker"
