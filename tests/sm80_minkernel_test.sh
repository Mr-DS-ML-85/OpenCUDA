#!/usr/bin/env bash
# Gate A1a: a module WE build from measurements only runs on the GPU.
#
# Our own ELF header, section table, symbol table, our own .nv.info records, our own instruction, our own layout
# choice. The chain that has to hold is module load -> get function -> attributes -> launch -> synchronize, all
# zero, with the attribute proving the driver read OUR metadata and not a default.
#
# Three assertions exist because each one was a real trap:
#   1 MAX_THREADS_PER_BLOCK is 128, from OUR record. The default is 1024, so this is the proof that the driver
#     associated our .nv.info with our .text at all.
#   2 the same image with our FULL record set is rejected 200 INVALID_IMAGE. The vendor's 0x37 record is
#     fmt 0x04 with a 4-byte payload; emitting it as fmt 0x03 invalidates the image.
#   3 the instruction is 0x794d. 0x7918 is the word a kernel usually ENDS with and it does not terminate
#     anything, so a module padded with it still runs off into the next instructions.
#
# Exit 3 (never 0) without a GPU: "cannot check here" is not "works".
set -u
cd "$(dirname "$0")/.."

LOADER=${OC_LAUNCH_PARAMS:-build/launch_params}
RELOC=${OC_RELOC_BLOB:-tests/fixtures/rel16_zero.bin}
[ -x "$LOADER" ] || { echo "SKIP: no harness at $LOADER - build it with: bash tests/build_launch_params.sh"; exit 3; }
[ -f "$RELOC" ] || { echo "SKIP: no relocation blob at $RELOC (tests/fixtures/rel16_zero.bin is committed)"; exit 3; }
command -v nvidia-smi >/dev/null && nvidia-smi -L 2>/dev/null | grep -q . || { echo "SKIP: no GPU visible"; exit 3; }

fail=0
build() { python3 tests/sm80_minkernel.py /tmp/oc_min.cubin --shared --reloc "$RELOC" "$@" >/dev/null 2>&1; }
code() { echo "$1" | awk -v k="$2" -v f="$([ "${2#* }" != "$2" ] && echo 3 || echo 2)" 'index($0,k)==1{print $f; exit}'; }

build
out=$("$LOADER" /tmp/oc_min.cubin oc_min_sm80 128 0 2>&1)
for key in "module load" "get function" "launch" "synchronize"; do
    got=$(code "$out" "$key")
    [ "$got" = 0 ] && echo "  PASS  $key = 0" || { echo "  FAIL  $key = ${got:-?}"; fail=1; }
done
mt=$(echo "$out" | awk '/MAX_THREADS_PER_BLOCK/{print $2}')
[ "$mt" = 128 ] && echo "  PASS  MAX_THREADS_PER_BLOCK = 128 read from OUR .nv.info (default would be 1024)" \
                || { echo "  FAIL  MAX_THREADS_PER_BLOCK = ${mt:-?}"; fail=1; }

build --fullnvinfo
full=$(code "$("$LOADER" /tmp/oc_min.cubin oc_min_sm80 128 0 2>&1)" "get function")
[ "$full" = 200 ] && echo "  PASS  our FULL record set is rejected 200 INVALID_IMAGE (the 0x37 wire form matters)" \
                  || { echo "  FAIL  full record set answered ${full:-?}, expected 200"; fail=1; }

build --word 4d790000000000000000800300ea0f00
ok=$(code "$("$LOADER" /tmp/oc_min.cubin oc_min_sm80 128 0 2>&1)" "synchronize")
[ "$ok" = 0 ] && echo "  PASS  an explicit single 0x794d terminator also syncs 0" \
              || { echo "  FAIL  explicit terminator: sync ${ok:-?}"; fail=1; }

[ "$fail" = 0 ] && { echo "PASS A1a: our own container, metadata and instruction run on the 4060"; exit 0; }
echo "FAIL"; exit 1
