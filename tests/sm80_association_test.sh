#!/usr/bin/env bash
# Gate: the .nv.info <-> .text association, measured by DEGRADING a working vendor image.
#
# The method matters as much as the result. Building our own module up until the driver honours its attributes is
# a blind search; patching one field of an image that already works is a directed one, because each step either
# keeps the attributes honoured (that field is not the key) or loses them (it is).
#
# What is asserted, on hardware:
#   1. baseline                     vendor image, untouched      -> MAX_THREADS 128 (its metadata is honoured)
#   2. patch its own MAX_THREADS    0x05 record 128 -> 64        -> MAX_THREADS 64   (the record IS read)
#   3. .nv.info sh_info 63 -> 62/64  wrong section index         -> MAX_THREADS 1024 (silent fallback)
#   4. .nv.info sh_info 63           correct: its .text section  -> MAX_THREADS 128  (the key)
#
# Step 3 is the important one: it is a SILENT fallback, not an error. An image with the wrong pointer loads
# happily and reports defaults, which is exactly how a wrong association goes unnoticed.
#
# Exit 3 (not 0) when the vendor cubin, the loader or a GPU is absent: "cannot check here" must never print PASS.
set -u
cd "$(dirname "$0")/.."

# R16: no vendor artefacts. See the refusal below.
VENDOR=${OC_CUBIN:-${OC_CUBIN_CACHE:-.cache/vendor-cubins}/cubin_sm80_117_1169256B.bin}   # local RE input, gitignored
LOADER=${OC_LAUNCH_PARAMS:-build/launch_params}

[ -f "$VENDOR" ] || { echo "SKIP: no cubin at $VENDOR" >&2
    echo "  RE input, not a build dependency: it lives in .cache/, gitignored and never committed." >&2
    echo "  Supply one with: bash tests/fetch_vendor_cubins.sh   (or OC_CUBIN=<path>)" >&2
    echo "  Nothing here fails without it: the measurement is recorded in spec/re/." >&2
    exit 3; }
[ -x "$LOADER" ] || { echo "SKIP: no loader at $LOADER (a load/resolve/attribute/launch harness)"; exit 3; }
command -v nvidia-smi >/dev/null || { echo "SKIP: no GPU on this host"; exit 3; }
nvidia-smi -L 2>/dev/null | grep -q . || { echo "SKIP: no GPU visible"; exit 3; }

# the kernel's callable name is its ".text.<mangled>" symbol with the prefix stripped
K=$(python3 - "$VENDOR" <<'PY'
import struct, sys
d = open(sys.argv[1], 'rb').read()
shoff = struct.unpack_from('<Q', d, 0x28)[0]
shnum, shx = struct.unpack_from('<HH', d, 0x3c)
shs = [struct.unpack_from('<IIQQQQIIQQ', d, shoff + i * 64) for i in range(shnum)]
s = shs[shx]; names = d[s[4]:s[4] + s[5]]
st = [i for i, x in enumerate(shs) if x[1] == 2][0]
for j in range(shs[st][5] // 24):
    n, info, other, idx, val, sz = struct.unpack_from('<IBBHQQ', d, shs[st][4] + 24 * j)
    if other == 0x10 and sz > 0:
        e = names.find(b'\0', n)
        nm = names[n:e].decode('latin1')
        print(nm[len('.text.'):] if nm.startswith('.text.') else nm)
        break
PY
)
[ -n "$K" ] || { echo "SKIP: no CUDA entry symbol in $VENDOR"; exit 3; }

mt() { "$LOADER" "$1" "$K" "${2:-128}" 0 2>&1 | awk '/MAX_THREADS_PER_BLOCK/{print $2}'; }
fail=0
check() {  # check <label> <cubin> <threads> <expected>
    got=$(mt "$2" "$3")
    if [ "$got" = "$4" ]; then echo "  PASS  $1: MAX_THREADS_PER_BLOCK = $got"
    else echo "  FAIL  $1: expected $4, got '${got:-nothing}'"; fail=1; fi
}

check "baseline (vendor image untouched)"        "$VENDOR" 128 128
python3 tests/sm80_patch_kernel_nvinfo.py "$VENDOR" /tmp/oc_assoc64.cubin "$K" 05 64 >/dev/null \
  && check "its own MAX_THREADS record patched 128->64" /tmp/oc_assoc64.cubin 64 64
python3 tests/sm80_patch_shdr.py "$VENDOR" /tmp/oc_assoc_bad.cubin ".nv.info.${K:0:20}" info 64 >/dev/null \
  && check "wrong sh_info (62/64, not its .text)" /tmp/oc_assoc_bad.cubin 128 1024
python3 tests/sm80_patch_shdr.py "$VENDOR" /tmp/oc_assoc_ok.cubin ".nv.info.${K:0:20}" info 63 >/dev/null \
  && check "sh_info restored to its .text section" /tmp/oc_assoc_ok.cubin 128 128

[ "$fail" = 0 ] && { echo "PASS: .nv.info <-> .text association confirmed by degradation, and it fails SILENTLY"; exit 0; }
echo "FAIL: the association does not behave as measured"; exit 1
