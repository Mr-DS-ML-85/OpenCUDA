#!/usr/bin/env bash
# otxas: the cubin ELF contract, the arch refusal, and - when the hardware is reachable - loading the image
# on an sm_35 GPU. Uses no NVIDIA toolchain: genuine cubins are parsed by tests/fatbin_extract.py, and the
# only judge of our output is the driver.
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
B=${BUILD:-/tmp/oc-otxas-test}
mkdir -p "$B"
GPU_HOST=${GPU_HOST:-irfan@192.168.0.110}
fail=0

echo "[1/5] build otxas"
bash otxas/build.sh >/dev/null 2>&1 || { echo "FAIL: otxas did not build"; exit 1; }

echo "[2/5] emit sm_35 cubin"
# Exit 2 means "written, but the local driver cannot verify it" - which is the CORRECT answer on any host
# that is not sm_35. The artefact is what matters here; step 5 is the real verdict.
./otxas/otxas "$B/sm35.cubin" test_entry --arch sm_35 >/dev/null 2>&1
[ -f "$B/sm35.cubin" ] || { echo "  FAIL no cubin written"; fail=1; }

echo "[3/5] verify the measured ELF contract"
python3 - "$B/sm35.cubin" <<'PY' || fail=1
import struct, sys
d = open(sys.argv[1], 'rb').read()
def need(cond, what):
    print(("  ok   " if cond else "  FAIL ") + what)
    if not cond: sys.exit(1)
need(d[7] == 51, "EI_OSABI = 51")
need(d[8] == 7,  "EI_ABIVERSION = 7")
(e_ver,) = struct.unpack_from('<I', d, 0x14)
need(e_ver == 0x72, "e_version = 0x72")
(phoff, shoff) = struct.unpack_from('<QQ', d, 0x20)
(phnum,) = struct.unpack_from('<H', d, 0x38)
(shnum, shstrndx) = struct.unpack_from('<HH', d, 0x3c)
(flags,) = struct.unpack_from('<I', d, 0x30)
need(phnum == 3 and phoff > shoff, "3 program headers, after the section headers")
need(flags == 0x230523, "e_flags = 0x230523 (sm_35)")
sh = [struct.unpack_from('<IIQQQQIIQQ', d, shoff + i*64) for i in range(shnum)]
strtab = d[sh[shstrndx][4]:sh[shstrndx][4]+sh[shstrndx][5]]
def nm(s):
    e = strtab.find(b'\0', s[0]); return strtab[s[0]:e].decode()
need(all(s[1] != 0 for s in sh[1:]), "every section has a non-zero sh_type")
need(all(s[0] != 0 for s in sh[1:]), "every section has a name")
text = [s for s in sh if nm(s).startswith('.text.')]
need(len(text) == 1 and text[0][2] == 0x100006, ".text sh_flags = 0x100006")
PY

echo "[4/5] otxas must REFUSE sm_89 rather than emit a wrong-arch image"
./otxas/otxas "$B/sm89.cubin" test_entry --arch sm_89 >/dev/null 2>&1
rc=$?
if [ $rc -eq 3 ] && [ ! -f "$B/sm89.cubin" ]; then echo "  ok   refused with exit 3 and wrote nothing"
else echo "  FAIL expected exit 3 and no file, got rc=$rc"; fail=1; fi

echo "[5/5] driver verdicts"
gcc -O1 -o "$B/cubin_load" tests/cubin_load.c -ldl 2>/dev/null
verdict=$("$B/cubin_load" "$B/sm35.cubin" test_entry 2>&1)
out=$(echo "$verdict" | grep cuModuleLoadData)
init=$(echo "$verdict" | grep cuInit)
case "$out" in
  *"209"*) echo "  ok   local GPU (sm_89) refuses Kepler SASS with NO_BINARY_FOR_GPU, as it must" ;;
  *"0 CUDA_SUCCESS"*) echo "  ok   local GPU accepted it (this machine is sm_35)" ;;
  *)
    if echo "$init" | grep -qv "0 CUDA_SUCCESS"; then
        echo "  --   no usable local driver here; the driver verdict was skipped (not passed)"
    else
        echo "  FAIL local driver answer: $out"; fail=1
    fi ;;
esac
if ssh -o BatchMode=yes -o ConnectTimeout=5 "$GPU_HOST" true 2>/dev/null; then
  scp -q -o BatchMode=yes "$B/sm35.cubin" "$B/cubin_load" "$GPU_HOST":/tmp/ 2>/dev/null
  if timeout 120 ssh -o BatchMode=yes "$GPU_HOST" "/tmp/cubin_load /tmp/sm35.cubin test_entry" 2>&1 | grep -q "PASS"; then
    echo "  ok   $GPU_HOST (sm_35) loaded, resolved and executed our cubin"
  else echo "  FAIL $GPU_HOST did not execute our cubin"; fail=1; fi
else
  echo "  --   $GPU_HOST not reachable; the sm_35 execution check was skipped (not passed)"
fi

[ $fail -eq 0 ] && echo "PASS" || echo "FAIL"
exit $fail
