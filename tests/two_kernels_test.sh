#!/usr/bin/env bash
# Two `__global__` kernels in ONE module: load, resolve BOTH, and run BOTH.
#
# Until this work a second kernel in a translation unit was a hard error ("more than one __global__ kernel in one
# unit is not supported"). The fix emits one module with several `.entry` blocks; this gate proves the claim on
# hardware instead of in the emitter: a module that loads but cannot resolve k2 is a structural pass and a
# functional failure.
#
# Exit: 0 pass, 1 fail, 3 refused (no compiler, no driver, no GPU).
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

SO=target/release/libonvrtc.so
[ -f "$SO" ] || { echo "REFUSED: $SO is not built (cargo build --release -p onvrtc)"; exit 3; }
mkdir -p build
[ -x build/two_kernels_test ] || cc -O1 -o build/two_kernels_test tests/two_kernels_test.c -ldl 2>/dev/null \
    || { echo "FAIL: cannot compile the harness"; exit 1; }

python3 - <<'PY' || exit 1
import ctypes, os, sys
L = ctypes.CDLL(os.path.abspath("target/release/libonvrtc.so"))
src = open("tests/fixtures/two_kernels.cu", "rb").read()
p = ctypes.c_void_p()
L.nvrtcCreateProgram(ctypes.byref(p), src, b"two.cu", 0, None, None)
rc = L.nvrtcCompileProgram(p, 0, None)
if rc != 0:
    sz = ctypes.c_size_t()
    L.nvrtcGetProgramLogSize(p, ctypes.byref(sz))
    b = ctypes.create_string_buffer(sz.value + 1)
    L.nvrtcGetProgramLog(p, b)
    print("FAIL: our frontend refused the two-kernel source: " + b.value.decode(errors="ignore")[:200])
    sys.exit(1)
n = ctypes.c_size_t()
L.nvrtcGetPTXSize(p, ctypes.byref(n))
buf = ctypes.create_string_buffer(n.value + 1)
L.nvrtcGetPTX(p, buf)
ptx = buf.value
entries = ptx.count(b".entry")
print(f"  {'ok  ' if entries == 2 else 'FAIL'} the module has {entries} .entry blocks (want 2)")
open("build/two.ptx", "wb").write(ptx)
sys.exit(0 if entries == 2 else 1)
PY

./build/two_kernels_test build/two.ptx
rc=$?
case $rc in
    0) echo "PASS: one module, two kernels, both resolved and both executed" ;;
    3) echo "SKIP: no driver or no GPU on this host (a skip is not a pass)"; exit 3 ;;
    *) echo "FAIL: the driver rejected or mis-executed the two-kernel module"; exit 1 ;;
esac
