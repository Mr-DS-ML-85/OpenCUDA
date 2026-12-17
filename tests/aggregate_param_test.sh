#!/usr/bin/env bash
# A by-value `uint2` parameter: both halves must come from the right offsets. Compiles, loads and RUNS the kernel.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
SO=target/release/libonvrtc.so
[ -f "$SO" ] || { echo "REFUSED: $SO is not built"; exit 3; }
mkdir -p build
[ -x build/aggregate_param_test ] || cc -O1 -o build/aggregate_param_test tests/aggregate_param_test.c -ldl 2>/dev/null || {
    echo "FAIL: cannot compile the harness"; exit 1; }
python3 - <<'PY' || exit 1
import ctypes, os, sys
L = ctypes.CDLL(os.path.abspath("target/release/libonvrtc.so"))
p = ctypes.c_void_p()
L.nvrtcCreateProgram(ctypes.byref(p), open("tests/fixtures/aggregate_param.cu", "rb").read(), b"agg.cu", 0, None, None)
rc = L.nvrtcCompileProgram(p, 0, None)
if rc != 0:
    sz = ctypes.c_size_t(); L.nvrtcGetProgramLogSize(p, ctypes.byref(sz))
    b = ctypes.create_string_buffer(sz.value + 1); L.nvrtcGetProgramLog(p, b)
    print("FAIL: " + b.value.decode(errors="ignore")[:200]); sys.exit(1)
n = ctypes.c_size_t(); L.nvrtcGetPTXSize(p, ctypes.byref(n))
buf = ctypes.create_string_buffer(n.value + 1); L.nvrtcGetPTX(p, buf)
open("build/aggregate_param.ptx", "wb").write(buf.value)
PY
./build/aggregate_param_test build/aggregate_param.ptx
rc=$?
case $rc in
  0) echo "PASS: aggregate parameter members read from the right offsets" ;;
  3) echo "SKIP: no driver or GPU (a skip is not a pass)"; exit 3 ;;
  *) exit 1 ;;
esac
