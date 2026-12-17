#!/usr/bin/env bash
# A local array with a RUNTIME index must live in local memory and be correct on hardware.
# Expects 30 = 0+1+4+9+16. A register-file array would have to refuse the index; a wrong frame returns 0.
set -u
cd "$(dirname "$0")/.."
cargo build -q --release -p onvrtc 2>/dev/null || { echo "FAIL build"; exit 1; }
[ -f /tmp/run.c ] || { echo "SKIP: no runtime harness"; exit 3; }
grep -q "cuLaunchKernel" /tmp/run.c || { echo "SKIP: no runtime harness"; exit 3; }
python3 - <<'PY' || exit 1
import ctypes
L = ctypes.CDLL("target/release/libonvrtc.so")
src = open("tests/fixtures/local_array.cu").read().encode()
p = ctypes.c_void_p(); L.nvrtcCreateProgram(ctypes.byref(p), src, b"la.cu", 0, None, None)
rc = L.nvrtcCompileProgram(p, 0, None)
if rc:
    log = ctypes.create_string_buffer(4096); L.nvrtcGetProgramLog(p, log)
    print("FAIL compile:", log.value.decode()[:200]); raise SystemExit(1)
n = ctypes.c_size_t(); L.nvrtcGetPTXSize(p, ctypes.byref(n))
b = ctypes.create_string_buffer(n.value + 1); L.nvrtcGetPTX(p, b)
ptx = b.value.decode()
open("/tmp/local_array.ptx", "w").write(ptx)
if "st.local.f32" not in ptx or "ld.local.f32" not in ptx:
    print("FAIL: the array was not lowered to local memory"); raise SystemExit(1)
PY
cc -O1 -o /tmp/local_array_run /tmp/run.c -ldl 2>/dev/null || { echo "FAIL harness"; exit 1; }
out=$(/tmp/local_array_run /tmp/local_array.ptx kla 1 2>&1) || { echo "FAIL run: $out"; exit 1; }
echo "$out"
echo "$out" | grep -q "out\[0\] = 30" || { echo "FAILED: want 30 (sum of i*i for i<5)"; exit 1; }
echo "PASS: a runtime-indexed local array is correct on hardware"
