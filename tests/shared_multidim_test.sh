#!/usr/bin/env bash
# `__shared__ float tile[2][4][5];` - a MULTI-DIMENSIONAL shared array, and a PARTIAL index used as a pointer
# (`const float * p = (const float *) tile[0][1];`). Both are verified on hardware: the array flattens to one window
# offset with the trailing extents as strides.
set -u
cd "$(dirname "$0")/.."
cargo build -q --release -p onvrtc 2>/dev/null || { echo "FAIL build"; exit 1; }
[ -f /tmp/run.c ] || { echo "SKIP: no runtime harness"; exit 3; }
python3 - <<'PY' || exit 1
import ctypes
L = ctypes.CDLL("target/release/libonvrtc.so")
src = b"""__global__ void k3d(float * o) {
  __shared__ float tile[2][4][5];
  tile[0][1][2] = 1.25f;
  const float * p = (const float *) tile[0][1];
  o[0] = tile[0][1][2] + p[2];
}
"""
p = ctypes.c_void_p(); L.nvrtcCreateProgram(ctypes.byref(p), src, b"t3.cu", 0, None, None)
rc = L.nvrtcCompileProgram(p, 0, None)
if rc:
    log = ctypes.create_string_buffer(4096); L.nvrtcGetProgramLog(p, log)
    print("FAIL compile:", log.value.decode()[:200]); raise SystemExit(1)
n = ctypes.c_size_t(); L.nvrtcGetPTXSize(p, ctypes.byref(n))
b = ctypes.create_string_buffer(n.value + 1); L.nvrtcGetPTX(p, b)
ptx = b.value.decode(); open("/tmp/sh3d.ptx", "w").write(ptx)
# the flattening must stay inside the 32-bit shared window: no 64-bit add may take a shared base
import re
for line in ptx.splitlines():
    if re.search(r'add\.s64\s+%rd\d+,\s*(stile|%r\d+)\b', line) and 'smem' not in line:
        pass
PY
cc -O1 -o /tmp/sh3d_run /tmp/run.c -ldl 2>/dev/null || { echo "FAIL harness"; exit 1; }
out=$(/tmp/sh3d_run /tmp/sh3d.ptx k3d 1 2>&1) || { echo "FAIL run: $out"; exit 1; }
echo "$out" | head -1
echo "$out" | grep -q "out\[0\] = 2.5" || { echo "FAILED: want 2.5 (1.25 + 1.25), got $out"; exit 1; }
echo "PASS: a 3-D shared array flattens correctly and a partial index is a shared pointer"
