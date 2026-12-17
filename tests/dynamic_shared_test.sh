#!/usr/bin/env bash
# `extern __shared__ T smem[];` with TWO aliased pointers into the same window, dereferenced through the pointers.
# Two things had to be got right for this to work at all:
#   * a shared address is a 32-bit window offset, so `*p` must not go through the 64-bit pointer path
#     (add.s64 %rd2, %r3, %rd1 is invalid PTX and the driver refused the module with 218);
#   * the symbol must be declared `.extern .shared` at module scope with NO size - a `.shared ... smem[0]`
#     declaration is invalid PTX too.
# Expect 7 = 3 + 4.
set -u
cd "$(dirname "$0")/.."
cargo build -q --release -p onvrtc 2>/dev/null || { echo "FAIL build"; exit 1; }
[ -f /tmp/run.c ] || { echo "SKIP: no runtime harness"; exit 3; }
grep -q "cuLaunchKernel" /tmp/run.c || { echo "SKIP: no runtime harness"; exit 3; }
python3 - <<'PY' || exit 1
import ctypes
L = ctypes.CDLL("target/release/libonvrtc.so")
src = b"""__global__ void ksh(float * o) { extern __shared__ float smem[]; float * a = smem; float * b = smem + 32; a[0] = 3.0f; *b = 4.0f; o[0] = a[0] + *b; }\n"""
p = ctypes.c_void_p(); L.nvrtcCreateProgram(ctypes.byref(p), src, b"sh.cu", 0, None, None)
rc = L.nvrtcCompileProgram(p, 0, None)
if rc:
    log = ctypes.create_string_buffer(4096); L.nvrtcGetProgramLog(p, log)
    print("FAIL compile:", log.value.decode()[:160]); raise SystemExit(1)
n = ctypes.c_size_t(); L.nvrtcGetPTXSize(p, ctypes.byref(n))
b = ctypes.create_string_buffer(n.value + 1); L.nvrtcGetPTX(p, b)
ptx = b.value.decode(); open("/tmp/dyn_shared.ptx", "w").write(ptx)
if ".extern .shared" not in ptx:
    print("FAIL: the dynamic shared symbol is not declared extern"); raise SystemExit(1)
# a 64-bit add whose BASE is a 32-bit register is the invalid mix this gate exists for (`add.s64 %rd2, %r3, %rd1`)
import re
for line in ptx.splitlines():
    m = re.search(r'add\.s64\s+%rd\d+,\s*(%r\d+)', line)
    if m:
        print("FAIL: a shared 32-bit address went through the 64-bit path:", line.strip()); raise SystemExit(1)
PY
cc -O1 -o /tmp/dyn_shared_run /tmp/run.c -ldl 2>/dev/null || { echo "FAIL harness"; exit 1; }
out=$(/tmp/dyn_shared_run /tmp/dyn_shared.ptx ksh 1 2>&1) || { echo "FAIL run: $out"; exit 1; }
echo "$out"
echo "$out" | grep -q "out\[0\] = 7" || { echo "FAILED: want 7 (3+4 through two shared pointers)"; exit 1; }
echo "PASS: dynamic shared memory and shared pointers are correct on hardware"
