#!/usr/bin/env bash
# `struct { float v[4]; } c;` - a struct with an ARRAY member. It cannot live in a register (four words, any index),
# so it gets a LOCAL frame and every member access becomes an address inside that frame. Two shapes are checked,
# both on hardware:
#   * a tagged struct:      c.v[2] = 1.5   -> reads back 1.5
#   * an inline struct:     c.v[i] with a RUNTIME index -> 4 * 2.5 = 10 over four words
set -u
cd "$(dirname "$0")/.."
cargo build -q --release -p onvrtc 2>/dev/null || { echo "FAIL build"; exit 1; }
[ -f /tmp/run.c ] || { echo "SKIP: no runtime harness"; exit 3; }
python3 - <<'PY' || exit 1
import ctypes
L = ctypes.CDLL("target/release/libonvrtc.so")
def build(src, out):
    p = ctypes.c_void_p(); L.nvrtcCreateProgram(ctypes.byref(p), src, b"t.cu", 0, None, None)
    rc = L.nvrtcCompileProgram(p, 0, None)
    if rc:
        log = ctypes.create_string_buffer(4096); L.nvrtcGetProgramLog(p, log)
        print("FAIL compile:", log.value.decode()[:200]); raise SystemExit(1)
    n = ctypes.c_size_t(); L.nvrtcGetPTXSize(p, ctypes.byref(n))
    b = ctypes.create_string_buffer(n.value + 1); L.nvrtcGetPTX(p, b)
    open(out, "w").write(b.value.decode())
build(b"struct s1 { float v[4]; };\n__global__ void ktag(float*o){ struct s1 c; c.v[2]=1.5f; o[0]=c.v[2]; }\n", "/tmp/ls_tag.ptx")
build(b"__global__ void ksum(float*o){ struct { float v[4]; } c; for (int i=0;i<4;++i) c.v[i]=2.5f; float s=0.0f; for (int i=0;i<4;++i) s+=c.v[i]; o[0]=s; }\n", "/tmp/ls_sum.ptx")
PY
cc -O1 -o /tmp/ls_run /tmp/run.c -ldl 2>/dev/null || { echo "FAIL harness"; exit 1; }
a=$(/tmp/ls_run /tmp/ls_tag.ptx ktag 1 2>&1) || { echo "FAIL tagged: $a"; exit 1; }
echo "$a" | grep -q "out\[0\] = 1.5" || { echo "FAILED tagged: want 1.5, got $a"; exit 1; }
b=$(/tmp/ls_run /tmp/ls_sum.ptx ksum 1 2>&1) || { echo "FAIL sum: $b"; exit 1; }
echo "$b" | grep -q "out\[0\] = 10" || { echo "FAILED sum: want 10 (4 x 2.5), got $b"; exit 1; }
echo "$a" | head -1; echo "$b" | head -1
echo "PASS: a struct with an array member lives in a local frame and indexes with a runtime index"
