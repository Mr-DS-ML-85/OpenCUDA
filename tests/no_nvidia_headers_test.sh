#!/usr/bin/env bash
# NO NVIDIA CODE, NO NVIDIA HEADERS - enforced, not promised.
#
# The frontend compiles real llama.cpp CUDA sources. Those files say `#include <cuda_fp16.h>` and friends, so the
# question "does this tree ever read a vendor header?" is not rhetorical: it is decided by the include resolver.
# This test pins that decision down and FAILS if any of it drifts.
#
#   1. An NVIDIA header placed in an -I directory is REFUSED by the frontend, with a message naming it. Reading it
#      at all would make this frontend a derivative of NVIDIA's code.
#   2. llama.cpp's OWN `ggml-cuda/vendors/cuda.h` is ACCEPTED. It is llama.cpp code; refusing it by file name would
#      be the gate testing a string rather than an identity. (A gate that cannot tell these two apart measures
#      nothing.)
#   3. No tracked file in this repository carries an NVIDIA copyright line.
#   4. No include root the probe uses points into an NVIDIA installation.
#
# Exits 3 (refusal, not success) if the frontend library has not been built.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

SO=target/release/libonvrtc.so
if [ ! -f "$SO" ]; then
    echo "REFUSED: $SO is not built, so nothing about the include resolver can be checked." >&2
    exit 3
fi

fails=0
ok() { printf '    ok   %s\n' "$1"; }
bad() { printf '    FAIL %s\n' "$1"; fails=$((fails + 1)); }

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/vendor" "$work/project/vendors"

# 1. an NVIDIA header, identified the way NVIDIA's own headers identify themselves
cat > "$work/vendor/cuda_fp16.h" <<'HDR'
/*
 * Copyright 1993-2024 NVIDIA Corporation.  All rights reserved.
 */
#pragma once
typedef struct __align__(2) { unsigned short x; } __half;
HDR

# 2. llama.cpp's own wrapper header with the same NAME family, but MIT and llama.cpp's
cat > "$work/project/vendors/cuda.h" <<'HDR'
// llama.cpp's own header: it selects a vendor and includes theirs. Not NVIDIA code.
#pragma once
#if defined(GGML_USE_HIP)
#include "vendors/hip.h"
#else
#include <cuda_runtime.h>
#endif
HDR

echo "== no NVIDIA code or headers =="
echo "  1. vendor header in an -I directory"
python3 - "$SO" "$work" <<'PY'
import ctypes, os, sys
so, work = sys.argv[1], sys.argv[2]
L = ctypes.CDLL(os.path.abspath(so))

def compile_with(src, incs, name):
    p = ctypes.c_void_p()
    L.nvrtcCreateProgram(ctypes.byref(p), src.encode(), name, 0, None, None)
    opts = []
    for d in incs:
        opts += ["-I", d]
    arr = (ctypes.c_char_p * len(opts))(*[o.encode() for o in opts]) if opts else None
    rc = L.nvrtcCompileProgram(p, len(opts), arr)
    sz = ctypes.c_size_t()
    L.nvrtcGetProgramLogSize(p, ctypes.byref(sz))
    buf = ctypes.create_string_buffer(sz.value + 1)
    L.nvrtcGetProgramLog(p, buf)
    L.nvrtcDestroyProgram(ctypes.byref(p))
    return rc, buf.value.decode(errors="ignore")

rc, log = compile_with('#include <cuda_fp16.h>\n#include "cuda_fp16.h"\n__global__ void k(float *c){c[0]=1.0f;}\n',
                       [os.path.join(work, "vendor")], "vendor_include.cu")
named = "cuda_fp16.h" in log and "NVIDIA" in log
print(("    ok   " if (rc != 0 and named) else "    FAIL ") +
      "a quoted include of an NVIDIA header is refused by name")
if rc == 0:
    print("         it compiled, so the header was READ")
    sys.exit(1)
if not named:
    print("         refused, but the message does not name it: " + log.strip()[:160])
    sys.exit(1)

rc2, log2 = compile_with('#include "vendors/cuda.h"\n__global__ void k(float *c){c[0]=1.0f;}\n',
                         [os.path.join(work, "project")], "own_include.cu")
ok2 = rc2 == 0
print(("    ok   " if ok2 else "    FAIL ") +
      "llama.cpp's own vendors/cuda.h is accepted (identity, not file name)")
if not ok2:
    print("         " + log2.strip()[:200])
sys.exit(0 if ok2 else 1)
PY
[ $? -ne 0 ] && fails=$((fails + 1))

echo "  2. this repository"
if git ls-files -z | xargs -0 grep -l "NVIDIA Corporation" 2>/dev/null | grep -v '^tests/no_nvidia_headers_test.sh$' | grep -q .; then
    bad "a tracked file carries an NVIDIA copyright line: $(git ls-files -z | xargs -0 grep -l 'NVIDIA Corporation' | head -3 | tr '\n' ' ')"
else
    ok "no tracked file carries an NVIDIA copyright line"
fi

echo "  3. include roots the frontend is given"
roots=$(python3 - <<'PY'
import re
src = open('tests/llamacpp_compile_probe.py').read()
for m in re.finditer(r"os\.path\.join\(root, '([^']+)'\)", src):
    print(m.group(1))
PY
)
bad_root=0
for r in $roots; do
    case "$r" in
        *cuda/include*|*/usr/local/cuda*|*nvidia*) bad_root=1; echo "         vendor path in a root: $r" ;;
    esac
done
[ "$bad_root" = 0 ] && ok "no probe include root points into an NVIDIA installation" || bad "a probe include root points at NVIDIA"

echo "  4. vendor artefacts: local RE input only, never part of the tree"
# Vendor images may sit in .cache/ as read-only reverse-engineering input. What must never happen is one entering
# the repository, the build, or a test's success: without them every such test must REFUSE (exit 3), not fail and
# not silently pass.
if git ls-files | grep -q "\.cache/"; then
    bad "a .cache file is tracked: vendor artefacts must never be committed"
else
    ok ".cache is not tracked"
fi
if grep -q "^\.cache\|/^\.cache" .gitignore 2>/dev/null; then
    ok ".cache is gitignored"
else
    bad ".cache is not in .gitignore, so a vendor image could be committed by accident"
fi
# every test that names the corpus must refuse rather than fail when it is absent
missing_guard=""
for f in $(grep -rln "vendor-cubins" --include="*.sh" --include="*.py" tests/*.sh tests/*.py 2>/dev/null | grep -v no_nvidia_headers_test); do
    if ! grep -q "exit 3\|sys.exit(3)" "$f"; then
        missing_guard="$missing_guard $f"
    fi
done
if [ -n "$missing_guard" ]; then
    bad "these expect a corpus but cannot refuse without one:$missing_guard"
else
    ok "everything that wants a vendor image refuses (exit 3) when it is missing"
fi

echo
if [ "$fails" -eq 0 ]; then
    echo "PASS: this tree reads no NVIDIA code and no NVIDIA header"
    exit 0
fi
echo "FAILED: $fails check(s)"
exit 1
