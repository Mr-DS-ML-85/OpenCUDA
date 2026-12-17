#!/usr/bin/env python3
"""Feed REAL llama.cpp CUDA sources to our nvrtc and record where each one stops.

This is the only honest way to know how far B1 has come: the census says which constructs appear, this says which
file gets past the frontend and which one stops where. The first error of each file is classified, so the report is
a ranking of what to build next rather than a list of codes.

Usage: llamacpp_compile_probe.py [ggml-cuda-dir] [--limit N]
"""
import ctypes
import os
import re
import sys
from collections import Counter

SRC_CANDIDATES = [
    '/run/media/irfan/models/build/llama.cpp/ggml/src/ggml-cuda',
    '/run/media/irfan/models/inference-engines/llama-cpp-fable/ggml/src/ggml-cuda',
]


def lib_path():
    for p in ('target/release/libonvrtc.so', '../target/release/libonvrtc.so'):
        if os.path.exists(p):
            return os.path.abspath(p)
    return None


def classify(msg):
    rules = [
        (r'unsupported in this subset: the intrinsic `(\w+)`', 'intrinsic %s'),
        (r"unsupported in this subset: the template parameter `([^`]+)`", 'template parameter'),
        (r"unsupported in this subset: `?([A-Za-z_][A-Za-z0-9_]*)`?", 'construct %s'),
        (r"unsupported (?:parameter|return) type `([^`]+)`", 'type %s'),
        (r'unknown variable `(\w+)`', 'unknown variable'),
        (r'expected ([^,]+), found ([^,)]+)', r'syntax: expected \1'),
        (r'only `void` kernels are supported', 'non-void kernel'),
        (r'no __global__ kernel found', 'no kernel'),
        (r'bad number|bad float literal', 'literal'),
    ]
    for pat, name in rules:
        m = re.search(pat, msg)
        if m:
            if '%s' in name:
                return name % (m.group(1),)
            if '\\1' in name:
                return re.sub(r'\\1', m.group(1), name)
            return name
    return msg[:40]


def main(argv):
    d = next((a for a in argv[1:] if not a.startswith('--')), None)
    if d is None:
        d = next((c for c in SRC_CANDIDATES if os.path.isdir(c)), None)
    if d is None or not os.path.isdir(d):
        print("no llama.cpp CUDA sources found (set the directory as an argument)")
        return 3
    limit = 0
    if '--limit' in argv:
        limit = int(argv[argv.index('--limit') + 1])

    lib = lib_path()
    if not lib:
        print("libonvrtc.so not built")
        return 3
    L = ctypes.CDLL(lib)

    def compile_src(src, name):
        p = ctypes.c_void_p()
        if L.nvrtcCreateProgram(ctypes.byref(p), src.encode(errors='ignore'), name.encode(), 0, None, None):
            return None
        rc = L.nvrtcCompileProgram(p, 0, None)
        sz = ctypes.c_size_t()
        msg = ''
        if L.nvrtcGetProgramLogSize(p, ctypes.byref(sz)) == 0 and sz.value:
            buf = ctypes.create_string_buffer(sz.value + 1)
            L.nvrtcGetProgramLog(p, buf)
            msg = buf.value.decode(errors='ignore').strip()
        L.nvrtcDestroyProgram(ctypes.byref(p))
        return (rc, msg)

    files = []
    for root, _, names in os.walk(d):
        for n in sorted(names):
            if n.endswith('.cu'):
                files.append(os.path.join(root, n))
    files.sort()
    if limit:
        files = files[:limit]

    ok = 0
    classes = Counter()
    first_ok = []
    for f in files:
        try:
            src = open(f, errors='ignore').read()
        except OSError:
            continue
        r = compile_src(src, os.path.basename(f))
        if r is None:
            continue
        rc, msg = r
        if rc == 0:
            ok += 1
            first_ok.append(os.path.basename(f))
        else:
            first = msg.splitlines()[0] if msg else 'no log'
            classes[classify(first)] += 1

    print(f"llama.cpp CUDA sources probed: {len(files)} files under {d}")
    print(f"  compiled by our frontend: {ok} ({100.0 * ok / max(1, len(files)):.1f} %)")
    if first_ok:
        print("  of those, first five: " + ', '.join(first_ok[:5]))
    print("\n  where the rest stop (first error, classified):")
    for name, n in classes.most_common(12):
        print(f"    {n:4d}  {name}")
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
