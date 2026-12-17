#!/usr/bin/env python3
"""Compile ONE real .cu through libonvrtc and print the first error with its source text.

The full census (tests/llamacpp_compile_probe.py) says how many files build; this says what the
frontend saw at the byte it stopped on, which is what a fix needs. The -I roots are the ones
llama.cpp itself uses, so what this exercises is what a real build would exercise.
"""
import ctypes, os, sys

ROOT = "/run/media/irfan/models/build/llama.cpp"


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: probe_one.py <file.cu> [more.cu ...]")
    so = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "target/release/libonvrtc.so"))
    L = ctypes.CDLL(so)
    worst = 0
    for f in sys.argv[1:]:
        roots = [os.path.dirname(os.path.abspath(f)), f"{ROOT}/ggml/src",
                 f"{ROOT}/ggml/include", f"{ROOT}/ggml/src/ggml-cuda"]
        opts = []
        for d in roots:
            opts += ["-I", d]
        src = open(f, errors="ignore").read().encode(errors="ignore")
        p = ctypes.c_void_p()
        L.nvrtcCreateProgram(ctypes.byref(p), src, os.path.basename(f).encode(), 0, None, None)
        arr = (ctypes.c_char_p * len(opts))(*[o.encode() for o in opts])
        rc = L.nvrtcCompileProgram(p, len(opts), arr)
        sz = ctypes.c_size_t()
        L.nvrtcGetProgramLogSize(p, ctypes.byref(sz))
        buf = ctypes.create_string_buffer(sz.value + 1)
        L.nvrtcGetProgramLog(p, buf)
        print(f"==> {os.path.basename(f)}  rc={rc}")
        print("    " + buf.value.decode(errors="ignore").strip().replace("\n", "\n    ")[:900])
        L.nvrtcDestroyProgram(ctypes.byref(p))
        if rc != 0:
            worst = 1
    return worst


if __name__ == "__main__":
    sys.exit(main())
