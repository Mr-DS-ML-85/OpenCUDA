#!/usr/bin/env python3
"""Link several ocgen-emitted PTX files into one module.

A PTX module is one header (.version/.target/.address_size) followed by any number
of .entry blocks. ocgen emits one entry per file, so a library that needs several
kernels links them here.

    tests/link_ptx.py out.ptx a.ptx b.ptx ...
"""
import sys

HEADER_KEYS = (".version", ".target", ".address_size")


def split(path):
    lines = open(path).read().splitlines()
    header, body, in_body = [], [], False
    for ln in lines:
        if not in_body and ln.strip().startswith(".visible .entry"):
            in_body = True
        if in_body:
            body.append(ln)
        elif ln.strip().startswith(HEADER_KEYS) or ln.strip() == "":
            header.append(ln)
    return header, body


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    out, srcs = argv[0], argv[1:]
    header, seen = [], {}
    chunks = []
    for p in srcs:
        h, b = split(p)
        for ln in h:
            k = ln.strip().split()[0] if ln.strip() else None
            if k and k not in seen:
                seen[k] = ln
        chunks.append((p, b))

    with open(out, "w") as f:
        for k, ln in seen.items():
            f.write(ln + "\n")
        f.write("\n")
        for p, b in chunks:
            if not b:
                raise SystemExit(f"link_ptx: {p} contains no .entry block")
            f.write("\n".join(b) + "\n")
    n_entries = sum(1 for _, b in chunks for ln in b if ln.strip().startswith(".visible .entry"))
    print(f"linked {n_entries} entries from {len(srcs)} files -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
