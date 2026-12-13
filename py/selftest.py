#!/usr/bin/env python3
"""Emit every Python-authored kernel as .otx, then prove `ocgen` accepts it.

Exit codes: 0 all good, 1 a kernel failed, 77 ocgen not built (skip, not fail).
Standard library only — no pytest, no numpy.
"""
import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import oc  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OCGEN = os.path.join(ROOT, "target", "release", "ocgen")


def main():
    if not os.path.exists(OCGEN):
        print(f"skip: {OCGEN} not built (cargo build --release -p ocgen)")
        return 77

    tmp = tempfile.mkdtemp(prefix="oc-py-")
    failures = 0
    for name, fn in oc.DEMOS.items():
        otx = os.path.join(tmp, f"{name}.otx")
        ptx = os.path.join(tmp, f"{name}.ptx")
        with open(otx, "w") as f:
            f.write(fn().emit())
        r = subprocess.run([OCGEN, "compile", otx, "-o", ptx], capture_output=True, text=True)
        if r.returncode != 0:
            print(f"FAIL {name}: ocgen rejected the .otx\n{r.stderr}")
            failures += 1
            continue
        body = open(ptx).read()
        need = [".visible .entry", ".target"]
        missing = [n for n in need if n not in body]
        if missing:
            print(f"FAIL {name}: PTX missing {missing}")
            failures += 1
            continue
        print(f"ok   {name:6s} .otx {os.path.getsize(otx):4d} B -> PTX {len(body):4d} B")

    shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{len(oc.DEMOS) - failures}/{len(oc.DEMOS)} Python-authored kernels accepted by ocgen")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
