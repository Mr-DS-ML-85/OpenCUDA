"""oc — Python authoring frontend for OpenCUDA.

Emits `.otx` (OpenCUDA's ISA). It does **not** compile: `ocgen` lowers `.otx` to
PTX. That separation is deliberate — Python is where ML users already are, so it
gets to be an authoring surface, never the record format.

    python3 -m oc            # print every demo kernel as .otx
    python3 -m oc scale      # print one
    python3 py/selftest.py   # emit + compile each kernel through ocgen

Standard library only. No numpy, no ctypes, no bindings to anything.
"""

U32, U64, F32 = "u32", "u64", "f32"

BUILTIN_TID = 0  # `tidx` = blockIdx.x * blockDim.x + threadIdx.x


class Kernel:
    """A kernel under construction. Mirrors the `.otx` surface one-to-one, so
    what you write here is what lands in the file — no hidden lowering."""

    def __init__(self, name, arch="sm_80"):
        self.name = name
        self.arch = arch
        self._params = []
        self._regs = []
        self._preds = []
        self._body = []
        self._nreg = {U32: 0, U64: 0, F32: 0}
        self._npred = 0

    # -- declarations ----------------------------------------------------
    def param(self, name, ty):
        self._params.append((name, ty))
        return name

    def reg(self, ty, hint="t"):
        """Allocate a register; returns its name."""
        n = self._nreg[ty]
        self._nreg[ty] += 1
        name = f"{hint}{n}"
        self._regs.append((name, ty))
        return name

    def pred(self):
        name = f"q{self._npred}"
        self._npred += 1
        self._preds.append(name)
        return name

    # -- instructions ----------------------------------------------------
    def tidx(self, dst):
        self._body.append(f"tidx -> {dst}")

    def set_imm(self, imm, dst):
        self._body.append(f"set.imm {imm} -> {dst}")

    def mov_u32(self, src, dst):
        self._body.append(f"mov.u32 {src} -> {dst}")

    def add_u32(self, a, b, dst):
        self._body.append(f"add.u32 {a}, {b} -> {dst}")

    def mul_wide(self, src, imm, dst):
        self._body.append(f"mul.wide {src}, {imm} -> {dst}")

    def add_ptr(self, base, off, dst):
        self._body.append(f"add.ptr {base}, {off} -> {dst}")

    def load_f32(self, ptr, dst):
        self._body.append(f"load.f32 {ptr} -> {dst}")

    def store_f32(self, ptr, val):
        self._body.append(f"store.f32 {ptr}, {val}")

    def add_f32(self, a, b, dst):
        self._body.append(f"add.f32 {a}, {b} -> {dst}")

    def mul_f32(self, a, b, dst):
        self._body.append(f"mul.f32 {a}, {b} -> {dst}")

    def cmp_lt(self, a, b, p):
        self._body.append(f"cmp.lt {a}, {b} -> {p}")

    def cmp_ge(self, a, b, p):
        self._body.append(f"cmp.ge {a}, {b} -> {p}")

    def branch_if(self, p, label):
        self._body.append(f"branch.if {p}, {label}")

    def branch_unless(self, p, label):
        self._body.append(f"branch.unless {p}, {label}")

    def branch(self, label):
        self._body.append(f"branch {label}")

    def label(self, name):
        self._body.append(f"label {name}")

    def ret(self):
        self._body.append("ret")

    # -- output ----------------------------------------------------------
    def emit(self):
        out = [".otx 1", f".arch {self.arch}", f".entry {self.name}"]
        out += [f".param {n} {t}" for n, t in self._params]
        out += [f".reg {n} {t}" for n, t in self._regs]
        out += [f".pred {p}" for p in self._preds]
        out.append("---")
        out += self._body
        return "\n".join(out) + "\n"


def vadd(arch="sm_80"):
    """c[i] = a[i] + b[i] — the same kernel as upstream `vadd.cu`, authored here."""
    k = Kernel("vadd", arch)
    a = k.param("a", U64)
    b = k.param("b", U64)
    c = k.param("c", U64)
    n = k.param("n", U32)

    i = k.reg(U32, "i")
    k.tidx(i)
    gate = k.pred()
    k.cmp_lt(i, n, gate)
    k.branch_unless(gate, "skip")

    def elem(base):
        off = k.reg(U64, "off")
        k.mul_wide(i, 4, off)
        p = k.reg(U64, "p")
        k.add_ptr(base, off, p)
        return p

    pa, pb, pc = elem(a), elem(b), elem(c)
    va, vb, vc = k.reg(F32, "v"), k.reg(F32, "v"), k.reg(F32, "v")
    k.load_f32(pa, va)
    k.load_f32(pb, vb)
    k.add_f32(va, vb, vc)
    k.store_f32(pc, vc)

    k.label("skip")
    k.ret()
    return k


def scale(arch="sm_80"):
    """c[i] = a[i] * s — exercises a scalar parameter and f32 multiply."""
    k = Kernel("scale", arch)
    a = k.param("a", U64)
    c = k.param("c", U64)
    s = k.param("s", F32)
    n = k.param("n", U32)

    i = k.reg(U32, "i")
    k.tidx(i)
    gate = k.pred()
    k.cmp_lt(i, n, gate)
    k.branch_unless(gate, "skip")

    def elem(base):
        off = k.reg(U64, "off")
        k.mul_wide(i, 4, off)
        p = k.reg(U64, "p")
        k.add_ptr(base, off, p)
        return p

    pa, pc = elem(a), elem(c)
    va, vc = k.reg(F32, "v"), k.reg(F32, "v")
    k.load_f32(pa, va)
    k.mul_f32(va, s, vc)
    k.store_f32(pc, vc)

    k.label("skip")
    k.ret()
    return k


DEMOS = {"vadd": vadd, "scale": scale}


def main(argv):
    if not argv:
        for name in DEMOS:
            print(f"// ---- {name} ----")
            print(DEMOS[name]().emit())
        return 0
    for name in argv:
        if name not in DEMOS:
            print(f"oc: unknown kernel '{name}' (have: {', '.join(DEMOS)})")
            return 1
        print(DEMOS[name]().emit(), end="")
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main(sys.argv[1:]))
