//! ocgen — a pure-Rust PTX emitter.
//!
//! Replaces the entire vendor compiler chain (`nvcc` → `cicc` → NVVM) and the
//! usual LLVM/clang shortcut, with **zero third-party dependencies**: PTX is a
//! documented textual assembly language, so we emit it directly.
//!
//! Why this matters: it removes clang, LLVM, cicc and nvcc from the stack.
//! What remains underneath is the *driver's* PTX JIT, which is part of the
//! vendor kernel driver — not third-party OSS.
//!
//! `.oc` containers carry the emitted `.ptx` section; `open-furylibcuda`
//! hands it to `cuModuleLoadData`.

pub mod sass;
pub mod cu;
pub mod otx;

/// Which PTX ISA revision to declare. 7.4 covers sm_80+, but 7.4 does not KNOW about sm_89/sm_90+, and the
/// driver rejects the pair outright ("load failed", no further detail). The version now follows the target.
pub const PTX_VERSION: &str = "7.4";

/// PTX ISA revision that first knows this target. Undeclared targets keep 7.4.
pub fn ptx_version_for(target: &str) -> &'static str {
    match target {
        "sm_89" | "sm_90" | "sm_90a" | "sm_100" | "sm_120" => "8.0",
        _ => PTX_VERSION,
    }
}

/// A tiny PTX program being built up line by line.
pub struct Ptx {
    out: String,
}

impl Ptx {
    pub fn new(target: &str) -> Self {
        let mut out = String::new();
        out.push_str(&format!(".version {}\n", ptx_version_for(target)));
        out.push_str(&format!(".target {}\n", target));
        out.push_str(".address_size 64\n\n");
        Ptx { out }
    }

    fn line(&mut self, s: &str) {
        self.out.push('\t');
        self.out.push_str(s);
        self.out.push('\n');
    }

    fn raw(&mut self, s: &str) {
        self.out.push_str(s);
    }

    pub fn finish(self) -> String {
        self.out
    }

    /// vector add:  c[i] = a[i] + b[i]
    ///
    /// params: (const float* a, const float* b, float* c, int n)
    pub fn vadd(target: &str, entry: &str) -> String {
        let mut p = Ptx::new(target);
        p.raw(&format!(
            ".visible .entry {}(\n\
             \t.param .u64 p_a,\n\
             \t.param .u64 p_b,\n\
             \t.param .u64 p_c,\n\
             \t.param .u32 p_n\n\
             )\n{{\n",
            entry
        ));
        p.raw(
            "\t.reg .pred\t%p<2>;\n\
             \t.reg .b32\t%r<8>;\n\
             \t.reg .b64\t%rd<10>;\n\
             \t.reg .f32\t%f<6>;\n\n",
        );
        // load kernel arguments
        p.line("ld.param.u64\t%rd1, [p_a];");
        p.line("ld.param.u64\t%rd2, [p_b];");
        p.line("ld.param.u64\t%rd3, [p_c];");
        p.line("ld.param.u32\t%r1, [p_n];");
        // i = blockIdx.x * blockDim.x + threadIdx.x
        p.line("mov.u32\t%r2, %ctaid.x;");
        p.line("mov.u32\t%r3, %ntid.x;");
        p.line("mul.lo.s32\t%r4, %r2, %r3;");
        p.line("mov.u32\t%r5, %tid.x;");
        p.line("add.s32\t%r2, %r4, %r5;");
        // if (i >= n) return;
        p.line("setp.ge.s32\t%p1, %r2, %r1;");
        p.line(&format!("@%p1 bra\t${}_done;", entry));
        // byte offset
        p.line("mul.wide.s32\t%rd4, %r2, 4;");
        // c[i] = a[i] + b[i]
        p.line("add.s64\t%rd5, %rd1, %rd4;");
        p.line("ld.global.f32\t%f1, [%rd5];");
        p.line("add.s64\t%rd6, %rd2, %rd4;");
        p.line("ld.global.f32\t%f2, [%rd6];");
        p.line("add.f32\t%f3, %f1, %f2;");
        p.line("add.s64\t%rd7, %rd3, %rd4;");
        p.line("st.global.f32\t[%rd7], %f3;");
        p.raw(&format!("${}_done:\n\tret;\n}}\n", entry));
        p.finish()
    }

    /// scalar scale:  a[i] = a[i] * s
    ///
    /// params: (float* a, float s, int n)
    pub fn scale(target: &str, entry: &str) -> String {
        let mut p = Ptx::new(target);
        p.raw(&format!(
            ".visible .entry {}(\n\
             \t.param .u64 p_a,\n\
             \t.param .f32 p_s,\n\
             \t.param .u32 p_n\n\
             )\n{{\n",
            entry
        ));
        p.raw(
            "\t.reg .pred\t%p<2>;\n\
             \t.reg .b32\t%r<8>;\n\
             \t.reg .b64\t%rd<6>;\n\
             \t.reg .f32\t%f<4>;\n\n",
        );
        p.line("ld.param.u64\t%rd1, [p_a];");
        p.line("ld.param.f32\t%f1, [p_s];");
        p.line("ld.param.u32\t%r1, [p_n];");
        p.line("mov.u32\t%r2, %ctaid.x;");
        p.line("mov.u32\t%r3, %ntid.x;");
        p.line("mul.lo.s32\t%r4, %r2, %r3;");
        p.line("mov.u32\t%r5, %tid.x;");
        p.line("add.s32\t%r2, %r4, %r5;");
        p.line("setp.ge.s32\t%p1, %r2, %r1;");
        p.line(&format!("@%p1 bra\t${}_done;", entry));
        p.line("mul.wide.s32\t%rd2, %r2, 4;");
        p.line("add.s64\t%rd3, %rd1, %rd2;");
        p.line("ld.global.f32\t%f2, [%rd3];");
        p.line("mul.f32\t%f3, %f2, %f1;");
        p.line("st.global.f32\t[%rd3], %f3;");
        p.raw(&format!("${}_done:\n\tret;\n}}\n", entry));
        p.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vadd_has_required_directives() {
        let s = Ptx::vadd("sm_80", "vadd");
        assert!(s.starts_with(".version 7.4\n"));
        assert!(s.contains(".target sm_80"));
        assert!(s.contains(".address_size 64"));
        assert!(s.contains(".visible .entry vadd("));
        assert!(s.contains("ld.param.u64\t%rd1, [p_a];"));
        assert!(s.contains("st.global.f32"));
        assert!(s.ends_with("}\n"));
    }

    #[test]
    fn scale_emits_f32_param() {
        let s = Ptx::scale("sm_35", "scale");
        assert!(s.contains(".target sm_35"));
        assert!(s.contains(".param .f32 p_s,"));
        assert!(s.contains("mul.f32"));
    }

    #[test]
    fn no_external_toolchain_referenced() {
        // guard: we must never emit vendor toolchain calls
        let s = Ptx::vadd("sm_80", "k");
        for bad in ["nvcc", "cicc", "ptxas", "llvm", "clang"] {
            assert!(!s.contains(bad));
        }
    }
}
