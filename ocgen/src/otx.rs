//! `.otx` — OpenCUDA Target eXecutable, our own textual ISA (v1).
//!
//! `.otx` is the source-of-record. PTX is one *optional* backend: the NVIDIA
//! driver only accepts PTX/SASS, so `otx → PTX` keeps `.otx` portable while
//! allowing execution on real hardware today. A native SASS backend can be
//! added later without changing any `.otx` file.
//!
//! Design goals:
//!   * small, line-oriented, trivially parseable (no C/C++ lexer, no LLVM)
//!   * explicit types on every register — no inference, no surprises
//!   * stable across vendors: nothing PTX-specific leaks into the syntax
//!
//! Grammar (v1):
//!   .otx 1
//!   .arch sm_80
//!   .entry NAME
//!   .param NAME TYPE          (u32|u64|f32)
//!   .reg   NAME TYPE
//!   .pred  NAME
//!   ---
//!   tidx            -> d          d = blockIdx.x*blockDim.x + threadIdx.x
//!   cmp.ge a, b     -> p
//!   branch.if p, LABEL
//!   mul.wide a, IMM -> d          s32 * imm -> s64
//!   add.ptr  base, off -> d
//!   load.f32 ptr    -> d
//!   store.f32 ptr, val
//!   add.f32  a, b   -> d
//!   mul.f32  a, b   -> d
//!   label NAME
//!   ret

use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ty {
    U32,
    U64,
    F32,
}

impl Ty {
    fn parse(s: &str) -> Option<Ty> {
        match s {
            "u32" => Some(Ty::U32),
            "u64" => Some(Ty::U64),
            "f32" => Some(Ty::F32),
            _ => None,
        }
    }
    fn ptx(&self) -> &'static str {
        match self {
            Ty::U32 => "r",
            Ty::U64 => "rd",
            Ty::F32 => "f",
        }
    }
}

#[derive(Debug, Clone)]
pub enum Instr {
    Tidx { dst: String },
    CmpGe { a: String, b: String, p: String },
    BranchIf { p: String, label: String },
    MulWide { src: String, imm: i64, dst: String },
    AddPtr { base: String, off: String, dst: String },
    LoadF32 { ptr: String, dst: String },
    StoreF32 { ptr: String, val: String },
    AddF32 { a: String, b: String, dst: String },
    MulF32 { a: String, b: String, dst: String },
    Label(String),
    Ret,
}

#[derive(Debug, Default)]
pub struct Program {
    pub arch: String,
    pub entry: String,
    pub params: Vec<(String, Ty)>,
    pub regs: Vec<(String, Ty)>,
    pub preds: Vec<String>,
    pub body: Vec<Instr>,
}

#[derive(Debug)]
pub struct ParseError {
    pub line: usize,
    pub msg: String,
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, ".otx line {}: {}", self.line, self.msg)
    }
}
impl std::error::Error for ParseError {}

fn strip_comment(s: &str) -> &str {
    match s.find('#') {
        Some(i) => &s[..i],
        None => s,
    }
}

/// Split `lhs -> rhs` returning trimmed parts.
fn arrow(line: &str) -> (String, Option<String>) {
    match line.split_once("->") {
        Some((l, r)) => (l.trim().to_string(), Some(r.trim().to_string())),
        None => (line.trim().to_string(), None),
    }
}

pub fn parse(text: &str) -> Result<Program, ParseError> {
    let mut p = Program::default();
    for (i, raw) in text.lines().enumerate() {
        let line = strip_comment(raw).trim();
        if line.is_empty() || line == "---" || line == "{" || line == "}" {
            continue;
        }
        let ln = i + 1;
        if let Some(rest) = line.strip_prefix('.') {
            let parts: Vec<&str> = rest.split_whitespace().collect();
            match parts.first().copied() {
                Some("otx") => {
                    if parts.get(1) != Some(&"1") {
                        return Err(ParseError { line: ln, msg: "unsupported .otx version".into() });
                    }
                }
                Some("arch") => {
                    p.arch = parts.get(1).ok_or(ParseError { line: ln, msg: "missing arch".into() })?.to_string();
                }
                Some("entry") => {
                    p.entry = parts.get(1).ok_or(ParseError { line: ln, msg: "missing entry name".into() })?.to_string();
                }
                Some("param") | Some("reg") => {
                    let ty = parts.get(2).and_then(|s| Ty::parse(s)).ok_or(ParseError {
                        line: ln,
                        msg: "expected type u32|u64|f32".into(),
                    })?;
                    let name = parts.get(1).ok_or(ParseError { line: ln, msg: "missing name".into() })?.to_string();
                    if parts[0] == "param" {
                        p.params.push((name, ty));
                    } else {
                        p.regs.push((name, ty));
                    }
                }
                Some("pred") => {
                    p.preds.push(parts.get(1).ok_or(ParseError { line: ln, msg: "missing pred name".into() })?.to_string());
                }
                _ => return Err(ParseError { line: ln, msg: format!("unknown directive '.{}'", parts.first().unwrap_or(&"")) }),
            }
            continue;
        }

        let (lhs, rhs) = arrow(line);
        let op_parts: Vec<&str> = lhs.split_whitespace().collect();
        let op = op_parts.first().copied().unwrap_or("");
        let args: Vec<String> = op_parts[1..]
            .join(" ")
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();

        let need = |n: usize| -> Result<(), ParseError> {
            if args.len() < n {
                Err(ParseError { line: ln, msg: format!("{op} needs {n} operand(s)") })
            } else {
                Ok(())
            }
        };
        let dst = |r: &Option<String>| -> Result<String, ParseError> {
            r.clone().ok_or(ParseError { line: ln, msg: format!("{op} needs a '-> dst'") })
        };

        let ins = match op {
            "tidx" => { need(0)?; Instr::Tidx { dst: dst(&rhs)? } }
            "cmp.ge" => { need(2)?; Instr::CmpGe { a: args[0].clone(), b: args[1].clone(), p: dst(&rhs)? } }
            "branch.if" => {
                need(2)?;
                Instr::BranchIf { p: args[0].clone(), label: args[1].clone() }
            }
            "mul.wide" => {
                need(2)?;
                let imm: i64 = args[1].parse().map_err(|_| ParseError { line: ln, msg: "immediate must be an integer".into() })?;
                Instr::MulWide { src: args[0].clone(), imm, dst: dst(&rhs)? }
            }
            "add.ptr" => { need(2)?; Instr::AddPtr { base: args[0].clone(), off: args[1].clone(), dst: dst(&rhs)? } }
            "load.f32" => { need(1)?; Instr::LoadF32 { ptr: args[0].clone(), dst: dst(&rhs)? } }
            "store.f32" => { need(2)?; Instr::StoreF32 { ptr: args[0].clone(), val: args[1].clone() } }
            "add.f32" => { need(2)?; Instr::AddF32 { a: args[0].clone(), b: args[1].clone(), dst: dst(&rhs)? } }
            "mul.f32" => { need(2)?; Instr::MulF32 { a: args[0].clone(), b: args[1].clone(), dst: dst(&rhs)? } }
            "label" => { need(1)?; Instr::Label(args[0].clone()) }
            "ret" => Instr::Ret,
            other => return Err(ParseError { line: ln, msg: format!("unknown instruction '{other}'") }),
        };
        p.body.push(ins);
    }
    if p.entry.is_empty() {
        return Err(ParseError { line: 0, msg: "no .entry declared".into() });
    }
    if p.arch.is_empty() {
        p.arch = "sm_80".into();
    }
    Ok(p)
}

// ---------------------------------------------------------------------------
// PTX backend
// ---------------------------------------------------------------------------
fn ptx_ty(t: Ty) -> &'static str {
    match t {
        Ty::U32 => "u32",
        Ty::U64 => "u64",
        Ty::F32 => "f32",
    }
}

/// Translate a parsed `.otx` program into PTX text.
pub fn to_ptx(p: &Program) -> String {
    // assign PTX register numbers per type class
    let mut counters: BTreeMap<&'static str, u32> = BTreeMap::new();
    let mut name_to_ptx: BTreeMap<String, String> = BTreeMap::new();
    let mut alloc = |t: Ty, name: &str, map: &mut BTreeMap<String, String>,
                     counters: &mut BTreeMap<&'static str, u32>| {
        let k = t.ptx();
        let n = counters.entry(k).or_insert(0);
        let reg = format!("%{}{}", k, *n);
        *n += 1;
        map.insert(name.to_string(), reg.clone());
        reg
    };

    // params first (so they are %rd0.. / %r0.. in declaration order)
    for (n, t) in &p.params {
        alloc(*t, n, &mut name_to_ptx, &mut counters);
    }
    for (n, t) in &p.regs {
        alloc(*t, n, &mut name_to_ptx, &mut counters);
    }
    // predicates
    let mut pmap: BTreeMap<String, String> = BTreeMap::new();
    for (i, pr) in p.preds.iter().enumerate() {
        pmap.insert(pr.clone(), format!("%p{}", i));
    }

    let r = |n: &str| -> String {
        name_to_ptx.get(n).cloned().unwrap_or_else(|| n.to_string())
    };
    let pr = |n: &str| -> String { pmap.get(n).cloned().unwrap_or_else(|| n.to_string()) };

    let mut s = String::new();
    s.push_str(&format!(".version {}\n", crate::PTX_VERSION));
    s.push_str(&format!(".target {}\n", p.arch));
    s.push_str(".address_size 64\n\n");

    // entry signature
    s.push_str(&format!(".visible .entry {}(", p.entry));
    for (i, (n, t)) in p.params.iter().enumerate() {
        if i > 0 {
            s.push_str(",");
        }
        s.push_str(&format!("\n\t.param .{} {}", ptx_ty(*t), n));
    }
    s.push_str("\n)\n{\n");

    // register declarations
    let mut decl: BTreeMap<&'static str, u32> = BTreeMap::new();
    for (n, t) in p.params.iter().chain(p.regs.iter()) {
        let _ = n;
        *decl.entry(t.ptx()).or_insert(0) += 1;
    }

    // PTX forbids special registers (%ntid.x, %tid.x) as direct operands, so a
    // scratch .b32 register is needed to shuttle them into arithmetic.
    let scratch = if p.body.iter().any(|i| matches!(i, Instr::Tidx { .. })) {
        let n = *decl.entry("r").or_insert(0);
        *decl.entry("r").or_insert(0) += 1;
        Some(format!("%r{}", n))
    } else {
        None
    };
    if !p.preds.is_empty() {
        s.push_str(&format!("\t.reg .pred\t%p<{}>;\n", p.preds.len()));
    }
    for (k, n) in &decl {
        let ty = match *k {
            "rd" => "b64",
            "f" => "f32",
            _ => "b32",
        };
        s.push_str(&format!("\t.reg .{}\t%{}<{}>;\n", ty, k, n));
    }
    s.push('\n');

    // load params into their registers
    for (n, t) in &p.params {
        let reg = r(n);
        s.push_str(&format!("\tld.param.{}\t{}, [{}];\n", ptx_ty(*t), reg, n));
    }
    if !p.params.is_empty() {
        s.push('\n');
    }

    for ins in &p.body {
        match ins {
            Instr::Tidx { dst } => {
                let d = r(dst);
                let sc = scratch.clone().unwrap_or_else(|| d.clone());
                s.push_str(&format!("// global thread id = blockIdx.x*blockDim.x + threadIdx.x\n"));
                s.push_str(&format!("\tmov.u32\t{}, %ctaid.x;\n", d));
                s.push_str(&format!("\tmov.u32\t{}, %ntid.x;\n", sc));
                s.push_str(&format!("\tmul.lo.s32\t{}, {}, {};\n", d, d, sc));
                s.push_str(&format!("\tmov.u32\t{}, %tid.x;\n", sc));
                s.push_str(&format!("\tadd.s32\t{}, {}, {};\n", d, d, sc));
            }
            Instr::CmpGe { a, b, p } => {
                s.push_str(&format!("\tsetp.ge.s32\t{}, {}, {};\n", pr(p), r(a), r(b)));
            }
            Instr::BranchIf { p, label } => {
                s.push_str(&format!("\t@{} bra\t$L_{};\n", pr(p), label));
            }
            Instr::MulWide { src, imm, dst } => {
                s.push_str(&format!("\tmul.wide.s32\t{}, {}, {};\n", r(dst), r(src), imm));
            }
            Instr::AddPtr { base, off, dst } => {
                s.push_str(&format!("\tadd.s64\t{}, {}, {};\n", r(dst), r(base), r(off)));
            }
            Instr::LoadF32 { ptr, dst } => {
                s.push_str(&format!("\tld.global.f32\t{}, [{}];\n", r(dst), r(ptr)));
            }
            Instr::StoreF32 { ptr, val } => {
                s.push_str(&format!("\tst.global.f32\t[{}], {};\n", r(ptr), r(val)));
            }
            Instr::AddF32 { a, b, dst } => {
                s.push_str(&format!("\tadd.f32\t{}, {}, {};\n", r(dst), r(a), r(b)));
            }
            Instr::MulF32 { a, b, dst } => {
                s.push_str(&format!("\tmul.f32\t{}, {}, {};\n", r(dst), r(a), r(b)));
            }
            Instr::Label(l) => {
                s.push_str(&format!("$L_{}:\n", l));
            }
            Instr::Ret => {
                s.push_str("\tret;\n");
            }
        }
    }
    s.push_str("}\n");
    s
}

pub const VADD_OTX: &str = "\
.otx 1
.arch sm_80
.entry vadd
.param a u64
.param b u64
.param c u64
.param n u32
.reg i1 u32
.reg o1 u64
.reg o2 u64
.reg f1 f32
.reg f2 f32
.reg f3 f32
.pred p1
---
tidx            -> i1
cmp.ge i1, n    -> p1
branch.if p1, done
mul.wide i1, 4  -> o1
add.ptr a, o1   -> o2
load.f32 o2     -> f1
add.ptr b, o1   -> o2
load.f32 o2     -> f2
add.f32 f1, f2  -> f3
add.ptr c, o1   -> o2
store.f32 o2, f3
label done
ret
";

pub const SCALE_OTX: &str = "\
.otx 1
.arch sm_80
.entry scale
.param a u64
.param s f32
.param n u32
.reg i1 u32
.reg o1 u64
.reg o2 u64
.reg f1 f32
.reg f2 f32
.pred p1
---
tidx            -> i1
cmp.ge i1, n    -> p1
branch.if p1, done
mul.wide i1, 4  -> o1
add.ptr a, o1   -> o2
load.f32 o2     -> f1
mul.f32 f1, s   -> f2
store.f32 o2, f2
label done
ret
";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_vadd() {
        let p = parse(VADD_OTX).expect("parse");
        assert_eq!(p.entry, "vadd");
        assert_eq!(p.arch, "sm_80");
        assert_eq!(p.params.len(), 4);
        assert!(p.body.len() >= 10);
    }

    #[test]
    fn vadd_to_ptx_roundtrip() {
        let p = parse(VADD_OTX).expect("parse");
        let ptx = to_ptx(&p);
        assert!(ptx.contains(".target sm_80"));
        assert!(ptx.contains(".visible .entry vadd("));
        assert!(ptx.contains("ld.param.u64"));
        assert!(ptx.contains("st.global.f32"));
        assert!(ptx.contains("ret;"));
        // no vendor toolchain references
        for bad in ["nvcc", "cicc", "clang", "llvm"] {
            assert!(!ptx.contains(bad));
        }
    }

    #[test]
    fn scale_to_ptx() {
        let p = parse(SCALE_OTX).expect("parse");
        let ptx = to_ptx(&p);
        assert!(ptx.contains("mul.f32"));
        assert!(ptx.contains(".param .f32 s"));
    }

    #[test]
    fn rejects_bad_op() {
        let bad = ".otx 1\n.entry k\n---\nfrobnicate\n";
        assert!(parse(bad).is_err());
    }
}
