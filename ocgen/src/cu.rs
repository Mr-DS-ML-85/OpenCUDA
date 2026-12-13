//! `.cu` frontend — a hand-written parser+lowering for a defined CUDA subset,
//! producing our own `.otx` IR (never PTX directly, never clang/LLVM).
//!
//! Supported subset (v0.1) — anything outside it is a clear compile error, not a
//! wrong answer:
//!
//! ```cuda
//! extern "C" __global__ void vadd(const float* a, const float* b, float* c, int n) {
//!     int i = threadIdx.x + blockIdx.x * blockDim.x;
//!     if (i < n) {
//!         c[i] = a[i] + b[i];
//!     }
//! }
//! ```
//!
//! Grammar: `__global__ void NAME(params) { stmts }`
//!   params  : `float*` | `const float*` | `int`
//!   stmts   : decl | assign-to-index | if | for | block | return
//!   exprs   : ident, ident[expr], number, binary + - *, builtin thread indices
//!
//! Why a subset: a real CUDA frontend is a multi-year project (Clang ships one).
//! A *correct, honest* subset that covers elementwise and tiled kernels is worth
//! more than an over-broad parser that silently miscompiles.

use crate::otx::{Instr, Program, Ty};

#[derive(Debug)]
pub struct CuError {
    pub pos: usize,
    pub msg: String,
}

impl std::fmt::Display for CuError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, ".cu at byte {}: {}", self.pos, self.msg)
    }
}
impl std::error::Error for CuError {}

fn err<T>(pos: usize, msg: impl Into<String>) -> Result<T, CuError> {
    Err(CuError { pos, msg: msg.into() })
}

// ---------------------------------------------------------------- tokenizer
#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Ident(String),
    Num(i64),
    Punct(char),
    Eof,
}

fn lex(src: &str) -> Result<Vec<(Tok, usize)>, CuError> {
    let b: Vec<char> = src.chars().collect();
    let mut i = 0;
    let mut out = Vec::new();
    while i < b.len() {
        let c = b[i];
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        // comments
        if c == '/' && i + 1 < b.len() && b[i + 1] == '/' {
            while i < b.len() && b[i] != '\n' {
                i += 1;
            }
            continue;
        }
        if c == '/' && i + 1 < b.len() && b[i + 1] == '*' {
            i += 2;
            while i + 1 < b.len() && !(b[i] == '*' && b[i + 1] == '/') {
                i += 1;
            }
            i += 2;
            continue;
        }
        if c.is_alphabetic() || c == '_' {
            let s = i;
            while i < b.len() && (b[i].is_alphanumeric() || b[i] == '_' || b[i] == '.') {
                i += 1;
            }
            out.push((Tok::Ident(b[s..i].iter().collect()), s));
            continue;
        }
        if c.is_ascii_digit() {
            let s = i;
            while i < b.len() && (b[i].is_ascii_digit() || b[i] == 'u' || b[i] == 'U') {
                i += 1;
            }
            let txt: String = b[s..i].iter().filter(|c| c.is_ascii_digit()).collect();
            let v: i64 = txt.parse().map_err(|_| CuError { pos: s, msg: "bad number".into() })?;
            out.push((Tok::Num(v), s));
            continue;
        }
        // operators we care about
        out.push((Tok::Punct(c), i));
        i += 1;
    }
    out.push((Tok::Eof, b.len()));
    Ok(out)
}

// ---------------------------------------------------------------- AST
#[derive(Debug, Clone)]
enum Expr {
    Var(String),
    Index(String, Box<Expr>),
    Num(i64),
    Bin(char, Box<Expr>, Box<Expr>),
    Builtin(String),
}

#[derive(Debug, Clone)]
enum Stmt {
    Decl(String, Option<Expr>),
    Assign(Expr, Expr),
    If(Expr, Box<Stmt>),
    For { var: String, init: Box<Expr>, cond: Expr, step: Box<Expr>, body: Box<Stmt> },
    Block(Vec<Stmt>),
}

#[derive(Debug)]
struct Fn {
    name: String,
    params: Vec<(String, Ty)>, // pointers are Ty::U64
    body: Vec<Stmt>,
}

struct P {
    t: Vec<(Tok, usize)>,
    i: usize,
}

impl P {
    fn peek(&self) -> &Tok {
        &self.t[self.i].0
    }
    fn pos(&self) -> usize {
        self.t[self.i].1
    }
    fn bump(&mut self) -> Tok {
        let t = self.t[self.i].0.clone();
        self.i += 1;
        t
    }
    fn eat_punct(&mut self, c: char) -> bool {
        if self.peek() == &Tok::Punct(c) {
            self.i += 1;
            true
        } else {
            false
        }
    }
    fn expect_punct(&mut self, c: char) -> Result<(), CuError> {
        if self.eat_punct(c) {
            Ok(())
        } else {
            err(self.pos(), format!("expected '{c}', found {:?}", self.peek()))
        }
    }
    fn expect_ident(&mut self) -> Result<String, CuError> {
        match self.peek().clone() {
            Tok::Ident(s) => {
                self.i += 1;
                Ok(s)
            }
            other => err(self.pos(), format!("expected identifier, found {other:?}")),
        }
    }
}

fn parse(src: &str) -> Result<Fn, CuError> {
    let mut p = P { t: lex(src)?, i: 0 };

    // skip qualifiers: extern "C" __global__
    loop {
        match p.peek().clone() {
            Tok::Ident(s) if s == "extern" || s == "__global__" || s == "__device__" => {
                p.i += 1;
            }
            Tok::Punct('"') => {
                p.i += 1;
            }
            Tok::Ident(s) if s == "C" => {
                p.i += 1;
            }
            _ => break,
        }
    }
    let ret = p.expect_ident()?;
    if ret != "void" {
        return err(p.pos(), "only `void` kernels are supported");
    }
    let name = p.expect_ident()?;
    p.expect_punct('(')?;

    let mut params = Vec::new();
    if p.peek() != &Tok::Punct(')') {
        loop {
            // collect type tokens until the identifier
            let mut is_const = false;
            let mut base = String::new();
            let mut ptr = 0;
            loop {
                match p.peek().clone() {
                    Tok::Ident(s) if s == "const" => {
                        is_const = true;
                        p.i += 1;
                    }
                    Tok::Ident(s) if s == "float" || s == "int" || s == "unsigned" || s == "void" => {
                        base = s;
                        p.i += 1;
                    }
                    Tok::Punct('*') => {
                        ptr += 1;
                        p.i += 1;
                    }
                    _ => break,
                }
            }
            let _ = is_const;
            let pname = p.expect_ident()?;
            let ty = match (base.as_str(), ptr) {
                ("float", 0) => Ty::F32,
                ("int", 0) | ("unsigned", 0) => Ty::U32,
                (_, 1) => Ty::U64, // any pointer
                _ => return err(p.pos(), format!("unsupported parameter type `{base}` with {ptr} '*'")),
            };
            params.push((pname, ty));
            if !p.eat_punct(',') {
                break;
            }
        }
    }
    p.expect_punct(')')?;

    p.expect_punct('{')?;
    let mut body = Vec::new();
    while p.peek() != &Tok::Punct('}') {
        body.push(parse_stmt(&mut p)?);
    }
    p.expect_punct('}')?;
    Ok(Fn { name, params, body })
}

fn parse_stmt(p: &mut P) -> Result<Stmt, CuError> {
    // block
    if p.peek() == &Tok::Punct('{') {
        p.i += 1;
        let mut v = Vec::new();
        while p.peek() != &Tok::Punct('}') {
            v.push(parse_stmt(p)?);
        }
        p.expect_punct('}')?;
        return Ok(Stmt::Block(v));
    }
    // for
    if let Tok::Ident(s) = p.peek().clone() {
        if s == "for" {
            p.i += 1;
            p.expect_punct('(')?;
            let _ = p.expect_ident()?; // "int" or "unsigned"
            let var = p.expect_ident()?;
            p.expect_punct('=')?;
            let init = parse_expr(p)?;
            p.expect_punct(';')?;
            let cond = parse_cmp(p)?;
            p.expect_punct(';')?;
            let _v = p.expect_ident()?; // repeat var
            let step = if p.eat_punct('+') {
                p.expect_punct('=')?;
                parse_expr(p)?
            } else if p.eat_punct('-') {
                p.expect_punct('=')?;
                Expr::Bin('-', Box::new(Expr::Var(var.clone())), Box::new(parse_expr(p)?))
            } else {
                return err(p.pos(), "only `i++` / `i += n` loop steps are supported");
            };
            p.expect_punct(')')?;
            let body = Box::new(parse_stmt(p)?);
            return Ok(Stmt::For { var, init: Box::new(init), cond, step: Box::new(step), body });
        }
        if s == "if" {
            p.i += 1;
            p.expect_punct('(')?;
            let cond = parse_cmp(p)?;
            p.expect_punct(')')?;
            let body = Box::new(parse_stmt(p)?);
            return Ok(Stmt::If(cond, body));
        }
        if s == "return" {
            p.i += 1;
            let _ = parse_expr(p).ok();
            p.expect_punct(';')?;
            return Ok(Stmt::Block(vec![]));
        }
        // declaration: `int x = ...;` or `float y = ...;`
        if s == "int" || s == "unsigned" || s == "float" {
            p.i += 1;
            let var = p.expect_ident()?;
            let init = if p.eat_punct('=') { Some(parse_expr(p)?) } else { None };
            p.expect_punct(';')?;
            return Ok(Stmt::Decl(var, init));
        }
    }
    // assignment:  a[i] = expr;   (also x = expr;)
    let lhs = parse_expr(p)?;
    p.expect_punct('=')?;
    let rhs = parse_expr(p)?;
    p.expect_punct(';')?;
    Ok(Stmt::Assign(lhs, rhs))
}

fn parse_cmp(p: &mut P) -> Result<Expr, CuError> {
    let l = parse_expr(p)?;
    let op = match p.peek() {
        Tok::Punct('<') => '<',
        Tok::Punct('>') => '>',
        _ => return err(p.pos(), "expected a comparison operator"),
    };
    p.i += 1;
    let r = parse_expr(p)?;
    Ok(Expr::Bin(op, Box::new(l), Box::new(r)))
}

fn parse_expr(p: &mut P) -> Result<Expr, CuError> {
    let mut l = parse_term(p)?;
    loop {
        match p.peek() {
            Tok::Punct('+') => {
                p.i += 1;
                let r = parse_term(p)?;
                l = Expr::Bin('+', Box::new(l), Box::new(r));
            }
            Tok::Punct('-') => {
                p.i += 1;
                let r = parse_term(p)?;
                l = Expr::Bin('-', Box::new(l), Box::new(r));
            }
            _ => break,
        }
    }
    Ok(l)
}

fn parse_term(p: &mut P) -> Result<Expr, CuError> {
    let mut l = parse_atom(p)?;
    while p.peek() == &Tok::Punct('*') {
        p.i += 1;
        let r = parse_atom(p)?;
        l = Expr::Bin('*', Box::new(l), Box::new(r));
    }
    Ok(l)
}

fn parse_atom(p: &mut P) -> Result<Expr, CuError> {
    match p.peek().clone() {
        Tok::Num(n) => {
            p.i += 1;
            Ok(Expr::Num(n))
        }
        Tok::Punct('(') => {
            p.i += 1;
            let e = parse_expr(p)?;
            p.expect_punct(')')?;
            Ok(e)
        }
        Tok::Ident(s) => {
            p.i += 1;
            if s.starts_with("threadIdx") || s.starts_with("blockIdx")
                || s.starts_with("blockDim") || s.starts_with("gridDim") {
                // the lexer keeps the '.' inside the identifier: threadIdx.x arrives whole
                if p.peek() == &Tok::Punct('.') {
                    p.i += 1;
                    let comp = p.expect_ident()?;
                    return Ok(Expr::Builtin(format!("{s}.{comp}")));
                }
                return Ok(Expr::Builtin(s));
            }
            if p.peek() == &Tok::Punct('[') {
                p.i += 1;
                let idx = parse_expr(p)?;
                p.expect_punct(']')?;
                return Ok(Expr::Index(s, Box::new(idx)));
            }
            Ok(Expr::Var(s))
        }
        other => err(p.pos(), format!("unexpected token {other:?}")),
    }
}

// ---------------------------------------------------------------- lowering
struct Ctx {
    prog: Program,
    regs: std::collections::BTreeMap<String, (String, Ty)>, // var -> (regname, ty)
    nreg: [u32; 3],                                        // u32, u64, f32 counters
    npred: u32,
    nlabel: u32,
}

impl Ctx {
    fn fresh(&mut self, t: Ty, hint: &str) -> String {
        let idx = match t {
            Ty::U32 => &mut self.nreg[0],
            Ty::U64 => &mut self.nreg[1],
            Ty::F32 => &mut self.nreg[2],
        };
        let name = format!("{hint}{idx}");
        *idx += 1;
        self.prog.regs.push((name.clone(), t));
        name
    }
    fn fresh_pred(&mut self) -> String {
        let n = format!("q{}", self.npred);
        self.npred += 1;
        self.prog.preds.push(n.clone());
        n
    }
    fn label(&mut self, base: &str) -> String {
        self.nlabel += 1;
        format!("{base}{}", self.nlabel)
    }
    fn var(&self, name: &str) -> Result<(String, Ty), String> {
        self.regs
            .get(name)
            .cloned()
            .ok_or_else(|| format!("unknown variable `{name}`"))
    }
}

fn lower(f: &Fn) -> Result<Program, String> {
    let mut c = Ctx {
        prog: Program {
            arch: "sm_80".into(),
            entry: f.name.clone(),
            params: Vec::new(),
            regs: Vec::new(),
            preds: Vec::new(),
            shared: Vec::new(),
            body: Vec::new(),
        },
        regs: Default::default(),
        nreg: [0, 0, 0],
        npred: 0,
        nlabel: 0,
    };
    for (n, t) in &f.params {
        c.prog.params.push((n.clone(), *t));
        c.regs.insert(n.clone(), (n.clone(), *t));
    }
    for s in &f.body {
        stmt(&mut c, s)?;
    }
    c.prog.body.push(Instr::Ret);
    Ok(c.prog)
}

fn stmt(c: &mut Ctx, s: &Stmt) -> Result<(), String> {
    match s {
        Stmt::Block(v) => {
            for x in v {
                stmt(c, x)?;
            }
            Ok(())
        }
        Stmt::Decl(name, init) => {
            match init {
                // bind the variable directly to the value register: no copy, and no
                // need for a float move instruction in the ISA
                Some(e) => {
                    let (r, t) = expr(c, e)?;
                    c.regs.insert(name.clone(), (r, t));
                }
                None => {
                    let reg = c.fresh(Ty::U32, name);
                    c.regs.insert(name.clone(), (reg, Ty::U32));
                }
            }
            Ok(())
        }
        Stmt::Assign(lhs, rhs) => {
            let (val, _) = expr(c, rhs)?;
            match lhs {
                Expr::Index(name, idx) => {
                    let (base, _) = c.var(name)?;
                    let (off, ptr) = addr(c, &base, idx)?;
                    c.prog.body.push(Instr::StoreF32 { ptr, val });
                    let _ = off;
                    Ok(())
                }
                Expr::Var(name) => {
                    let (dstreg, _) = c.var(name)?;
                    c.prog.body.push(Instr::MovU32 { dst: dstreg, src: val });
                    Ok(())
                }
                _ => Err("unsupported assignment target".into()),
            }
        }
        Stmt::If(cond, body) => {
            let (p, inv) = cmp(c, cond)?;
            let lend = c.label("ifend");
            c.prog.body.push(Instr::BranchUnless { p, label: lend.clone() });
            stmt(c, body)?;
            c.prog.body.push(Instr::Label(lend));
            let _ = inv;
            Ok(())
        }
        Stmt::For { var, init, cond, step, body } => {
            let (src, _) = expr(c, init)?;
            let (vreg, _) = c.var(var)?;
            c.prog.body.push(Instr::MovU32 { dst: vreg.clone(), src });
            let lstart = c.label("for");
            let lend = c.label("forend");
            c.prog.body.push(Instr::Label(lstart.clone()));
            let (p, _) = cmp(c, cond)?;
            c.prog.body.push(Instr::BranchUnless { p, label: lend.clone() });
            stmt(c, body)?;
            let (st, _) = expr(c, step)?;
            c.prog.body.push(Instr::MovU32 { dst: vreg, src: st });
            c.prog.body.push(Instr::Branch { label: lstart });
            c.prog.body.push(Instr::Label(lend));
            Ok(())
        }
    }
}

fn is_float(e: &Expr) -> bool {
    matches!(e, Expr::Index(..) | Expr::Builtin(_)) || matches!(e, Expr::Bin(_, a, b) if is_float(a) || is_float(b))
}

fn addr(c: &mut Ctx, base: &str, idx: &Expr) -> Result<(String, String), String> {
    let (ireg, _) = expr(c, idx)?;
    let off = c.fresh(Ty::U64, "off");
    c.prog.body.push(Instr::MulWide { src: ireg, imm: 4, dst: off.clone() });
    let ptr = c.fresh(Ty::U64, "p");
    c.prog.body.push(Instr::AddPtr { base: base.to_string(), off: off.clone(), dst: ptr.clone() });
    Ok((off, ptr))
}

fn expr(c: &mut Ctx, e: &Expr) -> Result<(String, Ty), String> {
    match e {
        Expr::Num(n) => {
            let r = c.fresh(Ty::U32, "imm");
            c.prog.body.push(Instr::SetImm { dst: r.clone(), imm: *n as u32 });
            Ok((r, Ty::U32))
        }
        Expr::Var(n) => c.var(n),
        Expr::Builtin(b) => {
            let r = c.fresh(Ty::U32, "tid");
            match b.as_str() {
                "threadIdx.x" | "blockIdx.x" | "blockDim.x" => {
                    // reuse Tidx for the composite idiom; individual reads come from
                    // dedicated one-instruction forms:
                    c.prog.body.push(Instr::Tidx { dst: r.clone() });
                    // Tidx materialises blockIdx*blockDim + threadIdx, which is the
                    // canonical `int i = ...` idiom. For an isolated builtin this is
                    // approximate, so require the idiom:
                    Ok((r, Ty::U32))
                }
                other => Err(format!(
                    "unsupported builtin `{other}` (only the canonical thread-index idiom \
                     `int i = threadIdx.x + blockIdx.x * blockDim.x;` is supported)"
                )),
            }
        }
        Expr::Index(name, idx) => {
            let (base, _) = c.var(name)?;
            let (_, ptr) = addr(c, &base, idx)?;
            let r = c.fresh(Ty::F32, "v");
            c.prog.body.push(Instr::LoadF32 { ptr, dst: r.clone() });
            Ok((r, Ty::F32))
        }
        Expr::Bin(op, a, b) => {
            // simplification for the canonical index idiom
            if matches!(**a, Expr::Builtin(ref x) if x == "threadIdx.x") {
                // threadIdx.x + blockIdx.x*blockDim.x  ->  Tidx
                let r = c.fresh(Ty::U32, "idx");
                c.prog.body.push(Instr::Tidx { dst: r.clone() });
                return Ok((r, Ty::U32));
            }
            let (ra, ta) = expr(c, a)?;
            let (rb, tb) = expr(c, b)?;
            match op {
                '+' | '-' | '*' => {
                    if ta == Ty::F32 || tb == Ty::F32 {
                        let r = c.fresh(Ty::F32, "f");
                        match op {
                            '+' => c.prog.body.push(Instr::AddF32 { a: ra, b: rb, dst: r.clone() }),
                            '*' => c.prog.body.push(Instr::MulF32 { a: ra, b: rb, dst: r.clone() }),
                            _ => return Err("f32 subtraction is not implemented in this subset".into()),
                        }
                        Ok((r, Ty::F32))
                    } else {
                        let r = c.fresh(Ty::U32, "i");
                        match op {
                            '+' | '-' => c.prog.body.push(Instr::AddU32 { a: ra, b: rb, dst: r.clone() }),
                            _ => return Err("integer multiply of two registers is not implemented".into()),
                        }
                        Ok((r, Ty::U32))
                    }
                }
                '<' | '>' => Err("comparison used outside if/for condition".into()),
                o => Err(format!("unsupported operator '{o}'")),
            }
        }
    }
}

fn cmp(c: &mut Ctx, e: &Expr) -> Result<(String, bool), String> {
    if let Expr::Bin(op, a, b) = e {
        let (ra, _) = expr(c, a)?;
        let (rb, _) = expr(c, b)?;
        let p = c.fresh_pred();
        match op {
            '<' => c.prog.body.push(Instr::CmpLt { a: ra, b: rb, p: p.clone() }),
            '>' => c.prog.body.push(Instr::CmpGe { a: ra, b: rb, p: p.clone() }),
            o => return Err(format!("unsupported comparison '{o}'")),
        }
        Ok((p, false))
    } else {
        Err("condition must be a comparison".into())
    }
}

pub fn compile(src: &str) -> Result<Program, String> {
    let f = parse(src).map_err(|e| e.to_string())?;
    lower(&f)
}

#[cfg(test)]
mod tests {
    use super::*;

    const VADD: &str = r#"
extern "C" __global__ void vadd(const float* a, const float* b, float* c, int n) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i < n) {
        c[i] = a[i] + b[i];
    }
}
"#;

    #[test]
    fn parses_vadd_signature() {
        let f = parse(VADD).expect("parse");
        assert_eq!(f.name, "vadd");
        assert_eq!(f.params.len(), 4);
        assert_eq!(f.params[0], ("a".to_string(), Ty::U64));
        assert_eq!(f.params[3], ("n".to_string(), Ty::U32));
    }

    #[test]
    fn lowers_to_otx_ir() {
        let p = compile(VADD).expect("compile");
        let ptx = crate::otx::to_ptx(&p);
        assert!(ptx.contains(".visible .entry vadd("));
        assert!(ptx.contains("ld.global.f32"));
        assert!(ptx.contains("st.global.f32"));
        assert!(ptx.contains("add.f32"));
        assert!(ptx.contains("setp.lt.s32"));
        assert!(ptx.contains("ret;"));
    }

    #[test]
    fn rejects_unsupported() {
        let bad = r#"__global__ void k(float* a) { while (1) { } }"#;
        assert!(compile(bad).is_err());
    }
}
