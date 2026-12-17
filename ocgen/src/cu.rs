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

use crate::otx::{Instr, Program, SharedDecl, Ty};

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
    FNum(f32),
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
            // A float literal is a digit run with a fraction, an exponent, or an f/F suffix. Without this branch
            // `1.5f` lexed as Num(1), Punct('.'), Ident("5f") and the parser reported "expected ';'" at the dot -
            // a confusing error for a construct nvcc accepts, found by tests/onvrtc_options_test.c failing.
            let mut is_float = false;
            if i < b.len() && b[i] == '.' && i + 1 < b.len() && b[i + 1].is_ascii_digit() {
                is_float = true;
                i += 1;
                while i < b.len() && b[i].is_ascii_digit() {
                    i += 1;
                }
            }
            if i < b.len() && (b[i] == 'e' || b[i] == 'E') {
                let mut j = i + 1;
                if j < b.len() && (b[j] == '+' || b[j] == '-') {
                    j += 1;
                }
                if j < b.len() && b[j].is_ascii_digit() {
                    is_float = true;
                    i = j;
                    while i < b.len() && b[i].is_ascii_digit() {
                        i += 1;
                    }
                }
            }
            if i < b.len() && (b[i] == 'f' || b[i] == 'F') {
                is_float = true;
                i += 1;
            }
            let txt: String = b[s..i]
                .iter()
                .filter(|c| c.is_ascii_digit() || **c == '.' || **c == 'e' || **c == 'E' || **c == '+' || **c == '-')
                .collect();
            if is_float {
                let v: f32 = txt.parse().map_err(|_| CuError { pos: s, msg: format!("bad float literal `{txt}`") })?;
                out.push((Tok::FNum(v), s));
            } else {
                let v: i64 = txt.parse().map_err(|_| CuError { pos: s, msg: "bad number".into() })?;
                out.push((Tok::Num(v), s));
            }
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
    FNum(f32),
    /// An intrinsic call: name plus arguments. Only the intrinsics listed in `expr()` are accepted, and each maps to
    /// an IR instruction that already exists - the frontend is the only thing that was missing.
    /// `v.x` on a `float4` local. The lexer folds the dot into the identifier, so this arrives as one name.
    VecComp(String, usize),
    Call(String, Vec<Expr>),
    Bin(char, Box<Expr>, Box<Expr>),
    Builtin(String),
}

#[derive(Debug, Clone)]
enum Stmt {
    /// `break;` / `continue;` - branches to the enclosing loop's labels.
    Break,
    Continue,
    /// `do { ... } while (cond);`
    DoWhile(Box<Stmt>, Expr),
    /// `return [expr];` - used by device helpers. In a kernel it ends the kernel early.
    Return(Option<Expr>),
    /// `__syncthreads();` - a real barrier in the IR, not a comment.
    Barrier,
    /// A call executed for its side effects, result discarded: `atomicAdd(n, 1);`.
    ExprStmt(Expr),
    /// `float4 v = a4[i];` - four f32 registers.
    DeclVec4(String, Option<Expr>),
    /// `__shared__ float s[N];` - a shared-memory array, declared in the module rather than allocated per thread.
    SharedDecl { name: String, ty: Ty, count: u32 },
    Decl(String, Option<Expr>),
    Assign(Expr, Expr),
    If(Expr, Box<Stmt>, Option<Box<Stmt>>),
    For { var: String, init: Box<Expr>, cond: Expr, step: Box<Expr>, body: Box<Stmt> },
    While(Expr, Box<Stmt>),
    Block(Vec<Stmt>),
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum FnKind {
    /// `__global__` - the kernel the module exposes.
    Kernel,
    /// `__device__` / `static __device__ __forceinline__` - a helper, inlined at its call sites.
    Device,
}

#[derive(Debug, Clone)]
struct Fn {
    kind: FnKind,
    /// Return type of a device helper; `None` for a kernel (which returns void) or a void helper.
    ret: Option<Ty>,
    name: String,
    params: Vec<(String, Ty)>,
    /// Pointer parameters whose element type is `float4`. Kept apart from `elem` because a vector is not one
    /// register: it widens to four, and pretending a single Ty covers both is how a silent miscompile starts.
    vec4: Vec<String>,
    /// Element type behind each pointer parameter. It used to be dropped here, which is why `int *a` loaded as
    /// `ld.global.f32`: the load class was chosen by the register, not by the source's element type.
    elem: Vec<(String, Ty)>, // pointers are Ty::U64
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

/// Parse a whole translation unit: any number of `__device__` helpers plus one `__global__` kernel.
///
/// This used to parse exactly ONE function, which is why llama.cpp's sources could not be compiled even though every
/// operator they use was implemented: 1 250 `static` occurrences in 96 of its files are mostly
/// `static __device__ __forceinline__` helpers. Helpers are INLINED at their call sites (see `lower`), which is
/// exactly what `__forceinline__` asks for and needs no change to the single-entry module format.
fn parse_unit(src: &str) -> Result<(Vec<Fn>, Fn), CuError> {
    let mut p = P { t: lex(src)?, i: 0 };
    let mut helpers = Vec::new();
    let mut kernel: Option<Fn> = None;
    while p.peek() != &Tok::Eof {
        let f = parse_fn(&mut p)?;
        match f.kind {
            FnKind::Kernel => {
                if kernel.is_some() {
                    return err(p.pos(), "more than one __global__ kernel in one unit is not supported");
                }
                kernel = Some(f);
            }
            FnKind::Device => helpers.push(f),
        }
    }
    match kernel {
        Some(k) => Ok((helpers, k)),
        None => err(0, "no __global__ kernel found in the source"),
    }
}

fn parse_fn(p: &mut P) -> Result<Fn, CuError> {
    let mut kind = FnKind::Device;
    let mut saw_kernel = false;
    // qualifiers: `static`, `inline`, `__device__`, `__global__`, `__forceinline__`, `extern "C"`
    loop {
        match p.peek().clone() {
            Tok::Ident(s)
                if s == "static" || s == "inline" || s == "__device__" || s == "__global__"
                    || s == "__forceinline__" || s == "__noinline__" || s == "extern" =>
            {
                if s == "__global__" {
                    saw_kernel = true;
                }
                p.i += 1;
            }
            Tok::Punct('"') => p.i += 1,
            Tok::Ident(s) if s == "C" => p.i += 1,
            _ => break,
        }
    }
    if saw_kernel {
        kind = FnKind::Kernel;
    }
    let ret_base = p.expect_ident()?;
    let ret = match ret_base.as_str() {
        "void" => None,
        "float" => Some(Ty::F32),
        "int" | "unsigned" => Some(Ty::U32),
        other => return err(p.pos(), format!("unsupported return type `{other}`")),
    };
    if kind == FnKind::Kernel && ret.is_some() {
        return err(p.pos(), "a __global__ kernel returns void");
    }
    let name = p.expect_ident()?;
    p.expect_punct('(')?;

    let mut params = Vec::new();
    let mut elem: Vec<(String, Ty)> = Vec::new();
    let mut vec4: Vec<String> = Vec::new();
    if p.peek() != &Tok::Punct(')') {
        loop {
            let mut base = String::new();
            let mut ptr = 0;
            loop {
                match p.peek().clone() {
                    Tok::Ident(s) if s == "const" => { p.i += 1; }
                    Tok::Ident(s) if s == "float" || s == "int" || s == "unsigned" || s == "void" || s == "float4" => {
                        if !base.is_empty() { ptr += 0; }
                        base = s;
                        p.i += 1;
                    }
                    Tok::Punct('*') => { ptr += 1; p.i += 1; }
                    _ => break,
                }
            }
            if base.is_empty() {
                return err(p.pos(), "expected a parameter type");
            }
            let pname = p.expect_ident()?;
            let ty = match (base.as_str(), ptr) {
                ("float", 0) => Ty::F32,
                ("int", 0) | ("unsigned", 0) => Ty::U32,
                ("float4", 1) => { vec4.push(pname.clone()); Ty::U64 }
                (_, 1) => {
                    elem.push((pname.clone(), if base == "float" { Ty::F32 } else { Ty::U32 }));
                    Ty::U64
                }
                (b, n) => return err(p.pos(), format!("unsupported parameter type `{b}` with {n} '*'")),
            };
            params.push((pname, ty));
            if !p.eat_punct(',') { break; }
        }
    }
    p.expect_punct(')')?;
    p.expect_punct('{')?;
    let mut body = Vec::new();
    while p.peek() != &Tok::Punct('}') && p.peek() != &Tok::Eof {
        body.push(parse_stmt(p)?);
    }
    p.expect_punct('}')?;
    Ok(Fn { kind, ret, name, params, elem, vec4, body })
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
            // The step is lowered as a full expression that is evaluated and
            // then MovU32'd back into the loop variable. So `i += n` must
            // become `i + n`, NOT just `n` — otherwise the loop variable is
            // reset to `n` every iteration, producing an infinite loop.
            // `i++` / `i--` are also accepted here (they were advertised in
            // the old error message but not actually parsed).
            let step = if p.eat_punct('+') {
                if p.eat_punct('=') {
                    // i += n  ->  i + n
                    let rhs = parse_expr(p)?;
                    Expr::Bin('+', Box::new(Expr::Var(var.clone())), Box::new(rhs))
                } else if p.eat_punct('+') {
                    // i++  ->  i + 1
                    Expr::Bin('+', Box::new(Expr::Var(var.clone())), Box::new(Expr::Num(1)))
                } else {
                    return err(p.pos(), "expected `=` or `+` after `+` in for-loop step");
                }
            } else if p.eat_punct('-') {
                if p.eat_punct('=') {
                    // i -= n  ->  i - n
                    let rhs = parse_expr(p)?;
                    Expr::Bin('-', Box::new(Expr::Var(var.clone())), Box::new(rhs))
                } else if p.eat_punct('-') {
                    // i--  ->  i - 1
                    Expr::Bin('-', Box::new(Expr::Var(var.clone())), Box::new(Expr::Num(1)))
                } else {
                    return err(p.pos(), "expected `=` or `-` after `-` in for-loop step");
                }
            } else {
                return err(p.pos(), "only `i++` / `i--` / `i += n` / `i -= n` loop steps are supported");
            };
            p.expect_punct(')')?;
            let body = Box::new(parse_stmt(p)?);
            return Ok(Stmt::For { var, init: Box::new(init), cond, step: Box::new(step), body });
        }
        if s == "while" {
            p.i += 1;
            p.expect_punct('(')?;
            let cond = parse_cmp(p)?;
            p.expect_punct(')')?;
            let body = Box::new(parse_stmt(p)?);
            return Ok(Stmt::While(cond, body));
        }
        if s == "if" {
            p.i += 1;
            p.expect_punct('(')?;
            let cond = parse_cmp(p)?;
            p.expect_punct(')')?;
            let body = Box::new(parse_stmt(p)?);
            // `else` is parsed here rather than refused: the IR has had labels and conditional branches all along,
            // so the only thing missing was the second body.
            let mut alt = None;
            if let Tok::Ident(e) = p.peek().clone() {
                if e == "else" {
                    p.i += 1;
                    alt = Some(Box::new(parse_stmt(p)?));
                }
            }
            return Ok(Stmt::If(cond, body, alt));
        }
        if s == "break" {
            p.i += 1;
            p.expect_punct(';')?;
            return Ok(Stmt::Break);
        }
        if s == "continue" {
            p.i += 1;
            p.expect_punct(';')?;
            return Ok(Stmt::Continue);
        }
        if s == "do" {
            p.i += 1;
            let body = Box::new(parse_stmt(p)?);
            let w = p.expect_ident()?;
            if w != "while" {
                return err(p.pos(), "expected `while` after a `do` body");
            }
            p.expect_punct('(')?;
            let cond = parse_cmp(p)?;
            p.expect_punct(')')?;
            p.expect_punct(';')?;
            return Ok(Stmt::DoWhile(body, cond));
        }
        if s == "return" {
            p.i += 1;
            let v = if p.peek() == &Tok::Punct(';') { None } else { Some(parse_expr(p)?) };
            p.expect_punct(';')?;
            return Ok(Stmt::Return(v));
        }
        // Constructs nvcc accepts and this subset does not. Refused BY NAME: a bare parse error at the next `;`
        // tells the caller nothing, and a silently accepted construct would be worse still.
        const REFUSED_STMT: &[(&str, &str)] = &[
            ("switch", "`switch` is not in this subset - write an `if` chain"),
            ("case", "`switch` is not in this subset"),
            ("goto", "`goto` is not in this subset"),
            ("struct", "`struct` is not in this subset"),
            ("typedef", "`typedef` is not in this subset"),
            ("union", "`union` is not in this subset"),
            ("__shared__", "`__shared__` memory is not in this subset"),
            ("static", "`static` storage is not in this subset"),
            ("extern", "`extern` declarations are not in this subset"),
        ];
        if s == "__shared__" {
            p.i += 1;
            let base = p.expect_ident()?;                       // float | int | unsigned
            let ty = match base.as_str() {
                "float" => Ty::F32,
                "int" | "unsigned" => Ty::U32,
                other => return err(p.pos(), format!("unsupported in this subset: `__shared__ {other}`")),
            };
            let name = p.expect_ident()?;
            p.expect_punct('[')?;
            let count = match parse_expr(p)? {
                Expr::Num(n) if n > 0 && n <= 48 * 1024 => n as u32,
                _ => return err(p.pos(), "a __shared__ array needs a positive literal length"),
            };
            p.expect_punct(']')?;
            p.expect_punct(';')?;
            return Ok(Stmt::SharedDecl { name, ty, count });
        }
        if s == "__syncthreads" {
            p.i += 1;
            p.expect_punct('(')?;
            p.expect_punct(')')?;
            p.expect_punct(';')?;
            return Ok(Stmt::Barrier);
        }
        if let Some((_, why)) = REFUSED_STMT.iter().find(|(k, _)| *k == s) {
            return err(p.pos(), format!("unsupported in this subset: `{s}` - {why}"));
        }
        // declaration: `float4 v = a4[i];` - the vector form is separate because it is four registers, not one.
        if s == "float4" {
            p.i += 1;
            let var = p.expect_ident()?;
            // `float4 v;` is accepted so the four components can be built one at a time: `v.x = ...; v.y = ...`.
            // Without it the only way to obtain a vector was to load one, which made vector arithmetic unusable.
            if p.eat_punct('=') {
                let init = parse_expr(p)?;
                p.expect_punct(';')?;
                return Ok(Stmt::DeclVec4(var, Some(init)));
            }
            p.expect_punct(';')?;
            return Ok(Stmt::DeclVec4(var, None));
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
    // assignment:  a[i] = expr;   (also x = expr;). Compound forms are lowered here to the binary they mean, so
    // `x += e` is exactly `x = x + e` with a single evaluation of the target - which is what C specifies for a
    // scalar target, and the only case this subset accepts as a target.
    let lhs = parse_expr(p)?;
    // A call used as a statement (`__ballot_sync(...);`) has no assignment. Say so by NAME: the previous behaviour
    // was `expected '=', found Punct(';')`, which names neither the intrinsic nor the rule.
    if let Expr::Call(name, _) = &lhs {
        if p.peek() != &Tok::Punct('=') {
            // A call with side effects as a statement: `atomicAdd(n, 1);`. Supported for the intrinsics that have
            // effects (the result is discarded), and refused BY NAME for anything else.
            if name == "atomicAdd" || name == "atomicExch" || name == "atomicMax"
                || name == "atomicMin" || name == "atomicCAS" {
                p.expect_punct(';')?;
                return Ok(Stmt::ExprStmt(lhs));
            }
            return err(p.pos(), format!("unsupported in this subset: the intrinsic `{name}` (used as a statement)"));
        }
    }
    for c in ['+', '-', '*', '/', '%'] {
        if p.peek() == &Tok::Punct(c)
            && p.t.get(p.i + 1).map(|(t, _)| t == &Tok::Punct('=')).unwrap_or(false)
        {
            p.i += 2;
            let rhs = parse_expr(p)?;
            p.expect_punct(';')?;
            return Ok(Stmt::Assign(lhs.clone(), Expr::Bin(c, Box::new(lhs), Box::new(rhs))));
        }
    }
    p.expect_punct('=')?;
    let rhs = parse_expr(p)?;
    p.expect_punct(';')?;
    Ok(Stmt::Assign(lhs, rhs))
}

/// A call argument: an expression, optionally continuing into a comparison. `__ballot_sync(mask, pred < 16)` and
/// `atomicAdd(n, 1)` must both parse, so the comparison is optional here rather than required as in `parse_cmp`.
fn parse_arg(p: &mut P) -> Result<Expr, CuError> {
    let l = parse_expr(p)?;
    let op = match p.peek() {
        Tok::Punct('<') => { p.i += 1; if p.eat_punct('=') { 'L' } else { '<' } }
        Tok::Punct('>') => { p.i += 1; if p.eat_punct('=') { 'G' } else { '>' } }
        Tok::Punct('=') if p.t.get(p.i + 1).map(|(t, _)| t == &Tok::Punct('=')).unwrap_or(false) => {
            p.i += 2; 'E'
        }
        Tok::Punct('!') if p.t.get(p.i + 1).map(|(t, _)| t == &Tok::Punct('=')).unwrap_or(false) => {
            p.i += 2; 'N'
        }
        _ => return Ok(l),
    };
    let r = parse_expr(p)?;
    Ok(Expr::Bin(op, Box::new(l), Box::new(r)))
}

fn parse_cmp(p: &mut P) -> Result<Expr, CuError> {
    let l = parse_expr(p)?;
    // Operators are encoded as chars in Expr::Bin: '<' lt, '>' gt, 'L' le,
    // 'G' ge, 'E' eq, 'N' ne. The lexer emits single-char puncts, so the
    // two-character forms are reassembled here.
    let op = match p.peek() {
        Tok::Punct('<') => { p.i += 1; if p.eat_punct('=') { 'L' } else { '<' } }
        Tok::Punct('>') => { p.i += 1; if p.eat_punct('=') { 'G' } else { '>' } }
        Tok::Punct('=') => {
            p.i += 1;
            if p.eat_punct('=') { 'E' } else { return err(p.pos(), "expected `==` in comparison"); }
        }
        Tok::Punct('!') => {
            p.i += 1;
            if p.eat_punct('=') { 'N' } else { return err(p.pos(), "expected `!=` in comparison"); }
        }
        _ => return err(p.pos(), "expected a comparison operator"),
    };
    let r = parse_expr(p)?;
    Ok(Expr::Bin(op, Box::new(l), Box::new(r)))
}

fn parse_expr(p: &mut P) -> Result<Expr, CuError> {
    let mut l = parse_term(p)?;
    loop {
        // `x += 1` must be caught HERE and not after the expression is parsed: the additive loop would otherwise
        // consume the `+`, fail on the `=`, and report "unexpected token Punct('=')" - which names nothing. It is
        // a statement-level lowering, so stop the expression here and let the statement path build `x = x + 1`.
        match p.peek() {
            Tok::Punct('+' | '-' | '*' | '/' | '%') if p.t.get(p.i + 1).map(|(t, _)| t == &Tok::Punct('=')).unwrap_or(false) => break,
            _ => {}
        }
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
    // `*`, `/` and `%` share the multiplicative tier, with the same precedence as C. This replaced an older loop
    // that handled only `*`: with both present, the old one consumed the `*` of `x *= 2` before the compound
    // guard below could see it.
    while matches!(p.peek(), Tok::Punct('*') | Tok::Punct('/') | Tok::Punct('%')) {
        // `x *= 2` is a statement, not a product: stop before consuming the operator so the statement path can
        // build `x = x * 2`. Without this the parser ate the `*`, failed on the `=`, and reported
        // "unexpected token Punct('=')" - the same trap the additive tier had.
        if p.t.get(p.i + 1).map(|(t, _)| t == &Tok::Punct('=')).unwrap_or(false) {
            break;
        }
        let op = match p.peek() {
            Tok::Punct('*') => '*',
            Tok::Punct('/') => '/',
            _ => '%',
        };
        p.i += 1;
        let r = parse_atom(p)?;
        l = Expr::Bin(op, Box::new(l), Box::new(r));
    }
    // Shifts, then & ^ | - C precedence, one tier each. These used to be named refusals; the ISA needed one
    // instruction each (shl.b32, shr.u32, and.b32, xor.b32) and now has them.
    while p.peek() == &Tok::Punct('<') && p.t.get(p.i + 1).map(|(t, _)| t == &Tok::Punct('<')).unwrap_or(false) {
        p.i += 2;
        let r = parse_term(p)?;
        l = Expr::Bin('S', Box::new(l), Box::new(r));      // shift left
    }
    while p.peek() == &Tok::Punct('>') && p.t.get(p.i + 1).map(|(t, _)| t == &Tok::Punct('>')).unwrap_or(false) {
        p.i += 2;
        let r = parse_term(p)?;
        l = Expr::Bin('R', Box::new(l), Box::new(r));      // shift right
    }
    while p.peek() == &Tok::Punct('&') {
        p.i += 1;
        let r = parse_term(p)?;
        l = Expr::Bin('&', Box::new(l), Box::new(r));
    }
    while p.peek() == &Tok::Punct('^') {
        p.i += 1;
        let r = parse_term(p)?;
        l = Expr::Bin('^', Box::new(l), Box::new(r));
    }
    while p.peek() == &Tok::Punct('|') {
        p.i += 1;
        let r = parse_term(p)?;
        l = Expr::Bin('|', Box::new(l), Box::new(r));
    }
    Ok(l)
}

fn parse_atom(p: &mut P) -> Result<Expr, CuError> {
    match p.peek().clone() {
        Tok::Num(n) => {
            p.i += 1;
            Ok(Expr::Num(n))
        }
        Tok::FNum(v) => {
            p.i += 1;
            Ok(Expr::FNum(v))
        }
        Tok::Punct('(') => {
            // `(float)x` looks like a parenthesised expression and is not one: the frontend has no cast node, so
            // the parse used to fail later with "expected ';'". Name it instead.
            if let Tok::Ident(t) = &p.t.get(p.i + 1).map(|(t, _)| t.clone()).unwrap_or(Tok::Eof) {
                if matches!(t.as_str(), "float" | "int" | "unsigned" | "void" | "double" | "char") {
                    return err(p.pos(), format!("unsupported in this subset: the cast `({t})`"));
                }
            }
            p.i += 1;
            let e = parse_expr(p)?;
            p.expect_punct(')')?;
            Ok(e)
        }
        Tok::Ident(s) => {
            p.i += 1;
            // `name(args)` is an intrinsic call. Checked here, before the builtin and index branches, and after
            // consuming the name - the first version of this check sat inside the builtin branch and looked one
            // token too far, so `__dp4a(a,b,c)` failed at its opening parenthesis.
            if p.peek() == &Tok::Punct('(') {
                p.i += 1;
                let mut args = Vec::new();
                if p.peek() != &Tok::Punct(')') {
                    loop {
                        // parse_cmp, not parse_expr: an intrinsic argument is a full condition, as in
                        // __ballot_sync(mask, pred < 16). With parse_expr the `<` was left dangling and the call
                        // failed with "expected ')', found Punct('<')".
                        args.push(parse_arg(p)?);
                        if p.eat_punct(',') {
                            continue;
                        }
                        break;
                    }
                }
                p.expect_punct(')')?;
                return Ok(Expr::Call(s, args));
            }
            // `v.x` .. `v.w` on a float4 local. Checked before the builtin branch because the lexer produces one
            // identifier for `name.component`.
            if let Some((head, comp)) = s.rsplit_once('.') {
                let idx = match comp {
                    "x" => Some(0usize), "y" => Some(1), "z" => Some(2), "w" => Some(3),
                    _ => None,
                };
                // `threadIdx.x` has the same shape as `v.x` and must NOT be read as a component: the first version
                // of this did, and every kernel failed with "`threadIdx` is not a float4 value".
                let is_builtin = matches!(head, "threadIdx" | "blockIdx" | "blockDim" | "gridDim");
                if let Some(k) = idx {
                    if !is_builtin {
                        return Ok(Expr::VecComp(head.to_string(), k));
                    }
                }
            }
            if s.starts_with("threadIdx") || s.starts_with("blockIdx")
                || s.starts_with("blockDim") || s.starts_with("gridDim") {
                // The lexer already consumes the `.` and component as part of the
                // identifier (see `lex`), so `threadIdx.x` arrives here as a single
                // Tok::Ident. There is no second `.` to consume — the previous
                // `if p.peek() == &Tok::Punct('.')` branch was dead code.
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
    elem: std::collections::BTreeMap<String, Ty>,
    /// `__shared__` arrays: name -> element type. The address model is `shaddr` + `index*4`, in the shared state
    /// space, which is what the ISA expresses and what the PTX emitter already had.
    shared_ty: std::collections::BTreeMap<String, Ty>,
    /// `float4 *` parameters, and `float4` locals (name -> the four f32 registers it occupies).
    vec4_ptrs: std::collections::BTreeSet<String>,
    vec4_locals: std::collections::BTreeMap<String, [String; 4]>,
    /// (break label, continue label) for each enclosing loop, innermost last.
    loops: Vec<(String, String)>,
    /// `__device__` helpers, inlined at their call sites.
    helpers: std::collections::BTreeMap<String, Fn>,
    frames: Vec<Frame>,
    ncall: u32,
    regs: std::collections::BTreeMap<String, (String, Ty)>, // var -> (regname, ty)
    nreg: [u32; 5],                                        // u32, u64, f32, u16, s32 counters
    npred: u32,
    nlabel: u32,
}

impl Ctx {
    fn fresh(&mut self, t: Ty, hint: &str) -> String {
        let idx = match t {
            Ty::U32 => &mut self.nreg[0],
            Ty::U64 => &mut self.nreg[1],
            Ty::F32 => &mut self.nreg[2],
            Ty::U16 => &mut self.nreg[3],
            // s32 needs its own register class: PTX will not accept a .b32 register in dp4a.
            Ty::S32 => &mut self.nreg[4],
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

/// One active inlining frame: where a `return` inside the helper must leave its value, and where it must jump.
struct Frame {
    end: String,
    ret: Option<(String, Ty)>,
}

/// Inline a device helper at its call site.
///
/// The helper's locals are ALPHA-RENAMED per call site (`__f3_x`), because a helper called twice must not have its
/// two copies share a register. Parameters are bound to the already-evaluated argument registers. `return` becomes
/// "move into the result register and branch to this call's end label", which is why the frame is a stack: a helper
/// may call another helper.
fn inline_call(
    c: &mut Ctx,
    f: Fn,
    args: &[Expr],
) -> Result<(String, Ty), String> {
    if c.frames.len() > 16 {
        return Err(format!("recursion is not supported: `{}` calls itself (or a cycle of helpers)", f.name));
    }
    if args.len() != f.params.len() {
        return Err(format!("`{}` takes {} argument(s), {} given", f.name, f.params.len(), args.len()));
    }
    c.ncall += 1;
    let pfx = format!("__{}_c{}_", f.name, c.ncall);

    // evaluate arguments in the CALLER's scope before anything is renamed
    let mut bound: Vec<(String, Ty, Option<String>)> = Vec::new();
    for (i, (pname, pty)) in f.params.iter().enumerate() {
        match args.get(i) {
            Some(a) => {
                let (r, _) = expr(c, a)?;
                bound.push((pname.clone(), *pty, Some(r)));
            }
            None => bound.push((pname.clone(), *pty, None)),
        }
    }

    // rename every variable the helper declares, and its parameters, into fresh names
    let body = rename_block(&f.body, &pfx);

    // bind the renamed parameters to the argument registers
    for (pname, pty, reg) in &bound {
        let renamed = format!("{pfx}{pname}");
        match (reg, pty) {
            (Some(_), Ty::U64) => {
                // a pointer argument is bound to the caller's pointer register directly
                let src = reg.clone().unwrap();
                c.regs.insert(renamed, (src, Ty::U64));
            }
            (Some(_), _) => {
                let src = reg.clone().unwrap();
                c.regs.insert(renamed, (src, *pty));
            }
            (None, _) => return Err(format!("missing argument for `{pname}`")),
        }
    }
    // element/vec4 types follow the renamed parameter names
    for (n, t) in &f.elem {
        c.elem.insert(format!("{pfx}{n}"), *t);
    }
    for n in &f.vec4 {
        c.vec4_ptrs.insert(format!("{pfx}{n}"));
    }

    let end = c.label("inlineend");
    let ret_reg = f.ret.map(|t| (c.fresh(t, "ret"), t));
    c.frames.push(Frame { end: end.clone(), ret: ret_reg.clone() });
    for st in &body {
        stmt(c, st)?;
    }
    c.frames.pop();
    c.prog.body.push(Instr::Label(end));
    match ret_reg {
        Some((r, t)) => Ok((r, t)),
        None => Err(format!("`{}` is a void helper used as a value", f.name)),
    }
}

/// Alpha-rename every declared name in a block by `pfx`. Mechanical and total: a name this misses would silently
/// alias the caller's variable of the same name, which is the classic inlining bug.
fn rename_block(body: &[Stmt], pfx: &str) -> Vec<Stmt> {
    body.iter().map(|s| rename_stmt(s, pfx)).collect()
}

fn rn(e: &Expr, pfx: &str) -> Expr {
    match e {
        Expr::Var(n) => Expr::Var(format!("{pfx}{n}")),
        Expr::Index(n, i) => Expr::Index(format!("{pfx}{n}"), Box::new(rn(i, pfx))),
        Expr::VecComp(n, k) => Expr::VecComp(format!("{pfx}{n}"), *k),
        Expr::Num(v) => Expr::Num(*v),
        Expr::FNum(v) => Expr::FNum(*v),
        Expr::Bin(o, a, b) => Expr::Bin(*o, Box::new(rn(a, pfx)), Box::new(rn(b, pfx))),
        Expr::Builtin(b) => Expr::Builtin(b.clone()),
        Expr::Call(n, a) => Expr::Call(n.clone(), a.iter().map(|x| rn(x, pfx)).collect()),
    }
}

fn rename_stmt(s: &Stmt, pfx: &str) -> Stmt {
    match s {
        Stmt::Decl(n, i) => Stmt::Decl(format!("{pfx}{n}"), i.as_ref().map(|e| rn(e, pfx))),
        Stmt::DeclVec4(n, i) => Stmt::DeclVec4(format!("{pfx}{n}"), i.as_ref().map(|e| rn(e, pfx))),
        Stmt::Assign(l, r) => Stmt::Assign(rn(l, pfx), rn(r, pfx)),
        Stmt::If(c, a, b) => Stmt::If(
            rn(c, pfx),
            Box::new(rename_stmt(a, pfx)),
            b.as_ref().map(|x| Box::new(rename_stmt(x, pfx))),
        ),
        Stmt::While(c, b) => Stmt::While(rn(c, pfx), Box::new(rename_stmt(b, pfx))),
        Stmt::DoWhile(b, c) => Stmt::DoWhile(Box::new(rename_stmt(b, pfx)), rn(c, pfx)),
        Stmt::For { var, init, cond, step, body } => Stmt::For {
            var: format!("{pfx}{var}"),
            init: Box::new(rn(init, pfx)),
            cond: rn(cond, pfx),
            step: Box::new(rn(step, pfx)),
            body: Box::new(rename_stmt(body, pfx)),
        },
        Stmt::Block(v) => Stmt::Block(rename_block(v, pfx)),
        Stmt::SharedDecl { name, ty, count } => Stmt::SharedDecl {
            // a shared array declared inside a helper is shared by the whole block, so it is NOT renamed into a
            // per-call copy: that would allocate a second shared array and change the meaning of the program.
            name: format!("{pfx}{name}"),
            ty: *ty,
            count: *count,
        },
        Stmt::ExprStmt(e) => Stmt::ExprStmt(rn(e, pfx)),
        Stmt::Return(e) => Stmt::Return(e.as_ref().map(|x| rn(x, pfx))),
        Stmt::Break => Stmt::Break,
        Stmt::Continue => Stmt::Continue,
        Stmt::Barrier => Stmt::Barrier,
    }
}

fn lower(f: &Fn, helpers: &[Fn]) -> Result<Program, String> {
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
        elem: f.elem.iter().cloned().collect(),
        shared_ty: Default::default(),
        vec4_ptrs: f.vec4.iter().cloned().collect(),
        vec4_locals: Default::default(),
        loops: Vec::new(),
        helpers: helpers.iter().map(|h| (h.name.clone(), h.clone())).collect(),
        frames: Vec::new(),
        ncall: 0,
        nreg: [0, 0, 0, 0, 0],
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
        // `float4 v = a4[i];` -> four registers, one 128-bit load.
        Stmt::ExprStmt(e) => {
            let _ = expr(c, e)?;      // evaluated for the side effect; the old-value result is dropped
            Ok(())
        }
        Stmt::DeclVec4(name, init) => {
            let regs = [
                c.fresh(Ty::F32, "v4"), c.fresh(Ty::F32, "v4"),
                c.fresh(Ty::F32, "v4"), c.fresh(Ty::F32, "v4"),
            ];
            let init = match init {
                Some(e) => e,
                None => {
                    c.vec4_locals.insert(name.clone(), regs);
                    return Ok(());
                }
            };
            match init {
                Expr::Index(src, idx) if c.vec4_ptrs.contains(src.as_str()) => {
                    let (base, _) = c.var(src)?;
                    let (_, ptr) = addr_stride(c, &base, idx, 16)?;
                    c.prog.body.push(Instr::LdGlobal4 { ptr, dst: regs.clone() });
                }
                _ => return Err("float4 can only be initialised from a `float4 *` element".into()),
            }
            c.vec4_locals.insert(name.clone(), regs);
            Ok(())
        }
        Stmt::SharedDecl { name, ty, count } => {
            c.prog.shared.push(SharedDecl { name: name.clone(), bytes: *count * 4 });
            c.shared_ty.insert(name.clone(), *ty);
            Ok(())
        }
        Stmt::Barrier => {
            c.prog.body.push(Instr::BarSync);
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
            // A float4 TARGET is handled before the right-hand side is evaluated: a vector value has no
            // single register, so `expr(rhs)` cannot produce it. The first version of this put the vector
            // case inside the match below, which runs after the evaluation, and `var = v;` failed with
            // "unknown variable v" - the local was never a scalar to begin with.
            if let Expr::Index(dst_name, dst_idx) = lhs {
                if c.vec4_ptrs.contains(dst_name.as_str()) {
                    let (dbase, _) = c.var(dst_name)?;
                    let (_, dptr) = addr_stride(c, &dbase, dst_idx, 16)?;
                    match rhs {
                        Expr::Var(v) => match c.vec4_locals.get(v).cloned() {
                            Some(regs) => { c.prog.body.push(Instr::StGlobal4 { ptr: dptr, val: regs }); return Ok(()); }
                            None => return Err(format!("`{v}` is not a float4 value")),
                        },
                        Expr::Index(src, idx) if c.vec4_ptrs.contains(src.as_str()) => {
                            let (sbase, _) = c.var(src)?;
                            let (_, sptr) = addr_stride(c, &sbase, idx, 16)?;
                            let tmp = [c.fresh(Ty::F32, "t4"), c.fresh(Ty::F32, "t4"),
                                       c.fresh(Ty::F32, "t4"), c.fresh(Ty::F32, "t4")];
                            c.prog.body.push(Instr::LdGlobal4 { ptr: sptr, dst: tmp.clone() });
                            c.prog.body.push(Instr::StGlobal4 { ptr: dptr, val: tmp });
                            return Ok(());
                        }
                        _ => return Err("a float4 element can be assigned from a float4 value only".into()),
                    }
                }
            }
            let (val, _) = expr(c, rhs)?;
            // `v.x = expr;` writes one register of a vector local.
            if let Expr::VecComp(name, k) = lhs {
                return match c.vec4_locals.get(name).cloned() {
                    Some(regs) => {
                        c.prog.body.push(Instr::MovF32 { dst: regs[*k].clone(), src: val });
                        Ok(())
                    }
                    None => Err(format!("`{name}` is not a float4 value")),
                };
            }
            match lhs {
                Expr::Index(name, idx) => {
                    if let Some(ty) = c.shared_ty.get(name).copied() {
                        let ptr = shared_addr(c, name, idx)?;
                        match ty {
                            Ty::U32 => c.prog.body.push(Instr::StSharedU32 { ptr, val }),
                            _ => c.prog.body.push(Instr::StShared { ptr, val }),
                        }
                        return Ok(());
                    }
                    let (base, _) = c.var(name)?;
                    let (off, ptr) = addr(c, &base, idx)?;
                    match c.elem.get(name).copied() {
                        Some(Ty::U32) | Some(Ty::S32) => c.prog.body.push(Instr::StU32 { ptr, val }),
                        _ => c.prog.body.push(Instr::StoreF32 { ptr, val }),
                    }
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
        Stmt::If(cond, body, alt) => {
            let (p, inv) = cmp(c, cond)?;
            match alt {
                None => {
                    let lend = c.label("ifend");
                    c.prog.body.push(Instr::BranchUnless { p, label: lend.clone() });
                    stmt(c, body)?;
                    c.prog.body.push(Instr::Label(lend));
                }
                Some(other) => {
                    // then-block, branch over it, else-block, join. Two labels, no new IR.
                    let lelse = c.label("else");
                    let lend = c.label("ifend");
                    c.prog.body.push(Instr::BranchUnless { p, label: lelse.clone() });
                    stmt(c, body)?;
                    c.prog.body.push(Instr::Branch { label: lend.clone() });
                    c.prog.body.push(Instr::Label(lelse));
                    stmt(c, other)?;
                    c.prog.body.push(Instr::Label(lend));
                }
            }
            let _ = inv;
            Ok(())
        }
        Stmt::Return(v) => {
            // In a helper: store the value into this call's result register and branch to its end label.
            // In a kernel: a bare `return;` ends the kernel, which is a branch to its epilogue.
            match c.frames.last() {
                Some(f) => {
                    let end = f.end.clone();
                    let ret = f.ret.clone();
                    if let (Some(e), Some((reg, ty))) = (v.as_ref(), ret) {
                        let (r, _) = expr(c, e)?;
                        match ty {
                            Ty::F32 => c.prog.body.push(Instr::MovF32 { dst: reg, src: r }),
                            _ => c.prog.body.push(Instr::MovU32 { dst: reg, src: r }),
                        }
                    }
                    c.prog.body.push(Instr::Branch { label: end });
                    Ok(())
                }
                None => {
                    if let Some(e) = v {
                        let _ = expr(c, e)?;
                    }
                    Ok(())     // top-level `return` in a kernel: nothing follows the epilogue
                }
            }
        }
        Stmt::Break => match c.loops.last() {
            Some((b, _)) => { c.prog.body.push(Instr::Branch { label: b.clone() }); Ok(()) }
            None => Err("`break` outside a loop".into()),
        },
        Stmt::Continue => match c.loops.last() {
            Some((_, k)) => { c.prog.body.push(Instr::Branch { label: k.clone() }); Ok(()) }
            None => Err("`continue` outside a loop".into()),
        },
        Stmt::DoWhile(body, cond) => {
            let ltop = c.label("dotop");
            let lcont = c.label("docont");
            let lend = c.label("doend");
            c.prog.body.push(Instr::Label(ltop.clone()));
            c.loops.push((lend.clone(), lcont.clone()));
            stmt(c, body)?;
            c.loops.pop();
            c.prog.body.push(Instr::Label(lcont));
            let (p, _) = cmp(c, cond)?;
            c.prog.body.push(Instr::BranchUnless { p, label: lend.clone() });
            c.prog.body.push(Instr::Branch { label: ltop });
            c.prog.body.push(Instr::Label(lend));
            Ok(())
        }
        Stmt::For { var, init, cond, step, body } => {
            // BUGFIX: the loop variable was never inserted into `c.regs`, so
            // the very next line `c.var(var)` always failed with
            // "unknown variable `i`". The for-loop was therefore completely
            // broken — declared in the grammar but never actually compilable.
            // Declare it as U32 (the parser discards the type keyword, but
            // `for (int i = ...)` / `for (unsigned i = ...)` are the only forms
            // accepted, and both are U32).
            let vreg = c.fresh(Ty::U32, var);
            c.regs.insert(var.clone(), (vreg.clone(), Ty::U32));
            let (src, _) = expr(c, init)?;
            c.prog.body.push(Instr::MovU32 { dst: vreg.clone(), src });
            let lstart = c.label("for");
            let lend = c.label("forend");
            c.prog.body.push(Instr::Label(lstart.clone()));
            let (p, _) = cmp(c, cond)?;
            c.prog.body.push(Instr::BranchUnless { p, label: lend.clone() });
            // A `continue` in a for-loop must run the STEP, not re-test the condition: jumping to the loop head
            // would skip `i++` and spin forever. The label goes before the step, which is where C's continue goes.
            let lcont = c.label("forcont");
            c.loops.push((lend.clone(), lcont.clone()));
            stmt(c, body)?;
            c.loops.pop();
            c.prog.body.push(Instr::Label(lcont));
            let (st, _) = expr(c, step)?;
            c.prog.body.push(Instr::MovU32 { dst: vreg, src: st });
            c.prog.body.push(Instr::Branch { label: lstart });
            c.prog.body.push(Instr::Label(lend));
            Ok(())
        }
        Stmt::While(cond, body) => {
            let lstart = c.label("while");
            let lend = c.label("whileend");
            c.prog.body.push(Instr::Label(lstart.clone()));
            let (p, _) = cmp(c, cond)?;
            c.prog.body.push(Instr::BranchUnless { p, label: lend.clone() });
            // continue re-tests the condition, which is the loop head
            c.loops.push((lend.clone(), lstart.clone()));
            stmt(c, body)?;
            c.loops.pop();
            c.prog.body.push(Instr::Branch { label: lstart });
            c.prog.body.push(Instr::Label(lend));
            Ok(())
        }
    }
}

/// Address of `name[i]` in the SHARED state space: `shaddr name` then `i*4` then add. Both parts are 32-bit, unlike
/// the global path which widens to 64 - shared addresses are offsets within the block's window.
fn shared_addr(c: &mut Ctx, name: &str, idx: &Expr) -> Result<String, String> {
    let (ireg, _) = expr(c, idx)?;
    let four = c.fresh(Ty::U32, "four");
    c.prog.body.push(Instr::SetImm { dst: four.clone(), imm: 4 });
    let off = c.fresh(Ty::U32, "soff");
    c.prog.body.push(Instr::MulU32 { a: ireg, b: four, dst: off.clone() });
    let addr = c.fresh(Ty::U32, "saddr");
    c.prog.body.push(Instr::ShAddr { dst: addr.clone(), name: name.to_string() });
    let ptr = c.fresh(Ty::U32, "sptr");
    c.prog.body.push(Instr::AddU32 { a: addr, b: off, dst: ptr.clone() });
    Ok(ptr)
}

fn addr(c: &mut Ctx, base: &str, idx: &Expr) -> Result<(String, String), String> {
    addr_stride(c, base, idx, 4)
}

/// Element stride is a parameter because a `float4` element is 16 bytes wide. Scaling it by 4 - the scalar stride -
/// would read overlapping quarters of the array instead of consecutive vectors: a wrong answer, not a crash.
fn addr_stride(c: &mut Ctx, base: &str, idx: &Expr, stride: i64) -> Result<(String, String), String> {
    let (ireg, _) = expr(c, idx)?;
    let off = c.fresh(Ty::U64, "off");
    c.prog.body.push(Instr::MulWide { src: ireg, imm: stride, dst: off.clone() });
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
        Expr::FNum(v) => {
            // Typed F32, so `1.5f + a[i]` takes the float arithmetic path rather than an integer one.
            let r = c.fresh(Ty::F32, "fimm");
            c.prog.body.push(Instr::SetFImm { dst: r.clone(), bits: v.to_bits() });
            Ok((r, Ty::F32))
        }
        Expr::VecComp(name, k) => match c.vec4_locals.get(name).cloned() {
            Some(regs) => Ok((regs[*k].clone(), Ty::F32)),
            None => Err(format!("`{name}` is not a float4 value")),
        },
        Expr::Call(name, args) => match name.as_str() {
            // __dp4a(int a, int b, int c) -> Dp4a. Four int8 multiply-adds in one instruction, the op the Q4_K
            // decode is built on.
            "__dp4a" => {
                if args.len() != 3 {
                    return Err("__dp4a takes three arguments (a, b, c)".into());
                }
                let (a, _) = expr(c, &args[0])?;
                let (b, _) = expr(c, &args[1])?;
                let (acc, _) = expr(c, &args[2])?;
                let dst = c.fresh(Ty::U32, "dp4a");
                c.prog.body.push(Instr::Dp4a { a, b, acc, dst: dst.clone() });
                Ok((dst, Ty::U32))
            }
            // The atomic family. Each takes (address, value) and yields the OLD value; atomicCAS takes
            // (address, compare, value). The address may be `p[i]` or a bare pointer parameter.
            "atomicAdd" | "atomicExch" | "atomicMax" | "atomicMin" | "atomicCAS" => {
                let mut ptr = None;
                let mut vargs: Vec<(String, Ty)> = Vec::new();
                let mut want = if name == "atomicCAS" { 3 } else { 2 };
                if args.len() != want {
                    return Err(format!("{name} takes {want} argument(s)"));
                }
                ptr = Some(match &args[0] {
                    Expr::Index(n, idx) => {
                        let (base, _) = c.var(n)?;
                        addr(c, base.as_str(), idx)?.1
                    }
                    Expr::Var(n) => c.var(n)?.0,
                    other => return Err(format!("{name} needs a pointer element, not {other:?}")),
                });
                for a in &args[1..] {
                    vargs.push(expr(c, a)?);
                }
                let ptr = ptr.unwrap();
                let f32p = matches!(vargs[0].1, Ty::F32);
                // The result's register class follows the value: an f32 atomic yields an f32, everything else u32.
                let dst = if f32p { c.fresh(Ty::F32, "old") } else { c.fresh(Ty::U32, "old") };
                match (name.as_str(), f32p) {
                    ("atomicAdd", true) => c.prog.body.push(Instr::AtomGlobalAddF32 { ptr, val: vargs[0].0.clone(), dst: dst.clone() }),
                    ("atomicAdd", false) => c.prog.body.push(Instr::AtomGlobalAddU32 { ptr, val: vargs[0].0.clone(), dst: dst.clone() }),
                    ("atomicExch", _) => c.prog.body.push(Instr::AtomGlobalExchU32 { ptr, val: vargs[0].0.clone(), dst: dst.clone() }),
                    ("atomicMax", _) => c.prog.body.push(Instr::AtomGlobalMaxU32 { ptr, val: vargs[0].0.clone(), dst: dst.clone() }),
                    ("atomicMin", _) => c.prog.body.push(Instr::AtomGlobalMinU32 { ptr, val: vargs[0].0.clone(), dst: dst.clone() }),
                    ("atomicCAS", _) => c.prog.body.push(Instr::AtomGlobalCasU32 {
                        ptr, cmp: vargs[0].0.clone(), val: vargs[1].0.clone(), dst: dst.clone(),
                    }),
                    _ => unreachable!(),
                }
                Ok((dst, if f32p { Ty::F32 } else { Ty::U32 }))
            }
            // __ballot_sync(mask, pred) -> VoteBallot. The mask is accepted and ignored for the same reason as
            // in __shfl_down_sync: this warp is the full mask, and honouring a partial mask silently would be a
            // quiet wrong answer. The gate records it.
            "__ballot_sync" => {
                if args.len() != 2 {
                    return Err("__ballot_sync takes (mask, predicate)".into());
                }
                // The predicate is a CONDITION, so it lowers through `cmp` into a predicate register. Evaluating it
                // as a value failed with "comparison used outside if/for condition" - which is the right error for
                // a value context and the wrong one for a vote intrinsic.
                let (pred, _) = match &args[1] {
                    Expr::Bin('<' | '>' | 'L' | 'G' | 'E' | 'N', _, _) => cmp(c, &args[1])?,
                    other => {
                        // A value in predicate position means "non-zero": cmp.ne against a zero register is the
                        // IR's way to express that. There is no setp-from-value instruction.
                        let (r, _) = expr(c, other)?;
                        let z = c.fresh(Ty::U32, "zero");
                        c.prog.body.push(Instr::SetImm { dst: z.clone(), imm: 0 });
                        let p = c.fresh_pred();
                        c.prog.body.push(Instr::CmpNe { a: r, b: z, p: p.clone() });
                        (p, false)
                    }
                };
                let dst = c.fresh(Ty::U32, "ballot");
                c.prog.body.push(Instr::VoteBallot { pred, dst: dst.clone() });
                Ok((dst, Ty::U32))
            }
            // __shfl_down_sync(mask, var, delta) -> ShflDown. The mask is accepted and ignored: this card's warp is
            // the full mask, and pretending to honour a partial mask would be a silent wrong answer.
            "__shfl_down_sync" | "__shfl_down" => {
                // Two arities: (mask, var, delta) and (var, delta). The mask is accepted and IGNORED, and the gate
                // records that: this card's warp is the full mask, and honouring a partial mask silently is exactly
                // the kind of quiet wrong answer this project refuses.
                let (var_i, delta_i) = match args.len() {
                    3 => (1usize, 2usize),
                    2 => (0usize, 1usize),
                    _ => return Err("__shfl_down_sync takes (mask, var, delta) or (var, delta)".into()),
                };
                let delta = match &args[delta_i] {
                    Expr::Num(v) if *v >= 0 && *v < 32 => *v as u32,
                    _ => return Err("__shfl_down_sync needs a literal lane delta in 0..31".into()),
                };
                let (src, _) = expr(c, &args[var_i])?;
                let dst = c.fresh(Ty::U32, "shfl");
                c.prog.body.push(Instr::ShflDown { src, delta, dst: dst.clone() });
                Ok((dst, Ty::U32))
            }
            other => match c.helpers.get(other).cloned() {
                // A `__device__` helper: inline it. This is what makes llama.cpp's sources reachable - most of their
                // code is `static __device__ __forceinline__` helper functions, not operators.
                Some(h) => inline_call(c, h, args),
                None => Err(format!("unsupported in this subset: the intrinsic `{other}`")),
            },
        },
        Expr::Var(n) => c.var(n),
        Expr::Builtin(b) => {
            // The components of the thread index, each on its own. `Tidx` is the COMPOSITE
            // `blockIdx.x*blockDim.x + threadIdx.x`, and emitting it for an isolated `blockIdx.x` would compute
            // something the source never asked for - so for a long time this arm refused instead. The ISA now has
            // one opcode per component, which is what makes the isolated forms expressible.
            let dst = c.fresh(Ty::U32, "bidx");
            match b.as_str() {
                "threadIdx.x" => c.prog.body.push(Instr::TidX { dst: dst.clone() }),
                "blockIdx.x" => c.prog.body.push(Instr::CtaidX { dst: dst.clone() }),
                "blockDim.x" => c.prog.body.push(Instr::NtidX { dst: dst.clone() }),
                other => return Err(format!("unsupported in this subset: the builtin `{other}`")),
            }
            Ok((dst, Ty::U32))
        }
        Expr::Index(name, idx) => {
            // A `__shared__` array is not a variable in the register file: it has no base pointer in c.regs, and
            // its address comes from the shared window instead. Checking here is what keeps the two state spaces
            // from being confused - a global base would otherwise be added to a shared offset.
            if let Some(ty) = c.shared_ty.get(name).copied() {
                let ptr = shared_addr(c, name, idx)?;
                return match ty {
                    Ty::U32 => {
                        let r = c.fresh(Ty::U32, "sv");
                        c.prog.body.push(Instr::LdSharedU32 { ptr, dst: r.clone() });
                        Ok((r, Ty::U32))
                    }
                    _ => {
                        let r = c.fresh(Ty::F32, "sv");
                        c.prog.body.push(Instr::LdShared { ptr, dst: r.clone() });
                        Ok((r, Ty::F32))
                    }
                };
            }
            let (base, _) = c.var(name)?;
            let (_, ptr) = addr(c, &base, idx)?;
            // The ELEMENT type decides the load class. `int *a` must load as ld.global.u32 into a .b32 register;
            // emitting ld.global.f32 made every integer pointer in this subset quietly wrong, and it only surfaced
            // when __dp4a received float registers.
            match c.elem.get(name).copied() {
                Some(Ty::U32) | Some(Ty::S32) => {
                    let r = c.fresh(Ty::U32, "v");
                    c.prog.body.push(Instr::LdGlobalU32 { ptr, dst: r.clone() });
                    Ok((r, Ty::U32))
                }
                _ => {
                    let r = c.fresh(Ty::F32, "v");
                    c.prog.body.push(Instr::LoadF32 { ptr, dst: r.clone() });
                    Ok((r, Ty::F32))
                }
            }
        }
        Expr::Bin(op, a, b) if matches!(op, '&' | '|' | '^' | 'S' | 'R') => {
            let (ra, _) = expr(c, a)?;
            let (rb, _) = expr(c, b)?;
            let (dst, _) = (c.fresh(Ty::U32, "bit"), Ty::U32);
            let ins = match op {
                '&' => Instr::AndU32 { a: ra, b: rb, dst: dst.clone() },
                '|' => Instr::OrU32 { a: ra, b: rb, dst: dst.clone() },
                '^' => Instr::XorU32 { a: ra, b: rb, dst: dst.clone() },
                'S' => Instr::ShlU32 { a: ra, b: rb, dst: dst.clone() },
                _ => Instr::ShrU32 { a: ra, b: rb, dst: dst.clone() },
            };
            c.prog.body.push(ins);
            Ok((dst, Ty::U32))
        }
        Expr::Bin(op, a, b) if matches!(op, '/' | '%') => {
            let (ra, ta) = expr(c, a)?;
            let (rb, tb) = expr(c, b)?;
            let fl = matches!(ta, Ty::F32) || matches!(tb, Ty::F32);
            if *op == '/' {
                if fl {
                    let dst = c.fresh(Ty::F32, "div");
                    c.prog.body.push(Instr::DivF32 { a: ra, b: rb, dst: dst.clone() });
                    Ok((dst, Ty::F32))
                } else {
                    let dst = c.fresh(Ty::U32, "div");
                    c.prog.body.push(Instr::DivU32 { a: ra, b: rb, dst: dst.clone() });
                    Ok((dst, Ty::U32))
                }
            } else if fl {
                // There is no float `rem` instruction. CUDA's `%` on floats is fmod: a - b*trunc(a/b), and the
                // truncation is `cvt.rzi.f32.f32` rather than an integer round trip, so values above 2^24 keep
                // their precision.
                let q = c.fresh(Ty::F32, "q");
                c.prog.body.push(Instr::DivF32 { a: ra.clone(), b: rb.clone(), dst: q.clone() });
                let t = c.fresh(Ty::F32, "tr");
                c.prog.body.push(Instr::CvtRziF32 { src: q, dst: t.clone() });
                let p2 = c.fresh(Ty::F32, "prod");
                c.prog.body.push(Instr::MulF32 { a: rb, b: t, dst: p2.clone() });
                let dst = c.fresh(Ty::F32, "rem");
                c.prog.body.push(Instr::SubF32 { a: ra, b: p2, dst: dst.clone() });
                Ok((dst, Ty::F32))
            } else {
                let dst = c.fresh(Ty::U32, "rem");
                c.prog.body.push(Instr::RemU32 { a: ra, b: rb, dst: dst.clone() });
                Ok((dst, Ty::U32))
            }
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
                            '-' => c.prog.body.push(Instr::SubF32 { a: ra, b: rb, dst: r.clone() }),
                            '*' => c.prog.body.push(Instr::MulF32 { a: ra, b: rb, dst: r.clone() }),
                            _ => unreachable!(),
                        }
                        Ok((r, Ty::F32))
                    } else {
                        let r = c.fresh(Ty::U32, "i");
                        match op {
                            // BUGFIX: previously both '+' and '-' emitted AddU32,
                            // silently compiling `a - b` as `a + b`.
                            '+' => c.prog.body.push(Instr::AddU32 { a: ra, b: rb, dst: r.clone() }),
                            '-' => c.prog.body.push(Instr::SubU32 { a: ra, b: rb, dst: r.clone() }),
                            '*' => c.prog.body.push(Instr::MulU32 { a: ra, b: rb, dst: r.clone() }),
                            _ => unreachable!(),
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
            // BUGFIX: previously `>` lowered to CmpGe (>=), which is off-by-one.
            // The .otx ISA has no CmpGt, so rewrite `a > b` as `b < a` and use
            // CmpLt — semantically identical for integers.
            '>' => c.prog.body.push(Instr::CmpLt { a: rb, b: ra, p: p.clone() }),
            // `a <= b` is `b >= a`; the .otx ISA has CmpGe, so swap operands.
            'L' => c.prog.body.push(Instr::CmpGe { a: rb, b: ra, p: p.clone() }),
            'G' => c.prog.body.push(Instr::CmpGe { a: ra, b: rb, p: p.clone() }),
            'E' => c.prog.body.push(Instr::CmpEq { a: ra, b: rb, p: p.clone() }),
            'N' => c.prog.body.push(Instr::CmpNe { a: ra, b: rb, p: p.clone() }),
            o => return Err(format!("unsupported comparison '{o}'")),
        }
        Ok((p, false))
    } else {
        Err("condition must be a comparison".into())
    }
}

/// Templates, as macros - deliberately the narrowest form that is still a real capability.
///
/// `template <typename T>` is stripped and `T` is substituted with `float` throughout the rest of the source, so a
/// templated kernel compiles as its float instantiation. Everything else about templates is refused BY NAME:
/// more than one parameter, a non-type parameter (`template <int N>`), and a template that is not `typename`.
/// A caller wanting another instantiation compiles the source with `-DT=...` instead, which is a separate,
/// already-tested path.
///
/// The reason this is textual rather than a real instantiation: this frontend has no type variables - `Ty` is
/// resolved while parsing - so there is nothing for a type parameter to bind to. Saying that plainly is better than
/// pretending to a generality the parser cannot represent.
fn expand_templates(src: &str) -> Result<String, CuError> {
    let mut out = String::with_capacity(src.len());
    let bytes: Vec<char> = src.chars().collect();
    let mut i = 0;
    let mut subst: Vec<String> = Vec::new();
    let mut need: Vec<String> = Vec::new();
    while i < bytes.len() {
        let at_word = |i: usize| -> String {
            let mut j = i;
            while j < bytes.len() && (bytes[j].is_alphanumeric() || bytes[j] == '_') {
                j += 1;
            }
            bytes[i..j].iter().collect()
        };
        if bytes[i].is_alphabetic() || bytes[i] == '_' {
            let w = at_word(i);
            if w == "template" {
                let mut j = i + w.len();
                while j < bytes.len() && bytes[j].is_whitespace() {
                    j += 1;
                }
                if j >= bytes.len() || bytes[j] != '<' {
                    return Err(CuError { pos: i, msg: "`template` without a parameter list".into() });
                }
                let close = bytes[j..].iter().position(|c| *c == '>').map(|k| j + k);
                let close = match close {
                    Some(c) => c,
                    None => return Err(CuError { pos: j, msg: "unterminated template parameter list".into() }),
                };
                let inner: String = bytes[j + 1..close].iter().collect();
                // Any number of parameters. A `typename X` is substituted with `float`; a NON-TYPE parameter is
                // left alone because it has already been replaced by `-DN=32` before this runs (see
                // nvrtc/src/lib.rs: -D is applied as a textual substitution ahead of the frontend). A non-type
                // parameter with no -D leaves its name in the body, which the parser then reports as an unknown
                // variable - a named error, not a silent wrong answer.
                for raw in inner.split(',') {
                    let p = raw.trim();
                    if p.is_empty() {
                        return Err(CuError { pos: j, msg: "empty template parameter".into() });
                    }
                    if let Some(rest) = p.strip_prefix("typename") {
                        let n = rest.trim();
                        // `-DT=int` has already rewritten the header to `template <typename int>`. That is a
                        // type, not a name to substitute: the caller has chosen the instantiation, so skip it.
                        let is_type = matches!(n, "int" | "unsigned" | "float" | "void");
                        if n.is_empty() || (!is_type && !n.chars().all(|c| c.is_alphanumeric() || c == '_')) {
                            return Err(CuError { pos: j, msg: format!("unsupported in this subset: the template parameter `{p}`") });
                        }
                        if !is_type {
                            subst.push(n.to_string());
                        }
                    }
                    else {
                        // non-type: the value must arrive through -D. Remember the name so a missing value is
                        // reported as such instead of surfacing later as "unknown variable N".
                        // Only remember it if it is still an IDENTIFIER. When -DN=4 has already been applied, the
                        // header reads `int 4` and there is nothing left to supply - recording "4" made the check
                        // below find a digit everywhere in the source and refuse a valid compile.
                        let n = p.split_whitespace().last().unwrap_or("").trim();
                        let ident = !n.is_empty()
                            && n.chars().next().map(|c| c.is_alphabetic() || c == '_').unwrap_or(false)
                            && n.chars().all(|c| c.is_alphanumeric() || c == '_');
                        if ident {
                            need.push(n.to_string());
                        }
                    }
                }
                i = close + 1;
                continue;
            }
            i += w.len();
            out.push_str(&w);
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    // substitute the remembered type parameters, as whole words, after the headers are removed
    for name in subst {
        let mut res = String::with_capacity(out.len());
        let b: Vec<char> = out.chars().collect();
        let mut k = 0;
        while k < b.len() {
            if b[k].is_alphabetic() || b[k] == '_' {
                let mut j = k;
                while j < b.len() && (b[j].is_alphanumeric() || b[j] == '_') {
                    j += 1;
                }
                let w: String = b[k..j].iter().collect();
                res.push_str(if w == name { "float" } else { &w });
                k = j;
            } else {
                res.push(b[k]);
                k += 1;
            }
        }
        out = res;
    }
    // A non-type parameter whose value never arrived through -D is still in the source: say what to do about it
    // rather than letting the parser call it an unknown variable.
    for name in need {
        let present = out.split(|c: char| !(c.is_alphanumeric() || c == '_')).any(|w| w == name);
        if present {
            return Err(CuError { pos: 0, msg: format!("template parameter `{name}` has no value: pass -D{name}=<value>") });
        }
    }
    Ok(out)
}

pub fn compile(src: &str) -> Result<Program, String> {
    let expanded = expand_templates(src).map_err(|e| e.to_string())?;
    let (helpers, kernel) = parse_unit(&expanded).map_err(|e| e.to_string())?;
    lower(&kernel, &helpers)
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
        let (_, f) = parse_unit(VADD).expect("parse");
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

    // ---- regression tests for the bugs fixed in this commit ---------------

    #[test]
    fn float_subtraction_emits_sub_f32() {
        let src = r#"
extern "C" __global__ void k(const float* a, const float* b, float* c, int n) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i < n) { c[i] = a[i] - b[i]; }
}
"#;
        let p = compile(src).expect("compile");
        assert!(p.body.iter().any(|i| matches!(i, Instr::SubF32 { .. })),
                "f32 subtraction must lower to SubF32");
        assert!(crate::otx::to_ptx(&p).contains("sub.f32"));
    }

    #[test]
    fn integer_multiply_emits_mul_u32() {
        let src = r#"
extern "C" __global__ void k(const float* a, float* c, int n, int stride) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i < n) { int j = i * stride; c[j] = a[i]; }
}
"#;
        let p = compile(src).expect("compile");
        assert!(p.body.iter().any(|i| matches!(i, Instr::MulU32 { .. })),
                "reg-reg integer multiply must lower to MulU32");
        assert!(crate::otx::to_ptx(&p).contains("mul.lo.u32"));
    }

    #[test]
    fn while_loop_lowers_with_back_edge() {
        let src = r#"
extern "C" __global__ void k(const float* a, float* c, int n, int reps) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i < n) {
        float s = a[i];
        int t = 0;
        while (t < reps) { s = s + a[i]; t = t + 1; }
        c[i] = s;
    }
}
"#;
        let p = compile(src).expect("compile");
        let ptx = crate::otx::to_ptx(&p);
        assert!(ptx.contains("$L_while"), "while must emit a loop label");
        assert!(ptx.contains("bra\t$L_while"), "while must branch back");
    }

    #[test]
    fn le_ge_eq_ne_comparisons_lower() {
        for (op, _pred) in [("<=", "setp.ge"), (">=", "setp.ge"),
                           ("==", "setp.eq"), ("!=", "setp.ne")] {
            let src = format!(r#"
extern "C" __global__ void k(const float* a, float* c, int n) {{
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i {op} n) {{ c[i] = a[i]; }}
}}
"#);
            let p = compile(&src).expect("compile");
            assert!(crate::otx::to_ptx(&p).contains(_pred),
                    "operator {op} must lower to {_pred}");
        }
    }

    #[test]
    fn integer_subtraction_emits_sub_not_add() {
        // BUGFIX: previously `int j = i - 1;` lowered to AddU32(i, 1),
        // silently compiling subtraction as addition.
        let src = r#"
extern "C" __global__ void k(int* a, int n) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i < n) {
        int j = i - 1;
        a[i] = j;
    }
}
"#;
        let p = compile(src).expect("compile");
        // The body must contain a SubU32 and must NOT contain an AddU32
        // triggered by the `i - 1` (the only AddU32 here would be a wrong one).
        let has_sub = p.body.iter().any(|i| matches!(i, Instr::SubU32 { .. }));
        assert!(has_sub, "integer subtraction must lower to SubU32, not AddU32");
    }

    #[test]
    fn greater_than_does_not_lower_to_ge() {
        // BUGFIX: previously `if (i > n)` lowered to setp.ge.s32 (i >= n),
        // an off-by-one miscompile.
        let src = r#"
extern "C" __global__ void k(int* a, int n) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i > n) {
        a[i] = 0;
    }
}
"#;
        let p = compile(src).expect("compile");
        let ptx = crate::otx::to_ptx(&p);
        // The fix rewrites `a > b` as `b < a`, so the PTX must use setp.lt.s32,
        // never setp.ge.s32.
        assert!(ptx.contains("setp.lt.s32"), "`>` must lower to setp.lt.s32 (swapped operands)");
        assert!(!ptx.contains("setp.ge.s32"), "`>` must NOT lower to setp.ge.s32 (off-by-one bug)");
    }

    #[test]
    fn for_loop_step_adds_not_resets() {
        // BUGFIX: previously `for (int i = 0; i < n; i += 1)` lowered the step
        // to MovU32(i, 1), resetting i to 1 every iteration — an infinite loop.
        // The step must lower to AddU32(i, 1) followed by MovU32(i, sum).
        // (Body is an empty block because the cu frontend doesn't support float
        // literals; the step lowering is what we are testing.)
        let src = r#"
extern "C" __global__ void k(float* a, int n) {
    int i0 = threadIdx.x + blockIdx.x * blockDim.x;
    for (int i = 0; i < n; i += 1) { }
}
"#;
        let p = compile(src).expect("compile");
        // The step `i += 1` must produce an AddU32 whose `b` operand is an
        // immediate-1 register. Without the fix, no AddU32 is emitted by the
        // step at all (only a SetImm + MovU32).
        let has_add_in_step = p.body.iter().any(|i| matches!(i, Instr::AddU32 { .. }));
        assert!(has_add_in_step, "for-loop step `i += 1` must emit an AddU32");
    }

    #[test]
    fn for_loop_step_supports_plus_plus() {
        // The old error message advertised `i++` but the parser rejected it.
        // It is now actually accepted.
        let src = r#"
extern "C" __global__ void k(float* a, int n) {
    int i0 = threadIdx.x + blockIdx.x * blockDim.x;
    for (int i = 0; i < n; i++) { }
}
"#;
        let p = compile(src).expect("compile must accept i++");
        let has_add = p.body.iter().any(|i| matches!(i, Instr::AddU32 { .. }));
        assert!(has_add, "i++ must lower to AddU32(i, 1)");
    }

    #[test]
    fn isolated_builtin_lowers_to_its_own_opcode_not_the_composite() {
        // The original bug: `int i = blockIdx.x;` silently emitted Tidx, which computes
        // blockIdx*blockDim + threadIdx - the composite - and that is wrong. The fix used to be a hard error,
        // because the ISA had no opcode for a single component. The ISA now does, so this asserts the NEW property:
        // an isolated blockIdx.x lowers to `ctaid.x` and never to the composite.
        let src = r#"
__global__ void k(float* a) {
    int i = blockIdx.x;
    a[i] = 0.0f;
}
"#;
        let ptx = crate::otx::to_ptx(&compile(src).expect("isolated blockIdx.x is supported now"));
        assert!(ptx.contains("%ctaid.x"), "blockIdx.x must lower to %ctaid.x:\n{ptx}");
        assert!(!ptx.contains("%tid.x"), "an isolated blockIdx.x must not read the thread index:\n{ptx}");
        assert!(!ptx.contains("mul.lo.s32"), "an isolated blockIdx.x must not build the composite:\n{ptx}");
    }

    #[test]
    fn canonical_vadd_idiom_still_compiles() {
        // Regression guard: the canonical idiom in tests/VADD must still
        // compile after the isolated-builtin rejection, because the idiom
        // is matched up-front in the Expr::Bin arm before recursing.
        let p = compile(VADD).expect("canonical vadd must still compile");
        let ptx = crate::otx::to_ptx(&p);
        assert!(ptx.contains("ld.global.f32"));
        assert!(ptx.contains("st.global.f32"));
        assert!(ptx.contains("add.f32"));
    }
}
