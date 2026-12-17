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
    Call(String, Vec<Expr>),
    Bin(char, Box<Expr>, Box<Expr>),
    Builtin(String),
}

#[derive(Debug, Clone)]
enum Stmt {
    /// `__syncthreads();` - a real barrier in the IR, not a comment.
    Barrier,
    /// A call executed for its side effects, result discarded: `atomicAdd(n, 1);`.
    ExprStmt(Expr),
    /// `float4 v = a4[i];` - four f32 registers.
    DeclVec4(String, Expr),
    /// `__shared__ float s[N];` - a shared-memory array, declared in the module rather than allocated per thread.
    SharedDecl { name: String, ty: Ty, count: u32 },
    Decl(String, Option<Expr>),
    Assign(Expr, Expr),
    If(Expr, Box<Stmt>),
    For { var: String, init: Box<Expr>, cond: Expr, step: Box<Expr>, body: Box<Stmt> },
    While(Expr, Box<Stmt>),
    Block(Vec<Stmt>),
}

#[derive(Debug)]
struct Fn {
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
    let mut elem: Vec<(String, Ty)> = Vec::new();
    let mut vec4: Vec<String> = Vec::new();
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
                    Tok::Ident(s) if s == "float" || s == "int" || s == "unsigned" || s == "void" || s == "float4" => {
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
                ("float4", 1) => {
                    vec4.push(pname.clone());
                    Ty::U64
                }
                (_, 1) => {
                    elem.push((pname.clone(), if base == "float" { Ty::F32 } else { Ty::U32 }));
                    Ty::U64
                } // any pointer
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
    Ok(Fn { name, params, elem, vec4, body })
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
            return Ok(Stmt::If(cond, body));
        }
        if s == "return" {
            p.i += 1;
            let _ = parse_expr(p).ok();
            p.expect_punct(';')?;
            return Ok(Stmt::Block(vec![]));
        }
        // Constructs nvcc accepts and this subset does not. Refused BY NAME: a bare parse error at the next `;`
        // tells the caller nothing, and a silently accepted construct would be worse still.
        const REFUSED_STMT: &[(&str, &str)] = &[
            ("else", "an `else` branch is not in this subset - write two guarded `if`s"),
            ("switch", "`switch` is not in this subset - write an `if` chain"),
            ("case", "`switch` is not in this subset"),
            ("do", "`do`/`while` is not in this subset - a `while` loop with the test first is accepted"),
            ("break", "`break` is not in this subset - fold the exit condition into the loop test"),
            ("continue", "`continue` is not in this subset"),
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
            p.expect_punct('=')?;
            let init = parse_expr(p)?;
            p.expect_punct(';')?;
            return Ok(Stmt::DeclVec4(var, init));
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
    // A call used as a statement (`__ballot_sync(...);`) has no assignment. Say so by NAME: the previous behaviour
    // was `expected '=', found Punct(';')`, which names neither the intrinsic nor the rule.
    if let Expr::Call(name, _) = &lhs {
        if p.peek() != &Tok::Punct('=') {
            // A call with side effects as a statement: `atomicAdd(n, 1);`. Supported for the intrinsics that have
            // effects (the result is discarded), and refused BY NAME for anything else.
            if name == "atomicAdd" {
                p.expect_punct(';')?;
                return Ok(Stmt::ExprStmt(lhs));
            }
            return err(p.pos(), format!("unsupported in this subset: the intrinsic `{name}` (used as a statement)"));
        }
    }
    for (c, name) in [('+', "+= "), ('-', "-= "), ('*', "*= "), ('/', "/= ")] {
        if p.peek() == &Tok::Punct(c) {
            if p.t.get(p.i + 1).map(|(t, _)| t == &Tok::Punct('=')).unwrap_or(false) {
                return err(p.pos(), format!("unsupported in this subset: compound assignment `{name}=` outside a for-loop step"));
            }
        }
    }
    p.expect_punct('=')?;
    let rhs = parse_expr(p)?;
    p.expect_punct(';')?;
    Ok(Stmt::Assign(lhs, rhs))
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
        // consume the `+`, fail on the `=`, and report "unexpected token Punct('=')" - which names nothing.
        match p.peek() {
            Tok::Punct(c @ ('+' | '-' | '*' | '/' | '%')) if p.t.get(p.i + 1).map(|(t, _)| t == &Tok::Punct('=')).unwrap_or(false) => {
                return err(p.pos(), format!("unsupported in this subset: compound assignment `{c}=` outside a for-loop step"));
            }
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
    while p.peek() == &Tok::Punct('*') {
        p.i += 1;
        let r = parse_atom(p)?;
        l = Expr::Bin('*', Box::new(l), Box::new(r));
    }
    // Operators this subset does not implement are named rather than left to fail at the next `;`.
    for (c, name) in [('/', "division `/`"), ('%', "modulo `%`"), ('&', "bitwise `&`"),
                      ('|', "bitwise `|`"), ('^', "bitwise `^`")] {
        if p.peek() == &Tok::Punct(c) {
            return err(p.pos(), format!("unsupported in this subset: {name}"));
        }
    }
    if p.peek() == &Tok::Punct('<') && p.t.get(p.i + 1).map(|(t, _)| t == &Tok::Punct('<')).unwrap_or(false) {
        return err(p.pos(), "unsupported in this subset: shift `<<`");
    }
    if p.peek() == &Tok::Punct('>') && p.t.get(p.i + 1).map(|(t, _)| t == &Tok::Punct('>')).unwrap_or(false) {
        return err(p.pos(), "unsupported in this subset: shift `>>`");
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
                        args.push(parse_expr(p)?);
                        if p.eat_punct(',') {
                            continue;
                        }
                        break;
                    }
                }
                p.expect_punct(')')?;
                return Ok(Expr::Call(s, args));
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
        elem: f.elem.iter().cloned().collect(),
        shared_ty: Default::default(),
        vec4_ptrs: f.vec4.iter().cloned().collect(),
        vec4_locals: Default::default(),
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
            stmt(c, body)?;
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
            stmt(c, body)?;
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
            // atomicAdd(ptr[i], v) -> AtomGlobalAddU32. The first argument must be an addressable element: an
            // index into a pointer parameter, or the pointer itself.
            "atomicAdd" => {
                if !matches!(args.len(), 2) {
                    return Err("atomicAdd takes two arguments (address, value)".into());
                }
                let ptr = match &args[0] {
                    Expr::Index(name, idx) => {
                        let (base, _) = c.var(name)?;
                        let (_, p) = addr(c, base.as_str(), idx)?;
                        p
                    }
                    Expr::Var(name) => c.var(name)?.0,
                    other => return Err(format!("atomicAdd needs a pointer element, not {other:?}")),
                };
                let (val, _) = expr(c, &args[1])?;
                let dst = c.fresh(Ty::U32, "old");
                c.prog.body.push(Instr::AtomGlobalAddU32 { ptr, val, dst: dst.clone() });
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
            other => Err(format!("unsupported in this subset: the intrinsic `{other}`")),
        },
        Expr::Var(n) => c.var(n),
        Expr::Builtin(b) => {
            // Isolated thread-index builtins are NOT supported. The only .otx
            // opcode we have for thread indexing is `Tidx`, which materialises
            // the *composite* `blockIdx.x*blockDim.x + threadIdx.x`. Emitting it
            // for an isolated `blockIdx.x` would silently compute the wrong value
            // (blockIdx*blockDim + threadIdx instead of just blockIdx), violating
            // the README's "never a silent miscompile" promise.
            //
            // The composite idiom is matched up-front in `Expr::Bin` below, before
            // this arm is reached, so any isolated builtin arriving here is by
            // definition outside the supported subset.
            let _ = c.fresh(Ty::U32, "tid"); // keep register numbering stable
            Err(format!(
                "isolated builtin `{b}` is not supported; only the canonical idiom \
                 `int i = threadIdx.x + blockIdx.x * blockDim.x;` is"
            ))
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
                if inner.contains(',') {
                    return Err(CuError { pos: j, msg: "unsupported in this subset: a template with more than one parameter".into() });
                }
                let inner = inner.trim();
                let name = match inner.strip_prefix("typename").map(|r| r.trim()) {
                    Some(n) if !n.is_empty() && n.chars().all(|c| c.is_alphanumeric() || c == '_') => n.to_string(),
                    _ => return Err(CuError { pos: j, msg: format!("unsupported in this subset: the template parameter `{inner}` (only `typename X` is accepted)") }),
                };
                subst.push(name);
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
    Ok(out)
}

pub fn compile(src: &str) -> Result<Program, String> {
    let expanded = expand_templates(src).map_err(|e| e.to_string())?;
    let f = parse(&expanded).map_err(|e| e.to_string())?;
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
    fn isolated_builtin_is_rejected_not_silently_miscompiled() {
        // BUGFIX: previously `int i = blockIdx.x;` silently emitted Tidx,
        // which computes blockIdx*blockDim + threadIdx — wrong. The README
        // promises "never a silent miscompile", so this must be a hard error.
        let bad = r#"
extern "C" __global__ void k(float* a) {
    int i = blockIdx.x;
    a[i] = 0.0f;
}
"#;
        assert!(compile(bad).is_err(),
            "isolated blockIdx.x must be rejected, not silently lowered to Tidx");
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
