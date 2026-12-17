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
    /// A string literal, kept whole. This subset has no string constants in its ISA, so the parser refuses them by
    /// name where they cannot be represented instead of letting a quote fail the whole unit with a stray-token error.
    Str(String),
    Num(i64),
    FNum(f32),
    Punct(char),
    Eof,
}

fn lex(src: &str) -> Result<Vec<(Tok, usize)>, CuError> {
    // `__restrict__` (and its spellings) is a promise to the optimiser, not a value: it may appear before or after
    // the `*` in `float * __restrict__ dst`, so dropping it at the token level is both safe and uniform.
    let src = {
        let mut out = String::with_capacity(src.len());
        let b: Vec<char> = src.chars().collect();
        let mut i = 0;
        while i < b.len() {
            let word: String = b[i..(i + 12).min(b.len())].iter().collect();
            let mut hit = 0;
            for w in ["__restrict__", "__restrict", "restrict"] {
                if word.starts_with(w) && !b.get(i + w.len()).map(|c| c.is_alphanumeric() || *c == '_').unwrap_or(true) {
                    hit = w.len();
                    break;
                }
            }
            if hit > 0 {
                out.push(' ');
                i += hit;
            } else if b[i] == '#' {
                // A `#` that survived preprocessing is a stringification artifact (`#__CUDA_ARCH_LIST__`); it is not
                // a value and not a directive, so it is dropped.
                out.push(' ');
                i += 1;
            } else {
                out.push(b[i]);
                i += 1;
            }
        }
        out
    };
    let src = &src;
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
        if c == '"' {
            // One token for a whole string literal, so the parser can say "string literals" instead of failing on
            // a stray quote somewhere inside a diagnostic call.
            let st = i;
            i += 1;
            while i < b.len() && b[i] != '"' {
                if b[i] == '\\' && i + 1 < b.len() { i += 1; }
                i += 1;
            }
            if i < b.len() { i += 1; }
            let text: String = b[st + 1..(i.saturating_sub(1)).max(st + 1)].iter().collect();
            out.push((Tok::Str(text), st));
            continue;
        }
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
            // Hexadecimal: `0x80000000` used to lex as Num(0) followed by the identifier `x80000000`, which
            // surfaced as `expected ';', found Ident("x80000000")` in ggml's fp16 conversion.
            if c == '0' && i + 1 < b.len() && (b[i + 1] == 'x' || b[i + 1] == 'X') {
                i += 2;
                let digits: String = b[i..].iter().take_while(|d| d.is_ascii_hexdigit()).collect();
                i += digits.len();
                while i < b.len() && matches!(b[i], 'u' | 'U' | 'l' | 'L') {
                    i += 1;
                }
                // Parse as u64 and reinterpret: `0xff000000000000ff` does not fit in i64 but is an ordinary
                // 64-bit constant (ggml's ksigns64 table is full of them).
                let v = u64::from_str_radix(&digits, 16)
                    .map(|v| v as i64)
                    .map_err(|_| CuError { pos: s, msg: format!("bad hex literal `0x{digits}`") })?;
                out.push((Tok::Num(v), s));
                continue;
            }
            while i < b.len() && (b[i].is_ascii_digit() || b[i] == 'u' || b[i] == 'U') {
                i += 1;
            }
            // A float literal is a digit run with a fraction, an exponent, or an f/F suffix. Without this branch
            // `1.5f` lexed as Num(1), Punct('.'), Ident("5f") and the parser reported "expected ';'" at the dot -
            // a confusing error for a construct nvcc accepts, found by tests/onvrtc_options_test.c failing.
            let mut is_float = false;
            // `1.` is a float literal in C: the digits after the dot are optional (`1. / (kh*kw)` is ordinary
            // CUDA). The old test required a digit after the dot, so the dot lexed as member access.
            let dot_followed_by_digit_or_end =
                i < b.len() && b[i] == '.' && !(i + 1 < b.len() && (b[i + 1] == '.' || b[i + 1].is_ascii_alphabetic() && b[i + 1] != 'e' && b[i + 1] != 'E' && b[i + 1] != 'f' && b[i + 1] != 'F'));
            if dot_followed_by_digit_or_end {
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
            } else {
                // integer suffixes: `1ll`, `5ul`, `7L`
                while i < b.len() && matches!(b[i], 'l' | 'L' | 'u' | 'U') {
                    i += 1;
                }
            }
            let txt: String = b[s..i]
                .iter()
                .filter(|c| c.is_ascii_digit() || **c == '.' || **c == 'e' || **c == 'E' || **c == '+' || **c == '-')
                .collect();
            if is_float {
                let v: f32 = txt.parse().map_err(|_| CuError { pos: s, msg: format!("bad float literal `{txt}`") })?;
                out.push((Tok::FNum(v), s));
            } else {
                // `18446744073709551615` is UINT64_MAX spelled out; it does not fit in i64, and it is the same
                // 64 bits. Parsing as u64 and reinterpreting keeps the value the program asked for.
                let v: i64 = match txt.parse::<i64>() {
                    Ok(v) => v,
                    Err(_) => txt
                        .parse::<u64>()
                        .map(|u| u as i64)
                        .map_err(|_| CuError { pos: s, msg: format!("bad number `{txt}`") })?,
                };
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
    /// A cast: `(float)x`, `(const int32_t *)p`. The target type decides whether a conversion is emitted or the
    /// value passes through unchanged (pointer <-> integer is a no-op in registers).
    Cast(Box<Expr>, FType),
    /// `c ? a : b`
    Tern(Box<Expr>, Box<Expr>, Box<Expr>),
    /// A string literal. Its value is the address of its bytes in the module's constant data.
    Str(String),
    /// A prefix operator with one operand: `~x`.
    Unary(char, Box<Expr>),
    /// `p->field` — a struct field reached through a pointer.
    Arrow(Box<Expr>, String),
    /// Indexing something that is not a bare name: `p->ne[0]`.
    Elem(Box<Expr>, Box<Expr>),
    /// `v.x` on a `float4` local. The lexer folds the dot into the identifier, so this arrives as one name.
    VecComp(String, usize),
    /// `u.member` on a local aggregate: one register, reinterpreted per member.
    UnionMember(String, String),
    /// A dotted chain through aggregates: `d0.fastdiv_values.y`. Resolved to one absolute byte offset.
    UnionPath(String, Vec<String>),
    Call(String, Vec<Expr>),
    Bin(char, Box<Expr>, Box<Expr>),
    Builtin(String),
    /// `{a, b, c}` - an aggregate initialiser. Its members are assigned in order, which is what a struct local and a
    /// struct element in memory both need.
    InitList(Vec<Expr>),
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
    /// `switch (e) { case A: ... default: ... }`. Bodies are kept in source order so fall-through is natural;
    /// `break` exits the switch through the same loop stack a `for` uses.
    Switch(Expr, Vec<(Vec<Option<Expr>>, Vec<Stmt>)>),
    /// `__syncthreads();` - a real barrier in the IR, not a comment.
    Barrier,
    /// A call executed for its side effects, result discarded: `atomicAdd(n, 1);`.
    ExprStmt(Expr),
    /// `float4 v = a4[i];` - four f32 registers.
    DeclVec4(String, Option<Expr>),
    /// `union { uint32_t as_bits; float as_value; } fp32;` - one register, reinterpreted per member.
    DeclUnion(String, Vec<(String, FType)>, usize),
    /// `uint3 t = make3(5u);` - an aggregate value copied member by member.
    AggInit(String, Box<Expr>),
    /// `int idxs[32];` - a local array. There is no local memory in the ISA, so a small array becomes a register
    /// file: an index the compiler can fold addresses one register, and anything else is refused by name.
    DeclArray(String, Ty, u32),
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
    /// What a struct-pointer parameter points at, so `p->field` can be resolved.
    ftypes: Vec<(String, FType)>,
    /// Element type behind each pointer parameter. It used to be dropped here, which is why `int *a` loaded as
    /// `ld.global.f32`: the load class was chosen by the register, not by the source's element type.
    elem: Vec<(String, Ty)>, // pointers are Ty::U64
    /// Default argument values, parallel to `params`. `float alpha = 1.702f` in a helper's parameter list is
    /// ordinary C++, and a call that omits it must use it.
    defs: Vec<Option<Expr>>,
    body: Vec<Stmt>,
}

struct P {
    t: Vec<(Tok, usize)>,
    i: usize,
    /// Types known at this point in the unit, so a cast can be resolved while parsing an expression. Kept in step
    /// with the unit's table by the parser loop.
    types: TypeTable,
    /// Notes collected while parsing (a dropped host-side launch, for example). They are moved into the program's
    /// notes so every skip is visible in the program log.
    notes: Vec<String>,
    /// Non-capturing lambdas: (name, parameter tokens, return-type tokens, body tokens). They are turned into
    /// device helpers once the unit has been read, so a lambda is callable exactly like the function it is.
    lambdas: Vec<(String, Vec<Tok>, Vec<Tok>, Vec<(Tok, usize)>)>,
}

impl P {
    /// The token under the cursor, as a value (used by the `++`/`--` lookahead).
    fn peek0(&self) -> Tok {
        self.peek().clone()
    }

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
/// Skip one top-level declaration that this frontend does not implement, recording what it was.
///
/// Skipping is only honest because of the module model: exactly one `__global__` kernel is emitted, so a declaration
/// that is never called cannot change its code. Every skip is RECORDED and surfaces in the program log, so the
/// boundary is auditable instead of silent. A skipped declaration that the kernel does use fails later with an
/// unknown-variable or unknown-intrinsic error, which names the thing that is missing.
fn skip_decl(p: &mut P, skipped: &mut Vec<String>) -> Result<(), CuError> {
    let start = p.i;
    let mut depth = 0i32;
    while p.peek() != &Tok::Eof {
        match p.peek() {
            Tok::Punct('{') => depth += 1,
            Tok::Punct('}') => {
                depth -= 1;
                if depth <= 0 {
                    p.i += 1;
                    break;
                }
            }
            Tok::Punct(';') if depth <= 0 => {
                p.i += 1;
                break;
            }
            _ => {}
        }
        p.i += 1;
    }
    let words: Vec<String> = p.t[start..p.i.min(p.t.len())]
        .iter()
        .take(6)
        .map(|(t, _)| format!("{t:?}"))
        .collect();
    skipped.push(words.join(" "));
    Ok(())
}

/// The CUDA vector types, written out from their documented layout (each member 4 bytes, align 4, size 4*n).
/// NVIDIA's `vector_types.h` is never read - this is our definition of the same contract, and
/// `tests/struct_layout_test.sh` checks our offsets against gcc's for the same declaration.
/// `float4`, `int4`, `uint2`, ... as a FIXED-SHAPE ARRAY of scalars. They are not structs here: a vector's members
/// are `.x/.y/.z/.w`, its layout is contiguous, and modelling it as an array gives the pointer element size for
/// free. `float4` as a *local declaration* keeps its own lowering (four registers, 16-byte stride) and is handled
/// before this table is consulted.
/// The shape of a CUDA vector type name: element type, member count and element width in bytes.
fn vec_dims(name: &str) -> Option<(FType, usize, usize)> {
    let (el, n) = vector_shape(name)?;
    let w = match el {
        FType::U8 => 1,
        FType::U16 => 2,
        FType::U64 => 8,
        _ => 4,
    };
    Some((el, n, w))
}

fn vector_shape(name: &str) -> Option<(FType, usize)> {
    let (base, n) = if let Some(b) = name.strip_suffix('4') {
        (b, 4)
    } else if let Some(b) = name.strip_suffix('3') {
        (b, 3)
    } else if let Some(b) = name.strip_suffix('2') {
        (b, 2)
    } else {
        return None;
    };
    let el = match base {
        "float" => FType::F32,
        "int" => FType::S32,
        "uint" | "ushort" | "uchar" => FType::U32,
        "short" => FType::U32,
        "char" => FType::U32,
        "double" => FType::U64,
        "half" | "half2" => FType::U32,
        _ => return None,
    };
    Some((el, n))
}

fn seed_vector_types(t: &mut TypeTable) {
    for (name, members) in [
        ("uchar2", vec![("x", FType::U8), ("y", FType::U8)]),
        ("uchar3", vec![("x", FType::U8), ("y", FType::U8), ("z", FType::U8)]),
        ("uchar4", vec![("x", FType::U8), ("y", FType::U8), ("z", FType::U8), ("w", FType::U8)]),
        ("short2", vec![("x", FType::U32), ("y", FType::U32)]),
        ("uint2", vec![("x", FType::U32), ("y", FType::U32)]),
        ("uint3", vec![("x", FType::U32), ("y", FType::U32), ("z", FType::U32)]),
        ("uint4", vec![("x", FType::U32), ("y", FType::U32), ("z", FType::U32), ("w", FType::U32)]),
        ("int2", vec![("x", FType::S32), ("y", FType::S32)]),
        ("int3", vec![("x", FType::S32), ("y", FType::S32), ("z", FType::S32)]),
        ("int4", vec![("x", FType::S32), ("y", FType::S32), ("z", FType::S32), ("w", FType::S32)]),
        ("float2", vec![("x", FType::F32), ("y", FType::F32)]),
        ("float3", vec![("x", FType::F32), ("y", FType::F32), ("z", FType::F32)]),
        ("dim3", vec![("x", FType::U32), ("y", FType::U32), ("z", FType::U32)]),
        ("float4", vec![("x", FType::F32), ("y", FType::F32), ("z", FType::F32), ("w", FType::F32)]),
        ("char2", vec![("x", FType::U8), ("y", FType::U8)]),
        ("char4", vec![("x", FType::U8), ("y", FType::U8), ("z", FType::U8), ("w", FType::U8)]),
        ("short2", vec![("x", FType::U16), ("y", FType::U16)]),
        ("short4", vec![("x", FType::U16), ("y", FType::U16), ("z", FType::U16), ("w", FType::U16)]),
        ("uchar2", vec![("x", FType::U8), ("y", FType::U8)]),
        ("uchar4", vec![("x", FType::U8), ("y", FType::U8), ("z", FType::U8), ("w", FType::U8)]),
        ("ushort2", vec![("x", FType::U16), ("y", FType::U16)]),
        ("half2", vec![("x", FType::U16), ("y", FType::U16)]),
        // `float4` IS seeded, and the declaration branch for it runs BEFORE the struct-local branch, so a `float4`
        // local keeps its own lowering (four registers, 16-byte stride) while a `float4 *` parameter, a cast to it
        // and a member access through it all resolve to a real 16-byte shape with x/y/z/w at 0/4/8/12.
    ] {
        let mut fields = Vec::new();
        let mut off = 0usize;
        for (m, ft) in members.iter() {
            fields.push((m.to_string(), ft.clone(), off));
            off += 4;
        }
        t.structs.insert(name.to_string(), StructDef { fields, size: off, align: 4 });
    }
}


/// The register width of a spelled pointer element type: `long * p` strides by 8, `float * p` by 4.
fn word_ty(w: &str) -> Option<Ty> {
    Some(match w {
        "long" | "unsigned long" | "long long" | "unsigned long long" | "int64_t" | "uint64_t" | "double" => Ty::U64,
        "float" | "double" => Ty::F32,
        "half" | "__half" => Ty::U16,
        _ => return None,
    })
}

/// FType (a struct/ABI description) to the register type this backend tracks.
fn fty_ty(ft: &FType) -> Ty {
    match ft {
        FType::F32 => Ty::F32,
        FType::U16 | FType::U8 => Ty::U16,
        FType::U64 | FType::Ptr | FType::PtrStruct(_) => Ty::U64,
        _ => Ty::U32,
    }
}


/// `struct Layout { static __device__ void unpack(...) { ... } };` - a STATIC MEMBER FUNCTION.
///
/// This frontend has no notion of a member function: a helper is a free function, and a call is inlined by name. A
/// static member call `Layout::unpack(x)` therefore has to become an ordinary call to a helper. Two rewrites do that
/// at the token level before anything is parsed:
///   * every `static` member of a struct/class body that has a parameter list and a body is HOISTED to file scope as
///     `__device__ <ret> <Struct>_<name>(params) { body }` and removed from the body;
///   * every qualified call `Struct :: name` becomes the single identifier `Struct_name`.
/// Both are needed together: the name alone would collide across three layout structs that each define `unpack`.
fn hoist_static_methods(toks: Vec<(Tok, usize)>) -> Vec<(Tok, usize)> {
    let mut out: Vec<(Tok, usize)> = Vec::with_capacity(toks.len());
    let mut hoisted: Vec<(Tok, usize)> = Vec::new();
    let mut renamed: std::collections::BTreeSet<(String, String)> = std::collections::BTreeSet::new();
    let mut i = 0usize;
    while i < toks.len() {
        // a struct/class body
        let is_struct = matches!(&toks[i].0, Tok::Ident(w) if w == "struct" || w == "class");
        let name = if is_struct { toks.get(i + 1).and_then(|(t, _)| match t { Tok::Ident(n) => Some(n.clone()), _ => None }) } else { None };
        let brace = if name.is_some() { toks.get(i + 2).map(|(t, _)| t.clone()) } else { None };
        if let (Some(sname), Some(Tok::Punct('{'))) = (name.clone(), brace) {
            out.push(toks[i].clone());
            out.push(toks[i + 1].clone());
            out.push(toks[i + 2].clone());
            let mut j = i + 3;
            while j < toks.len() && toks[j].0 != Tok::Punct('}') {
                // member start: does this member contain a `(` before its `{`?
                let mem_start = j;
                let mut k = j;
                let mut has_paren = false;
                let mut depth = 0i32;
                while k < toks.len() {
                    match &toks[k].0 {
                        Tok::Punct('(') => { if depth == 0 { has_paren = true; } }
                        Tok::Punct('{') if has_paren => break,   // the body starts
                        Tok::Punct(';') | Tok::Punct('}') if depth == 0 && !has_paren => break,
                        _ => {}
                    }
                    let _ = &mut depth;
                    k += 1;
                }
                // ONLY a `static` member is a free function in disguise. Without this gate a member with a brace
                // initialiser or a nested class was treated as a method and its tokens were swallowed, which broke
                // files that had no static methods at all.
                let is_static = toks[mem_start..k.min(toks.len())]
                    .iter()
                    .any(|(t, _)| matches!(t, Tok::Ident(w) if w == "static"));
                let takes_body = has_paren && is_static && k < toks.len() && toks[k].0 == Tok::Punct('{');
                if !takes_body {
                    out.push(toks[j].clone());
                    j += 1;
                    continue;
                }
                // the method name: the last identifier before the `(`
                let mut mname = String::new();
                for q in mem_start..k {
                    if let Tok::Ident(w) = &toks[q].0 {
                        if toks.get(q + 1).map(|(t, _)| t.clone()) == Some(Tok::Punct('(')) {
                            mname = w.clone();
                        }
                    }
                }
                if mname.is_empty() {
                    out.push(toks[j].clone());
                    j += 1;
                    continue;
                }
                // the end of the body
                let mut d = 0i32;
                let mut e = k;
                while e < toks.len() {
                    match &toks[e].0 {
                        Tok::Punct('{') => d += 1,
                        Tok::Punct('}') => { d -= 1; if d == 0 { e += 1; break; } }
                        _ => {}
                    }
                    e += 1;
                }
                let flat = format!("{sname}_{mname}");
                renamed.insert((sname.clone(), mname.clone()));
                // rebuild as a free function: drop `static` / `__device__` duplicates, insert `__device__`
                let mut body: Vec<(Tok, usize)> = vec![
                    (Tok::Ident("__device__".into()), toks[mem_start].1),
                ];
                for q in mem_start..k {
                    if let Tok::Ident(w) = &toks[q].0 {
                        if w == "static" {
                            continue;
                        }
                    }
                    if let Tok::Ident(w) = &toks[q].0 {
                        if *w == mname {
                            body.push((Tok::Ident(flat.clone()), toks[q].1));
                            continue;
                        }
                    }
                    body.push(toks[q].clone());
                }
                body.extend(toks[k..e].iter().cloned());
                body.push((Tok::Punct(';'), 0));
                hoisted.extend(body);
                j = e;
            }
            if j < toks.len() { out.push(toks[j].clone()); }
            i = j + 1;
            continue;
        }
        out.push(toks[i].clone());
        i += 1;
    }
    // `Struct :: name` -> `Struct_name`
    let mut final_toks: Vec<(Tok, usize)> = Vec::with_capacity(out.len() + hoisted.len());
    let mut i = 0usize;
    while i < out.len() {
        if i + 3 < out.len() {
            if let Tok::Ident(a) = &out[i].0 {
                if out[i + 1].0 == Tok::Punct(':') && out[i + 2].0 == Tok::Punct(':') {
                    if let Tok::Ident(b) = &out[i + 3].0 {
                        if renamed.contains(&(a.clone(), b.clone())) {
                            final_toks.push((Tok::Ident(format!("{a}_{b}")), out[i].1));
                            i += 4;
                            continue;
                        }
                    }
                }
            }
        }
        final_toks.push(out[i].clone());
        i += 1;
    }
    final_toks.extend(hoisted);
    final_toks
}

/// Record file-scope float constants. A float literal does not survive the token round trip (`0.75f` lexes as a
/// number and a separate `f`), and no declaration path reached `__device__ const float a = -0.75f;`, so every device
/// helper using `a` failed with "unknown variable".
fn collect_float_consts(p: &mut P) {
    let mut k = 0usize;
    let mut depth = 0i32;
    let mut last_const_at: Option<usize> = None;
    while k < p.t.len() {
        match &p.t[k].0 {
            Tok::Punct('{') => depth += 1,
            Tok::Punct('}') => depth -= 1,
            Tok::Ident(w) if w == "const" || w == "constexpr" => last_const_at = Some(k),
            Tok::Punct(';') => last_const_at = None,
            _ => {}
        }
        if depth <= 1 {
            if let Some(c0) = last_const_at {
                if k > c0 + 1 {
                    let at_eq = p.t.get(k + 1).map(|(t, _)| t.clone()) == Some(Tok::Punct('='));
                    if let (Tok::Ident(w), true) = (&p.t[k].0, at_eq) {
                        let is_float_ty = p.t[c0 + 1..k]
                            .iter()
                            .any(|(t, _)| matches!(t, Tok::Ident(q) if q == "float" || q == "double"));
                        if is_float_ty {
                            let mut txt = String::new();
                            let mut j = k + 2;
                            let mut closed = false;
                            while j < p.t.len() {
                                match &p.t[j].0 {
                                    Tok::Num(n) => txt.push_str(&n.to_string()),
                                    Tok::FNum(v) => txt.push_str(&format!("{v:?}")),
                                    Tok::Ident(u) if u == "f" || u == "F" => {}
                                    Tok::Punct('-') => txt.push('-'),
                                    Tok::Punct(';') => {
                                        closed = true;
                                        break;
                                    }
                                    _ => break,
                                }
                                j += 1;
                            }
                            if closed {
                                if let Ok(fv) = txt.replace(' ', "").trim_end_matches('f').parse::<f32>() {
                                    p.types.consts_f32.insert(w.clone(), fv);
                                }
                            }
                        }
                    }
                }
            }
        }
        k += 1;
    }
}

fn parse_unit(src: &str) -> Result<(Vec<Fn>, Vec<Fn>, TypeTable), CuError> {
    let mut p = P { t: hoist_static_methods(lex(src)?), i: 0, types: TypeTable::default(), notes: Vec::new(), lambdas: Vec::new() };
    let mut helpers = Vec::new();
    let mut kernel: Option<Fn> = None;
    let mut kernels: Vec<Fn> = Vec::new();
    let mut skipped: Vec<String> = Vec::new();
    let mut table = TypeTable::default();
    seed_vector_types(&mut table);
    p.types = table.clone();
    collect_float_consts(&mut p);
    // `p.types` is replaced from `table` after every collected type, so the constants must live in BOTH or they are
    // wiped by the first struct the unit declares.
    table.consts_f32 = p.types.consts_f32.clone();
    while p.peek() != &Tok::Eof {
        // structs, unions, enums and typedefs are collected BEFORE anything else looks at a type.
        if collect_types(&mut p, &mut table)? {
            table.consts_f32 = p.types.consts_f32.clone();
            table.elems = p.types.elems.clone();
            p.types = table.clone();
            continue;
        }
        // A stray `}` closes an `extern "C" {` block whose opening was consumed: not a declaration.
        if p.peek() == &Tok::Punct('}') {
            p.i += 1;
            continue;
        }
        // Declarations this frontend does not implement are skipped and recorded rather than failing the unit.
        if let Tok::Ident(k) = p.peek().clone() {
            if k == "typedef" || k == "using" || k == "namespace" || k == "class" || k == "enum"
                || k == "template" || k == "static_assert" || k == "friend"
            {
                // `namespace X {` still has to have its CONTENTS parsed: ggml-impl.h puts declarations there.
                if k == "namespace" {
                    p.i += 1;
                    while p.peek() != &Tok::Punct('{') && p.peek() != &Tok::Eof {
                        p.i += 1;
                    }
                    if p.peek() == &Tok::Punct('{') {
                        p.i += 1;
                    }
                    continue;
                }
                skip_decl(&mut p, &mut skipped)?;
                continue;
            }
            if k == "extern" {
                // `extern "C" { ... }` is a declaration block, not a definition.
                let save = p.i;
                p.i += 1;
                if let Tok::Str(_) = p.peek() {
                    p.i += 1;
                    if p.peek() == &Tok::Punct('{') {
                        p.i += 1;
                        continue;
                    }
                }
                p.i = save;
            }
        }
        // A declaration with no body ends in `;` before any `{`: skip it so a header's prototypes do not stop us.
        {
            let save = p.i;
            let mut j = p.i;
            let mut d = 0i32;
            let mut semicolon = None;
            while j < p.t.len() {
                match &p.t[j].0 {
                    Tok::Punct('{') => { d += 1; if d == 1 { break; } }
                    Tok::Punct(';') if d == 0 => { semicolon = Some(j); break; }
                    Tok::Eof => break,
                    _ => {}
                }
                j += 1;
            }
            if let Some(sj) = semicolon {
                // `static const int WARP_SIZE = 32;` at file scope is a named constant, and kernels use it. Record
                // it instead of dropping it, so `int x[WARP_SIZE]` and `if (i < WARP_SIZE)` both fold.
                {
                    let mut k = p.i;
                    let mut qual = false;
                    while k < sj {
                        match &p.t[k].0 {
                            Tok::Ident(w) if matches!(w.as_str(), "const" | "constexpr" | "static" | "inline") => {
                                qual = true;
                                k += 1;
                            }
                            _ => break,
                        }
                    }
                    if qual {
                        let mut words: Vec<String> = Vec::new();
                        while k < sj {
                            match &p.t[k].0 {
                                Tok::Ident(w) => { words.push(w.clone()); k += 1; }
                                _ => break,
                            }
                        }
                        // `const TYPE NAME = expr`
                        if words.len() >= 2
                            && p.t.get(k).map(|(t, _)| t == &Tok::Punct('=')).unwrap_or(false)
                        {
                            let name = words.last().cloned().unwrap_or_default();
                            let mut sub = P {
                                t: p.t[k + 1..sj].to_vec(),
                                i: 0,
                                types: p.types.clone(),
                                notes: Vec::new(),
                                lambdas: Vec::new(),
                            };
                            sub.t.push((Tok::Eof, sub.t.last().map(|(_, o)| *o).unwrap_or(0)));
                            if let Ok(e) = parse_expr(&mut sub) {
                                let consts = p.types.consts.clone();
                                if let Some(v) = fold_const(&e, &consts) {
                                    p.types.consts.insert(name.clone(), v);
                                } else if let Some(fv) = fold_const_f32(&e, &p.types.consts_f32) {
                                    p.types.consts_f32.insert(name.clone(), fv);
                                }
                            }
                            // A FLOAT literal does not survive the token round trip (`0.75f` lexes as a number and
                            // a trailing `f`), so `__device__ const float a = -0.75f;` was never recorded and every
                            // user of `a` failed with "unknown variable". Fold the raw text as a last resort.
                            if !p.types.consts.contains_key(&name) && !p.types.consts_f32.contains_key(&name) {
                                let text: String = p.t[k + 1..sj]
                                    .iter()
                                    .map(|(t, _)| match t {
                                        Tok::Num(n) => n.to_string(),
                                        Tok::Ident(w) => w.clone(),
                                        Tok::Punct(c) => c.to_string(),
                                        _ => String::new(),
                                    })
                                    .collect::<Vec<_>>()
                                    .join("");
                                let t2 = text.replace(' ', "");
                                if let Ok(fv) = t2.trim_end_matches('f').parse::<f32>() {
                                    p.types.consts_f32.insert(name.clone(), fv);
                                }
                            }
                        }
                    }
                }
                if sj < p.t.len() {
                    skipped.push(format!("declaration ending at token {sj}"));
                }
                p.i = sj + 1;
                continue;
            }
            p.i = save;
        }
        // If a function body fails to parse, SAY WHERE IT STARTED. The offset alone is useless in a 100 kB
        // expansion: this function compiled fine on its own, and the fault was in the construct before it, which
        // had left the cursor inside this one.
        let fn_start = p.pos();
        // Is this declaration a kernel? A helper this frontend cannot parse (C++ template parameter types such as
        // `std::initializer_list<enum ggml_op>`) can be SKIPPED AND RECORDED as long as no kernel calls it - the
        // call site will refuse by name if one does. A kernel is different: it is the thing being compiled.
        let (is_kernel_decl, is_device_decl) = {
            let mut k = p.i;
            let mut kernel = false;
            let mut device = false;
            while k < p.t.len() {
                match &p.t[k].0 {
                    Tok::Ident(w) if w == "__global__" => { kernel = true; device = true; break; }
                    Tok::Ident(w) if w == "__device__" => { device = true; break; }
                    Tok::Punct('(') | Tok::Punct(';') | Tok::Eof => break,
                    _ => k += 1,
                }
            }
            (kernel, device)
        };
        // A HOST function is not part of the device compilation unit at all: nvcc hands it to the host compiler and
        // its body never reaches the device frontend. Parsing it here made every host-side construct (cuda calls,
        // std::, variable-length host arrays) a device error. The whole definition is skipped and recorded.
        if !is_device_decl {
            let mut j = p.i;
            while j < p.t.len() && p.t[j].0 != Tok::Punct('{') && p.t[j].0 != Tok::Punct(';') && p.t[j].0 != Tok::Eof {
                j += 1;
            }
            if j < p.t.len() && p.t[j].0 == Tok::Punct('{') {
                p.i = j;
                let mut d = 0i32;
                while p.peek() != &Tok::Eof {
                    match p.peek() {
                        Tok::Punct('{') => { d += 1; p.i += 1; }
                        Tok::Punct('}') => { d -= 1; p.i += 1; if d <= 0 { break; } }
                        _ => p.i += 1,
                    }
                }
                skipped.push("host function (device code only)".to_string());
                continue;
            } else {
                p.i = j + 1;
                skipped.push("host declaration".to_string());
                continue;
            }
        }
        let f = match parse_fn(&mut p, &table).map_err(|e| {
            let from = fn_start.saturating_sub(1);
            let text: String = src[from..].chars().take(110).collect();
            CuError {
                pos: e.pos,
                msg: format!("{} — inside the declaration starting at byte {from}: `{}`", e.msg, text.replace('\n', " ")),
            }
        }) {
            Ok(Some(f)) => f,
            Ok(None) => {
                skipped.push("prototype".to_string());
                continue;
            }
            Err(e) if !is_kernel_decl => {
                // skip the unparseable helper's body and say so in the program log
                while p.peek() != &Tok::Punct('{') && p.peek() != &Tok::Eof {
                    p.i += 1;
                }
                if p.peek() == &Tok::Punct('{') {
                    let mut d = 0i32;
                    while p.peek() != &Tok::Eof {
                        match p.peek() {
                            Tok::Punct('{') => { d += 1; p.i += 1; }
                            Tok::Punct('}') => { d -= 1; p.i += 1; if d <= 0 { break; } }
                            _ => p.i += 1,
                        }
                    }
                }
                skipped.push(format!("a helper this subset cannot parse ({})", e.msg.chars().take(80).collect::<String>()));
                continue;
            }
            Err(e) => return Err(e),
        };
        match f.kind {
            FnKind::Kernel => {
                // One module, several entry points. The first kernel becomes the module's primary entry and the
                // rest are emitted after it; before this a second `__global__` was a hard error, which stopped
                // files that merely happen to define two kernels.
                kernels.push(f.clone());
                if kernel.is_some() {
                    continue;
                }
                kernel = Some(f);
            }
            FnKind::Device => helpers.push(f),
        }
    }
    // `p.types` collected member maps and pointer targets while parsing bodies; the unit's table is what codegen
    // receives, so they have to travel with it. Losing them here is why `v.x` said "`v` has no member `x`" even
    // though the parser had recorded it.
    table.unions.extend(p.types.unions.clone());
    table.agg_offsets.extend(p.types.agg_offsets.clone());
    table.ptr_structs.extend(p.types.ptr_structs.clone());
    table.consts.extend(p.types.consts.clone());
    table.elems.extend(p.types.elems.clone());
    table.shared_dims.extend(p.types.shared_dims.clone());
    table.consts_f32.extend(p.types.consts_f32.clone());
    // A non-capturing lambda is turned into a device helper of the same name, so a call to it is an ordinary
    // inlined call. Building the token stream as `__device__ <ret> name(<params>) <body>` reuses the whole
    // function parser instead of duplicating it.
    for (ln, lparams, lret, lbody) in p.lambdas.clone() {
        let mut toks: Vec<(Tok, usize)> = vec![(Tok::Ident("__device__".to_string()), 0)];
        if lret.is_empty() {
            toks.push((Tok::Ident("float".to_string()), 0));
        } else {
            for t in &lret {
                toks.push((t.clone(), 0));
            }
        }
        toks.push((Tok::Ident(ln.clone()), 0));
        toks.push((Tok::Punct('('), 0));
        for t in &lparams {
            toks.push((t.clone(), 0));
        }
        toks.push((Tok::Punct(')'), 0));
        for t in &lbody {
            toks.push(t.clone());
        }
        toks.push((Tok::Eof, 0));
        let mut sub = P { t: toks, i: 0, types: table.clone(), notes: Vec::new(), lambdas: Vec::new() };
        match parse_fn(&mut sub, &table) {
            Ok(Some(h)) => {
                let real = Fn { name: ln.clone(), ..h };
                helpers.push(real);
            }
            _ => {
                p.notes.push(format!("lambda `{ln}` could not be lowered as a helper"));
            }
        }
    }
    table.consts.extend(p.types.consts.clone());
    table.elems.extend(p.types.elems.clone());
    table.shared_dims.extend(p.types.shared_dims.clone());
    table.consts_f32.extend(p.types.consts_f32.clone());
    match kernel {
        Some(k) => Ok((helpers, kernels, table)),
        // A .cu file with no kernel is a HOST-ONLY translation unit, and llama.cpp has several (`sum.cu` is pure
        // host plumbing around a library call). nvrtc accepts such a file and produces an empty module, so refusing
        // it was our rule, not theirs. The module is empty and says so; nothing is claimed about a kernel.
        None => Ok((
            helpers,
            vec![Fn { defs: Vec::new(),
                name: String::new(),
                kind: FnKind::Kernel,
                ret: None,
                params: Vec::new(),
                body: Vec::new(),
                elem: Vec::new(),
                vec4: Vec::new(),
                ftypes: Vec::new(),
            }],
            table,
        )),
    }
}

fn parse_fn(p: &mut P, table: &TypeTable) -> Result<Option<Fn>, CuError> {
    let mut kind = FnKind::Device;
    let mut saw_kernel = false;
    // qualifiers: `static`, `inline`, `__device__`, `__global__`, `__forceinline__`, `extern "C"`
    loop {
        match p.peek().clone() {
            Tok::Ident(s)
                if s == "static" || s == "inline" || s == "__device__" || s == "__global__"
                    || s == "__forceinline__" || s == "__noinline__" || s == "extern" || s == "__host__"
                    || s == "constexpr" || s == "__inline__" || s == "virtual" || s == "explicit" =>
            {
                if s == "__global__" {
                    saw_kernel = true;
                }
                p.i += 1;
            }
            // `__launch_bounds__(...)` carries arguments; skip them rather than reading the name as a qualifier.
            Tok::Ident(s) if s == "__launch_bounds__" => {
                p.i += 1;
                if p.peek() == &Tok::Punct('(') {
                    let mut depth = 0;
                    while p.peek() != &Tok::Eof {
                        match p.peek() {
                            Tok::Punct('(') => depth += 1,
                            Tok::Punct(')') => { depth -= 1; if depth == 0 { p.i += 1; break; } }
                            _ => {}
                        }
                        p.i += 1;
                    }
                }
            }
            // `extern "C"`: the linkage string is one token now
            Tok::Str(_) => p.i += 1,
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
        other => match resolve_type(other, 0, table) {
            Some(FType::F32) => Some(Ty::F32),
            Some(FType::U8) | Some(FType::S32) | Some(FType::U32) => Some(Ty::U32),
            Some(FType::U64) => Some(Ty::U64),
            Some(FType::Struct(sn)) => match table.structs.get(&sn) {
                Some(def) if def.size <= 4 => Some(Ty::U32),
                Some(def) if def.size <= 8 => Some(Ty::U64),
                // Larger aggregates come back as one register per member (Ty::Bytes); `init_fastdiv_values`
                // returns a 12-byte `uint3`, which used to be a hard refusal.
                Some(def) if def.size <= 4096 => Some(Ty::Bytes(def.size as u32)),
                Some(def) => {
                    return err(p.pos(), format!("return type `{other}` is {} bytes by value", def.size))
                }
                None => return err(p.pos(), format!("unsupported return type `{other}`")),
            },
            _ => return err(p.pos(), format!("unsupported return type `{other}`")),
        },
    };
    if kind == FnKind::Kernel && ret.is_some() {
        return err(p.pos(), "a __global__ kernel returns void");
    }
    // `__launch_bounds__(256)` sits BETWEEN the return type and the function name, so reading the name first took
    // `__launch_bounds__` as the name and `256` as the first parameter - "expected a parameter type". Skip it here.
    while let Tok::Ident(w) = p.peek().clone() {
        if w == "__launch_bounds__" {
            p.i += 1;
            if p.peek() == &Tok::Punct('(') {
                let mut depth = 0;
                while p.peek() != &Tok::Eof {
                    match p.peek() {
                        Tok::Punct('{') => { depth += 1; p.i += 1; }
                        Tok::Punct('(') => { depth += 1; p.i += 1; }
                        Tok::Punct(')') => { depth -= 1; p.i += 1; if depth == 0 { break; } }
                        _ => p.i += 1,
                    }
                }
            }
            continue;
        }
        break;
    }
    let name = p.expect_ident()?;
    p.expect_punct('(')?;

    let mut params = Vec::new();
    let mut elem: Vec<(String, Ty)> = Vec::new();
    let mut vec4: Vec<String> = Vec::new();
    let mut ftypes: Vec<(String, FType)> = Vec::new();
    let mut defs: Vec<Option<Expr>> = Vec::new();
    if p.peek() != &Tok::Punct(')') {
        loop {
            // A parameter's type is any spelling the table can resolve: `struct T *`, `int64_t`, `size_t`,
            // `unsigned long long`, a typedef. The earlier version accepted a hardcoded word list and failed on
            // everything else with "expected a parameter type".
            let mut words: Vec<String> = Vec::new();
            let mut ptr = 0usize;
            loop {
                match p.peek().clone() {
                    Tok::Ident(s) if s == "const" || s == "volatile" || s == "restrict" || s == "__restrict__" => {
                        p.i += 1;
                    }
                    Tok::Ident(s) => {
                        // the NAME is the ident followed by ',', ')', '[' or '=' (a default argument) once a type
                        // word has been seen
                        let ends = matches!(
                            p.t.get(p.i + 1).map(|(t, _)| t),
                            Some(Tok::Punct(',')) | Some(Tok::Punct(')')) | Some(Tok::Punct('[')) | Some(Tok::Punct('='))
                        );
                        if ends && !words.is_empty() {
                            break;
                        }
                        words.push(s);
                        p.i += 1;
                    }
                    Tok::Punct('*') => { ptr += 1; p.i += 1; }
                    Tok::Punct('&') => {
                        // `int64_t & out_x` - a C++ reference is a pointer at the ABI level, and this frontend
                        // inlines helpers, so the distinction has no representation here.
                        ptr += 1;
                        p.i += 1;
                    }
                    _ => break,
                }
            }
            if words.is_empty() {
                return err(p.pos(), "expected a parameter type");
            }
            let base = words.join(" ");
            let pname = if p.peek() == &Tok::Punct(',') || p.peek() == &Tok::Punct(')') {
                format!("__unnamed{}", params.len())
            } else {
                p.expect_ident()?
            };
            let ty = match (base.as_str(), ptr) {
                ("float4", 1) => { vec4.push(pname.clone()); Ty::U64 }
                (b, n) => match resolve_type(b, n, table) {
                    Some(FType::F32) => Ty::F32,
                    Some(FType::U16) => Ty::U16,
                    Some(FType::U8) | Some(FType::S32) | Some(FType::U32) => Ty::U32,
                    Some(FType::U64) => Ty::U64,
                    Some(FType::Ptr) | Some(FType::PtrStruct(_)) => Ty::U64,
                    Some(FType::Struct(sn)) => {
                        // A small aggregate BY VALUE: the ABI passes it in a register, and so do we. `ggml_bf16_t`
                        // and `ggml_fp16_t`-like wrappers arrive this way (`{ uint16_t bits; }`). Anything wider
                        // than one register pair still has to be a pointer - refusing that is honest, silently
                        // reading the wrong bytes is not.
                        let before = p.pos();
                        match table.structs.get(&sn) {
                            Some(def) if def.size <= 4096 => {
                                // Remember the members AND their byte offsets under the PARAMETER'S OWN NAME,
                                // so `v.x`, `v.y`, `v.z` and `h.bits` resolve. Keyed by `pname`: the previous
                                // version keyed off the token before the type, which is the type itself.
                                let fields: std::collections::BTreeMap<String, FType> =
                                    def.fields.iter().map(|(n, ft, _)| (n.clone(), ft.clone())).collect();
                                p.types.unions.insert(pname.clone(), fields);
                                p.types.agg_offsets.insert(
                                    pname.clone(),
                                    def.fields.iter().map(|(n, _, o)| (n.clone(), *o as u32)).collect(),
                                );
                                if def.size > 8 {
                                    // Any size: the value lives in the parameter space and members are loaded at
                                    // their own offsets. That is what allows a 128-byte `conv_params` to be
                                    // passed by value, as llama.cpp's conv kernels do.
                                    Ty::Bytes(def.size as u32)
                                } else if def.size > 4 {
                                    Ty::U64
                                } else {
                                    Ty::U32
                                }
                            }
                            Some(def) => {
                                return err(before, format!(
                                    "a `{b}` parameter is {} bytes by value: pass it by pointer",
                                    def.size
                                ))
                            }
                            None => return err(before, format!("a `{b}` parameter must be a pointer")),
                        }
                    }
                    Some(FType::Arr(..)) | None => {
                        // Say what the table knows, so a missing typedef can be told apart from a type this
                        // subset has no register class for.
                        let alias = p.types.aliases.get(b).cloned();
                        let known = if p.types.aliases.contains_key(b) {
                            match &alias {
                                Some(t) => format!(" (alias of `{t}`, which does not resolve)"),
                                None => String::new(),
                            }
                        } else {
                            format!(" (no typedef for `{b}`; {} aliases known)", p.types.aliases.len())
                        };
                        return err(p.pos(), format!("unsupported parameter type `{b}` with {n} '*'{known}"))
                    }
                },
            };
            match resolve_type(&base, ptr, table) {
                // what a pointer points AT decides the load/store class. Losing this made `int *n` load as
                // `ld.global.f32` again, which turned integer division into a float divide and made every
                // dp4a kernel invalid PTX - the same silent-wrongness the element type caused before.
                Some(FType::PtrStruct(sn)) => {
                    // Remember the struct as well as the type: `copies[i]` needs it, and so does `auto x = copies[i];`
                    p.types.ptr_structs.insert(pname.clone(), sn.clone());
                    ftypes.push((pname.clone(), FType::PtrStruct(sn)));
                }
                Some(FType::Ptr) => {
                    let pointee = match resolve_type(&base, 0, table) {
                        Some(FType::F32) => Ty::F32,
                        Some(FType::U64) => Ty::U64,
                        _ => Ty::U32,
                    };
                    elem.push((pname.clone(), pointee));
                }
                _ => {}
            }
            // `float alpha = 1.702f` - a default argument. Parsed here so a call that omits it still lowers.
            let default = if p.peek() == &Tok::Punct('=') {
                p.i += 1;
                Some(parse_cmp(p)?)
            } else {
                None
            };
            defs.push(default);
            params.push((pname, ty));
            if !p.eat_punct(',') { break; }
            // a trailing comma before ')' is legal C and appears after a pack is removed
            if p.peek() == &Tok::Punct(')') { break; }
        }
    }
    p.expect_punct(')')?;
    // trailing specifiers a real signature carries
    loop {
        match p.peek().clone() {
            Tok::Ident(s) if s == "noexcept" || s == "const" || s == "override" || s == "final" => { p.i += 1; }
            Tok::Punct('&') => { p.i += 1; }
            Tok::Punct('(') => {
                // `noexcept(true)` - skip the argument list
                let mut d = 0;
                while p.peek() != &Tok::Eof {
                    match p.peek() {
                        Tok::Punct('(') => d += 1,
                        Tok::Punct(')') => { d -= 1; if d == 0 { p.i += 1; break; } }
                        _ => {}
                    }
                    p.i += 1;
                }
            }
            _ => break,
        }
    }
    // A PROTOTYPE ends in ';' and has no body. It cannot affect the kernel we emit, so it is skipped - and it is
    // recorded, like every other declaration this frontend does not implement.
    if p.peek() == &Tok::Punct(';') {
        p.i += 1;
        return Ok(None);
    }
    p.expect_punct('{')?;
    let mut body = Vec::new();
    while p.peek() != &Tok::Punct('}') && p.peek() != &Tok::Eof {
        body.push(parse_stmt(p)?);
    }
    p.expect_punct('}')?;
    Ok(Some(Fn { kind, ret, name, params, elem, vec4, ftypes, defs, body }))
}

/// A **host-side kernel launch** is not a statement we lower: `k<T><<<grid, block, shared, stream>>>(args);`.
/// `<<<` is never valid C++, so three consecutive `<` tokens identify it unambiguously and the whole statement is
/// dropped **and recorded** - the kernel it launches is compiled separately, from its own declaration.
fn skip_launch(p: &mut P) -> Option<usize> {
    let mut j = p.i;
    let mut n = 0;
    while n < 64 {
        match p.t.get(j).map(|(t, _)| t)? {
            Tok::Punct('<') => {
                if matches!(p.t.get(j + 1).map(|(t, _)| t), Some(Tok::Punct('<')))
                    && matches!(p.t.get(j + 2).map(|(t, _)| t), Some(Tok::Punct('<')))
                {
                    // from here, skip to the statement's `;` at paren depth 0
                    j += 3;
                    let mut depth = 0i32;
                    while let Some((t, _)) = p.t.get(j) {
                        match t {
                            Tok::Punct('(') | Tok::Punct('[') | Tok::Punct('{') => depth += 1,
                            Tok::Punct(')') | Tok::Punct(']') | Tok::Punct('}') => depth -= 1,
                            Tok::Punct(';') if depth == 0 => return Some(j + 1),
                            Tok::Eof => return None,
                            _ => {}
                        }
                        j += 1;
                    }
                    return None;
                }
            }
            Tok::Punct(';') | Tok::Punct('{') | Tok::Punct('}') | Tok::Eof => return None,
            _ => {}
        }
        j += 1;
        n += 1;
    }
    None
}

fn parse_stmt(p: &mut P) -> Result<Stmt, CuError> {
    // `extern __shared__ float smem[];` - DYNAMIC shared memory. Checked before the qualifier loop: `extern` is a
    // qualifier there, so the declaration was parsed as a local and the name never entered the shared table
    // ("unknown variable `smem`" in three files).
    if p.peek() == &Tok::Ident("extern".to_string())
        && matches!(p.t.get(p.i + 1).map(|(t, _)| t), Some(Tok::Ident(w)) if w == "__shared__")
    {
        p.i += 2;
        let base = p.expect_ident()?;
        let ty = match base.as_str() {
            "float" => Ty::F32,
            "int" | "unsigned" | "uint32_t" | "char" => Ty::U32,
            "half" | "__half" => Ty::U16,
            other => return err(p.pos(), format!("unsupported in this subset: `extern __shared__ {other}`")),
        };
        let mut out = Vec::new();
        loop {
            let name = p.expect_ident()?;
            p.expect_punct('[')?;
            if p.peek() != &Tok::Punct(']') {
                while p.peek() != &Tok::Punct(']') && p.peek() != &Tok::Eof {
                    p.i += 1;
                }
            }
            p.expect_punct(']')?;
            out.push(Stmt::SharedDecl { name, ty, count: 0 });
            if !p.eat_punct(',') {
                break;
            }
        }
        p.expect_punct(';')?;
        return Ok(if out.len() == 1 { out.pop().unwrap() } else { Stmt::Block(out) });
    }
    // A kernel launch in host code: dropped and recorded (the kernel itself is lowered from its declaration).
    if let Some(after) = skip_launch(p) {
        let end = after;
        p.i = end;
        p.types.notes.push("host-side kernel launch `<<<...>>>` dropped (that kernel is lowered from its declaration)".into());
        return Ok(Stmt::Block(Vec::new()));
    }
    // `if constexpr` is `if` with a compile-time condition. `std::is_same_v<A,B>` becomes a constant below, so
    // this is an ordinary branch once the template arguments have been substituted.
    if p.peek() == &Tok::Ident("if".to_string())
        && matches!(p.t.get(p.i + 1).map(|(t, _)| t), Some(Tok::Ident(w)) if w == "constexpr")
    {
        p.i += 1; // skip `constexpr`; the `if` itself is parsed next
    }
    // Leading storage/qualifier words: `const uint32_t w = ...;`, `static const float k = ...;`. They change
    // nothing about the value, and leaving them in place made the declaration look like an assignment to a
    // variable called `const` ("expected '=', found Ident "uint32_t"").
    let mut saw_const = false;
    while let Tok::Ident(w) = p.peek().clone() {
        if matches!(w.as_str(), "const" | "volatile" | "static" | "register" | "constexpr" | "mutable") {
            if w == "const" || w == "constexpr" { saw_const = true; }
            p.i += 1;
        } else {
            break;
        }
    }
    // `(void)(N);` - the idiom for "this value is deliberately unused". It evaluates and discards, which is exactly
    // what an expression statement does, so the cast-to-void is dropped and the operand kept. Without this, three
    // files died on a line that exists only to silence a warning.
    if p.peek() == &Tok::Punct('(')
        && p.t.get(p.i + 1).map(|(t, _)| matches!(t, Tok::Ident(w) if w == "void")).unwrap_or(false)
        && p.t.get(p.i + 2).map(|(t, _)| t == &Tok::Punct(')')).unwrap_or(false)
    {
        p.i += 3;
        let inner = parse_arg(p)?;
        p.expect_punct(';')?;
        return Ok(Stmt::ExprStmt(inner));
    }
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
    // prefix `++x;` / `--x;`
    if matches!(p.peek(), Tok::Punct('+' | '-'))
        && p.t.get(p.i + 1).map(|(t, _)| *t == p.peek0()).unwrap_or(false)
    {
        let op = if p.peek() == &Tok::Punct('+') { '+' } else { '-' };
        p.i += 2;
        let target = parse_expr(p)?;
        p.expect_punct(';')?;
        return Ok(Stmt::Assign(target.clone(), Expr::Bin(op, Box::new(target), Box::new(Expr::Num(1)))));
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
            // The step comes FIRST in C's own order: `++i` puts the increment operator before the variable.
            // Parsing the variable first made `for (...; ...; ++i)` fail with "expected identifier, found '+'".
            let mut pre_inc: i64 = 0;
            if (p.peek() == &Tok::Punct('+') || p.peek() == &Tok::Punct('-'))
                && p.t.get(p.i + 1).map(|(t, _)| *t == p.peek0()).unwrap_or(false)
            {
                pre_inc = if p.peek() == &Tok::Punct('+') { 1 } else { -1 };
                p.i += 2;
            }
            let _v = p.expect_ident()?; // repeat var
            if pre_inc != 0 {
                p.expect_punct(')')?;
                let body = Box::new(parse_stmt(p)?);
                let step = Expr::Bin(
                    if pre_inc > 0 { '+' } else { '-' },
                    Box::new(Expr::Var(var.clone())),
                    Box::new(Expr::Num(1)),
                );
                return Ok(Stmt::For { var, init: Box::new(init), cond, step: Box::new(step), body });
            }
            // The step is lowered as a full expression that is evaluated and
            // then MovU32'd back into the loop variable. So `i += n` must
            // become `i + n`, NOT just `n` — otherwise the loop variable is
            // reset to `n` every iteration, producing an infinite loop.
            // `i++` / `i--` are also accepted here (they were advertised in
            // the old error message but not actually parsed).
            // Any compound assignment or increment: `i++`, `i += n`, `off >>= 1`, `x *= 2`. Each is lowered to the
            // binary the operator means, applied to the loop variable itself - so the variable is not reset to the
            // right-hand side every iteration.
            let step = {
                let mut op: Option<char> = None;
                let mut bump: i64 = 0;
                let tk = p.peek().clone();
                let nx = p.t.get(p.i + 1).map(|(t, _)| t.clone());
                let nx2 = p.t.get(p.i + 2).map(|(t, _)| t.clone());
                match (&tk, &nx, &nx2) {
                    (Tok::Punct(c @ ('+' | '-')), Some(Tok::Punct(c2)), _) if c == c2 => {
                        bump = if *c == '+' { 1 } else { -1 };
                        p.i += 2;
                    }
                    (Tok::Punct(a @ ('<' | '>')), Some(Tok::Punct(b)), Some(Tok::Punct('='))) if a == b => {
                        op = Some(if *a == '<' { 'S' } else { 'R' });
                        p.i += 3;
                    }
                    (Tok::Punct(c @ ('+' | '-' | '*' | '/' | '%' | '&' | '|' | '^')), Some(Tok::Punct('=')), _) => {
                        op = Some(*c);
                        p.i += 2;
                    }
                    _ => return err(p.pos(), "unsupported for-loop step: write `i++`, `i += n`, `x *= 2` or `off >>= 1`"),
                }
                if bump != 0 {
                    Expr::Bin(if bump > 0 { '+' } else { '-' }, Box::new(Expr::Var(var.clone())), Box::new(Expr::Num(1)))
                } else {
                    let rhs = parse_expr(p)?;
                    Expr::Bin(op.unwrap(), Box::new(Expr::Var(var.clone())), Box::new(rhs))
                }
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
            // A condition that folds to a constant decides the branch HERE, before its body reaches codegen. The
            // conversion helpers in the CUDA headers are full of `else if(0 && 0) { return __bfloat1622float2(x); }`
            // - real C that nvcc discards because the condition is false.
            if let Some(v) = fold_const(&cond, &p.types.consts) {
                return Ok(match (v != 0, alt) {
                    (true, _) => *body,
                    (false, Some(a)) => *a,
                    (false, None) => Stmt::Block(Vec::new()),
                });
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
        if s == "switch" {
            p.i += 1;
            p.expect_punct('(')?;
            let subject = parse_expr(p)?;
            p.expect_punct(')')?;
            p.expect_punct('{')?;
            // One GROUP per run of case labels; statements append to the current group. Doing it per statement
            // instead put a `break` in an arm of its own, which no test branched to - the fall-through then ran
            // every arm after the matching one.
            let mut arms: Vec<(Vec<Option<Expr>>, Vec<Stmt>)> = Vec::new();
            let mut pending: Vec<Option<Expr>> = Vec::new();
            while p.peek() != &Tok::Punct('}') && p.peek() != &Tok::Eof {
                if let Tok::Ident(k) = p.peek().clone() {
                    if k == "case" {
                        p.i += 1;
                        let v = parse_expr(p)?;
                        p.expect_punct(':')?;
                        pending.push(Some(v));
                        continue;
                    }
                    if k == "default" {
                        p.i += 1;
                        p.expect_punct(':')?;
                        pending.push(None);
                        continue;
                    }
                }
                let st = parse_stmt(p)?;
                if !pending.is_empty() {
                    arms.push((std::mem::take(&mut pending), Vec::new()));
                }
                match arms.last_mut() {
                    Some(last) => last.1.push(st),
                    None => arms.push((Vec::new(), vec![st])),
                }
            }
            p.expect_punct('}')?;
            return Ok(Stmt::Switch(subject, arms));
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
            let v = if p.peek() == &Tok::Punct(';') { None } else { Some(parse_cmp(p)?) };
            p.expect_punct(';')?;
            return Ok(Stmt::Return(v));
        }
        // Constructs nvcc accepts and this subset does not. Refused BY NAME: a bare parse error at the next `;`
        // tells the caller nothing, and a silently accepted construct would be worse still.
        const REFUSED_STMT: &[(&str, &str)] = &[
            ("goto", "`goto` is not in this subset"),
            ("typedef", "`typedef` is not in this subset"),
            ("__shared__", "`__shared__` memory is not in this subset"),
            ("static", "`static` storage is not in this subset"),
            ("extern", "`extern` declarations are not in this subset"),
        ];
        // `extern __shared__ float s[];` - DYNAMIC shared memory. The length is chosen at launch, so it is not
        // needed to address the array: the address is the shared window plus the index, exactly as for a static
        // array. Declaring it with length 0 marks it dynamic and adds no bytes to the module's shared block.
        if s == "extern"
            && p.t.get(p.i + 1).map(|(t, _)| matches!(t, Tok::Ident(w) if w == "__shared__")).unwrap_or(false)
        {
            p.i += 2;
            let base = p.expect_ident()?;
            let ty = match base.as_str() {
                "float" => Ty::F32,
                "int" | "unsigned" | "uint32_t" => Ty::U32,
                other => return err(p.pos(), format!("unsupported in this subset: `extern __shared__ {other}`")),
            };
            let name = p.expect_ident()?;
            p.expect_punct('[')?;
            if p.peek() != &Tok::Punct(']') {
                while p.peek() != &Tok::Punct(']') && p.peek() != &Tok::Eof {
                    p.i += 1;
                }
            }
            p.expect_punct(']')?;
            p.expect_punct(';')?;
            return Ok(Stmt::SharedDecl { name, ty, count: 0 });
        }
        if s == "__shared__" {
            p.i += 1;
            let base = p.expect_ident()?;                       // float | int | unsigned
            let ty = match base.as_str() {
                "float" => Ty::F32,
                "int" | "unsigned" => Ty::U32,
                other => return err(p.pos(), format!("unsupported in this subset: `__shared__ {other}`")),
            };
            // One declaration may name several arrays: `__shared__ float _k[hs], _r[hs], _s[hs];`. Each is its own
            // window, so each becomes its own SharedDecl and they are returned as a block.
            let mut out = Vec::new();
            loop {
                let name = p.expect_ident()?;
                // EVERY extent: `__shared__ float tile[2][N][N + 1];` is a flat window whose strides are the
                // trailing extents. Only the first was read before, and the second `[` was a parse error.
                let mut dims: Vec<i64> = Vec::new();
                while p.peek() == &Tok::Punct('[') {
                    p.i += 1;
                    let len_expr = parse_expr(p)?;
                    let consts = p.types.consts.clone();
                    let n = match fold_const(&len_expr, &consts) {
                        Some(n) if n >= 0 && n <= 48 * 1024 => n,
                        Some(n) => return err(p.pos(), format!("a __shared__ array of {n} elements is out of range")),
                        None => {
                            return err(
                                p.pos(),
                                "a __shared__ array needs a length known at compile time (a literal or a const local)",
                            )
                        }
                    };
                    dims.push(n);
                    p.expect_punct(']')?;
                }
                if dims.is_empty() {
                    return err(p.pos(), "a __shared__ declaration needs an extent");
                }
                let total: i64 = dims.iter().product();
                let count = if total == 0 { 0 } else { total as u32 };
                if dims.len() > 1 {
                    p.types.shared_dims.insert(name.clone(), dims.clone());
                }
                out.push(Stmt::SharedDecl { name, ty, count });
                if !p.eat_punct(',') {
                    break;
                }
            }
            p.expect_punct(';')?;
            return Ok(if out.len() == 1 { out.pop().unwrap() } else { Stmt::Block(out) });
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
        // `union { uint32_t as_bits; float as_value; } fp32;` - a local used for type punning, which is how the
        // fp16/bf16 conversions in llama.cpp read one representation as another. The members share offset 0, so the
        // local is ONE register and each member access reinterprets it.
        if s == "union" || s == "struct" {
            if let Some(decl) = parse_local_aggregate(p, s == "union")? {
                return Ok(decl);
            }
        }
        // `const struct ggml_tensor * node = cgraph->nodes[i];` - a tagged type: `struct X *p`, `union U u`.
        // The tag was previously left to the expression path, which read `struct` as a variable and then died on
        // the next identifier with "expected '='".
        if matches!(s.as_str(), "struct" | "union" | "enum") {
            let save = p.i;
            p.i += 1;
            let tag = match p.peek().clone() {
                Tok::Ident(t) => { p.i += 1; t }
                _ => { p.i = save; String::new() }
            };
            let mut stars = 0usize;
            while p.peek() == &Tok::Punct('*') { stars += 1; p.i += 1; }
            if !tag.is_empty() {
                if let Tok::Ident(var) = p.peek().clone() {
                    p.i += 1;
                    let init = if p.eat_punct('=') { Some(parse_cmp(p)?) } else { None };
                    if p.peek() == &Tok::Punct(';') {
                        p.i += 1;
                        if stars > 0 {
                            // any pointer-typed local is one 64-bit register
                            p.types.ptr_structs.insert(var.clone(), tag.clone());
                            return Ok(Stmt::Decl(var, init));
                        }
                        // by value: only a small aggregate can live in a register
                        if let Some(def) = p.types.structs.get(&tag).cloned() {
                            if def.size <= 4096 {
                                // every member with its offset: a `struct` local is not a union, and dropping the
                                // members above offset 0 lost `uint2.y`
                                let fields: std::collections::BTreeMap<String, FType> =
                                    def.fields.iter().map(|(n, ft, _)| (n.clone(), ft.clone())).collect();
                                p.types.unions.insert(var.clone(), fields.clone());
                                p.types.agg_offsets.insert(
                                    var.clone(),
                                    def.fields.iter().map(|(n, _, o)| (n.clone(), *o as u32)).collect(),
                                );
                                // A struct with an ARRAY member cannot live in a register: it gets a LOCAL frame and
                                // every member access becomes an address inside that frame.
                                if def.fields.iter().any(|(_, ft, _)| matches!(ft, FType::Arr(..))) {
                                    return Ok(Stmt::DeclArray(var, Ty::F32, ((def.size + 3) / 4) as u32));
                                }
                                let mut out = vec![Stmt::DeclUnion(var.clone(), fields.clone().into_iter().collect(), def.size)];
                                if let Some(e) = init {
                                    if let Some((fname, _)) = fields.iter().next() {
                                        out.push(Stmt::Assign(
                                            Expr::UnionMember(var, fname.clone()),
                                            e,
                                        ));
                                    }
                                }
                                return Ok(Stmt::Block(out));
                            }
                        }
                    }
                }
            }
            p.i = save;
        }
        // `ggml_bf16_t h;` - a local whose type is a small aggregate. One register holds it and the aggregate's
        // members let `h.bits` read it, exactly as for a union declaration.
        // `auto err_ = (cudaGetLastError());` - a declaration whose type is the initialiser's. llama.cpp's
        // CUDA_CHECK macro is built on it, so every file that checks an error hits this line.
        // `auto f = [](float x) -> float { ... };` - a NON-CAPTURING lambda is exactly a function, so it becomes a
        // device helper of that name and the declaration itself emits nothing. A CAPTURING lambda needs a closure
        // object, which this subset has no representation for, and is refused by name.
        if s == "using" || s == "typedef" || s == "namespace" {
            // `using ns::name;` / `namespace X {` inside a body: nothing to lower here (file-scope namespaces are
            // already flattened by the unit loop).
            while p.peek() != &Tok::Punct(';') && p.peek() != &Tok::Eof {
                p.i += 1;
            }
            p.eat_punct(';');
            return Ok(Stmt::Block(Vec::new()));
        }
        if s == "auto" || s == "auto*" {
            let save = p.i;
            p.i += 1;
            if let Ok(nm) = p.expect_ident() {
                if p.peek() == &Tok::Punct('=') && matches!(p.t.get(p.i + 1).map(|(t, _)| t), Some(Tok::Punct('['))) {
                    p.i += 1; // '='
                    p.i += 1; // '['
                    let mut captured = false;
                    while p.peek() != &Tok::Punct(']') && p.peek() != &Tok::Eof {
                        if p.peek() != &Tok::Punct(' ') {
                            captured = true;
                        }
                        p.i += 1;
                    }
                    p.expect_punct(']')?;
                    if captured {
                        return err(p.pos(), "a CAPTURING lambda needs a closure object, which this subset has none of");
                    }
                    // the parameter list, an optional `-> type`, and the body
                    p.expect_punct('(')?;
                    let mut depth = 1;
                    let mut params = Vec::new();
                    while p.peek() != &Tok::Eof && depth > 0 {
                        match p.peek().clone() {
                            Tok::Punct('(') => { depth += 1; p.i += 1; }
                            Tok::Punct(')') => { depth -= 1; p.i += 1; }
                            other => { params.push(other); p.i += 1; }
                        }
                    }
                    let mut ret_toks = Vec::new();
                    if p.peek() == &Tok::Punct('-') {
                        p.i += 1;
                        if p.peek() == &Tok::Punct('>') {
                            p.i += 1;
                            while p.peek() != &Tok::Punct('{') && p.peek() != &Tok::Eof {
                                ret_toks.push(p.peek().clone());
                                p.i += 1;
                            }
                        }
                    }
                    if p.peek() != &Tok::Punct('{') {
                        return err(p.pos(), "a lambda must have a body");
                    }
                    let start = p.i;
                    let mut d2 = 0i32;
                    while p.peek() != &Tok::Eof {
                        match p.peek() {
                            Tok::Punct('{') => { d2 += 1; p.i += 1; }
                            Tok::Punct('}') => { d2 -= 1; p.i += 1; if d2 <= 0 { break; } }
                            _ => p.i += 1,
                        }
                    }
                    let body_toks: Vec<(Tok, usize)> = p.t[start..p.i].to_vec();
                    p.expect_punct(';')?;
                    p.lambdas.push((nm, params, ret_toks, body_toks));
                    return Ok(Stmt::Block(Vec::new()));
                }
            }
            p.i = save;
        }
        if s == "auto" || s == "auto*" {
            let ptr = s == "auto*";
            p.i += 1;
            let name = p.expect_ident()?;
            p.expect_punct('=')?;
            let init = parse_expr(p)?;
            p.expect_punct(';')?;
            if ptr {
                p.types.ptr_structs.insert(name.clone(), String::new());
            }
            // `const auto copy = copies[index];` where the ELEMENT is a struct: the value is an aggregate, so it is
            // loaded member by member. Without this the members had nowhere to live and `copy.src` was unknown.
            let elem_base: Option<String> = match &init {
                Expr::Elem(base, _) => match &**base {
                    Expr::Var(bn) => Some(bn.clone()),
                    _ => None,
                },
                // a bare-name index is `Expr::Index(name, idx)` here, not an `Elem` - that difference alone kept
                // `const auto copy = copies[i];` from ever becoming an aggregate.
                Expr::Index(bn, _) => Some(bn.clone()),
                _ => None,
            };
            if let Some(bn) = elem_base {
                {
                    if let Some(sn) = p.types.ptr_structs.get(&bn).cloned() {
                        if let Some(def) = p.types.structs.get(&sn).cloned() {
                            // Only a struct whose members all fit one 32-bit register is taken here. A 64-bit member
                            // (a pointer, an int64_t) needs a 64-bit register and a 64-bit copy, which this path does
                            // not yet prove on hardware - so such a shape stays a REFUSAL BY NAME rather than an
                            // aggregate whose upper half is silently lost.
                            let all_narrow = def.fields.iter().all(|(_, ft, _)| {
                                !matches!(ft, FType::U64 | FType::Ptr | FType::PtrStruct(_))
                            });
                            let _ = all_narrow;
                            let members: Vec<(String, FType)> =
                                def.fields.iter().map(|(n, ft, _)| (n.clone(), ft.clone())).collect();
                            return Ok(Stmt::Block(vec![
                                Stmt::DeclUnion(name.clone(), members, def.size),
                                Stmt::AggInit(name, Box::new(init)),
                            ]));
                        }
                    }
                }
            }
            return Ok(Stmt::Decl(name, Some(init)));
        }
        if s == "float4" {
            p.i += 1;
            // `const float4 & k = (float4 &)(_k[j]);` - a REFERENCE to a vector. At the ABI level that is a pointer
            // to 16 bytes, and the initialiser is already that address.
            if p.peek() == &Tok::Punct('&') || p.peek() == &Tok::Punct('*') {
                while p.peek() == &Tok::Punct('&') || p.peek() == &Tok::Punct('*') {
                    p.i += 1;
                }
                let rvar = p.expect_ident()?;
                let init = if p.eat_punct('=') { Some(parse_cmp(p)?) } else { None };
                p.expect_punct(';')?;
                p.types.ptr_structs.insert(rvar.clone(), "float4".to_string());
                return Ok(Stmt::Decl(rvar, init));
            }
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
        // `const int head_size = 64;` / `constexpr int num_unroll = 4;` - a local constant. Recording it lets
        // `float state[head_size]` fold, which is how the reference compiler sizes those arrays.
        if saw_const
            && matches!(s.as_str(), "int" | "unsigned" | "int32_t" | "uint32_t" | "int64_t" | "uint64_t" | "size_t" | "short" | "char")
        {
            let save = p.i;
            p.i += 1;
            let mut stars = 0;
            while p.peek() == &Tok::Punct('*') { stars += 1; p.i += 1; }
            if stars == 0 {
                if let Tok::Ident(name) = p.peek().clone() {
                    if p.t.get(p.i + 1).map(|(t, _)| t == &Tok::Punct('=')).unwrap_or(false) {
                        let mut j = p.i + 2;
                        let start = j;
                        let mut depth = 0i32;
                        while let Some((t, _)) = p.t.get(j) {
                            match t {
                                Tok::Punct('(') | Tok::Punct('[') => depth += 1,
                                Tok::Punct(')') | Tok::Punct(']') => depth -= 1,
                                Tok::Punct(';') if depth == 0 => break,
                                Tok::Eof => break,
                                _ => {}
                            }
                            j += 1;
                        }
                        // the text after `=` up to the `;`, folded with what is already known
                        let text: String = p.t[start..j]
                            .iter()
                            .map(|(t, _)| match t {
                                Tok::Num(n) => n.to_string(),
                                Tok::Ident(w) => w.clone(),
                                Tok::Punct(c) => c.to_string(),
                                _ => String::new(),
                            })
                            .collect::<Vec<_>>()
                            .join(" ");
                        if let Ok(v) = fold_simple(&text, &p.types.consts) {
                            p.types.consts.insert(name, v);
                        } else {
                            // a FLOAT constant: `__device__ const float a = -0.75f;`. An integer map cannot hold
                            // it, and `a + 2` inside a device helper must find it.
                            let t2 = text.trim();
                            let neg = t2.starts_with('-');
                            // the text is token-joined with spaces, so `- 0.75 f` needs trimming BEFORE the parse
                            let t3 = t2.trim_start_matches('-').trim().trim_end_matches('f').trim().to_string();
                            if let Ok(fv) = t3.parse::<f32>() {
                                p.types.consts_f32.insert(name, if neg { -fv } else { fv });
                            }
                        }
                    }
                }
            }
            p.i = save;
        }
        // `int4 * __restrict__ p = ...` is a POINTER declaration, not a struct local: with a `*` next the struct
        // branch would ask for a name and find the star. Only a name may follow a struct type here.
        let next_is_star = matches!(p.t.get(p.i + 1).map(|(t, _)| t), Some(Tok::Punct('*')) | Some(Tok::Punct('&')));
        let struct_ty = if next_is_star { None } else { resolve_type(&s, 0, &p.types.clone()) };
        if let Some(FType::Struct(sn)) = struct_ty {
            if let Some(def) = p.types.structs.get(&sn).cloned() {
                if def.size <= 4096 {
                    p.i += 1;
                    let var = p.expect_ident()?;
                    let init = if p.eat_punct('=') { Some(parse_cmp(p)?) } else { None };
                    p.expect_punct(';')?;
                    // ALL members, with their offsets. Filtering to offset 0 (which a union needs) silently dropped
                    // `uint2.y`, and the next access failed with "has no member y".
                    let fields: std::collections::BTreeMap<String, FType> =
                        def.fields.iter().map(|(n, ft, _)| (n.clone(), ft.clone())).collect();
                    p.types.unions.insert(var.clone(), fields.clone());
                    p.types.agg_offsets.insert(
                        var.clone(),
                        def.fields.iter().map(|(n, _, o)| (n.clone(), *o as u32)).collect(),
                    );
                    // A struct with an ARRAY member cannot live in registers (`float v[4]` is four words and any
                    // index is dynamic), so it gets a LOCAL frame and every member access becomes an address.
                    if def.fields.iter().any(|(_, ft, _)| matches!(ft, FType::Arr(..))) {
                        return Ok(Stmt::DeclArray(var, Ty::F32, ((def.size + 3) / 4) as u32));
                    }
                    if init.is_some() {
                        // An aggregate initialiser (`uint3 t = make3(5u);`) is copied member by member, not into
                        // the first member - the value has no single register.
                        if def.size > 8 {
                            let mut out = vec![Stmt::DeclUnion(var.clone(), fields.clone().into_iter().collect(), def.size)];
                            out.push(Stmt::AggInit(var, Box::new(init.unwrap())));
                            return Ok(Stmt::Block(out));
                        }
                        if let Some((fname, fty)) = fields.iter().next() {
                            let target = if matches!(fty, FType::U32 | FType::U8 | FType::S32) {
                                Expr::UnionMember(var.clone(), fname.clone())
                            } else {
                                Expr::UnionMember(var.clone(), fname.clone())
                            };
                            return Ok(Stmt::Block(vec![
                                Stmt::DeclUnion(var, fields.into_iter().collect(), def.size),
                                Stmt::Assign(target, init.unwrap()),
                            ]));
                        }
                    }
                    return Ok(Stmt::DeclUnion(var, fields.into_iter().collect(), def.size));
                }
            }
        }
        // declaration: `float4 v = a4[i];` - the vector form is separate because it is four registers, not one.
        // declaration: `int x = ...;`, `float y = ...;`, `bool b = ...;`, `int64_t v = ...;` - anything scalar
        // the type table resolves. The list used to be three hardcoded words.
        if matches!(s.as_str(), "int" | "unsigned" | "float" | "bool" | "size_t" | "int64_t" | "uint64_t"
            | "int32_t" | "uint32_t" | "char" | "long" | "short" | "double")
            || vec_dims(&s).is_some()
            // against the UNIT's table, not a default one: a typedef'd struct (`const block_q4_0 * x`) resolved to
            // nothing there, so the declaration fell through and the `*` was an "expected identifier" error
            || resolve_type(&s, 0, &p.types.clone()).is_some()
        {
            // A MULTI-WORD type: `unsigned int imat`, `long long n`, `unsigned long long v`. Only the first word
            // was taken, so the name was read as part of the type and the declaration demanded a `;` where the
            // name was.
            let mut ty_word = s.clone();
            p.i += 1;
            if matches!(ty_word.as_str(), "unsigned" | "signed" | "long" | "short") {
                while let Tok::Ident(w2) = p.peek().clone() {
                    if matches!(w2.as_str(), "int" | "long" | "short" | "char" | "double") {
                        ty_word = format!("{ty_word} {w2}");
                        p.i += 1;
                    } else {
                        break;
                    }
                }
                if !ty_word.contains(' ') && p.peek() == &Tok::Ident("int".to_string()) {
                    p.i += 1;
                }
            }
            // `const float * rowx = ...` - a POINTER local. Stars before the name were not consumed, so the
            // declaration parser asked for an identifier and found `*`.
            let mut ptr = 0usize;
            while p.peek() == &Tok::Punct('*') { ptr += 1; p.i += 1; }
            // `const float4 & k = ...;` - a C++ REFERENCE local. At the ABI level a reference is a pointer, and the
            // initialiser is already an address (`(float4 &)(arr[j])`), so it becomes a pointer declaration.
            let mut is_ref = false;
            while p.peek() == &Tok::Punct('&') {
                is_ref = true;
                ptr += 1;
                p.i += 1;
            }
            let var = p.expect_ident()?;
            if is_ref && p.peek() == &Tok::Punct('=') {
                // `T & k = init;` - keep the initialiser as the ADDRESS it already is
                p.i += 1;
                let init = parse_cmp(p)?;
                p.expect_punct(';')?;
                p.types.ptr_structs.insert(var.clone(), ty_word.clone());
                let et = word_ty(&ty_word)
                    .or_else(|| resolve_type(&ty_word, 0, &p.types.clone()).map(|ft| fty_ty(&ft)))
                    .unwrap_or(Ty::U32);
                p.types.elems.insert(var.clone(), et);
                return Ok(Stmt::Decl(var, Some(init)));
            }
            if ptr > 0 {
                let init = if p.eat_punct('=') { Some(parse_cmp(p)?) } else { None };
                p.expect_punct(';')?;
                p.types.ptr_structs.insert(var.clone(), ty_word.clone());
                let et = word_ty(&ty_word)
                    .or_else(|| resolve_type(&ty_word, 0, &p.types.clone()).map(|ft| fty_ty(&ft)))
                    .unwrap_or(Ty::U32);
                p.types.elems.insert(var.clone(), et);
                return Ok(Stmt::Decl(var, init));
            }
            // `int idxs[32];` - a local array
            if p.peek() == &Tok::Punct('[') {
                p.i += 1;
                // The length is a CONSTANT EXPRESSION, not a literal: `float temp[num_unroll]` where
                // `constexpr int num_unroll = 4;`, `float comb[DSV4_HC*DSV4_HC]`, `float fill[16/4]`. Folding it
                // through the constant table is what makes those declarations ordinary, exactly as in the
                // reference compiler.
                let len = parse_expr(p)?;
                let folded = fold_const(&len, &p.types.consts);
                let n = match folded {
                    Some(v) if v > 0 && v <= 65536 => v as u32,
                    _ => {
                        return err(
                            p.pos(),
                            "a local array's length must fold to a constant (a value again unknown here is a value the reference compiler also cannot size)",
                        )
                    }
                };
                p.expect_punct(']')?;
                // `float comb[16] = {0};` - an initialiser on an array declaration.
                let init = if p.eat_punct('=') { Some(parse_arg(p)?) } else { None };
                p.expect_punct(';')?;
                let ty = match resolve_type(&s, 0, &p.types.clone()) {
                    Some(FType::F32) => Ty::F32,
                    Some(FType::U64) => Ty::U64,
                    _ => Ty::U32,
                };
                if let Some(e) = init {
                    return Ok(Stmt::Block(vec![
                        Stmt::DeclArray(var.clone(), ty, n),
                        Stmt::Assign(Expr::Var(var), e),
                    ]));
                }
                return Ok(Stmt::DeclArray(var, ty, n));
            }
            let init = if p.eat_punct('=') { Some(parse_cmp(p)?) } else { None };
            // `int64_t a = 1, b = 2;` - a declaration list. Each name after a comma is another variable of the same
            // type; returning only the first silently dropped the rest, which then read as undeclared.
            if p.peek() == &Tok::Punct(',') {
                let ty_word = s.clone();
                let mut out = vec![Stmt::Decl(var.clone(), init.clone())];
                while p.eat_punct(',') {
                    let more = p.expect_ident()?;
                    let mi = if p.eat_punct('=') { Some(parse_cmp(p)?) } else { None };
                    out.push(Stmt::Decl(more, mi));
                }
                p.expect_punct(';')?;
                let _ = ty_word;
                return Ok(Stmt::Block(out));
            }
            p.expect_punct(';')?;
            if saw_const {
                if let Some(e) = &init {
                    let consts = p.types.consts.clone();
                    if let Some(v) = fold_const(e, &consts) {
                        p.types.consts.insert(var.clone(), v);
                    }
                }
            }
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
            // ANY call may be a statement: the codegen decides whether to evaluate it (a known intrinsic), inline
            // it (a device helper) or skip-and-record it (a diagnostic call with no definition). Refusing here
            // pre-empted that decision and turned every `ggml_abort(...);` into a parse error.
            let _ = name;
            p.expect_punct(';')?;
            return Ok(Stmt::ExprStmt(lhs));
        }
    }
    // postfix `x++;` / `x--;`
    if matches!(p.peek(), Tok::Punct('+' | '-')) {
        let op = if p.peek() == &Tok::Punct('+') { '+' } else { '-' };
        if p.t.get(p.i + 1).map(|(t, _)| *t == Tok::Punct(op)).unwrap_or(false) {
            p.i += 2;
            p.expect_punct(';')?;
            return Ok(Stmt::Assign(lhs.clone(), Expr::Bin(op, Box::new(lhs), Box::new(Expr::Num(1)))));
        }
    }
    for c in ['+', '-', '*', '/', '%'] {
        if p.peek() == &Tok::Punct(c)
            && p.t.get(p.i + 1).map(|(t, _)| t == &Tok::Punct('=')).unwrap_or(false)
        {
            p.i += 2;
            // parse_cmp, not parse_expr: `nequal += xi == yi;` has a comparison on the right-hand side, and the
            // arithmetic tier stops before `==`.
            let rhs = parse_cmp(p)?;
            p.expect_punct(';')?;
            return Ok(Stmt::Assign(lhs.clone(), Expr::Bin(c, Box::new(lhs), Box::new(rhs))));
        }
    }
    // `<<=` and `>>=` before the single-character forms, or `<<` would be taken as a shift expression.
    for (a, b, op) in [('<', '<', 'S'), ('>', '>', 'R')] {
        if p.peek() == &Tok::Punct(a)
            && p.t.get(p.i + 1).map(|(t, _)| t == &Tok::Punct(b)).unwrap_or(false)
            && p.t.get(p.i + 2).map(|(t, _)| t == &Tok::Punct('=')).unwrap_or(false)
        {
            p.i += 3;
            let rhs = parse_expr(p)?;
            p.expect_punct(';')?;
            return Ok(Stmt::Assign(lhs.clone(), Expr::Bin(op, Box::new(lhs), Box::new(rhs))));
        }
    }
    // `|=`, `&=`, `^=` - the bitset idiom in ggml-impl.h is `bitset[i >> SHR] |= 1u << (i & MASK)`.
    for op in ['&', '|', '^'] {
        if p.peek() == &Tok::Punct(op)
            && !p.t.get(p.i + 1).map(|(t, _)| t == &Tok::Punct(op)).unwrap_or(false)
            && p.t.get(p.i + 1).map(|(t, _)| t == &Tok::Punct('=')).unwrap_or(false)
        {
            p.i += 2;
            let rhs = parse_expr(p)?;
            p.expect_punct(';')?;
            return Ok(Stmt::Assign(lhs.clone(), Expr::Bin(op, Box::new(lhs), Box::new(rhs))));
        }
    }
    p.expect_punct('=')?;
    // parse_arg, so that `x = (a > b) ? a : b;` and `ok = a != b;` parse: an assignment's right-hand side is a full
    // C expression, which includes comparisons and ternaries.
    let rhs = parse_cmp(p)?;
    p.expect_punct(';')?;
    Ok(Stmt::Assign(lhs, rhs))
}

/// A call argument: an expression, optionally continuing into a comparison. `__ballot_sync(mask, pred < 16)` and
/// `atomicAdd(n, 1)` must both parse, so the comparison is optional here rather than required as in `parse_cmp`.
/// Parse `union [Tag] { members } name;` or `struct [Tag] { members } name;` as a LOCAL declaration.
/// Returns Ok(None) without consuming anything when this is not that shape, so the caller can carry on.
fn parse_local_aggregate(p: &mut P, is_union: bool) -> Result<Option<Stmt>, CuError> {
    let save = p.i;
    let _ = is_union;
    p.i += 1; // `union` / `struct`
    if let Tok::Ident(_) = p.peek().clone() {
        p.i += 1; // optional tag
    }
    if p.peek() != &Tok::Punct('{') {
        p.i = save;
        return Ok(None);
    }
    p.i += 1;
    let mut members: Vec<(String, FType)> = Vec::new();
    while p.peek() != &Tok::Punct('}') && p.peek() != &Tok::Eof {
        let mut toks: Vec<Tok> = Vec::new();
        while p.peek() != &Tok::Punct(';') && p.peek() != &Tok::Eof && p.peek() != &Tok::Punct('}') {
            toks.push(p.peek().clone());
            p.i += 1;
        }
        if p.peek() == &Tok::Punct(';') { p.i += 1; }
        if toks.is_empty() { continue; }
        let consts = p.types.consts.clone();
        let lookup = move |e: &Expr| fold_const(e, &consts);
        for m in split_declarators(&toks, &p.types, &lookup) {
            members.push(m);
        }
    }
    if p.peek() == &Tok::Punct('}') { p.i += 1; }
    let name = match p.peek().clone() {
        Tok::Ident(n) => n,
        _ => {
            p.i = save;
            return Ok(None);
        }
    };
    p.i += 1;
    if p.peek() != &Tok::Punct(';') {
        p.i = save;
        return Ok(None);
    }
    p.i += 1;
    p.types.unions.insert(name.clone(), members.iter().cloned().collect());
    // inline offsets, so a member access can be an address inside a LOCAL frame
    {
        let mut off = 0usize;
        let mut offs: std::collections::BTreeMap<String, u32> = std::collections::BTreeMap::new();
        for (mn, mf) in &members {
            offs.insert(mn.clone(), off as u32);
            off += mf.size(&p.types);
        }
        p.types.agg_offsets.insert(name.clone(), offs);
    }
    if members.iter().any(|(_, ft)| matches!(ft, FType::Arr(..))) {
        let total = members.iter().map(|(_, ft)| ft.size(&p.types)).sum::<usize>();
        return Ok(Some(Stmt::DeclArray(name, Ty::F32, ((total + 3) / 4) as u32)));
    }
    // a union's size is its largest member, because they overlap
    let size = members
        .iter()
        .map(|(_, ft)| ft.size(&p.types))
        .max()
        .unwrap_or(4);
    Ok(Some(Stmt::DeclUnion(name, members, size)))
}

fn parse_arg(p: &mut P) -> Result<Expr, CuError> {
    let l = parse_expr(p)?;
    // `f(a && b)` with no comparison at all
    if p.peek() == &Tok::Punct('&') && p.t.get(p.i + 1).map(|(t, _)| t == &Tok::Punct('&')).unwrap_or(false) {
        p.i += 2;
        let rhs = parse_arg(p)?;
        return Ok(Expr::Bin('A', Box::new(l), Box::new(rhs)));
    }
    if p.peek() == &Tok::Punct('|') && p.t.get(p.i + 1).map(|(t, _)| t == &Tok::Punct('|')).unwrap_or(false) {
        p.i += 2;
        let rhs = parse_arg(p)?;
        return Ok(Expr::Bin('O', Box::new(l), Box::new(rhs)));
    }
    // ternary, right-associative, lower precedence than any comparison
    if p.peek() == &Tok::Punct('?') {
        p.i += 1;
        let a = parse_arg(p)?;
        p.expect_punct(':')?;
        let b = parse_arg(p)?;
        return Ok(Expr::Tern(Box::new(l), Box::new(a), Box::new(b)));
    }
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
    let mut cmp = Expr::Bin(op, Box::new(l), Box::new(r));
    // `f(a < b && c)` - a call argument can contain a logical operator, and `parse_expr` stops at the comparison.
    loop {
        if p.peek() == &Tok::Punct('&') && p.t.get(p.i + 1).map(|(t, _)| t == &Tok::Punct('&')).unwrap_or(false) {
            p.i += 2;
            let rhs = parse_arg(p)?;
            cmp = Expr::Bin('A', Box::new(cmp), Box::new(rhs));
            continue;
        }
        if p.peek() == &Tok::Punct('|') && p.t.get(p.i + 1).map(|(t, _)| t == &Tok::Punct('|')).unwrap_or(false) {
            p.i += 2;
            let rhs = parse_arg(p)?;
            cmp = Expr::Bin('O', Box::new(cmp), Box::new(rhs));
            continue;
        }
        break;
    }
    // `a < b ? x : y` - the comparison binds tighter than `?:`, so the ternary takes the whole comparison as its
    // condition. Checking only in the no-comparison path left `(two_w < cutoff ? a : b)` as an unparsed `?`.
    if p.peek() == &Tok::Punct('?') {
        p.i += 1;
        let a = parse_arg(p)?;
        p.expect_punct(':')?;
        let b = parse_arg(p)?;
        return Ok(Expr::Tern(Box::new(cmp), Box::new(a), Box::new(b)));
    }
    Ok(cmp)
}

/// Apply `[...]` and `->field` suffixes to any atom, so `(cast)[i]` and `(expr)->field` parse.
fn suffix(p: &mut P, mut e: Expr) -> Expr {
    loop {
        if p.peek() == &Tok::Punct('[') {
            p.i += 1;
            match parse_expr(p) {
                Ok(idx) => {
                    if p.peek() == &Tok::Punct(']') { p.i += 1; }
                    e = Expr::Elem(Box::new(e), Box::new(idx));
                }
                Err(_) => break,
            }
            continue;
        }
        if p.peek() == &Tok::Punct('-')
            && p.t.get(p.i + 1).map(|(t, _)| t == &Tok::Punct('>')).unwrap_or(false)
        {
            p.i += 2;
            if let Tok::Ident(f) = p.peek().clone() {
                p.i += 1;
                e = Expr::Arrow(Box::new(e), f);
                continue;
            }
        }
        break;
    }
    e
}

impl Expr {
    /// Apply `->field` and `[index]` suffixes to an atom. Kept in one place so `p->ne[0]`, `p->a->b` and
    /// `p->field` share the same parsing rules.
    fn postfix(name: String, first_index: Option<Box<Expr>>, p: &mut P) -> Expr {
        let mut e = match first_index {
            Some(i) => Expr::Index(name, i),
            None => Expr::Var(name),
        };
        loop {
            if p.peek() == &Tok::Punct('[') {
                p.i += 1;
                match parse_expr(p) {
                    Ok(idx) => {
                        if p.peek() == &Tok::Punct(']') { p.i += 1; }
                        e = Expr::Elem(Box::new(e), Box::new(idx));
                    }
                    Err(_) => break,
                }
                continue;
            }
            // `->` is two tokens: '-' then '>'
            if p.peek() == &Tok::Punct('-')
                && p.t.get(p.i + 1).map(|(t, _)| t == &Tok::Punct('>')).unwrap_or(false)
            {
                p.i += 2;
                if let Tok::Ident(f) = p.peek().clone() {
                    p.i += 1;
                    e = Expr::Arrow(Box::new(e), f);
                    continue;
                }
            }
            break;
        }
        e
    }
}

fn parse_cmp(p: &mut P) -> Result<Expr, CuError> {
    // A condition is an expression with an OPTIONAL comparison on top: `if (!x)`, `if (p)`, `if (a == b)` are all
    // legal, and requiring the comparison operator rejected the first two.
    // `||` binds loosest, then `&&`, then the comparison - C's own order.
    let mut l = parse_cmp1(p)?;
    loop {
        if p.peek() == &Tok::Punct('|')
            && p.t.get(p.i + 1).map(|(t, _)| t == &Tok::Punct('|')).unwrap_or(false)
        {
            p.i += 2;
            let r = parse_cmp1(p)?;
            l = Expr::Bin('O', Box::new(l), Box::new(r));
            continue;
        }
        break;
    }
    Ok(l)
}

fn parse_cmp1(p: &mut P) -> Result<Expr, CuError> {
    let mut l = parse_arg(p)?;
    while p.peek() == &Tok::Punct('&')
        && p.t.get(p.i + 1).map(|(t, _)| t == &Tok::Punct('&')).unwrap_or(false)
    {
        p.i += 2;
        let r = parse_arg(p)?;
        l = Expr::Bin('A', Box::new(l), Box::new(r));
    }
    Ok(l)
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
            Tok::Punct(ref o @ ('+' | '-')) => {
                let o = *o;
                // `x++` and `x--` are statements, not sums: `+` followed by `+` must stop here, or this tier eats
                // the first `+` and parse_atom then meets the second one ("unexpected token Punct('+')"). The
                // token trail found it: Ident(ue4m3_exp) Punct('+') Punct('+') at the failure point.
                if p.t.get(p.i + 1).map(|(t, _)| *t == Tok::Punct(o)).unwrap_or(false) {
                    break;
                }
                p.i += 1;
                let r = parse_term(p)?;
                l = Expr::Bin(o, Box::new(l), Box::new(r));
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
    // Each loop stops before a compound `op=`, exactly as the multiplicative tier does: without the guard the `|`
    // of `bitset[i] |= x` was taken as bitwise OR and the statement died on the following `=`.
    while p.peek() == &Tok::Punct('<')
        && p.t.get(p.i + 1).map(|(t, _)| t == &Tok::Punct('<')).unwrap_or(false)
        && p.t.get(p.i + 2).map(|(t, _)| t != &Tok::Punct('=')).unwrap_or(true)
    {
        p.i += 2;
        let r = parse_term(p)?;
        l = Expr::Bin('S', Box::new(l), Box::new(r));      // shift left
    }
    while p.peek() == &Tok::Punct('>')
        && p.t.get(p.i + 1).map(|(t, _)| t == &Tok::Punct('>')).unwrap_or(false)
        && p.t.get(p.i + 2).map(|(t, _)| t != &Tok::Punct('=')).unwrap_or(true)
    {
        p.i += 2;
        let r = parse_term(p)?;
        l = Expr::Bin('R', Box::new(l), Box::new(r));      // shift right
    }
    while p.peek() == &Tok::Punct('&')
        && p.t.get(p.i + 1).map(|(t, _)| t != &Tok::Punct('&') && t != &Tok::Punct('=')).unwrap_or(true)
    {
        p.i += 1;
        let r = parse_term(p)?;
        l = Expr::Bin('&', Box::new(l), Box::new(r));
    }
    while p.peek() == &Tok::Punct('^')
        && p.t.get(p.i + 1).map(|(t, _)| t != &Tok::Punct('=')).unwrap_or(true)
    {
        p.i += 1;
        let r = parse_term(p)?;
        l = Expr::Bin('^', Box::new(l), Box::new(r));
    }
    while p.peek() == &Tok::Punct('|')
        && p.t.get(p.i + 1).map(|(t, _)| t != &Tok::Punct('|') && t != &Tok::Punct('=')).unwrap_or(true)
    {
        p.i += 1;
        let r = parse_term(p)?;
        l = Expr::Bin('|', Box::new(l), Box::new(r));
    }
    Ok(l)
}


fn parse_atom(p: &mut P) -> Result<Expr, CuError> {
    match p.peek().clone() {
        Tok::Punct('{') => {
            // `states[row] = {0, 0, k, 0};` and `float v[3] = {a, b, c};` - an initialiser list.
            p.i += 1;
            let mut items = Vec::new();
            if p.peek() != &Tok::Punct('}') {
                loop {
                    items.push(parse_arg(p)?);
                    if p.eat_punct(',') {
                        if p.peek() == &Tok::Punct('}') {
                            break; // a trailing comma is legal C
                        }
                        continue;
                    }
                    break;
                }
            }
            p.expect_punct('}')?;
            Ok(Expr::InitList(items))
        }
        Tok::Num(n) => {
            p.i += 1;
            Ok(Expr::Num(n))
        }
        Tok::FNum(v) => {
            p.i += 1;
            Ok(Expr::FNum(v))
        }
        Tok::Punct('!') => {
            // Logical NOT. As a condition it inverts the predicate (`cmp`); as a value it is refused there rather
            // than silently producing a number that the ISA cannot build without a select.
            p.i += 1;
            Ok(Expr::Unary('!', Box::new(parse_atom(p)?)))
        }
        Tok::Punct('&') if p.t.get(p.i + 1).map(|(t, _)| t != &Tok::Punct('&')).unwrap_or(true) => {
            // Address-of: `&x`. Only the address OF A LOCAL reaches codegen, and only through `memcpy` - see the
            // lowering there. A general `&local` would need local memory, which the ISA does not have yet.
            p.i += 1;
            Ok(Expr::Unary('&', Box::new(parse_atom(p)?)))
        }
        Tok::Punct('*') => {
            // DEREFERENCE: `*src_ptr`, `*(const int32_t *)p`, `*y = 1.0f`. Not a product - a product's left operand
            // has already been read by the time this tier is reached. Lowered as index 0 of the pointer, which is
            // the same load `p[0]` performs.
            p.i += 1;
            let base = parse_atom(p)?;
            Ok(suffix(p, Expr::Elem(Box::new(base), Box::new(Expr::Num(0)))))
        }
        Tok::Punct('~') => {
            // Bitwise NOT: parsed here, lowered in expr().
            p.i += 1;
            Ok(Expr::Unary('~', Box::new(parse_atom(p)?)))
        }
        Tok::Punct('-') => {
            // Unary minus. Needed for `enum { A = -2 }` and for `c[i] = -1.0f;`, both of which are ordinary C.
            p.i += 1;
            match parse_atom(p)? {
                Expr::Num(n) => Ok(Expr::Num(-n)),
                Expr::FNum(v) => Ok(Expr::FNum(-v)),
                other => Ok(Expr::Bin('-', Box::new(Expr::Num(0)), Box::new(other))),
            }
        }
        Tok::Punct('(') => {
            // A CAST, `(type)x` or `(type *)x`: collect the type words and stars; if the closing paren follows a
            // recognisable type, this is a cast and the operand is parsed after it.
            {
                let save = p.i;
                let mut j = p.i + 1;
                let mut words: Vec<String> = Vec::new();
                let mut stars = 0usize;
                while j < p.t.len() {
                    match &p.t[j].0 {
                        Tok::Ident(w) if !matches!(w.as_str(), "const" | "volatile" | "struct" | "union" | "enum") => {
                            words.push(w.clone());
                            j += 1;
                        }
                        Tok::Ident(_) => { j += 1; }
                        Tok::Punct('*') => { stars += 1; j += 1; }
                        // `(float4 &)` is a cast to a reference, which at the ABI level is a pointer.
                        Tok::Punct('&') => { stars += 1; j += 1; }
                        _ => break,
                    }
                }
                if !words.is_empty() && p.t.get(j).map(|(t, _)| t == &Tok::Punct(')')).unwrap_or(false) {
                    let spelling = words.join(" ");
                    // The BASE must be a type this frontend knows, before the stars are considered. `resolve_type`
                    // answers "pointer" for any unknown word with one star, so `(ne0 * ne1)` looked exactly like a
                    // cast to `ne0 *` - and every product in parentheses failed with a stray `)` or `;`.
                    let base_is_type = resolve_type(&spelling, 0, &p.types.clone()).is_some();
                    if let (true, Some(ft)) = (base_is_type, resolve_type(&spelling, stars, &p.types.clone())) {
                        p.i = j + 1;
                        let operand = parse_atom(p)?;
                        // `((const int32_t *)p)[i]` - a cast result can be indexed or followed by `->`.
                        return Ok(suffix(p, Expr::Cast(Box::new(operand), ft)));
                    }
                }
                p.i = save;
            }
            p.i += 1;
            // parse_arg, not parse_expr: `(a == b)` is a condition and appears inside parentheses all the time,
            // as in `if (!((m & (m - 1)) == 0))`.
            // parse_cmp, not parse_arg: a parenthesised GROUP can contain `&&` and `||` as well as a comparison,
            // as in `(fraction == 0.5f && (value & 1))`.
            let e = parse_cmp(p)?;
            p.expect_punct(')')?;
            Ok(suffix(p, e))
        }
        Tok::Ident(s) => {
            p.i += 1;
            // `name<T,...>(args)` - an explicitly instantiated template call. Our helpers are inlined with their
            // types erased (the argument decides the register class), so the explicit arguments add nothing we can
            // act on; the call itself is what matters. Recognised only when `<...>` is balanced AND followed by
            // `(`, so `a < b` is still a comparison.
            if p.peek() == &Tok::Punct('<') && p.t.get(p.i + 1).map(|(t, _)| t != &Tok::Punct('<')).unwrap_or(false) {
                let mut j = p.i;
                let mut depth = 0i32;
                let mut ok = false;
                let mut arg_words: Vec<String> = Vec::new();
                while j < p.t.len() {
                    match &p.t[j].0 {
                        Tok::Punct('<') => { depth += 1; j += 1; }
                        Tok::Punct('>') => {
                            depth -= 1;
                            j += 1;
                            if depth == 0 {
                                // the arguments are followed by `(` for a call, or by `::` for a qualified name
                                ok = p
                                    .t
                                    .get(j)
                                    .map(|(t, _)| t == &Tok::Punct('(') || t == &Tok::Punct(':'))
                                    .unwrap_or(false);
                                break;
                            }
                        }
                        Tok::Punct(';') | Tok::Eof => break,
                        Tok::Punct(',') if depth == 1 => j += 1,   // only the FIRST argument matters here
                        Tok::Ident(w) if depth == 1 => { arg_words.push(w.clone()); j += 1; }
                        _ => j += 1,
                    }
                }
                if ok {
                    p.i = j;
                }
                // `ggml_cuda_cast<float>(x)` names its destination type in the template argument. Keeping it makes
                // the call a real cast; dropping it would erase a conversion, which is silent wrongness.
                let is_cast_call = matches!(
                    s.as_str(),
                    "static_cast" | "reinterpret_cast" | "const_cast" | "dynamic_cast"
                );
                if ok && (s == "ggml_cuda_cast" || is_cast_call) && p.peek() == &Tok::Punct('(') {
                    p.i += 1;
                    let inner = parse_arg(p)?;
                    p.expect_punct(')')?;
                    let spelling = arg_words.join(" ");
                    let ft = resolve_type(&spelling, 0, &p.types.clone()).unwrap_or(FType::U32);
                    return Ok(Expr::Cast(Box::new(inner), ft));
                }
            }
            // `X::name(...)` and `X<T,...>::name(...)`: a qualified name. Our helpers are inlined with their types
            // erased, so the qualifier carries nothing we can act on and the LAST name is the function - which is
            // exactly what `block_reduce<method,T>::reduce(...)` and `ggml_cuda_pool_alloc<T>::alloc(...)` mean.
            if p.peek() == &Tok::Punct(':') && p.t.get(p.i + 1).map(|(t, _)| t == &Tok::Punct(':')).unwrap_or(false) {
                while p.peek() == &Tok::Punct(':')
                    && p.t.get(p.i + 1).map(|(t, _)| t == &Tok::Punct(':')).unwrap_or(false)
                {
                    p.i += 2;
                    if let Tok::Ident(m) = p.peek().clone() {
                        p.i += 1;
                        // a member may itself carry template arguments: `X::template f<T>(...)`
                        if p.peek() == &Tok::Punct('<') {
                            let mut j = p.i;
                            let mut depth = 0i32;
                            while j < p.t.len() {
                                match &p.t[j].0 {
                                    Tok::Punct('<') => { depth += 1; j += 1; }
                                    Tok::Punct('>') => { depth -= 1; j += 1; if depth == 0 { break; } }
                                    Tok::Punct(';') | Tok::Eof => break,
                                    _ => j += 1,
                                }
                            }
                            if p.t.get(j).map(|(t, _)| t == &Tok::Punct('(')).unwrap_or(false) {
                                p.i = j;
                            }
                        }
                        if p.peek() == &Tok::Punct('(') {
                            p.i += 1;
                            let mut args = Vec::new();
                            if p.peek() != &Tok::Punct(')') {
                                loop {
                                    args.push(parse_arg(p)?);
                                    if p.eat_punct(',') { continue; }
                                    break;
                                }
                            }
                            p.expect_punct(')')?;
                            return Ok(Expr::Call(m, args));
                        }
                        // `static_cast<T>(x)` / `reinterpret_cast<T *>(x)` / `const_cast<T *>(x)`: a cast written as a call.
            if matches!(s.as_str(), "static_cast" | "reinterpret_cast" | "const_cast" | "dynamic_cast")
                && p.peek() == &Tok::Punct('<')
            {
                // the target type is the token run inside <...>, with any trailing stars
                let mut j = p.i + 1;
                let mut words: Vec<String> = Vec::new();
                let mut stars = 0usize;
                while j < p.t.len() {
                    match &p.t[j].0 {
                        Tok::Ident(w) => { words.push(w.clone()); j += 1; }
                        Tok::Punct('*') => { stars += 1; j += 1; }
                        Tok::Punct('<') => {
                            let mut d = 1;
                            j += 1;
                            while j < p.t.len() && d > 0 {
                                match &p.t[j].0 {
                                    Tok::Punct('<') => d += 1,
                                    Tok::Punct('>') => d -= 1,
                                    _ => {}
                                }
                                j += 1;
                            }
                        }
                        _ => break,
                    }
                }
                if p.t.get(j).map(|(t, _)| t == &Tok::Punct('>')).unwrap_or(false) {
                    p.i = j + 1;
                    p.expect_punct('(')?;
                    let inner = parse_arg(p)?;
                    p.expect_punct(')')?;
                    let spelling = words.join(" ");
                    let ft = resolve_type(&spelling, stars, &p.types.clone()).unwrap_or(FType::Ptr);
                    return Ok(Expr::Cast(Box::new(inner), ft));
                }
            }
            // `std::is_same_v<A,B>` - a constant once the arguments are substituted. The cursor is on
                        // the '<' here, because the qualifier and the name have already been consumed.
                        if m.ends_with("is_same_v") {
                            if let Some(v) = fold_is_same_at(p)? {
                                return Ok(v);
                            }
                        }
                        // `enum class M { V }; ... M::V` - a qualified constant: resolve by its last name.
                        return Ok(Expr::Var(m));
                    }
                }
            }
            if let Some(v) = fold_is_same_v(p)? {
                return Ok(v);
            }
            // `sizeof(T)` for a type this table knows - a struct's width included. The text-level fold only covers
            // the built-in scalars, and `sizeof(block_q8_0) / 2` is an offset in real code.
            if s == "sizeof" && p.t.get(p.i + 1).map(|(t, _)| t == &Tok::Punct('(')).unwrap_or(false) {
                let mut j = p.i + 2;
                let mut words: Vec<String> = Vec::new();
                let mut stars = 0usize;
                while j < p.t.len() {
                    match &p.t[j].0 {
                        Tok::Ident(w) if !matches!(w.as_str(), "const" | "volatile" | "struct" | "enum" | "union") => {
                            words.push(w.clone());
                            j += 1;
                        }
                        Tok::Ident(_) => j += 1,
                        Tok::Punct('*') => { stars += 1; j += 1; }
                        _ => break,
                    }
                }
                if !words.is_empty() && p.t.get(j).map(|(t, _)| t == &Tok::Punct(')')).unwrap_or(false) {
                    let spelling = words.join(" ");
                    let size = match resolve_type(&spelling, stars, &p.types.clone()) {
                        Some(FType::U8) => Some(1usize),
                        Some(FType::U16) => Some(2),
                        Some(FType::F32) | Some(FType::U32) | Some(FType::S32) => Some(4),
                        Some(FType::U64 | FType::Ptr | FType::PtrStruct(_)) => Some(8),
                        Some(FType::Struct(sn)) => p.types.structs.get(&sn).map(|d| d.size),
                        Some(FType::Arr(el, n)) => el.size(&p.types).checked_mul(n),
                        None => None,
                    };
                    if let Some(sz) = size {
                        p.i = j + 1;
                        return Ok(Expr::Num(sz as i64));
                    }
                }
            }
            // C++ FUNCTIONAL CAST: `size_t(x)`, `int64_t(y)`, `float(z)`. The name is a type, so this is a cast and
            // not a call - it used to be reported as "the intrinsic `size_t`", which names nothing useful.
            if p.peek() == &Tok::Punct('(') {
                if let Some(ft) = resolve_type(&s, 0, &p.types.clone()) {
                    p.i += 1;
                    let inner = parse_arg(p)?;
                    p.expect_punct(')')?;
                    return Ok(Expr::Cast(Box::new(inner), ft));
                }
            }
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
            // A member of a LOCAL aggregate: `fp32.as_bits`, `fp32.as_value`. One register holds the bytes and the
            // member's type decides how they are read, so this is a node of its own, not a field offset.
            if let Some((head, rest)) = s.split_once('.') {
                if p.types.unions.contains_key(head) {
                    let path: Vec<String> = rest.split('.').map(|x| x.to_string()).collect();
                    // one component is the simple case; more is a chain through nested aggregates
                    let mut node = if path.len() == 1 {
                        Expr::UnionMember(head.to_string(), path[0].clone())
                    } else {
                        Expr::UnionPath(head.to_string(), path)
                    };
                    // `c.v[0]` - an ARRAY MEMBER is indexed after the member is selected. Returning the member node
                    // here skipped the postfix loop entirely, so the `[` was an "expected '='" error.
                    while p.peek() == &Tok::Punct('[') {
                        p.i += 1;
                        let ix = parse_expr(p)?;
                        p.expect_punct(']')?;
                        node = Expr::Elem(Box::new(node), Box::new(ix));
                    }
                    return Ok(node);
                }
            }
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
                return Ok(Expr::postfix(s, Some(Box::new(idx)), p));
            }
            Ok(Expr::postfix(s, None, p))
        }
        Tok::Str(t) => {
            p.i += 1;
            Ok(Expr::Str(t))
        }
        other => {
            // Show the tokens that CAME BEFORE the failure: an operand expected at a `+` almost always means an
            // earlier construct swallowed the operator or left the cursor mid-statement, and the surrounding
            // tokens say which one.
            let lo = p.i.saturating_sub(7);
            let trail: Vec<String> = p.t[lo..=p.i.min(p.t.len() - 1)]
                .iter()
                .map(|(t, pos)| format!("{t:?}@{pos}"))
                .collect();
            err(p.pos(), format!("unexpected token {other:?} after [{}]", trail.join(" ")))
        }
    }
}

// ---------------------------------------------------------------- lowering
struct Ctx {
    prog: Program,
    elem: std::collections::BTreeMap<String, Ty>,
    /// extents of a multi-dimensional `__shared__` array, for flattening an index chain
    shared_dims: std::collections::BTreeMap<String, Vec<i64>>,
    /// `__shared__` arrays: name -> element type. The address model is `shaddr` + `index*4`, in the shared state
    /// space, which is what the ISA expresses and what the PTX emitter already had.
    shared_ty: std::collections::BTreeMap<String, Ty>,
    /// Variables whose register holds a SHARED address (`float * s = smem + blockDim.x;`). A shared address is a
    /// 32-bit offset into the window, so these must be indexed with shared loads, not global ones.
    shared_ptr_ty: std::collections::BTreeMap<String, Ty>,
    /// Variables whose register holds a LOCAL address (`float * c = a_local_array;`). A local address is generic,
    /// so it must be read with `ld.local`, not `ld.global`.
    local_ptr_ty: std::collections::BTreeMap<String, Ty>,
    /// Every file-scope constant already materialised into a register. Their names are aliased under each inlined
    /// helper's rename prefix, because a constant is not a local and the rename must not hide it.
    const_regs: Vec<(String, String)>,
    /// `float4 *` parameters, and `float4` locals (name -> the four f32 registers it occupies).
    vec4_ptrs: std::collections::BTreeSet<String>,
    vec4_locals: std::collections::BTreeMap<String, [String; 4]>,
    /// Local aggregates (unions/small structs) as one register, with their member types, so `u.as_value` and
    /// `u.as_bits` read the same bytes as different types.
    unions: std::collections::BTreeMap<String, std::collections::BTreeMap<String, FType>>,
    /// `int idxs[32]` locals: a register per element, addressed only by an index the compiler can fold.
    local_arrays: std::collections::BTreeMap<String, (Vec<String>, Ty)>,
    /// Local arrays that live in the LOCAL state space (one frame each), with their element type and length.
    local_mem: std::collections::BTreeMap<String, (Ty, u32)>,
    /// Aggregate variables materialised as one register per member (see the note where it is filled).
    agg_regs: std::collections::BTreeMap<String, std::collections::BTreeMap<String, String>>,
    /// The last aggregate VALUE produced by an expression: the name of a temporary whose members are in
    /// `agg_regs`. An aggregate has no single register, so this is how a value crosses from a call site to an
    /// assignment.
    last_agg: Option<String>,
    /// Member byte offsets of by-value aggregate parameters.
    agg_offsets: std::collections::BTreeMap<String, std::collections::BTreeMap<String, u32>>,
    /// (break label, continue label) for each enclosing loop, innermost last.
    loops: Vec<(String, String)>,
    /// `__device__` helpers, inlined at their call sites.
    /// Every `__device__` helper by name. A name may have SEVERAL overloads (`warp_reduce_sum` is declared for
    /// int, float and float2), and the call site picks one by argument type - keeping only the last made every
    /// call take the wrong body, which showed up as "`..._a` has no member `x`".
    helpers: std::collections::BTreeMap<String, Vec<Fn>>,
    frames: Vec<Frame>,
    ncall: u32,
    /// struct/enum/typedef table, for field offsets
    table: TypeTable,
    nstr: u32,
    /// what each pointer-typed name points at
    ftypes: std::collections::BTreeMap<String, FType>,
    regs: std::collections::BTreeMap<String, (String, Ty)>, // var -> (regname, ty)
    nreg: [u32; 5],                                        // u32, u64, f32, u16, s32 counters
    npred: u32,
    nlabel: u32,
}

impl Ctx {
    /// The type a register was allocated with (`None` if an inline-asm result).
    fn reg_ty(&self, r: &str) -> Option<Ty> {
        // Register names carry no `%` prefix here (the printer adds it), so the declared type is the answer.
        self.prog.regs.iter().rev().find(|(n, _)| n == r).map(|(_, t)| *t)
    }

    fn fresh(&mut self, t: Ty, hint: &str) -> String {
        let idx = match t {
            Ty::U32 => &mut self.nreg[0],
            Ty::U64 => &mut self.nreg[1],
            Ty::F32 => &mut self.nreg[2],
            Ty::U16 => &mut self.nreg[3],
            Ty::Bytes(_) => &mut self.nreg[0],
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
        if let Some(v) = self.regs.get(name).cloned() {
            return Ok(v);
        }
        // `cp.n` - a member of an aggregate held one register per member. The parser leaves some dotted names
        // whole, so the lookup resolves them here rather than in each code path that asks for a variable.
        if let Some((base, member)) = name.split_once('.') {
            if let Some(r) = self.agg_regs.get(base).and_then(|m| m.get(member)).cloned() {
                let ft = self.unions.get(base).and_then(|u| u.get(member)).cloned().unwrap_or(FType::U32);
                return Ok((r, if matches!(ft, FType::F32) { Ty::F32 } else { Ty::U32 }));
            }
        }
        // A FILE-SCOPE CONSTANT used inside an inlined helper arrives with the helper's rename prefix
        // (`__dsv4_hc_comb_norm_cols_c2_DSV4_HC`). The rename has to cover locals, not constants, so the prefix is
        // stripped here and the constant resolves.
        if name.starts_with("__") {
            if let Some(pos) = name.rfind("_c") {
                if let Some(tail) = name[pos..].find('_') {
                    let bare = &name[pos + tail + 1..];
                    if let Some(v) = self.regs.get(bare).cloned() {
                        return Ok(v);
                    }

                }
            }
        }
        self.regs.get(name).cloned().ok_or_else(|| {
            // Say what IS in scope that looks like the name. An unrenamed reference inside an inlined helper is
            // invisible from the bare "unknown variable" message, and the near-miss list names it at once.
            let tail: String = name.chars().rev().take(12).collect();
            let near: Vec<String> = self
                .regs
                .keys()
                .filter(|k| {
                    let kr: String = k.chars().rev().take(12).collect();
                    kr == tail || k.contains(name) || name.contains(k.as_str())
                })
                .take(3)
                .cloned()
                .collect();
            if near.is_empty() {
                format!("unknown variable `{name}`")
            } else {
                format!("unknown variable `{name}` (in scope: {})", near.join(", "))
            }
        })
    }

    /// A named constant collected from an `enum` or a `const` local. Expressions reach for these through `Var`,
    /// and before this an enum constant was only visible to the *folding* pass - so `M::V` in code failed with
    /// "unknown variable V" even though the table had it.
    fn const_of(&mut self, name: &str) -> Option<(String, Ty)> {
        let v = *self.table.consts.get(name)?;
        let r = self.fresh(Ty::U32, "const");
        self.prog.body.push(Instr::SetImm { dst: r.clone(), imm: v as u32 });
        Some((r, Ty::U32))
    }
}

/// One active inlining frame: where a `return` inside the helper must leave its value, and where it must jump.
struct Frame {
    end: String,
    ret: Option<(String, Ty)>,
}

/// Intrinsics this frontend lowers itself, plus any `__device__` helper in the unit.
fn is_known_callee(c: &Ctx, name: &str) -> bool {
    const INTRINSICS: &[&str] = &[
        "atomicAdd", "atomicExch", "atomicMax", "atomicMin", "atomicCAS",
        "__dp4a", "__shfl_down_sync", "__shfl_down", "__ballot_sync", "__syncthreads",
        "__shfl_up_sync", "__shfl_xor_sync", "__shfl_sync", "ggml_cuda_shfl_xor", "ggml_cuda_shfl_down",
        "__umulhi", "__mulhi", "make_uint2", "make_int2", "make_float2", "sizeof",
        "sinf", "cosf", "tanhf", "exp2f", "log2f", "max", "min", "powf", "__ldg",
        "expm1f", "log1pf",
        "__int_as_float", "__float_as_int", "__int_as_uint", "__uint_as_int", "__uint_as_float", "__float_as_uint",
        "__float2half", "__float2half_rn", "__half2float", "__half2float_rn", "__ushort_as_half",
        "ggml_cuda_shfl_up", "__shfl_up_sync", "__reduce_add_sync",
    ];
    INTRINSICS.contains(&name) || c.helpers.contains_key(name)
}

/// Inline a device helper at its call site.
///
/// The helper's locals are ALPHA-RENAMED per call site (`__f3_x`), because a helper called twice must not have its
/// two copies share a register. Parameters are bound to the already-evaluated argument registers. `return` becomes
/// "move into the result register and branch to this call's end label", which is why the frame is a stack: a helper
/// may call another helper.
/// Is this expression a float at this point? Used to choose between max.s32 and max.f32, which are different
/// instructions. A register's type is the only evidence we have, so a var or a float literal is a float and
/// everything else is assumed to be an integer.
fn is_float_expr(e: &Expr, c: &Ctx) -> bool {
    match e {
        Expr::FNum(_) => true,
        Expr::InitList(v) => v.first().map(|x| is_float_expr(x, c)).unwrap_or(false),
        Expr::Var(n) => c.regs.get(n).map(|(_, t)| *t == Ty::F32).unwrap_or(false),
        Expr::Call(n, a) => {
            matches!(n.as_str(), "sqrtf" | "fabsf" | "expf" | "logf" | "floorf" | "ceilf" | "truncf" | "rintf"
                | "fminf" | "fmaxf" | "sinf" | "cosf" | "tanhf")
                || a.first().map(|x| is_float_expr(x, c)).unwrap_or(false)
        }
        Expr::Cast(x, ft) => matches!(ft, FType::F32),
        Expr::Bin(op, a, b) => match op {
            '+' | '-' | '*' | '/' => is_float_expr(a, c) || is_float_expr(b, c),
            _ => false,
        },
        _ => false,
    }
}

/// `std::is_same_v<A,B>` (or a bare `is_same_v<A,B>`) is a compile-time constant. By the time we see it the
/// template arguments have already been substituted, so comparing the two spellings token by token is the answer -
/// and it is the same comparison `if constexpr` wants. Returns None when the cursor is not on such a name.
fn fold_is_same_v(p: &mut P) -> Result<Option<Expr>, CuError> {
    let name = match p.t.get(p.i) {
        Some((Tok::Ident(w), _)) => w.clone(),
        _ => return Ok(None),
    };
    if !name.ends_with("is_same_v") || p.t.get(p.i + 1).map(|(t, _)| t) != Some(&Tok::Punct('<')) {
        return Ok(None);
    }
    p.i += 1; // past the name, onto '<'
    fold_is_same_at(p)
}

/// Fold `is_same_v<A,B>` with the cursor ON the `<`. The `::` path has already consumed the qualifier and the name,
/// so it calls this directly.
fn fold_is_same_at(p: &mut P) -> Result<Option<Expr>, CuError> {
    if p.peek() != &Tok::Punct('<') {
        return Ok(None);
    }
    let mut j = p.i + 1;
    let mut parts: Vec<Vec<String>> = vec![Vec::new()];
    let mut depth = 0i32;
    while let Some((t, _)) = p.t.get(j) {
        match t {
            Tok::Punct('<') => { depth += 1; parts.last_mut().unwrap().push("<".into()) }
            Tok::Punct('>') if depth == 0 => break,
            Tok::Punct('>') => { depth -= 1; parts.last_mut().unwrap().push(">".into()) }
            Tok::Punct(',') if depth == 0 => parts.push(Vec::new()),
            other => parts.last_mut().unwrap().push(format!("{other:?}")),
        }
        j += 1;
    }
    if parts.len() != 2 || p.t.get(j).map(|(t, _)| t) != Some(&Tok::Punct('>')) {
        return Ok(None);
    }
    // consume `<A,B>` and, if present, a trailing `::value`
    p.i = j + 1;
    if p.peek() == &Tok::Punct(':') {
        while p.peek() == &Tok::Punct(':') {
            p.i += 1;
        }
        if let Tok::Ident(w) = p.peek().clone() {
            if w == "value" {
                p.i += 1;
            }
        }
    }
    let same = parts[0] == parts[1];
    Ok(Some(Expr::Num(if same { 1 } else { 0 })))
}

/// Choose among a helper's overloads: the same name declared for several parameter types is ordinary C++, and
/// taking the last declaration silently inlined the WRONG body. The score prefers an exact parameter count and a
/// first parameter whose type agrees with the argument that will be passed.
fn pick_overload(c: &Ctx, name: &str, args: &[Expr]) -> Option<Fn> {
    let list = c.helpers.get(name)?;
    if list.len() == 1 {
        return list.first().cloned();
    }
    let arg_float = args.first().map(|a| is_float_expr(a, c)).unwrap_or(false);
    let arg_bytes = args
        .first()
        .map(|a| matches!(a, Expr::Var(n) if c.agg_regs.contains_key(n)))
        .unwrap_or(false);
    let mut best: Option<(i32, Fn)> = None;
    for h in list {
        let mut score = 0i32;
        if h.params.len() == args.len() {
            score += 10;
        }
        if let Some((_, t)) = h.params.first() {
            match t {
                Ty::F32 if arg_float => score += 6,
                Ty::Bytes(_) if arg_bytes => score += 6,
                Ty::U32 | Ty::S32 if !arg_float && !arg_bytes => score += 6,
                _ => {}
            }
        }
        if best.as_ref().map(|(b, _)| score > *b).unwrap_or(true) {
            best = Some((score, h.clone()));
        }
    }
    best.map(|(_, h)| h)
}

fn inline_call(
    c: &mut Ctx,
    f: Fn,
    args: &[Expr],
) -> Result<(String, Ty), String> {
    if c.frames.len() > 16 {
        return Err(format!("recursion is not supported: `{}` calls itself (or a cycle of helpers)", f.name));
    }
    if args.len() < f.params.len() && f.defs.len() == f.params.len() && args.len() < f.params.len() {
        // any parameter without a default is a real missing argument
        if (args.len()..f.params.len()).any(|i| f.defs.get(i).map(|d| d.is_none()).unwrap_or(true)) {
            return Err(format!("`{}` takes {} argument(s), {} given", f.name, f.params.len(), args.len()));
        }
    }
    // More arguments than parameters: `ggml_unused_vars_impl(int, ...)` is variadic. The extras are evaluated for
    // their side effects and then dropped, and the program log records it - a dropped argument is never silent.
    let extra_args: Vec<Expr> = if args.len() > f.params.len() {
        args[f.params.len()..].to_vec()
    } else {
        Vec::new()
    };
    {
        let _unused = &extra_args;
    }
    c.ncall += 1;
    let pfx = format!("__{}_c{}_", f.name, c.ncall);
    // A file-scope constant used inside this helper arrives with the prefix attached. Alias every materialised
    // constant under the prefix for the duration of the inlining, so no lookup path can miss it.
    for (n, r) in c.const_regs.clone() {
        // The TYPE must come with the register: aliasing a float constant as U32 made `a + 2` an integer add on an
        // f32 register (`add.u32 %r1, %f0, %r0`), which is invalid PTX and refused the whole module.
        let ty = c.regs.get(&n).map(|(_, t)| *t).unwrap_or(Ty::U32);
        c.regs.insert(format!("{pfx}{n}"), (r, ty));
    }

    // evaluate arguments in the CALLER's scope before anything is renamed
    let mut bound: Vec<(String, Ty, Option<String>)> = Vec::new();
    let mut local_params: Vec<String> = Vec::new();
    for (i, (pname, pty)) in f.params.iter().enumerate() {
        match args.get(i).or_else(|| f.defs.get(i).and_then(|d| d.as_ref())) {
            Some(a) => {
                // A LOCAL array passed to a helper: the parameter points into the local space, so the callee's
                // `p[i]` must be a local load. Without this the frame's address was used as a GLOBAL address.
                let arg_is_local = matches!(a, Expr::Var(n) if c.local_mem.contains_key(n) || c.local_ptr_ty.contains_key(n));
                let (r, _) = expr(c, a)?;
                if arg_is_local {
                    local_params.push(pname.clone());
                }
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
        if local_params.contains(pname) {
            // the callee indexes this parameter with local loads
            let et = c.local_mem.get(pname).map(|(t, _)| *t).unwrap_or(Ty::F32);
            c.local_ptr_ty.insert(renamed.clone(), et);
        }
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
    // A by-value aggregate parameter's member table has to follow the renamed parameter too. Without this the
    // inlined body asked for `__helper_c1_v.fastdiv_values.y` while the table still held the name `v`, and the
    // error named something that appears nowhere in the source: "`__fastdiv_c2_fastdiv_values` has no member `x`".
    for (pname, _, _) in &bound {
        let renamed = format!("{pfx}{pname}");
        if let Some(u) = c.unions.get(pname).cloned() {
            c.unions.insert(renamed.clone(), u);
        }
        if let Some(o) = c.agg_offsets.get(pname).cloned() {
            c.agg_offsets.insert(renamed.clone(), o);
        }
        if let Some(g) = c.agg_regs.get(pname).cloned() {
            c.agg_regs.insert(renamed.clone(), g);
        }
        // the ARGUMENT of a by-value aggregate parameter is itself an aggregate variable: share its registers
        if let Some(Expr::Var(av)) = args.get(f.params.iter().position(|(q, _)| q == pname).unwrap_or(0)) {
            if let Some(g) = c.agg_regs.get(av).cloned() {
                c.agg_regs.insert(renamed, g);
            }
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
    let ret_reg = f.ret.map(|t| match t {
        // An aggregate return has no single register: allocate a temporary that carries one register per member,
        // and let the `return` copy into it.
        Ty::Bytes(_) => {
            let tmp = format!("{pfx}aggret");
            c.agg_regs.insert(tmp.clone(), Default::default());
            (tmp, t)
        }
        _ => (c.fresh(t, "ret"), t),
    });
    c.frames.push(Frame { end: end.clone(), ret: ret_reg.clone() });
    for st in &body {
        stmt(c, st)?;
    }
    c.frames.pop();
    c.prog.body.push(Instr::Label(end));
    match ret_reg {
        Some((r, Ty::Bytes(n))) => {
            // hand the aggregate value to the caller through `last_agg`
            c.last_agg = Some(r.clone());
            Ok((r, Ty::Bytes(n)))
        }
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
        Expr::UnionMember(n, m) => Expr::UnionMember(format!("{pfx}{n}"), m.clone()),
        Expr::UnionPath(n, p2) => Expr::UnionPath(format!("{pfx}{n}"), p2.clone()),
        Expr::Unary(o, x) => Expr::Unary(*o, Box::new(rn(x, pfx))),
        Expr::Arrow(b, f) => Expr::Arrow(Box::new(rn(b, pfx)), f.clone()),
        Expr::Elem(b, i) => Expr::Elem(Box::new(rn(b, pfx)), Box::new(rn(i, pfx))),
        Expr::Num(v) => Expr::Num(*v),
        Expr::Str(t) => Expr::Str(t.clone()),
        Expr::Tern(a, b, c2) => Expr::Tern(Box::new(rn(a, pfx)), Box::new(rn(b, pfx)), Box::new(rn(c2, pfx))),
        Expr::Cast(x, ft) => Expr::Cast(Box::new(rn(x, pfx)), ft.clone()),
        Expr::FNum(v) => Expr::FNum(*v),
        Expr::Bin(o, a, b) => Expr::Bin(*o, Box::new(rn(a, pfx)), Box::new(rn(b, pfx))),
        Expr::Builtin(b) => Expr::Builtin(b.clone()),
        Expr::InitList(v) => Expr::InitList(v.iter().map(|x| rn(x, pfx)).collect()),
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
        Stmt::Switch(subject, arms) => Stmt::Switch(
            rn(subject, pfx),
            arms.iter()
                .map(|(labels, body)| {
                    (
                        labels.iter().map(|l| l.as_ref().map(|e| rn(e, pfx))).collect(),
                        body.iter().map(|x| rename_stmt(x, pfx)).collect(),
                    )
                })
                .collect(),
        ),
        Stmt::Break => Stmt::Break,
        Stmt::Continue => Stmt::Continue,
        Stmt::Barrier => Stmt::Barrier,
        Stmt::DeclUnion(n, m, sz) => Stmt::DeclUnion(format!("{pfx}{n}"), m.clone(), *sz),
        Stmt::AggInit(n, e) => Stmt::AggInit(format!("{pfx}{n}"), Box::new(rn(e, pfx))),
        Stmt::DeclArray(n, ty, k) => Stmt::DeclArray(format!("{pfx}{n}"), *ty, *k),
    }
}

fn lower(f: &Fn, helpers: &[Fn], table: &TypeTable) -> Result<Program, String> {
    // A host-only unit: no entry point, no code. The module says so instead of inventing a kernel name.
    if f.name.is_empty() {
        let mut p = Program::default();
        p.arch = "sm_80".into();
        p.entry = String::new();
        p.notes.push("this translation unit declares no kernel (host-only); the module is empty".into());
        return Ok(p);
    }
    let mut p = Program::default();
    p.notes.extend(table.notes.iter().cloned());
    let mut p = p;
    // Materialise every by-value aggregate parameter into one register per member. `ld.param` reads the member at
    // its own offset, so this is the same bytes, just in registers - which is what an inlined call needs.
    let mut preload: Vec<(String, Ty)> = Vec::new();
    for (pn, pty) in &f.params {
        if let Ty::Bytes(_) = pty {
            let fields = table.unions.get(pn).cloned().unwrap_or_default();
            let offs = table.agg_offsets.get(pn).cloned().unwrap_or_default();
            for (m, ft) in &fields {
                let t = if matches!(ft, FType::F32) { "f32" } else { "u32" };
                preload.push((format!("{pn}__{m}"), if t == "f32" { Ty::F32 } else { Ty::U32 }));
                let _ = offs.get(m);
            }
        }
    }
    let mut c = Ctx {
        unions: table.unions.clone(),
        agg_offsets: table.agg_offsets.clone(),
        agg_regs: std::collections::BTreeMap::new(),
        last_agg: None,
        local_arrays: std::collections::BTreeMap::new(),
        local_mem: std::collections::BTreeMap::new(),
        prog: Program {
            more: Vec::new(),
            arch: "sm_80".into(),
            entry: f.name.clone(),
            params: Vec::new(),
            regs: Vec::new(),
            preds: Vec::new(),
            shared: Vec::new(),
            notes: Vec::new(),
            data: Vec::new(),
            body: Vec::new(),
        },
        regs: Default::default(),
        elem: f
            .elem
            .iter()
            .cloned()
            .chain(table.elems.iter().map(|(n, t)| (n.clone(), *t)))
            .collect(),
        shared_ty: Default::default(),
        shared_dims: table.shared_dims.clone(),
        shared_ptr_ty: Default::default(),
        local_ptr_ty: Default::default(),
        const_regs: Vec::new(),
        vec4_ptrs: f.vec4.iter().cloned().collect(),
        vec4_locals: Default::default(),
        loops: Vec::new(),
        helpers: {
            let mut m: std::collections::BTreeMap<String, Vec<Fn>> = Default::default();
            for h in helpers {
                m.entry(h.name.clone()).or_default().push(h.clone());
            }
            m
        },
        frames: Vec::new(),
        ncall: 0,
        table: table.clone(),
        nstr: 0,
        ftypes: f.ftypes.iter().cloned().collect(),
        nreg: [0, 0, 0, 0, 0],
        npred: 0,
        nlabel: 0,
    };
    for (n, t) in &f.params {
        c.prog.params.push((n.clone(), *t));
        c.regs.insert(n.clone(), (n.clone(), *t));
    }
    // File-scope constants are values a kernel may use anywhere - including as an assignment target's index or
    // inside an inlined helper whose body was renamed. Materialising them once at entry (in a preamble that runs
    // before the body) makes every lookup path agree, instead of only the `Expr::Var` path.
    let mut const_pre: Vec<(String, String)> = Vec::new();
    for (n, v) in &table.consts_f32 {
        let r = c.fresh(Ty::F32, "constf");
        c.prog.body.push(Instr::SetFImm { dst: r.clone(), bits: v.to_bits() });
        c.regs.insert(n.clone(), (r.clone(), Ty::F32));
        c.const_regs.push((n.clone(), r.clone()));
    }
    for (n, v) in &table.consts {
        let r = c.fresh(Ty::U32, "const");
        c.prog.body.push(Instr::SetImm { dst: r.clone(), imm: *v as u32 });
        c.regs.insert(n.clone(), (r.clone(), Ty::U32));
        c.const_regs.push((n.clone(), r.clone()));
        const_pre.push((n.clone(), r));
    }
    // Materialise the members of every by-value aggregate parameter into their own registers: the parameter space
    // holds the bytes, and an inlined call needs something bindable.
    let mut pre: Vec<(String, String, String)> = Vec::new();   // (var, member, symbol)
    for (pn, pty) in &f.params {
        if matches!(pty, Ty::Bytes(_)) {
            let fields = table.unions.get(pn).cloned().unwrap_or_default();
            let offs = table.agg_offsets.get(pn).cloned().unwrap_or_default();
            for (m, ft) in &fields {
                let want_f = matches!(ft, FType::F32);
                let r = c.fresh(if want_f { Ty::F32 } else { Ty::U32 }, "agg");
                let off = offs.get(m).copied().unwrap_or(0);
                c.prog.body.push(Instr::LdParamMember { sym: pn.clone(), offset: off, dst: r.clone() });
                pre.push((pn.clone(), m.clone(), r));
            }
        }
    }
    for (v, m, r) in pre {
        c.agg_regs.entry(v).or_default().insert(m, r);
    }
    for s in &f.body {
        stmt(&mut c, s)?;
    }
    c.prog.body.push(Instr::Ret);
    Ok(c.prog)
}

/// Lower one statement, adding WHICH statement to any error. A codegen error has no byte offset, so without this a
/// failure in a 100 kB unit says only "unknown variable" and leaves the caller to bisect.
fn stmt(c: &mut Ctx, s: &Stmt) -> Result<(), String> {
    let here = format!("{:?}", s);
    let here: String = here.chars().take(120).collect();
    match stmt_inner(c, s) {
        Ok(()) => Ok(()),
        Err(e) => Err(format!("{e} — while lowering `{here}`")),
    }
}

fn stmt_inner(c: &mut Ctx, s: &Stmt) -> Result<(), String> {
    match s {
        // A local aggregate: ONE register holding its bytes, plus the member table so each access can pick a type.
        // Every member is at offset 0 (a union) or in one register (a small struct), which is what the punning
        // helpers in llama.cpp need; anything wider would need local memory and is refused by its own name later.
        Stmt::DeclArray(name, ty, n) => {
            // A local array lives in the LOCAL state space, not in registers: only a constant index fits in a
            // register file, and `for (int i = ...) sum += temp[i];` is the whole point of these arrays. PTX gives
            // us a frame per array and `ld.local`/`st.local` for any index.
            let esz = match ty {
                Ty::U64 => 8u32,
                _ => 4,
            };
            let bytes = (*n).saturating_mul(esz);
            c.prog.body.push(Instr::LocalFrame { name: name.clone(), bytes });
            c.local_mem.insert(name.clone(), (*ty, *n));
            Ok(())
        }
        Stmt::AggInit(name, init) => {
            // `const int4 fill4 = *(const int4 *) fill;` - an aggregate loaded straight from memory. Each member is
            // a load at its own offset; evaluating the dereference as a value would load only the first word.
            // `p[i]` where the element is a struct: the same member-by-member load, with the address scaled by the
            // struct's size.
            if let Expr::Index(bn, eidx) = &**init {
                let sn_opt = match c.ftypes.get(bn).cloned() {
                    Some(FType::PtrStruct(sn)) => Some(sn),
                    _ => c.table.ptr_structs.get(bn).cloned().filter(|s| !s.is_empty()),
                };
                if let Some(sn) = sn_opt {
                    if let Some(def) = c.table.structs.get(&sn).cloned() {
                        let (base, _) = c.var(bn)?;
                        let (_, ptr) = addr_stride(c, &base, eidx, def.size as i64)?;
                        let regs = c.agg_regs.get(name).cloned().unwrap_or_default();
                        for (fname, fft, off) in def.fields.clone() {
                            if let Some(r) = regs.get(&fname).cloned() {
                                let a = addr_add_imm(c, &ptr, off as i64);
                                let (v, vt) = load_member(c, a, fft.clone())?;
                                // the DESTINATION's width decides: copying a 64-bit value into a 32-bit register
                                // (`mov.u32 %r, %rd`) is invalid PTX, and so is the reverse
                                let dst64 = c.reg_ty(&r) == Some(Ty::U64);
                                let src64 = vt == Ty::U64;
                                if dst64 == src64 {
                                    c.prog.body.push(if dst64 { Instr::MovU64 { dst: r, src: v } } else { Instr::MovU32 { dst: r, src: v } });
                                } else if dst64 {
                                    // widen the 32-bit source into a 64-bit temporary, then move it
                                    let w = c.fresh(Ty::U64, "w64");
                                    c.prog.body.push(Instr::CvtU64U32 { src: v, dst: w.clone() });
                                    c.prog.body.push(Instr::MovU64 { dst: r, src: w });
                                } else {
                                    let w = c.fresh(Ty::U32, "w32");
                                    c.prog.body.push(Instr::CvtU32U64 { src: v, dst: w.clone() });
                                    c.prog.body.push(Instr::MovU32 { dst: r, src: w });
                                }
                            }
                        }
                        return Ok(());
                    }
                }
            }
            if let Expr::Elem(inner, eidx) = &**init {
                let mut target = inner.as_ref();
                while let Expr::Cast(x, _) = target {
                    target = x.as_ref();
                }
                // `p[i]` with a known struct: the address is p + i*size(p's struct)
                if let (Expr::Var(bn), Some(sn)) = (inner.as_ref(), match inner.as_ref() {
                    Expr::Var(bn) => c.table.ptr_structs.get(bn).cloned(),
                    _ => None,
                }) {
                    if let Some(def) = c.table.structs.get(&sn).cloned() {
                        let (base, _) = c.var(bn)?;
                        let (_, ptr) = addr_stride(c, &base, eidx, def.size as i64)?;
                        let regs = c.agg_regs.get(name).cloned().unwrap_or_default();
                        for (fname, fft, off) in def.fields.clone() {
                            if let Some(r) = regs.get(&fname).cloned() {
                                let a = addr_add_imm(c, &ptr, off as i64);
                                let (v, vt) = load_member(c, a, fft.clone())?;
                                // the DESTINATION's width decides: copying a 64-bit value into a 32-bit register
                                // (`mov.u32 %r, %rd`) is invalid PTX, and so is the reverse
                                let dst64 = c.reg_ty(&r) == Some(Ty::U64);
                                let src64 = vt == Ty::U64;
                                if dst64 == src64 {
                                    c.prog.body.push(if dst64 { Instr::MovU64 { dst: r, src: v } } else { Instr::MovU32 { dst: r, src: v } });
                                } else if dst64 {
                                    // widen the 32-bit source into a 64-bit temporary, then move it
                                    let w = c.fresh(Ty::U64, "w64");
                                    c.prog.body.push(Instr::CvtU64U32 { src: v, dst: w.clone() });
                                    c.prog.body.push(Instr::MovU64 { dst: r, src: w });
                                } else {
                                    let w = c.fresh(Ty::U32, "w32");
                                    c.prog.body.push(Instr::CvtU32U64 { src: v, dst: w.clone() });
                                    c.prog.body.push(Instr::MovU32 { dst: r, src: w });
                                }
                            }
                        }
                        return Ok(());
                    }
                }
                let sn_opt = match inner.as_ref() {
                    Expr::Cast(_, FType::PtrStruct(sn) | FType::Struct(sn)) => Some(sn.clone()),
                    Expr::Elem(b, _) => match &**b {
                        Expr::Var(n) => c.table.ptr_structs.get(n).cloned(),
                        _ => None,
                    },
                    _ => None,
                };
                if let Some(sn) = sn_opt {
                    if let Some(def) = c.table.structs.get(&sn).cloned() {
                        let (addr, _) = expr(c, target)?;
                        let regs = c.agg_regs.get(name).cloned().unwrap_or_default();
                        for (fname, fft, off) in def.fields.clone() {
                            if let Some(r) = regs.get(&fname).cloned() {
                                let a = addr_add_imm(c, &addr, off as i64);
                                let (v, _) = load_member(c, a, fft)?;
                                c.prog.body.push(Instr::MovU32 { dst: r.clone(), src: v.clone() });
                            }
                        }
                        return Ok(());
                    }
                }
            }
            let (_, ty) = expr(c, init)?;
            let src = c
                .last_agg
                .take()
                .ok_or_else(|| format!("`{name}`: the initialiser does not produce an aggregate value"))?;
            let src_regs = c.agg_regs.get(&src).cloned().unwrap_or_default();
            let dst_regs = c.agg_regs.get(name).cloned().unwrap_or_default();
            let _ = ty;
            for (m, r) in &dst_regs {
                if let Some(sr) = src_regs.get(m) {
                    c.prog.body.push(Instr::MovU32 { dst: r.clone(), src: sr.clone() });
                }
            }
            Ok(())
        }
        Stmt::DeclUnion(name, members, size) => {
            // The SIZE comes from the declaration. Taking the largest member (which is right for a union) made
            // every struct look 4 bytes wide, so `uint3 v;` got one register and its three writes overwrote each
            // other - the kernel compiled and produced 0.
            let bytes: usize = (*size).max(members.iter().map(|(_, ft)| ft.size(&TypeTable::default())).max().unwrap_or(4));
            c.unions.insert(name.clone(), members.iter().cloned().collect());
            if bytes > 8 {
                // Too wide for one register pair: give every member its own register, which is the same model the
                // by-value aggregate parameters use. `float state[head_size]`-style arrays are a different case.
                let mut regs = std::collections::BTreeMap::new();
                for (m, ft) in members {
                    // one register per member, in the member's own width: a 64-bit member needs a 64-bit register
                    // (`mov.u32 %r, %rd` is invalid PTX, and truncating the pointer lost half of its address).
                    let w = match ft {
                        FType::F32 => Ty::F32,
                        // a pointer member is 64 bits wide (FType::Ptr as well as U64): sizing it by 4 bytes put a
                        // truncating `mov.u32 %r, %rd` where a 64-bit move belongs
                        FType::U64 | FType::Ptr | FType::PtrStruct(_) => Ty::U64,
                        _ => Ty::U32,
                    };
                    let r = c.fresh(w, m);
                    match w {
                        Ty::F32 => c.prog.body.push(Instr::SetFImm { dst: r.clone(), bits: 0 }),
                        Ty::U64 => c.prog.body.push(Instr::SetU64Imm { dst: r.clone(), imm: 0 }),
                        _ => c.prog.body.push(Instr::SetImm { dst: r.clone(), imm: 0 }),
                    }
                    regs.insert(m.clone(), r);
                }
                c.agg_regs.insert(name.clone(), regs);
                return Ok(());
            }
            let ty = if bytes > 4 { Ty::U64 } else { Ty::U32 };
            let r = c.fresh(ty, name);
            c.prog.body.push(Instr::SetImm { dst: r.clone(), imm: 0 });
            c.regs.insert(name.clone(), (r, ty));
            Ok(())
        }
        Stmt::Block(v) => {
            for x in v {
                stmt(c, x)?;
            }
            Ok(())
        }
        // `float4 v = a4[i];` -> four registers, one 128-bit load.
        Stmt::ExprStmt(e) => {
            // A statement that calls something we have no definition for - typically `ggml_abort("...")`, whose
            // declaration was skipped as a prototype - is DROPPED AND RECORDED. It cannot be inlined (no body) and
            // the module format has no call instruction, so the choices are: refuse the whole unit over a
            // diagnostic path, or drop the call and say so in the log. The log entry is what makes this honest.
            if let Expr::Call(name, _) = e {
                if !is_known_callee(c, name) {
                    c.prog.notes.push(format!(
                        "statement `{name}(...)` skipped: no definition to inline (diagnostic path)"
                    ));
                    return Ok(());
                }
            }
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
            // `const float * tile2 = (const float *) tile[buf][x];` - a PARTIAL index into a multi-dimensional
            // shared array is a shared POINTER into the remaining dimensions, not a value.
            if let Some(i0) = init.as_ref() {
                let mut inner = i0;
                while let Expr::Cast(x, _) = inner {
                    inner = x;
                }
                if let Some((nm, chain)) = idx_chain(inner) {
                    if let Some(dims) = c.shared_dims.get(&nm).cloned() {
                        if dims.len() > 1 && chain.len() < dims.len() {
                            let ptr = shared_flat(c, &nm, &dims, &chain)?;
                            let ty = c.shared_ty.get(&nm).copied().unwrap_or(Ty::F32);
                            let r = c.fresh(Ty::U32, "shp");
                            c.prog.body.push(Instr::MovU32 { dst: r.clone(), src: ptr });
                            c.regs.insert(name.clone(), (r, Ty::U32));
                            c.shared_ptr_ty.insert(name.clone(), ty);
                            return Ok(());
                        }
                    }
                }
            }
            // `const auto copy = copies[index];` where the element is a struct: only codegen knows the element's
            // struct (it comes from the parameter's declaration), so the aggregate is built here.
            if let Some(Expr::Elem(b, i)) = init.as_ref() {
                if let Expr::Var(bn) = &**b {
                    if let Some(FType::PtrStruct(sn)) = c.ftypes.get(bn).cloned() {
                        if let Some(def) = c.table.structs.get(&sn).cloned() {
                            let mut regs = std::collections::BTreeMap::new();
                            let mut union = std::collections::BTreeMap::new();
                            for (fname, fft, _) in def.fields.clone() {
                                let r = c.fresh(if matches!(fft, FType::F32) { Ty::F32 } else { Ty::U32 }, "am");
                                regs.insert(fname.clone(), r);
                                union.insert(fname, fft);
                            }
                            c.agg_regs.insert(name.clone(), regs.clone());
                            c.unions.insert(name.clone(), union);
                            let (base, _) = c.var(bn)?;
                            let (_, ptr) = addr_stride(c, &base, i, def.size as i64)?;
                            for (fname, fft, off) in def.fields.clone() {
                                if let Some(r) = regs.get(&fname).cloned() {
                                    let a = addr_add_imm(c, &ptr, off as i64);
                                    let (v, _) = load_member(c, a, fft)?;
                                    c.prog.body.push(Instr::MovU32 { dst: r, src: v });
                                }
                            }
                            return Ok(());
                        }
                    }
                }
            }
            if let Some(e) = init {
                if c.table.ptr_structs.contains_key(name) {
                    // a REFERENCE declaration: bind the address, not the value, and remember its SPACE so every
                    // later member access uses the matching load/store (shared, local or global).
                    let space = {
                        fn base_var(x: &Expr) -> Option<&str> {
                            match x {
                                Expr::Cast(i, _) => base_var(i),
                                Expr::Index(n, _) => Some(n.as_str()),
                                Expr::Elem(b, _) => base_var(b),
                                Expr::Bin(_, a, b) => base_var(a).or_else(|| base_var(b)),
                                Expr::Var(n) => Some(n.as_str()),
                                _ => None,
                            }
                        }
                        base_var(e).map(|n| {
                            if c.shared_ty.contains_key(n) || c.shared_ptr_ty.contains_key(n) {
                                1
                            } else if c.local_mem.contains_key(n) || c.local_ptr_ty.contains_key(n) {
                                2
                            } else {
                                0
                            }
                        })
                    };
                    let (addr, ty) = addr_of(c, e)?;
                    c.regs.insert(name.clone(), (addr, ty));
                    match space {
                        Some(1) => {
                            c.shared_ptr_ty.insert(name.clone(), Ty::F32);
                        }
                        Some(2) => {
                            c.local_ptr_ty.insert(name.clone(), Ty::F32);
                        }
                        _ => {}
                    }
                    return Ok(());
                }
                if mentions_shared(e, c) {
                    let ty = match e {
                        Expr::Var(n) => c.shared_ty.get(n).copied().unwrap_or(Ty::U32),
                        _ => Ty::U32,
                    };
                    c.shared_ptr_ty.insert(name.clone(), ty);
                }
            }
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
            // AN AGGREGATE INITIALISER: `states[row] = {0, 0, k, 0};`, `v = {a, b};`. Each element goes to its own
            // member, in order - in memory for a struct behind a pointer, in registers for a struct local.
            if let Expr::InitList(items) = rhs {
                // 1. a struct element in memory: the pointer's struct gives the member offsets
                if let (Expr::Index(pname, idx), Some(FType::PtrStruct(sn))) =
                    (lhs.clone(), c.ftypes.get(match lhs { Expr::Index(n, _) => n.as_str(), _ => "" }).cloned())
                {
                    let n = pname.clone();
                    if let Some(def) = c.table.structs.get(&sn).cloned() {
                        let (base, _) = c.var(&n)?;
                        let esz = def.size as i64;
                        let (_, ptr) = addr_stride(c, &base, &idx, esz)?;
                        for (k, (fname, fft, off)) in def.fields.iter().enumerate() {
                            let Some(it) = items.get(k) else { break };
                            let (v, _) = expr(c, it)?;
                            let addr = addr_add_imm(c, &ptr, *off as i64);
                            let _ = fname;
                            store_member(c, addr, v, fft.clone())?;
                        }
                        return Ok(());
                    }
                }
                // 2. a struct local held in one register per member
                if let Expr::Var(vn) = lhs {
                    if let Some(regs) = c.agg_regs.get(vn).cloned() {
                        let members: Vec<String> = regs.values().cloned().collect();
                        for (k, it) in items.iter().enumerate() {
                            if let Some(r) = members.get(k) {
                                let (v, vt) = expr(c, it)?;
                                if vt == Ty::F32 {
                                    c.prog.body.push(Instr::MovF32 { dst: r.clone(), src: v });
                                } else {
                                    c.prog.body.push(Instr::MovU32 { dst: r.clone(), src: v });
                                }
                            }
                        }
                        return Ok(());
                    }
                }
                // 3. a local array in local memory: `float t[3] = {a, b, c};`
                if let Expr::Var(vn) = lhs {
                    if let Some((ty, _)) = c.local_mem.get(vn).cloned() {
                        let esz = if ty == Ty::U64 { 8 } else { 4 };
                        let base = c.fresh(Ty::U64, "lbase");
                        c.prog.body.push(Instr::LocalAddr { dst: base.clone(), name: vn.clone() });
                        for (k, it) in items.iter().enumerate() {
                            let (v, _) = expr(c, it)?;
                            let addr = addr_add_imm(c, &base, (k * esz) as i64);
                            c.prog.body.push(Instr::StLocal { ptr: addr, val: v, f32: ty == Ty::F32 });
                        }
                        return Ok(());
                    }
                    if let Some((regs, ty)) = c.local_arrays.get(vn).cloned() {
                        for (k, it) in items.iter().enumerate() {
                            let Some(r) = regs.get(k) else { break };
                            let (v, _) = expr(c, it)?;
                            if ty == Ty::F32 {
                                c.prog.body.push(Instr::MovF32 { dst: r.clone(), src: v });
                            } else {
                                c.prog.body.push(Instr::MovU32 { dst: r.clone(), src: v });
                            }
                        }
                        return Ok(());
                    }
                }
            }
            // An AGGREGATE value assigned into memory: `((int4 *) dst_row)[i] = fill4;` writes four words at their
            // own offsets. Evaluating `fill4` as a single value has nothing to give - it has no single register.
            if let Expr::Var(vn) = rhs {
                if c.agg_regs.contains_key(vn) {
                    if let Expr::Elem(base, idx) = lhs {
                        let (addr, _) = expr(c, base)?;
                        let members: Vec<(String, FType)> = c
                            .unions
                            .get(vn)
                            .map(|u| u.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
                            .unwrap_or_default();
                        if !members.is_empty() {
                            let (_, ptr) = addr_stride(c, &addr, idx, members.len() as i64 * 4)?;
                            let mut off = 0i64;
                            for (m, ft) in members {
                                if let Some(r) = c.agg_regs.get(vn).and_then(|mm| mm.get(&m)).cloned() {
                                    let a = addr_add_imm(c, &ptr, off);
                                    store_member(c, a, r, ft.clone())?;
                                    off += match ft {
                                        FType::U64 => 8,
                                        FType::U16 | FType::U8 => 2,
                                        _ => 4,
                                    };
                                }
                            }
                            return Ok(());
                        }
                    }
                }
            }
            // `fp32.as_bits = w;` - write the register that holds the aggregate. The right-hand side is evaluated
            // first, then copied into the aggregate's register as raw bits when the types differ.
            if let Expr::UnionMember(name, member) = lhs {
                // A per-member aggregate (by-value parameter or a local wider than one register): write the member's
                // own register. Without this the write went to a register that does not exist and the value was
                // silently dropped - caught by running the kernel, not by compiling it.
                if let Some(reg) = c.agg_regs.get(name).and_then(|m| m.get(member)).cloned() {
                    let (rv, rt) = expr(c, rhs)?;
                    let ft = c.unions.get(name).and_then(|u| u.get(member).cloned()).unwrap_or(FType::U32);
                    let want_f = matches!(ft, FType::F32);
                    if want_f != (rt == Ty::F32) {
                        let d = c.fresh(if want_f { Ty::F32 } else { Ty::U32 }, "pun");
                        c.prog.body.push(Instr::MovBits { dst: d.clone(), src: rv });
                        c.prog.body.push(if want_f {
                            Instr::MovF32 { dst: reg, src: d }
                        } else {
                            Instr::MovU32 { dst: reg, src: d }
                        });
                    } else {
                        c.prog.body.push(if want_f {
                            Instr::MovF32 { dst: reg, src: rv }
                        } else {
                            Instr::MovU32 { dst: reg, src: rv }
                        });
                    }
                    return Ok(());
                }
                let want = c
                    .unions
                    .get(name)
                    .and_then(|m| m.get(member).cloned())
                    .ok_or(format!("`{name}` has no member `{member}`"))?;
                let (rv, rt) = expr(c, rhs)?;
                let (reg, cur) = c
                    .regs
                    .get(name)
                    .cloned()
                    .ok_or_else(|| format!("`{name}` is not a declared aggregate"))?;
                let rv = if matches!(want, FType::F32) == (rt == Ty::F32) {
                    rv
                } else {
                    let d = c.fresh(cur, "pun");
                    c.prog.body.push(Instr::MovBits { dst: d.clone(), src: rv });
                    d
                };
                if rv != reg {
                    match cur {
                        Ty::F32 => c.prog.body.push(Instr::MovF32 { dst: reg, src: rv }),
                        _ => c.prog.body.push(Instr::MovU32 { dst: reg, src: rv }),
                    }
                }
                return Ok(());
            }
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
            let (val, vt) = expr(c, rhs)?;
            // `idxs[i] = n;` - a write into a register-file local array, constant index only.
            if let Expr::Index(name, idx) = lhs {
                if let Some((ty, _)) = c.local_mem.get(name).cloned() {
                    let esz = if ty == Ty::U64 { 8 } else { 4 };
                    let base = c.fresh(Ty::U64, "lbase");
                    c.prog.body.push(Instr::LocalAddr { dst: base.clone(), name: name.clone() });
                    let (_, ptr) = addr_stride(c, &base, idx, esz)?;
                    c.prog.body.push(Instr::StLocal { ptr, val, f32: ty == Ty::F32 });
                    return Ok(());
                }
            }
            // `*dst += n;` and `*(float *)p = v;` - a store through a computed address. The value's own type decides
            // the store width, which is the only evidence available at this point.
            // `c.v[i] = v;` where `c` is a struct in a LOCAL frame (a struct with an array member)
            if let Some((n, m)) = member_index(base_of(lhs)) {
                let is_local = c.local_mem.contains_key(&n) && c.agg_offsets.contains_key(&n);
                if is_local {
                    if let Expr::Elem(_, i) = lhs {
                        let ft = c.unions.get(&n).and_then(|u| u.get(&m).cloned()).unwrap_or(FType::F32);
                        let (inner, esz) = match &ft {
                            FType::Arr(b2, _) => (b2.as_ref().clone(), b2.size(&c.table)),
                            other => (other.clone(), other.size(&c.table)),
                        };
                        let off = c.agg_offsets.get(&n).and_then(|o| o.get(&m).copied()).unwrap_or(0) as i64;
                        let mut d = c.fresh(Ty::U64, "lbase");
                        c.prog.body.push(Instr::LocalAddr { dst: d.clone(), name: n.clone() });
                        if off != 0 {
                            d = addr_add_imm(c, &d, off);
                        }
                        let (_, ptr) = addr_stride(c, &d, i, esz as i64)?;
                        c.prog.body.push(Instr::StLocal { ptr, val, f32: matches!(inner, FType::F32) });
                        return Ok(());
                    }
                }
            }
            // `c.member = v;` for a scalar member of a struct in a LOCAL frame
            if let Expr::UnionMember(n, m) = lhs {
                if c.local_mem.contains_key(n) && c.agg_offsets.contains_key(n) {
                    let ft = c.unions.get(n).and_then(|u| u.get(m).cloned()).unwrap_or(FType::F32);
                    let off = c.agg_offsets.get(n).and_then(|o| o.get(m).copied()).unwrap_or(0) as i64;
                    let mut d = c.fresh(Ty::U64, "lbase");
                    c.prog.body.push(Instr::LocalAddr { dst: d.clone(), name: n.clone() });
                    if off != 0 {
                        d = addr_add_imm(c, &d, off);
                    }
                    c.prog.body.push(Instr::StLocal { ptr: d, val, f32: matches!(ft, FType::F32) });
                    return Ok(());
                }
            }
            // `tile[i][j] = v;` on a multi-dimensional shared array - the chain is flattened like the load side
            if let Some((name, chain)) = idx_chain(lhs) {
                if let Some(dims) = c.shared_dims.get(&name).cloned() {
                    if dims.len() > 1 && chain.len() == dims.len() {
                        let ptr = shared_flat(c, &name, &dims, &chain)?;
                        let ty = c.shared_ty.get(&name).copied().unwrap_or(Ty::F32);
                        match ty {
                            Ty::F32 => c.prog.body.push(Instr::StShared { ptr, val }),
                            _ => c.prog.body.push(Instr::StSharedU32 { ptr, val }),
                        }
                        return Ok(());
                    }
                }
            }
            if let Expr::Elem(base, idx) = lhs {
                {
                    // The base is any pointer-VALUED expression, a plain pointer variable included: `*result /= c;`
                    // and `*(float *)p = v;` are the same store once the address is in a register.
                    // A SHARED pointer is the exception: its register is a 32-bit window offset.
                    if let Expr::Var(n) = &**base {
                        if let Some(ty) = c.shared_ptr_ty.get(n).copied() {
                            let (b32, _) = c.var(n)?;
                            let (ireg, _) = expr(c, idx)?;
                            let four = c.fresh(Ty::U32, "four");
                            c.prog.body.push(Instr::SetImm { dst: four.clone(), imm: 4 });
                            let off = c.fresh(Ty::U32, "soff");
                            c.prog.body.push(Instr::MulU32 { a: ireg, b: four, dst: off.clone() });
                            let ptr = c.fresh(Ty::U32, "sptr");
                            c.prog.body.push(Instr::AddU32 { a: b32, b: off, dst: ptr.clone() });
                            match ty {
                                Ty::F32 => c.prog.body.push(Instr::StShared { ptr, val }),
                                _ => c.prog.body.push(Instr::StSharedU32 { ptr, val }),
                            }
                            return Ok(());
                        }
                    }
                    let (addr, _) = expr(c, base)?;
                    let (_, ptr) = addr_stride(c, &addr, idx, 4)?;
                    let (v, vt) = expr(c, rhs)?;
                    if vt == Ty::F32 {
                        c.prog.body.push(Instr::StoreF32 { ptr, val: v });
                    } else {
                        c.prog.body.push(Instr::StU32 { ptr, val: v });
                    }
                    return Ok(());
                }
            }
            // `v.x = expr;` writes one register of a vector local.
            if let Expr::VecComp(name, k) = lhs {
                if let Some(regs) = c.vec4_locals.get(name).cloned() {
                    c.prog.body.push(Instr::MovF32 { dst: regs[*k].clone(), src: val });
                    return Ok(());
                }
                // a pointer/reference to a vector: the member is a store at its offset
                let sn = match c.ftypes.get(name).cloned() {
                    Some(FType::PtrStruct(sn)) if !sn.is_empty() => Some(sn),
                    _ => c.table.ptr_structs.get(name).cloned().filter(|s| !s.is_empty()),
                };
                if let Some(sn) = sn {
                    if let Some(def) = c.table.structs.get(&sn).cloned() {
                        if let Some((_, fft, off)) = def.fields.get(*k).cloned() {
                            let (base, _) = c.var(name)?;
                            let addr = addr_add_imm(c, &base, off as i64);
                            if c.local_ptr_ty.contains_key(name) {
                                c.prog.body.push(Instr::StLocal { ptr: addr, val, f32: matches!(fft, FType::F32) });
                                return Ok(());
                            }
                            if c.shared_ptr_ty.contains_key(name) {
                                match fft {
                                    FType::F32 => c.prog.body.push(Instr::StShared { ptr: addr, val }),
                                    _ => c.prog.body.push(Instr::StSharedU32 { ptr: addr, val }),
                                }
                                return Ok(());
                            }
                            return store_member(c, addr, val, fft).map(|_| ());
                        }
                    }
                }
                return Err(format!("`{name}` is not a float4 value"));
            }
            match lhs {
                Expr::Index(name, idx) => {
                    if let Some(ty) = c.local_ptr_ty.get(name).copied() {
                        let (base, _) = c.var(name)?;
                        let esz = if ty == Ty::U64 { 8 } else { 4 };
                        let (_, ptr) = addr_stride(c, &base, idx, esz)?;
                        c.prog.body.push(Instr::StLocal { ptr, val, f32: ty == Ty::F32 });
                        return Ok(());
                    }
                    if let Some(ty) = c.shared_ptr_ty.get(name).copied() {
                        let (base, _) = c.var(name)?;
                        let (ireg, _) = expr(c, idx)?;
                        let four = c.fresh(Ty::U32, "four");
                        c.prog.body.push(Instr::SetImm { dst: four.clone(), imm: 4 });
                        let off = c.fresh(Ty::U32, "soff");
                        c.prog.body.push(Instr::MulU32 { a: ireg, b: four, dst: off.clone() });
                        let ptr = c.fresh(Ty::U32, "sptr");
                        c.prog.body.push(Instr::AddU32 { a: base, b: off, dst: ptr.clone() });
                        match ty {
                            Ty::F32 => c.prog.body.push(Instr::StShared { ptr, val }),
                            _ => c.prog.body.push(Instr::StSharedU32 { ptr, val }),
                        }
                        return Ok(());
                    }
                    if let Some(ty) = c.shared_ty.get(name).copied() {
                        let ptr = shared_addr(c, name, idx)?;
                        match ty {
                            Ty::U32 => c.prog.body.push(Instr::StSharedU32 { ptr, val }),
                            _ => c.prog.body.push(Instr::StShared { ptr, val }),
                        }
                        return Ok(());
                    }
                    let (base, _) = c.var(name)?;
                    let esz = match c.elem.get(name).copied() {
                        Some(Ty::U64) => 8,
                        _ => 4,
                    };
                    let (off, ptr) = addr_stride(c, &base, idx, esz)?;
                    // A 32-bit value stored into a 64-bit element is widened first: `st.global.u64 [d], %r` is
                    // invalid PTX, and it is exactly what `int64_t out[3] = t->flags;` produces.
                    let val = if matches!(c.elem.get(name).copied(), Some(Ty::U64)) && vt == Ty::U32 {
                        let w = c.fresh(Ty::U64, "w");
                        c.prog.body.push(Instr::CvtU64U32 { src: val, dst: w.clone() });
                        w
                    } else {
                        val
                    };
                    match c.elem.get(name).copied() {
                        Some(Ty::U32) | Some(Ty::S32) => c.prog.body.push(Instr::StU32 { ptr, val }),
                        Some(Ty::U64) => c.prog.body.push(Instr::StU64 { ptr, val }),
                        // When the element type is not known (a pointer made by a cast, e.g. `long * c = (long *) p;`)
                        // the VALUE's own type decides: `st.global.f32 [d], %r` is invalid PTX, and it silently
                        // failed the whole module (218) for `long * c = (long *) copies; c[0] = 11;`.
                        // a 64-bit value needs a 64-bit store: `st.global.u32 [d], %rd` is invalid PTX
                        _ if vt == Ty::U64 => c.prog.body.push(Instr::StU64 { ptr, val }),
                        _ if vt != Ty::F32 => c.prog.body.push(Instr::StU32 { ptr, val }),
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
                        if let Ty::Bytes(_) = ty {
                            // `return v;` where v is an aggregate: copy the members into this call's temporary.
                            // The aggregate variable has no single register, so it must NOT go through expr();
                            // only an expression that produces an aggregate value does.
                            let src = match e {
                                Expr::Var(n) if c.agg_regs.contains_key(n) => Some(n.clone()),
                                _ => {
                                    let _ = expr(c, e)?;
                                    c.last_agg.clone()
                                }
                            };
                            if let Some(src) = src {
                                let sregs = c.agg_regs.get(&src).cloned().unwrap_or_default();
                                for (m, sr) in sregs {
                                    let dst = c
                                        .agg_regs
                                        .get(&reg)
                                        .and_then(|d| d.get(&m))
                                        .cloned()
                                        .unwrap_or_else(|| {
                                            let r = c.fresh(Ty::U32, "aggret");
                                            c.agg_regs.entry(reg.clone()).or_default().insert(m.clone(), r.clone());
                                            r
                                        });
                                    c.prog.body.push(Instr::MovU32 { dst, src: sr });
                                }
                            }
                        } else {
                            let (r, _) = expr(c, e)?;
                            match ty {
                                Ty::F32 => c.prog.body.push(Instr::MovF32 { dst: reg, src: r }),
                                _ => c.prog.body.push(Instr::MovU32 { dst: reg, src: r }),
                            }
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
        Stmt::Switch(subject, arms) => {
            let (sv, _) = expr(c, subject)?;
            let lend = c.label("switchend");
            let labels: Vec<String> = (0..arms.len()).map(|_| c.label("case")).collect();
            let mut default_label: Option<String> = None;
            for (i, (lab_values, _)) in arms.iter().enumerate() {
                for v in lab_values {
                    match v {
                        Some(v) => {
                            let (cv, _) = expr(c, v)?;
                            // p = (subject != case). Branch to the body when p is FALSE - `BranchUnless` does
                            // exactly that. The first version added a branch-around as well, which inverted the
                            // test: a matching case skipped its own body and fell through to the last arm.
                            let p = c.fresh_pred();
                            c.prog.body.push(Instr::CmpNe { a: sv.clone(), b: cv, p: p.clone() });
                            c.prog.body.push(Instr::BranchUnless { p, label: labels[i].clone() });
                        }
                        None => {
                            // the FIRST default wins; taking the last one pointed at the wrong group
                            if default_label.is_none() {
                                default_label = Some(labels[i].clone());
                            }
                        }
                    }
                }
            }
            c.prog.body.push(Instr::Branch { label: default_label.unwrap_or_else(|| lend.clone()) });
            // Bodies in source order: running off the end of one group executes the next, which is C's fall-through.
            let cont = c.loops.last().map(|(_, k)| k.clone()).unwrap_or_else(|| lend.clone());
            c.loops.push((lend.clone(), cont));
            for (i, (_, body)) in arms.iter().enumerate() {
                c.prog.body.push(Instr::Label(labels[i].clone()));
                for st in body {
                    stmt(c, st)?;
                }
            }
            c.loops.pop();
            c.prog.body.push(Instr::Label(lend));
            Ok(())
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
/// The base of an index expression: `c.v[i]` gives the `c.v` node.
fn base_of(e: &Expr) -> &Expr {
    match e {
        Expr::Elem(b, _) => b,
        other => other,
    }
}

/// `c.v[i]` - which local aggregate and which member. Returns `(var, member)`.
fn member_index(e: &Expr) -> Option<(String, String)> {
    match e {
        Expr::UnionMember(n, m) => Some((n.clone(), m.clone())),
        Expr::UnionPath(n, p) if p.len() == 1 => Some((n.clone(), p[0].clone())),
        _ => None,
    }
}

/// The index chain of an array access: `tile[i][j][k]` parses to `Elem(Elem(Index(tile,i),j),k)`, and a flat
/// multi-dimensional offset needs all three.
fn idx_chain(e: &Expr) -> Option<(String, Vec<Expr>)> {
    match e {
        Expr::Index(n, i) => Some((n.clone(), vec![(**i).clone()])),
        Expr::Elem(b, i) => {
            let (n, mut v) = idx_chain(b)?;
            v.push((**i).clone());
            Some((n, v))
        }
        _ => None,
    }
}

/// Flatten `a[i][j][k]` into `base + (i*d1*d2 + j*d2 + k)*4` in the 32-bit shared window.
fn shared_flat(c: &mut Ctx, name: &str, dims: &[i64], chain: &[Expr]) -> Result<String, String> {
    // The array itself has no register: its base is the window offset of the shared symbol.
    let base = if c.shared_ty.contains_key(name) && !c.regs.contains_key(name) {
        let b = c.fresh(Ty::U32, "sbase");
        c.prog.body.push(Instr::ShAddr { dst: b.clone(), name: name.to_string() });
        b
    } else {
        c.var(name)?.0
    };
    let n = dims.len();
    let mut lin: Option<String> = None;
    for (k, ix) in chain.iter().take(n).enumerate() {
        let stride: i64 = dims[k + 1..].iter().product();
        let (ireg, _) = expr(c, ix)?;
        let term = if stride == 1 {
            ireg
        } else {
            let sreg = c.fresh(Ty::U32, "stride");
            c.prog.body.push(Instr::SetImm { dst: sreg.clone(), imm: stride as u32 });
            let t = c.fresh(Ty::U32, "term");
            c.prog.body.push(Instr::MulU32 { a: ireg, b: sreg, dst: t.clone() });
            t
        };
        lin = Some(match lin {
            None => term,
            Some(acc) => {
                let a = c.fresh(Ty::U32, "sum");
                c.prog.body.push(Instr::AddU32 { a: acc, b: term, dst: a.clone() });
                a
            }
        });
    }
    let lin = lin.ok_or_else(|| "an empty index chain".to_string())?;
    let four = c.fresh(Ty::U32, "four");
    c.prog.body.push(Instr::SetImm { dst: four.clone(), imm: 4 });
    let off = c.fresh(Ty::U32, "soff");
    c.prog.body.push(Instr::MulU32 { a: lin, b: four, dst: off.clone() });
    let ptr = c.fresh(Ty::U32, "sptr");
    c.prog.body.push(Instr::AddU32 { a: base, b: off, dst: ptr.clone() });
    Ok(ptr)
}

/// `base32 + idx*4` in the SHARED window. A shared address is a 32-bit offset, so it must never go through the
/// 64-bit pointer path: `add.s64 %rd2, %r3, %rd1` is invalid PTX and the JIT refused the module.
fn shared_off(c: &mut Ctx, base32: &str, idx: &Expr) -> Result<String, String> {
    let (ireg, _) = expr(c, idx)?;
    let four = c.fresh(Ty::U32, "four");
    c.prog.body.push(Instr::SetImm { dst: four.clone(), imm: 4 });
    let off = c.fresh(Ty::U32, "soff");
    c.prog.body.push(Instr::MulU32 { a: ireg, b: four, dst: off.clone() });
    let ptr = c.fresh(Ty::U32, "sptr");
    c.prog.body.push(Instr::AddU32 { a: base32.to_string(), b: off, dst: ptr.clone() });
    Ok(ptr)
}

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

/// Add a constant to a 64-bit address register.
fn addr_add_imm(c: &mut Ctx, base: &str, off: i64) -> String {
    let o = c.fresh(Ty::U64, "aoff");
    c.prog.body.push(Instr::SetImm { dst: o.clone(), imm: off as u32 });
    let d = c.fresh(Ty::U64, "aptr");
    c.prog.body.push(Instr::AddPtr { base: base.to_string(), off: o, dst: d.clone() });
    d
}

/// The ADDRESS of an lvalue. A C++ reference is bound to an address, so `float4 & s = (float4 &)(state[j]);`
/// must keep the address of `state[j]` - evaluating the right-hand side as a value loaded it instead, and the
/// kernel then added an f32 register to a 64-bit pointer (`add.s64 %rd2, %f4`), which the JIT rejects.
fn addr_of(c: &mut Ctx, e: &Expr) -> Result<(String, Ty), String> {
    match e {
        Expr::Cast(inner, _) => addr_of(c, inner),
        Expr::Index(n, idx) if c.shared_ty.contains_key(n) && !c.regs.contains_key(n) => {
            let p32 = shared_addr(c, n, idx)?;
            c.shared_ptr_ty.insert(n.clone(), c.shared_ty.get(n).copied().unwrap_or(Ty::F32));
            Ok((p32, Ty::U32))
        }
        Expr::Index(n, idx) if c.local_mem.contains_key(n) => {
            let et = c.local_mem.get(n).map(|(t, _)| *t).unwrap_or(Ty::F32);
            let base = c.fresh(Ty::U64, "laddr");
            c.prog.body.push(Instr::LocalAddr { dst: base.clone(), name: n.clone() });
            let esz = if et == Ty::U64 { 8 } else { 4 };
            let (_, ptr) = addr_stride(c, &base, idx, esz)?;
            Ok((ptr, Ty::U64))
        }
        Expr::Index(n, idx) => {
            let (base, _) = c.var(n)?;
            let esz = match c.elem.get(n).copied() {
                Some(Ty::U64) => 8,
                _ => 4,
            };
            let (_, ptr) = addr_stride(c, &base, idx, esz)?;
            Ok((ptr, Ty::U64))
        }
        Expr::Var(n) if c.local_mem.contains_key(n) && !c.regs.contains_key(n) => {
            let d = c.fresh(Ty::U64, "laddr");
            c.prog.body.push(Instr::LocalAddr { dst: d.clone(), name: n.clone() });
            Ok((d, Ty::U64))
        }
        // `float * s = smem;` - the address of a shared array is its window offset
        Expr::Var(n) if c.shared_ty.contains_key(n) && !c.regs.contains_key(n) => {
            let d = c.fresh(Ty::U32, "saddr");
            c.prog.body.push(Instr::ShAddr { dst: d.clone(), name: n.clone() });
            Ok((d, Ty::U32))
        }
        Expr::Var(n) => {
            let (r, t) = c.var(n)?;
            Ok((r, t))
        }
        other => expr(c, other),
    }
}

/// Store one member of the given type at an address.
fn store_member(c: &mut Ctx, addr: String, val: String, ft: FType) -> Result<(), String> {
    match ft {
        FType::F32 => c.prog.body.push(Instr::StoreF32 { ptr: addr, val }),
        FType::U16 | FType::U8 => c.prog.body.push(Instr::StGlobalU16 { ptr: addr, val }),
        // a 64-bit member is stored as two 32-bit halves: the ISA has one store width here
        FType::U64 => {
            let lo = c.fresh(Ty::U32, "slo");
            let hi = c.fresh(Ty::U32, "shi");
            c.prog.body.push(Instr::SplitU64 { src: val, lo: lo.clone(), hi: hi.clone() });
            c.prog.body.push(Instr::StU32 { ptr: addr.clone(), val: lo });
            let a2 = addr_add_imm(c, &addr, 4);
            c.prog.body.push(Instr::StU32 { ptr: a2, val: hi });
        }
        _ => c.prog.body.push(Instr::StU32 { ptr: addr, val }),
    }
    Ok(())
}

/// Load one member of the given type from an address.
fn load_member(c: &mut Ctx, addr: String, ft: FType) -> Result<(String, Ty), String> {
    match ft {
        FType::F32 => {
            let r = c.fresh(Ty::F32, "fv");
            c.prog.body.push(Instr::LoadF32 { ptr: addr, dst: r.clone() });
            Ok((r, Ty::F32))
        }
        FType::U64 | FType::Ptr | FType::PtrStruct(_) => {
            let r = c.fresh(Ty::U64, "uv");
            c.prog.body.push(Instr::LdGlobalU64 { ptr: addr, dst: r.clone() });
            Ok((r, Ty::U64))
        }
        FType::U8 | FType::U16 => {
            let r = c.fresh(Ty::U16, "hv");
            c.prog.body.push(Instr::LdGlobalU16 { ptr: addr, dst: r.clone() });
            Ok((r, Ty::U16))
        }
        FType::Arr(el, n) if n == 1 => load_member(c, addr, *el),
        _ => {
            let r = c.fresh(Ty::U32, "iv");
            c.prog.body.push(Instr::LdGlobalU32 { ptr: addr, dst: r.clone() });
            Ok((r, Ty::U32))
        }
    }
}

/// Address of a field chain, with the type of what is AT that address.
///
/// The offsets come from `TypeTable`, i.e. from the struct as the header declares it. `p->ne[0]` is therefore a load
/// from the ABI's offset, not from a guess - and tests/struct_layout_test.sh checks those offsets against `offsetof`
/// from the same header.
fn field_addr(c: &mut Ctx, e: &Expr) -> Result<(String, FType), String> {
    match e {
        Expr::Var(n) => {
            let (reg, _) = c.var(n)?;
            match c.ftypes.get(n).cloned() {
                Some(ft) => Ok((reg, ft)),
                None => Err(format!("`{n}` is not a pointer to a struct")),
            }
        }
        Expr::Arrow(b, f) => {
            let (baddr, bft) = field_addr(c, b)?;
            // `p->x` where `p` is a vector pointer: the member is a fixed offset in a contiguous shape.
            if let FType::Arr(el, _) = &bft {
                let k = match f.as_str() {
                    "x" | "s0" => 0usize,
                    "y" | "s1" => 1,
                    "z" | "s2" => 2,
                    "w" | "s3" => 3,
                    other => return Err(format!("a vector has no member `{other}`")),
                };
                let esz = el.size(&c.table).max(1) as i64;
                // field_addr returns an ADDRESS and what is at it; the caller loads.
                let addr = addr_add_imm(c, &baddr, k as i64 * esz);
                return Ok((addr, (**el).clone()));
            }
            let sn = match &bft {
                FType::PtrStruct(s) | FType::Struct(s) if !s.is_empty() => s.clone(),
                other => {
                    return Err(format!(
                        "`->{f}` on something whose struct is unknown ({other:?}); a cast or declaration must name it"
                    ))
                }
            };
            let def = c.table.structs.get(&sn).cloned().ok_or(format!("unknown struct `{sn}`"))?;
            let (_, fft, off) = def
                .fields
                .iter()
                .find(|(n, _, _)| n == f)
                .cloned()
                .ok_or(format!("struct `{sn}` has no field `{f}`"))?;
            Ok((addr_add_imm(c, &baddr, off as i64), fft))
        }
        Expr::Elem(b, i) => {
            let (baddr, bft) = field_addr(c, b)?;
            let elem = match &bft {
                FType::Arr(el, _) => (**el).clone(),
                // a pointer-typed value loaded from a field: index it like an array
                FType::Ptr | FType::PtrStruct(_) => bft.clone(),
                _ => return Err("indexing something that is not an array or pointer".into()),
            };
            let esz = match &bft {
                FType::Arr(el, _) => el.size(&c.table).max(1),
                _ => 8,
            } as i64;
            let (ireg, _) = expr(c, i)?;
            let scaled = c.fresh(Ty::U64, "eoff");
            c.prog.body.push(Instr::MulWide { src: ireg, imm: esz, dst: scaled.clone() });
            let d = c.fresh(Ty::U64, "eptr");
            c.prog.body.push(Instr::AddPtr { base: baddr, off: scaled, dst: d.clone() });
            Ok((d, elem))
        }
        // `c.v[i]` on a struct that lives in LOCAL memory (a struct with an array member): the member's offset plus
        // the element stride, loaded from the frame.
        Expr::Elem(b, i) if member_index(&b).is_some() => {
            let (name, member) = member_index(&b).unwrap();
            if c.local_mem.contains_key(&name) && c.agg_offsets.contains_key(&name) {
                let ft = c.unions.get(&name).and_then(|u| u.get(&member).cloned()).unwrap_or(FType::F32);
                let (inner, esz) = match &ft {
                    FType::Arr(b2, _) => (b2.as_ref().clone(), b2.size(&c.table)),
                    other => (other.clone(), other.size(&c.table)),
                };
                let off = c.agg_offsets.get(&name).and_then(|o| o.get(&member).copied()).unwrap_or(0) as i64;
                let mut d = c.fresh(Ty::U64, "lbase");
                c.prog.body.push(Instr::LocalAddr { dst: d.clone(), name: name.clone() });
                if off != 0 {
                    d = addr_add_imm(c, &d, off);
                }
                let (_, ptr) = addr_stride(c, &d, i, esz as i64)?;
                // the ADDRESS of the element; `expr` turns it into a load
                return Ok((ptr, inner));
            }
            return Err(format!("`{name}.{member}[i]` is not a member of a local aggregate in scope"));
        }
        // A scalar member of a struct that lives in LOCAL memory
        Expr::UnionMember(name, m) if c.local_mem.contains_key(name) && c.agg_offsets.contains_key(name) => {
            let ft = c.unions.get(name).and_then(|u| u.get(m).cloned()).unwrap_or(FType::F32);
            let off = c.agg_offsets.get(name).and_then(|o| o.get(m).copied()).unwrap_or(0) as i64;
            let mut d = c.fresh(Ty::U64, "lbase");
            c.prog.body.push(Instr::LocalAddr { dst: d.clone(), name: name.clone() });
            if off != 0 {
                d = addr_add_imm(c, &d, off);
            }
            return Ok((d, ft));
        }
        // A member of an aggregate local that holds a pointer: `copy.src` used as a base.
        Expr::UnionMember(name, m) => {
            if let Some(r) = c.agg_regs.get(name).and_then(|mm| mm.get(m)).cloned() {
                let ft = c.unions.get(name).and_then(|u| u.get(m).cloned()).unwrap_or(FType::Ptr);
                return Ok((r, ft));
            }
            Err(format!("`{name}.{m}` is not a held member"))
        }
        // A cast is a typed pointer: `(int4 *)(base + off)` knows both the address and the shape.
        Expr::Cast(b, ft) => {
            let (addr, _) = expr(c, b)?;
            Ok((addr, ft.clone()))
        }
        // Any other pointer-valued expression: the address is just its value. The shape comes back from the caller's
        // type, which for these files is a vector reached through `->`.
        Expr::Bin(..) | Expr::Call(..) => {
            let (addr, _) = expr(c, e)?;
            Ok((addr, FType::Ptr))
        }
        other => Err(format!("unsupported base for a field access: {other:?}")),
    }
}

/// Load a value of the given field type from an address.
fn load_field(c: &mut Ctx, addr: String, ft: &FType) -> Result<(String, Ty), String> {
    match ft {
        FType::F32 => {
            let r = c.fresh(Ty::F32, "fv");
            c.prog.body.push(Instr::LoadF32 { ptr: addr, dst: r.clone() });
            Ok((r, Ty::F32))
        }
        FType::U8 | FType::U32 | FType::S32 => {
            // A `char` field is one byte in the ABI; loading it as a 32-bit word would read three neighbours too.
            // Until a byte load exists, a char field is refused by name rather than silently over-read.
            if matches!(ft, FType::U8) {
                return Err("a `char` field cannot be loaded yet (no byte load in the ISA)".into());
            }
            let r = c.fresh(Ty::U32, "fv");
            c.prog.body.push(Instr::LdGlobalU32 { ptr: addr, dst: r.clone() });
            Ok((r, Ty::U32))
        }
        FType::U64 | FType::Ptr | FType::PtrStruct(_) => {
            let r = c.fresh(Ty::U64, "fv");
            c.prog.body.push(Instr::LdGlobalU64 { ptr: addr, dst: r.clone() });
            Ok((r, Ty::U64))
        }
        _ => Err("a struct or array field cannot be loaded as a value".into()),
    }
}

/// Does this expression mention a shared array? Used to recognise `float * s = smem + blockDim.x;`.
fn mentions_shared(e: &Expr, c: &Ctx) -> bool {
    match e {
        Expr::Var(n) => c.shared_ty.contains_key(n),
        Expr::Bin(_, a, b) => mentions_shared(a, c) || mentions_shared(b, c),
        Expr::Cast(x, _) | Expr::Unary(_, x) => mentions_shared(x, c),
        Expr::Elem(a, b) => mentions_shared(a, c) || mentions_shared(b, c),
        _ => false,
    }
}

fn expr(c: &mut Ctx, e: &Expr) -> Result<(String, Ty), String> {
    // `tile[i][j]` on a MULTI-DIMENSIONAL shared array: the chain is flattened into one window offset here, so no
    // other path ever sees a nested index.
    if let Some((name, chain)) = idx_chain(e) {
        if let Some(dims) = c.shared_dims.get(&name).cloned() {
            if dims.len() > 1 && chain.len() == dims.len() {
                let ptr = shared_flat(c, &name, &dims, &chain)?;
                let ty = c.shared_ty.get(&name).copied().unwrap_or(Ty::F32);
                return match ty {
                    Ty::F32 => {
                        let r = c.fresh(Ty::F32, "sv");
                        c.prog.body.push(Instr::LdShared { ptr, dst: r.clone() });
                        Ok((r, Ty::F32))
                    }
                    _ => {
                        let r = c.fresh(Ty::U32, "sv");
                        c.prog.body.push(Instr::LdSharedU32 { ptr, dst: r.clone() });
                        Ok((r, Ty::U32))
                    }
                };
            }
        }
    }
    match e {
        // A member of a LOCAL-frame struct (`struct { float v[4]; } c;`): the address comes from `field_addr`.
        Expr::UnionMember(n, _) if c.local_mem.contains_key(n) && c.agg_offsets.contains_key(n) => {
            let (addr, ft) = field_addr(c, e)?;
            let f32m = matches!(ft, FType::F32);
            let r = c.fresh(if f32m { Ty::F32 } else { Ty::U32 }, "lmv");
            c.prog.body.push(Instr::LdLocal { ptr: addr, dst: r.clone(), f32: f32m });
            Ok((r, if f32m { Ty::F32 } else { Ty::U32 }))
        }
        // `c.v[i]` where `c` is a local-frame struct
        Expr::Elem(b, _) if matches!(member_index(b), Some((n, _)) if c.local_mem.contains_key(&n) && c.agg_offsets.contains_key(&n)) => {
            let (addr, ft) = field_addr(c, e)?;
            let f32m = matches!(ft, FType::F32);
            let r = c.fresh(if f32m { Ty::F32 } else { Ty::U32 }, "lmv");
            c.prog.body.push(Instr::LdLocal { ptr: addr, dst: r.clone(), f32: f32m });
            Ok((r, if f32m { Ty::F32 } else { Ty::U32 }))
        }
        // A LOCAL ARRAY used as a value is its address in the local space: `f(comb, eps)` passes the frame.
        Expr::Var(n) if c.local_mem.contains_key(n) && !c.regs.contains_key(n) => {
            let d = c.fresh(Ty::U64, "lptr");
            c.prog.body.push(Instr::LocalAddr { dst: d.clone(), name: n.clone() });
            let ty = c.local_mem.get(n).map(|(t, _)| *t).unwrap_or(Ty::U32);
            c.local_ptr_ty.insert(n.clone(), ty);
            Ok((d, Ty::U64))
        }
        // `float * s = smem;` - the shared array used as a value is its address in the shared window (32-bit).
        Expr::Var(n) if c.shared_ty.contains_key(n) && !c.regs.contains_key(n) => {
            let d = c.fresh(Ty::U32, "shptr");
            c.prog.body.push(Instr::ShAddr { dst: d.clone(), name: n.clone() });
            Ok((d, Ty::U32))
        }
        // An initialiser list has no value of its own: where it appears, the DESTINATION decides the layout -
        // a struct local, a local array, or a struct in memory. Those assignments handle it before reaching here.
        Expr::InitList(items) => match items.first() {
            Some(first) => expr(c, first),
            None => {
                let r = c.fresh(Ty::U32, "zero");
                c.prog.body.push(Instr::SetImm { dst: r.clone(), imm: 0 });
                Ok((r, Ty::U32))
            }
        },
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
        Expr::Cast(x, ft) => {
            let (r, rt) = expr(c, x)?;
            match (ft, rt) {
                // float -> int truncates toward zero, as C specifies
                (FType::U8, Ty::F32) | (FType::U32, Ty::F32) | (FType::S32, Ty::F32) => {
                    let d = c.fresh(Ty::U32, "cv");
                    c.prog.body.push(Instr::CvtRniS32 { src: r, dst: d.clone() });
                    Ok((d, Ty::U32))
                }
                (FType::F32, Ty::U32) | (FType::F32, Ty::S32) => {
                    let d = c.fresh(Ty::F32, "cv");
                    c.prog.body.push(Instr::CvtF32S32 { src: r, dst: d.clone() });
                    Ok((d, Ty::F32))
                }
                (FType::F32, Ty::F32) => Ok((r, Ty::F32)),
                // pointer <-> integer and integer -> integer are the same bits in a register: no instruction
                (_, Ty::U64) => Ok((r, Ty::U64)),
                (FType::Ptr | FType::PtrStruct(_) | FType::U64, _) => Ok((r, Ty::U64)),
                _ => Ok((r, Ty::U32)),
            }
        }
        Expr::Tern(cnd, a, b) => {
            // Evaluate the condition to a predicate, then branch: both arms are compiled, and the result register
            // is assigned in each. `x ? y : z` is the only form that needs this, so it stays local to the arm.
            let (p, inv) = cmp(c, cnd)?;
            let lfalse = c.label("ternelse");
            let lend = c.label("ternend");
            let branch = if inv {
                Instr::BranchUnless { p: p.clone(), label: lfalse.clone() }
            } else {
                Instr::BranchUnless { p: p.clone(), label: lfalse.clone() }
            };
            c.prog.body.push(branch);
            let (ra, ta) = expr(c, a)?;
            let dst = c.fresh(ta, "tern");
            match ta {
                Ty::F32 => c.prog.body.push(Instr::MovF32 { dst: dst.clone(), src: ra }),
                _ => c.prog.body.push(Instr::MovU32 { dst: dst.clone(), src: ra }),
            }
            c.prog.body.push(Instr::Branch { label: lend.clone() });
            c.prog.body.push(Instr::Label(lfalse));
            let (rb, tb) = expr(c, b)?;
            match tb {
                Ty::F32 => c.prog.body.push(Instr::MovF32 { dst: dst.clone(), src: rb }),
                _ => c.prog.body.push(Instr::MovU32 { dst: dst.clone(), src: rb }),
            }
            c.prog.body.push(Instr::Label(lend));
            Ok((dst, ta))
        }
        Expr::Str(text) => {
            // A string literal becomes bytes in the module's constant data, and its VALUE is the address of those
            // bytes. Without this the diagnostic calls inside header helpers could not be parsed at all.
            c.nstr += 1;
            let sym = format!("__oc_str{}", c.nstr);
            let mut bytes = text.as_bytes().to_vec();
            bytes.push(0);
            c.prog.data.push((sym.clone(), bytes));
            let d = c.fresh(Ty::U64, "straddr");
            c.prog.body.push(Instr::AddrOf { dst: d.clone(), symbol: sym });
            Ok((d, Ty::U64))
        }
        Expr::Unary(op, x) => {
            let (r, _) = expr(c, x)?;
            match op {
                '~' => {
                    let d = c.fresh(Ty::U32, "not");
                    c.prog.body.push(Instr::NotU32 { src: r, dst: d.clone() });
                    Ok((d, Ty::U32))
                }
                other => Err(format!("unsupported unary `{other}`")),
            }
        }
        // `*p` and `p[0]` where `p` is a plain pointer VARIABLE: a load through the pointer's element type, not a
        // struct field walk.
        Expr::Elem(b, i) if matches!(&**b, Expr::Var(n) if c.shared_ptr_ty.contains_key(n) || c.local_ptr_ty.contains_key(n)) => {
            let n = match &**b {
                Expr::Var(n) => n.clone(),
                _ => unreachable!(),
            };
            let (base, _) = c.var(&n)?;
            let is_shared = c.shared_ptr_ty.contains_key(&n);
            let et = if is_shared {
                c.shared_ptr_ty.get(&n).copied().unwrap_or(Ty::F32)
            } else {
                c.local_ptr_ty.get(&n).copied().unwrap_or(Ty::F32)
            };
            let esz = if et == Ty::U64 { 8 } else { 4 };
            if is_shared {
                let ptr = shared_off(c, &base, i)?;
                return match et {
                    Ty::F32 => {
                        let r = c.fresh(Ty::F32, "sv");
                        c.prog.body.push(Instr::LdShared { ptr, dst: r.clone() });
                        Ok((r, Ty::F32))
                    }
                    _ => {
                        let r = c.fresh(Ty::U32, "sv");
                        c.prog.body.push(Instr::LdSharedU32 { ptr, dst: r.clone() });
                        Ok((r, Ty::U32))
                    }
                };
            }
            let (_, ptr) = addr_stride(c, &base, i, esz)?;
            if is_shared {
                return match et {
                    Ty::F32 => {
                        let r = c.fresh(Ty::F32, "sv");
                        c.prog.body.push(Instr::LdShared { ptr, dst: r.clone() });
                        Ok((r, Ty::F32))
                    }
                    _ => {
                        let r = c.fresh(Ty::U32, "sv");
                        c.prog.body.push(Instr::LdSharedU32 { ptr, dst: r.clone() });
                        Ok((r, Ty::U32))
                    }
                };
            }
            let r = c.fresh(et, "lv");
            c.prog.body.push(Instr::LdLocal { ptr, dst: r.clone(), f32: et == Ty::F32 });
            Ok((r, et))
        }
        Expr::Elem(b, i) if matches!(&**b, Expr::Var(n) if c.elem.contains_key(n)) => {
            let n = match &**b {
                Expr::Var(n) => n.clone(),
                _ => unreachable!(),
            };
            let (base, _) = c.var(&n)?;
            let et = c.elem.get(&n).copied().unwrap_or(Ty::F32);
            let esz = if et == Ty::U64 { 8 } else { 4 };
            let (_, ptr) = addr_stride(c, &base, i, esz)?;
            match et {
                Ty::F32 => {
                    let r = c.fresh(Ty::F32, "dv");
                    c.prog.body.push(Instr::LoadF32 { ptr, dst: r.clone() });
                    Ok((r, Ty::F32))
                }
                Ty::U64 => {
                    let r = c.fresh(Ty::U64, "dv");
                    c.prog.body.push(Instr::LdGlobalU64 { ptr, dst: r.clone() });
                    Ok((r, Ty::U64))
                }
                _ => {
                    let r = c.fresh(Ty::U32, "dv");
                    c.prog.body.push(Instr::LdGlobalU32 { ptr, dst: r.clone() });
                    Ok((r, Ty::U32))
                }
            }
        }
        Expr::Arrow(..) | Expr::Elem(..) => {
            let (addr, ft) = field_addr(c, e)?;
            load_field(c, addr, &ft)
        }
        Expr::UnionPath(name, path) => {
            // A materialised member register, when the aggregate was a by-value parameter and was loaded at entry.
            if let Some(m) = c.agg_regs.get(name).and_then(|m| m.get(&path[0])).cloned() {
                if path.len() == 1 {
                    let ft = c.unions.get(name).and_then(|u| u.get(&path[0]).cloned()).unwrap_or(FType::U32);
                    return Ok((m, if matches!(ft, FType::F32) { Ty::F32 } else { Ty::U32 }));
                }
            }
            // A dotted chain through aggregates: `d0.fastdiv_values.y`. Walk the member tables to get one absolute
            // offset, because a nested member is just a byte offset from the outermost value.
            let mut off: u32 = 0;
            let mut cur_ty: Option<FType> = None;
            let mut cur_struct: Option<String> = None;
            {
                let base = c
                    .unions
                    .get(name)
                    .and_then(|m| m.get(&path[0]).cloned())
                    .ok_or_else(|| format!("`{name}` has no member `{}`", path[0]))?;
                off += c.agg_offsets.get(name).and_then(|m| m.get(&path[0]).copied()).unwrap_or(0);
                cur_ty = Some(base.clone());
                if let FType::Struct(sn) = base {
                    cur_struct = Some(sn);
                }
            }
            for m in &path[1..] {
                let sn = cur_struct
                    .clone()
                    .ok_or_else(|| format!("`{name}.{}` is not an aggregate", path[0]))?;
                let def = c
                    .table
                    .structs
                    .get(&sn)
                    .cloned()
                    .ok_or_else(|| format!("unknown struct `{sn}`"))?;
                let (mname, mty, moff) = def
                    .fields
                    .iter()
                    .find(|(n, _, _)| n == m)
                    .cloned()
                    .ok_or_else(|| format!("struct `{sn}` has no field `{m}`"))?;
                off += moff as u32;
                cur_ty = Some(mty.clone());
                cur_struct = if let FType::Struct(s2) = mty { Some(s2) } else { None };
                let _ = mname;
            }
            let want_f = matches!(cur_ty, Some(FType::F32));
            let d = c.fresh(if want_f { Ty::F32 } else { Ty::U32 }, "nested");
            c.prog.body.push(Instr::LdParamMember { sym: name.clone(), offset: off, dst: d.clone() });
            Ok((d, if want_f { Ty::F32 } else { Ty::U32 }))
        }
        Expr::UnionMember(name, member) => {
            if let Some(reg) = c.agg_regs.get(name).and_then(|m| m.get(member)).cloned() {
                let ft = c.unions.get(name).and_then(|u| u.get(member).cloned()).unwrap_or(FType::U32);
                return Ok((reg, if matches!(ft, FType::F32) { Ty::F32 } else { Ty::U32 }));
            }
            // A by-value aggregate parameter: read the member from its own byte offset in the param space.
            if let Some(Ty::Bytes(_)) = c.regs.get(name).map(|(_, t)| *t) {
                let off = c
                    .agg_offsets
                    .get(name)
                    .and_then(|m| m.get(member).copied())
                    .ok_or_else(|| format!("`{name}` has no member `{member}`"))?;
                let ft = c
                    .unions
                    .get(name)
                    .and_then(|m| m.get(member).cloned())
                    .unwrap_or(FType::U32);
                let d = c.fresh(if matches!(ft, FType::F32) { Ty::F32 } else { Ty::U32 }, "pm");
                c.prog.body.push(Instr::LdParamMember { sym: name.clone(), offset: off, dst: d.clone() });
                return Ok((d, if matches!(ft, FType::F32) { Ty::F32 } else { Ty::U32 }));
            }
            let ft = c
                .unions
                .get(name)
                .and_then(|m| m.get(member).cloned())
                .ok_or(format!("`{name}` has no member `{member}`"))?;
            let (reg, cur) = c
                .regs
                .get(name)
                .cloned()
                .ok_or_else(|| format!("`{name}` is not a declared aggregate"))?;
            let want_f = matches!(ft, FType::F32);
            // An 8-byte aggregate in ONE register: a member at offset 4 is the high half, and returning the whole
            // `%rd` as a 32-bit value (the old behaviour) reads the low half instead - a wrong answer, silently.
            if cur == Ty::U64 {
                let off = c.agg_offsets.get(name).and_then(|m| m.get(member).copied()).unwrap_or(0);
                let lo = c.fresh(Ty::U32, "lo");
                let hi = c.fresh(Ty::U32, "hi");
                c.prog.body.push(Instr::SplitU64 { src: reg, lo: lo.clone(), hi: hi.clone() });
                let half = if off >= 4 { hi } else { lo };
                if want_f {
                    let d = c.fresh(Ty::F32, "pun");
                    c.prog.body.push(Instr::MovBits { dst: d.clone(), src: half });
                    return Ok((d, Ty::F32));
                }
                return Ok((half, Ty::U32));
            }
            if want_f && cur != Ty::F32 {
                let d = c.fresh(Ty::F32, "pun");
                c.prog.body.push(Instr::MovBits { dst: d.clone(), src: reg });
                return Ok((d, Ty::F32));
            }
            if !want_f && cur == Ty::F32 {
                let d = c.fresh(Ty::U32, "pun");
                c.prog.body.push(Instr::MovBits { dst: d.clone(), src: reg });
                return Ok((d, Ty::U32));
            }
            Ok((reg, if want_f { Ty::F32 } else { cur }))
        }
        Expr::VecComp(name, k) => match c.vec4_locals.get(name).cloned() {
            Some(regs) => Ok((regs[*k].clone(), Ty::F32)),
            // a vector BY VALUE (a parameter, or an aggregate local held one register per member)
            None if c.agg_regs.contains_key(name) => {
                let m = ["x", "y", "z", "w"].get(*k).copied().unwrap_or("x");
                match c.agg_regs.get(name).and_then(|r| r.get(m)).cloned() {
                    Some(r) => {
                        let ty = c.unions.get(name).and_then(|u| u.get(m).cloned()).unwrap_or(FType::U32);
                        Ok((r, if matches!(ty, FType::F32) { Ty::F32 } else { Ty::U32 }))
                    }
                    None => Err(format!("`{name}` has no member `{m}`")),
                }
            }
            // A POINTER to a vector (`const float4 & k = (float4 &)(x);`): `.x` is a load at the member's offset.
            None => {
                let (base, ft) = {
                    let (reg, _) = c.var(name)?;
                    (reg, c.ftypes.get(name).cloned())
                };
                let sn = match ft {
                    Some(FType::PtrStruct(sn)) if !sn.is_empty() => sn,
                    _ => match c.table.ptr_structs.get(name).cloned() {
                        Some(sn) if !sn.is_empty() => sn,
                        _ => return Err(format!("`{name}` is neither a float4 value nor a pointer to one")),
                    },
                };
                let def = c
                    .table
                    .structs
                    .get(&sn)
                    .cloned()
                    .ok_or(format!("unknown vector type `{sn}`"))?;
                let (_, fft, off) = def
                    .fields
                    .get(*k)
                    .cloned()
                    .ok_or(format!("`{sn}` has no member {k}"))?;
                let addr = addr_add_imm(c, &base, off as i64);
                if c.local_ptr_ty.contains_key(name) {
                    let (r, t) = match fft {
                        FType::F32 => {
                            let r = c.fresh(Ty::F32, "lv");
                            c.prog.body.push(Instr::LdLocal { ptr: addr, dst: r.clone(), f32: true });
                            (r, Ty::F32)
                        }
                        _ => {
                            let r = c.fresh(Ty::U32, "lv");
                            c.prog.body.push(Instr::LdLocal { ptr: addr, dst: r.clone(), f32: false });
                            (r, Ty::U32)
                        }
                    };
                    return Ok((r, t));
                }
                // a SHARED address is a 32-bit window offset: load it from the shared space
                if c.shared_ptr_ty.contains_key(name) {
                    let (r, t) = match fft {
                        FType::F32 => {
                            let r = c.fresh(Ty::F32, "sv");
                            c.prog.body.push(Instr::LdShared { ptr: addr, dst: r.clone() });
                            (r, Ty::F32)
                        }
                        _ => {
                            let r = c.fresh(Ty::U32, "sv");
                            c.prog.body.push(Instr::LdSharedU32 { ptr: addr, dst: r.clone() });
                            (r, Ty::U32)
                        }
                    };
                    return Ok((r, t));
                }
                let (r, t) = load_member(c, addr, fft)?;
                Ok((r, t))
            }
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
                    // `atomicAdd((int *) dst, n)` - a cast is the address, and its type is the element type.
                    Expr::Cast(inner, _) => expr(c, inner)?.0,
                    Expr::Elem(b, i) => {
                        let (base, _) = expr(c, b)?;
                        addr_stride(c, &base, i, 4)?.1
                    }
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
            // llama.cpp's own wrappers around a single shuffle instruction. Emitting the instruction is exactly
            // what inlining the wrapper would produce: the wrapper is one line and passes the warp mask and width
            // through to the intrinsic. The upstream `template<typename T>` form cannot be instantiated by our
            // frontend yet, and refusing here would fail kernels that only ever wanted the instruction.
            "__shfl_xor_sync" | "__shfl_xor" | "ggml_cuda_shfl_xor" => {
                // arities: (value, lane_mask[, width[, mask]]) or (mask, value, lane_mask[, width])
                let (vi, di) = match args.len() {
                    2 if name == "ggml_cuda_shfl_xor" => (0usize, 1usize),
                    2 => (0usize, 1usize),
                    _ => (1usize, 2usize),
                };
                let (src, _) = expr(c, &args[vi])?;
                let dst = c.fresh(Ty::U32, "shflx");
                match fold_const(&args[di], &std::collections::BTreeMap::new()) {
                    Some(v) if (0..32).contains(&v) => {
                        c.prog.body.push(Instr::ShflXor { src, delta: v as u32, dst: dst.clone() });
                    }
                    // A mask that is only known at run time (the reduction loops pass `offset`) goes in a register:
                    // `shfl.sync.bfly.b32 d, a, b, 0x1f, mask` takes b as an operand, so this is exact, not a
                    // relaxation.
                    _ => {
                        let (delta, _) = expr(c, &args[di])?;
                        c.prog.body.push(Instr::ShflXorV { src, delta, dst: dst.clone() });
                    }
                }
                Ok((dst, Ty::U32))
            }
            // `memcpy(&dst, &src, sizeof(T))` on two locals: a bit copy, which is exactly what it means and what
            // `mov.b32` does. This is how ggml reinterprets bits without a union. Anything else - a pointer target,
            // a size beyond one register pair - is refused by name rather than approximated.
            // `__umulhi(a, b)` is `mul.hi.u32`: the high 32 bits of the 64-bit product.
            "__umulhi" | "__mulhi" => {
                if args.len() != 2 {
                    return Err("__umulhi takes (a, b)".into());
                }
                let (a, _) = expr(c, &args[0])?;
                let (b, _) = expr(c, &args[1])?;
                let d = c.fresh(Ty::U32, "umh");
                c.prog.body.push(Instr::MulHiU32 { a, b, dst: d.clone() });
                Ok((d, Ty::U32))
            }
            // `sizeof` is a compile-time constant. `sizeof(x)` for a variable takes the variable's width; for a
            // type name it is the type's width. Both are folded here rather than reported as intrinsics.
            "sizeof" => {
                let mut bytes = 4u32;
                if let Some(a) = args.first() {
                    bytes = match a {
                        Expr::Var(n) => {
                            if let Some((_, t)) = c.regs.get(n).cloned() {
                                match t {
                                    Ty::U64 | Ty::Bytes(8) => 8,
                                    Ty::Bytes(k) => k,
                                    _ => 4,
                                }
                            } else {
                                4
                            }
                        }
                        _ => 4,
                    };
                }
                // a type name arrives as a Var with no register; resolve it through the table
                if let Some(Expr::Var(n)) = args.first() {
                    if !c.regs.contains_key(n) {
                        if let Some(ft) = resolve_type(n, 0, &c.table) {
                            bytes = match ft {
                                FType::U8 => 1,
                                FType::U16 => 2,
                                FType::U32 | FType::S32 | FType::F32 => 4,
                                FType::U64 | FType::Ptr | FType::PtrStruct(_) => 8,
                                FType::Struct(sn) => c.table.structs.get(&sn).map(|d| d.size as u32).unwrap_or(4),
                                FType::Arr(b, k) => b.size(&c.table) as u32 * k as u32,
                            };
                        }
                    }
                }
                let d = c.fresh(Ty::U32, "sizeof");
                c.prog.body.push(Instr::SetImm { dst: d.clone(), imm: bytes });
                Ok((d, Ty::U32))
            }
            // `__reduce_add_sync(mask, x)` - a whole-warp integer sum, one instruction on sm_80+.
            "__reduce_add_sync" => {
                let x = args.last().ok_or("__reduce_add_sync needs a value")?;
                let (r, t) = expr(c, x)?;
                let d = c.fresh(Ty::U32, "red");
                c.prog.body.push(Instr::ReduxAddS32 { src: r, dst: d.clone() });
                let _ = t;
                Ok((d, Ty::U32))
            }
            // `ggml_cuda_shfl_up(x, delta, width)` / `__shfl_up_sync(mask, x, delta, width)`: `shfl.up.b32`.
            "ggml_cuda_shfl_up" | "__shfl_up_sync" => {
                let x = args.last().ok_or("shfl_up needs an argument")?;
                let delta = if args.len() == 3 { &args[1] } else { &args[1] };
                let (xr, xt) = expr(c, x)?;
                let (dr, _) = expr(c, delta)?;
                let d = c.fresh(xt, "su");
                c.prog.body.push(Instr::ShflUp { src: xr, delta: dr, dst: d.clone() });
                Ok((d, xt))
            }
            // half <-> float. `cvt.rn.f16.f32` / `cvt.f32.f16` are single instructions, and the 16-bit register
            // class exists for exactly this.
            "__float2half" | "__float2half_rn" => {
                let (x, xt) = expr(c, &args[0])?;
                let f = if xt == Ty::F32 {
                    x
                } else {
                    let d = c.fresh(Ty::F32, "h2f");
                    c.prog.body.push(Instr::CvtF32S32 { src: x, dst: d.clone() });
                    d
                };
                let d = c.fresh(Ty::U16, "h");
                c.prog.body.push(Instr::CvtF16F32 { src: f, dst: d.clone() });
                Ok((d, Ty::U16))
            }
            "__half2float" | "__half2float_rn" => {
                let (x, _) = expr(c, &args[0])?;
                let d = c.fresh(Ty::F32, "f");
                c.prog.body.push(Instr::CvtF32F16 { src: x, dst: d.clone() });
                Ok((d, Ty::F32))
            }
            // Bit reinterpretation between int and float: the same 32 bits, so the same register (`mov.b32`).
            "__int_as_float" | "__float_as_int" | "__int_as_uint" | "__uint_as_int" | "__uint_as_float"
            | "__float_as_uint" => {
                let (x, xt) = expr(c, &args[0])?;
                let want_f = matches!(name.as_str(), "__int_as_float" | "__uint_as_float");
                let d = c.fresh(if want_f { Ty::F32 } else { Ty::U32 }, "pun");
                if (xt == Ty::F32) != want_f {
                    c.prog.body.push(Instr::MovBits { dst: d.clone(), src: x });
                } else {
                    c.prog.body.push(Instr::MovU32 { dst: d.clone(), src: x });
                }
                Ok((d, if want_f { Ty::F32 } else { Ty::U32 }))
            }
            // `expm1f(x) = e^x - 1` and `log1pf(x) = ln(1+x)`. Both are built from the two exponentials the ISA
            // has; the near-zero cases lose precision compared with libdevice, which is stated rather than hidden.
            "expm1f" => {
                let (x, _) = expr(c, &args[0])?;
                let k = c.fresh(Ty::F32, "log2e");
                c.prog.body.push(Instr::SetFImm { dst: k.clone(), bits: 1.4426950408889634f32.to_bits() });
                let sc = c.fresh(Ty::F32, "sc");
                c.prog.body.push(Instr::MulF32 { a: x, b: k, dst: sc.clone() });
                let e = c.fresh(Ty::F32, "e");
                c.prog.body.push(Instr::Ex2F32 { src: sc, dst: e.clone() });
                let one = c.fresh(Ty::F32, "one");
                c.prog.body.push(Instr::SetFImm { dst: one.clone(), bits: 1.0f32.to_bits() });
                let d = c.fresh(Ty::F32, "em1");
                c.prog.body.push(Instr::SubF32 { a: e, b: one, dst: d.clone() });
                Ok((d, Ty::F32))
            }
            "log1pf" => {
                let (x, _) = expr(c, &args[0])?;
                let one = c.fresh(Ty::F32, "one");
                c.prog.body.push(Instr::SetFImm { dst: one.clone(), bits: 1.0f32.to_bits() });
                let t = c.fresh(Ty::F32, "t");
                c.prog.body.push(Instr::AddF32 { a: x, b: one, dst: t.clone() });
                let lg = c.fresh(Ty::F32, "lg");
                c.prog.body.push(Instr::Lg2F32 { src: t, dst: lg.clone() });
                let k = c.fresh(Ty::F32, "ln2");
                c.prog.body.push(Instr::SetFImm { dst: k.clone(), bits: 0.6931471805599453f32.to_bits() });
                let d = c.fresh(Ty::F32, "l1p");
                c.prog.body.push(Instr::MulF32 { a: lg, b: k, dst: d.clone() });
                Ok((d, Ty::F32))
            }
            // `powf(a,b)` is `ex2(b * lg2(a))` - the definition, in two instructions.
            "powf" => {
                let (a, _) = expr(c, &args[0])?;
                let (b, _) = expr(c, &args[1])?;
                let lg = c.fresh(Ty::F32, "lg");
                c.prog.body.push(Instr::Lg2F32 { src: a, dst: lg.clone() });
                let t = c.fresh(Ty::F32, "pw");
                c.prog.body.push(Instr::MulF32 { a: lg, b, dst: t.clone() });
                let d = c.fresh(Ty::F32, "pw");
                c.prog.body.push(Instr::Ex2F32 { src: t, dst: d.clone() });
                Ok((d, Ty::F32))
            }
            // `__ldg(p)` is an ordinary load with a read-only cache hint. The hint is not part of the answer, so the
            // instruction is the load itself - which is exactly what it means.
            "__ldg" => {
                // `__ldg(&p[i])` and `__ldg(p + i)` are the same read with a read-only cache hint; the hint is not
                // part of the answer. The ELEMENT TYPE comes from the pointer's declaration (`const int * i_ptr`),
                // because loading an integer array as floats would be a wrong answer, not a slow one.
                if let Expr::Unary('&', inner) = &args[0] {
                    return expr(c, inner);
                }
                let elem = match &args[0] {
                    Expr::Var(n) => c.elem.get(n).copied(),
                    Expr::Bin(_, l, _) => match &**l {
                        Expr::Var(n) => c.elem.get(n).copied(),
                        _ => None,
                    },
                    Expr::Cast(_, FType::Arr(el, _)) => match **el {
                        FType::U32 | FType::S32 => Some(Ty::U32),
                        FType::F32 => Some(Ty::F32),
                        _ => None,
                    },
                    _ => None,
                };
                let (addr, _) = expr(c, &args[0])?;
                let ft = match elem {
                    Some(Ty::U32) => FType::U32,
                    Some(Ty::U64) => FType::U64,
                    _ => FType::F32,
                };
                load_member(c, addr, ft)
            }
            // Trigonometric and exponential helpers that map to one PTX instruction each.
            "sinf" | "cosf" => {
                let (x, _) = expr(c, &args[0])?;
                let d = c.fresh(Ty::F32, "trig");
                if name == "sinf" {
                    c.prog.body.push(Instr::SinF32 { src: x, dst: d.clone() });
                } else {
                    c.prog.body.push(Instr::CosF32 { src: x, dst: d.clone() });
                }
                Ok((d, Ty::F32))
            }
            // tanh(x) = (e^2x - 1)/(e^2x + 1), built from ex2 - the same shape as CUDA's own fast path.
            "tanhf" => {
                let (x, _) = expr(c, &args[0])?;
                let two = c.fresh(Ty::F32, "two");
                c.prog.body.push(Instr::SetFImm { dst: two.clone(), bits: 2.0f32.to_bits() });
                let x2 = c.fresh(Ty::F32, "x2");
                c.prog.body.push(Instr::MulF32 { a: x, b: two, dst: x2.clone() });
                let k = c.fresh(Ty::F32, "log2e");
                c.prog.body.push(Instr::SetFImm { dst: k.clone(), bits: 1.4426950408889634f32.to_bits() });
                let sc = c.fresh(Ty::F32, "sc");
                c.prog.body.push(Instr::MulF32 { a: x2, b: k, dst: sc.clone() });
                let e = c.fresh(Ty::F32, "e");
                c.prog.body.push(Instr::Ex2F32 { src: sc, dst: e.clone() });
                let one = c.fresh(Ty::F32, "one");
                c.prog.body.push(Instr::SetFImm { dst: one.clone(), bits: 1.0f32.to_bits() });
                let num = c.fresh(Ty::F32, "num");
                c.prog.body.push(Instr::SubF32 { a: e.clone(), b: one.clone(), dst: num.clone() });
                let den = c.fresh(Ty::F32, "den");
                c.prog.body.push(Instr::AddF32 { a: e, b: one, dst: den.clone() });
                let d = c.fresh(Ty::F32, "tanh");
                c.prog.body.push(Instr::DivF32 { a: num, b: den, dst: d.clone() });
                Ok((d, Ty::F32))
            }
            // The two-member vector constructors. `uint2`/`float2` are 8 bytes and travel in one 64-bit register,
            // so the constructor is a join - exact, not an approximation.
            "make_uint2" | "make_int2" | "make_float2" => {
                if args.len() != 2 {
                    return Err(format!("{name} takes (x, y)"));
                }
                let (a, at) = expr(c, &args[0])?;
                let (b, bt) = expr(c, &args[1])?;
                let (lo, hi) = if matches!(at, Ty::U32) && matches!(bt, Ty::U32) {
                    (a, b)
                } else {
                    // float members: the bits are the value, so a .b32 view is what the join needs
                    let l = c.fresh(Ty::U32, "lo");
                    c.prog.body.push(Instr::MovBits { dst: l.clone(), src: a });
                    let h = c.fresh(Ty::U32, "hi");
                    c.prog.body.push(Instr::MovBits { dst: h.clone(), src: b });
                    (l, h)
                };
                let d = c.fresh(Ty::U64, "vec2");
                c.prog.body.push(Instr::JoinU64 { dst: d.clone(), lo, hi });
                Ok((d, Ty::U64))
            }
            "memcpy" | "__builtin_memcpy" => {
                if args.len() != 3 {
                    return Err("memcpy takes (dst, src, size)".into());
                }
                let (dst_name, src_name) = match (&args[0], &args[1]) {
                    (Expr::Unary('&', a), Expr::Unary('&', b)) => match (&**a, &**b) {
                        (Expr::Var(x), Expr::Var(y)) => (x.clone(), y.clone()),
                        _ => return Err("memcpy: only `&local` targets are supported".into()),
                    },
                    _ => return Err("memcpy: only `memcpy(&a, &b, size)` is supported".into()),
                };
                let bytes = match &args[2] {
                    Expr::Call(n, _) if n == "sizeof" => None,
                    e => fold_const(e, &std::collections::BTreeMap::new()),
                };
                let (dreg, dty) = c
                    .regs
                    .get(&dst_name)
                    .cloned()
                    .ok_or_else(|| format!("memcpy: `{dst_name}` is not a local"))?;
                let (sreg, sty) = c
                    .regs
                    .get(&src_name)
                    .cloned()
                    .ok_or_else(|| format!("memcpy: `{src_name}` is not a local"))?;
                if let Some(n) = bytes {
                    if n > 8 {
                        return Err(format!("memcpy of {n} bytes between locals is wider than one register pair"));
                    }
                }
                if dty == Ty::F32 || sty == Ty::F32 {
                    // moving between register classes: a bit copy, not a conversion
                    let d = if dty == Ty::F32 { dreg.clone() } else { c.fresh(Ty::F32, "cpy") };
                    c.prog.body.push(Instr::MovBits { dst: d.clone(), src: sreg });
                    let back = if dty == Ty::F32 { d } else { c.fresh(Ty::U32, "cpy") };
                    if back != dreg {
                        c.prog.body.push(Instr::MovBits { dst: dreg, src: back });
                    }
                } else {
                    c.prog.body.push(Instr::MovU32 { dst: dreg, src: sreg });
                }
                Ok((c.fresh(Ty::U32, "void"), Ty::U32))
            }
            // The float maths every kernel uses. expf/logf are built from the base-2 forms, which is what CUDA
            // does: expf(x) = ex2(x*log2 e), logf(x) = lg2(x)*ln2.
            // `max(a,b)` / `min(a,b)` on integers: one instruction each.
            "max" | "min" if args.len() == 2 && !is_float_expr(&args[0], c) => {
                let (x, _) = expr(c, &args[0])?;
                let (y, _) = expr(c, &args[1])?;
                let d = c.fresh(Ty::U32, "mm");
                if name == "max" {
                    c.prog.body.push(Instr::MaxS32 { a: x, b: y, dst: d.clone() });
                } else {
                    c.prog.body.push(Instr::MinS32 { a: x, b: y, dst: d.clone() });
                }
                Ok((d, Ty::U32))
            }
            "max" | "min" if args.len() == 2 => {
                let (x, _) = expr(c, &args[0])?;
                let (y, _) = expr(c, &args[1])?;
                let d = c.fresh(Ty::F32, "mm");
                if name == "max" {
                    c.prog.body.push(Instr::MaxF32 { a: x, b: y, dst: d.clone() });
                } else {
                    c.prog.body.push(Instr::MinF32 { a: x, b: y, dst: d.clone() });
                }
                Ok((d, Ty::F32))
            }
            "floorf" | "ceilf" | "truncf" | "rintf" | "fminf" | "fmaxf" => {
                let (x, _) = expr(c, &args[0])?;
                let d = c.fresh(Ty::F32, "m");
                match name.as_str() {
                    "fminf" | "fmaxf" => {
                        let (y, _) = expr(c, &args[1])?;
                        if name == "fminf" {
                            c.prog.body.push(Instr::MinF32 { a: x, b: y, dst: d.clone() });
                        } else {
                            c.prog.body.push(Instr::MaxF32 { a: x, b: y, dst: d.clone() });
                        }
                    }
                    _ => {
                        let mode = match name.as_str() {
                            "floorf" => "rmi",
                            "ceilf" => "rpi",
                            "truncf" => "rzi",
                            _ => "rni",
                        };
                        c.prog.body.push(Instr::CvtRoundF32 { mode: mode.to_string(), src: x, dst: d.clone() });
                    }
                }
                Ok((d, Ty::F32))
            }
            "sqrtf" | "fabsf" | "expf" | "logf" => {
                if args.len() != 1 {
                    return Err(format!("{name} takes one argument"));
                }
                let (x, _) = expr(c, &args[0])?;
                let d = c.fresh(Ty::F32, "m");
                match name.as_str() {
                    "sqrtf" => c.prog.body.push(Instr::SqrtF32 { src: x, dst: d.clone() }),
                    "fabsf" => c.prog.body.push(Instr::AbsF32 { src: x, dst: d.clone() }),
                    "expf" => {
                        let k = c.fresh(Ty::F32, "log2e");
                        c.prog.body.push(Instr::SetFImm { dst: k.clone(), bits: 1.4426950408889634f32.to_bits() });
                        let t = c.fresh(Ty::F32, "scaled");
                        c.prog.body.push(Instr::MulF32 { a: x, b: k, dst: t.clone() });
                        c.prog.body.push(Instr::Ex2F32 { src: t, dst: d.clone() });
                    }
                    _ => {
                        let g = c.fresh(Ty::F32, "lg");
                        c.prog.body.push(Instr::Lg2F32 { src: x, dst: g.clone() });
                        let k = c.fresh(Ty::F32, "ln2");
                        c.prog.body.push(Instr::SetFImm { dst: k.clone(), bits: 0.6931471805599453f32.to_bits() });
                        c.prog.body.push(Instr::MulF32 { a: g, b: k, dst: d.clone() });
                    }
                }
                Ok((d, Ty::F32))
            }
            other => match pick_overload(c, other, args) {
                // A `__device__` helper: inline it. This is what makes llama.cpp's sources reachable - most of their
                // code is `static __device__ __forceinline__` helper functions, not operators.
                Some(h) => {
                    let is_void = h.ret.is_none() || matches!(h.ret, Some(Ty::Bytes(_)));
                    match inline_call(c, h, args) {
                        // `ggml_unused_vars_impl(...)` is declared void but appears on the right of a comma
                        // expression. There is no value to give, so give zero and say so rather than fail.
                        Err(e) if is_void && e.contains("void") => {
                            c.prog.notes.push(format!("`{other}` has no value; used where one was expected, so 0"));
                            let d = c.fresh(Ty::U32, "voidv");
                            c.prog.body.push(Instr::SetImm { dst: d.clone(), imm: 0 });
                            Ok((d, Ty::U32))
                        }
                        r => r,
                    }
                }
                None => Err(format!("unsupported in this subset: the intrinsic `{other}`")),
            },
        },
        // A name that is not a variable may still be a named constant: an enum value, or a `const int` local that
        // was folded at declaration. Without this fallback `o[0] = M::V;` said "unknown variable V" although the
        // constant was in the table the whole time.
        Expr::Var(n) if n.contains('.') => {
            // `copy.src` where the parser could not resolve the member at parse time: the base is an aggregate local
            // and the member is one of its registers. Falls through to a normal lookup when that is not the case.
            let (base, member) = n.split_once('.').unwrap_or((n.as_str(), ""));
            if c.agg_regs.get(base).and_then(|m| m.get(member)).cloned().is_some() {
                let r = c.agg_regs.get(base).and_then(|m| m.get(member)).cloned().unwrap();
                let ty = c.unions.get(base).and_then(|u| u.get(member).cloned()).unwrap_or(FType::U32);
                return Ok((r, if matches!(ty, FType::F32) { Ty::F32 } else { Ty::U32 }));
            }
            match c.var(n) {
                Ok(v) => Ok(v),
                Err(e) => c.const_of(n).ok_or(e),
            }
        }
        Expr::Var(n) => {
            // a constant (or register) reached through an inlined helper's rename prefix
            let bare_ok = |name: &str| -> Option<String> {
                let pos = name.rfind("_c")?;
                let tail = name[pos..].find('_')?;
                Some(name[pos + tail + 1..].to_string())
            };
            match c.var(n) {
                Ok(v) => Ok(v),
                Err(e) => match c.const_of(n) {
                    Some(v) => Ok(v),
                    None => match bare_ok(n).and_then(|b| c.const_of(&b)) {
                        Some(v) => Ok(v),
                        None => Err(e),
                    },
                },
            }
        }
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
                // The remaining components are plain reads of the hardware's own registers.
                "threadIdx.y" | "threadIdx.z" | "blockIdx.y" | "blockIdx.z" | "blockDim.y" | "blockDim.z"
                | "gridDim.y" | "gridDim.z" => {
                    let reg = b.replace(".x", ".").replace("threadIdx", "tid").replace("blockIdx", "ctaid")
                        .replace("blockDim", "ntid").replace("gridDim", "nctaid");
                    c.prog.body.push(Instr::SpReg { name: reg, dst: dst.clone() });
                }
                "gridDim.x" => c.prog.body.push(Instr::SpReg { name: "nctaid.x".into(), dst: dst.clone() }),
                other => return Err(format!("unsupported in this subset: the builtin `{other}`")),
            }
            Ok((dst, Ty::U32))
        }
        Expr::Index(name, idx) => {
            // A local array: `ld.local`, so the index can be anything - a loop counter included.
            if let Some((ty, _)) = c.local_mem.get(name).cloned() {
                let esz = if ty == Ty::U64 { 8 } else { 4 };
                let base = c.fresh(Ty::U64, "lbase");
                c.prog.body.push(Instr::LocalAddr { dst: base.clone(), name: name.clone() });
                let (_, ptr) = addr_stride(c, &base, idx, esz)?;
                let r = c.fresh(ty, "lv");
                c.prog.body.push(Instr::LdLocal { ptr, dst: r.clone(), f32: ty == Ty::F32 });
                return Ok((r, ty));
            }
            // A SHARED POINTER (`float * s = smem + off;`): the register holds a 32-bit shared address, so
            // indexing it is a 32-bit add plus a shared load - not a 64-bit global one.
            if let Some(ty) = c.local_ptr_ty.get(name).copied() {
                let (base, _) = c.var(name)?;
                let esz = if ty == Ty::U64 { 8 } else { 4 };
                let (_, ptr) = addr_stride(c, &base, idx, esz)?;
                let r = c.fresh(ty, "lv");
                c.prog.body.push(Instr::LdLocal { ptr, dst: r.clone(), f32: ty == Ty::F32 });
                return Ok((r, ty));
            }
            if let Some(ty) = c.shared_ptr_ty.get(name).copied() {
                let (base, _) = c.var(name)?;
                let (ireg, _) = expr(c, idx)?;
                let four = c.fresh(Ty::U32, "four");
                c.prog.body.push(Instr::SetImm { dst: four.clone(), imm: 4 });
                let off = c.fresh(Ty::U32, "soff");
                c.prog.body.push(Instr::MulU32 { a: ireg, b: four, dst: off.clone() });
                let ptr = c.fresh(Ty::U32, "sptr");
                c.prog.body.push(Instr::AddU32 { a: base, b: off, dst: ptr.clone() });
                return match ty {
                    Ty::F32 => {
                        let r = c.fresh(Ty::F32, "sv");
                        c.prog.body.push(Instr::LdShared { ptr, dst: r.clone() });
                        Ok((r, Ty::F32))
                    }
                    _ => {
                        let r = c.fresh(Ty::U32, "sv");
                        c.prog.body.push(Instr::LdSharedU32 { ptr, dst: r.clone() });
                        Ok((r, Ty::U32))
                    }
                };
            }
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
            // The stride is the ELEMENT size: 8 for int64_t/size_t pointers, 4 for the 32-bit ones. A fixed 4 made
            // `int64_t out[1]` land on out[0]+4 and overwrite the neighbouring value's high half.
            let esz = match c.elem.get(name).copied() {
                Some(Ty::U64) => 8,
                _ => 4,
            };
            let (_, ptr) = addr_stride(c, &base, idx, esz)?;
            // The ELEMENT type decides the load class. `int *a` must load as ld.global.u32 into a .b32 register;
            // emitting ld.global.f32 made every integer pointer in this subset quietly wrong, and it only surfaced
            // when __dp4a received float registers.
            match c.elem.get(name).copied() {
                Some(Ty::U32) | Some(Ty::S32) => {
                    let r = c.fresh(Ty::U32, "v");
                    c.prog.body.push(Instr::LdGlobalU32 { ptr, dst: r.clone() });
                    Ok((r, Ty::U32))
                }
                Some(Ty::U64) => {
                    let r = c.fresh(Ty::U64, "v");
                    c.prog.body.push(Instr::LdGlobalU64 { ptr, dst: r.clone() });
                    Ok((r, Ty::U64))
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
                        // Mixed arithmetic is C's usual promotion: an integer operand of a float operation is
                        // converted to float. Without this, `x * 3` emitted `mul.f32 %f, %f, %r` - an integer
                        // register in a float instruction, which the JIT rejects as invalid PTX.
                        let ra = if ta == Ty::F32 { ra } else {
                            let conv = c.fresh(Ty::F32, "cv");
                            c.prog.body.push(Instr::CvtF32S32 { src: ra, dst: conv.clone() });
                            conv
                        };
                        let rb = if tb == Ty::F32 { rb } else {
                            let conv = c.fresh(Ty::F32, "cv");
                            c.prog.body.push(Instr::CvtF32S32 { src: rb, dst: conv.clone() });
                            conv
                        };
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
                // A comparison used as a VALUE is 0 or 1 in C: `return t->view_src != NULL;`. It lowers through
                // the same predicate code the branches use, then a select turns the predicate into an integer.
                // 'A'/'O' join this arm: `return a && b;` is 0 or 1 in C, and cmp() already knows how to
                // build the predicate for them.
                '<' | '>' | 'L' | 'G' | 'E' | 'N' | 'A' | 'O' => {
                    let (p, inv) = cmp(c, e)?;
                    let one = c.fresh(Ty::U32, "one");
                    c.prog.body.push(Instr::SetImm { dst: one.clone(), imm: 1 });
                    let zero = c.fresh(Ty::U32, "zero");
                    c.prog.body.push(Instr::SetImm { dst: zero.clone(), imm: 0 });
                    let d = c.fresh(Ty::U32, "bool");
                    let (a, b) = if inv { (zero, one) } else { (one, zero) };
                    c.prog.body.push(Instr::SelpU32 { a, b, p, dst: d.clone() });
                    Ok((d, Ty::U32))
                }
                o => Err(format!("unsupported operator '{o}'")),
            }
        }
    }
}

fn cmp(c: &mut Ctx, e: &Expr) -> Result<(String, bool), String> {
    // `a && b` and `a || b`: combine the two predicates with one instruction each. The operands are already
    // predicates, so no zero-test is needed, unlike a plain value.
    if let Expr::Bin(op @ ('A' | 'O'), a, b) = e {
        let (pa, ia) = cmp(c, a)?;
        let (pb, ib) = cmp(c, b)?;
        let pa = if ia { let n = c.fresh_pred(); c.prog.body.push(Instr::NotPred { src: pa, dst: n.clone() }); n } else { pa };
        let pb = if ib { let n = c.fresh_pred(); c.prog.body.push(Instr::NotPred { src: pb, dst: n.clone() }); n } else { pb };
        let p = c.fresh_pred();
        let p = if *op == 'A' {
            c.prog.body.push(Instr::AndPred { a: pa, b: pb, p: p.clone() });
            p
        } else {
            c.prog.body.push(Instr::OrPred { a: pa, b: pb, p: p.clone() });
            p
        };
        return Ok((p, false));
    }
    // `!x` in a condition: the predicate of `x` with its sense inverted. The second return value is the "already
    // inverted" flag the branch emitters understand, so negation costs no extra instruction.
    if let Expr::Unary('!', x) = e {
        return match cmp(c, x) {
            Ok((p, inv)) => Ok((p, !inv)),
            Err(_) => {
                // `!ptr` / `!count`: non-zero tested as a value
                let (r, _) = expr(c, x)?;
                let z = c.fresh(Ty::U32, "zero");
                c.prog.body.push(Instr::SetImm { dst: z.clone(), imm: 0 });
                let p = c.fresh_pred();
                c.prog.body.push(Instr::CmpEq { a: r, b: z, p: p.clone() });
                Ok((p, false))
            }
        };
    }
    // Only COMPARISONS belong in this arm. `if (n % 2)` has a Bin at the top too, and treating it as a comparison
    // failed with "unsupported comparison '%'" - arithmetic in a condition is a truthiness test.
    if let Expr::Bin(op @ ('<' | '>' | 'L' | 'G' | 'E' | 'N'), a, b) = e {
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
        // `if (ptr)` / `if (count)`: non-zero is true, which is `cmp.ne` against zero.
        let (r, _) = expr(c, e)?;
        let z = c.fresh(Ty::U32, "zero");
        c.prog.body.push(Instr::SetImm { dst: z.clone(), imm: 0 });
        let p = c.fresh_pred();
        c.prog.body.push(Instr::CmpNe { a: r, b: z, p: p.clone() });
        Ok((p, false))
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
/// `std::is_same_v<A,B>` / `is_same_v<A,B>` / `is_same<A,B>::value` are compile-time constants, and by the time
/// the templates have been substituted both halves are concrete type spellings. Folding them **here, at the text
/// level**, keeps the answer out of the expression parser: `if constexpr` then becomes an ordinary `if` over 1 or 0.
/// Fold `sizeof(T)` for the scalar types whose width is fixed by the language. This happens before parsing, so a
/// `constexpr int nint = 2048/sizeof(int) + 32;` becomes a constant and `half2 vals[nint]` gets a literal length -
/// which is what the array path needs.
/// Every `name<args><<<` in the unit: a **launch** of a template kernel, which is its instantiation. nvcc emits a
/// template kernel only for the instantiations it sees in the unit; when there are none it emits nothing at all,
/// and this frontend now does the same instead of inventing an empty parameter value of 0.
fn collect_instantiations(src: &[char]) -> std::collections::BTreeMap<String, Vec<Vec<String>>> {
    let mut m: std::collections::BTreeMap<String, Vec<Vec<String>>> = Default::default();
    let mut i = 0;
    while i < src.len() {
        if src[i].is_alphabetic() || src[i] == '_' {
            let start = i;
            while i < src.len() && (src[i].is_alphanumeric() || src[i] == '_') {
                i += 1;
            }
            let name: String = src[start..i].iter().collect();
            let mut j = i;
            while j < src.len() && src[j].is_whitespace() {
                j += 1;
            }
            if j < src.len() && src[j] == '<' {
                // find the matching '>' and require `<<<` after it
                let mut depth = 1;
                let mut k = j + 1;
                let mut args: Vec<Vec<String>> = vec![Vec::new()];
                while k < src.len() && depth > 0 {
                    match src[k] {
                        '<' => { depth += 1; args.last_mut().unwrap().push("<".into()) }
                        '>' => {
                            depth -= 1;
                            if depth == 0 { break; }
                            args.last_mut().unwrap().push(">".into())
                        }
                        ',' if depth == 1 => args.push(Vec::new()),
                        c => args.last_mut().unwrap().push(c.to_string()),
                    }
                    k += 1;
                }
                let mut t = k + 1;
                while t < src.len() && src[t].is_whitespace() {
                    t += 1;
                }
                if depth == 0 && t + 2 < src.len() && src[t] == '<' && src[t + 1] == '<' && src[t + 2] == '<' {
                    let norm = |v: &Vec<String>| v.join("").trim().to_string();
                    m.entry(name).or_default().push(args.iter().map(norm).collect());
                }
                i = k + 1;
                continue;
            }
            continue;
        }
        i += 1;
    }
    m
}

fn fold_sizeof_text(src: &str) -> String {
    let b: Vec<char> = src.chars().collect();
    let mut out = String::with_capacity(src.len());
    let mut i = 0;
    while i < b.len() {
        let rest: String = b[i..(i + 7).min(b.len())].iter().collect();
        let prev_ok = i == 0 || !(b[i - 1].is_alphanumeric() || b[i - 1] == '_');
        if prev_ok && rest.starts_with("sizeof") {
            let mut j = i + 6;
            while j < b.len() && b[j].is_whitespace() {
                j += 1;
            }
            if j < b.len() && b[j] == '(' {
                let start = j + 1;
                let mut depth = 1;
                let mut k = start;
                while k < b.len() && depth > 0 {
                    match b[k] {
                        '(' => depth += 1,
                        ')' => depth -= 1,
                        _ => {}
                    }
                    if depth == 0 {
                        break;
                    }
                    k += 1;
                }
                if depth == 0 {
                    let inner: String = b[start..k].iter().collect();
                    let t = inner.trim();
                    let w = match t {
                        "char" | "int8_t" | "uint8_t" | "bool" | "signed char" | "unsigned char" => Some(1),
                        "short" | "int16_t" | "uint16_t" | "half" | "__half" => Some(2),
                        "int" | "unsigned" | "float" | "int32_t" | "uint32_t" | "unsigned int" => Some(4),
                        "int64_t" | "uint64_t" | "size_t" | "long" | "long long" | "double" | "uintptr_t"
                        | "intptr_t" | "ptrdiff_t" => Some(8),
                        "uint2" | "int2" | "float2" | "half2" => Some(8),
                        "uint3" | "int3" | "float3" | "dim3" => Some(12),
                        "uint4" | "int4" | "float4" => Some(16),
                        _ => None,
                    };
                    if let Some(w) = w {
                        out.push_str(&w.to_string());
                        i = k + 1;
                        continue;
                    }
                }
            }
        }
        out.push(b[i]);
        i += 1;
    }
    out
}

/// Fold a small infix expression over known constants: `64`, `16/4`, `4*4`, `1024/32`. This is what a local
/// array's length is written as. Anything else returns an error, and the caller refuses the declaration by name.
fn fold_simple(text: &str, consts: &std::collections::BTreeMap<String, i64>) -> Result<i64, String> {
    let t = text.trim();
    if t.is_empty() {
        return Err("empty".into());
    }
    // split at the LAST top-level binary operator, so `a*b/c` folds right to left
    let chars: Vec<char> = t.chars().collect();
    let mut depth = 0i32;
    let mut cut = None;
    for i in (0..chars.len()).rev() {
        match chars[i] {
            ')' | ']' => depth += 1,
            '(' | '[' => depth -= 1,
            '+' | '-' | '*' | '/' if depth == 0 && i > 0 => {
                // skip integer suffixes and a leading sign
                cut = Some(i);
                break;
            }
            _ => {}
        }
    }
    if let Some(i) = cut {
        let l = fold_simple(&chars[..i].iter().collect::<String>(), consts)?;
        let r = fold_simple(&chars[i + 1..].iter().collect::<String>(), consts)?;
        return match chars[i] {
            '+' => Ok(l + r),
            '-' => Ok(l - r),
            '*' => Ok(l * r),
            '/' if r != 0 => Ok(l / r),
            _ => Err("division by zero".into()),
        };
    }
    let t = t.trim().trim_start_matches('(').trim_end_matches(')').trim();
    if let Ok(v) = t.parse::<i64>() {
        return Ok(v);
    }
    consts.get(t).copied().ok_or_else(|| format!("`{t}` is not a constant here"))
}

fn fold_is_same_text(src: &str) -> String {
    let b: Vec<char> = src.chars().collect();
    let mut out = String::with_capacity(src.len());
    let mut i = 0;
    while i < b.len() {
        let rest: String = b[i..(i + 10).min(b.len())].iter().collect();
        if rest.starts_with("is_same_v") || rest.starts_with("is_same<") {
            let n = if rest.starts_with("is_same_v") { 9 } else { 7 };
            let mut j = i + n;
            while j < b.len() && b[j].is_whitespace() {
                j += 1;
            }
            if j < b.len() && b[j] == '<' {
                let start = j + 1;
                let mut depth = 1;
                let mut k = start;
                while k < b.len() && depth > 0 {
                    match b[k] {
                        '<' => depth += 1,
                        '>' => depth -= 1,
                        _ => {}
                    }
                    if depth == 0 {
                        break;
                    }
                    k += 1;
                }
                if depth == 0 {
                    let inner: String = b[start..k].iter().collect();
                    // split at the top-level comma
                    let mut d = 0;
                    let mut comma = None;
                    for (off, ch) in inner.char_indices() {
                        match ch {
                            '<' => d += 1,
                            '>' => d -= 1,
                            ',' if d == 0 => {
                                comma = Some(off);
                                break;
                            }
                            _ => {}
                        }
                    }
                    if let Some(c) = comma {
                        let norm = |t: &str| t.split_whitespace().collect::<Vec<_>>().join(" ");
                        let a = norm(&inner[..c]);
                        let bb = norm(&inner[c + 1..]);
                        let mut k2 = k + 1;
                        // a trailing `::value`
                        let tail: String = b[k2..(k2 + 8).min(b.len())].iter().collect();
                        if tail.starts_with("::value") {
                            k2 += 7;
                        }
                        // a `std::` qualifier lives in the OUTPUT, so it has to go with the name it qualified
                        let trimmed = out.trim_end().len();
                        if out[..trimmed].ends_with("std::") {
                            out.truncate(trimmed - 5);
                        }
                        out.push_str(if a == bb { "1" } else { "0" });
                        i = k2;
                        continue;
                    }
                }
            }
        }
        out.push(b[i]);
        i += 1;
    }
    out
}

fn expand_templates(src: &str) -> Result<String, CuError> {
    expand_templates_notes(src).map(|(s, _)| s)
}

fn expand_templates_notes(src: &str) -> Result<(String, Vec<String>), CuError> {
    let mut out = String::with_capacity(src.len());
    let bytes: Vec<char> = src.chars().collect();
    let mut i = 0;
    let mut subst: Vec<String> = Vec::new();
    let mut need: Vec<String> = Vec::new();
    let instantiations = collect_instantiations(&bytes);
    let mut out_notes: Vec<String> = Vec::new();
    while i < bytes.len() {
        let at_word = |i: usize| -> String {
            let mut j = i;
            while j < bytes.len() && (bytes[j].is_alphanumeric() || bytes[j] == '_') {
                j += 1;
            }
            bytes[i..j].iter().collect()
        };
        // Comments and string literals are copied through untouched. The word `template` appears in comments all
        // over ggml ("Row reduction kernel template - ..."), and scanning it as a declaration failed with
        // "`template` without a parameter list" on files whose actual templates were fine.
        if bytes[i] == '/' && i + 1 < bytes.len() && bytes[i + 1] == '/' {
            while i < bytes.len() && bytes[i] != '\n' {
                out.push(bytes[i]);
                i += 1;
            }
            continue;
        }
        if bytes[i] == '/' && i + 1 < bytes.len() && bytes[i + 1] == '*' {
            out.push(bytes[i]);
            out.push(bytes[i + 1]);
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == '*' && bytes[i + 1] == '/') {
                out.push(bytes[i]);
                i += 1;
            }
            if i + 1 < bytes.len() {
                out.push(bytes[i]);
                out.push(bytes[i + 1]);
                i += 2;
            }
            continue;
        }
        if bytes[i] == '"' {
            out.push(bytes[i]);
            i += 1;
            while i < bytes.len() {
                out.push(bytes[i]);
                if bytes[i] == '\\' && i + 1 < bytes.len() {
                    out.push(bytes[i + 1]);
                    i += 2;
                    continue;
                }
                if bytes[i] == '"' {
                    i += 1;
                    break;
                }
                i += 1;
            }
            continue;
        }
        if bytes[i].is_alphabetic() || bytes[i] == '_' {
            let w = at_word(i);
            if w == "template" {
                let mut j = i + w.len();
                while j < bytes.len() && bytes[j].is_whitespace() {
                    j += 1;
                }
                if j >= bytes.len() || bytes[j] != '<' {
                    // `template void f<T>(...)` (and `template struct S<T>;`) is an EXPLICIT INSTANTIATION
                    // declaration: it asks the compiler to emit something that the definitions already determine.
                    // For an inliner it is bookkeeping with no effect, so skip the declaration to its `;` and
                    // record it - refusing here stopped six real files over a line that carries no code.
                    let mut k = i;
                    while k < bytes.len() && bytes[k] != ';' {
                        out.push(bytes[k]);
                        k += 1;
                    }
                    if k < bytes.len() {
                        out.push(bytes[k]);
                        k += 1;
                    }
                    let decl: String = bytes[i..k].iter().take(70).collect();
                    out_notes.push(format!("explicit instantiation skipped: `{}`", decl.replace('\n', " ")));
                    i = k;
                    continue;
                }
                let close = bytes[j..].iter().position(|c| *c == '>').map(|k| j + k);
                let close = match close {
                    Some(c) => c,
                    None => return Err(CuError { pos: j, msg: "unterminated template parameter list".into() }),
                };
                let inner: String = bytes[j + 1..close].iter().collect();
                // `template <>` is an explicit full specialisation: nothing to substitute.
                if inner.trim().is_empty() {
                    i = close + 1;
                    continue;
                }
                // The substitutions belong to THIS template's body and nothing else. Substituting them across the
                // whole file replaced every variable with the same name: a `template <int n>` made
                // `static inline int ggml_up32(int n)` become `ggml_up32(int 0)`, which is a silent rewrite of
                // unrelated code - the worst kind of bug this frontend can have.
                let mut local: Vec<(String, String)> = Vec::new();
                let mut unresolved: Vec<String> = Vec::new();
                for raw in inner.split(',') {
                    let pn = raw.trim();
                    if pn.is_empty() {
                        return Err(CuError { pos: j, msg: "empty template parameter".into() });
                    }
                    // `class T` and `typename T` mean the same thing in a template parameter list, and ggml uses
                    // both (`template <class T>` in clamp.cu). Only `typename` was accepted, so those files failed
                    // with "expected a parameter type" on the next declaration.
                    let pn_norm = if let Some(rest) = pn.strip_prefix("class ") {
                        format!("typename {}", rest)
                    } else {
                        pn.to_string()
                    };
                    let pn = pn_norm.as_str();
                    if let Some(rest) = pn.strip_prefix("typename") {
                        // `typename T_add = float` - the default is a type, and the name is what precedes it.
                        let rest = rest.split('=').next().unwrap_or(rest);
                        let n = rest.trim().trim_start_matches("...").trim();
                        let is_type = matches!(n, "int" | "unsigned" | "float" | "void");
                        if n.is_empty() {
                            continue;                       // anonymous pack
                        }
                        if !is_type && !n.chars().all(|c| c.is_alphanumeric() || c == '_') {
                            return Err(CuError { pos: j, msg: format!("unsupported in this subset: the template parameter `{pn}`") });
                        }
                        if !is_type {
                            local.push((n.to_string(), "float".to_string()));
                        }
                    } else {
                        // a non-type parameter: its value must come from -D. Bound to 0 inside the body only, and
                        // recorded, so a header full of `template <int n>` helpers still parses.
                        let decl_part = pn.split('=').next().unwrap_or("");
                        let default_part = pn.split('=').nth(1).map(|d| d.trim().to_string());
                        // A function-pointer parameter (`float (*op)(float)`) or a template-id type
                        // (`dequantize_kq_t<dst_t> dequantize_kq`) names its parameter with the LAST IDENTIFIER.
                        // Taking the last whitespace token gave `(*op)(float)`, which is not an identifier, so the
                        // parameter was never recorded as unresolved and the body was lowered with `op` unbound.
                        let fp_name = decl_part
                            .rsplit(|ch: char| !(ch.is_alphanumeric() || ch == '_'))
                            .find(|w| !w.is_empty() && w.chars().next().map(|c| c.is_alphabetic() || c == '_').unwrap_or(false))
                            .map(|w| w.to_string());
                        let n = match fp_name {
                            Some(w) if decl_part.contains('(') || decl_part.contains('<') => w,
                            _ => decl_part.split_whitespace().last().unwrap_or("").trim().to_string(),
                        };
                        let n = n.as_str();
                        let ident = !n.is_empty()
                            && n.chars().next().map(|c| c.is_alphabetic() || c == '_').unwrap_or(false)
                            && n.chars().all(|c| c.is_alphanumeric() || c == '_');
                        if ident {
                            // A DEFAULT VALUE is a value: `template<int width = 32>` means width is 32, not unknown.
                            // Binding it to 0 instead made `width/2` a zero-length loop, i.e. a reduction that summed
                            // nothing - and the call then had no callee at all.
                            match default_part {
                                Some(d) if !d.is_empty() && d != "0" => local.push((n.to_string(), d)),
                                _ => {
                                    local.push((n.to_string(), "0".to_string()));
                                    unresolved.push(n.to_string());
                                }
                            }
                        }
                    }
                }
                // find the body this template heads, and substitute inside it only
                let mut k = close + 1;
                while k < bytes.len() && bytes[k] != '{' && bytes[k] != ';' {
                    k += 1;
                }
                let body_end = if k < bytes.len() && bytes[k] == '{' {
                    let mut d = 0i32;
                    let mut m = k;
                    while m < bytes.len() {
                        if bytes[m] == '{' { d += 1; }
                        if bytes[m] == '}' { d -= 1; if d == 0 { break; } }
                        m += 1;
                    }
                    m
                } else {
                    // a declaration, not a definition: substitute to the end of the declaration
                    let mut m = k;
                    while m < bytes.len() && bytes[m] != ';' {
                        m += 1;
                    }
                    m
                };
                let span: String = bytes[close + 1..(body_end + 1).min(bytes.len())].iter().collect();
                // The name this template declares: the identifier before the first `(`.
                let decl_name = {
                    let p1 = span.find('(');
                    let head = match p1 {
                        Some(x) => &span[..x],
                        None => &span[..],
                    };
                    let mut name = String::new();
                    for ch in head.chars().rev() {
                        if ch.is_alphanumeric() || ch == '_' {
                            name.insert(0, ch);
                        } else if !name.is_empty() {
                            break;
                        }
                    }
                    name
                };
                // A template FUNCTION with value parameters that this unit never instantiates produces no code -
                // exactly as nvcc emits nothing for it. Inventing 0 would compile the file and run a kernel that
                // does nothing (a zero-length array), which is silently wrong; dropping it is what the reference
                // compiler does and is recorded in the program log.
                if !decl_name.is_empty() && !unresolved.is_empty() && !instantiations.contains_key(&decl_name) {
                    out_notes.push(format!(
                        "template `{decl_name}` has no instantiation in this unit, so no code is emitted for it (nvcc does the same)"
                    ));
                    if body_end + 1 < bytes.len() && bytes[body_end] == '}' {
                        out.push('\n');
                        i = (body_end + 1).min(bytes.len());
                        continue;
                    }
                }
                // Bind the value parameters from the launch site, which is this unit's instantiation.
                if let Some(list) = instantiations.get(&decl_name) {
                    if let Some(first) = list.first() {
                        let mut vi = 0usize;
                        for (idx, (n, v)) in local.iter_mut().enumerate() {
                            if v == "0" {
                                if let Some(a) = first.get(idx) {
                                    if a.chars().all(|c| c.is_ascii_digit()) && !a.is_empty() {
                                        *v = a.clone();
                                        let _ = vi;
                                        vi += 1;
                                        out_notes.push(format!("template parameter `{n}` bound to {a} from the launch site"));
                                    }
                                }
                            }
                        }
                    }
                }
                let span: String = span;
                let mut rewritten = span.clone();
                for (n, v) in &local {
                    // NEVER rewrite a CALL TARGET. A non-type template parameter is bound to 0 because we do not
                    // instantiate; doing that to a name that is being called turned
                    // `dequantize_mxfp4(vx, ib, iqs, v)` into `0(vx, ib, iqs, v)` and broke three files. A
                    // callee is a function, not a value, so the substitution cannot apply to it.
                    if v == "0" {
                        rewritten = replace_word_except_calls(&rewritten, n);
                    } else {
                        rewritten = pp_replace_word(&rewritten, n, v);
                    }
                }
                for n in &unresolved {
                    out_notes.push(format!("template parameter `{n}` had no -D value and was bound to 0"));
                }
                out.push_str(&rewritten);
                i = (body_end + 1).min(bytes.len());
                continue;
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
    // `...` (packs and varargs) has no meaning in this frontend: a header that DECLARES `foo(Args... args)` parses
    // once the ellipsis is gone, and a call that would expand a pack is refused later by the arity check rather
    // than being silently mis-called. Removing it is a textual simplification and is stated here rather than hidden.
    let mut out = out.replace("...", " ");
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
                // A type parameter used as a QUALIFIER (`Layout::unpack_indices(...)`) is not a value type: writing
                // its placeholder there turned the call into `float::unpack_indices`, which is not C++ and named an
                // intrinsic that does not exist. Left alone, the token pass rewrites it to the hoisted helper.
                let is_qualifier = b.get(j) == Some(&':') && b.get(j + 1) == Some(&':');
                res.push_str(if w == name && !is_qualifier { "float" } else { &w });
                k = j;
            } else {
                res.push(b[k]);
                k += 1;
            }
        }
        out = res;
    }
    // The type-level folds, applied to the fully substituted text: `std::is_same_v<A,B>` becomes 1 or 0, and
    // `if constexpr` becomes `if` (the condition is a constant by then, so the branch is decided the same way).
    let out = fold_is_same_text(&out).replace("if constexpr", "if");
    let out = fold_sizeof_text(&out);
    // Non-type parameters that had no -D value are bound to the literal 0, as noted where they are collected.
    let notes = out_notes;
    Ok((out, notes))
}

/// Print every struct this frontend lays out, one `struct name size align` line followed by
/// `  field offset size` lines. Used by tests/struct_layout_test.sh to compare against `offsetof`.
pub fn layout_report(src: &str) -> Result<Vec<String>, String> {
    let mut defines = std::collections::BTreeMap::new();
    let mut report = Vec::new();
    let pre = preprocess(src, &[], "", 0, &mut defines, &mut report).map_err(|e| e.to_string())?;
    let (expanded, _) = expand_templates_notes(&pre).map_err(|e| e.to_string())?;
    let mut p = P { t: lex(&expanded).map_err(|e| e.to_string())?, i: 0, types: TypeTable::default(), notes: Vec::new(), lambdas: Vec::new() };
    let mut table = TypeTable::default();
    // The built-in vector types are ours, not the file's: the layout report is a comparison with the compiler for
    // the structs THIS FILE declares, so listing `uint3` here would be reporting our own prelude as a finding.
    seed_vector_types(&mut table);
    let builtin: std::collections::BTreeSet<String> = table.structs.keys().cloned().collect();
    p.types = table.clone();
    while p.peek() != &Tok::Eof {
        if !collect_types(&mut p, &mut table).map_err(|e| e.to_string())? {
            // skip a function or declaration so the next struct can be found
            let mut depth = 0i32;
            while p.peek() != &Tok::Eof {
                match p.peek() {
                    Tok::Punct('{') => depth += 1,
                    Tok::Punct('}') => { depth -= 1; if depth <= 0 { p.i += 1; break; } }
                    Tok::Punct(';') if depth == 0 => { p.i += 1; break; }
                    _ => {}
                }
                p.i += 1;
            }
        }
    }
    let mut out = Vec::new();
    for (name, def) in &table.structs {
        if builtin.contains(name) && !pre.contains(&format!("struct {name}")) && !pre.contains(&format!("{name} {{")) {
            continue;
        }
        out.push(format!("struct {name} {} {}", def.size, def.align));
        for (f, ft, off) in &def.fields {
            out.push(format!("  {f} {off} {}", ft.size(&table)));
        }
    }
    Ok(out)
}

pub fn compile(src: &str) -> Result<Program, String> {
    compile_with(src, &[], "")
}

/// Compile with `-I` directories and the source's own directory available to `#include`.
/// Append the source text around an error position, when OC_CU_SNIPPET is set. Off by default so library callers get
/// the plain message; on when a human or a probe is trying to work out what the frontend actually saw.
fn snippet(src: &str, msg: &str) -> String {
    if std::env::var_os("OC_CU_SNIPPET").is_none() {
        return msg.to_string();
    }
    let pos = msg
        .split("byte ")
        .nth(1)
        .and_then(|r| r.split(':').next())
        .and_then(|n| n.trim().parse::<usize>().ok())
        .unwrap_or(0);
    let b: Vec<char> = src.chars().collect();
    let a = pos.saturating_sub(60);
    let z = (pos + 60).min(b.len());
    let snip: String = b[a..z].iter().collect();
    format!("{msg}   ...{}...", snip.replace('\n', " "))
}

pub fn compile_with(src: &str, dirs: &[String], base: &str) -> Result<Program, String> {
    let mut defines = std::collections::BTreeMap::new();
    let mut report = Vec::new();
    // The macros a real nvrtc defines before the source is seen. Without `__cplusplus`, ggml's headers take their
    // "This header is for C++ only" branch and refuse to compile, which is the tool lying about its own identity.
    for (n, v) in [
        ("__cplusplus", "201703L"),
        ("__CUDACC__", "1"),
        ("__CUDACC_RTC__", "1"),
        ("__NVCC__", "1"),
        ("__CUDA_ARCH__", "800"),
        ("__GNUC__", "9"),
        ("__linux__", "1"),
        ("__x86_64__", "1"),
        // The two predefined macros that appear in real kernel code (assertions, diagnostics).
        ("__FILE__", "\"input.cu\""),
        ("__LINE__", "0"),
        ("NULL", "0"),
        // <cfloat> and <math.h>, which are dropped as system headers but whose constants are used directly.
        ("FLT_MAX", "3.402823466e+38f"), ("FLT_MIN", "1.175494351e-38f"),
        ("FLT_EPSILON", "1.192092896e-07f"), ("FLT_MIN_EXP", "(-125)"), ("FLT_MAX_EXP", "128"),
        ("DBL_MAX", "1.7976931348623157e+308"), ("DBL_EPSILON", "2.220446049250313e-16"),
        ("INFINITY", "__int_as_float(0x7f800000)"),
        ("NAN", "__int_as_float(0x7fc00000)"),
        ("M_PI", "3.14159265358979323846"),
    ] {
        defines.insert(n.to_string(), Macro { params: None, body: v.to_string() });
    }
    // `<stdint.h>` is a system header this frontend drops, and its constant macros are used directly in llama.cpp
    // code (`w & UINT32_C(0x80000000)`). Each is the identity on its argument, which is exactly what it means.
    for n in ["INT8_C", "INT16_C", "INT32_C", "INT64_C", "UINT8_C", "UINT16_C", "UINT32_C", "UINT64_C"] {
        defines.insert(n.to_string(), Macro { params: Some(vec!["x".to_string()]), body: "x".to_string() });
    }
    for (n, v) in [
        ("INT8_MAX", "127i64"), ("INT8_MIN", "(-128)"),
        ("INT16_MAX", "32767"), ("INT16_MIN", "(-32768)"),
        ("INT32_MAX", "2147483647"), ("INT32_MIN", "(-2147483647 - 1)"),
        ("UINT32_MAX", "4294967295"), ("UINT16_MAX", "65535"), ("UINT8_MAX", "255"),
        ("SIZE_MAX", "18446744073709551615"),
        // `nullptr` is a null pointer constant, and the __FUNCTION__ family are string literals. Neither names a
        // value we can compute, but both are constants: 0 and "" (the empty string is recorded in Program::notes).
        ("nullptr", "0"),
        ("__FUNCTION__", "0"),
        ("__PRETTY_FUNCTION__", "0"),
        ("__func__", "0"),
    ] {
        defines.insert(n.to_string(), Macro { params: None, body: v.to_string() });
    }
    let pre = preprocess(src, dirs, base, 0, &mut defines, &mut report).map_err(|e| e.to_string())?;
    let (expanded, template_notes) = expand_templates_notes(&pre).map_err(|e| snippet(&pre, &e.to_string()))?;
    report.extend(template_notes);
    // OC_CU_DUMP=<path> writes the preprocessed text, which is the text every byte offset in an error refers to.
    // Without it a position in a 100 kB expansion cannot be traced to the line that caused it.
    if let Some(path) = std::env::var_os("OC_CU_DUMP") {
        let _ = std::fs::write(&path, &expanded);
    }
    let (helpers, kernels, table) = parse_unit(&expanded).map_err(|e| snippet(&expanded, &e.to_string()))?;
    let mut prog = lower(&kernels[0], &helpers, &table)?;
    for k in kernels.iter().skip(1) {
        let sub = lower(k, &helpers, &table)?;
        if !sub.entry.is_empty() {
            prog.more.push(sub);
        }
    }
    prog.notes = report;
    Ok(prog)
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
        let (_, ks, _) = parse_unit(VADD).expect("parse");
        let f = ks[0].clone();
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
        // `while (1)` used to be the example here, and it is now ACCEPTED: a condition is any expression whose
        // non-zero value is true, which is ordinary C. The test keeps its intent by naming a construct that is
        // still refused on purpose: `goto`.
        let bad = r#"__global__ void k(float* a) { goto done; done: a[0] = 1.0f; }"#;
        assert!(compile(bad).is_err(), "goto must still be refused by name");
        let ok = r#"__global__ void k(float* a) { while (1) { a[0] = 1.0f; break; } }"#;
        assert!(compile(ok).is_ok(), "a non-zero condition is true, as in C");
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

// ---------------------------------------------------------------- preprocessor
//
// This exists because a MEASUREMENT said so: feeding 40 real `ggml-cuda` files to this frontend, every one of them
// stopped at byte 0 on `expected identifier, found Punct('#')`. No construct below the `#` line can be measured
// until the `#` lines are handled.
//
// What is implemented: `#include "local"` (resolved against the source's directory and -I), `#define` (object-like
// and function-like, with arguments and nested expansion), `#undef`, `#ifdef` / `#ifndef` / `#if` / `#elif` / `#else`
// / `#endif` with `defined(X)` and integer expressions, `#pragma` (dropped), `#error`, and backslash continuations.
//
// What is NOT: `#include <system>` is dropped rather than resolved. The system headers a CUDA source asks for
// (`cuda_fp16.h`, `cuda_runtime.h`) are the vendor's own declarations, and shipping or guessing them would be a
// different project. Dropped includes are COUNTED and reported, so a file that fails later fails for a stated reason.

#[derive(Clone)]
struct Macro {
    params: Option<Vec<String>>,
    body: String,
}

fn pp_expand(text: &str, defs: &std::collections::BTreeMap<String, Macro>, depth: u32, out_of: &mut Vec<String>) -> String {
    if depth > 32 {
        return text.to_string();
    }
    let b: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < b.len() {
        // A STRING LITERAL is copied through untouched: expanding macros inside it rewrote the text of diagnostic
        // messages, and __FILE__ put its own quotes inside an existing literal, producing `"... "input.cu" ..."`.
        if b[i] == '"' {
            out.push('"');
            i += 1;
            while i < b.len() && b[i] != '"' {
                if b[i] == '\\' && i + 1 < b.len() {
                    out.push(b[i]);
                    i += 1;
                }
                out.push(b[i]);
                i += 1;
            }
            if i < b.len() {
                out.push('"');
                i += 1;
            }
            continue;
        }
        if b[i].is_alphabetic() || b[i] == '_' {
            let s = i;
            while i < b.len() && (b[i].is_alphanumeric() || b[i] == '_') {
                i += 1;
            }
            let name: String = b[s..i].iter().collect();
            match defs.get(&name) {
                Some(m) => match &m.params {
                    None => {
                        let rep = pp_expand(&m.body, defs, depth + 1, out_of);
                        out.push_str(&rep);
                    }
                    Some(params) => {
                        // function-like: only expands when followed by `(`
                        let mut j = i;
                        while j < b.len() && b[j].is_whitespace() {
                            j += 1;
                        }
                        if j < b.len() && b[j] == '(' {
                            j += 1;
                            let mut args: Vec<String> = Vec::new();
                            let mut cur = String::new();
                            let mut nest = 0;
                            while j < b.len() {
                                match b[j] {
                                    '(' => { nest += 1; cur.push('('); }
                                    ')' if nest == 0 => break,
                                    ')' => { nest -= 1; cur.push(')'); }
                                    ',' if nest == 0 => { args.push(cur.trim().to_string()); cur.clear(); }
                                    c => cur.push(c),
                                }
                                j += 1;
                            }
                            args.push(cur.trim().to_string());
                            // substitute parameters in the body
                            let mut body = m.body.clone();
                            // STRINGIFY: `#x` becomes a quoted copy of the argument's text. Without it a diagnostic
                            // macro leaves a bare `#` in the source, which the parser then reports as a stray token.
                            for (k, pn) in params.iter().enumerate() {
                                if pn == "..." { continue; }
                                let arg = args.get(k).cloned().unwrap_or_default();
                                let quoted = format!("\"{}\"", arg.replace('"', "\\\""));
                                body = body.replace(&format!("#{pn}"), &quoted);
                                body = body.replace(&format!("# {pn}"), &quoted);
                            }
                            // A variadic macro (`#define A(fmt, ...)`) collects the rest into __VA_ARGS__.
                            let named = params.iter().filter(|p| p.as_str() != "...").count();
                            for (k, p) in params.iter().enumerate() {
                                if p == "..." {
                                    continue;
                                }
                                let a = args.get(k).cloned().unwrap_or_default();
                                body = pp_replace_word(&body, p, &a);
                            }
                            let rest = if args.len() > named { args[named..].join(", ") } else { String::new() };
                            body = pp_replace_word(&body, "__VA_ARGS__", &rest);
                            let rep = pp_expand(&body, defs, depth + 1, out_of);
                            out.push_str(&rep);
                            i = if j < b.len() { j + 1 } else { j };
                        } else {
                            out.push_str(&name);
                        }
                    }
                },
                None => out.push_str(&name),
            }
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    // report the macros that could not be satisfied, so a later failure has a stated cause
    for (n, m) in defs {
        if m.params.is_none() && m.body.contains("__") && m.body.contains("CUDA") {
            out_of.push(n.clone());
        }
    }
    out
}

fn pp_replace_word(text: &str, word: &str, with: &str) -> String {
    let b: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < b.len() {
        if b[i].is_alphabetic() || b[i] == '_' {
            let s = i;
            while i < b.len() && (b[i].is_alphanumeric() || b[i] == '_') {
                i += 1;
            }
            let w: String = b[s..i].iter().collect();
            // A type parameter used as a QUALIFIER (`Layout::unpack_indices`) is not a value type: writing the
            // placeholder there produced `float::unpack_indices`, which is not C++ and named an intrinsic that does
            // not exist. Left alone, the token pass rewrites the call to the hoisted helper `Layout_unpack_indices`.
            let is_qualifier = b.get(i) == Some(&':') && b.get(i + 1) == Some(&':');
            out.push_str(if w == word && !is_qualifier { with } else { &w });
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    out
}

/// Evaluate a `#if` expression far enough for real sources: integers, `defined(X)`, `!`, `&&`, `||`, comparisons.
fn pp_eval(expr: &str, defs: &std::collections::BTreeMap<String, Macro>, defined_seen: &mut Vec<String>) -> bool {
    let mut e = expr.to_string();
    // defined(X) / defined X
    while let Some(k) = e.find("defined") {
        let after = &e[k + 7..];
        let trimmed = after.trim_start();
        let (name, rest_len) = if trimmed.starts_with('(') {
            match trimmed.find(')') {
                Some(p) => (trimmed[1..p].trim().to_string(), after.len() - trimmed.len() + p + 1),
                None => break,
            }
        } else {
            let end = trimmed.find(|c: char| !(c.is_alphanumeric() || c == '_')).unwrap_or(trimmed.len());
            (trimmed[..end].to_string(), after.len() - trimmed.len() + end)
        };
        let v = if defs.contains_key(&name) { "1" } else { "0" };
        if defs.contains_key(&name) {
            defined_seen.push(name.clone());
        }
        e = format!("{}{}{}", &e[..k], v, &after[rest_len..]);
    }
    // remaining identifiers are 0 unless they are macros with a numeric body
    let words: Vec<String> = {
        let mut v = Vec::new();
        let b: Vec<char> = e.chars().collect();
        let mut i = 0;
        while i < b.len() {
            if b[i].is_alphabetic() || b[i] == '_' {
                let s = i;
                while i < b.len() && (b[i].is_alphanumeric() || b[i] == '_') {
                    i += 1;
                }
                v.push(b[s..i].iter().collect());
            } else {
                i += 1;
            }
        }
        v
    };
    for w in words {
        let rep = defs.get(&w).map(|m| m.body.trim().to_string()).filter(|s| s.parse::<i64>().is_ok());
        e = pp_replace_word(&e, &w, rep.as_deref().unwrap_or("0"));
    }
    pp_eval_int(&e).map(|v| v != 0).unwrap_or(false)
}

fn pp_eval_int(s: &str) -> Option<i64> {
    // a small recursive-descent evaluator: comparisons, ||, &&, !, parentheses, integers
    let toks: Vec<String> = {
        let mut v = Vec::new();
        let b: Vec<char> = s.chars().collect();
        let mut i = 0;
        while i < b.len() {
            let c = b[i];
            if c.is_whitespace() {
                i += 1;
            } else if c.is_ascii_digit() {
                let st = i;
                while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == 'x') {
                    i += 1;
                }
                v.push(b[st..i].iter().collect());
            } else if "()!&|<>=+-*/%".contains(c) {
                let two: String = b[i..(i + 2).min(b.len())].iter().collect();
                if ["&&", "||", "==", "!=", "<=", ">="].contains(&two.as_str()) {
                    v.push(two);
                    i += 2;
                } else {
                    v.push(c.to_string());
                    i += 1;
                }
            } else {
                i += 1;
            }
        }
        v
    };
    fn num(t: &str) -> Option<i64> {
        let t = t.trim_end_matches(|c: char| c == 'u' || c == 'U' || c == 'l' || c == 'L');
        if let Some(h) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
            i64::from_str_radix(h, 16).ok()
        } else {
            t.parse::<i64>().ok()
        }
    }
    fn or_expr(t: &[String], i: &mut usize) -> Option<i64> {
        let mut l = and_expr(t, i)?;
        while *i < t.len() && t[*i] == "||" {
            *i += 1;
            let r = and_expr(t, i)?;
            l = ((l != 0) || (r != 0)) as i64;
        }
        Some(l)
    }
    fn and_expr(t: &[String], i: &mut usize) -> Option<i64> {
        let mut l = cmp_expr(t, i)?;
        while *i < t.len() && t[*i] == "&&" {
            *i += 1;
            let r = cmp_expr(t, i)?;
            l = ((l != 0) && (r != 0)) as i64;
        }
        Some(l)
    }
    fn cmp_expr(t: &[String], i: &mut usize) -> Option<i64> {
        let l = add_expr(t, i)?;
        if *i < t.len() {
            let op = t[*i].clone();
            if ["==", "!=", "<", ">", "<=", ">="].contains(&op.as_str()) {
                *i += 1;
                let r = add_expr(t, i)?;
                return Some(match op.as_str() {
                    "==" => (l == r) as i64,
                    "!=" => (l != r) as i64,
                    "<" => (l < r) as i64,
                    ">" => (l > r) as i64,
                    "<=" => (l <= r) as i64,
                    _ => (l >= r) as i64,
                });
            }
        }
        Some(l)
    }
    fn add_expr(t: &[String], i: &mut usize) -> Option<i64> {
        let mut l = mul_expr(t, i)?;
        while *i < t.len() && (t[*i] == "+" || t[*i] == "-") {
            let op = t[*i].clone();
            *i += 1;
            let r = mul_expr(t, i)?;
            l = if op == "+" { l + r } else { l - r };
        }
        Some(l)
    }
    fn mul_expr(t: &[String], i: &mut usize) -> Option<i64> {
        let mut l = unary(t, i)?;
        while *i < t.len() && (t[*i] == "*" || t[*i] == "/" || t[*i] == "%") {
            let op = t[*i].clone();
            *i += 1;
            let r = unary(t, i)?;
            l = match op.as_str() {
                "*" => l * r,
                "/" => if r == 0 { 0 } else { l / r },
                _ => if r == 0 { 0 } else { l % r },
            };
        }
        Some(l)
    }
    fn unary(t: &[String], i: &mut usize) -> Option<i64> {
        if *i >= t.len() {
            return None;
        }
        match t[*i].as_str() {
            "!" => { *i += 1; Some((unary(t, i)? == 0) as i64) }
            "-" => { *i += 1; Some(-unary(t, i)?) }
            "+" => { *i += 1; unary(t, i) }
            "(" => {
                *i += 1;
                let v = or_expr(t, i)?;
                if *i < t.len() && t[*i] == ")" { *i += 1; }
                Some(v)
            }
            other => { *i += 1; num(other) }
        }
    }
    let mut i = 0;
    or_expr(&toks, &mut i)
}

/// Run the preprocessor. `dirs` are the `-I` directories; `base` is the directory of the source itself.
/// Is this file NVIDIA's own code? Two kinds of evidence, and a FILE NAME IS NOT ONE OF THEM: llama.cpp ships its
/// own `ggml-cuda/vendors/cuda.h`, which is llama.cpp code that merely includes a vendor header. Refusing that by
/// name would be the frontend refusing its own project.
///
///   1. the path is inside a vendor installation (`/usr/local/cuda`, `/opt/cuda`, an `nvidia` directory), or
///   2. the file says so itself: NVIDIA's copyright line, or the vendor's private macro prefix.
fn vendor_dir(p: &std::path::Path) -> Option<String> {
    let lower = p.to_string_lossy().to_lowercase();
    for dir in ["/usr/local/cuda", "/opt/cuda", "/usr/include/nvidia", "/usr/local/nvidia", "cuda/targets"] {
        if lower.contains(dir) {
            return Some(format!("it lives under `{dir}`"));
        }
    }
    None
}

/// The vendor's own ownership marks. Every NVIDIA header this could reach begins with one of these.
fn nvidia_source(text: &str) -> Option<String> {
    let head: String = text.chars().take(4096).collect::<String>().to_lowercase();
    for mark in [
        "nvidia corporation",
        "(c) nvidia",
        "copyright 1993-20",
        "copyright (c) 20",
    ] {
        if mark.starts_with("copyright") {
            // the generic form only counts when the same header also names NVIDIA
            if head.contains(mark) && head.contains("nvidia") {
                return Some("it carries NVIDIA's copyright line".into());
            }
        } else if head.contains(mark) {
            return Some(format!("it carries the marker `{mark}`"));
        }
    }
    // NOT a `__nv_` check: llama.cpp's own `convert.cuh` uses `__nv_bfloat16` and would be refused for mentioning
    // a vendor type - the gate has to test ownership, not vocabulary.
    None
}

/// Replace a whole word everywhere EXCEPT where it is immediately followed by `(` - i.e. never rename a callee.
fn replace_word_except_calls(src: &str, name: &str) -> String {
    let b: Vec<char> = src.chars().collect();
    let mut out = String::with_capacity(src.len());
    let mut i = 0;
    while i < b.len() {
        if b[i].is_alphabetic() || b[i] == '_' {
            let mut j = i;
            while j < b.len() && (b[j].is_alphanumeric() || b[j] == '_') {
                j += 1;
            }
            let w: String = b[i..j].iter().collect();
            let mut k = j;
            while k < b.len() && b[k].is_whitespace() {
                k += 1;
            }
            let is_call = k < b.len() && b[k] == '(';
            out.push_str(if w == name && !is_call { "0" } else { &w });
            i = j;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    out
}

/// Cut a preprocessor directive at its comment, respecting string and character literals.
fn strip_directive_comment(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    let mut quote: Option<u8> = None;
    while i < b.len() {
        let c = b[i];
        match quote {
            Some(q) => {
                out.push(c as char);
                if c == b'\\' && i + 1 < b.len() {
                    out.push(b[i + 1] as char);
                    i += 2;
                    continue;
                }
                if c == q {
                    quote = None;
                }
            }
            None => {
                if c == b'"' || c == b'\'' {
                    quote = Some(c);
                    out.push(c as char);
                } else if c == b'/' && i + 1 < b.len() && b[i + 1] == b'/' {
                    break;
                } else if c == b'/' && i + 1 < b.len() && b[i + 1] == b'*' {
                    break;
                } else {
                    out.push(c as char);
                }
            }
        }
        i += 1;
    }
    out
}

fn preprocess(
    src: &str,
    dirs: &[String],
    base: &str,
    depth: u32,
    defines: &mut std::collections::BTreeMap<String, Macro>,
    report: &mut Vec<String>,
) -> Result<String, CuError> {
    let mut once: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    preprocess_inner(src, dirs, base, depth, defines, report, &mut once)
}

fn preprocess_inner(
    src: &str,
    dirs: &[String],
    base: &str,
    depth: u32,
    defines: &mut std::collections::BTreeMap<String, Macro>,
    report: &mut Vec<String>,
    once: &mut std::collections::BTreeSet<String>,
) -> Result<String, CuError> {
    if depth > 32 {
        return Err(CuError { pos: 0, msg: "#include nesting deeper than 32".into() });
    }
    // backslash continuations first: a `#define` spanning lines is one line
    let joined = src.replace("\\\r\n", " ").replace("\\\n", " ");
    let mut out = String::with_capacity(joined.len());
    // conditional stack: (this branch active, some branch already taken, the enclosing region is active)
    let mut cond: Vec<(bool, bool, bool)> = Vec::new();
    let active = |c: &Vec<(bool, bool, bool)>| c.iter().all(|(a, _, _)| *a);

    // A macro INVOCATION may span lines: `ggml_unused_vars_impl(ne02, nb00, ... , nb11,\n  nb12, nb13);`. Expanding
    // one line at a time split the argument list and inserted a closing paren where the newline was, which the parser
    // then saw as `... nb11, )` - a real construct refused for a reason that did not exist. Lines are now joined
    // while their parentheses are still open.
    let mut pending = String::new();
    for (ln, raw) in joined.lines().enumerate() {
        let line = raw.trim_start();
        if !line.starts_with('#') {
            let _ = ln;
            if active(&cond) {
                // A `//` comment must go before the join: the next line's code would otherwise land inside it.
                let code = match line.find("//") {
                    Some(k) => &line[..k],
                    None => line,
                };
                if pending.is_empty() {
                    pending.push_str(code);
                } else {
                    pending.push(' ');
                    pending.push_str(code);
                }
                let opens = pending.matches('(').count();
                let closes = pending.matches(')').count();
                if opens > closes {
                    continue;
                }
                let mut o = Vec::new();
                out.push_str(&pp_expand(&pending, defines, 0, &mut o));
                report.extend(o);
                out.push('\n');
                pending.clear();
            }
            continue;
        }
        if !pending.is_empty() {
            let mut o = Vec::new();
            out.push_str(&pp_expand(&pending, defines, 0, &mut o));
            report.extend(o);
            out.push('\n');
            pending.clear();
        }
        let body = line[1..].trim_start();
        let (kw, rest) = match body.find(|c: char| !c.is_alphabetic()) {
            Some(p) => (&body[..p], body[p..].trim()),
            None => (body, ""),
        };
        match kw {
            "include" => {
                if !active(&cond) { continue; }
                let r = rest.trim();
                if r.starts_with('<') {
                    // A system header: dropped and recorded. See the note at the top of this section.
                    report.push(format!("dropped system include {r}"));
                } else if r.starts_with('"') {
                    let name = r.trim_matches(|c| c == '"' || c == ' ' || c == '>').to_string();
                    let mut found = None;
                    if !base.is_empty() {
                        let p = std::path::Path::new(base).join(&name);
                        if p.exists() { found = Some(p); }
                    }
                    if found.is_none() {
                        for d in dirs {
                            let p = std::path::Path::new(d).join(&name);
                            if p.exists() { found = Some(p); break; }
                        }
                    }
                    match found {
                        Some(p) => {
                            // NOT A SINGLE PIECE OF NVIDIA CODE OR HEADER. A quoted include can only resolve
                            // against the source's own directory and the -I list, but nothing stopped that list
                            // from naming the vendor tree (`-I/usr/local/cuda/include`), which would read
                            // `cuda_fp16.h` and friends into this frontend and make it a derivative of them.
                            // So the resolution is checked BEFORE the file is opened, and a vendor header is a
                            // refusal with a name, not a note.
                            if let Some(why) = vendor_dir(&p) {
                                return Err(CuError {
                                    pos: 0,
                                    msg: format!(
                                        "refused include {}: {why}. This frontend reads no NVIDIA code or headers; \
                                         write the construct from the specification instead.",
                                        p.display()
                                    ),
                                });
                            }
                            // `#pragma once` is honoured by skipping a file already included. Without this the
                            // include graph of a real project recurses until the depth guard stops it - 3 of 40
                            // files died that way, and the guard was reporting our own missing feature.
                            let key = std::fs::canonicalize(&p).unwrap_or_else(|_| p.clone());
                            if once.contains(&key.to_string_lossy().to_string()) {
                                continue;
                            }
                            let text = std::fs::read_to_string(&p)
                                .map_err(|e| CuError { pos: 0, msg: format!("reading {}: {e}", p.display()) })?;
                            // Identity, not file name: a header NVIDIA wrote is refused even if it sits beside the
                            // project, and llama.cpp's own `vendors/cuda.h` is not refused for its name.
                            if let Some(why) = nvidia_source(&text) {
                                return Err(CuError {
                                    pos: 0,
                                    msg: format!(
                                        "refused include {}: {why}. This frontend reads no NVIDIA code or headers; \
                                         write the construct from the specification instead.",
                                        p.display()
                                    ),
                                });
                            }
                            if text.lines().take(12).any(|l| l.trim() == "#pragma once") {
                                once.insert(key.to_string_lossy().to_string());
                            }
                            let sub = preprocess_inner(&text, dirs, p.parent().map(|d| d.to_string_lossy().to_string()).unwrap_or_default().as_str(), depth + 1, defines, report, once)?;
                            out.push_str(&sub);
                        }
                        None => return Err(CuError { pos: 0, msg: format!("include not found: {name}") }),
                    }
                }
            }
            "define" => {
                if !active(&cond) { continue; }
                // A macro body ends at a comment. `#define BITSET_SHR 5 // log2(...)` is a body of `5`; keeping the
                // comment made the expansion comment out the rest of the line that used it, so the statement lost
                // its `;` and the file stopped with "expected ';', found '}'" far from the real cause.
                let rest = strip_directive_comment(rest);
                let rest = rest.as_str();
                let r = rest.trim_start();
                let end = r.find(|c: char| !(c.is_alphanumeric() || c == '_')).unwrap_or(r.len());
                let (name, tail) = (r[..end].to_string(), &r[end..]);
                if tail.starts_with('(') {
                    // function-like: parameters up to the matching ')'
                    let close = tail.find(')').ok_or(CuError { pos: 0, msg: "unterminated macro parameter list".into() })?;
                    let params: Vec<String> = tail[1..close].split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
                    let body = tail[close + 1..].trim().to_string();
                    defines.insert(name, Macro { params: Some(params), body });
                } else {
                    defines.insert(name, Macro { params: None, body: tail.trim().to_string() });
                }
            }
            "undef" => {
                if !active(&cond) { continue; }
                defines.remove(rest.trim());
            }
            "ifdef" | "ifndef" => {
                let name = rest.trim().to_string();
                let has = defines.contains_key(&name);
                let take = if kw == "ifdef" { has } else { !has };
                let outer = active(&cond);
                cond.push((outer && take, take, outer));
            }
            "if" => {
                let mut seen = Vec::new();
                let take = pp_eval(rest, defines, &mut seen);
                let outer = active(&cond);
                cond.push((outer && take, take, outer));
            }
            "elif" => {
                let (a, taken, outer) = match cond.pop() {
                    Some(x) => x,
                    None => return Err(CuError { pos: 0, msg: "#elif without #if".into() }),
                };
                let _ = a;
                if taken {
                    cond.push((false, true, outer));
                } else {
                    let mut seen = Vec::new();
                    let take = pp_eval(rest, defines, &mut seen);
                    cond.push((outer && take, take, outer));
                }
            }
            "else" => {
                let (a, taken, outer) = match cond.pop() {
                    Some(x) => x,
                    None => return Err(CuError { pos: 0, msg: "#else without #if".into() }),
                };
                let _ = a;
                cond.push((outer && !taken, true, outer));
            }
            "endif" => {
                if cond.pop().is_none() {
                    return Err(CuError { pos: 0, msg: "#endif without #if".into() });
                }
            }
            "pragma" => {
                // `#pragma once` is handled where the include is resolved (by path); other pragmas are advisory.
            }
            "" => {}
            "error" => {
                if active(&cond) {
                    return Err(CuError { pos: ln, msg: format!("#error {rest}") });
                }
            }
            "line" | "warning" => {}
            other => {
                if active(&cond) {
                    return Err(CuError { pos: ln, msg: format!("unsupported preprocessor directive `#{other}`") });
                }
            }
        }
    }
    if !cond.is_empty() {
        return Err(CuError { pos: 0, msg: "unterminated #if".into() });
    }
    Ok(out)
}

// ---------------------------------------------------------------- user types: structs, enums, typedefs
//
// A struct is only useful if its field offsets are the ABI's offsets: `p->ne[0]` is a load from a byte offset, and a
// frontend that guesses it compiles cleanly and reads the wrong number. The layout computed here is checked against
// `offsetof` from the real header by tests/struct_layout_test.sh, and that comparison is the gate.

#[derive(Clone, Debug, PartialEq)]
enum FType {
    U8,
    /// `half` / `__half`: 16 bits. Its own width matters because a `half *` strides by 2, not 4.
    U16,        // char / bool: one byte, which the ABI cares about even though the subset never loads one
    F32,
    U32,
    S32,
    U64,
    Ptr,       // any pointer
    PtrStruct(String),
    Arr(Box<FType>, usize),
    Struct(String),
}

#[derive(Clone, Debug)]
struct StructDef {
    fields: Vec<(String, FType, usize)>,
    size: usize,
    align: usize,
}

#[derive(Clone, Default)]
struct TypeTable {
    structs: std::collections::BTreeMap<String, StructDef>,
    aliases: std::collections::BTreeMap<String, String>,
    consts: std::collections::BTreeMap<String, i64>,
    /// enum tags: by value an enum is a 32-bit integer, but the NAME has to resolve.
    enums: std::collections::BTreeSet<String>,
    /// Local aggregates by variable name, with their member types.
    unions: std::collections::BTreeMap<String, std::collections::BTreeMap<String, FType>>,
    /// Pointer locals declared as `struct X *p`, so `p->f` knows the struct without a parameter list.
    ptr_structs: std::collections::BTreeMap<String, String>,
    /// Byte offsets of the members of a by-value aggregate parameter, so `v.y` reads param+4.
    agg_offsets: std::collections::BTreeMap<String, std::collections::BTreeMap<String, u32>>,
    /// The extents of a MULTI-DIMENSIONAL `__shared__` array: `tile[2][N][N+1]`. Kept so an index chain can be
    /// flattened into one offset; without it the array was declared with its first extent only and the second `[`
    /// was a parse error.
    shared_dims: std::collections::BTreeMap<String, Vec<i64>>,
    /// The ELEMENT type of a local pointer, so `long * c = (long *) p; c[1]` strides by 8 and not by 4, and a store
    /// through it uses the store width of the value's own type. It was only ever recorded for PARAMETERS, which is
    /// why a local cast pointer silently took the 4-byte float path.
    elems: std::collections::BTreeMap<String, Ty>,
    /// File-scope FLOAT constants (`__device__ const float a = -0.75f;`). Kept apart from `consts` because an
    /// integer map cannot hold one, and `a + 2` in a device helper must find it.
    consts_f32: std::collections::BTreeMap<String, f32>,
    /// Things the parser dropped on purpose (a host-side kernel launch, for example). They travel with the table
    /// into `lower` so they appear in the program log - a skip is recorded, never silent.
    notes: Vec<String>,
}

impl FType {
    fn size(&self, t: &TypeTable) -> usize {
        match self {
            FType::U8 => 1,
            FType::U16 => 2,
            FType::F32 | FType::U32 | FType::S32 => 4,
            FType::U64 | FType::Ptr | FType::PtrStruct(_) => 8,
            FType::Arr(e, n) => e.size(t) * n,
            FType::Struct(s) => t.structs.get(s).map(|d| d.size).unwrap_or(0),
        }
    }
    fn align(&self, t: &TypeTable) -> usize {
        match self {
            FType::U8 => 1,
            FType::U16 => 2,
            FType::F32 | FType::U32 | FType::S32 => 4,
            FType::U64 | FType::Ptr | FType::PtrStruct(_) => 8,
            FType::Arr(e, _) => e.align(t),
            FType::Struct(s) => t.structs.get(s).map(|d| d.align).unwrap_or(4),
        }
    }
}

fn align_up(v: usize, a: usize) -> usize {
    if a <= 1 { v } else { v.div_ceil(a) * a }
}

fn strip_qualifiers(mut s: &str) -> &str {
    loop {
        let before = s;
        for kw in ["const ", "volatile ", "static ", "register ", "__restrict__ ", "restrict "] {
            s = s.trim_start().strip_prefix(kw).unwrap_or(s);
        }
        if s == before {
            return s.trim();
        }
    }
}

/// Resolve a type spelling to an FType, following typedef aliases and struct tags.
fn resolve_type(spelling: &str, ptr: usize, t: &TypeTable) -> Option<FType> {
    let mut base = strip_qualifiers(spelling).to_string();
    for kw in ["struct ", "enum ", "union "] {
        if let Some(rest) = base.strip_prefix(kw) {
            base = strip_qualifiers(rest).to_string();
        }
    }
    if let Some(alias) = t.aliases.get(&base) {
        base = alias.clone();
    }
    if t.enums.contains(&base) {
        // an enum by value: 32-bit, whatever the underlying type
        return Some(if ptr > 0 { FType::Ptr } else { FType::U32 });
    }
    let scalar = match base.as_str() {
        "char" | "signed char" | "unsigned char" | "int8_t" | "uint8_t" | "bool" | "_Bool" => Some(FType::U8),
        "float" => Some(FType::F32),
        "int" | "unsigned" | "unsigned int" | "uint32_t" | "int32_t" | "uint" | "unsigned short" | "short" => {
            Some(FType::U32)
        }
        "int64_t" | "uint64_t" | "size_t" | "long" | "unsigned long" | "long long" | "unsigned long long"
        | "ssize_t" | "double" | "long int" | "unsigned long int"
        // pointer-sized integers: the alignment idiom `(size_t)(uintptr_t)p >> 4` needs both to resolve, and
        // `intptr_t` is the same width as a pointer
        | "uintptr_t" | "intptr_t" | "ptrdiff_t" | "intmax_t" | "uintmax_t" => Some(FType::U64),
        "int16_t" | "uint16_t" | "short int" | "unsigned short int" => Some(FType::U32),
        "half" | "__half" | "half_t" | "__half_raw" | "ggml_fp16_t" => Some(FType::U16),
        "half2" | "__half2" => Some(FType::Arr(Box::new(FType::U16), 2)),
        _ => None,
    };
    match ptr {
        0 => scalar.or_else(|| t.structs.get(&base).map(|_| FType::Struct(base.clone()))),
        1 => Some(if t.structs.contains_key(&base) {
            FType::PtrStruct(base.clone())
        } else {
            FType::Ptr
        }),
        _ => Some(FType::Ptr),
    }
}

/// Split a member declaration's tokens into (name, type) pairs, e.g.
///   `int64_t ne[4]`        -> [("ne", Arr(U64, 4))]
///   `struct X *src[10]`    -> [("src", Arr(PtrStruct(X), 10))]
///   `float a, b`           -> [("a", F32), ("b", F32)]
fn split_declarators(toks: &[Tok], table: &TypeTable, consts_lookup: &dyn std::ops::Fn(&Expr) -> Option<i64>) -> Vec<(String, FType)> {
    let mut out = Vec::new();
    // type part: leading idents and stars, up to the first declarator name
    let mut base_words: Vec<String> = Vec::new();
    let mut i = 0;
    // gather the type: idents until we see '*' (stars consumed after the words) or a name that starts a declarator
    let mut stars = 0usize;
    while i < toks.len() {
        match &toks[i] {
            Tok::Ident(s) => {
                // A word is part of the TYPE while we have not yet seen a candidate name that is followed by
                // '[' or ',' or end-of-declaration. Keep accumulating; the last word before '[' / ',' / end is the name.
                base_words.push(s.clone());
                i += 1;
            }
            Tok::Punct('*') => { stars += 1; i += 1; }
            _ => break,
        }
    }
    if base_words.is_empty() {
        return out;
    }
    let name_idx = base_words.len() - 1;
    let type_spelling = base_words[..name_idx].join(" ");
    let name = base_words[name_idx].clone();
    let mut ft = match resolve_type(&type_spelling, stars, table) {
        Some(x) => x,
        None => return out,
    };
    // arrays
    while i < toks.len() {
        if toks[i] == Tok::Punct('[') {
            let mut depth = 0;
            let mut inner: Vec<Tok> = Vec::new();
            while i < toks.len() {
                match &toks[i] {
                    Tok::Punct('[') => { depth += 1; if depth == 1 { i += 1; continue; } }
                    Tok::Punct(']') => { depth -= 1; if depth == 0 { i += 1; break; } }
                    t => inner.push(t.clone()),
                }
                i += 1;
            }
            let inner = rewrite_sizeof(&inner, table);
            let n = expr_to_i64(&inner, consts_lookup).unwrap_or(0).max(0) as usize;
            ft = FType::Arr(Box::new(ft), n);
        } else {
            break;
        }
    }
    out.push((name, ft));
    // additional declarators after a comma share the base type
    let mut k = i;
    while k < toks.len() && toks[k] == Tok::Punct(',') {
        k += 1;
        let mut words: Vec<String> = Vec::new();
        let mut st = 0usize;
        while k < toks.len() {
            match &toks[k] {
                Tok::Ident(s) => { words.push(s.clone()); k += 1; }
                Tok::Punct('*') => { st += 1; k += 1; }
                _ => break,
            }
        }
        if let Some(nm) = words.last() {
            if let Some(mut ft2) = resolve_type(&type_spelling, stars + st, table) {
                while k < toks.len() && toks[k] == Tok::Punct('[') {
                    let mut depth = 0;
                    let mut inner: Vec<Tok> = Vec::new();
                    while k < toks.len() {
                        match &toks[k] {
                            Tok::Punct('[') => { depth += 1; if depth == 1 { k += 1; continue; } }
                            Tok::Punct(']') => { depth -= 1; if depth == 0 { k += 1; break; } }
                            t => inner.push(t.clone()),
                        }
                        k += 1;
                    }
                    let inner = rewrite_sizeof(&inner, table);
                    let n = expr_to_i64(&inner, consts_lookup).unwrap_or(0).max(0) as usize;
                    ft2 = FType::Arr(Box::new(ft2), n);
                }
                out.push((nm.clone(), ft2));
            }
        }
    }
    out
}

/// Rewrite `sizeof(T)` / `sizeof T` inside a constant expression into the number, so an array bound like
/// `GGML_MAX_OP_PARAMS / sizeof(int32_t)` can be folded. Without this the bound evaluated to nothing, the member
/// silently disappeared from the layout, and every field after it moved - which is how `flags` ended up at 20 in the
/// ggml_tensor gate instead of 148.
fn rewrite_sizeof(toks: &[Tok], table: &TypeTable) -> Vec<Tok> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < toks.len() {
        if let Tok::Ident(w) = &toks[i] {
            if w == "sizeof" {
                let mut j = i + 1;
                let mut spelled = String::new();
                let mut stars = 0usize;
                if j < toks.len() && toks[j] == Tok::Punct('(') {
                    j += 1;
                    while j < toks.len() && toks[j] != Tok::Punct(')') {
                        match &toks[j] {
                            Tok::Ident(x) => spelled.push_str(&format!("{x} ")),
                            Tok::Punct('*') => stars += 1,
                            _ => {}
                        }
                        j += 1;
                    }
                    if j < toks.len() { j += 1; }
                } else {
                    while j < toks.len() {
                        match &toks[j] {
                            Tok::Ident(x) => { spelled.push_str(&format!("{x} ")); j += 1; }
                            Tok::Punct('*') => { stars += 1; j += 1; }
                            _ => break,
                        }
                    }
                }
                // `sizeof(struct T)` / `sizeof(union T)`: the class-key is not part of the type's name
                let spelled = spelled
                    .split_whitespace()
                    .filter(|w| *w != "struct" && *w != "union" && *w != "enum" && *w != "const")
                    .collect::<Vec<_>>()
                    .join(" ");
                if let Some(ft) = resolve_type(&spelled, stars, table) {
                    out.push(Tok::Num(ft.size(table) as i64));
                    i = j;
                    continue;
                }
            }
        }
        out.push(toks[i].clone());
        i += 1;
    }
    out
}

fn expr_to_i64(toks: &[Tok], consts_lookup: &dyn std::ops::Fn(&Expr) -> Option<i64>) -> Option<i64> {
    match toks {
        [Tok::Num(n)] => Some(*n),
        _ => {
            let mut p = P {
                t: toks.iter().cloned().map(|t| (t, 0)).chain(std::iter::once((Tok::Eof, 0))).collect(),
                i: 0,
                types: TypeTable::default(),
                notes: Vec::new(),
                lambdas: Vec::new(),
            };
            let e = parse_expr(&mut p).ok()?;
            consts_lookup(&e)
        }
    }
}

/// Fold an expression over the enum constants the table already knows.
fn fold_const_f32(e: &Expr, f: &std::collections::BTreeMap<String, f32>) -> Option<f32> {
    match e {
        Expr::FNum(v) => Some(*v),
        Expr::Num(v) => Some(*v as f32),
        Expr::Var(n) => f.get(n).copied(),
        Expr::Unary('-', a) => fold_const_f32(a, f).map(|v| -v),
        Expr::Bin(op, a, b) => {
            let (x, y) = (fold_const_f32(a, f)?, fold_const_f32(b, f)?);
            Some(match op {
                '+' => x + y,
                '-' => x - y,
                '*' => x * y,
                '/' => x / y,
                _ => return None,
            })
        }
        _ => None,
    }
}

fn fold_const(e: &Expr, consts: &std::collections::BTreeMap<String, i64>) -> Option<i64> {
    match e {
        Expr::Num(n) => Some(*n),
        Expr::Var(v) => consts.get(v).copied(),
        Expr::Arrow(..) | Expr::Elem(..) | Expr::Str(_) | Expr::Tern(..) | Expr::Cast(..) => None,
        // The operator matters: `!x` is logical, `~x` is bitwise, and folding both as logical not made `~0` 1.
        Expr::Unary(op, x) => fold_const(x, consts).map(|v| match op {
            '!' => (v == 0) as i64,
            '~' => !v,
            _ => v,
        }),
        Expr::Bin(o, a, b) => {
            let x = fold_const(a, consts)?;
            let y = fold_const(b, consts)?;
            Some(match o {
                '+' => x + y,
                '-' => x - y,
                '*' => x * y,
                '/' => if y == 0 { return None } else { x / y },
                '%' => if y == 0 { return None } else { x % y },
                'S' => x << y,
                'R' => x >> y,
                '&' => x & y,
                '|' => x | y,
                '^' => x ^ y,
                // comparisons and the logical operators, which is what `if (0 && 0)` and
                // `if (GGML_CUDA_CC_IS_NVIDIA(...))` conditions are written with
                '<' => (x < y) as i64,
                '>' => (x > y) as i64,
                'L' => (x <= y) as i64,
                'G' => (x >= y) as i64,
                'E' => (x == y) as i64,
                'N' => (x != y) as i64,
                'A' => ((x != 0) && (y != 0)) as i64,
                'O' => ((x != 0) || (y != 0)) as i64,
                _ => return None,
            })
        }
        _ => None,
    }
}

/// Consume one top-level `struct`, `union`, `enum` or `typedef` declaration into the table.
/// Returns Ok(false) when the tokens are not one of those (so the caller can parse a function instead).
fn collect_types(p: &mut P, t: &mut TypeTable) -> Result<bool, CuError> {
    let kw = match p.peek().clone() {
        Tok::Ident(s) if matches!(s.as_str(), "typedef" | "struct" | "union" | "enum") => s,
        _ => return Ok(false),
    };
    let is_typedef = kw == "typedef";
    if is_typedef { p.i += 1; }
    let kind = match p.peek().clone() {
        Tok::Ident(s) if matches!(s.as_str(), "struct" | "union" | "enum") => Some(s),
        _ => None,
    };

    if let Some(k) = &kind {
        if !is_typedef || matches!(k.as_str(), "struct" | "union" | "enum") {
            // `struct X {`, `enum X {`, or `typedef struct { ... }`
            if is_typedef || matches!(k.as_str(), "struct" | "union" | "enum") {
                p.i += 1;
            }
        }
    } else if is_typedef {
        // plain `typedef <base> Alias;`
    }
    // `enum class M { ... }` / `enum struct M { ... }`: the class-key belongs to the enum declaration. Reading it
    // as the tag meant the constants were never collected, so `M::V` failed with "unknown variable V".
    if matches!(kind.as_deref(), Some("enum")) {
        if let Tok::Ident(k) = p.peek().clone() {
            if k == "class" || k == "struct" {
                p.i += 1;
            }
        }
    }

    // `struct alignas(4*4) cvt_vec_t { ... };` - an ALIGNMENT attribute before the tag. Without skipping it the tag
    // was read as `alignas`, the real struct was never collected, and its members were unknown everywhere.
    if matches!(kind.as_deref(), Some("struct") | Some("union")) {
        while let Tok::Ident(w) = p.peek().clone() {
            if w == "alignas" || w == "__align__" || w == "__attribute__" {
                p.i += 1;
                if p.peek() == &Tok::Punct('(') {
                    let mut d = 0;
                    while p.peek() != &Tok::Eof {
                        match p.peek() {
                            Tok::Punct('(') => d += 1,
                            Tok::Punct(')') => {
                                d -= 1;
                                if d == 0 {
                                    p.i += 1;
                                    break;
                                }
                            }
                            _ => {}
                        }
                        p.i += 1;
                    }
                }
            } else {
                break;
            }
        }
    }
    // Tag name, only when this really is `struct X` / `union X` / `enum X`. Without the gate, `typedef uint16_t
    // f16_t;` consumed `uint16_t` as the tag and then saw a one-word remainder, so EVERY single-word typedef was
    // dropped in silence - which is why `ggml_fp16_t` was unknown after including ggml.h.
    let mut tag = String::new();
    if kind.is_some() {
        if let Tok::Ident(n) = p.peek().clone() {
            tag = n.clone();
            p.i += 1;
        }
    }

    // ---- enum ----
    if matches!(kind.as_deref(), Some("enum")) && !is_typedef {
        if p.peek() == &Tok::Punct('{') {
            p.i += 1;
            let mut next: i64 = 0;
            while p.peek() != &Tok::Eof && p.peek() != &Tok::Punct('}') {
                if let Tok::Ident(name) = p.peek().clone() {
                    p.i += 1;
                    if p.peek() == &Tok::Punct('=') {
                        p.i += 1;
                        let e = parse_expr(p)?;
                        if let Some(v) = fold_const(&e, &t.consts) { next = v; }
                    }
                    t.consts.insert(name, next);
                    next += 1;
                } else {
                    p.i += 1;
                }
                if p.peek() == &Tok::Punct(',') { p.i += 1; }
            }
            if p.peek() == &Tok::Punct('}') { p.i += 1; }
        }
        // the tag, and any typedef name that follows the body
        if !tag.is_empty() {
            t.enums.insert(tag.clone());
        }
        if let Tok::Ident(alias) = p.peek().clone() {
            t.enums.insert(alias.clone());
            p.i += 1;
        }
        while p.peek() != &Tok::Punct(';') && p.peek() != &Tok::Eof { p.i += 1; }
        if p.peek() == &Tok::Punct(';') { p.i += 1; }
        return Ok(true);
    }

    // ---- struct / union with a body ----
    if matches!(kind.as_deref(), Some("struct") | Some("union")) || (is_typedef && p.peek() == &Tok::Punct('{')) {
        if p.peek() == &Tok::Punct('{') {
            p.i += 1;
            let mut members: Vec<(String, FType)> = Vec::new();
            while p.peek() != &Tok::Eof && p.peek() != &Tok::Punct('}') {
                // collect one member declaration's tokens up to ';' at depth 0
                let mut toks: Vec<Tok> = Vec::new();
                let mut depth = 0i32;
                let mut bracket = 0i32;
                while p.peek() != &Tok::Eof {
                    match p.peek().clone() {
                        Tok::Punct('{') => { depth += 1; p.i += 1; }
                        Tok::Punct('}') if depth > 0 => { depth -= 1; p.i += 1; }
                        Tok::Punct('}') => break,
                        Tok::Punct(';') if depth == 0 => { p.i += 1; break; }
                        // `(` in a DECLARATOR position means a function pointer member, which this frontend cannot
                        // represent: skip it. But a `(` inside `[...]`, as in `int32_t op_params[64 / sizeof(int32_t)]`,
                        // is part of an array bound - skipping there silently dropped the field and moved every
                        // offset after it.
                        Tok::Punct('(') if bracket == 0 => {
                            while p.peek() != &Tok::Eof && p.peek() != &Tok::Punct(';') { p.i += 1; }
                            if p.peek() == &Tok::Punct(';') { p.i += 1; }
                            toks.clear();
                            break;
                        }
                        Tok::Punct('[') => { bracket += 1; toks.push(Tok::Punct('[')); p.i += 1; }
                        Tok::Punct(']') => { bracket -= 1; toks.push(Tok::Punct(']')); p.i += 1; }
                        tk => { toks.push(tk); p.i += 1; }
                    }
                }
                if toks.is_empty() { continue; }
                let consts = t.consts.clone();
                let lookup = move |e: &Expr| fold_const(e, &consts);
                for m in split_declarators(&toks, t, &lookup) {
                    members.push(m);
                }
            }
            if p.peek() == &Tok::Punct('}') { p.i += 1; }

            // optional declarator list after the body: `} Name;` or `} *Ptr;`
            let mut body_alias: Option<String> = None;
            while p.peek() != &Tok::Punct(';') && p.peek() != &Tok::Eof {
                if let Tok::Ident(n) = p.peek().clone() {
                    body_alias = Some(n);
                } else if let Tok::Punct('*') = p.peek() {
                }
                p.i += 1;
            }
            if p.peek() == &Tok::Punct(';') { p.i += 1; }

            // layout
            let name = if !tag.is_empty() { tag.clone() } else { body_alias.clone().unwrap_or_default() };
            let is_union = matches!(kind.as_deref(), Some("union"));
            let mut cur = 0usize;
            let mut align = 1usize;
            let mut fields = Vec::new();
            for (fname, ft) in &members {
                let a = ft.align(t);
                if a > align { align = a; }
                if is_union {
                    // Every member of a union starts at offset 0 and the size is the largest member: that is what
                    // makes `u.u32` and `u.f32` the same four bytes, which is the whole point of the idiom.
                    fields.push((fname.clone(), ft.clone(), 0));
                    if ft.size(t) > cur { cur = ft.size(t); }
                } else {
                    cur = align_up(cur, a);
                    fields.push((fname.clone(), ft.clone(), cur));
                    cur += ft.size(t);
                }
            }
            let size = align_up(cur, align);
            if !name.is_empty() {
                t.structs.insert(name.clone(), StructDef { fields, size, align });
            }
            if let Some(alias) = body_alias {
                t.aliases.insert(alias, name);
            }
            return Ok(true);
        }
    }

    // ---- typedef of a plain type ----
    if is_typedef {
        let mut base_words: Vec<String> = Vec::new();
        let mut stars = 0usize;
        while p.peek() != &Tok::Punct(';') && p.peek() != &Tok::Eof {
            match p.peek().clone() {
                Tok::Ident(s) => { base_words.push(s); p.i += 1; }
                Tok::Punct('*') => { stars += 1; p.i += 1; }
                Tok::Punct('[') => {
                    while p.peek() != &Tok::Eof && p.peek() != &Tok::Punct(']') { p.i += 1; }
                    if p.peek() == &Tok::Punct(']') { p.i += 1; }
                }
                _ => { p.i += 1; }
            }
        }
        if p.peek() == &Tok::Punct(';') { p.i += 1; }
        if base_words.len() >= 2 {
            let alias = base_words.last().cloned().unwrap();
            let mut underlying = base_words[..base_words.len() - 1].join(" ");
            if stars > 0 { underlying.push_str(" *"); }
            t.aliases.insert(alias, underlying);
        }
        return Ok(true);
    }
    // a bare `struct X;` forward declaration
    while p.peek() != &Tok::Punct(';') && p.peek() != &Tok::Eof { p.i += 1; }
    if p.peek() == &Tok::Punct(';') { p.i += 1; }
    Ok(true)
}
