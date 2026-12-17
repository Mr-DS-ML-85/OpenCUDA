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
//!   sub.f32  a, b   -> d
//!   ld.global.u16 ptr -> h   (h is a u16 register; cvt.f32.f16 h -> f widens it)
//!   label NAME
//!   ret

use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ty {
    U32,
    S32,
    U64,
    F32,
    U16,
    /// A by-value aggregate parameter of N bytes (a CUDA vector type such as `uint3`). Its members are read from
    /// the parameter space with `ld.param` at their own offsets, so no register class has to hold "a struct".
    Bytes(u32),
}

impl Ty {
    fn parse(s: &str) -> Option<Ty> {
        match s {
            "u32" => Some(Ty::U32),
            "s32" => Some(Ty::S32),   // needed by dp4a: the sum of int8 products can be negative
            "u64" => Some(Ty::U64),
            "f32" => Some(Ty::F32),
            "u16" => Some(Ty::U16),
            _ => None,
        }
    }
    fn ptx(&self) -> &'static str {
        match self {
            Ty::U32 => "r",
            Ty::U64 => "rd",
            Ty::F32 => "f",
            Ty::U16 => "h",
            Ty::S32 => "s",   // its own class: .s32 registers, emitted as %s<n>
            Ty::Bytes(_) => "r",   // members are read into ordinary .b32 registers
        }
    }
}

#[derive(Debug, Clone)]
pub enum Instr {
    Tidx { dst: String },
    /// The components of the thread index, separately. `Tidx` is the composite only, so an isolated `blockIdx.x`
    /// had nothing to lower to and was refused. These make each component expressible.
    TidX { dst: String },
    /// The Y and Z components of the same three builtins: `blockIdx.y` is grid.y and must not be confused
    /// with the composite thread id.
    SpReg { name: String, dst: String },
    CtaidX { dst: String },
    NtidX { dst: String },
    Ctaid { dst: String },          // blockIdx.x alone
    CtaidY { dst: String },         // blockIdx.y alone (column blocking)
    CtaidZ { dst: String },         // blockIdx.z alone (batch dimension)
    Tid { dst: String },            // threadIdx.x alone
    MulWideR { a: String, b: String, dst: String },  // u32 * u32 -> u64
    MulU32 { a: String, b: String, dst: String },     // u32 * u32 -> u32
    SubU32 { a: String, b: String, dst: String },     // u32 - u32 -> u32
    ShrU32 { a: String, b: String, dst: String },     // >> (index decomposition)
    AndU32 { a: String, b: String, dst: String },     // &  (index decomposition)
    ZeroF32 { dst: String },
    TidY { dst: String },                          // threadIdx.y
    ShAddr { dst: String, name: String },          // address of a .shared array
    /// A frame in the LOCAL state space: `float temp[num_unroll];` with a runtime index. One declaration per
    /// array, at the top of the entry.
    LocalFrame { name: String, bytes: u32 },
    /// `cvta.local.u64` - the 64-bit address of a local frame.
    LocalAddr { dst: String, name: String },
    /// `ld.local.f32` / `ld.local.u32`
    LdLocal { ptr: String, dst: String, f32: bool },
    /// `st.local.f32` / `st.local.u32`
    StLocal { ptr: String, val: String, f32: bool },
    LdShared { ptr: String, dst: String },
    LdShared4 { ptr: String, dst: [String; 4] },   // 128-bit shared load
    LdGlobal4 { ptr: String, dst: [String; 4] },   // 128-bit global load
    StGlobal4 { ptr: String, val: [String; 4] },   // 128-bit global store
    StShared4 { ptr: String, val: [String; 4] },   // 128-bit shared store
    StShared { ptr: String, val: String },
    /// Shared-memory word access in the integer class. The float forms existed; these are the integer twins, added
    /// so `__shared__ int` is not a documented gap in a language that accepts `int`.
    LdSharedU32 { ptr: String, dst: String },
    StSharedU32 { ptr: String, val: String },
    /// Atomics. Every one returns the OLD value, as PTX does. The set is the whole of what CUDA's integer and
    /// float atomics need for reductions and lock-free updates: add (u32 and f32), exch, max, min, cas.
    AtomGlobalAddU32 { ptr: String, val: String, dst: String },
    AtomGlobalAddF32 { ptr: String, val: String, dst: String },
    AtomGlobalExchU32 { ptr: String, val: String, dst: String },
    AtomGlobalMaxU32 { ptr: String, val: String, dst: String },
    AtomGlobalMinU32 { ptr: String, val: String, dst: String },
    /// compare-and-swap: replaces `*ptr` with `val` when `*ptr == cmp`, returns the old value.
    AtomGlobalCasU32 { ptr: String, cmp: String, val: String, dst: String },
    BarSync,
    CmpGe { a: String, b: String, p: String },
    BranchIf { p: String, label: String },
    MulWide { src: String, imm: i64, dst: String },
    AddPtr { base: String, off: String, dst: String },
    /// Address of a module-level symbol: `mov.u64 %rd, symbol;`
    AddrOf { dst: String, symbol: String },
    LoadF32 { ptr: String, dst: String },
    StoreF32 { ptr: String, val: String },
    AddF32 { a: String, b: String, dst: String },
    MulF32 { a: String, b: String, dst: String },
    SubF32 { a: String, b: String, dst: String },
    LdGlobalU16 { ptr: String, dst: String },   // half-precision element load
    StGlobalU16 { ptr: String, val: String },   // half-precision element store
    /// `cvt.rn.f16.f32` - an f32 to half conversion. The destination is a .b16 register, which is why `Ty::U16`
    /// exists as its own class.
    CvtF16F32 { src: String, dst: String },
    /// `cvt.f32.f16` - the other direction.
    CvtF32F16 { src: String, dst: String },     // widen u16 half bits to f32
    LdGlobalU32 { ptr: String, dst: String },   // raw u32 word load (bit patterns)
    LdGlobalU64 { ptr: String, dst: String },   // 64-bit load: size_t / int64_t fields and pointers
    StU64 { ptr: String, val: String },
    CvtF32U32 { src: String, dst: String },     // u32 -> f32 numeric conversion
    CvtF32S32 { src: String, dst: String },     // s32 -> f32 numeric conversion (dp4a sums go negative)
    Dp4a { a: String, b: String, acc: String, dst: String },  // four int8 multiply-adds in one instruction
    // shfl.down a, delta -> dst : warp lane t reads lane t+delta. Whole-warp mask, inactive lanes pass through.
    // Without this, a reduction has to go through shared memory with bar.sync between steps; the CUDA Q4_K
    // kernel uses shfl and is 1.4x faster for exactly that reason.
    ShflDown { src: String, delta: u32, dst: String },
    ShflXor { src: String, delta: u32, dst: String },
    /// `shfl.sync.bfly.b32` with the lane mask in a REGISTER: upstream reduction loops pass `offset` as a variable.
    ShflXorV { src: String, delta: String, dst: String },   // butterfly: every lane sees the whole-warp result
    /// `redux.sync.add.s32` - a whole-warp sum in one instruction (sm_80 and later).
    ReduxAddS32 { src: String, dst: String },
    /// `shfl.up.b32` - a lane reads the value `delta` lanes BELOW it.
    ShflUp { src: String, delta: String, dst: String },
    AbsF32 { src: String, dst: String },
    MaxF32 { a: String, b: String, dst: String },
    /// `max.s32` - the signed integer form, which is a different instruction.
    MaxS32 { a: String, b: String, dst: String },
    MinS32 { a: String, b: String, dst: String },
    MinF32 { a: String, b: String, dst: String },
    MulHiU32 { a: String, b: String, dst: String },
    CvtRniS32 { src: String, dst: String },             // f32 -> s32, round to nearest (lrintf)
    SetF32 { dst: String, bits: u32 },                  // float literal as raw bits: no type punting needed
    DivF32 { a: String, b: String, dst: String },       // div.rn.f32, the same rounding CUDA's `/` uses
    DivU32 { a: String, b: String, dst: String },
    DivS32 { a: String, b: String, dst: String },
    RemU32 { a: String, b: String, dst: String },
    RemS32 { a: String, b: String, dst: String },
    /// `cvt.rzi.f32.f32` - float truncation toward zero. Needed to build the float remainder without going through
    /// an integer round trip, which would lose precision above 2^24.
    CvtRziF32 { src: String, dst: String },
    /// `cvt.u64.u32` - widen a 32-bit value for a 64-bit store. PTX will not accept a `.b32` operand in `st.u64`.
    CvtU64U32 { src: String, dst: String },
    /// `cvt.u32.u64 %r, %rd` - keep the low half of a 64-bit value.
    CvtU32U64 { src: String, dst: String },
    /// `mov.u64 %rd, 0;` - zero a 64-bit register (a 64-bit aggregate member).
    SetU64Imm { dst: String, imm: u64 },
    /// `mov.b64 %rd, %rd` - a 64-bit member copied between aggregates. `mov.u32 %r, %rd` is invalid PTX.
    MovU64 { dst: String, src: String },
    CmpGtF32 { a: String, b: String, p: String },
    ShflIdx { src: String, lane: String, dst: String },  // gather an arbitrary lane
    OrU32 { a: String, b: String, dst: String },
    XorU32 { a: String, b: String, dst: String },
    NotU32 { src: String, dst: String },
    /// `selp.b32 d, a, b, p` - select, which is how a predicate becomes the 0/1 value C gives a comparison used
    /// as an expression (`return a != b;`).
    SelpU32 { a: String, b: String, p: String, dst: String },
    /// `and.pred` / `or.pred`: how `a && b` and `a || b` combine two predicates without a branch.
    AndPred { a: String, b: String, p: String },
    OrPred { a: String, b: String, p: String },
    NotPred { src: String, dst: String },
    /// `mov.b32` - a pure bit copy between register classes. This is how a union member is read as the other type.
    MovBits { dst: String, src: String },
    /// `ld.param.u32 d, [name+off]` - one member of a by-value aggregate parameter.
    LdParamMember { sym: String, offset: u32, dst: String },
    /// `mov.b64 {lo,hi}, src` - splitting one 64-bit register into its two halves. An 8-byte aggregate returned by
    /// value lives in one `%rd`, and `.y` of it is the HIGH half; returning the whole register as a 32-bit value
    /// (which is what this frontend did until now) silently reads the wrong half.
    SplitU64 { src: String, lo: String, hi: String },
    /// `mov.b64 dst, {lo,hi}` - packing two 32-bit values into one 64-bit register, which is how a two-member
    /// aggregate (`uint2`, `float2`) travels in one register.
    JoinU64 { dst: String, lo: String, hi: String },
    /// `cvt.<mode>.f32.f32` - round toward -inf, +inf, zero or nearest, which is floorf/ceilf/truncf/rintf.
    CvtRoundF32 { mode: String, src: String, dst: String },
    SqrtF32 { src: String, dst: String },
    /// `sin.approx.f32` - one instruction, valid on every target we emit for (sm_35 and sm_80).
    SinF32 { src: String, dst: String },
    /// `cos.approx.f32`
    CosF32 { src: String, dst: String },
    /// Base-2 exponential and logarithm. `expf` and `logf` are built from them, which is what CUDA's own
    /// implementations do: expf(x) = ex2(x*log2(e)), logf(x) = lg2(x)*ln(2).
    Ex2F32 { src: String, dst: String },
    Lg2F32 { src: String, dst: String },
    ShlU32 { a: String, b: String, dst: String },
    /// `vote.ballot.b32` - the lane mask of a predicate across the warp (__ballot_sync).
    VoteBallot { pred: String, dst: String },
    Label(String),
    Ret,
    // --- v2 additions: enough control flow for a persistent kernel ---------
    SetImm { dst: String, imm: u32 },
    /// A float literal. Carried as raw bits, not as a decimal string, because the PTX form is `0fXXXXXXXX` -
    /// hexadecimal - and re-parsing a decimal every time is a place for the value to change on the way.
    SetFImm { dst: String, bits: u32 },
    MovU32 { dst: String, src: String },
    /// Float register move. `MovU32` picks its mnemonic from the destination class and emits `mov.u32` for
    /// everything that is not `%rd`, which is invalid PTX for an `%f` destination.
    MovF32 { dst: String, src: String },
    AddU32 { a: String, b: String, dst: String },
    CmpLt { a: String, b: String, p: String },
    CmpNe { a: String, b: String, p: String },
    CmpEq { a: String, b: String, p: String },
    LdVolatile { ptr: String, dst: String },
    StU32 { ptr: String, val: String },
    Branch { label: String },
    BranchUnless { p: String, label: String },
}

#[derive(Debug, Default)]
pub struct SharedDecl { pub name: String, pub bytes: u32 }

impl Default for Program {
    fn default() -> Self {
        Program {
            more: Vec::new(),
            arch: "sm_80".to_string(),
            entry: String::new(),
            params: Vec::new(),
            regs: Vec::new(),
            preds: Vec::new(),
            notes: Vec::new(),
            data: Vec::new(),
            shared: Vec::new(),
            body: Vec::new(),
        }
    }
}

pub struct Program {
    pub arch: String,
    pub entry: String,
    pub params: Vec<(String, Ty)>,
    pub regs: Vec<(String, Ty)>,
    pub preds: Vec<String>,
    pub shared: Vec<SharedDecl>,
    /// Things the frontend did that a caller should know about: a template parameter bound to 0, a declaration
    /// skipped, a system include dropped. Not errors - a boundary made audible.
    pub notes: Vec<String>,
    /// Constant bytes in the module's global space: (symbol, bytes). A string literal needs somewhere to live, and
    /// this is that somewhere - the ISA has no immediate for an address.
    pub data: Vec<(String, Vec<u8>)>,
    pub body: Vec<Instr>,
    /// Additional kernels of the same translation unit. A `__global__` is one entry point, and a module may hold
    /// several; each is kept as a whole Program so the register allocation and the emitter stay exactly as they
    /// are, and `to_ptx` splices the entry blocks into one module.
    pub more: Vec<Program>,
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

fn strip_comment(line: &str) -> &str {
    // '#' and ';' both start a comment; PTX uses ';' at line ends and users copy
    // that habit into .otx, so accept it rather than silently failing to parse.
    let mut cut = line.len();
    for (i, c) in line.char_indices() {
        if c == '#' || c == ';' {
            cut = i;
            break;
        }
    }
    &line[..cut]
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
            // `.shared <name> <bytes>` — one shared array per line
            if let Some(d) = rest.strip_prefix("shared ") {
                let mut it = d.split_whitespace();
                let name = it.next().ok_or(ParseError { line: ln, msg: "shared name".into() })?.to_string();
                let bytes: u32 = it.next().and_then(|b| b.parse().ok())
                    .ok_or(ParseError { line: ln, msg: "shared size".into() })?;
                p.shared.push(SharedDecl { name, bytes });
                continue;
            }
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
            "tid.x" => { Instr::TidX { dst: dst(&rhs)? } }
            "spreg" => {
                need(1)?;
                Instr::SpReg { name: args[0].clone(), dst: dst(&rhs)? }
            }
            "ctaid.x" => { Instr::CtaidX { dst: dst(&rhs)? } }
            "ntid.x" => { Instr::NtidX { dst: dst(&rhs)? } }
            "tidx" => { need(0)?; Instr::Tidx { dst: dst(&rhs)? } }
            "ctaid.x" | "ctaid" => { need(0)?; Instr::Ctaid { dst: dst(&rhs)? } }
            "ctaid.y" => { need(0)?; Instr::CtaidY { dst: dst(&rhs)? } }
            "ctaid.z" => { need(0)?; Instr::CtaidZ { dst: dst(&rhs)? } }
            "tid.x" | "tid" => { need(0)?; Instr::Tid { dst: dst(&rhs)? } }
            "shr.u32" => {
                need(2)?;
                Instr::ShrU32 { a: args[0].clone(), b: args[1].clone(), dst: dst(&rhs)? }
            }
            "and.u32" => {
                need(2)?;
                Instr::AndU32 { a: args[0].clone(), b: args[1].clone(), dst: dst(&rhs)? }
            }
            "sub.u32" => {
                need(2)?;
                Instr::SubU32 { a: args[0].clone(), b: args[1].clone(), dst: dst(&rhs)? }
            }
            "mul.u32" => {
                need(2)?;
                Instr::MulU32 { a: args[0].clone(), b: args[1].clone(), dst: dst(&rhs)? }
            }
            "mul.wide.r" => {
                need(2)?;
                Instr::MulWideR { a: args[0].clone(), b: args[1].clone(), dst: dst(&rhs)? }
            }
            "zero.f32" => { need(0)?; Instr::ZeroF32 { dst: dst(&rhs)? } }
            "tid.y" => { need(0)?; Instr::TidY { dst: dst(&rhs)? } }
            "bar.sync" => Instr::BarSync,
            "shared.addr" => {
                need(1)?;
                Instr::ShAddr { dst: dst(&rhs)?, name: args[0].clone() }
            }
            "atom.global.add.f32" => { need(2)?; Instr::AtomGlobalAddF32 { ptr: args[0].clone(), val: args[1].clone(), dst: dst(&rhs)? } }
            "atom.global.exch.b32" => { need(2)?; Instr::AtomGlobalExchU32 { ptr: args[0].clone(), val: args[1].clone(), dst: dst(&rhs)? } }
            "atom.global.max.u32" => { need(2)?; Instr::AtomGlobalMaxU32 { ptr: args[0].clone(), val: args[1].clone(), dst: dst(&rhs)? } }
            "atom.global.min.u32" => { need(2)?; Instr::AtomGlobalMinU32 { ptr: args[0].clone(), val: args[1].clone(), dst: dst(&rhs)? } }
            "atom.global.cas.b32" => {
                need(3)?;
                Instr::AtomGlobalCasU32 { ptr: args[0].clone(), cmp: args[1].clone(), val: args[2].clone(), dst: dst(&rhs)? }
            }
            "atom.global.add.u32" => {
                need(2)?;
                Instr::AtomGlobalAddU32 { ptr: args[0].clone(), val: args[1].clone(), dst: dst(&rhs)? }
            }
            "ld.shared.u32" => { need(1)?; Instr::LdSharedU32 { ptr: args[0].clone(), dst: dst(&rhs)? } }
            "st.shared.u32" => { need(2)?; Instr::StSharedU32 { ptr: args[0].clone(), val: args[1].clone() } }
            "ld.shared" => {
                need(1)?;
                Instr::LdShared { ptr: args[0].clone(), dst: dst(&rhs)? }
            }
            "ld.shared.v4" | "st.shared.v4" | "ld.global.v4" | "st.global.v4" => {
                need(1)?;
                // four comma-separated destinations on the right-hand side
                // Two spellings: `ld.shared.v4 ptr -> a,b,c,d` (values come out) and
                // `st.shared.v4 ptr, a, b, c, d` (values go in, so they are operands).
                let rhs_s = match &rhs {
                    Some(r) => r.clone(),
                    None => args[1..].join(","),
                };
                let names: Vec<String> = rhs_s
                    .split(',')
                    .map(|x| x.trim().to_string())
                    .filter(|x| !x.is_empty())
                    .collect();
                if names.len() != 4 {
                    return Err(ParseError { line: ln, msg: "v4 form needs 4 registers".into() });
                }
                let regs: [String; 4] = [names[0].clone(), names[1].clone(), names[2].clone(), names[3].clone()];
                match op {
                    "ld.shared.v4" => Instr::LdShared4 { ptr: args[0].clone(), dst: regs },
                    "st.shared.v4" => Instr::StShared4 { ptr: args[0].clone(), val: regs },
                    "ld.global.v4" => Instr::LdGlobal4 { ptr: args[0].clone(), dst: regs },
                    _ => Instr::StGlobal4 { ptr: args[0].clone(), val: regs },
                }
            }
            "st.shared" => {
                need(2)?;
                Instr::StShared { ptr: args[0].clone(), val: args[1].clone() }
            }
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
            "addr.of" => { need(1)?; Instr::AddrOf { dst: dst(&rhs)?, symbol: format!("{:?}", args[0]) } }
            "add.ptr" => { need(2)?; Instr::AddPtr { base: args[0].clone(), off: args[1].clone(), dst: dst(&rhs)? } }
            "load.f32" => { need(1)?; Instr::LoadF32 { ptr: args[0].clone(), dst: dst(&rhs)? } }
            "store.f32" => { need(2)?; Instr::StoreF32 { ptr: args[0].clone(), val: args[1].clone() } }
            "add.f32" => { need(2)?; Instr::AddF32 { a: args[0].clone(), b: args[1].clone(), dst: dst(&rhs)? } }
            "mul.f32" => { need(2)?; Instr::MulF32 { a: args[0].clone(), b: args[1].clone(), dst: dst(&rhs)? } }
            "sub.f32" => { need(2)?; Instr::SubF32 { a: args[0].clone(), b: args[1].clone(), dst: dst(&rhs)? } }
            "ld.global.u16" => { need(1)?; Instr::LdGlobalU16 { ptr: args[0].clone(), dst: dst(&rhs)? } }
            "cvt.f32.f16" => { need(1)?; Instr::CvtF32F16 { src: args[0].clone(), dst: dst(&rhs)? } }
            "ld.global.u64" => { need(1)?; Instr::LdGlobalU64 { ptr: args[0].clone(), dst: dst(&rhs)? } }
            "st.u64" => { need(2)?; Instr::StU64 { ptr: args[0].clone(), val: args[1].clone() } }
            "ld.global.u32" => { need(1)?; Instr::LdGlobalU32 { ptr: args[0].clone(), dst: dst(&rhs)? } }
            "cvt.f32.u32" => { need(1)?; Instr::CvtF32U32 { src: args[0].clone(), dst: dst(&rhs)? } }
            "cvt.rmi.f32.f32" | "cvt.rpi.f32.f32" | "cvt.rzi.f32.f32" | "cvt.rni.f32.f32" => {
                need(1)?;
                let mode = lhs.trim_start_matches("cvt.").trim_end_matches(".f32.f32").to_string();
                Instr::CvtRoundF32 { mode, src: args[0].clone(), dst: dst(&rhs)? }
            }
            "sqrt.rn.f32" => { need(1)?; Instr::SqrtF32 { src: args[0].clone(), dst: dst(&rhs)? } }
            "sin.approx.f32" => { need(1)?; Instr::SinF32 { src: args[0].clone(), dst: dst(&rhs)? } }
            "cos.approx.f32" => { need(1)?; Instr::CosF32 { src: args[0].clone(), dst: dst(&rhs)? } }
            "ex2.approx.f32" => { need(1)?; Instr::Ex2F32 { src: args[0].clone(), dst: dst(&rhs)? } }
            "lg2.approx.f32" => { need(1)?; Instr::Lg2F32 { src: args[0].clone(), dst: dst(&rhs)? } }
            "and.pred" => { need(2)?; Instr::AndPred { a: args[0].clone(), b: args[1].clone(), p: dst(&rhs)? } }
            "shfl.sync.bfly.b32" => {
                // (dst, src, delta, clamp, mask) - the clamp and member mask are fixed by the 32-lane warp
                if args.len() != 3 { need(3)?; }
                Instr::ShflXorV { src: args[1].clone(), delta: args[2].clone(), dst: dst(&rhs)? }
            }
            "ld.param.member" => {
                need(2)?;
                Instr::LdParamMember { sym: args[0].clone(), offset: args[1].parse().unwrap_or(0), dst: dst(&rhs)? }
            }
            "mov.b64.join" => { need(2)?; Instr::JoinU64 { dst: dst(&rhs)?, lo: args[0].clone(), hi: args[1].clone() } }
            "mov.b64.split" => { need(1)?; Instr::SplitU64 { src: args[0].clone(), lo: args[1].clone(), hi: args[2].clone() } }
            "mov.b32" => { need(1)?; Instr::MovBits { dst: dst(&rhs)?, src: args[0].clone() } }
            "not.pred" => { need(1)?; Instr::NotPred { src: args[0].clone(), dst: dst(&rhs)? } }
            "or.pred" => { need(2)?; Instr::OrPred { a: args[0].clone(), b: args[1].clone(), p: dst(&rhs)? } }
            "selp.b32" => { need(3)?; Instr::SelpU32 { a: args[0].clone(), b: args[1].clone(), p: args[2].clone(), dst: dst(&rhs)? } }
            "not.b32" => { need(1)?; Instr::NotU32 { src: args[0].clone(), dst: dst(&rhs)? } }
            "xor.b32" => { need(2)?; Instr::XorU32 { a: args[0].clone(), b: args[1].clone(), dst: dst(&rhs)? } }
            "shl.b32" => { need(2)?; Instr::ShlU32 { a: args[0].clone(), b: args[1].clone(), dst: dst(&rhs)? } }
            "vote.ballot" => { need(1)?; Instr::VoteBallot { pred: args[0].clone(), dst: dst(&rhs)? } }
            "or.u32" => { need(2)?; Instr::OrU32 { a: args[0].clone(), b: args[1].clone(), dst: dst(&rhs)? } }
            // dp4a a, b, acc -> dst  :  dst = acc + sum of four int8 products (PTX dp4a)
            "dp4a" => {
                need(3)?;
                Instr::Dp4a { a: args[0].clone(), b: args[1].clone(), acc: args[2].clone(), dst: dst(&rhs)? }
            }
            "cvt.f32.s32" => { need(1)?; Instr::CvtF32S32 { src: args[0].clone(), dst: dst(&rhs)? } }
            "shfl.xor" => {
                need(2)?;
                let delta: u32 = args[1]
                    .parse()
                    .map_err(|_| ParseError { line: ln, msg: "shfl.xor: delta must be a u32 literal".into() })?;
                if !delta.is_power_of_two() || delta > 16 {
                    return Err(ParseError { line: ln, msg: "shfl.xor: delta must be 1, 2, 4, 8 or 16".into() });
                }
                Instr::ShflXor { src: args[0].clone(), delta, dst: dst(&rhs)? }
            }
            "mul.hi.u32" => { need(2)?; Instr::MulHiU32 { a: args[0].clone(), b: args[1].clone(), dst: dst(&rhs)? } }
            "min.f32" => { need(2)?; Instr::MinF32 { a: args[0].clone(), b: args[1].clone(), dst: dst(&rhs)? } }
            "max.f32" => { need(2)?; Instr::MaxF32 { a: args[0].clone(), b: args[1].clone(), dst: dst(&rhs)? } }
            "max.s32" => { need(2)?; Instr::MaxS32 { a: args[0].clone(), b: args[1].clone(), dst: dst(&rhs)? } }
            "min.s32" => { need(2)?; Instr::MinS32 { a: args[0].clone(), b: args[1].clone(), dst: dst(&rhs)? } }
            "cvt.rni.s32.f32" => { need(1)?; Instr::CvtRniS32 { src: args[0].clone(), dst: dst(&rhs)? } }
            "div.u32" => { need(2)?; Instr::DivU32 { a: args[0].clone(), b: args[1].clone(), dst: dst(&rhs)? } }
            "div.s32" => { need(2)?; Instr::DivS32 { a: args[0].clone(), b: args[1].clone(), dst: dst(&rhs)? } }
            "rem.u32" => { need(2)?; Instr::RemU32 { a: args[0].clone(), b: args[1].clone(), dst: dst(&rhs)? } }
            "rem.s32" => { need(2)?; Instr::RemS32 { a: args[0].clone(), b: args[1].clone(), dst: dst(&rhs)? } }
            "cvt.rzi.f32.f32" => { need(1)?; Instr::CvtRziF32 { src: args[0].clone(), dst: dst(&rhs)? } }
            "cvt.u64.u32" => { need(1)?; Instr::CvtU64U32 { src: args[0].clone(), dst: dst(&rhs)? } }
            "div.f32" => { need(2)?; Instr::DivF32 { a: args[0].clone(), b: args[1].clone(), dst: dst(&rhs)? } }
            "cmp.gt.f32" => { need(2)?; Instr::CmpGtF32 { a: args[0].clone(), b: args[1].clone(), p: dst(&rhs)? } }
            "shfl.idx" => { need(2)?; Instr::ShflIdx { src: args[0].clone(), lane: args[1].clone(), dst: dst(&rhs)? } }
            "setf" => {
                need(1)?;
                // A decimal literal, converted here so the .otx file needs no type punting and no hex.
                let v: f32 = args[0]
                    .parse()
                    .map_err(|_| ParseError { line: ln, msg: "setf: needs a decimal float literal".into() })?;
                Instr::SetF32 { dst: dst(&rhs)?, bits: v.to_bits() }
            }
            "shfl.down" => {
                need(2)?;
                let delta: u32 = args[1]
                    .parse()
                    .map_err(|_| ParseError { line: ln, msg: "shfl.down: delta must be a u32 literal".into() })?;
                if !delta.is_power_of_two() || delta > 16 {
                    return Err(ParseError { line: ln, msg: "shfl.down: delta must be 1, 2, 4, 8 or 16".into() });
                }
                Instr::ShflDown { src: args[0].clone(), delta, dst: dst(&rhs)? }
            }
            "label" => { need(1)?; Instr::Label(args[0].clone()) }
            "ret" => Instr::Ret,
            "set.imm" => {
                need(1)?;
                let imm: u32 = args[0]
                    .parse()
                    .map_err(|_| ParseError { line: ln, msg: "immediate must be u32".into() })?;
                Instr::SetImm { dst: dst(&rhs)?, imm }
            }
            "mov.f32" => { need(1)?; Instr::MovF32 { dst: dst(&rhs)?, src: args[0].clone() } }
            "mov.u32" => { need(1)?; Instr::MovU32 { dst: dst(&rhs)?, src: args[0].clone() } }
            "add.u32" => { need(2)?; Instr::AddU32 { a: args[0].clone(), b: args[1].clone(), dst: dst(&rhs)? } }
            "cmp.lt" => { need(2)?; Instr::CmpLt { a: args[0].clone(), b: args[1].clone(), p: dst(&rhs)? } }
            "cmp.ne" => { need(2)?; Instr::CmpNe { a: args[0].clone(), b: args[1].clone(), p: dst(&rhs)? } }
            "cmp.eq" => { need(2)?; Instr::CmpEq { a: args[0].clone(), b: args[1].clone(), p: dst(&rhs)? } }
            "ld.volatile" => { need(1)?; Instr::LdVolatile { ptr: args[0].clone(), dst: dst(&rhs)? } }
            "st.u32" => { need(2)?; Instr::StU32 { ptr: args[0].clone(), val: args[1].clone() } }
            "branch" => { need(1)?; Instr::Branch { label: args[0].clone() } }
            "branch.unless" => { need(2)?; Instr::BranchUnless { p: args[0].clone(), label: args[1].clone() } }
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
    check_labels(&p.body)?;
    Ok(p)
}

/// Every branch must target a label the body actually defines.
///
/// Without this a kernel that branches to a label its author deleted still compiles and
/// still emits PTX. The failure then surfaces much later as an opaque loader error - in one
/// case `cuModuleGetFunction` returning NOT_FOUND for a symbol that was present in the PTX,
/// which cost hours to trace back to a missing `label kdone` (spec/oc-0017 §34).
///
/// The project ships no NVIDIA toolchain, so this check has to exist here rather than being
/// delegated to `ptxas`.
fn check_labels(body: &[Instr]) -> Result<(), ParseError> {
    use std::collections::HashSet;
    let defined: HashSet<&str> = body
        .iter()
        .filter_map(|i| match i {
            Instr::Label(name) => Some(name.as_str()),
            _ => None,
        })
        .collect();
    for ins in body {
        let target = match ins {
            Instr::Branch { label } => Some(label),
            Instr::BranchIf { label, .. } => Some(label),
            Instr::BranchUnless { label, .. } => Some(label),
            _ => None,
        };
        if let Some(t) = target {
            if !defined.contains(t.as_str()) {
                return Err(ParseError {
                    line: 0,
                    msg: format!("branch to undefined label `{t}`"),
                });
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// PTX backend
// ---------------------------------------------------------------------------
fn ptx_ty(t: Ty) -> &'static str {
    match t {
        Ty::U32 => "u32",
        Ty::S32 => "s32",
        Ty::U64 => "u64",
        Ty::F32 => "f32",
        Ty::U16 => "u16",
        Ty::Bytes(_) => "b8",
    }
}

/// Translate a parsed `.otx` program into PTX text.
/// The numeric architecture from `sm_XX`, for the handful of instructions whose mnemonic depends on it.
fn p_arch_sm(p: &Program) -> u32 {
    p.arch.trim_start_matches("sm_").parse().unwrap_or(0)
}

pub fn to_ptx(p: &Program) -> String {
    // One module, several entry points: emit the first program in full, then splice in the entry block of each
    // kernel that follows. Everything a later entry needs - its `.param` list and its `.reg` declarations - is
    // inside its own `.entry` block, so a splice is valid PTX rather than a concatenation of modules.
    let mut text = to_ptx_one(p);
    for extra in &p.more {
        let e = to_ptx_one(extra);
        if let Some(k) = e.find(".visible .entry") {
            if let Some(tail) = text.trim_end().strip_suffix('}') {
                text = format!("{tail}}}\n{}\n", &e[k..]);
            }
        }
    }
    text
}

fn to_ptx_one(p: &Program) -> String {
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
    s.push_str(&format!(".version {}\n", crate::ptx_version_for(&p.arch)));
    s.push_str(&format!(".target {}\n", p.arch));
    s.push_str(".address_size 64\n\n");

    // entry signature
    // Constant data goes before the entry: a string literal needs bytes somewhere in the module, and this is where
    // they live. Emitted as `.global` so a kernel can take its address.
    for (sym, bytes) in &p.data {
        s.push_str(&format!(".visible .global .align 1 .b8 {}[{}] = {{", sym, bytes.len()));
        let list: Vec<String> = bytes.iter().map(|b| b.to_string()).collect();
        s.push_str(&list.join(", "));
        s.push_str("};\n");
    }
    // `extern __shared__ T x[];` - dynamic shared memory. The size is the launch's, so the symbol is declared
    // EXTERN and only its address is used. Without the declaration the module fails to load (218).
    for sh in &p.shared {
        if sh.bytes == 0 {
            s.push_str(&format!(".extern .shared .align 16 .b8 {}[];\n", sh.name));
        }
    }
    s.push_str(&format!(".visible .entry {}(", p.entry));
    for (i, (n, t)) in p.params.iter().enumerate() {
        if i > 0 {
            s.push_str(",");
        }
        match t {
            // a by-value aggregate gets its own aligned byte block in the parameter space
            Ty::Bytes(k) => s.push_str(&format!("\n\t.param .align 4 .b8 {}[{}]", n, k)),
            _ => s.push_str(&format!("\n\t.param .{} {}", ptx_ty(*t), n)),
        }
    }
    s.push_str("\n)\n{\n");
    // shared memory declarations live inside the entry body
    for sh in &p.shared {
        // A ZERO-LENGTH `.shared` array is invalid PTX (`smem[0]` fails the whole module with 218). That is exactly
        // the `extern __shared__ T x[];` case: the storage is the launch's dynamic shared size, so the symbol is
        // declared by the runtime and only its address is used here.
        if sh.bytes == 0 {
            // dynamic shared memory: the symbol exists but its size comes from the launch, so it is declared
            // EXTERN at module scope (`.extern .shared`) rather than sized here
            continue;
        }
        s.push_str(&format!("\t.shared .align 16 .b8 {}[{}];\n", sh.name, sh.bytes));
    }
    // A local frame is declared INSIDE the entry body, with the other declarations: module scope made `cvta.local`
    // produce an address the runtime rejected (CUDA error 700, illegal address). Function scope is the form the
    // driver accepts.
    for ins in &p.body {
        if let Instr::LocalFrame { name, bytes } = ins {
            s.push_str(&format!("\t.local .align 4 .b8 {}[{}];\n", name, bytes));
        }
    }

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
            "h" => "b16",
            // dp4a and cvt.f32.s32 need a SIGNED register: handing them a generic .b32 is rejected by the
            // driver's JIT, and the failure surfaces only as "module load failed".
            "s" => "s32",
            _ => "b32",
        };
        s.push_str(&format!("\t.reg .{}\t%{}<{}>;\n", ty, k, n));
    }
    s.push('\n');

    // load params into their registers
    for (n, t) in &p.params {
        if matches!(t, Ty::Bytes(_)) {
            continue;
        }
        let reg = r(n);
        s.push_str(&format!("\tld.param.{}\t{}, [{}];\n", ptx_ty(*t), reg, n));
    }
    if !p.params.is_empty() {
        s.push('\n');
    }

    for ins in &p.body {
        match ins {
            Instr::CtaidZ { dst } => {
                s.push_str(&format!("\tmov.u32\t{}, %ctaid.z;\n", r(dst)));
            }
            Instr::CtaidY { dst } => {
                s.push_str(&format!("\tmov.u32\t{}, %ctaid.y;\n", r(dst)));
            }
            Instr::Ctaid { dst } => {
                s.push_str(&format!("\tmov.u32\t{}, %ctaid.x;\n", r(dst)));
            }
            Instr::Tid { dst } => {
                s.push_str(&format!("\tmov.u32\t{}, %tid.x;\n", r(dst)));
            }
            Instr::ShrU32 { a, b, dst } => {
                s.push_str(&format!("\tshr.u32\t{}, {}, {};\n", r(dst), r(a), r(b)));
            }
            Instr::AndU32 { a, b, dst } => {
                s.push_str(&format!("\tand.b32\t{}, {}, {};\n", r(dst), r(a), r(b)));
            }
            Instr::SubU32 { a, b, dst } => {
                s.push_str(&format!("\tsub.s32\t{}, {}, {};\n", r(dst), r(a), r(b)));
            }
            Instr::MulU32 { a, b, dst } => {
                s.push_str(&format!("\tmul.lo.u32\t{}, {}, {};\n", r(dst), r(a), r(b)));
            }
            Instr::MulWideR { a, b, dst } => {
                s.push_str(&format!("\tmul.wide.u32\t{}, {}, {};\n", r(dst), r(a), r(b)));
            }
            Instr::TidY { dst } => {
                s.push_str(&format!("\tmov.u32\t{}, %tid.y;\n", r(dst)));
            }
            Instr::ShAddr { dst, name } => {
                // A shared address is a 32-bit offset within the block's window. The first version of this emitted
                // `mov.u64 %r, s;` - a 64-bit move into a .b32 register - and the JIT rejected the whole module with
                // 218 INVALID_PTX. The instruction is right; the width was wrong.
                s.push_str(&format!("\tmov.u32\t{}, {};\n", r(dst), name));
            }
            Instr::LdGlobal4 { ptr, dst } => {
                s.push_str(&format!("\tld.global.v4.f32\t{{{}, {}, {}, {}}}, [{}];\n",
                    r(&dst[0]), r(&dst[1]), r(&dst[2]), r(&dst[3]), r(ptr)));
            }
            Instr::StGlobal4 { ptr, val } => {
                s.push_str(&format!("\tst.global.v4.f32\t[{}], {{{}, {}, {}, {}}};\n",
                    r(ptr), r(&val[0]), r(&val[1]), r(&val[2]), r(&val[3])));
            }
            Instr::LdShared4 { ptr, dst } => {
                s.push_str(&format!("\tld.shared.v4.f32\t{{{}, {}, {}, {}}}, [{}];\n",
                    r(&dst[0]), r(&dst[1]), r(&dst[2]), r(&dst[3]), r(ptr)));
            }
            Instr::StShared4 { ptr, val } => {
                s.push_str(&format!("\tst.shared.v4.f32\t[{}], {{{}, {}, {}, {}}};\n",
                    r(ptr), r(&val[0]), r(&val[1]), r(&val[2]), r(&val[3])));
            }
            Instr::LdShared { ptr, dst } => {
                s.push_str(&format!("\tld.shared.f32\t{}, [{}];\n", r(dst), r(ptr)));
            }
            Instr::StShared { ptr, val } => {
                s.push_str(&format!("\tst.shared.f32\t[{}], {};\n", r(ptr), r(val)));
            }
            Instr::LdSharedU32 { ptr, dst } => {
                s.push_str(&format!("\tld.shared.u32\t{}, [{}];\n", r(dst), r(ptr)));
            }
            Instr::StSharedU32 { ptr, val } => {
                s.push_str(&format!("\tst.shared.u32\t[{}], {};\n", r(ptr), r(val)));
            }
            Instr::AtomGlobalAddU32 { ptr, val, dst } => {
                // The destination receives the OLD value: PTX atom semantics. A caller that ignores it is fine; one
                // that expects the new value would be silently wrong, so it is documented here and in the spec.
                s.push_str(&format!("\tatom.global.add.u32\t{}, [{}], {};\n", r(dst), r(ptr), r(val)));
            }
            Instr::AtomGlobalAddF32 { ptr, val, dst } => {
                s.push_str(&format!("\tatom.global.add.f32\t{}, [{}], {};\n", r(dst), r(ptr), r(val)));
            }
            Instr::AtomGlobalExchU32 { ptr, val, dst } => {
                s.push_str(&format!("\tatom.global.exch.b32\t{}, [{}], {};\n", r(dst), r(ptr), r(val)));
            }
            Instr::AtomGlobalMaxU32 { ptr, val, dst } => {
                s.push_str(&format!("\tatom.global.max.u32\t{}, [{}], {};\n", r(dst), r(ptr), r(val)));
            }
            Instr::AtomGlobalMinU32 { ptr, val, dst } => {
                s.push_str(&format!("\tatom.global.min.u32\t{}, [{}], {};\n", r(dst), r(ptr), r(val)));
            }
            Instr::AtomGlobalCasU32 { ptr, cmp, val, dst } => {
                s.push_str(&format!("\tatom.global.cas.b32\t{}, [{}], {}, {};\n", r(dst), r(ptr), r(cmp), r(val)));
            }
            Instr::TidX { dst } => s.push_str(&format!("\tmov.u32\t{}, %tid.x;\n", r(dst))),
            Instr::SpReg { name, dst } => {
                // name is the PTX special register, e.g. "tid.y" - written by the frontend, never from input
                s.push_str(&format!("\tmov.u32\t{}, %{};\n", r(dst), name))
            }
            Instr::CtaidX { dst } => s.push_str(&format!("\tmov.u32\t{}, %ctaid.x;\n", r(dst))),
            Instr::NtidX { dst } => s.push_str(&format!("\tmov.u32\t{}, %ntid.x;\n", r(dst))),
            Instr::NotU32 { src, dst } => s.push_str(&format!("\tnot.b32\t{}, {};\n", r(dst), r(src))),
            Instr::SqrtF32 { src, dst } => s.push_str(&format!("\tsqrt.rn.f32\t{}, {};\n", r(dst), r(src))),
            Instr::SinF32 { src, dst } => s.push_str(&format!("\tsin.approx.f32\t{}, {};\n", r(dst), r(src))),
            Instr::CosF32 { src, dst } => s.push_str(&format!("\tcos.approx.f32\t{}, {};\n", r(dst), r(src))),
            Instr::Ex2F32 { src, dst } => s.push_str(&format!("\tex2.approx.f32\t{}, {};\n", r(dst), r(src))),
            Instr::Lg2F32 { src, dst } => s.push_str(&format!("\tlg2.approx.f32\t{}, {};\n", r(dst), r(src))),
            Instr::AndPred { a, b, p } => s.push_str(&format!("\tand.pred\t{}, {}, {};\n", pr(p), pr(a), pr(b))),
            Instr::CvtRoundF32 { mode, src, dst } => {
                s.push_str(&format!("\tcvt.{mode}.f32.f32\t{}, {};\n", r(dst), r(src)))
            }
            Instr::JoinU64 { dst, lo, hi } => {
                s.push_str(&format!("\tmov.b64\t{}, {{{}, {}}};\n", r(dst), r(lo), r(hi)))
            }
            Instr::SplitU64 { src, lo, hi } => {
                s.push_str(&format!("\tmov.b64\t{{{}, {}}}, {};\n", r(lo), r(hi), r(src)))
            }
            Instr::LdParamMember { sym, offset, dst } => {
                if *offset == 0 {
                    s.push_str(&format!("\tld.param.u32\t{}, [{}];\n", r(dst), sym))
                } else {
                    s.push_str(&format!("\tld.param.u32\t{}, [{}+{}];\n", r(dst), sym, offset))
                }
            }
            Instr::MovBits { dst, src } => s.push_str(&format!("\tmov.b32\t{}, {};\n", r(dst), r(src))),
            Instr::NotPred { src, dst } => s.push_str(&format!("\tnot.pred\t{}, {};\n", pr(dst), pr(src))),
            Instr::OrPred { a, b, p } => s.push_str(&format!("\tor.pred\t{}, {}, {};\n", pr(p), pr(a), pr(b))),
            Instr::SelpU32 { a, b, p, dst } => {
                s.push_str(&format!("\tselp.b32\t{}, {}, {}, {};\n", r(dst), r(a), r(b), pr(p)));
            }
            Instr::XorU32 { a, b, dst } => s.push_str(&format!("\txor.b32\t{}, {}, {};\n", r(dst), r(a), r(b))),
            Instr::ShlU32 { a, b, dst } => s.push_str(&format!("\tshl.b32\t{}, {}, {};\n", r(dst), r(a), r(b))),
            Instr::VoteBallot { pred, dst } => {
                // Volta and later require the synchronising form with an explicit member mask; the plain form is
                // rejected with 218 INVALID_PTX. Below sm_70 the mask form does not exist. The target decides.
                let sm = p_arch_sm(p);
                if sm >= 70 {
                    // `pr()` for the predicate: `r()` produced `q0` where PTX needs `%p0`, and the module was rejected.
                    s.push_str(&format!("\tvote.sync.ballot.b32\t{}, {}, 0xffffffff;\n", r(dst), pr(pred)));
                } else {
                    s.push_str(&format!("\tvote.ballot.b32\t{}, {};\n", r(dst), pr(pred)));
                }
            }
            Instr::BarSync => s.push_str("\tbar.sync\t0;\n"),
            Instr::ZeroF32 { dst } => {
                s.push_str(&format!("\tmov.f32\t{}, 0f00000000;\n", r(dst)));
            }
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
            Instr::AddrOf { dst, symbol } => {
                s.push_str(&format!("\tmov.u64\t{}, {};\n", r(dst), symbol));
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
            Instr::SubF32 { a, b, dst } => {
                s.push_str(&format!("\tsub.f32\t{}, {}, {};\n", r(dst), r(a), r(b)));
            }
            Instr::LdGlobalU16 { ptr, dst } => {
                s.push_str(&format!("\tld.global.u16\t{}, [{}];\n", r(dst), r(ptr)));
            }
            Instr::CvtF32F16 { src, dst } => {
                s.push_str(&format!("\tcvt.f32.f16\t{}, {};\n", r(dst), r(src)));
            }
            Instr::LdGlobalU64 { ptr, dst } => s.push_str(&format!("\tld.global.u64\t{}, [{}];\n", r(dst), r(ptr))),
            Instr::StU64 { ptr, val } => s.push_str(&format!("\tst.global.u64\t[{}], {};\n", r(ptr), r(val))),
            Instr::LdGlobalU32 { ptr, dst } => {
                s.push_str(&format!("\tld.global.u32\t{}, [{}];\n", r(dst), r(ptr)));
            }
            Instr::StGlobalU16 { ptr, val } => {
                s.push_str(&format!("\tst.global.u16\t[{}], {};\n", r(ptr), r(val)));
            }
            Instr::CvtF16F32 { src, dst } => {
                s.push_str(&format!("\tcvt.rn.f16.f32\t{}, {};\n", r(dst), r(src)));
            }
            Instr::CvtF32F16 { src, dst } => {
                s.push_str(&format!("\tcvt.f32.f16\t{}, {};\n", r(dst), r(src)));
            }
            // already emitted with the declarations at the top of the body
            Instr::LocalFrame { .. } => {}
            Instr::LocalAddr { dst, name } => {
                // `cvta.local.u64` assembled and then faulted at runtime (CUDA error 700, illegal address) on driver
                // 620.73.04. `mov.u64 %rd, symbol` yields an address the runtime accepts and that `ld.local` /
                // `st.local` read and write correctly - measured, not assumed: a hand-written PTX module storing 5
                // and loading it back returns 5 with `mov.u64` and faults with `cvta.local`.
                s.push_str(&format!("\tmov.u64\t{}, {};\n", r(dst), name));
            }
            Instr::LdLocal { ptr, dst, f32 } => {
                let k = if *f32 { "f32" } else { "u32" };
                s.push_str(&format!("\tld.local.{}\t{}, [{}];\n", k, r(dst), r(ptr)));
            }
            Instr::StLocal { ptr, val, f32 } => {
                let k = if *f32 { "f32" } else { "u32" };
                s.push_str(&format!("\tst.local.{}\t[{}], {};\n", k, r(ptr), r(val)));
            }
            Instr::CvtF32U32 { src, dst } => {
                s.push_str(&format!("\tcvt.rn.f32.u32\t{}, {};\n", r(dst), r(src)));
            }
            Instr::CvtF32S32 { src, dst } => {
                s.push_str(&format!("\tcvt.rn.f32.s32\t{}, {};\n", r(dst), r(src)));
            }
            Instr::Dp4a { a, b, acc, dst } => {
                // .u32 form: bytes are treated as unsigned, which is what Q4_K nibbles need (0..15).
                // q8_1 activations are signed, so the product still takes their sign from the byte value.
                s.push_str(&format!("\tdp4a.u32.u32\t{}, {}, {}, {};\n", r(dst), r(a), r(b), r(acc)));
            }
            Instr::OrU32 { a, b, dst } => {
                s.push_str(&format!("\tor.b32\t{}, {}, {};\n", r(dst), r(a), r(b)));
            }
            Instr::ReduxAddS32 { src, dst } => {
                s.push_str(&format!("\tredux.sync.add.s32\t{}, {}, 0xffffffff;\n", r(dst), r(src)));
            }
            Instr::ShflUp { src, delta, dst } => {
                let mask = 0xffffffffu32;
                s.push_str(&format!("\tshfl.sync.up.b32\t{}, |{m}|, {}, {}, 0x1f;\n", r(dst), r(src), r(delta), m = mask));
            }
            Instr::ShflXorV { src, delta, dst } => {
                s.push_str(&format!(
                    "\tshfl.sync.bfly.b32\t{}, {}, {}, 0x1f, 0xffffffff;\n",
                    r(dst), r(src), r(delta)
                ));
            }
            Instr::ShflXor { src, delta, dst } => {
                s.push_str(&format!("\tshfl.sync.bfly.b32\t{}, {}, {}, 0x1f, 0xffffffff;\n",
                                    r(dst), r(src), delta));
            }
            Instr::AbsF32 { src, dst } => {
                s.push_str(&format!("\tabs.f32\t{}, {};\n", r(dst), r(src)));
            }
            Instr::MulHiU32 { a, b, dst } => {
                s.push_str(&format!("\tmul.hi.u32\t{}, {}, {};\n", r(dst), r(a), r(b)))
            }
            Instr::MinF32 { a, b, dst } => {
                s.push_str(&format!("\tmin.f32\t{}, {}, {};\n", r(dst), r(a), r(b)))
            }
            Instr::MaxS32 { a, b, dst } => {
                s.push_str(&format!("\tmax.s32\t{}, {}, {};\n", r(dst), r(a), r(b)))
            }
            Instr::MinS32 { a, b, dst } => {
                s.push_str(&format!("\tmin.s32\t{}, {}, {};\n", r(dst), r(a), r(b)))
            }
            Instr::MaxF32 { a, b, dst } => {
                s.push_str(&format!("\tmax.f32\t{}, {}, {};\n", r(dst), r(a), r(b)));
            }
            Instr::CvtRniS32 { src, dst } => {
                // .rni is what lrintf does; a bare cvt.rzi truncates and would change the quantised word.
                s.push_str(&format!("\tcvt.rni.s32.f32\t{}, {};\n", r(dst), r(src)));
            }
            Instr::DivU32 { a, b, dst } => s.push_str(&format!("\tdiv.u32\t{}, {}, {};\n", r(dst), r(a), r(b))),
            Instr::DivS32 { a, b, dst } => s.push_str(&format!("\tdiv.s32\t{}, {}, {};\n", r(dst), r(a), r(b))),
            Instr::RemU32 { a, b, dst } => s.push_str(&format!("\trem.u32\t{}, {}, {};\n", r(dst), r(a), r(b))),
            Instr::RemS32 { a, b, dst } => s.push_str(&format!("\trem.s32\t{}, {}, {};\n", r(dst), r(a), r(b))),
            Instr::CvtRziF32 { src, dst } => s.push_str(&format!("\tcvt.rzi.f32.f32\t{}, {};\n", r(dst), r(src))),
            Instr::CvtU64U32 { src, dst } => s.push_str(&format!("\tcvt.u64.u32\t{}, {};\n", r(dst), r(src))),
            Instr::MovU64 { dst, src } => s.push_str(&format!("\tmov.b64\t{}, {};\n", r(dst), r(src))),
            Instr::SetU64Imm { dst, imm } => s.push_str(&format!("\tmov.u64\t{}, {};\n", r(dst), imm)),
            Instr::CvtU32U64 { src, dst } => s.push_str(&format!("\tcvt.u32.u64\t{}, {};\n", r(dst), r(src))),
            Instr::DivF32 { a, b, dst } => {
                s.push_str(&format!("\tdiv.rn.f32\t{}, {}, {};\n", r(dst), r(a), r(b)));
            }
            Instr::CmpGtF32 { a, b, p } => {
                s.push_str(&format!("\tsetp.gt.f32\t{}, {}, {};\n", pr(p), r(a), r(b)));
            }
            Instr::ShflIdx { src, lane, dst } => {
                s.push_str(&format!("\tshfl.sync.idx.b32\t{}, {}, {}, 0x1f, 0xffffffff;\n",
                                    r(dst), r(src), r(lane)));
            }
            Instr::SetF32 { dst, bits } => {
                s.push_str(&format!("\tmov.b32\t{}, 0f{:08X};\n", r(dst), bits));
            }
            Instr::ShflDown { src, delta, dst } => {
                // .sync form with a full mask: the sm_35-era shfl without .sync cannot be used on sm_70+.
                // Width 32 means "reduce within a warp", which is the only thing this reduction needs.
                s.push_str(&format!("\tshfl.sync.down.b32\t{}, {}, {}, 0x1f, 0xffffffff;\n",
                                    r(dst), r(src), delta));
            }
            Instr::Label(l) => {
                s.push_str(&format!("$L_{}:\n", l));
            }
            Instr::Ret => {
                s.push_str("\tret;\n");
            }
            // PTX is typed: writing a .u32 move into a %rd register is invalid and
            // the JIT rejects the module. Pick the mnemonic from the destination's
            // register class rather than assuming 32 bits.
            Instr::SetImm { dst, imm } => {
                let d = r(dst);
                let op = if d.starts_with("%rd") { "mov.u64" } else { "mov.u32" };
                s.push_str(&format!("\t{}\t{}, {};\n", op, d, imm));
            }
            Instr::SetFImm { dst, bits } => {
                // PTX float immediates are hexadecimal bit patterns: 0f3FC00000 is 1.5f.
                s.push_str(&format!("\tmov.f32\t{}, 0f{:08X};\n", r(dst), bits));
            }
            Instr::MovF32 { dst, src } => s.push_str(&format!("\tmov.f32\t{}, {};\n", r(dst), r(src))),
            Instr::MovU32 { dst, src } => {
                let d = r(dst);
                // Pick the move width from the destination's register class:
                // a float variable reassigned in .cu (`s = s + a[i];`) lands
                // in a %f register, and mov.u32 into it is invalid PTX.
                let op = if d.starts_with("%rd") { "mov.u64" }
                         else if d.starts_with("%f") { "mov.f32" }
                         else { "mov.u32" };
                s.push_str(&format!("\t{}\t{}, {};\n", op, d, r(src)));
            }
            Instr::AddU32 { a, b, dst } => {
                s.push_str(&format!("\tadd.u32\t{}, {}, {};\n", r(dst), r(a), r(b)));
            }
            Instr::CmpLt { a, b, p } => {
                s.push_str(&format!("\tsetp.lt.s32\t{}, {}, {};\n", pr(p), r(a), r(b)));
            }
            Instr::CmpNe { a, b, p } => {
                s.push_str(&format!("\tsetp.ne.u32\t{}, {}, {};\n", pr(p), r(a), r(b)));
            }
            Instr::CmpEq { a, b, p } => {
                s.push_str(&format!("\tsetp.eq.u32\t{}, {}, {};\n", pr(p), r(a), r(b)));
            }
            Instr::LdVolatile { ptr, dst } => {
                s.push_str(&format!("\tld.volatile.global.u32\t{}, [{}];\n", r(dst), r(ptr)));
            }
            Instr::StU32 { ptr, val } => {
                s.push_str(&format!("\tst.global.u32\t[{}], {};\n", r(ptr), r(val)));
            }
            Instr::Branch { label } => {
                s.push_str(&format!("\tbra\t$L_{};\n", label));
            }
            Instr::BranchUnless { p, label } => {
                s.push_str(&format!("\t@!{} bra\t$L_{};\n", pr(p), label));
            }
        }
    }
    s.push_str("}\n");
    s
}

/// Persistent kernel: launched once, services dispatches by polling a flag in
/// host-mapped memory. No kernel launch per dispatch.
///
/// params: (u32* flag, u32* ack, u32 max_iters)
/// The iteration cap guarantees termination even if the host never signals, so a
/// misbehaving host cannot hang the GPU.
pub const PERSIST_OTX: &str = "\
.otx 1
.arch sm_80
.entry pring
.param flag u64
.param ack u64
.param max_it u32
.reg k u32
.reg cur u32
.reg last u32
.reg one u32
.reg sent u32
.pred pge
.pred pne
.pred peq
---
set.imm 0          -> k
set.imm 0          -> last
set.imm 1          -> one
set.imm 4294967295 -> sent
label loop
add.u32 k, one     -> k
cmp.ge k, max_it   -> pge
branch.if pge, end
ld.volatile flag   -> cur
cmp.ne cur, last   -> pne
branch.unless pne, loop
mov.u32 cur        -> last
st.u32 ack, cur
cmp.eq cur, sent   -> peq
branch.if peq, end
branch loop
label end
ret
";

/// Persistent kernel with a **batch** parameter: one host signal triggers `batch`
/// units of device-side work, then a single ack. Used to measure whether the
/// per-item cost of signalling amortises. Work happens in registers on the GPU, so
/// it costs no PCIe traffic — we are measuring signalling, not arithmetic.
pub const PERSISTB_OTX: &str = "\
.otx 1
.arch sm_80
.entry pringb
.param flag u64
.param ack u64
.param batch u32
.param max_it u32
.reg cur u32
.reg last u32
.reg k u32
.reg acc u32
.reg iters u32
.reg one u32
.reg sent u32
.pred pne
.pred plp
.pred pge
.pred peq
---
set.imm 1          -> one
set.imm 0          -> last
set.imm 0          -> acc
set.imm 0          -> iters
set.imm 4294967295 -> sent
label loop
add.u32 iters, one -> iters
cmp.ge iters, max_it -> pge
branch.if pge, quit
ld.volatile flag   -> cur
cmp.ne cur, last   -> pne
branch.unless pne, loop
mov.u32 cur        -> last
set.imm 0          -> k
label work
add.u32 acc, one   -> acc
add.u32 k, one     -> k
cmp.lt k, batch    -> plp
branch.if plp, work
st.u32 ack, cur
cmp.eq cur, sent   -> peq
branch.if peq, quit
branch loop
label quit
ret
";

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
    fn persistent_kernel_lowers_to_polling_loop() {
        let p = parse(PERSIST_OTX).expect("parse persistent kernel");
        assert_eq!(p.entry, "pring");
        let ptx = to_ptx(&p);
        // the three instructions that make it a persistent kernel
        assert!(ptx.contains("ld.volatile.global.u32"), "must poll memory");
        assert!(ptx.contains("st.global.u32"), "must acknowledge");
        assert!(ptx.contains("bra\t$L_loop;"), "must loop");
        // the safety cap must be present so a silent host cannot hang the GPU
        assert!(ptx.contains("setp.ge.s32"), "must have the iteration cap check");
        // unconditional + predicated exits
        assert!(ptx.contains("@%p0 bra\t$L_end;") || ptx.contains("bra\t$L_end;"));
    }

    #[test]
    fn rejects_bad_op() {
        let bad = ".otx 1\n.entry k\n---\nfrobnicate\n";
        assert!(parse(bad).is_err());
    }
}

/// Serialise an IR program back to `.otx` text (so `.cu` can emit either format).
pub fn to_otx(p: &Program) -> String {
    let mut s = String::from(".otx 1\n");
    s.push_str(&format!(".arch {}\n", p.arch));
    s.push_str(&format!(".entry {}\n", p.entry));
    for (n, t) in &p.params {
        match t {
            // a by-value aggregate occupies its own bytes in the parameter space
            Ty::Bytes(k) => s.push_str(&format!(".param .align 4 .b8 {}[{}]\n", n, k)),
            _ => s.push_str(&format!(".param {} {}\n", n, ptx_ty(*t))),
        }
    }
    for sh in &p.shared {
        s.push_str(&format!(".shared {} {}\n", sh.name, sh.bytes));
    }
    for (n, t) in &p.regs {
        s.push_str(&format!(".reg {} {}\n", n, ptx_ty(*t)));
    }
    for pr in &p.preds {
        s.push_str(&format!(".pred {}\n", pr));
    }
    s.push_str("---\n");
    let a = |x: &[String]| x.join(", ");
    for i in &p.body {
        let line = match i {
            Instr::Tidx { dst } => format!("tidx -> {dst}"),
            Instr::Ctaid { dst } => format!("ctaid.x -> {dst}"),
            Instr::CtaidY { dst } => format!("ctaid.y -> {dst}"),
            Instr::CtaidZ { dst } => format!("ctaid.z -> {dst}"),
            Instr::Tid { dst } => format!("tid.x -> {dst}"),
            Instr::MulWideR { a, b, dst } => format!("mul.wide.r {}, {} -> {}", a, b, dst),
            Instr::MulU32 { a, b, dst } => format!("mul.u32 {}, {} -> {}", a, b, dst),
            Instr::SubU32 { a, b, dst } => format!("sub.u32 {}, {} -> {}", a, b, dst),
            Instr::ShrU32 { a, b, dst } => format!("shr.u32 {}, {} -> {}", a, b, dst),
            Instr::AndU32 { a, b, dst } => format!("and.u32 {}, {} -> {}", a, b, dst),
            Instr::ZeroF32 { dst } => format!("zero.f32 -> {dst}"),
            Instr::TidY { dst } => format!("tid.y -> {dst}"),
            Instr::ShAddr { dst, name } => format!("shared.addr {} -> {}", name, dst),
            Instr::LdShared { ptr, dst } => format!("ld.shared {} -> {}", ptr, dst),
            Instr::LdShared4 { ptr, dst } => format!("ld.shared.v4 {} -> {}, {}, {}, {}", ptr, dst[0], dst[1], dst[2], dst[3]),
            Instr::StShared4 { ptr, val } => format!("st.shared.v4 {}, {}, {}, {}, {}", ptr, val[0], val[1], val[2], val[3]),
            Instr::StShared { ptr, val } => format!("st.shared {}, {}", ptr, val),
            Instr::LdSharedU32 { ptr, dst } => format!("ld.shared.u32 {} -> {}", ptr, dst),
            Instr::StSharedU32 { ptr, val } => format!("st.shared.u32 {}, {}", ptr, val),
            Instr::AtomGlobalAddU32 { ptr, val, dst } => format!("atom.global.add.u32 [{}, {}] -> {}", ptr, val, dst),
            Instr::AtomGlobalAddF32 { ptr, val, dst } => format!("atom.global.add.f32 [{}, {}] -> {}", ptr, val, dst),
            Instr::AtomGlobalExchU32 { ptr, val, dst } => format!("atom.global.exch.b32 [{}, {}] -> {}", ptr, val, dst),
            Instr::AtomGlobalMaxU32 { ptr, val, dst } => format!("atom.global.max.u32 [{}, {}] -> {}", ptr, val, dst),
            Instr::AtomGlobalMinU32 { ptr, val, dst } => format!("atom.global.min.u32 [{}, {}] -> {}", ptr, val, dst),
            Instr::AtomGlobalCasU32 { ptr, cmp, val, dst } => format!("atom.global.cas.b32 [{}, {}, {}] -> {}", ptr, cmp, val, dst),
            Instr::TidX { dst } => format!("tid.x -> {}", dst),
            Instr::SpReg { name, dst } => format!("%{} -> {}", name, dst),
            Instr::CtaidX { dst } => format!("ctaid.x -> {}", dst),
            Instr::NtidX { dst } => format!("ntid.x -> {}", dst),
            Instr::NotU32 { src, dst } => format!("not.b32 {} -> {}", src, dst),
            Instr::SelpU32 { a, b, p, dst } => format!("selp.b32 {}, {}, {} -> {}", a, b, p, dst),
            Instr::AndPred { a, b, p } => format!("and.pred {}, {} -> {}", a, b, p),
            Instr::OrPred { a, b, p } => format!("or.pred {}, {} -> {}", a, b, p),
            Instr::NotPred { src, dst } => format!("not.pred {} -> {}", src, dst),
            Instr::MovBits { dst, src } => format!("mov.b32 {} <- {}", dst, src),
            Instr::LdParamMember { sym, offset, dst } => format!("ld.param.member {}[{}] -> {}", sym, offset, dst),
            Instr::SplitU64 { src, lo, hi } => format!("split64 {} -> {}, {}", src, lo, hi),
            Instr::JoinU64 { dst, lo, hi } => format!("join64 {}, {} -> {}", lo, hi, dst),
            Instr::CvtRoundF32 { mode, src, dst } => format!("cvt.{mode}.f32.f32 {} -> {}", src, dst),
            Instr::SqrtF32 { src, dst } => format!("sqrt.rn.f32 {} -> {}", src, dst),
            Instr::SinF32 { src, dst } => format!("sin.approx.f32 {} -> {}", src, dst),
            Instr::CosF32 { src, dst } => format!("cos.approx.f32 {} -> {}", src, dst),
            Instr::Ex2F32 { src, dst } => format!("ex2.approx.f32 {} -> {}", src, dst),
            Instr::Lg2F32 { src, dst } => format!("lg2.approx.f32 {} -> {}", src, dst),
            Instr::XorU32 { a, b, dst } => format!("xor.b32 {}, {} -> {}", a, b, dst),
            Instr::ShlU32 { a, b, dst } => format!("shl.b32 {}, {} -> {}", a, b, dst),
            Instr::VoteBallot { pred, dst } => format!("vote.ballot {} -> {}", pred, dst),
            Instr::BarSync => "bar.sync".to_string(),
            Instr::CmpGe { a, b, p } => format!("cmp.ge {}, {} -> {}", a, b, p),
            Instr::CmpLt { a, b, p } => format!("cmp.lt {}, {} -> {}", a, b, p),
            Instr::CmpNe { a, b, p } => format!("cmp.ne {}, {} -> {}", a, b, p),
            Instr::CmpEq { a, b, p } => format!("cmp.eq {}, {} -> {}", a, b, p),
            Instr::BranchIf { p, label } => format!("branch.if {}, {}", p, label),
            Instr::BranchUnless { p, label } => format!("branch.unless {}, {}", p, label),
            Instr::Branch { label } => format!("branch {}", label),
            Instr::MulWide { src, imm, dst } => format!("mul.wide {}, {} -> {}", src, imm, dst),
            Instr::AddrOf { dst, symbol } => format!("addr.of {} -> {}", symbol, dst),
            Instr::AddPtr { base, off, dst } => format!("add.ptr {}, {} -> {}", base, off, dst),
            Instr::LoadF32 { ptr, dst } => format!("load.f32 {} -> {}", ptr, dst),
            Instr::StoreF32 { ptr, val } => format!("store.f32 {}, {}", ptr, val),
            Instr::AddF32 { a, b, dst } => format!("add.f32 {}, {} -> {}", a, b, dst),
            Instr::MulF32 { a, b, dst } => format!("mul.f32 {}, {} -> {}", a, b, dst),
            Instr::SubF32 { a, b, dst } => format!("sub.f32 {}, {} -> {}", a, b, dst),
            Instr::LdGlobalU16 { ptr, dst } => format!("ld.global.u16 {} -> {}", ptr, dst),
            Instr::CvtF32F16 { src, dst } => format!("cvt.f32.f16 {} -> {}", src, dst),
            Instr::LdGlobalU64 { ptr, dst } => format!("ld.global.u64 {} -> {}", ptr, dst),
            Instr::StU64 { ptr, val } => format!("st.u64 {}, {}", ptr, val),
            Instr::LdGlobalU32 { ptr, dst } => format!("ld.global.u32 {} -> {}", ptr, dst),
            Instr::StGlobalU16 { ptr, val } => format!("st.global.u16 {}, {}", ptr, val),
            Instr::CvtF16F32 { src, dst } => format!("cvt.rn.f16.f32 {} -> {}", src, dst),
            Instr::CvtF32F16 { src, dst } => format!("cvt.f32.f16 {} -> {}", src, dst),
            Instr::LocalFrame { name, bytes } => format!("local.frame {}[{}]", name, bytes),
            Instr::LocalAddr { dst, name } => format!("local.addr {} -> {}", name, dst),
            Instr::LdLocal { ptr, dst, f32 } => {
                format!("ld.local.{} {} -> {}", if *f32 { "f32" } else { "u32" }, ptr, dst)
            }
            Instr::StLocal { ptr, val, f32 } => {
                format!("st.local.{} {}, {}", if *f32 { "f32" } else { "u32" }, ptr, val)
            }
            Instr::CvtF32U32 { src, dst } => format!("cvt.f32.u32 {} -> {}", src, dst),
            Instr::CvtF32S32 { src, dst } => format!("cvt.f32.s32 {} -> {}", src, dst),
            Instr::Dp4a { a, b, acc, dst } => format!("dp4a {}, {}, {} -> {}", a, b, acc, dst),
            Instr::ShflDown { src, delta, dst } => format!("shfl.down {}, {} -> {}", src, delta, dst),
            Instr::ShflXor { src, delta, dst } => format!("shfl.xor {}, {} -> {}", src, delta, dst),
            Instr::MaxF32 { a, b, dst } => format!("max.f32 {}, {} -> {}", a, b, dst),
            Instr::MaxS32 { a, b, dst } => format!("max.s32 {}, {} -> {}", a, b, dst),
            Instr::MinS32 { a, b, dst } => format!("min.s32 {}, {} -> {}", a, b, dst),
            Instr::MinF32 { a, b, dst } => format!("min.f32 {}, {} -> {}", a, b, dst),
            Instr::MulHiU32 { a, b, dst } => format!("mul.hi.u32 {}, {} -> {}", a, b, dst),
            Instr::CvtRniS32 { src, dst } => format!("cvt.rni.s32.f32 {} -> {}", src, dst),
            Instr::SetF32 { dst, bits } => format!("setf {} -> {}", f32::from_bits(*bits), dst),
            Instr::DivF32 { a, b, dst } => format!("div.f32 {}, {} -> {}", a, b, dst),
            Instr::DivU32 { a, b, dst } => format!("div.u32 {}, {} -> {}", a, b, dst),
            Instr::DivS32 { a, b, dst } => format!("div.s32 {}, {} -> {}", a, b, dst),
            Instr::RemU32 { a, b, dst } => format!("rem.u32 {}, {} -> {}", a, b, dst),
            Instr::RemS32 { a, b, dst } => format!("rem.s32 {}, {} -> {}", a, b, dst),
            Instr::CvtRziF32 { src, dst } => format!("cvt.rzi.f32.f32 {} -> {}", src, dst),
            Instr::CvtU64U32 { src, dst } => format!("cvt.u64.u32 {} -> {}", src, dst),
            Instr::MovU64 { dst, src } => format!("mov.b64 {} -> {}", src, dst),
            Instr::SetU64Imm { dst, imm } => format!("mov.u64 {} = {}", dst, imm),
            Instr::CvtU32U64 { src, dst } => format!("cvt.u32.u64 {} -> {}", src, dst),
            Instr::CmpGtF32 { a, b, p } => format!("cmp.gt.f32 {}, {} -> {}", a, b, p),
            Instr::ShflIdx { src, lane, dst } => format!("shfl.idx {}, {} -> {}", src, lane, dst),
            Instr::OrU32 { a, b, dst } => format!("or.u32 {}, {} -> {}", a, b, dst),
            Instr::SetImm { dst, imm } => format!("set.imm {} -> {}", imm, dst),
            Instr::SetFImm { dst, bits } => format!("set.fimm 0f{:08X} -> {}", bits, dst),
            Instr::MovU32 { dst, src } => format!("mov.u32 {} -> {}", src, dst),
            Instr::MovF32 { dst, src } => format!("mov.f32 {} -> {}", src, dst),
            Instr::AddU32 { a, b, dst } => format!("add.u32 {}, {} -> {}", a, b, dst),
            Instr::LdVolatile { ptr, dst } => format!("ld.volatile {} -> {}", ptr, dst),
            Instr::StU32 { ptr, val } => format!("st.u32 {}, {}", ptr, val),
            Instr::Label(l) => format!("label {l}"),
            Instr::Ret => "ret".to_string(),
            #[allow(unreachable_patterns)]
            _ => { let _ = a; String::new() }
        };
        s.push_str(&line);
        s.push('\n');
    }
    s
}

#[cfg(test)]
mod roundtrip_tests {
    use super::*;

    #[test]
    fn otx_serialisation_round_trips() {
        for src in [VADD_OTX, SCALE_OTX, PERSIST_OTX] {
            let p1 = parse(src).expect("parse original");
            let text = to_otx(&p1);
            let p2 = parse(&text).expect("parse serialised");
            assert_eq!(p1.entry, p2.entry);
            assert_eq!(p1.arch, p2.arch);
            assert_eq!(p1.params.len(), p2.params.len());
            assert_eq!(p1.body.len(), p2.body.len(), "instruction count must survive round-trip");
            // and the PTX must be identical
            assert_eq!(to_ptx(&p1), to_ptx(&p2), "PTX must be identical after round-trip");
        }
    }
}
