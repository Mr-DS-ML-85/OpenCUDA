//! Clean-room `libnvrtc` — runtime compilation of `.cu` with **OpenCUDA's own compiler**.
//!
//! nvrtc's job is "turn CUDA C source into PTX at runtime". We already have a compiler that does
//! exactly that (`ocgen`), so this crate is a **facade over our own frontend**, not a second
//! implementation. No NVIDIA compiler, library or header is involved.
//!
//! What the RE established (`spec/re/libnvrtc.md`):
//!
//! * 26 exports, all inside ~90 KB of code — the 114 MB file is fatbin data for every arch;
//! * there is **one** global init byte (`0x6f46b20`), not a per-API guard table like `libcublasLt`;
//! * a NULL handle or NULL out-pointer returns **3** (`NVRTC_ERROR_INVALID_INPUT`);
//! * the program object holds `std::string` members 0x20 apart: PTX at `+0x90`/`+0x98`, CUBIN at
//!   `+0xb0`/`+0xb8`, log at `+0x110`/`+0x118`. Sizes are reported **including** the NUL — measured
//!   `mov 0x98(%rdi),%rax; add $0x1`.
//!
//! The handle is opaque to callers, so our struct need not match those offsets; they are recorded
//! because they date the ABI and would matter to anyone interposing on a vendor program object.

use std::ffi::{c_char, c_int, CStr};
use std::os::raw::c_void;

// nvrtcResult, matching the vendor's numbering.
pub const NVRTC_SUCCESS: c_int = 0;
pub const NVRTC_ERROR_OUT_OF_MEMORY: c_int = 1;
pub const NVRTC_ERROR_PROGRAM_CREATION_FAILURE: c_int = 2;
pub const NVRTC_ERROR_INVALID_INPUT: c_int = 3;
pub const NVRTC_ERROR_INVALID_PROGRAM: c_int = 7;
pub const NVRTC_ERROR_INVALID_OPTION: c_int = 8;
pub const NVRTC_ERROR_COMPILATION: c_int = 6;
pub const NVRTC_ERROR_NOT_SUPPORTED: c_int = 12;

/// One program: exactly the members the measured vendor object carries, minus the ones we cannot fill.
pub struct Program {
    source: String,
    name: String,
    /// Directory of the source, so the preprocessor can resolve `#include "x"` next to it.
    name_dir: String,
    ptx: String,
    log: String,
    headers: Vec<String>,
    name_exprs: Vec<String>,
    compiled: bool,
}

fn err(code: c_int) -> c_int {
    code
}

unsafe fn cstr<'a>(p: *const c_char) -> Option<&'a str> {
    if p.is_null() {
        return None;
    }
    CStr::from_ptr(p).to_str().ok()
}

/// `nvrtcCreateProgram(nvrtcProgram *prog, const char *src, const char *name, int numHeaders,
///                    const char *const *headers, const char *const *includeNames)`
#[no_mangle]
pub unsafe extern "C" fn nvrtcCreateProgram(
    prog: *mut *mut Program,
    src: *const c_char,
    name: *const c_char,
    num_headers: c_int,
    headers: *const *const c_char,
    _include_names: *const *const c_char,
) -> c_int {
    // Measured: NULL handle or NULL out-pointer is 3, not a crash and not a silent success.
    if prog.is_null() || src.is_null() {
        return err(NVRTC_ERROR_INVALID_INPUT);
    }
    let Some(source) = cstr(src) else {
        return err(NVRTC_ERROR_INVALID_INPUT);
    };
    let mut hs = Vec::new();
    if !headers.is_null() && num_headers > 0 {
        for i in 0..num_headers as isize {
            let h = *headers.offset(i);
            if let Some(s) = cstr(h) {
                hs.push(s.to_string());
            }
        }
    }
    let src_name = cstr(name).unwrap_or("input.cu").to_string();
    let name_dir = std::path::Path::new(&src_name)
        .parent()
        .map(|d| d.to_string_lossy().to_string())
        .filter(|d| !d.is_empty())
        .unwrap_or_default();
    let p = Box::new(Program {
        source: source.to_string(),
        name: src_name,
        name_dir,
        ptx: String::new(),
        log: String::new(),
        headers: hs,
        name_exprs: Vec::new(),
        compiled: false,
    });
    *prog = Box::into_raw(p);
    err(NVRTC_SUCCESS)
}


/// What an option DID, decided before anything is compiled.
///
/// B3's rule: **every accepted option must change something observable, and everything else must be refused by
/// name.** Recording options in the log and then compiling as if they were absent is the "silent ignoring" bug this
/// module used to have - the log said "options accepted: --gpu-architecture=sm_35" while the PTX went out for
/// sm_80, which is a worse lie than refusing.
struct Opts {
    /// `--gpu-architecture` / `-arch`: sets `.target` in the PTX we emit.
    arch: Option<String>,
    /// `-D NAME=VALUE`: substituted into the source before the frontend sees it.
    defines: Vec<(String, String)>,
    /// `-I` directories, used by the preprocessor for `#include "..."`.
    includes: Vec<String>,
    /// Options we will not pretend to honour, each with the reason it is refused.
    refused: Vec<(String, String)>,
}

/// Architectures this backend can emit a `.target` for. Anything else is refused rather than mislabelled.
const SUPPORTED_ARCH: &[&str] = &[
    "sm_35", "sm_37", "sm_50", "sm_52", "sm_53", "sm_60", "sm_61", "sm_62", "sm_70", "sm_72", "sm_75",
    "sm_80", "sm_86", "sm_89",
];

fn normalise_arch(v: &str) -> Option<String> {
    if v == "native" {
        return Some("native".to_string());
    }
    let a = v.strip_prefix("compute_").map(|n| format!("sm_{n}")).unwrap_or_else(|| v.to_string());
    if SUPPORTED_ARCH.contains(&a.as_str()) {
        Some(a)
    } else {
        None
    }
}

fn parse_options(opts: &[String]) -> Opts {
    let mut o = Opts { arch: None, defines: Vec::new(), includes: Vec::new(), refused: Vec::new() };
    let mut i = 0;
    while i < opts.len() {
        let a = opts[i].as_str();
        let take_value = |i: &mut usize| -> Option<String> {
            if let Some(eq) = a.find('=') {
                return Some(a[eq + 1..].to_string());
            }
            if *i + 1 < opts.len() {
                *i += 1;
                return Some(opts[*i].clone());
            }
            None
        };
        if a == "--gpu-architecture" || a == "-arch" || a.starts_with("--gpu-architecture=") || a.starts_with("-arch=") {
            match take_value(&mut i).and_then(|v| normalise_arch(&v)) {
                Some(arch) => o.arch = Some(arch),
                None => o.refused.push((a.to_string(), "not an architecture this backend can emit for".into())),
            }
        } else if a.starts_with("-D") {
            let spec = if a.len() > 2 { Some(a[2..].to_string()) } else { take_value(&mut i) };
            match spec {
                Some(kv) => {
                    let (n, v) = match kv.split_once('=') {
                        Some((n, v)) => (n.to_string(), v.to_string()),
                        None => (kv.clone(), "1".to_string()),
                    };
                    if n.is_empty() || !n.chars().next().map(|c| c.is_alphabetic() || c == '_').unwrap_or(false) {
                        o.refused.push((a.to_string(), "not a valid macro name".into()));
                    } else {
                        o.defines.push((n, v));
                    }
                }
                None => o.refused.push((a.to_string(), "no macro given".into())),
            }
        } else if a.starts_with("-I") {
            // Implemented: the preprocessor resolves `#include "x"` against these directories.
            let dir = if a.len() > 2 { a[2..].to_string() } else { take_value(&mut i).unwrap_or_default() };
            if dir.is_empty() {
                o.refused.push((a.to_string(), "no directory given".into()));
            } else {
                o.includes.push(dir);
            }
        } else if a.starts_with("--fmad") || a.starts_with("-fmad") {
            o.refused.push((a.to_string(), "this backend does not implement multiply-add contraction control".into()));
        } else if a.starts_with("--std=") || a.starts_with("-std=") {
            o.refused.push((a.to_string(), "there is no separate language standard: the accepted subset is fixed".into()));
        } else if a.starts_with("-lineinfo") || a == "-G" || a.starts_with("--generate-line-info") {
            o.refused.push((a.to_string(), "line information is not emitted".into()));
        } else if a.starts_with("--use_fast_math") || a.starts_with("-use_fast_math") {
            o.refused.push((a.to_string(), "fast-math substitutions are not implemented".into()));
        } else if a.starts_with('-') {
            o.refused.push((a.to_string(), "unknown option".into()));
        } else {
            o.refused.push((a.to_string(), "not an option: nvrtc options do not include source file names".into()));
        }
        i += 1;
    }
    o
}

/// Substitute `-D` macros as whole words. This is not a preprocessor and the function says so: it exists so that
/// `-DN=16` visibly changes what is compiled instead of being acknowledged in a log and then ignored.
fn substitute_defines(src: &str, defines: &[(String, String)]) -> String {
    let mut out = String::with_capacity(src.len());
    let b = src.as_bytes();
    let mut i = 0;
    while i < b.len() {
        let c = b[i] as char;
        if c.is_alphabetic() || c == '_' {
            let start = i;
            while i < b.len() && ((b[i] as char).is_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            let word = &src[start..i];
            match defines.iter().find(|(n, _)| n == word) {
                Some((_, v)) => out.push_str(v),
                None => out.push_str(word),
            }
        } else {
            out.push(c);
            i += 1;
        }
    }
    out
}

/// `nvrtcCompileProgram(nvrtcProgram prog, int numOptions, const char *const *options)`
///
/// The compilation itself is `ocgen::cu::compile` + `ocgen::otx::to_ptx` — our own frontend and our
/// own backend. Architectures and include dirs in `options` are accepted and recorded in the log
/// rather than silently obeyed: pretending to honour `--gpu-architecture` while emitting for another
/// target is exactly the class of lie this project avoids.
#[no_mangle]
pub unsafe extern "C" fn nvrtcCompileProgram(
    prog: *mut Program,
    num_options: c_int,
    options: *const *const c_char,
) -> c_int {
    if prog.is_null() {
        return err(NVRTC_ERROR_INVALID_INPUT);
    }
    let p = &mut *prog;
    let mut opts = Vec::new();
    if !options.is_null() && num_options > 0 {
        for i in 0..num_options as isize {
            if let Some(o) = cstr(*options.offset(i)) {
                opts.push(o.to_string());
            }
        }
    }
    // Every option is classified BEFORE compiling: one either does something observable or is refused by name.
    let parsed = parse_options(&opts);
    if !parsed.refused.is_empty() {
        let mut l = String::new();
        for (o, why) in &parsed.refused {
            l.push_str(&format!("unsupported option: {o} - {why}\n"));
        }
        p.log = l;
        p.compiled = false;
        return err(NVRTC_ERROR_INVALID_OPTION);
    }

    // A header must be reachable from the source we hand the frontend; prepend them so a program that
    // passes headers still compiles.
    let mut full = String::new();
    for h in &p.headers {
        full.push_str(h);
        full.push('\n');
    }
    full.push_str(&p.source);
    if !parsed.defines.is_empty() {
        full = substitute_defines(&full, &parsed.defines);
    }

    match ocgen::cu::compile_with(&full, &parsed.includes, &p.name_dir) {
        Ok(mut program) => {
            // -arch is HONOURED, not recorded: it changes the .target line this backend emits.
            if let Some(a) = &parsed.arch {
                if a != "native" {
                    program.arch = a.clone();
                }
            }
            p.ptx = ocgen::otx::to_ptx(&program);
            p.compiled = true;
            let mut l = String::new();
            for n in &program.notes {
                l.push_str(&format!("note: {n}\n"));
            }
            if let Some(a) = &parsed.arch {
                l.push_str(&format!("option -arch={a}: emitted .target {}\n", program.arch));
            }
            for (n, v) in &parsed.defines {
                l.push_str(&format!("option -D{n}={v}: substituted into the source before parsing\n"));
            }
            if l.is_empty() {
                l.push_str("no options\n");
            }
            p.log = l;
            err(NVRTC_SUCCESS)
        }
        Err(e) => {
            // A compile failure is a LOG, not a crash: callers print the log and exit gracefully.
            p.log = format!("compilation failed: {e}\n");
            p.compiled = false;
            err(NVRTC_ERROR_COMPILATION)
        }
    }
}

/// `nvrtcGetPTXSize(nvrtcProgram, size_t *ret)` — the measured vendor adds **1** for the NUL.
#[no_mangle]
pub unsafe extern "C" fn nvrtcGetPTXSize(prog: *mut Program, ret: *mut usize) -> c_int {
    if prog.is_null() || ret.is_null() {
        return err(NVRTC_ERROR_INVALID_INPUT);
    }
    let p = &*prog;
    *ret = p.ptx.len() + 1;
    err(NVRTC_SUCCESS)
}

/// `nvrtcGetPTX(nvrtcProgram, char *ptx)`
#[no_mangle]
pub unsafe extern "C" fn nvrtcGetPTX(prog: *mut Program, out: *mut c_char) -> c_int {
    if prog.is_null() || out.is_null() {
        return err(NVRTC_ERROR_INVALID_INPUT);
    }
    let p = &*prog;
    std::ptr::copy_nonoverlapping(p.ptx.as_ptr(), out as *mut u8, p.ptx.len());
    *out.add(p.ptx.len()) = 0;
    err(NVRTC_SUCCESS)
}

/// `nvrtcGetProgramLogSize(nvrtcProgram, size_t *ret)`
#[no_mangle]
pub unsafe extern "C" fn nvrtcGetProgramLogSize(prog: *mut Program, ret: *mut usize) -> c_int {
    if prog.is_null() || ret.is_null() {
        return err(NVRTC_ERROR_INVALID_INPUT);
    }
    let p = &*prog;
    *ret = p.log.len() + 1;
    err(NVRTC_SUCCESS)
}

/// `nvrtcGetProgramLog(nvrtcProgram, char *log)`
#[no_mangle]
pub unsafe extern "C" fn nvrtcGetProgramLog(prog: *mut Program, out: *mut c_char) -> c_int {
    if prog.is_null() || out.is_null() {
        return err(NVRTC_ERROR_INVALID_INPUT);
    }
    let p = &*prog;
    std::ptr::copy_nonoverlapping(p.log.as_ptr(), out as *mut u8, p.log.len());
    *out.add(p.log.len()) = 0;
    err(NVRTC_SUCCESS)
}

/// `nvrtcDestroyProgram(nvrtcProgram *prog)` — measured to take a POINTER to the handle.
#[no_mangle]
pub unsafe extern "C" fn nvrtcDestroyProgram(prog: *mut *mut Program) -> c_int {
    if prog.is_null() || (*prog).is_null() {
        return err(NVRTC_ERROR_INVALID_INPUT);
    }
    drop(Box::from_raw(*prog));
    *prog = std::ptr::null_mut();
    err(NVRTC_SUCCESS)
}

/// `nvrtcAddNameExpression(nvrtcProgram, const char *name)`
#[no_mangle]
pub unsafe extern "C" fn nvrtcAddNameExpression(prog: *mut Program, name: *const c_char) -> c_int {
    if prog.is_null() || name.is_null() {
        return err(NVRTC_ERROR_INVALID_INPUT);
    }
    if let Some(n) = cstr(name) {
        (*prog).name_exprs.push(n.to_string());
    }
    err(NVRTC_SUCCESS)
}

/// `nvrtcGetLoweredName(nvrtcProgram, const char *name, const char **lowered)`
///
/// Our frontend does not mangle kernel names, so the lowered name is the name itself. Returning the
/// input is truthful here; returning NULL would make a caller think the symbol vanished.
#[no_mangle]
pub unsafe extern "C" fn nvrtcGetLoweredName(
    prog: *mut Program,
    name: *const c_char,
    lowered: *mut *const c_char,
) -> c_int {
    if prog.is_null() || name.is_null() || lowered.is_null() {
        return err(NVRTC_ERROR_INVALID_INPUT);
    }
    let p = &mut *prog;
    if !p.compiled {
        return err(NVRTC_ERROR_INVALID_PROGRAM);
    }
    let Some(n) = cstr(name) else {
        return err(NVRTC_ERROR_INVALID_INPUT);
    };
    if !p.name_exprs.iter().any(|e| e == n) {
        // Measured vendor behaviour: asking about a name never passed to AddNameExpression is an error.
        return err(NVRTC_ERROR_INVALID_INPUT);
    }
    *lowered = name;
    err(NVRTC_SUCCESS)
}

/// `nvrtcVersion(int *major, int *minor)` — measured to write **13** and **1**.
#[no_mangle]
pub unsafe extern "C" fn nvrtcVersion(major: *mut c_int, minor: *mut c_int) -> c_int {
    if major.is_null() || minor.is_null() {
        return err(NVRTC_ERROR_INVALID_INPUT);
    }
    *major = 13;
    *minor = 1;
    err(NVRTC_SUCCESS)
}

static ARCHS: [c_int; 1] = [89]; // sm_89, the arch this build targets

/// `nvrtcGetNumSupportedArchs(int *n)`
#[no_mangle]
pub unsafe extern "C" fn nvrtcGetNumSupportedArchs(n: *mut c_int) -> c_int {
    if n.is_null() {
        return err(NVRTC_ERROR_INVALID_INPUT);
    }
    *n = ARCHS.len() as c_int;
    err(NVRTC_SUCCESS)
}

/// `nvrtcGetSupportedArchs(int *archs)`
#[no_mangle]
pub unsafe extern "C" fn nvrtcGetSupportedArchs(archs: *mut c_int) -> c_int {
    if archs.is_null() {
        return err(NVRTC_ERROR_INVALID_INPUT);
    }
    for (i, a) in ARCHS.iter().enumerate() {
        *archs.add(i) = *a;
    }
    err(NVRTC_SUCCESS)
}

/// `nvrtcGetErrorString(nvrtcResult)`
#[no_mangle]
pub extern "C" fn nvrtcGetErrorString(code: c_int) -> *const c_char {
    let s: &CStr = match code {
        0 => c"no error",
        1 => c"out of memory",
        2 => c"program creation failure",
        3 => c"invalid input",
        4 => c"initialization error",
        5 => c"architecture mismatch",
        6 => c"compilation error",
        7 => c"invalid program",
        8 => c"invalid option",
        9 => c"jit compilation unsupported",
        10 => c"file not found",
        11 => c"no name expressions after compile",
        12 => c"no lowered names found",
        _ => c"unknown error",
    };
    s.as_ptr()
}

// CUBIN/LTOIR/OptiXIR: Refused, honestly. Producing an object file needs a real backend; our cubin
// writer is documented as not loadable (spec/oc-0023), so claiming success here would hand a caller
// bytes the driver cannot use.
#[no_mangle]
pub unsafe extern "C" fn nvrtcGetCUBINSize(_p: *mut Program, ret: *mut usize) -> c_int {
    if !ret.is_null() {
        *ret = 0;
    }
    err(NVRTC_ERROR_NOT_SUPPORTED)
}
#[no_mangle]
pub unsafe extern "C" fn nvrtcGetCUBIN(_p: *mut Program, _out: *mut c_char) -> c_int {
    err(NVRTC_ERROR_NOT_SUPPORTED)
}
#[no_mangle]
pub unsafe extern "C" fn nvrtcGetLTOIRSize(_p: *mut Program, ret: *mut usize) -> c_int {
    if !ret.is_null() {
        *ret = 0;
    }
    err(NVRTC_ERROR_NOT_SUPPORTED)
}
#[no_mangle]
pub unsafe extern "C" fn nvrtcGetLTOIR(_p: *mut Program, _out: *mut c_char) -> c_int {
    err(NVRTC_ERROR_NOT_SUPPORTED)
}
#[no_mangle]
pub unsafe extern "C" fn nvrtcGetOptiXIRSize(_p: *mut Program, ret: *mut usize) -> c_int {
    if !ret.is_null() {
        *ret = 0;
    }
    err(NVRTC_ERROR_NOT_SUPPORTED)
}
#[no_mangle]
pub unsafe extern "C" fn nvrtcGetOptiXIR(_p: *mut Program, _out: *mut c_char) -> c_int {
    err(NVRTC_ERROR_NOT_SUPPORTED)
}

// PCH heap sizing is a JIT-cache hint. Nothing in our path uses a PCH, so these succeed and report 0
// rather than failing a build over a cache setting.
#[no_mangle]
pub unsafe extern "C" fn nvrtcSetPCHHeapSize(_n: usize) -> c_int {
    err(NVRTC_SUCCESS)
}
#[no_mangle]
pub unsafe extern "C" fn nvrtcGetPCHHeapSize(ret: *mut usize) -> c_int {
    if ret.is_null() {
        return err(NVRTC_ERROR_INVALID_INPUT);
    }
    *ret = 0;
    err(NVRTC_SUCCESS)
}
#[no_mangle]
pub unsafe extern "C" fn nvrtcGetPCHHeapSizeRequired(prog: *mut Program, ret: *mut usize) -> c_int {
    if prog.is_null() || ret.is_null() {
        return err(NVRTC_ERROR_INVALID_INPUT);
    }
    *ret = 0;
    err(NVRTC_SUCCESS)
}
#[no_mangle]
pub unsafe extern "C" fn nvrtcGetPCHCreateStatus(prog: *mut Program) -> c_int {
    if prog.is_null() {
        return err(NVRTC_ERROR_INVALID_INPUT);
    }
    err(NVRTC_SUCCESS)
}
#[no_mangle]
pub unsafe extern "C" fn nvrtcSetFlowCallback(_cb: *mut c_void, _payload: *mut c_void) -> c_int {
    // The callback exists to report progress between compilation steps. We compile in one call, so
    // accepting and ignoring it is accurate: there are no intermediate steps to report.
    err(NVRTC_SUCCESS)
}

#[no_mangle]
pub extern "C" fn nvrtc_backend_name() -> *const c_char {
    c"onvrtc (OpenCUDA clean-room nvrtc; compiles with OpenCUDA's own compiler)".as_ptr()
}
