//! open-furylibcuda — OpenCUDA driver-API runtime.
//!
//! Clean-room: implements the *documented* CUDA driver API surface (`cuInit`,
//! `cuDeviceGetAttribute`, `cuMemAlloc`, `cuModuleLoadData`, `cuLaunchKernel`)
//! plus `.oc` container loading. Written from the public API contract; contains
//! no decompiled vendor code.
//!
//! ## Why a backend trait
//!
//! The CUDA driver API is one interface with several possible implementations:
//!
//! | backend        | reaches hardware via        | status                       |
//! |----------------|-----------------------------|------------------------------|
//! | `NvidiaLibcuda`| `libcuda.so` (vendor)       | ✅ working today             |
//! | `Nouveau`      | `/dev/dri/renderD128` ioctl | 🔨 planned (needed for Kepler)|
//! | `Mock`         | nothing                     | ✅ for tests                 |
//!
//! `open-furylibcuda` picks one at startup, so the same `.oc` container runs on the
//! vendor driver (Turing+, including the local RTX 4060) and later on nouveau
//! for Kepler — which NVIDIA's open kernel modules do not cover.

use std::ffi::{c_char, c_int, c_void, CStr};
use std::sync::OnceLock;

pub type CuResult = c_int;
pub const CUDA_SUCCESS: CuResult = 0;
pub const CUDA_ERROR_INVALID_VALUE: CuResult = 1;
pub const CUDA_ERROR_NOT_SUPPORTED: CuResult = 801;

/// `cuDeviceGetAttribute` ids we expose (documented values).
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;

// ---------------------------------------------------------------------------
// dynamic loading of libcuda.so (no crates; raw dlopen/dlsym)
// ---------------------------------------------------------------------------
extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *mut c_char;
}
const RTLD_NOW: c_int = 2;

fn sym(handle: *mut c_void, name: &str) -> *mut c_void {
    let c = std::ffi::CString::new(name).unwrap();
    let p = unsafe { dlsym(handle, c.as_ptr()) };
    if p.is_null() {
        let e = unsafe { dlerror() };
        let msg = if e.is_null() { "unknown".into() } else {
            unsafe { CStr::from_ptr(e) }.to_string_lossy().to_string()
        };
        eprintln!("[open-furylibcuda] missing symbol {name}: {msg}");
    }
    p
}

// ---------------------------------------------------------------------------
// backend
// ---------------------------------------------------------------------------
pub trait Backend: Send + Sync {
    fn name(&self) -> &'static str;
    fn init(&self) -> CuResult;
    fn device_count(&self) -> Result<c_int, CuResult>;
    fn device_name(&self, dev: c_int) -> Result<String, CuResult>;
    fn attribute(&self, attr: c_int, dev: c_int) -> Result<c_int, CuResult>;
    fn ctx_create(&self, dev: c_int) -> Result<*mut c_void, CuResult>;
    fn mem_alloc(&self, bytes: usize) -> Result<u64, CuResult>;
    fn mem_free(&self, ptr: u64) -> CuResult;
    fn htod(&self, dst: u64, src: *const c_void, bytes: usize) -> CuResult;
    fn dtoh(&self, dst: *mut c_void, src: u64, bytes: usize) -> CuResult;
    fn d2d(&self, dst: u64, src: u64, bytes: usize) -> CuResult;
    fn host_alloc(&self, bytes: usize, flags: u32) -> Result<*mut c_void, CuResult>;
    fn host_devptr(&self, host: *mut c_void) -> Result<u64, CuResult>;
    fn host_free(&self, host: *mut c_void) -> CuResult;
    fn module_load(&self, image: &[u8]) -> Result<*mut c_void, CuResult>;
    fn function(&self, module: *mut c_void, name: &str) -> Result<*mut c_void, CuResult>;
    fn launch(&self, f: *mut c_void, grid: [u32; 3], block: [u32; 3],
              shared: u32, params: *mut *mut c_void) -> CuResult;
    fn sync(&self) -> CuResult;
}

/// Backend backed by the vendor `libcuda.so`. This is the *driver API*, which is
/// a documented interface — using it is not reverse engineering.
pub struct NvidiaLibcuda {
    pub lib: *mut c_void,
    pub cuInit: unsafe extern "C" fn(u32) -> CuResult,
    pub cuDeviceGetCount: unsafe extern "C" fn(*mut c_int) -> CuResult,
    pub cuDeviceGetName: unsafe extern "C" fn(*mut c_char, c_int, c_int) -> CuResult,
    pub cuDeviceGetAttribute: unsafe extern "C" fn(*mut c_int, c_int, c_int) -> CuResult,
    pub cuModuleLoadData: unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> CuResult,
    pub cuModuleGetFunction: unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> CuResult,
    pub cuLaunchKernel: unsafe extern "C" fn(*mut c_void, u32, u32, u32, u32, u32, u32,
                                             u32, *mut c_void, *mut *mut c_void, *mut *mut c_void) -> CuResult,
    pub cuCtxSynchronize: unsafe extern "C" fn() -> CuResult,
    pub cuCtxCreate_v2: unsafe extern "C" fn(*mut *mut c_void, u32, c_int) -> CuResult,
    pub cuMemAlloc_v2: unsafe extern "C" fn(*mut u64, usize) -> CuResult,
    pub cuMemFree_v2: unsafe extern "C" fn(u64) -> CuResult,
    pub cuMemcpyHtoD_v2: unsafe extern "C" fn(u64, *const c_void, usize) -> CuResult,
    pub cuMemcpyDtoH_v2: unsafe extern "C" fn(*mut c_void, u64, usize) -> CuResult,
    pub cuMemcpyDtoD_v2: unsafe extern "C" fn(u64, u64, usize) -> CuResult,
    pub cuMemHostAlloc: unsafe extern "C" fn(*mut *mut c_void, usize, u32) -> CuResult,
    pub cuMemHostGetDevicePointer_v2: unsafe extern "C" fn(*mut u64, *mut c_void, u32) -> CuResult,
    pub cuMemFreeHost: unsafe extern "C" fn(*mut c_void) -> CuResult,
}

unsafe impl Send for NvidiaLibcuda {}
unsafe impl Sync for NvidiaLibcuda {}

impl NvidiaLibcuda {
    pub fn open() -> Option<Self> {
        let name = std::ffi::CString::new("libcuda.so.1").unwrap();
        let lib = unsafe { dlopen(name.as_ptr(), RTLD_NOW) };
        if lib.is_null() {
            return None;
        }
        macro_rules! f {
            ($n:expr) => {{
                let p = sym(lib, $n);
                if p.is_null() { return None; }
                unsafe { std::mem::transmute(p) }
            }};
        }
        Some(Self {
            lib,
            cuInit: f!("cuInit"),
            cuDeviceGetCount: f!("cuDeviceGetCount"),
            cuDeviceGetName: f!("cuDeviceGetName"),
            cuDeviceGetAttribute: f!("cuDeviceGetAttribute"),
            cuModuleLoadData: f!("cuModuleLoadData"),
            cuModuleGetFunction: f!("cuModuleGetFunction"),
            cuLaunchKernel: f!("cuLaunchKernel"),
            cuCtxSynchronize: f!("cuCtxSynchronize"),
            cuCtxCreate_v2: f!("cuCtxCreate_v2"),
            cuMemAlloc_v2: f!("cuMemAlloc_v2"),
            cuMemFree_v2: f!("cuMemFree_v2"),
            cuMemcpyHtoD_v2: f!("cuMemcpyHtoD_v2"),
            cuMemcpyDtoH_v2: f!("cuMemcpyDtoH_v2"),
            cuMemcpyDtoD_v2: f!("cuMemcpyDtoD_v2"),
            cuMemHostAlloc: f!("cuMemHostAlloc"),
            cuMemHostGetDevicePointer_v2: f!("cuMemHostGetDevicePointer_v2"),
            cuMemFreeHost: f!("cuMemFreeHost"),
        })
    }
}

impl Backend for NvidiaLibcuda {
    fn name(&self) -> &'static str { "nvidia-libcuda" }
    fn init(&self) -> CuResult { unsafe { (self.cuInit)(0) } }
    fn device_count(&self) -> Result<c_int, CuResult> {
        let mut n: c_int = 0;
        let r = unsafe { (self.cuDeviceGetCount)(&mut n) };
        if r == CUDA_SUCCESS { Ok(n) } else { Err(r) }
    }
    fn device_name(&self, dev: c_int) -> Result<String, CuResult> {
        let mut buf = [0i8; 256];
        let r = unsafe { (self.cuDeviceGetName)(buf.as_mut_ptr(), 256, dev) };
        if r != CUDA_SUCCESS { return Err(r); }
        Ok(unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().to_string())
    }
    fn attribute(&self, attr: c_int, dev: c_int) -> Result<c_int, CuResult> {
        let mut v: c_int = 0;
        let r = unsafe { (self.cuDeviceGetAttribute)(&mut v, attr, dev) };
        if r == CUDA_SUCCESS { Ok(v) } else { Err(r) }
    }
    fn ctx_create(&self, dev: c_int) -> Result<*mut c_void, CuResult> {
        let mut c: *mut c_void = std::ptr::null_mut();
        let r = unsafe { (self.cuCtxCreate_v2)(&mut c, 0, dev) };
        if r == CUDA_SUCCESS { Ok(c) } else { Err(r) }
    }
    fn mem_alloc(&self, bytes: usize) -> Result<u64, CuResult> {
        let mut p: u64 = 0;
        let r = unsafe { (self.cuMemAlloc_v2)(&mut p, bytes) };
        if r == CUDA_SUCCESS { Ok(p) } else { Err(r) }
    }
    fn mem_free(&self, ptr: u64) -> CuResult { unsafe { (self.cuMemFree_v2)(ptr) } }
    fn htod(&self, dst: u64, src: *const c_void, bytes: usize) -> CuResult {
        unsafe { (self.cuMemcpyHtoD_v2)(dst, src, bytes) }
    }
    fn dtoh(&self, dst: *mut c_void, src: u64, bytes: usize) -> CuResult {
        unsafe { (self.cuMemcpyDtoH_v2)(dst, src, bytes) }
    }
    fn d2d(&self, dst: u64, src: u64, bytes: usize) -> CuResult {
        unsafe { (self.cuMemcpyDtoD_v2)(dst, src, bytes) }
    }
    fn host_alloc(&self, bytes: usize, flags: u32) -> Result<*mut c_void, CuResult> {
        let mut p: *mut c_void = std::ptr::null_mut();
        let r = unsafe { (self.cuMemHostAlloc)(&mut p, bytes, flags) };
        if r == CUDA_SUCCESS { Ok(p) } else { Err(r) }
    }
    fn host_devptr(&self, host: *mut c_void) -> Result<u64, CuResult> {
        let mut d: u64 = 0;
        let r = unsafe { (self.cuMemHostGetDevicePointer_v2)(&mut d, host, 0) };
        if r == CUDA_SUCCESS { Ok(d) } else { Err(r) }
    }
    fn host_free(&self, host: *mut c_void) -> CuResult {
        unsafe { (self.cuMemFreeHost)(host) }
    }
    fn module_load(&self, image: &[u8]) -> Result<*mut c_void, CuResult> {
        let mut m: *mut c_void = std::ptr::null_mut();
        let r = unsafe { (self.cuModuleLoadData)(&mut m, image.as_ptr() as *const c_void) };
        if r == CUDA_SUCCESS { Ok(m) } else { Err(r) }
    }
    fn function(&self, module: *mut c_void, name: &str) -> Result<*mut c_void, CuResult> {
        let c = std::ffi::CString::new(name).unwrap();
        let mut f: *mut c_void = std::ptr::null_mut();
        let r = unsafe { (self.cuModuleGetFunction)(&mut f, module, c.as_ptr()) };
        if r == CUDA_SUCCESS { Ok(f) } else { Err(r) }
    }
    fn launch(&self, f: *mut c_void, grid: [u32; 3], block: [u32; 3],
              shared: u32, params: *mut *mut c_void) -> CuResult {
        unsafe {
            (self.cuLaunchKernel)(f, grid[0], grid[1], grid[2], block[0], block[1], block[2],
                                  shared, std::ptr::null_mut(), params, std::ptr::null_mut())
        }
    }
    fn sync(&self) -> CuResult { unsafe { (self.cuCtxSynchronize)() } }
}

// ---------------------------------------------------------------------------
// .oc container parsing (minimal, matches ocmc v1)
// ---------------------------------------------------------------------------
pub const OC_MAGIC: &[u8; 8] = b"OCUDA\0\0\0";

/// Return the loadable image (`\.cubin` preferred, else `.ptx`) from a `.oc`.
pub fn oc_extract_image(bytes: &[u8]) -> Result<(String, Vec<u8>), String> {
    if bytes.len() < 32 || &bytes[0..8] != OC_MAGIC {
        return Err("not an .oc container".into());
    }
    let count = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]) as usize;
    let table = u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]) as usize;
    let names_off = u64::from_le_bytes([
        bytes[24], bytes[25], bytes[26], bytes[27], bytes[28], bytes[29], bytes[30], bytes[31],
    ]) as usize;
    if table + count * 16 > bytes.len() || names_off > bytes.len() {
        return Err("corrupt section table".into());
    }
    let mut cubin: Option<Vec<u8>> = None;
    let mut ptx: Option<Vec<u8>> = None;
    for i in 0..count {
        let p = table + i * 16;
        let no = u32::from_le_bytes([bytes[p], bytes[p + 1], bytes[p + 2], bytes[p + 3]]) as usize;
        let off = u32::from_le_bytes([bytes[p + 4], bytes[p + 5], bytes[p + 6], bytes[p + 7]]) as usize;
        let len = u32::from_le_bytes([bytes[p + 8], bytes[p + 9], bytes[p + 10], bytes[p + 11]]) as usize;
        let nb = &bytes[names_off..];
        if no >= nb.len() || off + len > bytes.len() { return Err("corrupt section".into()); }
        let end = nb[no..].iter().position(|&x| x == 0).unwrap_or(0) + no;
        let name = String::from_utf8_lossy(&nb[no..end]).to_string();
        match name.as_str() {
            ".cubin" => cubin = Some(bytes[off..off + len].to_vec()),
            ".ptx" => ptx = Some(bytes[off..off + len].to_vec()),
            _ => {}
        }
    }
    if let Some(c) = cubin { return Ok(("cubin".into(), c)); }
    if let Some(t) = ptx { return Ok(("ptx".into(), t)); }
    Err("no .cubin or .ptx section (source-only container; lower it first)".into())
}

pub mod native;

// ---------------------------------------------------------------------------
// global runtime
// ---------------------------------------------------------------------------
static RT: OnceLock<Box<dyn Backend>> = OnceLock::new();

fn backend() -> Result<&'static Box<dyn Backend>, CuResult> {
    RT.get().ok_or(CUDA_ERROR_INVALID_VALUE)
}

pub fn install(b: Box<dyn Backend>) {
    let _ = RT.set(b);
}

/// Which backend to use.
///
/// OpenCUDA is dependency-free, so the **native** backend is the default and the vendor
/// library is never loaded unless explicitly asked for. `libcuda.so` is NVIDIA's closed
/// user-space driver; linking it in silently makes every benchmark a measurement of their
/// driver rather than of ours.
///
/// * default            -> native (DRM), no vendor library
/// * `OC_VENDOR_DRIVER=1` -> vendor shim via `libcuda.so`, for drop-in testing only
pub fn vendor_allowed() -> bool {
    match std::env::var("OC_VENDOR_DRIVER") {
        Ok(v) => v == "1" || v.eq_ignore_ascii_case("true"),
        Err(_) => false,
    }
}

/// Initialise the runtime.
///
/// The native backend is not implemented yet, and this function says so rather than falling
/// back to the vendor library, because a silent fallback would make every OpenCUDA
/// measurement a measurement of NVIDIA's driver.
pub fn init_default() -> CuResult {
    if RT.get().is_some() { return CUDA_SUCCESS; }
    if !vendor_allowed() {
        // Native path: report the real state. No vendor library is opened.
        match crate::native::NativeDrm::probe() {
            Ok(()) => return CUDA_SUCCESS,
            Err(msg) => {
                eprintln!("[open-furylibcuda] native backend unavailable: {msg}");
                eprintln!("[open-furylibcuda] set OC_VENDOR_DRIVER=1 to use the vendor shim (NOT dependency-free)");
                return CUDA_ERROR_NOT_SUPPORTED;
            }
        }
    }
    eprintln!("[open-furylibcuda] OC_VENDOR_DRIVER=1 - using libcuda.so. This is NOT a dependency-free path.");
    match NvidiaLibcuda::open() {
        Some(n) => {
            let r = n.init();
            if r != CUDA_SUCCESS { return r; }
            let _ = RT.set(Box::new(n));
            CUDA_SUCCESS
        }
        None => CUDA_ERROR_NOT_SUPPORTED,
    }
}

// ---------------------------------------------------------------------------
// C ABI
// ---------------------------------------------------------------------------
#[no_mangle]
pub extern "C" fn ocVersion() -> *const c_char {
    c"open-furylibcuda 0.1 (OpenCUDA, clean-room)".as_ptr()
}

#[no_mangle]
pub extern "C" fn ocBackendName() -> *const c_char {
    match backend() {
        Ok(b) => {
            // stable static strings only
            match b.name() {
                "nvidia-libcuda" => c"nvidia-libcuda".as_ptr(),
                "mock" => c"mock".as_ptr(),
                _ => c"unknown".as_ptr(),
            }
        }
        Err(_) => c"(uninitialised)".as_ptr(),
    }
}

#[no_mangle]
pub extern "C" fn cuInit(flags: u32) -> CuResult {
    let _ = flags;
    init_default()
}

#[no_mangle]
pub extern "C" fn cuDeviceGetCount(count: *mut c_int) -> CuResult {
    match backend().and_then(|b| b.device_count().map_err(|e| e)) {
        Ok(n) => { unsafe { *count = n }; CUDA_SUCCESS }
        Err(e) => e,
    }
}

#[no_mangle]
pub extern "C" fn cuDeviceGetAttribute(value: *mut c_int, attr: c_int, dev: c_int) -> CuResult {
    match backend().and_then(|b| b.attribute(attr, dev).map_err(|e| e)) {
        Ok(v) => { unsafe { *value = v }; CUDA_SUCCESS }
        Err(e) => e,
    }
}

#[no_mangle]
pub extern "C" fn cuDeviceGetName(buf: *mut c_char, len: c_int, dev: c_int) -> CuResult {
    let name = match backend().and_then(|b| b.device_name(dev).map_err(|e| e)) {
        Ok(n) => n,
        Err(e) => return e,
    };
    let bytes = name.as_bytes();
    let n = bytes.len().min((len as usize).saturating_sub(1));
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr() as *const c_char, buf, n);
        *buf.add(n) = 0;
    }
    CUDA_SUCCESS
}

#[no_mangle]
pub extern "C" fn cuCtxCreate_v2(ctx: *mut *mut c_void, flags: u32, dev: c_int) -> CuResult {
    let _ = flags;
    if backend().is_err() {
        let r = init_default();
        if r != CUDA_SUCCESS { return r; }
    }
    match backend().and_then(|b| b.ctx_create(dev).map_err(|e| e)) {
        Ok(c) => { unsafe { *ctx = c }; CUDA_SUCCESS }
        Err(e) => e,
    }
}

#[no_mangle]
pub extern "C" fn cuMemAlloc_v2(ptr: *mut u64, bytes: usize) -> CuResult {
    match backend().and_then(|b| b.mem_alloc(bytes).map_err(|e| e)) {
        Ok(p) => { unsafe { *ptr = p }; CUDA_SUCCESS }
        Err(e) => e,
    }
}

#[no_mangle]
pub extern "C" fn cuMemFree_v2(ptr: u64) -> CuResult {
    match backend() { Ok(b) => b.mem_free(ptr), Err(e) => e }
}

#[no_mangle]
pub extern "C" fn cuMemcpyHtoD_v2(dst: u64, src: *const c_void, bytes: usize) -> CuResult {
    match backend() { Ok(b) => b.htod(dst, src, bytes), Err(e) => e }
}

#[no_mangle]
pub extern "C" fn cuMemcpyDtoH_v2(dst: *mut c_void, src: u64, bytes: usize) -> CuResult {
    match backend() { Ok(b) => b.dtoh(dst, src, bytes), Err(e) => e }
}

/// Load a module from a `.oc` container (our format) or a raw cubin/PTX.
#[no_mangle]
pub extern "C" fn cuMemcpyDtoD_v2(dst: u64, src: u64, bytes: usize) -> CuResult {
    match backend() { Ok(b) => b.d2d(dst, src, bytes), Err(e) => e }
}

#[no_mangle]
pub extern "C" fn cuMemHostAlloc(p: *mut *mut c_void, bytes: usize, flags: u32) -> CuResult {
    match backend().and_then(|b| b.host_alloc(bytes, flags).map_err(|e| e)) {
        Ok(h) => { unsafe { *p = h }; CUDA_SUCCESS }
        Err(e) => e,
    }
}

#[no_mangle]
pub extern "C" fn cuMemHostGetDevicePointer_v2(d: *mut u64, host: *mut c_void, flags: u32) -> CuResult {
    let _ = flags;
    match backend().and_then(|b| b.host_devptr(host).map_err(|e| e)) {
        Ok(v) => { unsafe { *d = v }; CUDA_SUCCESS }
        Err(e) => e,
    }
}

#[no_mangle]
pub extern "C" fn cuMemFreeHost(host: *mut c_void) -> CuResult {
    match backend() { Ok(b) => b.host_free(host), Err(e) => e }
}

#[no_mangle]
pub extern "C" fn ocModuleLoad(module: *mut *mut c_void, image: *const c_void, len: usize) -> CuResult {
    if image.is_null() || module.is_null() { return CUDA_ERROR_INVALID_VALUE; }
    let bytes = unsafe { std::slice::from_raw_parts(image as *const u8, len) };
    let loadable: Vec<u8> = if bytes.len() >= 8 && &bytes[0..8] == OC_MAGIC {
        match oc_extract_image(bytes) {
            Ok((_kind, v)) => v,
            Err(e) => { eprintln!("[open-furylibcuda] {e}"); return CUDA_ERROR_NOT_SUPPORTED; }
        }
    } else {
        bytes.to_vec()
    };

    // cuModuleLoadData takes PTX as a NUL-terminated C string, not a length-
    // delimited buffer. A container section is exactly sized, so a PTX image
    // must be re-terminated or the driver reads past the end -> INVALID_PTX.
    let mut loadable = loadable;
    if loadable.starts_with(b".version") && loadable.last() != Some(&0) {
        loadable.push(0);
    }
    let b = match backend() { Ok(b) => b, Err(e) => return e };
    match b.module_load(&loadable) {
        Ok(m) => { unsafe { *module = m }; CUDA_SUCCESS }
        Err(e) => e,
    }
}

#[no_mangle]
pub extern "C" fn ocModuleGetFunction(f: *mut *mut c_void, module: *mut c_void, name: *const c_char) -> CuResult {
    let b = match backend() { Ok(b) => b, Err(e) => return e };
    let n = unsafe { CStr::from_ptr(name) }.to_string_lossy().to_string();
    match b.function(module, &n) {
        Ok(p) => { unsafe { *f = p }; CUDA_SUCCESS }
        Err(e) => e,
    }
}

#[no_mangle]
pub extern "C" fn ocLaunch(f: *mut c_void, gx: u32, gy: u32, gz: u32,
                           bx: u32, by: u32, bz: u32, shared: u32,
                           params: *mut *mut c_void) -> CuResult {
    match backend() {
        Ok(b) => b.launch(f, [gx, gy, gz], [bx, by, bz], shared, params),
        Err(e) => e,
    }
}

#[no_mangle]
pub extern "C" fn ocSync() -> CuResult {
    match backend() { Ok(b) => b.sync(), Err(e) => e }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_cubin_from_container() {
        // minimal synthetic .oc with one .cubin section
        let payload = b"FAKE-CUBIN";
        let mut out = Vec::new();
        out.extend_from_slice(OC_MAGIC);
        out.extend_from_slice(&1u16.to_le_bytes());   // version
        out.extend_from_slice(&32u16.to_le_bytes());  // header size
        out.extend_from_slice(&0u32.to_le_bytes());   // flags
        out.extend_from_slice(&1u32.to_le_bytes());   // count
        out.extend_from_slice(&32u32.to_le_bytes());  // table off
        let names_off = (32 + 16 + payload.len()) as u64;
        out.extend_from_slice(&names_off.to_le_bytes());
        // table entry: name_off=0, off, len, crc
        out.extend_from_slice(&0u32.to_le_bytes());
        let off = (32 + 16) as u32;
        out.extend_from_slice(&off.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(payload);
        out.extend_from_slice(b".cubin\0");

        let (kind, data) = oc_extract_image(&out).expect("extract");
        assert_eq!(kind, "cubin");
        assert_eq!(data, payload);
    }

    #[test]
    fn rejects_non_container() {
        assert!(oc_extract_image(b"nope").is_err());
    }
}
