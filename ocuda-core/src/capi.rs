#![allow(unsafe_code)]

//! C ABI facade over `ocuda-core`.
//!
//! Integers and pointers only; no Rust type crosses the boundary except through these functions. The
//! C side (`libocuda`) exports the 17 measured `cu*` names and forwards here, so the **rules live in
//! Rust** and the C file is a symbol table — the same split used for `ocudart-core`.

use crate::abi::{Device, DeviceAttribute, Flags, Handle, LaunchKernelPrefix};
use crate::context::ContextManager;
use crate::device::DeviceManager;
use crate::memory::MemoryManager;
use crate::module::ModuleRegistry;
use crate::state::Handle as StateHandle;
use std::sync::Mutex;

/// The driver instance. A single global because the measured state is global (`.bss` flags), not
/// per-thread (`spec/re/libcuda.md` §12, §14).
pub struct Driver {
    pub devices: DeviceManager,
    pub memory: MemoryManager,
    pub modules: ModuleRegistry,
    pub contexts: ContextManager,
    pub state: StateHandle,
    pub initialised: bool,
}

impl Default for Driver {
    fn default() -> Self {
        Self {
            devices: DeviceManager::new(),
            memory: MemoryManager::new(),
            modules: ModuleRegistry::new(),
            contexts: ContextManager::new(),
            state: StateHandle::new(),
            initialised: false,
        }
    }
}

impl Driver {
    pub fn init(&mut self, attrs: (i32, i32, i32, u32)) -> i32 {
        let (major, minor, sm, count) = attrs;
        self.contexts.set_attributes(major, minor, sm);
        self.devices.initialise();
        self.devices.initialise_name();
        self.memory.initialise_device();
        self.memory.initialise_host();
        self.modules.initialise();
        self.contexts.initialise();
        self.state = StateHandle::new();
        self.initialised = true;
        // The device count is injected: what the vendor's enumeration reads was never established.
        self.devices.set_count(count);
        crate::entry::CUDA_SUCCESS
    }
}

static DRIVER: Mutex<Option<Driver>> = Mutex::new(None);

fn with<R>(f: impl FnOnce(&mut Driver) -> R, dflt: R) -> R {
    let mut g = DRIVER.lock().unwrap_or_else(|e| e.into_inner());
    let d = g.get_or_insert_with(Driver::default);
    f(d)
}

/// `cuInit(unsigned flags)`.
#[no_mangle]
pub extern "C" fn ocx_cu_init(_flags: u32) -> i32 {
    with(|d| d.init((8, 9, 24, 1)), 999)
}

/// `cuDeviceGetCount(int *count)`.
#[no_mangle]
pub extern "C" fn ocx_cu_device_get_count(out: *mut i32) -> i32 {
    with(
        |d| {
            if out.is_null() {
                return 1;
            }
            let mut n = 0u32;
            let cached = d.devices.cached_count();
            let rc = d.devices.get_count(Some(&mut n), || cached);
            // SAFETY: `out` was checked non-null above and the caller owns it.
            unsafe { *out = n as i32 };
            rc
        },
        999,
    )
}

/// `cuDeviceGetName(char *name, int len, CUdevice dev)`.
#[no_mangle]
pub extern "C" fn ocx_cu_device_get_name(name: *mut u8, len: i32, dev: i32) -> i32 {
    with(
        |d| {
            if name.is_null() {
                return 1;
            }
            let nm = d.devices.device_name();
            match d.devices.get_name(dev as i64, len, |_| Some(nm.clone())) {
                Ok(s) => {
                    let bytes = s.as_bytes();
                    // SAFETY: bounded by `len`, which `get_name` already validated fits.
                    unsafe {
                        std::ptr::copy_nonoverlapping(bytes.as_ptr(), name, bytes.len());
                        *name.add(bytes.len()) = 0;
                    }
                    0
                }
                Err(code) => code,
            }
        },
        999,
    )
}

/// `cuMemAlloc_v2(unsigned long long *ptr, size_t bytes)`.
#[no_mangle]
pub extern "C" fn ocx_cu_mem_alloc(out: *mut u64, bytes: u64) -> i32 {
    with(
        |d| {
            if out.is_null() {
                return 1;
            }
            let mut p = crate::abi::DevicePtr(0);
            let rc = d.memory.alloc(Some(&mut p), bytes);
            // SAFETY: non-null checked.
            unsafe { *out = p.0 };
            rc
        },
        999,
    )
}

/// `cuMemFree_v2(unsigned long long ptr)`.
#[no_mangle]
pub extern "C" fn ocx_cu_mem_free(ptr: u64) -> i32 {
    with(|d| d.memory.free(crate::abi::DevicePtr(ptr)), 999)
}

/// `cuMemcpyHtoD_v2 / DtoH_v2 / DtoD_v2(dst, src, count)` — one measured shape.
#[no_mangle]
pub extern "C" fn ocx_cu_memcpy(dst: u64, src: u64, count: u64) -> i32 {
    with(|d| d.memory.copy(dst, src, count, d.initialised), 999)
}

/// `cuMemsetD8_v2(unsigned long long dst, unsigned char value, size_t n)`.
#[no_mangle]
pub extern "C" fn ocx_cu_memset_d8(dst: u64, value: u8, n: u64) -> i32 {
    with(|d| d.memory.memset_d8(crate::abi::DevicePtr(dst), value, n, d.initialised), 999)
}

/// `cuMemHostAlloc(void **out, size_t bytes, unsigned flags)`.
#[no_mangle]
pub extern "C" fn ocx_cu_mem_host_alloc(out: *mut usize, bytes: u64, flags: u32) -> i32 {
    with(
        |d| {
            if out.is_null() {
                return 1;
            }
            let mut p = 0usize;
            let rc = d.memory.host_alloc(Some(&mut p), bytes, Flags(flags));
            // SAFETY: non-null checked.
            unsafe { *out = p };
            rc
        },
        999,
    )
}

/// `cuMemHostGetDevicePointer_v2(unsigned long long *out, void *host, unsigned flags)`.
#[no_mangle]
pub extern "C" fn ocx_cu_mem_host_get_device_pointer(
    out: *mut u64,
    host: usize,
    flags: u32,
) -> i32 {
    with(
        |d| {
            if out.is_null() {
                return 1;
            }
            let mut p = crate::abi::DevicePtr(0);
            let rc = d
                .memory
                .host_get_device_pointer(Some(&mut p), host, Flags(flags));
            // SAFETY: non-null checked.
            unsafe { *out = p.0 };
            rc
        },
        999,
    )
}

/// `cuMemFreeHost(void *ptr)`.
#[no_mangle]
pub extern "C" fn ocx_cu_mem_free_host(_ptr: usize) -> i32 {
    with(|_d| crate::entry::CUDA_SUCCESS, 999)
}

/// `cuModuleLoadData(void **out, const void *image)`.
#[no_mangle]
pub extern "C" fn ocx_cu_module_load_data(out: *mut u64, image: *const u8, len: u64) -> i32 {
    with(
        |d| {
            if out.is_null() {
                return 1;
            }
            let img: &[u8] = if image.is_null() || len == 0 {
                &[]
            } else {
                // SAFETY: caller supplies a valid buffer of `len` bytes.
                unsafe { std::slice::from_raw_parts(image, len as usize) }
            };
            let mut h = Handle(0);
            let rc = d.modules.load_data(Some(&mut h), img);
            // SAFETY: non-null checked.
            unsafe { *out = h.0 };
            rc
        },
        999,
    )
}

/// `cuModuleGetFunction(void **out, void *module, const char *name)`.
#[no_mangle]
pub extern "C" fn ocx_cu_module_get_function(out: *mut u64, module: u64, name: *const i8) -> i32 {
    with(
        |d| {
            if out.is_null() || name.is_null() {
                return 1;
            }
            // SAFETY: NUL-terminated string supplied by the caller.
            let s = unsafe { std::ffi::CStr::from_ptr(name) }.to_string_lossy().to_string();
            let mut h = Handle(0);
            let rc = d.modules.get_function(Some(&mut h), Handle(module), &s);
            // SAFETY: non-null checked.
            unsafe { *out = h.0 };
            rc
        },
        999,
    )
}

/// `cuLaunchKernel` — the measured prefix: one pointer, then five 32-bit ints.
#[no_mangle]
pub extern "C" fn ocx_cu_launch_kernel(
    func: u64,
    gx: i32,
    gy: i32,
    gz: i32,
    bx: i32,
    by: i32,
) -> i32 {
    with(
        |d| {
            let p = LaunchKernelPrefix {
                func: Handle(func),
                grid_x: gx,
                grid_y: gy,
                grid_z: gz,
                block_x: bx,
                block_y: by,
            };
            d.modules.launch(&p)
        },
        999,
    )
}

/// `cuCtxCreate_v2(void **out, unsigned flags, CUdevice dev)`.
#[no_mangle]
pub extern "C" fn ocx_cu_ctx_create(out: *mut u64, flags: u32, dev: i32) -> i32 {
    with(
        |d| {
            if out.is_null() {
                return 1;
            }
            let mut h = Handle(0);
            let rc = d.contexts.create(Some(&mut h), Flags(flags), Device(dev));
            // SAFETY: non-null checked.
            unsafe { *out = h.0 };
            rc
        },
        999,
    )
}

/// `cuCtxSynchronize()` — measured to take no argument it stores.
#[no_mangle]
pub extern "C" fn ocx_cu_ctx_synchronize() -> i32 {
    with(|d| d.contexts.synchronize(&mut d.state), 999)
}

/// `cuDeviceGetAttribute(int *out, int attr, CUdevice dev)`.
#[no_mangle]
pub extern "C" fn ocx_cu_device_get_attribute(out: *mut i32, attr: i32, dev: i32) -> i32 {
    with(
        |d| {
            if out.is_null() {
                return 1;
            }
            let mut v = 0i32;
            let rc = d.contexts.get_attribute(Some(&mut v), DeviceAttribute(attr), Device(dev));
            // SAFETY: non-null checked.
            unsafe { *out = v };
            rc
        },
        999,
    )
}

/// Supply the device profile. The platform layer calls this; nothing is probed.
///
/// Argument order follows the values a real host can read from sysfs or the driver: identity,
/// capability, memory size, and the two limits that decide whether a launch is legal.
#[no_mangle]
pub extern "C" fn ocx_set_device_profile(
    major: i32,
    minor: i32,
    sm_count: i32,
    total_mem: i64,
    shared_per_block: i32,
    warp_size: i32,
    max_threads_per_block: i32,
) -> i32 {
    with(
        |d| {
            let mut pr = crate::context::DeviceProfile::default();
            pr.major = major;
            pr.minor = minor;
            pr.sm_count = sm_count;
            pr.total_mem = total_mem;
            pr.shared_per_block = shared_per_block;
            pr.shared_per_sm = shared_per_block;
            pr.warp_size = warp_size;
            pr.max_threads_per_block = max_threads_per_block;
            pr.max_threads_per_sm = max_threads_per_block;
            pr.regs_per_block = pr.regs_per_block.max(1);
            pr.regs_per_sm = pr.regs_per_block;
            d.contexts.set_profile(pr);
            // The device count follows the profile: reporting a device but no profile, or the reverse,
            // are both states a caller cannot act on.
            d.devices.set_count(if sm_count > 0 { 1 } else { 0 });
            crate::entry::CUDA_SUCCESS
        },
        999,
    )
}

/// `cuDeviceTotalMem_v2(size_t *bytes, CUdevice dev)`.
#[no_mangle]
pub extern "C" fn ocx_cu_device_total_mem(out: *mut u64, _dev: i32) -> i32 {
    with(
        |d| {
            if out.is_null() {
                return 1;
            }
            let Some(p) = d.contexts.profile() else {
                // SAFETY: non-null checked.
                unsafe { *out = 0 };
                return 101;
            };
            // SAFETY: non-null checked.
            unsafe { *out = if p.total_mem > 0 { p.total_mem as u64 } else { 0 } };
            if p.total_mem > 0 { crate::entry::CUDA_SUCCESS } else { 999 }
        },
        999,
    )
}

/// Memory accounting: `(free, total)` in bytes. Free is `total - live`, derived from what was really
/// handed out rather than invented.
#[no_mangle]
pub extern "C" fn ocx_mem_info(out_free: *mut u64, out_total: *mut u64) -> i32 {
    with(
        |d| {
            let total = match d.contexts.profile() {
                Some(p) if p.total_mem > 0 => p.total_mem as u64,
                // No profile means no device, and inventing a capacity would be worse than saying so.
                _ => return 999,
            };
            let live = d.memory.live_bytes();
            // SAFETY: the two out-pointers are checked by the caller in ocrt; here each is optional.
            unsafe {
                if !out_total.is_null() { *out_total = total; }
                if !out_free.is_null() { *out_free = total.saturating_sub(live); }
            }
            crate::entry::CUDA_SUCCESS
        },
        999,
    )
}

/// Peak live allocation, for the "does this model fit" question.
#[no_mangle]
pub extern "C" fn ocx_mem_peak_bytes() -> u64 {
    with(|d| d.memory.peak_bytes(), 0)
}

/// Backend identity, so a caller can tell which implementation answered.
#[no_mangle]
pub extern "C" fn ocx_backend_name() -> *const i8 {
    c"ocuda-core (OpenCUDA clean-room, no libcuda)".as_ptr()
}
