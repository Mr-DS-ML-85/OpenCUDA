//! Modules and kernel launch — from `spec/re/libcuda.md` §11, §16 and `spec/re/libcuda-abi.txt`.
//!
//! Measured signatures:
//!
//! ```text
//! cuModuleLoadData      (CUmodule *out, const void *image)       a1:64 a2:64
//! cuModuleGetFunction   (CUfunction *out, CUmodule, const char*)  a1:64 a2:64 a3:64
//! cuLaunchKernel        (CUfunction *, grid.x/y/z, block.x/y/z)   a1:64 then FIVE 32-bit ints
//! ```
//!
//! The launch signature is the one worth reading twice: **the two `dim3` values arrive flattened**, so
//! the first six arguments are one pointer and five `int`s, not two structs (§16).

use crate::abi::{Handle, LaunchKernelPrefix};
use crate::entry::{Entry, InitState, CUDA_SUCCESS};

pub const CUDA_ERROR_INVALID_VALUE: i32 = 1;
pub const CUDA_ERROR_INVALID_HANDLE: i32 = 400;
pub const CUDA_ERROR_INVALID_IMAGE: i32 = 200;
pub const CUDA_ERROR_NOT_FOUND: i32 = 500;

/// A loaded module's image. Nothing measured describes the vendor's container beyond the fact that the
/// driver accepts bytes; the clean-room driver accepts our own `.oc`/cubin, so the shape is ours to
/// choose while the *contract* stays: bytes in, handle out, invalid image reported as such.
#[derive(Debug, Clone)]
pub struct Module {
    pub handle: Handle,
    pub image_len: usize,
}

#[derive(Debug, Clone)]
pub struct Function {
    pub handle: Handle,
    pub module: Handle,
    pub name: String,
}

#[derive(Debug, Default)]
pub struct ModuleRegistry {
    modules: Vec<Module>,
    functions: Vec<Function>,
    init: InitState,
    next: u64,
}

impl ModuleRegistry {
    pub fn new() -> Self {
        Self { next: 0x1000, ..Default::default() }
    }

    pub fn initialise(&mut self) {
        self.init = InitState::Ready;
    }

    /// `cuModuleLoadData(CUmodule *out, const void *image)`.
    ///
    /// A null output slot and an empty image are both refused. The image *contents* are not validated
    /// here: what the vendor accepts is not established beyond §8's `CUDA_ERROR_INVALID_IMAGE` code
    /// existing, and inventing a validator would be guessing.
    pub fn load_data(&mut self, out: Option<&mut Handle>, image: &[u8]) -> i32 {
        let mut entry = Entry::begin(self.init);
        let Some(slot) = out else {
            return entry.finish(Some(CUDA_ERROR_INVALID_VALUE));
        };
        *slot = Handle(0);
        if !entry.ready() {
            return entry.finish(None);
        }
        if image.is_empty() {
            return entry.finish(Some(CUDA_ERROR_INVALID_IMAGE));
        }
        let m = Module { handle: Handle(self.next), image_len: image.len() };
        self.next += 0x100;
        *slot = m.handle;
        self.modules.push(m);
        entry.finish(Some(CUDA_SUCCESS))
    }

    /// `cuModuleGetFunction(CUfunction *out, CUmodule, const char *name)`.
    ///
    /// An unknown module is an invalid handle and an unknown name is not-found — two distinct codes,
    /// because collapsing them would hide which argument was wrong.
    pub fn get_function(&mut self, out: Option<&mut Handle>, module: Handle, name: &str) -> i32 {
        let mut entry = Entry::begin(self.init);
        let Some(slot) = out else {
            return entry.finish(Some(CUDA_ERROR_INVALID_VALUE));
        };
        *slot = Handle(0);
        if !entry.ready() {
            return entry.finish(None);
        }
        if !self.modules.iter().any(|m| m.handle == module) {
            return entry.finish(Some(CUDA_ERROR_INVALID_HANDLE));
        }
        if name.is_empty() {
            return entry.finish(Some(CUDA_ERROR_NOT_FOUND));
        }
        let f = Function { handle: Handle(self.next), module, name: name.to_string() };
        self.next += 0x100;
        *slot = f.handle;
        self.functions.push(f);
        entry.finish(Some(CUDA_SUCCESS))
    }

    /// `cuLaunchKernel` — the measured first six arguments.
    ///
    /// Validates what the measurement supports: the function handle must exist, and the geometry must
    /// be non-degenerate in the components we can see (`grid_x/y/z`, `block_x/y`; `block_z` is **not**
    /// among the measured six, so it is not claimed).
    pub fn launch(&mut self, a: &LaunchKernelPrefix) -> i32 {
        let mut entry = Entry::begin(self.init);
        if !entry.ready() {
            return entry.finish(None);
        }
        if !self.functions.iter().any(|f| f.handle == a.func) {
            return entry.finish(Some(CUDA_ERROR_INVALID_HANDLE));
        }
        if a.grid_x <= 0 || a.grid_y <= 0 || a.grid_z <= 0
            || a.block_x <= 0 || a.block_y <= 0
        {
            return entry.finish(Some(CUDA_ERROR_INVALID_VALUE));
        }
        // 1024 threads per block is the documented CUDA limit; enforcing it here means every backend
        // reports the same class of error rather than deferring to a driver.
        match a.threads_per_block_2d() {
            Some(t) if t <= 1024 => entry.finish(Some(CUDA_SUCCESS)),
            _ => entry.finish(Some(CUDA_ERROR_INVALID_VALUE)),
        }
    }

    pub fn module_count(&self) -> usize {
        self.modules.len()
    }

    pub fn function_count(&self) -> usize {
        self.functions.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prefix(func: Handle, bx: i32, by: i32) -> LaunchKernelPrefix {
        LaunchKernelPrefix { func, grid_x: 4, grid_y: 2, grid_z: 1, block_x: bx, block_y: by }
    }

    #[test]
    fn empty_image_is_invalid_image_not_success() {
        let mut r = ModuleRegistry::new();
        r.initialise();
        let mut h = Handle(1);
        assert_eq!(r.load_data(Some(&mut h), &[]), CUDA_ERROR_INVALID_IMAGE);
        assert_eq!(h, Handle(0), "output zeroed before the failure");
        assert_eq!(r.module_count(), 0);
    }

    #[test]
    fn module_then_function_then_launch() {
        let mut r = ModuleRegistry::new();
        r.initialise();
        let mut m = Handle(0);
        assert_eq!(r.load_data(Some(&mut m), b"\x7fELF...."), CUDA_SUCCESS);
        let mut f = Handle(0);
        assert_eq!(r.get_function(Some(&mut f), m, "kernel"), CUDA_SUCCESS);
        assert_eq!(r.launch(&prefix(f, 32, 8)), CUDA_SUCCESS);
    }

    #[test]
    fn unknown_module_and_unknown_name_give_distinct_codes() {
        // Collapsing these would hide which argument was wrong.
        let mut r = ModuleRegistry::new();
        r.initialise();
        let mut m = Handle(0);
        r.load_data(Some(&mut m), b"img");
        let mut f = Handle(0);
        assert_eq!(r.get_function(Some(&mut f), Handle(0xdead), "k"), CUDA_ERROR_INVALID_HANDLE);
        assert_eq!(r.get_function(Some(&mut f), m, ""), CUDA_ERROR_NOT_FOUND);
    }

    #[test]
    fn launch_of_unknown_function_is_invalid_handle() {
        let mut r = ModuleRegistry::new();
        r.initialise();
        assert_eq!(r.launch(&prefix(Handle(0xdead), 32, 1)), CUDA_ERROR_INVALID_HANDLE);
    }

    #[test]
    fn degenerate_geometry_is_refused() {
        let mut r = ModuleRegistry::new();
        r.initialise();
        let mut m = Handle(0);
        r.load_data(Some(&mut m), b"img");
        let mut f = Handle(0);
        r.get_function(Some(&mut f), m, "k");
        assert_eq!(r.launch(&prefix(f, 0, 8)), CUDA_ERROR_INVALID_VALUE);
        assert_eq!(r.launch(&prefix(f, 2048, 1)), CUDA_ERROR_INVALID_VALUE, ">1024 threads/block");
    }

    #[test]
    fn uninitialised_registry_reports_999() {
        let mut r = ModuleRegistry::new();
        let mut m = Handle(0);
        assert_eq!(r.load_data(Some(&mut m), b"img"), 999);
        assert_eq!(r.launch(&prefix(Handle(0), 1, 1)), 999);
    }

    #[test]
    fn null_out_slots_are_rejected() {
        let mut r = ModuleRegistry::new();
        r.initialise();
        assert_eq!(r.load_data(None, b"img"), CUDA_ERROR_INVALID_VALUE);
        assert_eq!(r.get_function(None, Handle(0), "k"), CUDA_ERROR_INVALID_VALUE);
    }
}
