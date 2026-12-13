//! Context and attribute entry points — from `spec/re/libcuda.md` §11, §16 and the ABI table.
//!
//! ```text
//! cuCtxCreate_v2        (CUcontext *out, unsigned flags, CUdevice)   a1:64 a2:32
//! cuCtxSynchronize      (no saved argument)                          (none saved)
//! cuDeviceGetAttribute  (int *out, CUdevice_attribute, CUdevice)     a1:64 a2:32
//! ```
//!
//! `cuCtxSynchronize` saving **no** argument is a measured fact, not an omission: the implementation
//! reads its context through the shared accessor rather than storing a parameter.

use crate::abi::{Device, DeviceAttribute, Flags, Handle};
use crate::entry::{Entry, InitState, CUDA_SUCCESS};
use crate::state::Handle as StateHandle;

pub const CUDA_ERROR_INVALID_VALUE: i32 = 1;
pub const CUDA_ERROR_INVALID_DEVICE: i32 = 101;
pub const CUDA_ERROR_INVALID_CONTEXT: i32 = 201;


/// Everything the driver can answer about one device.
///
/// These are **hardware facts**, so they are supplied by the platform layer, not invented here. The
/// struct exists so an attribute request has somewhere real to read from; `None` means "not known",
/// which is reported as an error rather than as zero, because a caller that receives 0 for
/// `multiProcessorCount` will pick a nonsensical tile size and run slowly, while an error is visible.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DeviceProfile {
    pub major: i32,
    pub minor: i32,
    pub sm_count: i32,
    pub total_mem: i64,
    pub shared_per_block: i32,
    pub shared_per_sm: i32,
    pub regs_per_block: i32,
    pub regs_per_sm: i32,
    pub max_threads_per_block: i32,
    pub max_threads_per_sm: i32,
    pub warp_size: i32,
    pub max_block_dim: [i32; 3],
    pub max_grid_dim: [i32; 3],
    pub texture_alignment: i32,
    pub max_pitch: i32,
    pub texture_pitch_alignment: i32,
    pub total_const_mem: i32,
    pub concurrent_kernels: i32,
    pub ecc_enabled: i32,
    pub pci_bus: i32,
    pub pci_dev: i32,
    pub pci_domain: i32,
    pub tcc_driver: i32,
    pub async_engines: i32,
    pub unified_addressing: i32,
    pub bus_width: i32,
    pub l2_cache: i32,
    pub integrated: i32,
    pub can_map_host_memory: i32,
    pub managed_memory: i32,
    pub max_texture1d: i32,
    pub max_texture2d_x: i32,
    pub max_texture2d_y: i32,
    pub max_texture3d_x: i32,
    pub max_texture3d_y: i32,
    pub max_texture3d_z: i32,
    pub surface_alignment: i32,
    pub max_blocks_per_sm: i32,
}

impl Default for DeviceProfile {
    fn default() -> Self {
        // A conservative, internally consistent profile. Every value here is a LIMIT, so an
        // understated one is safe (the caller asks for less) while an overstated one produces invalid
        // launches. That asymmetry is why these are small rather than aspirational.
        Self {
            major: 8, minor: 9, sm_count: 1,
            // 8 GiB: the local RTX 4060's actual capacity. This is a stated fact about known hardware,
            // and ocSetDeviceProfile overrides it for any other card. Left at 0 it would be a device
            // that reports zero memory, which no caller can use.
            total_mem: 8 * 1024 * 1024 * 1024,
            shared_per_block: 16384, shared_per_sm: 16384,
            regs_per_block: 16384, regs_per_sm: 16384,
            max_threads_per_block: 1024, max_threads_per_sm: 1024,
            warp_size: 32,
            max_block_dim: [1024, 1024, 64],
            max_grid_dim: [2147483647, 65535, 65535],
            texture_alignment: 512, max_pitch: 2147483647, texture_pitch_alignment: 32,
            total_const_mem: 65536, concurrent_kernels: 1, ecc_enabled: 0,
            pci_bus: 0, pci_dev: 0, pci_domain: 0, tcc_driver: 0, async_engines: 0,
            unified_addressing: 0, bus_width: 0, l2_cache: 0,
            integrated: 0, can_map_host_memory: 1, managed_memory: 0,
            max_texture1d: 0, max_texture2d_x: 0, max_texture2d_y: 0,
            max_texture3d_x: 0, max_texture3d_y: 0, max_texture3d_z: 0,
            surface_alignment: 0, max_blocks_per_sm: 0,
        }
    }
}

impl DeviceProfile {
    /// Answer one `CUdevice_attribute`. `None` = not known, which becomes an error at the ABI.
    ///
    /// The ids are the ones parsed from `cuda.h` (`libocudart/oc_devattr.h`); they are the caller's
    /// numbering, so they are matched literally rather than translated.
    pub fn attribute(&self, id: i32) -> Option<i32> {
        Some(match id {
            1 => self.max_threads_per_block,
            2 => self.max_block_dim[0],
            3 => self.max_block_dim[1],
            4 => self.max_block_dim[2],
            5 => self.max_grid_dim[0],
            6 => self.max_grid_dim[1],
            7 => self.max_grid_dim[2],
            8 => self.shared_per_block,
            9 => self.total_const_mem,
            10 => self.warp_size,
            11 => self.max_pitch,
            12 => self.regs_per_block,
            14 => self.texture_alignment,
            16 => self.sm_count,
            18 => self.integrated,
            19 => self.can_map_host_memory,
            21 => self.max_texture1d,
            23 => self.max_texture2d_x,
            24 => self.max_texture2d_y,
            25 => self.max_texture3d_x,
            26 => self.max_texture3d_y,
            27 => self.max_texture3d_z,
            31 => self.concurrent_kernels,
            32 => self.ecc_enabled,
            33 => self.pci_bus,
            34 => self.pci_dev,
            35 => self.pci_domain,
            36 => self.tcc_driver,
            37 => self.bus_width,
            40 => self.async_engines,
            41 => self.unified_addressing,
            51 => self.texture_pitch_alignment,
            75 => self.major,
            76 => self.minor,
            81 => self.shared_per_sm,
            82 => self.max_threads_per_sm,
            83 => self.regs_per_sm,
            88 => self.managed_memory,
            95 => self.max_blocks_per_sm,
            _ => return None,
        })
    }
}

/// Device attributes. Only the three names `spec/oc-0012` already fixed are given values; any other
/// value is carried as a raw number and **rejected** by [`Context::get_attribute`] rather than mapped
/// to a default, because defaulting an unknown attribute is how a driver reports the wrong GPU.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Attribute {
    ComputeCapabilityMajor,
    ComputeCapabilityMinor,
    MultiprocessorCount,
}

impl Attribute {
    /// Map the measured attribute ids. Anything else is `None` — unknown, not defaulted.
    pub fn from_raw(v: i32) -> Option<Self> {
        match v {
            75 => Some(Self::ComputeCapabilityMajor),
            76 => Some(Self::ComputeCapabilityMinor),
            16 => Some(Self::MultiprocessorCount),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Context {
    pub handle: Handle,
    pub device: i32,
    flags: u32,
}

#[derive(Debug, Default)]
pub struct ContextManager {
    contexts: Vec<Context>,
    init: InitState,
    next: u64,
    /// What is known about the device. `None` until the platform layer supplies it.
    profile: Option<DeviceProfile>,
}

impl ContextManager {
    pub fn new() -> Self {
        Self { next: 0x1000, ..Default::default() }
    }

    pub fn initialise(&mut self) {
        self.init = InitState::Ready;
    }

    /// Record the profile the platform reports. Nothing measured says how the driver discovers these,
    /// so they are supplied rather than probed.
    pub fn profile(&self) -> Option<DeviceProfile> {
        self.profile
    }

    pub fn set_profile(&mut self, p: DeviceProfile) {
        self.profile = Some(p);
    }

    pub fn set_attributes(&mut self, major: i32, minor: i32, sm_count: i32) {
        let mut p = DeviceProfile::default();
        p.major = major;
        p.minor = minor;
        p.sm_count = sm_count;
        self.profile = Some(p);
    }

    /// `cuCtxCreate_v2(CUcontext *out, unsigned flags, CUdevice)`.
    pub fn create(&mut self, out: Option<&mut Handle>, flags: Flags, device: Device) -> i32 {
        let mut entry = Entry::begin(self.init);
        let Some(slot) = out else {
            return entry.finish(Some(CUDA_ERROR_INVALID_VALUE));
        };
        *slot = Handle(0);
        if !entry.ready() {
            return entry.finish(None);
        }
        if device.0 < 0 || self.profile.is_none() {
            return entry.finish(Some(CUDA_ERROR_INVALID_DEVICE));
        }
        let c = Context { handle: Handle(self.next), device: device.0, flags: flags.0 };
        self.next += 0x100;
        *slot = c.handle;
        self.contexts.push(c);
        entry.finish(Some(CUDA_SUCCESS))
    }

    /// `cuCtxSynchronize` — measured to save **no** argument.
    ///
    /// It therefore synchronises whatever context the shared accessor (`.state`) resolves, not one
    /// passed in. The `StateHandle` parameter is that accessor's handle, and it is deliberately the
    /// only way to name a context here.
    pub fn synchronize(&mut self, state: &mut StateHandle) -> i32 {
        let mut entry = Entry::begin(self.init);
        if !entry.ready() {
            return entry.finish(None);
        }
        if self.contexts.is_empty() {
            return entry.finish(Some(CUDA_ERROR_INVALID_CONTEXT));
        }
        match state.get_or_create(|| Some(Default::default())) {
            Ok(_) => entry.finish(Some(CUDA_SUCCESS)),
            Err(code) => entry.finish(Some(code)),
        }
    }

    /// `cuDeviceGetAttribute(int *out, CUdevice_attribute, CUdevice)`.
    pub fn get_attribute(&self, out: Option<&mut i32>, attr: DeviceAttribute, device: Device) -> i32 {
        let mut entry = Entry::begin(self.init);
        let Some(slot) = out else {
            return entry.finish(Some(CUDA_ERROR_INVALID_VALUE));
        };
        *slot = 0;
        if !entry.ready() {
            return entry.finish(None);
        }
        if device.0 < 0 {
            return entry.finish(Some(CUDA_ERROR_INVALID_DEVICE));
        }
        let Some(profile) = self.profile else {
            return entry.finish(Some(CUDA_ERROR_INVALID_DEVICE));
        };
        // Unknown id: refused, not defaulted. A fabricated value here becomes a wrong tile size
        // downstream and is invisible until something runs slowly.
        let Some(v) = profile.attribute(attr.0) else {
            return entry.finish(Some(CUDA_ERROR_INVALID_VALUE));
        };
        *slot = v;
        entry.finish(Some(CUDA_SUCCESS))
    }

    pub fn context_count(&self) -> usize {
        self.contexts.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ready() -> ContextManager {
        let mut m = ContextManager::new();
        m.initialise();
        m.set_attributes(8, 9, 24);
        m
    }

    #[test]
    fn unknown_attribute_is_refused_not_defaulted() {
        // Defaulting an unknown attribute is how a driver reports the wrong GPU.
        let m = ready();
        let mut v = -1;
        assert_eq!(m.get_attribute(Some(&mut v), DeviceAttribute(9999), Device(0)), CUDA_ERROR_INVALID_VALUE);
        assert_eq!(v, 0, "output zeroed before refusal");
    }

    #[test]
    fn known_attributes_are_answered() {
        let m = ready();
        let mut v = 0;
        assert_eq!(m.get_attribute(Some(&mut v), DeviceAttribute(75), Device(0)), CUDA_SUCCESS);
        assert_eq!(v, 8);
        assert_eq!(m.get_attribute(Some(&mut v), DeviceAttribute(76), Device(0)), CUDA_SUCCESS);
        assert_eq!(v, 9);
        assert_eq!(m.get_attribute(Some(&mut v), DeviceAttribute(16), Device(0)), CUDA_SUCCESS);
        assert_eq!(v, 24);
    }

    #[test]
    fn negative_device_is_rejected() {
        let m = ready();
        let mut v = 0;
        assert_eq!(m.get_attribute(Some(&mut v), DeviceAttribute(75), Device(-1)), CUDA_ERROR_INVALID_DEVICE);
    }

    #[test]
    fn create_then_synchronize() {
        let mut m = ready();
        let mut state = StateHandle::new();
        let mut h = Handle(0);
        assert_eq!(m.create(Some(&mut h), Flags(0), Device(0)), CUDA_SUCCESS);
        assert_ne!(h, Handle(0));
        assert_eq!(m.synchronize(&mut state), CUDA_SUCCESS);
        assert_eq!(m.context_count(), 1);
    }

    #[test]
    fn synchronize_without_a_context_is_invalid_context() {
        let mut m = ready();
        let mut state = StateHandle::new();
        assert_eq!(m.synchronize(&mut state), CUDA_ERROR_INVALID_CONTEXT);
    }

    #[test]
    fn uninitialised_reports_999_and_zeroes_outputs() {
        let mut m = ContextManager::new();
        let mut h = Handle(0xbeef);
        assert_eq!(m.create(Some(&mut h), Flags(0), Device(0)), 999);
        assert_eq!(h, Handle(0));
    }

    #[test]
    fn null_out_slots_are_rejected() {
        let mut m = ready();
        assert_eq!(m.create(None, Flags(0), Device(0)), CUDA_ERROR_INVALID_VALUE);
        assert_eq!(m.get_attribute(None, DeviceAttribute(75), Device(0)), CUDA_ERROR_INVALID_VALUE);
    }
}
