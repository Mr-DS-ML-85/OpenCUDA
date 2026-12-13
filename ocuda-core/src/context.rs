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
    /// A minimal attribute table per device, so `get_attribute` can answer without hardware.
    attrs: Vec<(i32, i32, i32)>, // (major, minor, sm_count)
}

impl ContextManager {
    pub fn new() -> Self {
        Self { next: 0x1000, ..Default::default() }
    }

    pub fn initialise(&mut self) {
        self.init = InitState::Ready;
    }

    /// Record the attributes the platform reports. Nothing measured says how the driver discovers
    /// them, so this is supplied rather than probed.
    pub fn set_attributes(&mut self, major: i32, minor: i32, sm_count: i32) {
        self.attrs = vec![(major, minor, sm_count)];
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
        if device.0 < 0 || self.attrs.is_empty() {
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
        let Some(a) = Attribute::from_raw(attr.0) else {
            // Unknown attribute: refused, not defaulted.
            return entry.finish(Some(CUDA_ERROR_INVALID_VALUE));
        };
        let (major, minor, sm) = match self.attrs.first() {
            Some(t) => *t,
            None => return entry.finish(Some(CUDA_ERROR_INVALID_DEVICE)),
        };
        *slot = match a {
            Attribute::ComputeCapabilityMajor => major,
            Attribute::ComputeCapabilityMinor => minor,
            Attribute::MultiprocessorCount => sm,
        };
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
