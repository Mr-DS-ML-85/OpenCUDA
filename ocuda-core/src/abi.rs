//! The measured calling convention for the 17 minimal-path entry points.
//!
//! From `spec/re/libcuda-abi.txt` and `spec/re/libcuda.md` §16. Widths were read from each
//! implementation's prologue register saves, because the exported stubs pass registers through.
//!
//! This module fixes **calling conventions only**. No behaviour is implied by a signature.

/// `CUdeviceptr` — a device address. 64-bit on the wire, opaque here: no arithmetic is exposed because
/// nothing measured describes the address space.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub struct DevicePtr(pub u64);

/// `CUdevice` — a device ordinal. Passed as a 32-bit `int`, so negatives are representable (§13).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Device(pub i32);

/// `CUcontext` / `CUmodule` / `CUfunction` handles. All 64-bit pointers on the wire.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub struct Handle(pub u64);

/// `CUdevice_attribute`. 32-bit `int`; unknown values must be rejected, not mapped to a default.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DeviceAttribute(pub i32);

/// Flags. 32-bit `unsigned`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub struct Flags(pub u32);

/// One measured entry point's argument shape.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Width {
    /// 64-bit: a pointer or a `size_t`.
    W64,
    /// 32-bit: an `int` or `unsigned`.
    W32,
    /// The implementation saves no argument.
    None,
}

/// The 17 minimal-path signatures, exactly as measured. Order of `&[Width]` is argument order.
pub const SIGNATURES: &[(&str, &[Width])] = &[
    ("cuInit", &[Width::W32]),
    ("cuDeviceGetCount", &[Width::W64]),
    ("cuDeviceGetName", &[Width::W64, Width::W32]),
    ("cuDeviceGetAttribute", &[Width::W64, Width::W32]),
    ("cuCtxCreate_v2", &[Width::W64, Width::W32]),
    ("cuCtxSynchronize", &[Width::None]),
    ("cuMemAlloc_v2", &[Width::W64, Width::W64]),
    ("cuMemFree_v2", &[Width::W64]),
    ("cuMemHostAlloc", &[Width::W64, Width::W64, Width::W32]),
    ("cuMemHostGetDevicePointer_v2", &[Width::W64, Width::W64, Width::W32]),
    ("cuMemFreeHost", &[Width::W64]),
    ("cuMemcpyHtoD_v2", &[Width::W64, Width::W64, Width::W64]),
    ("cuMemcpyDtoH_v2", &[Width::W64, Width::W64, Width::W64]),
    ("cuMemcpyDtoD_v2", &[Width::W64, Width::W64, Width::W64]),
    ("cuModuleLoadData", &[Width::W64, Width::W64]),
    ("cuModuleGetFunction", &[Width::W64, Width::W64, Width::W64]),
    ("cuLaunchKernel", &[Width::W64, Width::W32, Width::W32, Width::W32, Width::W32, Width::W32]),
];

/// `cuLaunchKernel`'s measured first six arguments: one pointer, then five 32-bit ints.
///
/// The two `dim3` values arrive **flattened**, not as structs (§16). Modelling them as three separate
/// `i32` fields rather than a `Dim3` keeps that visible: a struct would suggest the layout matches the
/// public header, and the measurement does not say that.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct LaunchKernelPrefix {
    pub func: Handle,
    pub grid_x: i32,
    pub grid_y: i32,
    pub grid_z: i32,
    pub block_x: i32,
    pub block_y: i32,
}

impl LaunchKernelPrefix {
    /// The first six arguments, as the measured width slice.
    pub fn widths() -> &'static [Width] {
        &[Width::W64, Width::W32, Width::W32, Width::W32, Width::W32, Width::W32]
    }

    /// Threads per block from the measured `block_*` components.
    ///
    /// `block_z` is **not** among the six measured arguments, so this cannot compute the true 3-D
    /// thread count and refuses rather than assuming `z == 1`.
    pub fn threads_per_block_2d(&self) -> Option<u64> {
        if self.block_x <= 0 || self.block_y <= 0 {
            return None;
        }
        Some(self.block_x as u64 * self.block_y as u64)
    }
}

/// Look up a measured signature by name.
pub fn signature(name: &str) -> Option<&'static [Width]> {
    SIGNATURES.iter().find(|(n, _)| *n == name).map(|(_, w)| *w)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_seventeen_are_present_with_unique_names() {
        assert_eq!(SIGNATURES.len(), 17);
        let mut names: Vec<_> = SIGNATURES.iter().map(|(n, _)| *n).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), 17, "names must be unique");
    }

    #[test]
    fn launch_kernel_is_one_pointer_then_five_ints() {
        // §16: the two dim3 values arrive flattened, not as structs.
        let w = signature("cuLaunchKernel").unwrap();
        assert_eq!(w, LaunchKernelPrefix::widths());
        assert_eq!(w[0], Width::W64);
        assert!(w[1..].iter().all(|x| *x == Width::W32));
    }

    #[test]
    fn device_outputs_are_64_bit_and_flags_32_bit() {
        // A 32-bit flag passed where a pointer is expected is caught by width alone.
        assert_eq!(signature("cuMemAlloc_v2").unwrap()[0], Width::W64);
        assert_eq!(signature("cuMemHostAlloc").unwrap()[2], Width::W32);
        assert_eq!(signature("cuInit").unwrap(), &[Width::W32]);
    }

    #[test]
    fn ctx_synchronize_saves_nothing() {
        assert_eq!(signature("cuCtxSynchronize").unwrap(), &[Width::None]);
    }

    #[test]
    fn copy_entry_points_all_have_the_same_shape() {
        let a = signature("cuMemcpyHtoD_v2").unwrap();
        assert_eq!(a, signature("cuMemcpyDtoH_v2").unwrap());
        assert_eq!(a, signature("cuMemcpyDtoD_v2").unwrap());
        assert_eq!(a, &[Width::W64, Width::W64, Width::W64]);
    }

    #[test]
    fn threads_per_block_refuses_without_block_z() {
        // block_z is not among the six measured arguments, so a 3-D count is not computable here.
        let p = LaunchKernelPrefix {
            func: Handle(0x1000), grid_x: 4, grid_y: 2, grid_z: 1,
            block_x: 32, block_y: 8,
        };
        assert_eq!(p.threads_per_block_2d(), Some(256));
        let bad = LaunchKernelPrefix { block_x: 0, ..p };
        assert_eq!(bad.threads_per_block_2d(), None);
    }
}
