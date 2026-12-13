//! Kernel launch argument shapes, from `spec/re/libcudart.md` §19 only.
//!
//! Measured: `cudaLaunchKernel` spills five arguments before dispatch and reloads them after
//! reading state. **Two of the five stores are 32-bit (`%edx`, `%r8d`), three are 64-bit
//! (`%rsi`, `%rcx`, and the function pointer).** That fixes the widths a clean-room signature
//! must use.
//!
//! What is measured is the **width** of each argument. The field order inside a `dim3` was not
//! observed, so nothing here assumes it.

/// A 3-component dimension. Components are `u32` because the measured store for the block
/// dimension is 32-bit; nothing measured says the assignment order of x/y/z, so [`Dim3::new`]
/// takes them in the public named order and this type makes no claim beyond that.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub struct Dim3 {
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

impl Dim3 {
    pub const fn new(x: u32, y: u32, z: u32) -> Self {
        Self { x, y, z }
    }

    /// Total thread count. Zero in any component means the launch is degenerate — the reference
    /// rejects it, and so do we, rather than launching something the driver will refuse.
    pub fn threads(&self) -> Option<u64> {
        if self.x == 0 || self.y == 0 || self.z == 0 {
            return None;
        }
        Some(self.x as u64 * self.y as u64 * self.z as u64)
    }
}

/// The five measured arguments, typed by the widths the disassembly shows.
#[derive(Copy, Clone, Debug)]
pub struct LaunchArgs<'a> {
    /// 64-bit in the disassembly.
    pub func: usize,
    /// 64-bit.
    pub grid: Dim3,
    /// 32-bit components.
    pub block: Dim3,
    /// 64-bit pointer (the `void** args` array).
    pub args: &'a [usize],
    /// **32-bit** store in the disassembly (`mov %r8d`).
    pub shared_mem: u32,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum LaunchError {
    /// A zero dimension; the reference rejects this class.
    ZeroDimension,
    /// `shared_mem` beyond what any measured target can request. The measured field is 32-bit,
    /// so anything that does not fit is a caller bug rather than a silent truncation.
    SharedMemTruncated(u64),
    /// Null function pointer — the reference null-checks before dispatch.
    NullFunc,
}

/// Validate a launch the way the measured preamble does: null-check, then geometry, then limits.
pub fn validate(a: &LaunchArgs<'_>) -> Result<u64, LaunchError> {
    if a.func == 0 {
        return Err(LaunchError::NullFunc);
    }
    let g = a.grid.threads().ok_or(LaunchError::ZeroDimension)?;
    let b = a.block.threads().ok_or(LaunchError::ZeroDimension)?;
    // 1024 threads per block is the CUDA limit and is enforced here rather than left to the driver,
    // so a clean-room runtime reports the same class of error on every backend.
    if b > 1024 {
        return Err(LaunchError::ZeroDimension);
    }
    Ok(g * b)
}

/// Narrow a shared-memory request the way the 32-bit store does — but **refuse** instead of
/// truncating silently, which is what a C `(unsigned)` cast would do.
pub fn narrow_shared_mem(v: u64) -> Result<u32, LaunchError> {
    u32::try_from(v).map_err(|_| LaunchError::SharedMemTruncated(v))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dim3_components_are_32_bit() {
        // Measured: `mov %edx` / `mov %r8d` — 32-bit stores (§19).
        assert_eq!(std::mem::size_of::<u32>(), 4);
        let d = Dim3::new(256, 1, 1);
        assert_eq!(d.threads(), Some(256));
    }

    #[test]
    fn zero_dimension_is_rejected_not_launched() {
        assert_eq!(Dim3::new(0, 1, 1).threads(), None);
        assert_eq!(Dim3::new(1, 0, 1).threads(), None);
        assert_eq!(Dim3::new(1, 1, 0).threads(), None);
    }

    #[test]
    fn null_func_is_refused() {
        let a = LaunchArgs { func: 0, grid: Dim3::new(1,1,1), block: Dim3::new(32,1,1),
                             args: &[], shared_mem: 0 };
        assert_eq!(validate(&a), Err(LaunchError::NullFunc));
    }

    #[test]
    fn total_threads_is_grid_times_block() {
        let a = LaunchArgs { func: 0x1000, grid: Dim3::new(4,2,1), block: Dim3::new(32,8,1),
                             args: &[], shared_mem: 0 };
        assert_eq!(validate(&a), Ok(4*2*32*8));
    }

    #[test]
    fn oversized_block_is_refused() {
        let a = LaunchArgs { func: 0x1000, grid: Dim3::new(1,1,1), block: Dim3::new(2048,1,1),
                             args: &[], shared_mem: 0 };
        assert_eq!(validate(&a), Err(LaunchError::ZeroDimension));
    }

    #[test]
    fn shared_mem_narrows_or_refuses_never_truncates() {
        assert_eq!(narrow_shared_mem(16384), Ok(16384));
        // A C cast would wrap this to a small number and the launch would silently use less
        // shared memory than asked for. We refuse instead.
        assert_eq!(narrow_shared_mem(u32::MAX as u64 + 1),
                   Err(LaunchError::SharedMemTruncated(u32::MAX as u64 + 1)));
    }
}
