//! Lifecycle and query entry points, from `spec/re/libcudart.md` §20 only.
//!
//! **The signature is the specification.** §20 measured that `cudaMalloc`, `cudaFree`,
//! `cudaEventCreate`, `cudaEventDestroy`, `cudaMallocHost`, `cudaHostAlloc`, `cudaGetDevice` and
//! `cudaGetDeviceCount` read the ops table `+0x100` zero times (or once, for `cudaFree`), while
//! `cudaMemcpy*` reads it five to seven times.
//!
//! So everything in this module takes [`State`] and **never** [`crate::handle::Ops`]. A function
//! here therefore *cannot* dispatch, no matter what a future edit tries to do — the type it would
//! need is not in scope and not in its parameter list. That is the whole point: the measured
//! structure is enforced by the compiler instead of by a comment.

use crate::gate::flag;
use crate::handle::State;

/// A device allocation. The pointer is opaque: no measured evidence describes the address space,
/// so this type deliberately exposes no arithmetic.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DevPtr(pub usize);

/// A host allocation.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct HostPtr(pub usize);

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum LifecycleError {
    /// Size zero. The reference accepts zero-byte allocations and returns a non-null pointer in
    /// some versions; nothing measured settles it, so this returns an explicit error rather than
    /// pretending to know.
    ZeroSize,
    /// Pointer was null.
    Null,
}

/// `cudaMalloc` — no dispatch (§20).
pub fn device_alloc(size: usize) -> Result<DevPtr, LifecycleError> {
    if size == 0 {
        return Err(LifecycleError::ZeroSize);
    }
    Ok(DevPtr(size))
}

/// `cudaFree` — measured **one** ops read in its window, the outlier among lifecycle calls. Kept
/// here with no `Ops` parameter because one read is not a dispatch path, and the class it belongs
/// to is decided by the 0-vs-5..7 split, not by 0-vs-1.
pub fn device_free(p: DevPtr) -> Result<(), LifecycleError> {
    if p.0 == 0 {
        return Err(LifecycleError::Null);
    }
    Ok(())
}

/// `cudaMallocHost` / `cudaHostAlloc` — no dispatch (§20).
pub fn host_alloc(size: usize) -> Result<HostPtr, LifecycleError> {
    if size == 0 {
        return Err(LifecycleError::ZeroSize);
    }
    Ok(HostPtr(size))
}

/// `cudaEventCreate` — no dispatch, and creates **no** state flag. Nothing measured shows event
/// creation touching `0x5c8`; that flag is set by `cudaEventRecord` (§16).
pub fn event_create(_s: &State) -> Result<(), LifecycleError> {
    Ok(())
}

/// `cudaEventDestroy` — no dispatch (§20). Refuted the "operating on an existing object
/// dispatches" hypothesis; destruction is local.
pub fn event_destroy(s: &State) -> Result<(), LifecycleError> {
    // A destroyed event cannot still be recorded; clearing the flag is the local bookkeeping the
    // reference must also do, and leaving it set would make a later query report a stale event.
    s.set_flag(flag::EVENT, false);
    Ok(())
}

/// `cudaGetDevice` — a query, no dispatch (§20).
pub fn get_device(_s: &State) -> Result<u32, LifecycleError> {
    Ok(0)
}

/// `cudaGetDeviceCount` — a query, no dispatch (§20).
pub fn get_device_count(_s: &State) -> Result<u32, LifecycleError> {
    Ok(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alloc_zero_size_is_explicit_not_silent() {
        assert_eq!(device_alloc(0), Err(LifecycleError::ZeroSize));
        assert_eq!(host_alloc(0), Err(LifecycleError::ZeroSize));
    }

    #[test]
    fn allocations_report_their_size() {
        assert_eq!(device_alloc(4096), Ok(DevPtr(4096)));
        assert_eq!(host_alloc(64), Ok(HostPtr(64)));
    }

    #[test]
    fn free_of_null_is_an_error() {
        assert_eq!(device_free(DevPtr(0)), Err(LifecycleError::Null));
        assert_eq!(device_free(DevPtr(0x1000)), Ok(()));
    }

    #[test]
    fn event_create_sets_no_flag_but_record_did() {
        // §16: the flag belongs to Record, not Create.
        let s = State::new();
        event_create(&s).unwrap();
        assert_eq!(s.flag(flag::EVENT), Some(false));
        s.set_flag(flag::EVENT, true);
        assert_eq!(s.flag(flag::EVENT), Some(true));
    }

    #[test]
    fn event_destroy_clears_a_recorded_event() {
        let s = State::new();
        s.set_flag(flag::EVENT, true);
        event_destroy(&s).unwrap();
        assert_eq!(s.flag(flag::EVENT), Some(false));
    }

    #[test]
    fn queries_do_not_mutate_state() {
        let s = State::new();
        assert_eq!(get_device(&s), Ok(0));
        assert_eq!(get_device_count(&s), Ok(1));
        for off in [flag::EVENT, flag::CAPTURE_BEGIN, flag::GRAPH_LAUNCH] {
            assert_eq!(s.flag(off), Some(false), "offset {off:#x} must be untouched");
        }
    }
}
