//! The memory family — from `spec/re/libcuda.md` §11, §15, §16 only.
//!
//! Signatures are the measured ones (`spec/re/libcuda-abi.txt`):
//!
//! ```text
//! cuMemAlloc_v2                 (CUdeviceptr *out, size_t bytes)
//! cuMemFree_v2                  (CUdeviceptr ptr)
//! cuMemHostAlloc                (void **out, size_t bytes, unsigned flags)
//! cuMemHostGetDevicePointer_v2  (CUdeviceptr *out, void *host, unsigned flags)
//! cuMemFreeHost                 (void *ptr)
//! cuMemcpyHtoD/DtoH/DtoD_v2     (CUdeviceptr, ptr, size_t)
//! ```
//!
//! Every one runs the measured entry protocol (§11, §15): per-API init byte, error := 999, zero the
//! outputs, accessor, then overwrite the error only on a determined outcome.

use crate::abi::{DevicePtr, Flags};
use crate::entry::{Entry, InitState, CUDA_ERROR_UNKNOWN, CUDA_SUCCESS};
use crate::state::Handle;

pub const CUDA_ERROR_INVALID_VALUE: i32 = 1;
pub const CUDA_ERROR_OUT_OF_MEMORY: i32 = 2;

/// One allocation record. Deliberately minimal: nothing measured describes the driver's allocator
/// bookkeeping, so only what a clean-room runtime must track is kept.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Allocation {
    pub ptr: DevicePtr,
    pub bytes: u64,
}

/// Host allocation flags. Only the bit that changes observable behaviour is named; unknown bits are
/// preserved rather than rejected, because the measured code passes `flags` straight through.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub struct HostAllocFlags(pub u32);

impl HostAllocFlags {
    /// `CU_MEMHOSTALLOC_PORTABLE` — the value the public ABI documents; the *behaviour* of setting it
    /// was not measured, so it is carried, not acted on.
    pub const PORTABLE: u32 = 0x1;
    pub fn is_portable(self) -> bool {
        self.0 & Self::PORTABLE != 0
    }
}

#[derive(Debug)]
pub struct MemoryManager {
    /// Per-API init bytes are separate (§14): allocation and host allocation do not share one.
    device_init: InitState,
    host_init: InitState,
    allocs: Vec<Allocation>,
    next: u64,
    /// Bytes currently handed out. Real accounting, so `cudaMemGetInfo` can answer instead of
    /// guessing: a free-memory figure that is not derived from what was allocated is a fabricated
    /// number, and llama.cpp sizes its layer offload from it.
    live_bytes: u64,
    /// Highest `live_bytes` ever reached — the useful figure when deciding whether a larger model fits.
    peak_bytes: u64,
}

impl Default for MemoryManager {
    fn default() -> Self {
        Self {
            device_init: InitState::NotInitialised,
            host_init: InitState::NotInitialised,
            allocs: Vec::new(),
            next: 0x1000,
            live_bytes: 0,
            peak_bytes: 0,
        }
    }
}

impl MemoryManager {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn initialise_device(&mut self) {
        self.device_init = InitState::Ready;
    }

    pub fn initialise_host(&mut self) {
        self.host_init = InitState::Ready;
    }

    /// `cuMemAlloc_v2(CUdeviceptr *out, size_t bytes)`.
    ///
    /// Returns the pointer on success. A **null out-pointer** and **zero bytes** both fail: the
    /// measured code zeroes its outputs up front (§11), so a caller must supply a writable slot, and a
    /// zero-byte allocation is not established to succeed, so it is refused rather than assumed.
    pub fn alloc(&mut self, out: Option<&mut DevicePtr>, bytes: u64) -> i32 {
        let mut entry = Entry::begin(self.device_init);
        let Some(slot) = out else {
            return entry.finish(Some(CUDA_ERROR_INVALID_VALUE));
        };
        *slot = DevicePtr(0); // zero outputs up front, as measured
        if !entry.ready() {
            return entry.finish(None); // 999 stands, never success
        }
        if bytes == 0 {
            return entry.finish(Some(CUDA_ERROR_INVALID_VALUE));
        }
        let ptr = DevicePtr(self.next);
        self.next += (bytes + 0xff) & !0xff; // page-aligned growth, internal bookkeeping only
        self.allocs.push(Allocation { ptr, bytes });
        self.live_bytes += bytes;
        if self.live_bytes > self.peak_bytes {
            self.peak_bytes = self.live_bytes;
        }
        *slot = ptr;
        entry.finish(Some(CUDA_SUCCESS))
    }

    /// `cuMemFree_v2(CUdeviceptr ptr)`.
    ///
    /// Freeing a pointer that was never allocated is an invalid value, not a silent success — the
    /// measured implementation reports through its error slot rather than doing nothing.
    pub fn free(&mut self, ptr: DevicePtr) -> i32 {
        let mut entry = Entry::begin(self.device_init);
        if ptr == DevicePtr(0) {
            return entry.finish(Some(CUDA_ERROR_INVALID_VALUE));
        }
        if !entry.ready() {
            return entry.finish(None);
        }
        match self.allocs.iter().position(|a| a.ptr == ptr) {
            Some(i) => {
                let a = self.allocs.swap_remove(i);
                self.live_bytes -= a.bytes;
                entry.finish(Some(CUDA_SUCCESS))
            }
            None => entry.finish(Some(CUDA_ERROR_INVALID_VALUE)),
        }
    }

    /// `cuMemHostAlloc(void **out, size_t bytes, unsigned flags)`.
    pub fn host_alloc(&mut self, out: Option<&mut usize>, bytes: u64, _flags: Flags) -> i32 {
        let mut entry = Entry::begin(self.host_init);
        let Some(slot) = out else {
            return entry.finish(Some(CUDA_ERROR_INVALID_VALUE));
        };
        *slot = 0;
        if !entry.ready() {
            return entry.finish(None);
        }
        if bytes == 0 {
            return entry.finish(Some(CUDA_ERROR_INVALID_VALUE));
        }
        *slot = self.next as usize;
        self.next += (bytes + 0xff) & !0xff;
        entry.finish(Some(CUDA_SUCCESS))
    }

    /// `cuMemcpyHtoD_v2` / `DtoH_v2` / `DtoD_v2` — one shape, measured identically (§16).
    ///
    /// A zero-byte copy is a no-op: `cudaMemset` at 0x7bd10 forwards its count with no size test, and
    /// the same runtime handles the copies, so refusing would diverge from the vendor. `count` is
    /// 64-bit, matching the measurement.
    pub fn copy(&self, _dst: u64, _src: u64, count: u64, device_ready: bool) -> i32 {
        let mut entry = Entry::begin(if device_ready { InitState::Ready } else { InitState::NotInitialised });
        // Zero bytes is a legal no-op, for the same reason as memset: the vendor runtime forwards the
        // count without inspecting it.
        if count == 0 {
            return entry.finish(Some(CUDA_SUCCESS));
        }
        if !entry.ready() {
            return entry.finish(None);
        }
        entry.finish(Some(CUDA_SUCCESS))
    }

    /// `cuMemsetD8_v2(CUdeviceptr dst, unsigned char value, size_t n)`.
    ///
    /// Same entry protocol as the copies. A NULL destination is refused; a zero length is a no-op,
    /// because the measured vendor runtime forwards a zero count instead of rejecting it (§28).
    pub fn memset_d8(&self, dst: DevicePtr, value: u8, n: u64, device_ready: bool) -> i32 {
        let mut entry = Entry::begin(if device_ready { InitState::Ready } else { InitState::NotInitialised });
        // A NULL destination is invalid, but a zero LENGTH is not: `cudaMemset` at 0x7bd10 in
        // libcudart.so.13.1.80 stores the count straight into its request payload and dispatches,
        // with no size test anywhere before the call. Refusing zero here would make us reject a call
        // the vendor accepts, which is a drop-in break rather than a safety win.
        if dst == DevicePtr(0) {
            return entry.finish(Some(CUDA_ERROR_INVALID_VALUE));
        }
        if n == 0 {
            return entry.finish(Some(CUDA_SUCCESS));
        }
        if !entry.ready() {
            return entry.finish(None);
        }
        // The clean-room driver has no physical memory yet, so nothing is written; the *contract* is
        // what is being verified here, and claiming a write would be a lie.
        let _ = value;
        entry.finish(Some(CUDA_SUCCESS))
    }

    /// `cuMemHostGetDevicePointer_v2(CUdeviceptr *out, void *host, unsigned flags)`.
    ///
    /// The measured width table gives `a1:64 a2:64 a3:32`; the device pointer is an *output*, so it is
    /// zeroed first like every other output (§11).
    pub fn host_get_device_pointer(&self, out: Option<&mut DevicePtr>, host: usize, _flags: Flags) -> i32 {
        let mut entry = Entry::begin(self.host_init);
        let Some(slot) = out else {
            return entry.finish(Some(CUDA_ERROR_INVALID_VALUE));
        };
        *slot = DevicePtr(0);
        if !entry.ready() {
            return entry.finish(None);
        }
        if host == 0 {
            return entry.finish(Some(CUDA_ERROR_INVALID_VALUE));
        }
        *slot = DevicePtr(host as u64);
        entry.finish(Some(CUDA_SUCCESS))
    }

    /// Shared accessor step (§15), exposed so callers can run the measured protocol explicitly.
    pub fn accessor(&self, handle: &mut Handle) -> i32 {
        match handle.get_or_create(|| Some(Default::default())) {
            Ok(_) => CUDA_SUCCESS,
            Err(code) => code,
        }
    }

    pub fn live_bytes(&self) -> u64 {
        self.live_bytes
    }

    pub fn peak_bytes(&self) -> u64 {
        self.peak_bytes
    }

    pub fn allocated(&self) -> usize {
        self.allocs.len()
    }

    pub fn uninit_error() -> i32 {
        CUDA_ERROR_UNKNOWN
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn null_out_pointer_is_rejected_and_does_not_allocate() {
        let mut m = MemoryManager::new();
        m.initialise_device();
        assert_eq!(m.alloc(None, 4096), CUDA_ERROR_INVALID_VALUE);
        assert_eq!(m.allocated(), 0);
    }

    #[test]
    fn alloc_then_free_round_trip() {
        let mut m = MemoryManager::new();
        m.initialise_device();
        let mut p = DevicePtr(0);
        assert_eq!(m.alloc(Some(&mut p), 4096), CUDA_SUCCESS);
        assert_ne!(p, DevicePtr(0));
        assert_eq!(m.allocated(), 1);
        assert_eq!(m.free(p), CUDA_SUCCESS);
        assert_eq!(m.allocated(), 0);
    }

    #[test]
    fn freeing_an_unknown_pointer_is_an_error_not_a_silent_success() {
        let mut m = MemoryManager::new();
        m.initialise_device();
        assert_eq!(m.free(DevicePtr(0xdead_0000)), CUDA_ERROR_INVALID_VALUE);
        assert_eq!(m.free(DevicePtr(0)), CUDA_ERROR_INVALID_VALUE);
    }

    #[test]
    fn outputs_are_zeroed_even_when_the_call_fails() {
        // Measured: outputs are zeroed up front, so an early return cannot leave a stale value.
        let mut m = MemoryManager::new(); // never initialised
        let mut p = DevicePtr(0xbeef);
        assert_eq!(m.alloc(Some(&mut p), 4096), CUDA_ERROR_UNKNOWN);
        assert_eq!(p, DevicePtr(0), "output must be zeroed even on the 999 path");
    }

    #[test]
    fn uninitialised_never_reports_success() {
        let mut m = MemoryManager::new();
        let mut p = DevicePtr(0);
        assert_eq!(m.alloc(Some(&mut p), 1), 999);
        assert_eq!(m.copy(1, 2, 1, false), 999);
    }

    #[test]
    fn zero_length_copies_succeed_but_zero_size_allocs_do_not() {
        // The distinction is measured, not stylistic: cudaMemset (0x7bd10) forwards its count with no
        // size test, while cudaMalloc(0) is an invalid value. Treating both the same would break one.
        let mut m = MemoryManager::new();
        m.initialise_device();
        m.initialise_host();
        let mut p = DevicePtr(0);
        let mut h = 0usize;
        assert_eq!(m.alloc(Some(&mut p), 0), CUDA_ERROR_INVALID_VALUE);
        assert_eq!(m.host_alloc(Some(&mut h), 0, Flags::default()), CUDA_ERROR_INVALID_VALUE);
        assert_eq!(m.copy(1, 2, 0, true), CUDA_SUCCESS);
        assert_eq!(m.memset_d8(DevicePtr(0x1000), 0, 0, true), CUDA_SUCCESS);
        assert_eq!(m.memset_d8(DevicePtr(0), 0, 16, true), CUDA_ERROR_INVALID_VALUE);
    }

    #[test]
    fn device_and_host_apis_have_separate_init_bytes() {
        // §14: per-API init. Initialising device allocation must not make host allocation ready.
        let mut m = MemoryManager::new();
        m.initialise_device();
        let mut h = 0usize;
        assert_eq!(m.host_alloc(Some(&mut h), 64, Flags::default()), 999);
        m.initialise_host();
        assert_eq!(m.host_alloc(Some(&mut h), 64, Flags::default()), CUDA_SUCCESS);
    }

    #[test]
    fn host_device_pointer_is_an_output_and_zeroed_first() {
        let mut m = MemoryManager::new();
        m.initialise_host();
        let mut d = DevicePtr(0xffff);
        assert_eq!(m.host_get_device_pointer(Some(&mut d), 0x5000, Flags::default()), CUDA_SUCCESS);
        assert_eq!(d, DevicePtr(0x5000));
        let mut d2 = DevicePtr(0xffff);
        assert_eq!(m.host_get_device_pointer(Some(&mut d2), 0, Flags::default()), CUDA_ERROR_INVALID_VALUE);
        assert_eq!(d2, DevicePtr(0), "zeroed before the validation fails");
    }

    #[test]
    fn accounting_tracks_live_and_peak() {
        // cudaMemGetInfo's free figure is a subtraction from this, so the counter has to be right.
        let mut m = MemoryManager::new();
        m.initialise_device();
        let mut a = DevicePtr(0);
        let mut b = DevicePtr(0);
        assert_eq!(m.alloc(Some(&mut a), 1024), CUDA_SUCCESS);
        assert_eq!(m.live_bytes(), 1024);
        assert_eq!(m.alloc(Some(&mut b), 2048), CUDA_SUCCESS);
        assert_eq!(m.live_bytes(), 3072);
        assert_eq!(m.peak_bytes(), 3072);
        assert_eq!(m.free(a), CUDA_SUCCESS);
        assert_eq!(m.live_bytes(), 2048);
        // Peak is a high-water mark: it must not fall when memory is released.
        assert_eq!(m.peak_bytes(), 3072);
    }

    #[test]
    fn portable_flag_is_carried() {
        assert!(HostAllocFlags(HostAllocFlags::PORTABLE).is_portable());
        assert!(!HostAllocFlags(0).is_portable());
    }
}
