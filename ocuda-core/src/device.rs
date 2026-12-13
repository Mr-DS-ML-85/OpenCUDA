//! Device enumeration — from `spec/re/libcuda.md` §12 only.
//!
//! `cuDeviceGetCount` is a cached global count, filled by an enumeration on first use, with a NULL
//! out-pointer treated as an error rather than a fault. It is implemented first because it needs no
//! GPU, so it can be validated before any submission path exists.

use crate::entry::{Entry, InitState, CUDA_ERROR_UNKNOWN, CUDA_SUCCESS};

/// `CUDA_ERROR_INVALID_VALUE` — returned for a null out-pointer, per the measured error path.
pub const CUDA_ERROR_INVALID_VALUE: i32 = 1;

#[derive(Debug)]
pub struct DeviceManager {
    /// `0x6052570` — whether the device list has been populated.
    list_populated: bool,
    /// `0x60545b8` — the cached count.
    count: u32,
    init: InitState,
}

impl Default for DeviceManager {
    fn default() -> Self {
        // Every measured global is `.bss`: zero at load, flag unset.
        Self { list_populated: false, count: 0, init: InitState::NotInitialised }
    }
}

impl DeviceManager {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn initialise(&mut self) {
        self.init = InitState::Ready;
    }

    pub fn is_populated(&self) -> bool {
        self.list_populated
    }

    pub fn cached_count(&self) -> u32 {
        self.count
    }

    /// `cuDeviceGetCount(int *count)`.
    ///
    /// The enumeration is injected rather than performed here: what `0x187b2a0` enumerates is **not**
    /// established (§12), so this crate must not pretend to know. The caller supplies the probe, which
    /// makes the unknown explicit at the boundary instead of hidden inside.
    pub fn get_count<F>(&mut self, out: Option<&mut u32>, probe: F) -> i32
    where
        F: FnOnce() -> u32,
    {
        let mut entry = Entry::begin(self.init);

        // Measured order: null out-pointer is checked on the error path, so the result is a code.
        let Some(slot) = out else {
            return entry.finish(Some(CUDA_ERROR_INVALID_VALUE));
        };

        if !entry.ready() {
            // No conclusion reached: the seed (999) stands. Never CUDA_SUCCESS (§11).
            return entry.finish(None);
        }

        if !self.list_populated {
            self.count = probe();
            self.list_populated = true;
        }
        *slot = self.count;
        entry.finish(Some(CUDA_SUCCESS))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn null_out_pointer_is_an_error_not_a_fault() {
        // Measured: `test %rbx,%rbx ; je <error path>`.
        let mut m = DeviceManager::new();
        m.initialise();
        assert_eq!(m.get_count(None, || 2), CUDA_ERROR_INVALID_VALUE);
    }

    #[test]
    fn first_call_enumerates_then_caches() {
        let mut m = DeviceManager::new();
        m.initialise();
        let mut n = 0u32;
        assert_eq!(m.get_count(Some(&mut n), || 3), CUDA_SUCCESS);
        assert_eq!(n, 3);
        assert!(m.is_populated());
        // Second call must not re-enumerate: the probe would panic if it were called again.
        let mut n2 = 0u32;
        assert_eq!(m.get_count(Some(&mut n2), || panic!("must not re-enumerate")), CUDA_SUCCESS);
        assert_eq!(n2, 3);
    }

    #[test]
    fn uninitialised_reports_999_not_success() {
        // §11: the seed stands when no conclusion is reached.
        let mut m = DeviceManager::new();
        let mut n = 0u32;
        assert_eq!(m.get_count(Some(&mut n), || 1), CUDA_ERROR_UNKNOWN);
        assert_eq!(n, 0, "nothing must be written when the call did not proceed");
    }

    #[test]
    fn count_is_zero_before_any_population() {
        // Every measured global is .bss: zero at load.
        let m = DeviceManager::new();
        assert_eq!(m.cached_count(), 0);
        assert!(!m.is_populated());
    }
}
