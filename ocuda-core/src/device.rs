//! Device enumeration — from `spec/re/libcuda.md` §12 only.
//!
//! `cuDeviceGetCount` is a cached global count, filled by an enumeration on first use, with a NULL
//! out-pointer treated as an error rather than a fault. It is implemented first because it needs no
//! GPU, so it can be validated before any submission path exists.

use crate::entry::{Entry, InitState, CUDA_ERROR_UNKNOWN, CUDA_SUCCESS};

/// `CUDA_ERROR_INVALID_VALUE` — returned for a null out-pointer, per the measured error path.
pub const CUDA_ERROR_INVALID_VALUE: i32 = 1;
/// `CUDA_ERROR_INVALID_DEVICE` — appropriate for a negative or unknown ordinal (§13).
pub const CUDA_ERROR_INVALID_DEVICE: i32 = 101;

/// One API's state slot, matching the measured per-API layout (§13): each API owns its own
/// initialisation byte and its own 32-bit state, so one API's failure must not block another.
#[derive(Debug)]
pub struct ApiSlot {
    pub init: InitState,
    pub populated: bool,
}

impl Default for ApiSlot {
    fn default() -> Self {
        // `.bss`: zero at load means "not initialised, not populated".
        Self { init: InitState::NotInitialised, populated: false }
    }
}

impl ApiSlot {
    pub fn ready(&mut self) {
        self.init = InitState::Ready;
    }
}

#[derive(Debug)]
pub struct DeviceManager {
    /// `0x606691a` — device name has its OWN init byte (§13), so GetName must not assume GetCount ran.
    name_init: InitState,
    /// `0x6052570` — whether the device list has been populated.
    list_populated: bool,
    /// `0x60545b8` — the cached count.
    count: u32,
    init: InitState,
}

impl Default for DeviceManager {
    fn default() -> Self {
        // Every measured global is `.bss`: zero at load, flag unset.
        Self { list_populated: false, count: 0, init: InitState::NotInitialised, name_init: InitState::NotInitialised }
    }
}

impl DeviceManager {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn initialise(&mut self) {
        self.init = InitState::Ready;
    }

    /// `cuDeviceGetName(char *name, int len, CUdevice ordinal)`.
    ///
    /// Measured signature (§13): `len` is a 32-bit `int` and the ordinal is **sign-extended**, so a
    /// negative index is representable and must be rejected rather than wrapped.
    ///
    /// Returns the number of bytes to copy on success, or an error code. Truncation rules are **not**
    /// measured, so this refuses rather than silently truncating — the caller decides.
    pub fn get_name<F>(&mut self, ordinal: i64, buf_len: i32, probe: F) -> Result<String, i32>
    where
        F: FnOnce(i64) -> Option<String>,
    {
        let ready = self.name_init == InitState::Ready;
        if ordinal < 0 || buf_len <= 0 {
            return Err(CUDA_ERROR_INVALID_DEVICE);
        }
        if !ready {
            // No conclusion: the 999 seed stands (§11). Never success.
            return Err(crate::entry::CUDA_ERROR_UNKNOWN);
        }
        let name = probe(ordinal).ok_or(CUDA_ERROR_INVALID_DEVICE)?;
        if name.len() + 1 > buf_len as usize {
            // Would truncate. The measured code passes `len` straight to the copy, and what it does on
            // overflow was not observed, so this refuses instead of guessing.
            return Err(CUDA_ERROR_INVALID_VALUE);
        }
        Ok(name)
    }

    /// The device-name API's own init byte (§13) — deliberately separate from `initialise`.
    pub fn initialise_name(&mut self) {
        self.name_init = InitState::Ready;
    }

    /// Inject the discovered device count.
    ///
    /// What the vendor's enumeration (`0x187b2a0`) actually reads is **not** established (§12), so the
    /// count is supplied by the platform layer rather than probed here.
    pub fn set_count(&mut self, n: u32) {
        self.count = n;
        self.list_populated = true;
    }

    /// The device name to report. Not measured — the vendor fills it from its own enumeration — so this
    /// returns a clearly-ours string rather than pretending to reproduce a vendor value.
    pub fn device_name(&self) -> String {
        "OpenCUDA device".to_string()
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
    fn get_name_has_its_own_init_byte() {
        // §13: cuDeviceGetName checks 0x606691a, NOT the byte cuDeviceGetCount checks. Initialising
        // one API must not make the other ready.
        let mut m = DeviceManager::new();
        m.initialise();
        assert_eq!(m.get_name(0, 256, |_| Some("X".into())), Err(CUDA_ERROR_UNKNOWN));
        m.initialise_name();
        assert_eq!(m.get_name(0, 256, |_| Some("X".into())), Ok("X".into()));
    }

    #[test]
    fn negative_ordinal_is_rejected_not_wrapped() {
        // Measured: the ordinal is sign-extended (`movslq %edx,%rbx`), so negatives are representable.
        let mut m = DeviceManager::new();
        m.initialise_name();
        assert_eq!(m.get_name(-1, 256, |_| Some("X".into())), Err(CUDA_ERROR_INVALID_DEVICE));
    }

    #[test]
    fn name_that_would_truncate_is_refused_not_cut() {
        let mut m = DeviceManager::new();
        m.initialise_name();
        assert_eq!(m.get_name(0, 4, |_| Some("verylongname".into())), Err(CUDA_ERROR_INVALID_VALUE));
        assert_eq!(m.get_name(0, 16, |_| Some("short".into())), Ok("short".into()));
    }

    #[test]
    fn zero_length_buffer_is_invalid() {
        let mut m = DeviceManager::new();
        m.initialise_name();
        assert_eq!(m.get_name(0, 0, |_| Some("X".into())), Err(CUDA_ERROR_INVALID_DEVICE));
    }

    #[test]
    fn count_is_zero_before_any_population() {
        // Every measured global is .bss: zero at load.
        let m = DeviceManager::new();
        assert_eq!(m.cached_count(), 0);
        assert!(!m.is_populated());
    }
}
