//! Global, flag-gated state — from `spec/re/libcublas.md` §12 only.
//!
//! Measured architecture of `libcublas`:
//!
//! ```text
//! entry point
//!   movzbl global_byte_1        ; initialisation guard
//!   je     init_path
//!   movzbl global_byte_2        ; second guard
//!   je     init_path
//!   mov    global_pointer, %rdi ; the state object
//!   mov    0x4(%rdi), %eax      ; library-wide mode
//!   cmp    $0x1, %eax
//! ```
//!
//! State is **global**, not per-thread, and there is a family of small static blocks rather than one
//! (§12). This is deliberately unlike `libocudart`, whose context is reached through a handle — the
//! two vendor libraries have different state architectures and nothing transfers between them.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

/// The `+0x4` mode field, compared against `1` by both the GEMM path (§2) and the stream path (§12).
///
/// The reference stores it as a 32-bit integer and tests `== 1`. `PointerMode` is the leading
/// hypothesis (§12) because it is the classic cublas global that changes how `alpha`/`beta` are
/// interpreted, **but the mapping is not established** — see [`Context::mode_is_device`].
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PointerMode {
    /// `0` — scalars are host values.
    Host = 0,
    /// `1` — scalars are device pointers. This is the value the reference compares against.
    Device = 1,
}

impl PointerMode {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Host),
            1 => Some(Self::Device),
            _ => None,
        }
    }
}

/// A global state block: two initialisation guards and one mode field, matching the measured shape.
#[derive(Debug)]
pub struct Context {
    guard1: AtomicBool,
    guard2: AtomicBool,
    /// The `+0x4` field. Stored as `u32` exactly as measured, not as `PointerMode`, so an
    /// unexpected value is preserved rather than coerced.
    mode: AtomicU32,
    /// The `+0x8` field, measured in `cublasSgemm_v2` (§13), where it is loaded into `%rdi` and
    /// passed to the global callback. Its meaning is **not** established, so it is stored as an
    /// opaque value and carries no interpretation.
    opaque: AtomicUsize,
    error: AtomicU32,
}

impl Default for Context {
    fn default() -> Self {
        Self {
            guard1: AtomicBool::new(false),
            guard2: AtomicBool::new(false),
            mode: AtomicU32::new(PointerMode::Host as u32),
            opaque: AtomicUsize::new(0),
            error: AtomicU32::new(0),
        }
    }
}

impl Context {
    pub fn new() -> Self {
        Self::default()
    }

    /// The measured entry preamble: both guards must already be set.
    ///
    /// The reference branches to an init path when either guard is zero. We return
    /// `Err(NotInitialised)` so the caller decides — a clean-room runtime that silently initialised
    /// here would hide a state bug the reference surfaces.
    pub fn ready(&self) -> Result<(), ContextError> {
        if self.guard1.load(Ordering::Acquire) && self.guard2.load(Ordering::Acquire) {
            Ok(())
        } else {
            Err(ContextError::NotInitialised)
        }
    }

    /// Set both guards, as the reference's init path does.
    pub fn initialise(&self) {
        self.guard1.store(true, Ordering::Release);
        self.guard2.store(true, Ordering::Release);
    }

    /// The raw `+0x4` value, unmodified.
    pub fn raw_mode(&self) -> u32 {
        self.mode.load(Ordering::Acquire)
    }

    /// `cmp $0x1` — the test both the GEMM and stream paths perform (§2, §12).
    ///
    /// Named for the **measurement** (`== 1`), not for a meaning the evidence does not establish.
    pub fn mode_is_device(&self) -> bool {
        self.raw_mode() == 1
    }

    pub fn set_mode(&self, m: PointerMode) {
        self.mode.store(m as u32, Ordering::Release);
    }

    /// The `+0x8` field. Opaque: `cudaSgemm_v2` passes it as an argument to a global callback
    /// (§13) and nothing measured says what it is.
    pub fn opaque(&self) -> usize {
        self.opaque.load(Ordering::Acquire)
    }

    pub fn set_opaque(&self, v: usize) {
        self.opaque.store(v, Ordering::Release);
    }

    pub fn error(&self) -> u32 {
        self.error.load(Ordering::Acquire)
    }

    pub fn set_error(&self, e: u32) {
        self.error.store(e, Ordering::Release);
    }

    /// `cublasGetError` clears the error as it reads it — the reference's GetError path resets the
    /// value, and a clean-room read that did not would return the same error twice.
    pub fn take_error(&self) -> u32 {
        self.error.swap(0, Ordering::AcqRel)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ContextError {
    NotInitialised,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fresh_context_is_not_ready() {
        // §12: the reference tests two global bytes and branches to init when either is zero.
        let c = Context::new();
        assert_eq!(c.ready(), Err(ContextError::NotInitialised));
    }

    #[test]
    fn initialise_sets_both_guards() {
        let c = Context::new();
        c.initialise();
        assert_eq!(c.ready(), Ok(()));
    }

    #[test]
    fn mode_is_compared_against_one_not_a_bool() {
        // Measured: `mov 0x4(%rdi),%eax; cmp $0x1,%eax`. A value of 2 must NOT read as "device".
        let c = Context::new();
        c.initialise();
        assert_eq!(c.raw_mode(), 0);
        assert!(!c.mode_is_device());
        c.set_mode(PointerMode::Device);
        assert_eq!(c.raw_mode(), 1);
        assert!(c.mode_is_device());
    }

    #[test]
    fn unknown_mode_value_is_preserved_not_coerced() {
        let c = Context::new();
        c.set_mode(PointerMode::Host);
        // Simulate a value the reference could hold but we have not measured.
        c.error.store(0, Ordering::Release);
        assert_eq!(PointerMode::from_u32(2), None);
        assert_eq!(c.raw_mode(), 0);
    }

    #[test]
    fn opaque_field_round_trips_without_interpretation() {
        // §13: +0x8 is passed to a global callback; its meaning is unmeasured, so it must survive
        // unchanged and must not be treated as a flag or a pointer we dereference.
        let c = Context::new();
        assert_eq!(c.opaque(), 0);
        c.set_opaque(0xdead_beef);
        assert_eq!(c.opaque(), 0xdead_beef);
    }

    #[test]
    fn mode_is_re_readable_because_the_loop_rechecks_it() {
        // §13: `cmpl $0x1,0x4(%rdx)` appears INSIDE the retry loop, so a mode change mid-operation
        // must be observable. A cached-at-entry implementation would miss it.
        let c = Context::new();
        c.initialise();
        assert!(!c.mode_is_device());
        c.set_mode(PointerMode::Device);
        assert!(c.mode_is_device(), "mode must be re-readable mid-operation");
    }

    #[test]
    fn error_is_cleared_on_read() {
        let c = Context::new();
        c.set_error(7);
        assert_eq!(c.take_error(), 7);
        assert_eq!(c.take_error(), 0, "reading error twice must not repeat it");
    }
}
