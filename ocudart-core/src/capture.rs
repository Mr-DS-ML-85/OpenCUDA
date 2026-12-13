//! Clean-room stream-capture semantics, from `spec/re/libcudart.md` §10 only.
//!
//! Measured facts this implements:
//! * `cudaStreamBeginCapture` takes **two** arguments, the second a 32-bit **mode**
//!   (`mov %esi,%r14d`).
//! * Capture is gated by **one state flag** (`mov 0x4ec(%rax),%edx` + `test`), not a per-stream
//!   lookup.
//! * Invalid state is reported by **returning an error code in `eax`** (`$0x4`, `$0xe`), never by
//!   faulting.

/// Capture mode. `u32`-backed: the vendor passes it in a 32-bit register.
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CaptureMode {
    Global = 0,
    /// The mode llama.cpp uses under `GGML_CUDA_GRAPHS`.
    ThreadLocal = 1,
    Relaxed = 2,
}

impl CaptureMode {
    pub fn from_u32(v: u32) -> Option<Self> {
        Some(match v {
            0 => Self::Global,
            1 => Self::ThreadLocal,
            2 => Self::Relaxed,
            _ => return None,
        })
    }
}

/// Result codes the reference returns in `eax`. Values are the measured immediates; the public
/// `cudaError` names are deliberately not asserted (`spec/re/libcudart.md` §10).
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CaptureError {
    /// Staged by the reference before the null-stream test.
    InvalidValue = 0x4,
    /// Staged when the state flag is already set — capture already active.
    InvalidState = 0xe,
}

/// Capture state: one flag plus the mode that set it.
///
/// The spec shows the vendor keeping a single field at `0x4ec`; a single flag is therefore the
/// faithful model. Keeping the mode alongside it is what `EndCapture` needs to return.
#[derive(Debug, Default)]
pub struct CaptureState {
    active: std::sync::atomic::AtomicBool,
    mode: std::sync::atomic::AtomicU32,
}

use std::sync::atomic::Ordering;

impl CaptureState {
    pub fn new() -> Self {
        Self::default()
    }

    /// `cudaStreamBeginCapture`.
    ///
    /// A null stream is rejected with [`CaptureError::InvalidValue`] — the reference stages
    /// `0x4` exactly this way. Beginning an already-active capture returns
    /// [`CaptureError::InvalidState`], matching the flag test.
    pub fn begin(&self, stream_is_null: bool, mode: CaptureMode) -> Result<(), CaptureError> {
        if stream_is_null {
            return Err(CaptureError::InvalidValue);
        }
        if self.active.compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed).is_err() {
            return Err(CaptureError::InvalidState);
        }
        self.mode.store(mode as u32, Ordering::Release);
        Ok(())
    }

    /// `cudaStreamEndCapture` — returns the mode that was captured.
    pub fn end(&self) -> Option<CaptureMode> {
        if self.active.swap(false, Ordering::AcqRel) {
            CaptureMode::from_u32(self.mode.load(Ordering::Acquire))
        } else {
            None
        }
    }

    /// `cudaStreamIsCapturing` — the flag the reference reads at `0x4ec`.
    pub fn is_capturing(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_is_32_bit_backed() {
        assert_eq!(std::mem::size_of::<CaptureMode>(), 4);
    }

    #[test]
    fn null_stream_is_invalid_value_not_a_panic() {
        let s = CaptureState::new();
        assert_eq!(s.begin(true, CaptureMode::ThreadLocal), Err(CaptureError::InvalidValue));
        assert!(!s.is_capturing());
    }

    #[test]
    fn nested_capture_is_refused() {
        // Spec §10: one state flag, non-zero gates capture.
        let s = CaptureState::new();
        assert_eq!(s.begin(false, CaptureMode::ThreadLocal), Ok(()));
        assert_eq!(s.begin(false, CaptureMode::ThreadLocal), Err(CaptureError::InvalidState));
    }

    #[test]
    fn end_returns_the_captured_mode() {
        let s = CaptureState::new();
        s.begin(false, CaptureMode::Relaxed).unwrap();
        assert_eq!(s.end(), Some(CaptureMode::Relaxed));
        assert!(!s.is_capturing());
    }

    #[test]
    fn end_without_capture_is_none_not_an_error_panic() {
        let s = CaptureState::new();
        assert_eq!(s.end(), None);
    }

    #[test]
    fn capture_can_be_restarted_after_end() {
        let s = CaptureState::new();
        s.begin(false, CaptureMode::Global).unwrap();
        s.end();
        assert_eq!(s.begin(false, CaptureMode::ThreadLocal), Ok(()));
        assert_eq!(s.end(), Some(CaptureMode::ThreadLocal));
    }
}
