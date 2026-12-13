//! The universal driver entry protocol — from `spec/re/libcuda.md` §11 only.
//!
//! Measured in **17 of 17** resolved implementations:
//!
//! ```text
//! cmpb $0x0, global_init_byte     ; consult initialisation state first
//! movl $0x3e7, error_slot         ; default the result to 999 = CUDA_ERROR_UNKNOWN
//! movq $0x0, out1                 ; zero output parameters up front
//! movq $0x0, out2
//! ```
//!
//! Points 1–3 are pure bookkeeping and belong in one place. Point 4 — overwriting only on a determined
//! outcome — is why [`Entry::finish`] takes an `Option`, so "no conclusion reached" cannot be confused
//! with success.

/// `CUDA_ERROR_UNKNOWN`, the value every driver implementation seeds before doing anything.
///
/// Measured as the literal `0x3e7` in all 17 minimal-path implementations, and named in
/// `spec/re/libcuda-errors.txt`.
pub const CUDA_ERROR_UNKNOWN: i32 = 999;
pub const CUDA_SUCCESS: i32 = 0;

/// Initialisation state the protocol consults first.
///
/// `Default` is `NotInitialised` because every measured global is `.bss` — zero at load, meaning "not
/// initialised" (`spec/re/libcuda.md` §12).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub enum InitState {
    Ready,
    #[default]
    NotInitialised,
}

/// Per-call entry guard. Creating one is the equivalent of the measured prologue.
#[derive(Debug)]
pub struct Entry {
    state: InitState,
    error: i32,
}

impl Entry {
    /// Begin a call the way every measured implementation does: consult init state, then default the
    /// error to `CUDA_ERROR_UNKNOWN`.
    pub fn begin(state: InitState) -> Self {
        Self { state, error: CUDA_ERROR_UNKNOWN }
    }

    /// Whether the caller may proceed. The reference's `cmpb`/branch becomes this method.
    pub fn ready(&self) -> bool {
        self.state == InitState::Ready
    }

    /// Record a determined outcome. Returns the code to hand back to the caller.
    pub fn finish(&mut self, outcome: Option<i32>) -> i32 {
        match outcome {
            Some(code) => {
                self.error = code;
                code
            }
            // No conclusion: the measured behaviour is to return the seeded 999, NOT success.
            None => self.error,
        }
    }

    /// The code that would be returned right now. Used by tests and by callers that bail out early.
    pub fn current(&self) -> i32 {
        self.error
    }
}

/// Zero an output parameter up front, matching `movq $0x0, out`.
///
/// Taking `&mut Option<T>` makes the vendor's discipline expressible in safe Rust: the slot exists and
/// is empty until something fills it.
pub fn zero_out<T>(slot: &mut Option<T>) {
    *slot = None;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_defaults_to_999_not_success() {
        // 17/17 implementations seed 0x3e7 before doing anything (§11).
        let e = Entry::begin(InitState::Ready);
        assert_eq!(e.current(), CUDA_ERROR_UNKNOWN);
        assert_eq!(e.current(), 999);
        assert_ne!(e.current(), CUDA_SUCCESS);
    }

    #[test]
    fn unwalked_path_reports_999_not_success() {
        // The failure this protocol exists to prevent: a drop-in returning SUCCESS for a path that
        // never reached a conclusion, silently passing failures up to llama.cpp.
        let mut e = Entry::begin(InitState::Ready);
        assert_eq!(e.finish(None), 999);
        assert_ne!(e.finish(None), CUDA_SUCCESS);
    }

    #[test]
    fn determined_outcome_overwrites() {
        let mut e = Entry::begin(InitState::Ready);
        assert_eq!(e.finish(Some(CUDA_SUCCESS)), CUDA_SUCCESS);
        assert_eq!(e.current(), CUDA_SUCCESS);
    }

    #[test]
    fn init_state_is_consulted_first() {
        assert!(Entry::begin(InitState::Ready).ready());
        assert!(!Entry::begin(InitState::NotInitialised).ready());
    }

    #[test]
    fn outputs_start_empty() {
        // Measured: `movq $0x0, out1` before any work, so an early return cannot leave a stale value.
        let mut out: Option<u32> = Some(7);
        zero_out(&mut out);
        assert_eq!(out, None);
    }
}
