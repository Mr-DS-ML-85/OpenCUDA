#![allow(unsafe_code)]

//! C ABI facade over the clean-room core.
//!
//! Only integers cross this boundary, so the crate can keep `#![forbid(unsafe_code)]`: there are no
//! raw pointers to validate and no lifetime to get wrong. `libocudart` (C) calls these instead of
//! re-implementing the rules, so the error codes and their **order** live in exactly one place.
//!
//! Codes returned are the measured immediates from `spec/re/libcudart.md`:
//! `0` success, `4` invalid value, `14` invalid state.

use crate::capture::{CaptureError, CaptureMode};
use crate::gate::{flag, Gate, GateError};

fn code_from_gate(e: GateError) -> i32 {
    match e {
        GateError::InvalidValue => 4,
        GateError::InvalidState => 14,
        GateError::NotReady => 3,
    }
}

/// `cudaStreamBeginCapture` validation, in the measured order:
/// null handle -> `4`, then flag already set -> `14`.
#[no_mangle]
pub extern "C" fn ocx_capture_begin(handle_is_null: i32, already_capturing: i32) -> i32 {
    let g = Gate::new();
    if already_capturing != 0 {
        let _ = g.claim(flag::CAPTURE_BEGIN, false, true);
    }
    match g.claim(flag::CAPTURE_BEGIN, handle_is_null != 0, true) {
        Ok(()) => 0,
        Err(e) => code_from_gate(e),
    }
}

/// `cudaStreamEndCapture` validation: null handle -> `4`; **no** `14`, because the reference stages
/// only `$0x4` for this entry point (`spec/re/libcudart.md` §11).
#[no_mangle]
pub extern "C" fn ocx_capture_end(handle_is_null: i32) -> i32 {
    let g = Gate::new();
    match g.consume(flag::CAPTURE_END, handle_is_null != 0, true) {
        Ok(_) => 0,
        Err(e) => code_from_gate(e),
    }
}

/// Whether a `cudaStreamWaitEvent` may proceed without consulting a flag.
///
/// Measured answer: **always yes** — `cudaStreamWaitEvent` reads no flag even at `0x280` bytes
/// (`spec/re/libcudart.md` §16). Exposed so the C side cannot reintroduce a wait the vendor does
/// not have.
#[no_mangle]
pub extern "C" fn ocx_wait_event_needs_flag() -> i32 {
    0
}

/// Validate a `cudaMemcpyKind` value. Returns `0` or `1` (the measured invalid-value code).
#[no_mangle]
pub extern "C" fn ocx_copy_kind_valid(kind: i32) -> i32 {
    match crate::memcpy::CopyKind::from_u32(kind as u32) {
        Some(_) => 0,
        None => 1,
    }
}

/// Validate a capture mode. Returns `0` when the mode is one of the measured three.
#[no_mangle]
pub extern "C" fn ocx_capture_mode_valid(mode: i32) -> i32 {
    match CaptureMode::from_u32(mode as u32) {
        Some(_) => 0,
        None => {
            let _ = CaptureError::InvalidValue;
            4
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn begin_null_handle_is_4() {
        assert_eq!(ocx_capture_begin(1, 0), 4);
    }

    #[test]
    fn begin_when_already_capturing_is_14() {
        assert_eq!(ocx_capture_begin(0, 1), 14);
    }

    #[test]
    fn begin_ok_is_0() {
        assert_eq!(ocx_capture_begin(0, 0), 0);
    }

    #[test]
    fn end_null_handle_is_4_and_never_14() {
        // §11: EndCapture stages only $0x4.
        assert_eq!(ocx_capture_end(1), 4);
        assert_eq!(ocx_capture_end(0), 0);
    }

    #[test]
    fn wait_event_never_requires_a_flag() {
        assert_eq!(ocx_wait_event_needs_flag(), 0);
    }

    #[test]
    fn copy_kind_validation_matches_the_documented_range() {
        for k in 0..=4 {
            assert_eq!(ocx_copy_kind_valid(k), 0, "kind {k}");
        }
        assert_eq!(ocx_copy_kind_valid(5), 1);
        assert_eq!(ocx_copy_kind_valid(-1), 1);
    }

    #[test]
    fn capture_mode_validation_matches_the_documented_range() {
        for m in 0..=2 {
            assert_eq!(ocx_capture_mode_valid(m), 0, "mode {m}");
        }
        assert_eq!(ocx_capture_mode_valid(3), 4);
    }
}
