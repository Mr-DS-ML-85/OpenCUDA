//! The retry loop and global callback hook, from `spec/re/libcublas.md` §13 only.
//!
//! Measured shape of `cublasSgemm_v2`'s body:
//!
//! ```text
//! loop:
//!   state = global_state
//!   if state[+0x4] == 1 { ... }          ; mode, re-checked EVERY iteration
//!   ...
//!   if global_callback != NULL { result = global_callback(state[+0x8]) }
//!   global_result = result
//!   jmp loop                             ; it retries
//! ```
//!
//! Two behaviours a naive implementation gets wrong, both measured:
//! * the mode is read **inside** the loop, so a change mid-operation is observed;
//! * the operation can iterate more than once, so treating it as single-shot diverges under contention.

use crate::context::Context;
use std::sync::atomic::{AtomicUsize, Ordering};

/// The global callback pointer measured at `0x35a7b70`. Called only when non-null, and its return
/// value is stored into the other global (`0x35af990` in the reference).
///
/// The *identity* of this callback is not established (§13). It is modelled as an opaque slot so the
/// clean-room runtime can install whatever the caller needs without claiming to know what the vendor
/// installs. Implemented with a `Mutex<Option<Box<dyn Fn>>>` rather than a raw pointer so the crate
/// can keep `deny(unsafe_code)` — the reference's `test %rdx,%rdx` guard becomes `Option::is_some`.
pub struct CallbackSlot {
    f: std::sync::Mutex<Option<Box<dyn Fn(usize) -> usize + Send + Sync>>>,
}

impl Default for CallbackSlot {
    fn default() -> Self {
        Self { f: std::sync::Mutex::new(None) }
    }
}

impl CallbackSlot {
    pub fn new() -> Self {
        Self::default()
    }

    /// Install a callback. `None` clears it, matching the measured `test %rdx,%rdx` guard.
    pub fn install<F>(&self, f: Option<F>)
    where
        F: Fn(usize) -> usize + Send + Sync + 'static,
    {
        *self.f.lock().unwrap_or_else(|e| e.into_inner()) = f.map(|f| Box::new(f) as Box<_>);
    }

    pub fn is_installed(&self) -> bool {
        self.f.lock().unwrap_or_else(|e| e.into_inner()).is_some()
    }

    /// Invoke the callback with the state's `+0x8` value, if one is installed.
    ///
    /// Returns `None` when no callback is present — the reference's `test`/`je` path.
    pub fn call(&self, opaque: usize) -> Option<usize> {
        let guard = self.f.lock().unwrap_or_else(|e| e.into_inner());
        guard.as_ref().map(|f| f(opaque))
    }
}

/// Upper bound on retries. The reference loops until an internal path exits; a clean-room runtime
/// must bound it, because an unbounded loop inside a library call is a hang the caller cannot see.
pub const MAX_ATTEMPTS: u32 = 8;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DispatchError {
    /// Every attempt reported "retry" until the bound was hit.
    Exhausted { attempts: u32 },
    /// The per-attempt work failed outright; retrying would not help.
    Failed,
}

/// Run the measured loop shape over a caller-supplied attempt function.
///
/// The attempt closure receives the mode **freshly read this iteration**, which is the behaviour §13
/// measured and the reason a cached mode is wrong here.
pub fn run<F>(ctx: &Context, mut attempt: F) -> Result<usize, DispatchError>
where
    F: FnMut(bool) -> Option<usize>,
{
    for i in 0..MAX_ATTEMPTS {
        let mode_is_device = ctx.mode_is_device();
        match attempt(mode_is_device) {
            Some(v) => return Ok(v),
            None => continue,
        }
    }
    Err(DispatchError::Exhausted { attempts: MAX_ATTEMPTS })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::PointerMode;

    #[test]
    fn no_callback_installed_returns_none() {
        // §13: `test %rdx,%rdx; je` — a null global is simply skipped.
        let s = CallbackSlot::new();
        assert!(!s.is_installed());
        assert_eq!(s.call(1234), None);
    }

    #[test]
    fn installed_callback_receives_the_opaque_field() {
        // §13: +0x8 is loaded into %rdi and passed to the callback.
        let s = CallbackSlot::new();
        let c = Context::new();
        c.set_opaque(0x40);
        s.install(Some(|v: usize| v + 1));
        assert!(s.is_installed());
        assert_eq!(s.call(c.opaque()), Some(0x41));
        s.install::<fn(usize) -> usize>(None);
        assert!(!s.is_installed());
        assert_eq!(s.call(c.opaque()), None);
    }

    #[test]
    fn loop_reads_the_mode_every_iteration() {
        // §13: `cmpl $0x1,0x4(%rdx)` sits INSIDE the loop. A mode flip mid-operation must be seen.
        let c = Context::new();
        c.initialise();
        let mut seen = Vec::new();
        let r = run(&c, |is_device| {
            seen.push(is_device);
            if seen.len() == 3 {
                c.set_mode(PointerMode::Device);
            }
            if seen.len() >= 4 { Some(7) } else { None }
        });
        assert_eq!(r, Ok(7));
        assert_eq!(seen, vec![false, false, false, true]);
    }

    #[test]
    fn loop_is_bounded_not_infinite() {
        // The reference loops until an internal exit; we bound it, because an unbounded loop in a
        // library call is a hang the caller cannot observe.
        let c = Context::new();
        c.initialise();
        let mut n = 0;
        let r = run(&c, |_| { n += 1; None });
        assert_eq!(r, Err(DispatchError::Exhausted { attempts: MAX_ATTEMPTS }));
        assert_eq!(n, MAX_ATTEMPTS as usize);
    }

    #[test]
    fn first_attempt_success_does_not_iterate() {
        let c = Context::new();
        c.initialise();
        let mut n = 0;
        assert_eq!(run(&c, |_| { n += 1; Some(1) }), Ok(1));
        assert_eq!(n, 1);
    }
}
