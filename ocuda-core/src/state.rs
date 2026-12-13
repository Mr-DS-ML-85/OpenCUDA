//! The universal state accessor — from `spec/re/libcuda.md` §15 only.
//!
//! Measured: every implementation calls `0x3aa0d0(handle, &out)`, which returns the state pointer
//! cached at `handle[+0x0]`, and initialises when that cache is null.
//!
//! ```text
//! mov (%rdi),%rax      handle->[0]
//! test %rax,%rax
//! je   initialise
//! mov %rax,(%rsi)      *out = cached
//! xor  %eax,%eax       return 0
//! ```

use crate::entry::{CUDA_ERROR_UNKNOWN, CUDA_SUCCESS};

/// `CUDA_ERROR_NOT_INITIALIZED` — the code for "the accessor could not establish state".
pub const CUDA_ERROR_NOT_INITIALIZED: i32 = 3;

/// A handle whose first word caches a state pointer, exactly as measured.
#[derive(Debug, Default)]
pub struct Handle {
    cached: Option<Box<State>>,
}

/// Opaque runtime state. Its *contents* were never measured, so this type holds nothing but an
/// identity — inventing fields here would be guessing at the vendor's layout.
#[derive(Debug)]
pub struct State {
    /// Number of successful `get_or_create` calls, so a test can prove the cache is used.
    pub hits: u64,
}

impl Default for State {
    fn default() -> Self {
        Self { hits: 0 }
    }
}

/// The global init state read at `0x6067c7c`. Value `2` was measured as a special case (§15), with no
/// established meaning — so it is preserved as a number rather than named.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct GlobalInit(pub i32);

impl Default for GlobalInit {
    fn default() -> Self {
        Self(0)
    }
}

impl Handle {
    pub fn new() -> Self {
        Self::default()
    }

    /// `0x3aa0d0` — get the cached state, or create it.
    ///
    /// Returns `Ok(state)` on success and `Err(code)` otherwise. The `create` closure is only invoked
    /// when the cache is empty, which is the measured `test`/`je` behaviour, and a test asserts that by
    /// passing a creator that panics on a second call.
    pub fn get_or_create<F>(&mut self, create: F) -> Result<&State, i32>
    where
        F: FnOnce() -> Option<State>,
    {
        if self.cached.is_none() {
            match create() {
                Some(s) => self.cached = Some(Box::new(s)),
                // Creation failed: the measured path returns an error code, not a null dereference,
                // and the caller's error slot keeps its 999 seed (§11).
                None => return Err(CUDA_ERROR_NOT_INITIALIZED),
            }
        }
        let st = self.cached.as_mut().expect("just ensured");
        st.hits += 1;
        Ok(st)
    }

    pub fn is_initialised(&self) -> bool {
        self.cached.is_some()
    }

    /// Clear the cache, as a context teardown would.
    pub fn clear(&mut self) {
        self.cached = None;
    }
}

/// Outcome of a call that reached the accessor.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum AccessorResult {
    Success,
    Failed(i32),
}

impl AccessorResult {
    pub fn code(self) -> i32 {
        match self {
            AccessorResult::Success => CUDA_SUCCESS,
            AccessorResult::Failed(c) => c,
        }
    }
}

/// Convenience: run the measured accessor step and map it to a code, defaulting to 999 when no
/// conclusion was reached (§11).
pub fn access(
    handle: &mut Handle,
    create: impl FnOnce() -> Option<State>,
    body: impl FnOnce(&State) -> Option<i32>,
) -> i32 {
    match handle.get_or_create(create) {
        Err(code) => code,
        Ok(st) => body(st).unwrap_or(CUDA_ERROR_UNKNOWN),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_call_creates_and_second_uses_the_cache() {
        let mut h = Handle::new();
        assert!(!h.is_initialised());
        let mut calls = 0;
        h.get_or_create(|| { calls += 1; Some(State::default()) } as Option<State>).unwrap();
        // Second call must NOT invoke the creator: measured `test`/`je`. The closure panics if it does.
        h.get_or_create(|| panic!("must not re-create")).unwrap();
        assert_eq!(calls, 1);
        assert!(h.is_initialised());
    }

    #[test]
    fn failed_creation_returns_a_code_not_a_null_deref() {
        let mut h = Handle::new();
        assert_eq!(h.get_or_create(|| None).err(), Some(CUDA_ERROR_NOT_INITIALIZED));
        assert!(!h.is_initialised());
    }

    #[test]
    fn clear_forces_recreation() {
        let mut h = Handle::new();
        h.get_or_create(|| Some(State::default())).unwrap();
        h.clear();
        assert!(!h.is_initialised());
        h.get_or_create(|| Some(State::default())).unwrap();
        assert!(h.is_initialised());
    }

    #[test]
    fn access_defaults_to_999_when_the_body_reaches_no_conclusion() {
        // §11: no conclusion means the seed stands, never success.
        let mut h = Handle::new();
        assert_eq!(access(&mut h, || Some(State::default()), |_| None), CUDA_ERROR_UNKNOWN);
        assert_ne!(access(&mut h, || Some(State::default()), |_| None), CUDA_SUCCESS);
    }

    #[test]
    fn access_propagates_creation_failure() {
        let mut h = Handle::new();
        assert_eq!(access(&mut h, || None, |_| Some(CUDA_SUCCESS)), CUDA_ERROR_NOT_INITIALIZED);
    }

    #[test]
    fn accessor_returns_the_body_result_when_determined() {
        let mut h = Handle::new();
        assert_eq!(access(&mut h, || Some(State::default()), |_| Some(0)), CUDA_SUCCESS);
    }
}
