//! The three-level runtime object model, from `spec/re/libcudart.md` §13 only.
//!
//! Measured structure:
//!
//! ```text
//! handle + 0x100 -> ops   / dispatch table   (slots 0x8, 0x10, 0x18, 0x20)
//! handle + 0x108 -> state / flag records     (0x4dc, 0x4ec, 0x4fc, 0x53c)
//! ```
//!
//! The vendor reaches these by offset from a `void*`. We model them as borrowed types, because the
//! compiler then enforces the same separation the vendor enforces by convention: a wrong slot or a
//! neighbouring API's flag cannot be reached without naming the wrong type.

use crate::gate::{flag, handle as hptr};

/// Dispatch slots measured as called. The values are the **offsets used in a
/// `call *0xN(%rax)`** instruction, not indices into an array we own.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Slot {
    /// `call *0x8(%rax)` — observed in `cudaMemcpy_ptds` (§9).
    Query = 0x8,
    /// `call *0x10(%rax)` — observed in `cudaMemcpy_ptds`, `BeginCapture`, `Synchronize`.
    Submit = 0x10,
    /// `call *0x20(%rax)` — observed in the same three families.
    Wait = 0x20,
}

impl Slot {
    pub fn from_offset(off: usize) -> Option<Self> {
        Some(match off {
            0x8 => Self::Query,
            0x10 => Self::Submit,
            0x20 => Self::Wait,
            _ => return None,
        })
    }
}

/// Which host-side block a pointer refers to. The clean-room design carries this explicitly so
/// the engine choice in [`crate::memcpy`] never has to infer it from a raw address.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Block {
    Host,
    Device,
}

/// A dispatch table. `slots` records which of the measured slots this handle actually has, so a
/// call to a missing slot is an error rather than a jump through a null.
#[derive(Debug, Default, Clone)]
pub struct Ops {
    slots: Vec<Slot>,
}

impl Ops {
    /// Build from the slots observed on a real object.
    pub fn with_slots(slots: &[Slot]) -> Self {
        Self { slots: slots.to_vec() }
    }

    pub fn supports(&self, s: Slot) -> bool {
        self.slots.contains(&s)
    }
}

/// Per-subsystem status records. Offsets are measured; record *contents* beyond the flag are not
/// (`spec/re/libcudart.md` §11, §13), so only the flag is modelled.
#[derive(Debug, Default)]
pub struct State {
    launch: std::sync::atomic::AtomicBool,
    cap_begin: std::sync::atomic::AtomicBool,
    cap_end: std::sync::atomic::AtomicBool,
    exec_update: std::sync::atomic::AtomicBool,
    event: std::sync::atomic::AtomicBool,
}

use std::sync::atomic::Ordering;

impl State {
    pub fn new() -> Self {
        Self::default()
    }

    fn cell(&self, off: usize) -> Option<&std::sync::atomic::AtomicBool> {
        match off {
            o if o == flag::GRAPH_LAUNCH => Some(&self.launch),
            o if o == flag::CAPTURE_BEGIN => Some(&self.cap_begin),
            o if o == flag::CAPTURE_END => Some(&self.cap_end),
            o if o == flag::GRAPH_EXEC_UPDATE => Some(&self.exec_update),
            o if o == flag::EVENT => Some(&self.event),
            _ => None,
        }
    }

    pub fn flag(&self, off: usize) -> Option<bool> {
        self.cell(off).map(|c| c.load(Ordering::Acquire))
    }

    pub fn set_flag(&self, off: usize, v: bool) -> bool {
        match self.cell(off) {
            Some(c) => { c.store(v, Ordering::Release); true }
            None => false,
        }
    }
}

/// A runtime handle: an ops table plus a state object, exactly as measured.
///
/// Holding both by reference mirrors `handle[+0x100]` and `handle[+0x108]`. There is no way to
/// obtain a [`State`] from an [`Ops`] or vice versa, so the two fields cannot be confused the way a
/// mistyped offset can.
#[derive(Debug)]
pub struct Handle<'a> {
    pub ops: &'a Ops,
    pub state: &'a State,
    pub block: Block,
}

impl<'a> Handle<'a> {
    pub fn new(ops: &'a Ops, state: &'a State, block: Block) -> Self {
        Self { ops, state, block }
    }

    /// Dispatch through a measured slot, refusing an absent one instead of jumping through null.
    pub fn dispatch(&self, slot: Slot) -> Result<Slot, HandleError> {
        if self.ops.supports(slot) {
            Ok(slot)
        } else {
            Err(HandleError::MissingSlot(slot))
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum HandleError {
    MissingSlot(Slot),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn measured_handle_offsets() {
        assert_eq!(hptr::OPS_PTR, 0x100);
        assert_eq!(hptr::STATE_PTR, 0x108);
    }

    #[test]
    fn slot_offsets_are_the_measured_call_sites() {
        assert_eq!(Slot::from_offset(0x8), Some(Slot::Query));
        assert_eq!(Slot::from_offset(0x10), Some(Slot::Submit));
        assert_eq!(Slot::from_offset(0x20), Some(Slot::Wait));
        // 0x18 was never observed as a call target, so it is not guessed into existence.
        assert_eq!(Slot::from_offset(0x18), None);
        assert_eq!(Slot::from_offset(0x100), None);
    }

    #[test]
    fn missing_slot_is_an_error_not_a_null_call() {
        let ops = Ops::with_slots(&[Slot::Submit]);
        let st = State::new();
        let h = Handle::new(&ops, &st, Block::Device);
        assert_eq!(h.dispatch(Slot::Submit), Ok(Slot::Submit));
        assert_eq!(h.dispatch(Slot::Wait), Err(HandleError::MissingSlot(Slot::Wait)));
    }

    #[test]
    fn state_flags_are_per_subsystem() {
        let st = State::new();
        assert_eq!(st.set_flag(flag::CAPTURE_BEGIN, true), true);
        assert_eq!(st.flag(flag::CAPTURE_BEGIN), Some(true));
        assert_eq!(st.flag(flag::CAPTURE_END), Some(false));
        assert_eq!(st.flag(flag::GRAPH_LAUNCH), Some(false));
    }

    #[test]
    fn unknown_flag_offset_is_not_silently_allocated() {
        let st = State::new();
        assert_eq!(st.flag(0x999), None);
        assert_eq!(st.set_flag(0x999, true), false);
    }

    #[test]
    fn handle_cannot_swap_ops_for_state() {
        // Compile-time property worth stating: the two fields are distinct types. This test
        // documents it; the real guarantee is that the code above type-checks.
        let ops = Ops::with_slots(&[Slot::Query, Slot::Submit, Slot::Wait]);
        let st = State::new();
        let h = Handle::new(&ops, &st, Block::Host);
        assert!(h.ops.supports(Slot::Query));
        assert_eq!(h.state.flag(flag::CAPTURE_BEGIN), Some(false));
    }
}
