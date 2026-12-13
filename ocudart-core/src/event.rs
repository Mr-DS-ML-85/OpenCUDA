//! Clean-room event semantics, from `spec/re/libcudart.md` §15–16 only.
//!
//! Two measured asymmetries drive this module:
//!
//! 1. **Recording** an event reads a subsystem flag at `0x5c8`; **waiting** on one reads no flag at
//!    all, even when the function is examined to `0x280` bytes (§16).
//! 2. Every event entry point reaches state through `handle[0x108]` and dispatches through
//!    `handle[0x100]`, like all five other families (§15).

use crate::gate::flag;
use crate::handle::{Handle, Slot};

/// State of a recorded event, as far as the measured evidence supports.
///
/// The reference stores its flag in the `State` record at `0x5c8`; we keep the same single bit and
/// nothing more, because the rest of that record was never observed.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum EventState {
    Idle,
    Recorded,
}

pub use crate::handle::HandleError as EventError;

/// `cudaEventRecord`.
///
/// Requires the submit slot, then sets the event flag at the measured offset. Recording twice
/// without an intervening wait is **not** an error here: the reference's flag is a status bit, and
/// nothing measured shows a refusal, so inventing one would be a guess.
pub fn record<'a>(h: &Handle<'a>) -> Result<EventState, EventError> {
    h.dispatch(Slot::Submit)?;
    h.state.set_flag(flag::EVENT, true);
    Ok(EventState::Recorded)
}

/// `cudaStreamWaitEvent`.
///
/// Measured: **no flag read**. So this must not consult `flag::EVENT` — a clean-room version that
/// "helpfully" waited for the flag would add a synchronisation point the vendor does not have, and
/// would deadlock a stream waiting on an event recorded later.
pub fn wait<'a>(h: &Handle<'a>) -> Result<(), EventError> {
    h.dispatch(Slot::Wait)?;
    Ok(())
}

/// `cudaEventQuery` / `cudaEventSynchronize` — observation only.
pub fn is_complete<'a>(h: &Handle<'a>) -> bool {
    h.state.flag(flag::EVENT).unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::handle::{Block, Ops, State};

    fn handle<'a>(ops: &'a Ops, st: &'a State) -> Handle<'a> {
        Handle::new(ops, st, Block::Device)
    }

    #[test]
    fn record_sets_the_measured_flag() {
        let ops = Ops::with_slots(&[Slot::Submit, Slot::Wait]);
        let st = State::new();
        let h = handle(&ops, &st);
        assert_eq!(record(&h), Ok(EventState::Recorded));
        assert_eq!(st.flag(flag::EVENT), Some(true));
        assert_eq!(is_complete(&h), true);
    }

    #[test]
    fn wait_does_not_touch_the_event_flag() {
        // §16: cudaStreamWaitEvent reads no flag even at 0x280 bytes. A clean-room wait that
        // consulted flag::EVENT would introduce a sync point the vendor does not have.
        let ops = Ops::with_slots(&[Slot::Submit, Slot::Wait]);
        let st = State::new();
        let h = handle(&ops, &st);
        assert_eq!(wait(&h), Ok(()));
        assert_eq!(st.flag(flag::EVENT), Some(false), "wait must not set the flag");
    }

    #[test]
    fn wait_succeeds_before_anything_is_recorded() {
        // Direct consequence of the asymmetry: waiting is legal on an unrecorded event.
        let ops = Ops::with_slots(&[Slot::Wait]);
        let st = State::new();
        let h = handle(&ops, &st);
        assert_eq!(wait(&h), Ok(()));
        assert!(!is_complete(&h));
    }

    #[test]
    fn missing_submit_slot_is_an_error_not_a_null_call() {
        let ops = Ops::with_slots(&[Slot::Query]);
        let st = State::new();
        let h = handle(&ops, &st);
        assert_eq!(record(&h), Err(EventError::MissingSlot(Slot::Submit)));
        assert_eq!(st.flag(flag::EVENT), Some(false));
    }

    #[test]
    fn event_flag_is_independent_of_capture_flags() {
        let ops = Ops::with_slots(&[Slot::Submit, Slot::Wait]);
        let st = State::new();
        let h = handle(&ops, &st);
        record(&h).unwrap();
        assert_eq!(st.flag(flag::CAPTURE_BEGIN), Some(false));
        assert_eq!(st.flag(flag::GRAPH_LAUNCH), Some(false));
    }
}
