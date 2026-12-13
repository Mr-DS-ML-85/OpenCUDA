//! The shared API gate, from `spec/re/libcudart.md` §11 only.
//!
//! Every measured entry point performs the same five steps in the same order:
//!
//! ```text
//! fetch state -> null-check handle ($0x4) -> validate -> read subsystem flag ($0xe) -> dispatch
//! ```
//!
//! The vendor repeats this per entry point because it is compiled that way. We factor it once and
//! keep the **observable order** identical, which is what the spec requires.

/// Error codes measured as immediates in the reference. Public `cudaError` names are deliberately
/// not asserted — the disassembly shows numbers, not names.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GateError {
    /// `$0x4` — staged before the null-handle test.
    InvalidValue,
    /// `$0xe` — staged when a subsystem flag is already set.
    InvalidState,
    /// `42b00` returned non-zero: lazy init or validation failed.
    NotReady,
}

/// Measured flag offsets in the reference state object.
///
/// Consecutive offsets (`0x4ec` -> `0x4fc` = `0x10`) show these are **records in a fixed-layout
/// table**, not unrelated globals. We model that as data so the layout knowledge lives in one
/// place.
pub mod flag {
    pub const GRAPH_LAUNCH: usize = 0x4dc;
    pub const CAPTURE_BEGIN: usize = 0x4ec;
    pub const CAPTURE_END: usize = 0x4fc;
    pub const GRAPH_EXEC_UPDATE: usize = 0x53c;
    /// Cooperative launch — measured in `cudaLaunchCooperativeKernel` (§22).
    pub const COOPERATIVE_LAUNCH: usize = 0x434;
    /// Graph node enumeration — measured in `cudaGraphGetNodes` (§22).
    pub const GRAPH_NODES: usize = 0x508;
    /// Event family — measured in **`cudaEventRecordWithFlags`**, not `cudaEventRecord`
    /// (`spec/re/libcudart.md` §23 corrects the §16 attribution).
    /// `cudaStreamWaitEvent` shows no flag even at 0x280 bytes, so waiting needs none while
    /// recording does.
    pub const EVENT: usize = 0x5c8;
}

/// Measured handle fields. Correction recorded in `spec/re/libcudart.md` §13: `0x108` is a
/// **generic** field on every runtime handle, not specific to executable handles — a stream handle
/// uses it too.
///
/// ```text
/// handle + 0x100 -> ops / dispatch table  (synchronize calls *0x10 and *0x20 through it)
/// handle + 0x108 -> state object          (every family reaches its flag through this)
/// ```
pub mod handle {
    /// Second dispatch table. Measured in `cudaStreamBeginCapture` (`spec/re/libcudart.md` §24),
    /// which calls slot `0x20` through it *in addition to* a slot `0x10` call through [`OPS_PTR`].
    /// One call each, for different steps of the same operation — so the two are not
    /// interchangeable, and §13's two-field model was incomplete.
    pub const AUX_PTR: usize = 0xf8;
    /// Ops / dispatch table. Slots `0x10` and `0x20` are called by memcpy, capture and sync.
    pub const OPS_PTR: usize = 0x100;
    /// State object holding the per-subsystem flag records.
    pub const STATE_PTR: usize = 0x108;
}

/// Deprecated alias kept so earlier call sites still name the measured field.
pub const HANDLE_STATE_PTR: usize = handle::STATE_PTR;

/// A subsystem gate: one flag per entry point, read and set under the same rules.
#[derive(Debug, Default)]
pub struct Gate {
    launch: std::sync::atomic::AtomicBool,
    begin: std::sync::atomic::AtomicBool,
    end: std::sync::atomic::AtomicBool,
    exec_update: std::sync::atomic::AtomicBool,
    event: std::sync::atomic::AtomicBool,
    coop_launch: std::sync::atomic::AtomicBool,
    graph_nodes: std::sync::atomic::AtomicBool,
}

use std::sync::atomic::Ordering;

impl Gate {
    pub fn new() -> Self {
        Self::default()
    }

    fn slot(&self, offset: usize) -> Option<&std::sync::atomic::AtomicBool> {
        match offset {
            flag::GRAPH_LAUNCH => Some(&self.launch),
            flag::CAPTURE_BEGIN => Some(&self.begin),
            flag::CAPTURE_END => Some(&self.end),
            flag::GRAPH_EXEC_UPDATE => Some(&self.exec_update),
            flag::EVENT => Some(&self.event),
            flag::COOPERATIVE_LAUNCH => Some(&self.coop_launch),
            flag::GRAPH_NODES => Some(&self.graph_nodes),
            _ => None,
        }
    }

    /// Run the measured preamble for one entry point.
    ///
    /// * `handle_is_null` maps to the `test %rbx,%rbx` / `$0x4` step;
    /// * `validated` maps to the `test %eax,%eax` after `call 42b00`;
    /// * `require_clear` maps to `test %edx,%edx` after the flag read — `BeginCapture` and
    ///   `GraphExecUpdate` refuse a set flag, while `EndCapture` reads the same way but treats it
    ///   as the expected condition, which is why it stages no `$0xe`.
    pub fn enter(
        &self,
        offset: usize,
        handle_is_null: bool,
        validated: bool,
        require_clear: bool,
    ) -> Result<&std::sync::atomic::AtomicBool, GateError> {
        let slot = self.slot(offset).ok_or(GateError::NotReady)?;
        if handle_is_null {
            return Err(GateError::InvalidValue);
        }
        if !validated {
            return Err(GateError::NotReady);
        }
        if require_clear && slot.load(Ordering::Acquire) {
            return Err(GateError::InvalidState);
        }
        Ok(slot)
    }

    /// `BeginCapture` / `GraphExecUpdate` style: claim the flag or report `InvalidState`.
    pub fn claim(&self, offset: usize, handle_is_null: bool, validated: bool) -> Result<(), GateError> {
        let slot = self.enter(offset, handle_is_null, validated, true)?;
        slot.store(true, Ordering::Release);
        Ok(())
    }

    /// `EndCapture` style: consume the flag, returning whether it had been set.
    pub fn consume(&self, offset: usize, handle_is_null: bool, validated: bool) -> Result<bool, GateError> {
        let slot = self.enter(offset, handle_is_null, validated, false)?;
        Ok(slot.swap(false, Ordering::AcqRel))
    }

    pub fn is_set(&self, offset: usize) -> bool {
        self.slot(offset).map(|s| s.load(Ordering::Acquire)).unwrap_or(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flag_offsets_are_measured_values() {
        assert_eq!(flag::CAPTURE_BEGIN, 0x4ec);
        assert_eq!(flag::CAPTURE_END, 0x4fc);
        assert_eq!(flag::GRAPH_EXEC_UPDATE, 0x53c);
        // Consecutive flags sit 0x10 apart: these are records, not unrelated globals (§11).
        assert_eq!(flag::CAPTURE_END - flag::CAPTURE_BEGIN, 0x10);
    }

    #[test]
    fn null_handle_reports_invalid_value_first() {
        // Order matters: the reference stages $0x4 before the flag read.
        let g = Gate::new();
        assert_eq!(g.claim(flag::CAPTURE_BEGIN, true, false), Err(GateError::InvalidValue));
    }

    #[test]
    fn unvalidated_state_reports_not_ready() {
        let g = Gate::new();
        assert_eq!(g.claim(flag::CAPTURE_BEGIN, false, false), Err(GateError::NotReady));
    }

    #[test]
    fn claim_then_claim_is_invalid_state() {
        let g = Gate::new();
        assert_eq!(g.claim(flag::CAPTURE_BEGIN, false, true), Ok(()));
        assert_eq!(g.claim(flag::CAPTURE_BEGIN, false, true), Err(GateError::InvalidState));
    }

    #[test]
    fn separate_entry_points_have_separate_flags() {
        // §11: each API reads its own field and nothing else.
        let g = Gate::new();
        g.claim(flag::CAPTURE_BEGIN, false, true).unwrap();
        assert!(g.is_set(flag::CAPTURE_BEGIN));
        assert!(!g.is_set(flag::CAPTURE_END));
        assert_eq!(g.claim(flag::CAPTURE_END, false, true), Ok(()));
    }

    #[test]
    fn end_capture_consumes_without_staging_invalid_state() {
        // EndCapture stages only $0x4, never $0xe (§11 table).
        let g = Gate::new();
        assert_eq!(g.consume(flag::CAPTURE_END, false, true), Ok(false));
        g.claim(flag::CAPTURE_BEGIN, false, true).unwrap();
        assert_eq!(g.consume(flag::CAPTURE_BEGIN, false, true), Ok(true));
        assert!(!g.is_set(flag::CAPTURE_BEGIN));
    }

    #[test]
    fn launch_flag_is_distinct_and_follows_the_handle_path() {
        // §12: cudaGraphLaunch reads 0x4dc after handle[0x108], not a capture flag.
        let g = Gate::new();
        g.claim(flag::GRAPH_LAUNCH, false, true).unwrap();
        assert!(g.is_set(flag::GRAPH_LAUNCH));
        assert!(!g.is_set(flag::CAPTURE_BEGIN));
        assert!(!g.is_set(flag::CAPTURE_END));
        assert_eq!(HANDLE_STATE_PTR, 0x108);
    }

    #[test]
    fn handle_has_distinct_ops_and_state_fields() {
        // §13: measured on both cudaStreamSynchronize and cudaGraphInstantiate.
        assert_eq!(handle::OPS_PTR, 0x100);
        assert_eq!(handle::STATE_PTR, 0x108);
        assert!(handle::OPS_PTR < handle::STATE_PTR);
        // They are adjacent pointers, not the same field.
        assert_eq!(handle::STATE_PTR - handle::OPS_PTR, 8);
    }

    #[test]
    fn all_four_flags_are_neighbours_in_one_layout() {
        // Measured spacings: 0x4dc -> 0x4ec = 0x10, 0x4ec -> 0x4fc = 0x10, 0x4fc -> 0x53c = 0x40.
        assert_eq!(flag::CAPTURE_BEGIN - flag::GRAPH_LAUNCH, 0x10);
        assert_eq!(flag::CAPTURE_END - flag::CAPTURE_BEGIN, 0x10);
        assert_eq!(flag::GRAPH_EXEC_UPDATE - flag::CAPTURE_END, 0x40);
    }

    #[test]
    fn context_has_three_measured_fields() {
        // §24: +0xf8 (aux table), +0x100 (ops), +0x108 (state).
        assert_eq!(handle::AUX_PTR, 0xf8);
        assert_eq!(handle::OPS_PTR, 0x100);
        assert_eq!(handle::STATE_PTR, 0x108);
        // The two tables are 8 bytes apart and distinct; the state follows.
        assert_eq!(handle::OPS_PTR - handle::AUX_PTR, 8);
        assert_eq!(handle::STATE_PTR - handle::OPS_PTR, 8);
    }

    #[test]
    fn event_flag_is_measured_and_distinct() {
        // §16: cudaEventRecord reads 0x5c8 after handle[0x108].
        let g = Gate::new();
        g.claim(flag::EVENT, false, true).unwrap();
        assert!(g.is_set(flag::EVENT));
        assert!(!g.is_set(flag::CAPTURE_BEGIN));
        assert_eq!(flag::EVENT, 0x5c8);
    }

    #[test]
    fn layout_is_not_assumed_uniform() {
        // Spacings are 0x10, 0x10, 0x40, 0x8c — so the "uniform 16-byte record" reading of §12 is
        // WEAKENED by §16 and must not be encoded as a stride. Guard against someone deriving
        // offsets arithmetically instead of using the measured constants.
        let mut offs = [flag::COOPERATIVE_LAUNCH, flag::GRAPH_LAUNCH, flag::CAPTURE_BEGIN,
                        flag::CAPTURE_END, flag::GRAPH_NODES, flag::GRAPH_EXEC_UPDATE, flag::EVENT];
        offs.sort_unstable();
        assert_eq!(offs.len(), 7);
        let spacings: Vec<usize> = offs.windows(2).map(|w| w[1] - w[0]).collect();
        // §22: spacings are 0xa8, 0x10, 0x10, 0xc, 0x34, 0x8c — NO stride exists.
        assert_eq!(spacings, vec![0xa8, 0x10, 0x10, 0xc, 0x34, 0x8c]);
        let mut uniq: Vec<usize> = spacings.clone();
        uniq.dedup();
        assert!(uniq.len() > 1, "a uniform stride would make this pass, so it must not exist");
    }

    #[test]
    fn unknown_offset_is_rejected_not_guessed() {
        let g = Gate::new();
        assert_eq!(g.claim(0x999, false, true), Err(GateError::NotReady));
    }
}
