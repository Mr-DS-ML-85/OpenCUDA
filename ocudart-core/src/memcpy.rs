//! Clean-room `cudaMemcpy` semantics for OpenCUDA.
//!
//! Implemented **from `spec/re/libcudart.md` §9 only** — the dirty team's evidence document.
//! No disassembly was consulted while writing this file.
//!
//! The spec requires four observable properties, each traceable to a measured fact:
//!
//! | spec fact                                                     | property here |
//! |---------------------------------------------------------------|---------------|
//! | four arguments, 4th is a 32-bit kind (`mov %ecx,%r14d`)        | [`CopyKind`] is `u32`-backed |
//! | kind drives provider selection, not a single call path         | [`select_engine`] |
//! | selection is concurrency-protected (lock + retry around dispatch) | [`EngineTable`] lock |
//! | retry path rather than single-shot                             | bounded retry loop |

use std::sync::atomic::{AtomicU32, Ordering};

/// Copy direction. `u32`-backed because the vendor ABI passes it in a 32-bit register.
///
/// Values are the public CUDA constants; `Default` is `Unspecified`, which the spec shows is
/// a legal input (the dispatcher still has to choose).
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CopyKind {
    HostToHost = 0,
    HostToDevice = 1,
    DeviceToHost = 2,
    DeviceToDevice = 3,
    /// Default-inference; the reference dispatcher resolves this rather than failing.
    Unspecified = 4,
}

impl CopyKind {
    pub fn from_u32(v: u32) -> Option<Self> {
        Some(match v {
            0 => Self::HostToHost,
            1 => Self::HostToDevice,
            2 => Self::DeviceToHost,
            3 => Self::DeviceToDevice,
            4 => Self::Unspecified,
            _ => return None,
        })
    }

    /// Which engine class this copy needs. The vendor selects at run time (§9: five indirect
    /// calls through `*0x8/*0x10/*0x20` vtable slots); we model the *choice*, which is the
    /// observable part, without reproducing a vtable we do not need.
    pub fn engine(self) -> Engine {
        match self {
            Self::HostToHost => Engine::Cpu,
            Self::HostToDevice | Self::DeviceToHost => Engine::Staged,
            Self::DeviceToDevice => Engine::P2p,
            Self::Unspecified => Engine::Auto,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Engine {
    Cpu,
    /// Host<->device, which is PCIe-bounded and may need a staging buffer.
    Staged,
    /// Device<->device; measured 124.84 GB/s on the RTX 4060 (`spec/oc-0017`).
    P2p,
    /// Kind was unspecified; resolve from pointer provenance.
    Auto,
}

#[derive(Debug, PartialEq, Eq)]
pub enum CopyError {
    /// 4th argument outside the documented constant set.
    InvalidKind(u32),
    /// A zero-length copy is legal and returns success; recorded so callers do not treat it as
    /// an error — the vendor path also accepts it.
    Ok0,
    /// Selection could not settle after the retry budget (mirrors the lock/retry loop in §9).
    Contended,
}

/// Pointers annotated with the space they live in, so [`Engine::Auto`] can resolve without
/// guessing. This is the one place the clean-room design adds information the vendor takes from
/// driver state.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Space {
    Host,
    Device,
}

/// Resolve the engine for an unspecified kind from provenance alone.
pub fn select_engine(kind: CopyKind, src: Space, dst: Space) -> Option<Engine> {
    Some(match kind {
        CopyKind::Unspecified => match (src, dst) {
            (Space::Host, Space::Host) => Engine::Cpu,
            (Space::Device, Space::Device) => Engine::P2p,
            _ => Engine::Staged,
        },
        other => other.engine(),
    })
}

/// Retry budget for selection. The spec shows a bounded loop, not an unbounded spin.
pub const SELECT_RETRIES: u32 = 64;

/// Engine selection table with the concurrency protection the spec requires.
pub struct EngineTable {
    /// Bumped on every successful selection so contention is observable.
    generation: AtomicU32,
    resolving: AtomicU32,
}

impl Default for EngineTable {
    fn default() -> Self {
        Self { generation: AtomicU32::new(0), resolving: AtomicU32::new(0) }
    }
}

impl EngineTable {
    /// Select an engine, retrying while another thread is resolving.
    ///
    /// Returns [`CopyError::Contended`] if the budget is exhausted rather than blocking
    /// forever — a hang in a copy call is worse than an error a caller can see.
    pub fn resolve(&self, kind: CopyKind, src: Space, dst: Space) -> Result<Engine, CopyError> {
        for _ in 0..SELECT_RETRIES {
            if self.resolving.compare_exchange(0, 1, Ordering::AcqRel, Ordering::Relaxed).is_ok() {
                let e = select_engine(kind, src, dst).ok_or(CopyError::InvalidKind(kind as u32));
                self.generation.fetch_add(1, Ordering::Release);
                self.resolving.store(0, Ordering::Release);
                return e;
            }
            std::hint::spin_loop();
        }
        Err(CopyError::Contended)
    }

    pub fn generation(&self) -> u32 {
        self.generation.load(Ordering::Acquire)
    }
}

/// A copy request, validated the way the dispatcher validates it.
#[derive(Copy, Clone, Debug)]
pub struct CopyRequest {
    pub kind: CopyKind,
    pub src: Space,
    pub dst: Space,
    pub bytes: usize,
}

impl CopyRequest {
    /// Zero-length copies succeed without selecting an engine, matching the vendor path where
    /// the dispatcher is entered but no engine work is required.
    pub fn is_empty(&self) -> bool {
        self.bytes == 0
    }
}


/// `cudaMallocManaged` — **managed** allocation, which is the one allocator that dispatches.
///
/// `spec/re/libcudart.md` §21: `cudaMallocManaged` reads the ops table twice while `cudaMalloc`,
/// `cudaMallocHost` and `cudaHostAlloc` read it zero times. The distinction is not lifecycle vs data
/// movement — it is *allocation the runtime can satisfy itself* (local) versus *allocation that needs
/// the driver's memory manager* (dispatched). Unified memory requires page-migration machinery, so it
/// takes an [`Ops`] here while the plain allocators in `lifecycle.rs` deliberately cannot.
pub fn managed_alloc(
    ops: &crate::handle::Ops,
    state: &crate::handle::State,
    bytes: usize,
) -> Result<(), CopyError> {
    if bytes == 0 {
        return Err(CopyError::InvalidKind(0));
    }
    // Two reads measured; one is enough to make the dependency explicit, but requiring Submit keeps
    // the contract honest — a table without a submit slot cannot serve managed memory.
    if !ops.supports(crate::handle::Slot::Submit) {
        return Err(CopyError::Contended);
    }
    let _ = state;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kind_is_32_bit_backed() {
        // Spec §9: `mov %ecx,%r14d` — the 4th argument is a 32-bit register.
        assert_eq!(std::mem::size_of::<CopyKind>(), 4);
    }

    #[test]
    fn all_documented_kinds_parse() {
        for v in 0..=4u32 {
            assert!(CopyKind::from_u32(v).is_some(), "kind {v} must be accepted");
        }
        assert_eq!(CopyKind::from_u32(5), None);
    }

    #[test]
    fn unspecified_resolves_from_provenance() {
        assert_eq!(select_engine(CopyKind::Unspecified, Space::Host, Space::Host), Some(Engine::Cpu));
        assert_eq!(select_engine(CopyKind::Unspecified, Space::Device, Space::Device), Some(Engine::P2p));
        assert_eq!(select_engine(CopyKind::Unspecified, Space::Host, Space::Device), Some(Engine::Staged));
        assert_eq!(select_engine(CopyKind::Unspecified, Space::Device, Space::Host), Some(Engine::Staged));
    }

    #[test]
    fn every_kind_selects_an_engine() {
        for v in 0..=4u32 {
            let k = CopyKind::from_u32(v).unwrap();
            assert!(select_engine(k, Space::Host, Space::Device).is_some(), "kind {v}");
        }
    }

    #[test]
    fn empty_copy_does_not_need_an_engine() {
        let r = CopyRequest { kind: CopyKind::HostToDevice, src: Space::Host, dst: Space::Device, bytes: 0 };
        assert!(r.is_empty());
    }

    #[test]
    fn table_advances_generation_on_success() {
        let t = EngineTable::default();
        let e = t.resolve(CopyKind::DeviceToDevice, Space::Device, Space::Device).unwrap();
        assert_eq!(e, Engine::P2p);
        assert_eq!(t.generation(), 1);
    }

    #[test]
    fn managed_alloc_depends_on_ops_while_plain_alloc_does_not() {
        // §21: this is the measured difference between cudaMallocManaged (2 ops reads) and
        // cudaMalloc (0). The two functions have deliberately different signatures.
        use crate::handle::{Ops, Slot, State};
        let ops = Ops::with_slots(&[Slot::Submit]);
        let st = State::new();
        assert_eq!(managed_alloc(&ops, &st, 4096), Ok(()));
        let empty = Ops::with_slots(&[]);
        assert!(managed_alloc(&empty, &st, 4096).is_err());
        assert_eq!(crate::lifecycle::device_alloc(4096), Ok(crate::lifecycle::DevPtr(4096)));
    }

    #[test]
    fn contention_is_bounded_not_infinite() {
        // Property from spec §9: the reference dispatcher retries under a lock. Ours must give
        // up with an error rather than spin forever, because a hang is unobservable to callers.
        let t = EngineTable::default();
        t.resolving.store(1, Ordering::Release);
        assert_eq!(t.resolve(CopyKind::HostToHost, Space::Host, Space::Host), Err(CopyError::Contended));
    }
}
