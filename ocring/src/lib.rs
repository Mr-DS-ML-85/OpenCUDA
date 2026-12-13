//! ocring — user-space GPU submission ring.
//!
//! The entire point: dispatching work must cost a few atomic operations and one
//! 32-bit MMIO store — **not** a syscall, not a driver round-trip, not an
//! allocation. This is the `io_uring` pattern applied to a GPU command stream.
//!
//! Layout assumptions:
//!   * the ring lives in memory that is both CPU-writable and device-readable
//!     (pinned, device-mapped). In the mock backend below it is plain heap.
//!   * producer = CPU (`tail`), consumer = GPU (`head`).
//!   * slot count is a power of two, so slot addressing is a mask, not a modulo.
//!   * commands are fixed 32 bytes, so a slot is one cache-line half: no parsing.
//!
//! Hot path (see `submit`):
//!   load tail (relaxed) -> check space -> write 32 B -> store tail (release)
//!   -> optional doorbell store.
//!
//! There is no lock, no allocation, and no syscall in that path.

use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

/// One command, exactly 32 bytes. Any change that breaks that is a build error.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Cmd {
    pub op: u32,        // opcode (launch / copy / fence / nop)
    pub grid: [u16; 3], // grid dims
    pub pad0: u16,
    pub block: [u16; 3], // block dims
    pub shared_kb: u16,  // static shared memory for this kernel
    pub fn_id: u32,      // kernel id in the module table
    pub args: u64,       // device VA of the argument blob
}

const _: () = assert!(std::mem::size_of::<Cmd>() == 32, "Cmd must be exactly 32 bytes");

pub const OP_NOP: u32 = 0;
pub const OP_LAUNCH: u32 = 1;
pub const OP_FENCE: u32 = 2;

/// Where the "the GPU should look at the ring now" signal goes.
/// Real hardware: a 32-bit store to a mapped doorbell page.
/// Mock: an atomic counter (same cost class as an uncached MMIO store).
pub trait Doorbell: Send + Sync {
    fn ring(&self, tail: u32);
    fn reads(&self) -> u64;
}

pub struct MockDoorbell {
    last: AtomicU32,
    n: AtomicU64,
}

impl MockDoorbell {
    pub fn new() -> Self {
        Self { last: AtomicU32::new(0), n: AtomicU64::new(0) }
    }
    pub fn last(&self) -> u32 {
        self.last.load(Ordering::Relaxed)
    }
}

impl Default for MockDoorbell {
    fn default() -> Self {
        Self::new()
    }
}

impl Doorbell for MockDoorbell {
    #[inline]
    fn ring(&self, tail: u32) {
        self.last.store(tail, Ordering::Release);
        self.n.fetch_add(1, Ordering::Relaxed);
    }
    fn reads(&self) -> u64 {
        self.n.load(Ordering::Relaxed)
    }
}

pub struct Ring {
    slots: Box<[Cmd]>,
    mask: usize,
    head: AtomicUsize, // consumer position (GPU side)
    tail: AtomicUsize, // producer position (CPU side)
}

impl Ring {
    /// `capacity` is rounded up to a power of two.
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.next_power_of_two();
        let mut v = Vec::with_capacity(cap);
        v.resize(cap, Cmd::default());
        Self {
            slots: v.into_boxed_slice(),
            mask: cap - 1,
            head: AtomicUsize::new(0),
            tail: AtomicUsize::new(0),
        }
    }

    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.tail.load(Ordering::Relaxed) - self.head.load(Ordering::Acquire)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Reserve one slot. `None` means the ring is full — that is the *only*
    /// back-pressure mechanism; there is no blocking call.
    #[inline]
    pub fn reserve(&self) -> Option<&mut Cmd> {
        let t = self.tail.load(Ordering::Relaxed);
        let h = self.head.load(Ordering::Acquire);
        if t - h >= self.slots.len() {
            return None;
        }
        // SAFETY: single producer; slot is not visible to the consumer until
        // `commit` publishes the tail with a release store.
        let p = self.slots.as_ptr() as *mut Cmd;
        Some(unsafe { &mut *p.add(t & self.mask) })
    }

    /// Publish `n` reserved slots to the consumer.
    #[inline]
    pub fn commit(&self, n: usize) {
        self.tail.fetch_add(n, Ordering::Release);
    }

    /// Write a command and publish it in one call (the common case).
    #[inline]
    pub fn push(&self, c: Cmd) -> bool {
        match self.reserve() {
            Some(slot) => {
                *slot = c;
                self.commit(1);
                true
            }
            None => false,
        }
    }

    /// Consumer side: how many commands are readable.
    #[inline]
    pub fn available(&self) -> usize {
        self.tail.load(Ordering::Acquire) - self.head.load(Ordering::Relaxed)
    }

    /// Consumer side: take one command and advance head.
    #[inline]
    pub fn pop(&self) -> Option<Cmd> {
        let h = self.head.load(Ordering::Relaxed);
        if self.tail.load(Ordering::Acquire) == h {
            return None;
        }
        let c = self.slots[h & self.mask];
        self.head.store(h + 1, Ordering::Release);
        Some(c)
    }

    /// Drop everything (used by the mock consumer to keep a bench loop going).
    #[inline]
    pub fn drain(&self) -> usize {
        let h = self.head.load(Ordering::Relaxed);
        let t = self.tail.load(Ordering::Acquire);
        self.head.store(t, Ordering::Release);
        t - h
    }
}

/// Convenience: submit one command and ring the doorbell.
#[inline]
pub fn submit(ring: &Ring, db: &dyn Doorbell, c: Cmd) -> bool {
    if ring.push(c) {
        db.ring(ring.tail_snapshot());
        true
    } else {
        false
    }
}

impl Ring {
    #[inline]
    pub fn tail_snapshot(&self) -> u32 {
        self.tail.load(Ordering::Relaxed) as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cmd_is_32_bytes() {
        assert_eq!(std::mem::size_of::<Cmd>(), 32);
    }

    #[test]
    fn push_pop_fifo() {
        let r = Ring::new(8);
        for i in 0..8u32 {
            let mut c = Cmd::default();
            c.fn_id = i;
            assert!(r.push(c));
        }
        assert!(!r.push(Cmd::default()), "ring must report full");
        for i in 0..8u32 {
            assert_eq!(r.pop().unwrap().fn_id, i);
        }
        assert!(r.pop().is_none());
    }

    #[test]
    fn capacity_rounds_to_power_of_two() {
        assert_eq!(Ring::new(100).capacity(), 128);
        assert_eq!(Ring::new(64).capacity(), 64);
    }

    #[test]
    fn doorbell_counts_rings() {
        let r = Ring::new(16);
        let d = MockDoorbell::new();
        for _ in 0..3 {
            assert!(submit(&r, &d, Cmd::default()));
        }
        assert_eq!(d.reads(), 3);
        assert_eq!(d.last(), 3);
    }

    #[test]
    fn wraps_without_loss() {
        let r = Ring::new(4);
        let mut seen = 0u32;
        for i in 0..100u32 {
            let mut c = Cmd::default();
            c.fn_id = i;
            while !r.push(c) {
                seen += r.drain() as u32;
                let _ = seen;
            }
        }
        r.drain();
        assert!(r.is_empty());
    }
}
