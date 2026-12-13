//! ocring-bench — what does a submission actually cost on the CPU?
//!
//! Three scenarios:
//!   1. push only            (reserve + 32 B write + release store)
//!   2. submit               (1 + doorbell store, one per command)
//!   3. batched submit       (1 doorbell per 64 commands)
//!
//! The vendor path measured on the same box: **1174 ns per dispatch**
//! (see spec/architecture-zero-overhead.md §8). This bench tells us the floor.

use ocring::{Cmd, Doorbell, MockDoorbell, Ring, OP_LAUNCH};
use std::time::Instant;

fn cmd(id: u32) -> Cmd {
    Cmd {
        op: OP_LAUNCH,
        grid: [1, 1, 1],
        pad0: 0,
        block: [256, 1, 1],
        shared_kb: 0,
        fn_id: id,
        args: 0,
    }
}

fn bench<F: FnMut()>(name: &str, iters: u64, mut f: F) -> f64 {
    let t = Instant::now();
    f();
    let ns = t.elapsed().as_nanos() as f64 / iters as f64;
    println!("  {:<26} {:>8.1} ns/op", name, ns);
    ns
}

fn main() {
    const N: u64 = 3_000_000;
    let ring = Ring::new(1024);

    // warm the code paths and the allocator's pages
    for i in 0..100_000u64 {
        if !ring.push(cmd(i as u32)) {
            ring.drain();
        }
    }
    ring.drain();

    println!("\nocring — CPU submission floor");
    println!("  ring capacity            : {} commands (32 B each)", ring.capacity());
    println!("  device                   : mock doorbell (atomic store)\n");

    // 1. push only — no doorbell
    let mut i = 0u64;
    let a = bench("push (no doorbell)", N, || {
        for _ in 0..N {
            if !ring.push(cmd(i as u32)) {
                ring.drain();
            }
            i += 1;
        }
    });

    // 2. one doorbell per command
    ring.drain();
    let db = MockDoorbell::new();
    let mut j = 0u64;
    let b = bench("submit (doorbell 1:1)", N, || {
        for _ in 0..N {
            if !ring.push(cmd(j as u32)) {
                ring.drain();
            }
            db.ring(ring.tail_snapshot());
            j += 1;
        }
    });

    // 3. batched doorbell 1:64
    ring.drain();
    let db2 = MockDoorbell::new();
    let mut k = 0u64;
    let c = bench("submit (doorbell 1:64)", N, || {
        for n in 0..N {
            if !ring.push(cmd(k as u32)) {
                ring.drain();
            }
            if n % 64 == 63 {
                db2.ring(ring.tail_snapshot());
            }
            k += 1;
        }
    });

    // 4. consumer side
    for m in 0..ring.capacity() as u32 {
        ring.push(cmd(m));
    }
    let avail = ring.available() as u64;
    let d = bench("consumer pop", avail, || {
        while ring.pop().is_some() {}
    });

    let vendor = 1174.0;
    println!("\nvs vendor cuLaunchKernel   : {:.0} ns/dispatch", vendor);
    println!("  push only                : {:.1}x cheaper", vendor / a);
    println!("  submit 1:1               : {:.1}x cheaper", vendor / b);
    println!("  submit 1:64              : {:.1}x cheaper", vendor / c);
    println!("  full loop (submit+pop)   : {:.1} ns\n", b + d);
}
