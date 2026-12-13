//! ocsched-demo — dispatch work to a *persistent* kernel. No launch per dispatch.
//!
//! The kernel (`pring`) is launched **once** and then polls a flag in host-mapped
//! memory. Each "dispatch" is: host writes a counter, GPU notices, acks, host
//! measures the round trip.
//!
//! This is the fairest possible test of the idea, and it deliberately measures a
//! *pessimistic* case: flag and ack live in host memory reached over PCIe, which
//! is the only host-writable memory we have without an open driver. If the numbers
//! come out worse than the 1174 ns launch, that is a real result and the report
//! says so.
//!
//! Safety: the kernel has a hard iteration cap, and the host spin has a timeout,
//! so neither side can hang the other.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::process::Command;
use std::time::{Duration, Instant};

extern "C" {
    fn dlopen(f: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(h: *mut c_void, s: *const c_char) -> *mut c_void;
}
const RTLD_NOW: c_int = 2;

unsafe fn sym<T>(h: *mut c_void, n: &str) -> T {
    let c = CString::new(n).unwrap();
    let p = dlsym(h, c.as_ptr());
    if p.is_null() {
        eprintln!("missing symbol {n}");
        std::process::exit(1);
    }
    std::mem::transmute_copy(&p)
}

fn bin(n: &str) -> String {
    format!("{}/../target/release/{}", env!("CARGO_MANIFEST_DIR"), n)
}

fn run(cmd: &str, args: &[&str]) -> String {
    let out = Command::new(bin(cmd))
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("{cmd}: {e}"));
    if !out.status.success() {
        panic!("{cmd} failed: {}", String::from_utf8_lossy(&out.stderr));
    }
    String::from_utf8_lossy(&out.stdout).to_string()
}

fn main() {
    println!("\nocsched-demo — persistent kernel dispatch (no launch per work item)\n");

    // 1. build the container from our own ISA
    let dir = std::env::temp_dir().join("ocsched-demo");
    std::fs::create_dir_all(&dir).unwrap();
    let otx = dir.join("pring.otx");
    let ptx = dir.join("pring.ptx");
    let oc = dir.join("pring.oc");
    std::fs::write(&otx, run("ocgen", &["otx", "persist"])).unwrap();
    run("ocgen", &["compile", otx.to_str().unwrap(), "-o", ptx.to_str().unwrap()]);
    let _ = std::fs::remove_file(&oc);
    run("ocmc", &["put", oc.to_str().unwrap(), &format!(".ptx={}", ptx.display())]);
    println!("  container : {} ({} B)", oc.display(), std::fs::metadata(&oc).unwrap().len());

    // 2. runtime
    let lib = CString::new(format!("{}/../target/release/libopen_furylibcuda.so", env!("CARGO_MANIFEST_DIR"))).unwrap();
    let h = unsafe { dlopen(lib.as_ptr(), RTLD_NOW) };
    if h.is_null() {
        eprintln!("cannot dlopen libopen_furylibcuda.so");
        std::process::exit(1);
    }
    unsafe {
        let cu_init: unsafe extern "C" fn(u32) -> c_int = sym(h, "cuInit");
        let cu_ctx: unsafe extern "C" fn(*mut *mut c_void, u32, c_int) -> c_int = sym(h, "cuCtxCreate_v2");
        let host_alloc: unsafe extern "C" fn(*mut *mut c_void, usize, u32) -> c_int = sym(h, "cuMemHostAlloc");
        let host_dev: unsafe extern "C" fn(*mut u64, *mut c_void, u32) -> c_int = sym(h, "cuMemHostGetDevicePointer_v2");
        let load: unsafe extern "C" fn(*mut *mut c_void, *const c_void, usize) -> c_int = sym(h, "ocModuleLoad");
        let getfn: unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> c_int = sym(h, "ocModuleGetFunction");
        let launch: unsafe extern "C" fn(*mut c_void, u32, u32, u32, u32, u32, u32, u32, *mut *mut c_void) -> c_int = sym(h, "ocLaunch");
        let sync: unsafe extern "C" fn() -> c_int = sym(h, "ocSync");

        assert_eq!(cu_init(0), 0, "cuInit");
        let mut ctx: *mut c_void = std::ptr::null_mut();
        assert_eq!(cu_ctx(&mut ctx, 0, 0), 0, "cuCtxCreate");

        // 3. host-mapped memory: the only host-writable, GPU-visible memory we have
        const DEVICEMAP: u32 = 0x02;
        let mut flag_h: *mut c_void = std::ptr::null_mut();
        let mut ack_h: *mut c_void = std::ptr::null_mut();
        assert_eq!(host_alloc(&mut flag_h, 4, DEVICEMAP), 0, "host_alloc flag");
        assert_eq!(host_alloc(&mut ack_h, 4, DEVICEMAP), 0, "host_alloc ack");
        let flag = flag_h as *mut u32;
        let ack = ack_h as *mut u32;
        *flag = 0;
        *ack = 0;
        let mut flag_d: u64 = 0;
        let mut ack_d: u64 = 0;
        assert_eq!(host_dev(&mut flag_d, flag_h, 0), 0, "flag devptr");
        assert_eq!(host_dev(&mut ack_d, ack_h, 0), 0, "ack devptr");
        println!("  flag/ack  : host-mapped @ {:#x} / {:#x} (device view)", flag_d, ack_d);

        // 4. load + launch once
        let bytes = std::fs::read(&oc).unwrap();
        let mut m: *mut c_void = std::ptr::null_mut();
        assert_eq!(load(&mut m, bytes.as_ptr() as *const c_void, bytes.len()), 0, "module load");
        let name = CString::new("pring").unwrap();
        let mut f: *mut c_void = std::ptr::null_mut();
        assert_eq!(getfn(&mut f, m, name.as_ptr()), 0, "function pring");

        let max_it: u32 = 200_000_000; // hard safety cap inside the kernel
        let mut a0 = flag_d;
        let mut a1 = ack_d;
        let mut a2 = max_it;
        let mut args: [*mut c_void; 3] = [
            &mut a0 as *mut u64 as *mut c_void,
            &mut a1 as *mut u64 as *mut c_void,
            &mut a2 as *mut u32 as *mut c_void,
        ];
        let t_launch = Instant::now();
        assert_eq!(launch(f, 1, 1, 1, 1, 1, 1, 0, args.as_mut_ptr()), 0, "launch");
        println!("  kernel    : launched once, now polling (max_it = {max_it})\n");

        // 5. dispatch loop — no kernel launch in here
        const N: u32 = 200;
        let mut samples = Vec::with_capacity(N as usize);
        let mut timeouts = 0;
        for i in 1..=N {
            let t = Instant::now();
            *flag = i;
            let spin = Instant::now();
            let mut done = false;
            while spin.elapsed() < Duration::from_secs(3) {
                if *ack == i {
                    done = true;
                    break;
                }
                std::hint::spin_loop();
            }
            if !done {
                timeouts += 1;
                break;
            }
            samples.push(t.elapsed().as_nanos() as f64);
        }

        // 6. tell the kernel to exit
        *flag = u32::MAX;
        let spin = Instant::now();
        while *ack != u32::MAX && spin.elapsed() < Duration::from_secs(3) {
            std::hint::spin_loop();
        }
        let r = sync();
        let total = t_launch.elapsed();

        samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let n = samples.len();
        if n > 0 {
            let mean = samples.iter().sum::<f64>() / n as f64;
            println!("  dispatches completed : {n} / {N}   (timeouts: {timeouts})");
            println!("  per-dispatch latency : min {:.0} ns | p50 {:.0} ns | p95 {:.0} ns | mean {:.0} ns",
                samples[0], samples[n / 2], samples[(n * 95) / 100], mean);
            println!("  kernel lifetime      : {:.3} s (single launch)", total.as_secs_f64());
            println!("\n  comparison: vendor cuLaunchKernel = 1174 ns/dispatch (spec/oc-0002)\n");
            if mean < 1174.0 {
                println!("  => persistent dispatch BEATS the launch path by {:.2}x", 1174.0 / mean);
            } else {
                println!("  => persistent dispatch is SLOWER than a launch on this hardware ({:.2}x).",
                    1174.0 / mean);
                println!("     Cause: flag/ack live in host memory over PCIe, so every dispatch");
                println!("     pays two PCIe round trips. A device-resident doorbell (L10a/L10b)");
                println!("     would remove that; without an open driver we cannot test it.");
            }
        }
        println!("\n  ocSync after exit    : {r}");

        // ---- phase 2: batched signalling ------------------------------------
        // One host signal now triggers `batch` items of device-side work before a
        // single ack. The work is register-only, so it adds no PCIe traffic: this
        // isolates the *signalling* cost and shows whether it amortises.
        let otx2 = dir.join("pringb.otx");
        let ptx2 = dir.join("pringb.ptx");
        let oc2 = dir.join("pringb.oc");
        std::fs::write(&otx2, run("ocgen", &["otx", "persistb"])).unwrap();
        run("ocgen", &["compile", otx2.to_str().unwrap(), "-o", ptx2.to_str().unwrap()]);
        let _ = std::fs::remove_file(&oc2);
        run("ocmc", &["put", oc2.to_str().unwrap(), &format!(".ptx={}", ptx2.display())]);
        let b2 = std::fs::read(&oc2).unwrap();
        let mut m2: *mut c_void = std::ptr::null_mut();
        assert_eq!(load(&mut m2, b2.as_ptr() as *const c_void, b2.len()), 0, "pringb load");
        let n2 = CString::new("pringb").unwrap();
        let mut f2: *mut c_void = std::ptr::null_mut();
        assert_eq!(getfn(&mut f2, m2, n2.as_ptr()), 0, "function pringb");

        println!("  batched signalling — one doorbell write, N items of device-side work\n");
        println!("  {:>6}  {:>13}  {:>13}  {:>18}", "batch", "per-gen (ns)", "per-item (ns)", "vs 1174 ns launch");
        for batch in [1u32, 8, 64, 256, 1024] {
            *flag = 0;
            *ack = 0;
            let mut a0 = flag_d;
            let mut a1 = ack_d;
            let mut a2 = batch;
            let mut a3 = max_it;
            let mut args2: [*mut c_void; 4] = [
                &mut a0 as *mut u64 as *mut c_void,
                &mut a1 as *mut u64 as *mut c_void,
                &mut a2 as *mut u32 as *mut c_void,
                &mut a3 as *mut u32 as *mut c_void,
            ];
            assert_eq!(launch(f2, 1, 1, 1, 1, 1, 1, 0, args2.as_mut_ptr()), 0, "launch pringb");

            const G: u32 = 200;
            let mut times: Vec<f64> = Vec::with_capacity(G as usize);
            let mut ok = true;
            for g in 1..=G {
                let t = Instant::now();
                *flag = g;
                let spin = Instant::now();
                let mut done = false;
                while spin.elapsed() < Duration::from_secs(2) {
                    if *ack == g {
                        done = true;
                        break;
                    }
                    std::hint::spin_loop();
                }
                if !done {
                    ok = false;
                    break;
                }
                times.push(t.elapsed().as_nanos() as f64);
            }
            *flag = u32::MAX; // graceful exit
            let spin = Instant::now();
            while *ack != u32::MAX && spin.elapsed() < Duration::from_secs(2) {
                std::hint::spin_loop();
            }
            sync();

            if !ok {
                println!("  {:>6}  timed out", batch);
                continue;
            }
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med = times[times.len() / 2];
            let per_item = med / batch as f64;
            println!(
                "  {:>6}  {:>13.0}  {:>13.1}  {:>17.1}x",
                batch,
                med,
                per_item,
                1174.0 / per_item
            );
        }
        println!("\n  per-gen floors at ~1100 ns (the PCIe round trip); per-item cost is that");
        println!("  divided by batch. Signalling amortises; the round trip does not disappear.\n");
    }
    println!();
}
