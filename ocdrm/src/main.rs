//! ocdrm-probe — talk to the kernel graphics driver directly, no vendor library.
//!
//! This is the first step of L10: before we can submit work through DRM, we have
//! to prove we can open the render node and speak the UAPI. Everything here is
//! Linux DRM ioctls — a public kernel interface, not reverse-engineered vendor
//! behaviour. Zero crates: raw `open`/`ioctl` via libc.
//!
//! What it answers:
//!   * which driver actually serves each render node (`nouveau`? `nvidia-drm`? `amdgpu`?)
//!   * whether PRIME / syncobj / dumb-buffer caps are present
//!   * whether the nouveau-specific param ioctl is even accepted
//!
//! Those three facts decide whether an open backend is possible on this machine
//! at all, or whether the vendor driver is the only route.

use std::ffi::{c_char, c_int, c_ulong, c_void, CStr};
use std::ptr;

extern "C" {
    fn open(path: *const c_char, flags: c_int, ...) -> c_int;
    fn close(fd: c_int) -> c_int;
    fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
    fn strerror(errnum: c_int) -> *mut c_char;
}

const O_RDWR: c_int = 2;

// --- ioctl encoding (Linux _IOC) -------------------------------------------
const IOC_NRBITS: u32 = 8;
const IOC_TYPEBITS: u32 = 8;
const IOC_SIZEBITS: u32 = 14;
const IOC_NRSHIFT: u32 = 0;
const IOC_TYPESHIFT: u32 = IOC_NRSHIFT + IOC_NRBITS;
const IOC_SIZESHIFT: u32 = IOC_TYPESHIFT + IOC_TYPEBITS;
const IOC_DIRSHIFT: u32 = IOC_SIZESHIFT + IOC_SIZEBITS;
const IOC_READ: u32 = 2;
const IOC_WRITE: u32 = 1;

const fn ioc(dir: u32, ty: u32, nr: u32, size: u32) -> c_ulong {
    (((dir << IOC_DIRSHIFT)
        | (ty << IOC_TYPESHIFT)
        | (nr << IOC_NRSHIFT)
        | (size << IOC_SIZESHIFT)) as u64) as c_ulong
}
const fn iowr(ty: u32, nr: u32, size: u32) -> c_ulong {
    ioc(IOC_READ | IOC_WRITE, ty, nr, size)
}

const DRM_IOCTL_BASE: u32 = 'd' as u32; // 0x64
const DRM_COMMAND_BASE: u32 = 0x40;

#[repr(C)]
struct DrmVersion {
    version_major: c_int,
    version_minor: c_int,
    version_patchlevel: c_int,
    name_len: usize,
    name: *mut c_char,
    date_len: usize,
    date: *mut c_char,
    desc_len: usize,
    desc: *mut c_char,
}

#[repr(C)]
struct DrmGetCap {
    capability: u64,
    value: u64,
}

#[repr(C)]
struct NouveauGetParam {
    param: u64,
    value: u64,
}

const DRM_CAP_DUMB_BUFFER: u64 = 0x1;
const DRM_CAP_PRIME: u64 = 0x2;
const DRM_CAP_TIMESTAMP_MONOTONIC: u64 = 0x6;
const DRM_CAP_SYNCOBJ: u64 = 0x9;

fn err() -> String {
    let e = std::io::Error::last_os_error();
    let n = e.raw_os_error().unwrap_or(0);
    unsafe {
        let p = strerror(n);
        if p.is_null() {
            format!("errno {n}")
        } else {
            CStr::from_ptr(p).to_string_lossy().to_string()
        }
    }
}

fn drm_version(fd: c_int) -> Option<(String, String)> {
    let mut name = [0i8; 128];
    let mut desc = [0i8; 256];
    let mut v = DrmVersion {
        version_major: 0,
        version_minor: 0,
        version_patchlevel: 0,
        name_len: name.len(),
        name: name.as_mut_ptr(),
        date_len: 0,
        date: ptr::null_mut(),
        desc_len: desc.len(),
        desc: desc.as_mut_ptr(),
    };
    let req = iowr(DRM_IOCTL_BASE, 0x00, std::mem::size_of::<DrmVersion>() as u32);
    let r = unsafe { ioctl(fd, req, &mut v as *mut _ as *mut c_void) };
    if r != 0 {
        return None;
    }
    let n = unsafe { CStr::from_ptr(name.as_ptr()) }.to_string_lossy().to_string();
    let d = unsafe { CStr::from_ptr(desc.as_ptr()) }.to_string_lossy().to_string();
    Some((n, format!("{} {}.{}.{}", d, v.version_major, v.version_minor, v.version_patchlevel)))
}

fn get_cap(fd: c_int, cap: u64) -> Option<u64> {
    let mut c = DrmGetCap { capability: cap, value: 0 };
    let req = iowr(DRM_IOCTL_BASE, 0x0c, std::mem::size_of::<DrmGetCap>() as u32);
    let r = unsafe { ioctl(fd, req, &mut c as *mut _ as *mut c_void) };
    if r != 0 {
        None
    } else {
        Some(c.value)
    }
}

fn nouveau_getparam(fd: c_int, param: u64) -> Result<u64, String> {
    let mut p = NouveauGetParam { param, value: 0 };
    let req = iowr(
        DRM_IOCTL_BASE,
        DRM_COMMAND_BASE + 0x00,
        std::mem::size_of::<NouveauGetParam>() as u32,
    );
    let r = unsafe { ioctl(fd, req, &mut p as *mut _ as *mut c_void) };
    if r != 0 {
        Err(err())
    } else {
        Ok(p.value)
    }
}

fn probe(path: &str) {
    println!("── {path}");
    let cpath = std::ffi::CString::new(path).unwrap();
    let fd = unsafe { open(cpath.as_ptr(), O_RDWR) };
    if fd < 0 {
        println!("   open failed: {}", err());
        return;
    }
    match drm_version(fd) {
        Some((name, desc)) => {
            println!("   driver : {name}");
            println!("   info   : {desc}");
        }
        None => println!("   DRM_IOCTL_VERSION failed: {}", err()),
    }
    for (label, cap) in [
        ("dumb buffer", DRM_CAP_DUMB_BUFFER),
        ("prime", DRM_CAP_PRIME),
        ("monotonic ts", DRM_CAP_TIMESTAMP_MONOTONIC),
        ("syncobj", DRM_CAP_SYNCOBJ),
    ] {
        match get_cap(fd, cap) {
            Some(v) => println!("   cap {label:<13}: {v}"),
            None => println!("   cap {label:<13}: unavailable"),
        }
    }
    // nouveau-specific: 1 = NV_DEVICE_INFO availability param
    match nouveau_getparam(fd, 1) {
        Ok(v) => println!("   nouveau getparam : accepted (value {v})"),
        Err(e) => println!("   nouveau getparam : rejected ({e})"),
    }
    unsafe { close(fd) };
    println!();
}

fn main() {
    println!("\nocdrm-probe — direct DRM UAPI (no vendor library, no crates)\n");
    let mut found = false;
    for i in 128..132 {
        let p = format!("/dev/dri/renderD{i}");
        if std::path::Path::new(&p).exists() {
            probe(&p);
            found = true;
        }
    }
    if !found {
        println!("no render nodes found");
    }
    println!("Reminder: a node served by `nvidia-drm` is NOT an open submission path.");
    println!("An open backend needs a node served by `nouveau` (Kepler/Maxwell) or the");
    println!("open nvidia kernel modules exposing a user channel (Turing+).\n");
}
