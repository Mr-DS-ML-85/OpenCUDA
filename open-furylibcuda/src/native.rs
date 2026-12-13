//! Native backend — talks to the GPU through the kernel graphics driver, with **no NVIDIA
//! user-space library**. This is the backend that makes OpenCUDA dependency-free.
//!
//! Status: **probe only.** Submission is not implemented, and this module says so instead of
//! falling back to `libcuda.so`. A silent fallback is how a project ends up measuring the
//! vendor's driver while claiming to replace it.

use std::ffi::CString;

extern "C" {
    fn open(path: *const i8, flags: i32, ...) -> i32;
    fn close(fd: i32) -> i32;
}

const O_RDWR: i32 = 2;

/// A DRM render node, if one is present.
#[derive(Debug, Clone)]
pub struct RenderNode {
    pub path: String,
    pub fd: i32,
}

/// Which render nodes exist on this machine.
///
/// `/dev/dri/renderD*` are the nodes that can submit work; `card*` are display/mode-setting.
/// A machine can have both, and on Linux the proprietary NVIDIA driver exposes `card*` but
/// frequently no `renderD*` at all — which is exactly the situation recorded in
/// `spec/l10-open-driver-findings.md`.
pub fn render_nodes() -> Vec<String> {
    let mut out = Vec::new();
    for minor in 128..136 {
        let path = format!("/dev/dri/renderD{minor}");
        let c = match CString::new(path.clone()) { Ok(c) => c, Err(_) => continue };
        let fd = unsafe { open(c.as_ptr(), O_RDWR) };
        if fd >= 0 { unsafe { close(fd) }; out.push(path); }
    }
    out
}

pub struct NativeDrm;

impl NativeDrm {
    /// Check whether a native submission path is possible on this machine.
    ///
    /// Returns `Ok(())` only if a render node exists *and* submission is implemented. Today
    /// submission is not implemented, so this returns `Err` with the reason — never a silent
    /// success and never a vendor fallback.
    pub fn probe() -> Result<(), String> {
        let nodes = render_nodes();
        if nodes.is_empty() {
            return Err(
                "no /dev/dri/renderD* node found; the proprietary NVIDIA driver does not expose \
                 one, so the native path needs nouveau (see spec/l10-open-driver-findings.md)"
                    .to_string(),
            );
        }
        Err(format!(
            "render node present at {} but native submission is not implemented yet \
             (spec/oc-0024): needs DRM buffer objects, a submission ring and cubin load \
             through the kernel driver",
            nodes.join(", ")
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_never_reports_success_without_implementation() {
        // Guards the property that matters: this backend must not claim to work before it
        // does, because a false success here makes every later benchmark a lie.
        assert!(NativeDrm::probe().is_err());
    }

    #[test]
    fn render_node_scan_terminates() {
        let n = render_nodes();
        assert!(n.len() <= 8);
    }
}
