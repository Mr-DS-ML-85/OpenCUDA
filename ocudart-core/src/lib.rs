//! ocudart-core — clean-room runtime semantics for OpenCUDA, in Rust.
//!
//! Critical-path logic lives here (Rust) behind a thin C ABI in `libocudart` (C). The split is
//! deliberate: the ABI surface must be C because callers are C, and everything with decisions in
//! it is Rust because the input is untrusted and a panic names a line while a C bug corrupts
//! memory.
//!
//! Every module cites the `spec/re/*.md` section it implements and was written from that
//! document only.
#![deny(unsafe_code)]
// `capi` needs `#[no_mangle]`, which the compiler classifies as unsafe code. Everything it
// exports takes and returns integers only, so no pointer or lifetime crosses the boundary.

pub mod capi;
pub mod capture;
pub mod event;
pub mod gate;
pub mod launch;
pub mod lifecycle;
pub mod handle;
pub mod memcpy;
