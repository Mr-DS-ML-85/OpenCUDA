//! ocuda-core — clean-room semantics for `libcuda`, in Rust.
//!
//! Written from `spec/re/libcuda*.md` only. The driver's exported surface is 766 stubs; this crate
//! begins with the one protocol they all share (§11) rather than with any CUDA semantics.
#![deny(unsafe_code)]

pub mod abi;
pub mod capi;
pub mod context;
pub mod device;
pub mod entry;
pub mod memory;
pub mod module;
pub mod state;
