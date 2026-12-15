//! occublas-core — clean-room semantics for `libcublas`, in Rust.
//!
//! Every module cites the `spec/re/libcublas*.md` section it implements and was written from that
//! document only. The C ABI stays in `libocblas`; decisions live here.
#![deny(unsafe_code)]

pub mod context;
pub mod dispatch;
pub mod lt;
pub mod sgemm;
pub mod stream;

/// The forwarder relationship measured in `spec/re/libcublas.md` §1 and §8:
/// `[plain] -> _v2`, `[_64] -> _v2`, `[Ex] -> _v2`.
///
/// The vendored `_v2` symbol **is** the implementation and every other spelling forwards to it. This
/// enum exists so the clean-room surface can record that without duplicating arithmetic per spelling.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Spelling {
    /// `cublasSgemm` and similar unversioned names.
    Plain,
    /// `cublasSgemm_v2` — the measured implementation.
    V2,
    /// `cublasSgemmBatched_64` — the `int64` dimension variant, a separate symbol (§3).
    V64,
    /// `cublasSgemmEx` — extended variants.
    Ex,
}

impl Spelling {
    /// Where this spelling gets its implementation.
    ///
    /// `V2` is the implementation; everything else resolves to it, per the measured graph.
    pub fn implementation(self) -> Spelling {
        match self {
            Spelling::V2 => Spelling::V2,
            _ => Spelling::V2,
        }
    }

    /// Dimensions are `int` in the base spelling and `int64` in the `_64` spelling (§3).
    pub fn uses_int64_dimensions(self) -> bool {
        matches!(self, Spelling::V64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_spelling_resolves_to_v2() {
        // §1: cublasSgemm calls cublasSgemm_v2. §8: the same for _64 and Ex forms.
        for s in [Spelling::Plain, Spelling::V2, Spelling::V64, Spelling::Ex] {
            assert_eq!(s.implementation(), Spelling::V2, "{s:?}");
        }
    }

    #[test]
    fn only_64_uses_int64_dimensions() {
        assert!(Spelling::V64.uses_int64_dimensions());
        assert!(!Spelling::Plain.uses_int64_dimensions());
        assert!(!Spelling::V2.uses_int64_dimensions());
        assert!(!Spelling::Ex.uses_int64_dimensions());
    }
}
