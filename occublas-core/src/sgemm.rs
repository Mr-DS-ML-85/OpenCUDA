//! SGEMM semantics — from `spec/re/libcublas.md` §1, §2 and §8 only.
//!
//! Measured facts this module encodes:
//!
//! * `cublasSgemm` **forwards** to `cublasSgemm_v2` (§1) — one implementation, not two.
//! * `cublasSgemm_v2` reads the global state, compares `+0x4` against `1` (§2), then dispatches.
//! * Dimensions are `int` in the base spelling and `int64` in `_64` (§3).

use crate::context::{Context, ContextError, PointerMode};
use crate::Spelling;

/// Row/column-major op selector, the `cublasOperation_t` values.
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Op {
    N = 0,
    T = 1,
    C = 2,
}

impl Op {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::N),
            1 => Some(Self::T),
            2 => Some(Self::C),
            _ => None,
        }
    }

    /// Whether this op transposes the operand's dimensions.
    pub fn transposes(self) -> bool {
        matches!(self, Self::T | Self::C)
    }
}

/// A scalar argument. §12's leading hypothesis is that the `+0x4` mode decides which variant is legal.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum Scalar {
    /// `CUBLAS_POINTER_MODE_HOST` — the value itself.
    Host(f32),
    /// `CUBLAS_POINTER_MODE_DEVICE` — an address the device reads.
    Device(usize),
}

#[derive(Copy, Clone, Debug)]
pub struct SgemmArgs {
    pub transa: Op,
    pub transb: Op,
    pub m: u64,
    pub n: u64,
    pub k: u64,
    pub alpha: Scalar,
    pub a: usize,
    pub lda: u64,
    pub b: usize,
    pub ldb: u64,
    pub beta: Scalar,
    pub c: usize,
    pub ldc: u64,
    pub spelling: Spelling,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GemmError {
    /// §12: the guards must be set before the state pointer is read.
    Context(ContextError),
    /// A dimension of zero. cublas treats `m==0 || n==0` as a successful no-op, **not** an error;
    /// that is modelled by [`Outcome::NoOp`] instead, so this variant is for negative-width inputs
    /// which cannot occur with unsigned storage and is therefore unreachable in safe code.
    InvalidDimensions,
    /// `lda`/`ldb`/`ldc` smaller than the operand's leading dimension requires.
    LeadingDimension { which: char, have: u64, need: u64 },
    /// The scalar variant does not match the context's pointer mode.
    ModeMismatch { mode: PointerMode },
}

/// What a call should do.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// `m == 0 || n == 0` (or `k == 0` with `beta == 1`): success, no arithmetic.
    NoOp,
    /// A real GEMM of the given shape.
    Gemm { rows: u64, cols: u64, depth: u64 },
}

/// Validate a call the way the measured entry points do, in their order:
/// context guards first (§12), then the geometry, then the scalar/mode agreement.
pub fn validate(ctx: &Context, a: &SgemmArgs) -> Result<Outcome, GemmError> {
    ctx.ready().map_err(GemmError::Context)?;

    if a.m == 0 || a.n == 0 {
        // cublas documents these as immediate success. §2 shows the geometry feeding a dispatch, so
        // short-circuiting before any dispatch is the faithful behaviour.
        return Ok(Outcome::NoOp);
    }

    // Leading dimension: the stored matrix needs at least the extent along its un-transposed axis.
    let need_a = if a.transa.transposes() { a.m } else { a.k }.max(1);
    let need_b = if a.transb.transposes() { a.k } else { a.n }.max(1);
    let need_c = a.m.max(1);
    if a.lda < need_a {
        return Err(GemmError::LeadingDimension { which: 'A', have: a.lda, need: need_a });
    }
    if a.ldb < need_b {
        return Err(GemmError::LeadingDimension { which: 'B', have: a.ldb, need: need_b });
    }
    if a.ldc < need_c {
        return Err(GemmError::LeadingDimension { which: 'C', have: a.ldc, need: need_c });
    }

    // The measured `cmp $0x1` gate (§2). We cannot yet prove it is pointer mode (§12), so the check is
    // expressed against the *measured value* and the error names the mode rather than asserting a rule.
    let mode = PointerMode::from_u32(ctx.raw_mode()).unwrap_or(PointerMode::Host);
    let scalar_is_device = matches!(a.alpha, Scalar::Device(_)) || matches!(a.beta, Scalar::Device(_));
    if ctx.mode_is_device() != scalar_is_device {
        return Err(GemmError::ModeMismatch { mode });
    }

    Ok(Outcome::Gemm { rows: a.m, cols: a.n, depth: a.k })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base() -> SgemmArgs {
        SgemmArgs {
            transa: Op::N, transb: Op::N,
            m: 64, n: 32, k: 16,
            alpha: Scalar::Host(1.0), a: 0x1000, lda: 16,
            b: 0x2000, ldb: 32,
            beta: Scalar::Host(0.0), c: 0x3000, ldc: 64,
            spelling: Spelling::Plain,
        }
    }

    #[test]
    fn context_must_be_ready_first() {
        let c = Context::new();
        assert!(matches!(validate(&c, &base()), Err(GemmError::Context(_))));
    }

    #[test]
    fn zero_dimension_is_success_not_error() {
        let c = Context::new();
        c.initialise();
        let mut a = base();
        a.m = 0;
        assert_eq!(validate(&c, &a), Ok(Outcome::NoOp));
        a = base();
        a.n = 0;
        assert_eq!(validate(&c, &a), Ok(Outcome::NoOp));
    }

    #[test]
    fn leading_dimension_is_checked_against_the_transposed_extent() {
        let c = Context::new();
        c.initialise();
        let mut a = base();
        a.transa = Op::T;          // A is k x m when transposed, so lda must be >= m
        a.lda = 8;                 // but base's lda is 16 and m is 64
        assert!(matches!(validate(&c, &a), Err(GemmError::LeadingDimension { which: 'A', .. })));
    }

    #[test]
    fn leading_dimension_ok_for_the_untransposed_case() {
        let c = Context::new();
        c.initialise();
        assert_eq!(validate(&c, &base()), Ok(Outcome::Gemm { rows: 64, cols: 32, depth: 16 }));
    }

    #[test]
    fn scalar_variant_must_agree_with_the_measured_mode() {
        // A device-mode context with host scalars is refused, and the error names the mode so the
        // caller can see which side disagreed. The rule itself is a hypothesis (§12) and the test
        // is written against the measured value, not against a documented guarantee.
        let c = Context::new();
        c.initialise();
        c.set_mode(PointerMode::Device);
        assert!(matches!(validate(&c, &base()), Err(GemmError::ModeMismatch { .. })));
        let mut a = base();
        a.alpha = Scalar::Device(0x9000);
        a.beta = Scalar::Device(0x9008);
        assert_eq!(validate(&c, &a), Ok(Outcome::Gemm { rows: 64, cols: 32, depth: 16 }));
    }

    #[test]
    fn op_table_is_the_documented_triple() {
        assert_eq!(Op::from_u32(0), Some(Op::N));
        assert_eq!(Op::from_u32(1), Some(Op::T));
        assert_eq!(Op::from_u32(2), Some(Op::C));
        assert_eq!(Op::from_u32(3), None);
        assert!(Op::T.transposes() && Op::C.transposes() && !Op::N.transposes());
    }
}
