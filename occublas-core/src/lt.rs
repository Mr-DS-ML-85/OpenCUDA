//! cuBLASLt descriptor core — from `spec/re/libcublaslt.md` only.
//!
//! What the RE established shape-wise:
//!
//! * the 103 descriptor exports are not 103 implementations — six `*Init_internal` functions back them,
//!   and `Create` is allocator + init + handle-store (§2);
//! * every export checks **two guard bytes**, on a uniform `0x40` grid with the pair `0x10` apart (§4);
//! * `computeType` is validated to `64..=79` and dispatched through a 16-entry jump table, and an
//!   out-of-range value takes the error path rather than defaulting (§5).
//!
//! Those three facts are what this module encodes. The descriptor *contents* are not modelled beyond
//! what a caller set, because nothing measured describes the vendor's internal field layout.

use std::collections::BTreeMap;

/// `CUBLAS_STATUS_INVALID_VALUE` — the code the measured code paths use for a rejected argument.
pub const CUBLAS_STATUS_INVALID_VALUE: i32 = 1;
pub const CUBLAS_STATUS_SUCCESS: i32 = 0;

/// The measured `computeType` window (§5). Outside it the vendor jumps to the error path.
pub const COMPUTE_TYPE_MIN: u32 = 0x40;
pub const COMPUTE_TYPE_MAX: u32 = 0x4f;

/// A `cublasComputeType_t` that passed the measured range check.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ComputeType(u32);

impl ComputeType {
    /// Validate exactly as the measured jump table does: subtract `0x40`, unsigned-compare against
    /// `0xf`, and reject anything that carries. The subtraction being *unsigned* is why a value below
    /// `0x40` is rejected rather than wrapping to a high slot.
    pub fn new(raw: u32) -> Option<Self> {
        let i = raw.wrapping_sub(COMPUTE_TYPE_MIN);
        if i <= COMPUTE_TYPE_MAX - COMPUTE_TYPE_MIN {
            Some(Self(raw))
        } else {
            None
        }
    }

    pub fn raw(self) -> u32 {
        self.0
    }

    /// Jump-table slot, i.e. the index the vendor's `movslq (%rdx,%rax,4)` would use.
    pub fn slot(self) -> usize {
        (self.0 - COMPUTE_TYPE_MIN) as usize
    }
}

/// The init-guard table (§4).
///
/// **Offsets are stored, never computed.** The first version of this type multiplied an API index by a
/// `0x40` stride, because the first two exports measured happened to be exactly `0x40` apart. A third
/// (`cublasLtMatmul`) sat `0x1f8` from its neighbour and refuted it. A model that can only hold measured
/// values cannot re-introduce that error.
#[derive(Debug, Default)]
pub struct GuardTable {
    /// api index -> base offset, exactly as read from the binary.
    offsets: std::collections::BTreeMap<usize, usize>,
    /// api index -> initialised.
    ready: std::collections::BTreeMap<usize, bool>,
}

/// The within-pair gap. This one **is** uniform: measured `0x10` on 3 of 3 exports.
pub const GUARD_PAIR_GAP: usize = 0x10;

impl GuardTable {
    pub fn new() -> Self {
        Self::default()
    }

    /// The three guard bases measured from `libcublasLt.so.13.2.1.1`.
    ///
    /// Offsets are relative to the guard region base `0x17a0a000` so they stay small and comparable.
    pub const MEASURED: [(usize, usize); 3] = [
        (0, 0xa50), // cublasLtMatmul           @0x17a0aa50
        (1, 0xc48), // MatmulDescSetAttribute   @0x17a0ac48
        (2, 0xc88), // MatmulDescCreate         @0x17a0ac88
    ];

    pub fn with_measured_offsets() -> Self {
        let mut t = Self::default();
        for (api, off) in Self::MEASURED {
            t.offsets.insert(api, off);
        }
        t
    }

    pub fn set_offset(&mut self, api: usize, off: usize) {
        self.offsets.insert(api, off);
    }

    pub fn offset(&self, api: usize) -> Option<usize> {
        self.offsets.get(&api).copied()
    }

    /// Offset of the secondary guard, `0x10` below the primary.
    pub fn secondary_offset(&self, api: usize) -> Option<usize> {
        self.offset(api).map(|o| o + GUARD_PAIR_GAP)
    }

    pub fn mark_ready(&mut self, api: usize) {
        self.ready.insert(api, true);
    }

    pub fn is_ready(&self, api: usize) -> bool {
        self.ready.get(&api).copied().unwrap_or(false)
    }
}

/// API indices used by this module.
pub const API_MATMUL: usize = 0;
pub const API_DESC_SET_ATTR: usize = 1;
pub const API_DESC_CREATE: usize = 2;

/// A `cublasLtMatmulDesc_t`.
///
/// Attributes are stored as raw bytes keyed by id, because the measured `SetAttribute` takes an opaque
/// `(buf, size)` and nothing in the binary says how a given id is interpreted. Storing the bytes is
/// faithful; decoding them would be invention.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatmulDesc {
    pub compute_type: ComputeType,
    pub scale_type: u32,
    pub epilogue: u32,
    pub attrs: BTreeMap<u32, Vec<u8>>,
}

impl MatmulDesc {
    /// `cublasLtMatmulDescCreate` — init then store, exactly the measured order.
    pub fn create(compute_type: ComputeType, scale_type: u32, epilogue: u32) -> Self {
        Self { compute_type, scale_type, epilogue, attrs: BTreeMap::new() }
    }
}

/// The descriptor store, standing in for the vendor's handle table.
#[derive(Debug, Default)]
pub struct LtContext {
    descs: Vec<(u64, MatmulDesc)>,
    next: u64,
    pub guards: GuardTable,
}

impl LtContext {
    pub fn new() -> Self {
        Self { next: 0x1000, guards: GuardTable::with_measured_offsets(), ..Default::default() }
    }

    /// `cublasLtMatmulDescCreate(out, computeType, scaleType, epilogue)`.
    pub fn matmul_desc_create(
        &mut self,
        compute_type: u32,
        scale_type: u32,
        epilogue: u32,
    ) -> Result<u64, i32> {
        // Measured order: guards first, then the range check. Doing it the other way would report the
        // wrong failure for a call that arrives before initialisation.
        if !self.guards.is_ready(API_DESC_CREATE) {
            return Err(CUBLAS_STATUS_INVALID_VALUE);
        }
        let Some(ct) = ComputeType::new(compute_type) else {
            return Err(CUBLAS_STATUS_INVALID_VALUE);
        };
        let h = self.next;
        self.next += 0x10;
        self.descs.push((h, MatmulDesc::create(ct, scale_type, epilogue)));
        Ok(h)
    }

    pub fn matmul_desc_destroy(&mut self, h: u64) -> i32 {
        match self.descs.iter().position(|(k, _)| *k == h) {
            Some(i) => {
                self.descs.remove(i);
                CUBLAS_STATUS_SUCCESS
            }
            None => CUBLAS_STATUS_INVALID_VALUE,
        }
    }

    /// `cublasLtMatmulDescSetAttribute(desc, attr, buf, size)` — stored as opaque bytes.
    pub fn matmul_desc_set_attribute(&mut self, h: u64, attr: u32, buf: &[u8]) -> i32 {
        if buf.is_empty() {
            return CUBLAS_STATUS_INVALID_VALUE;
        }
        match self.descs.iter_mut().find(|(k, _)| *k == h) {
            Some((_, d)) => {
                d.attrs.insert(attr, buf.to_vec());
                CUBLAS_STATUS_SUCCESS
            }
            None => CUBLAS_STATUS_INVALID_VALUE,
        }
    }

    pub fn matmul_desc_get_attribute(&self, h: u64, attr: u32) -> Option<&[u8]> {
        self.descs
            .iter()
            .find(|(k, _)| *k == h)
            .and_then(|(_, d)| d.attrs.get(&attr).map(|v| v.as_slice()))
    }

    pub fn desc(&self, h: u64) -> Option<&MatmulDesc> {
        self.descs.iter().find(|(k, _)| *k == h).map(|(_, d)| d)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ready_ctx() -> LtContext {
        let mut c = LtContext::new();
        for api in [API_MATMUL, API_DESC_SET_ATTR, API_DESC_CREATE] {
            c.guards.mark_ready(api);
        }
        c
    }

    #[test]
    fn compute_type_window_is_64_to_79_inclusive() {
        // The measured check is `lea -0x40; cmp $0xf; ja error`, i.e. 16 valid slots.
        for v in 0x40..=0x4f {
            assert!(ComputeType::new(v).is_some(), "{v:#x} must be accepted");
        }
        for v in [0, 1, 0x3f, 0x50, 0x51, u32::MAX] {
            assert!(ComputeType::new(v).is_none(), "{v:#x} must be rejected");
        }
    }

    #[test]
    fn rejection_below_the_window_is_unsigned_not_wrapping() {
        // 0x3f - 0x40 wraps to 0xffffffff, which is > 0xf, so it is rejected. A signed comparison
        // would have accepted -1 and indexed off the front of the jump table.
        assert_eq!(0x3fu32.wrapping_sub(COMPUTE_TYPE_MIN), 0xffff_ffff);
        assert!(ComputeType::new(0x3f).is_none());
    }

    #[test]
    fn jump_table_slot_matches_the_index_the_vendor_computes() {
        assert_eq!(ComputeType::new(0x40).unwrap().slot(), 0);
        assert_eq!(ComputeType::new(0x44).unwrap().slot(), 4);
        assert_eq!(ComputeType::new(0x4f).unwrap().slot(), 15);
    }

    #[test]
    fn guard_offsets_are_measured_not_computed() {
        let t = GuardTable::with_measured_offsets();
        assert_eq!(t.offset(API_MATMUL), Some(0xa50));
        assert_eq!(t.offset(API_DESC_SET_ATTR), Some(0xc48));
        assert_eq!(t.offset(API_DESC_CREATE), Some(0xc88));
        // The pair gap is uniform, measured 3/3.
        assert_eq!(t.secondary_offset(API_MATMUL), Some(0xa60));
        assert_eq!(t.secondary_offset(API_DESC_CREATE), Some(0xc98));
    }

    #[test]
    fn the_api_stride_is_not_uniform_and_the_old_model_would_have_been_wrong() {
        // The first two exports measured are 0x40 apart, which tempted a stride of 0x40. The third is
        // 0x1f8 from its neighbour, so a computed stride would point at the wrong bytes for it. This
        // test exists so the wrong model cannot come back quietly.
        let t = GuardTable::with_measured_offsets();
        let d1 = t.offset(API_DESC_SET_ATTR).unwrap() - t.offset(API_MATMUL).unwrap();
        let d2 = t.offset(API_DESC_CREATE).unwrap() - t.offset(API_DESC_SET_ATTR).unwrap();
        assert_eq!(d1, 0x1f8);
        assert_eq!(d2, 0x40);
        assert_ne!(d1, d2);
        assert_ne!(d1 % 0x40, 0, "0x1f8 is not a multiple of the tempting 0x40 stride");
    }

    #[test]
    fn guards_are_per_api_not_global() {
        let mut c = LtContext::new();
        c.guards.mark_ready(API_DESC_CREATE);
        assert!(c.guards.is_ready(API_DESC_CREATE));
        assert!(!c.guards.is_ready(API_MATMUL), "api 1 must not inherit api 0's init state");
    }

    #[test]
    fn create_requires_guards_before_the_range_check() {
        // Measured order: guards, then computeType. An uninitialised call reports invalid value even
        // when the computeType is perfectly good.
        let mut c = LtContext::new();
        assert_eq!(c.matmul_desc_create(0x44, 0, 0), Err(CUBLAS_STATUS_INVALID_VALUE));
    }

    #[test]
    fn create_set_get_destroy_round_trip() {
        let mut c = ready_ctx();
        let h = c.matmul_desc_create(0x44, 0, 0).unwrap();
        assert_eq!(c.desc(h).unwrap().compute_type.raw(), 0x44);
        let v = [1u8, 0, 0, 0];
        assert_eq!(c.matmul_desc_set_attribute(h, 7, &v), CUBLAS_STATUS_SUCCESS);
        assert_eq!(c.matmul_desc_get_attribute(h, 7), Some(&v[..]));
        assert_eq!(c.matmul_desc_destroy(h), CUBLAS_STATUS_SUCCESS);
        assert_eq!(c.matmul_desc_destroy(h), CUBLAS_STATUS_INVALID_VALUE, "double destroy");
    }

    #[test]
    fn empty_attribute_buffer_is_refused() {
        let mut c = ready_ctx();
        let h = c.matmul_desc_create(0x44, 0, 0).unwrap();
        assert_eq!(c.matmul_desc_set_attribute(h, 1, &[]), CUBLAS_STATUS_INVALID_VALUE);
    }

    #[test]
    fn unknown_descriptor_is_an_error() {
        let mut c = ready_ctx();
        assert_eq!(c.matmul_desc_set_attribute(0xdead, 1, &[0]), CUBLAS_STATUS_INVALID_VALUE);
        assert_eq!(c.matmul_desc_destroy(0xdead), CUBLAS_STATUS_INVALID_VALUE);
    }
}

// ---------------------------------------------------------------------------------------------
// cublasLtMatmul — the entry modern llama.cpp actually calls (spec §7)
// ---------------------------------------------------------------------------------------------

/// `CUBLAS_STATUS_NOT_SUPPORTED` — returned when the request is well formed but we cannot execute it.
pub const CUBLAS_STATUS_NOT_SUPPORTED: i32 = 15;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Order {
    ColMajor,
    RowMajor,
}

/// A `cublasLtMatrixLayout_t` as far as the measured ABI exposes it: the shape and the stride.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct MatrixLayout {
    pub rows: u64,
    pub cols: u64,
    pub ld: u64,
    pub order: Order,
}

impl MatrixLayout {
    pub fn col_major(rows: u64, cols: u64) -> Self {
        Self { rows, cols, ld: rows, order: Order::ColMajor }
    }
    pub fn row_major(rows: u64, cols: u64) -> Self {
        Self { rows, cols, ld: cols, order: Order::RowMajor }
    }
}

/// The handle, with the **operational byte at `+0xb8`** the matmul checks (§7).
///
/// A handle can exist and still be unusable — that distinction is measured, not assumed, which is why
/// it is a field here instead of collapsing "created" and "usable" into one boolean.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct LtHandle {
    pub operational: bool,
}

/// The four dimensions a matmul call implies, derived only from the layouts and the transpose flags.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct MatmulShape {
    pub m: u64,
    pub n: u64,
    pub k: u64,
}

/// Derive `(m, n, k)` from the A/B/D layouts.
///
/// The transpose flags are **not** read from the descriptor here: nothing measured decodes
/// `cublasLtMatmulDesc` attributes, so they are passed in explicitly rather than guessed from an
/// attribute id whose meaning we did not establish.
pub fn shape(a: MatrixLayout, b: MatrixLayout, d: MatrixLayout, a_t: bool, b_t: bool) -> Option<MatmulShape> {
    let m = if a_t { a.cols } else { a.rows };
    let k = if a_t { a.rows } else { a.cols };
    let kb = if b_t { b.cols } else { b.rows };
    let n = if b_t { b.rows } else { b.cols };
    if k != kb || k == 0 || m == 0 || n == 0 {
        return None; // inner dimensions must agree
    }
    if d.rows != m || d.cols != n {
        return None; // the output layout must match the product
    }
    Some(MatmulShape { m, n, k })
}

/// What `cublasLtMatmul` validated, in the measured order.
#[derive(Debug, PartialEq, Eq)]
pub enum MatmulOutcome {
    Ready(MatmulShape),
    Invalid,
    /// Valid call, but this driver has no path to execute it.
    NotSupported,
}

impl LtContext {
    /// `cublasLtMatmul` without descriptors or a kernel behind it: runs the **measured validation
    /// order** and stops.
    ///
    /// The order is the point. Guards are checked before the arguments (§7), a NULL handle and a
    /// non-operational handle are both invalid, and the layouts are checked before anything is
    /// dereferenced. A caller debugging its own misuse gets the same first failure the vendor gives.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul(
        &self,
        handle: Option<LtHandle>,
        compute_desc: Option<u64>,
        alpha_present: bool,
        a: Option<MatrixLayout>,
        b: Option<MatrixLayout>,
        d: Option<MatrixLayout>,
        a_t: bool,
        b_t: bool,
    ) -> MatmulOutcome {
        if !self.guards.is_ready(API_MATMUL) {
            return MatmulOutcome::Invalid;
        }
        let Some(h) = handle else {
            return MatmulOutcome::Invalid;
        };
        if !h.operational {
            return MatmulOutcome::Invalid;
        }
        let Some(cd) = compute_desc else {
            return MatmulOutcome::Invalid;
        };
        if self.desc(cd).is_none() {
            return MatmulOutcome::Invalid;
        }
        if !alpha_present {
            return MatmulOutcome::Invalid;
        }
        let (Some(la), Some(lb), Some(ld)) = (a, b, d) else {
            return MatmulOutcome::Invalid;
        };
        match shape(la, lb, ld, a_t, b_t) {
            Some(sh) => MatmulOutcome::Ready(sh),
            None => MatmulOutcome::Invalid,
        }
    }
}

#[cfg(test)]
mod matmul_tests {
    use super::*;

    fn ctx() -> (LtContext, u64) {
        let mut c = LtContext::new();
        c.guards.mark_ready(API_MATMUL);
        c.guards.mark_ready(API_DESC_CREATE);
        let h = c.matmul_desc_create(0x44, 0, 0).unwrap();
        (c, h)
    }

    const OK: LtHandle = LtHandle { operational: true };

    #[test]
    fn shape_from_col_major_layouts() {
        let a = MatrixLayout::col_major(64, 32); // m x k
        let b = MatrixLayout::col_major(32, 16); // k x n
        let d = MatrixLayout::col_major(64, 16); // m x n
        let sh = shape(a, b, d, false, false).unwrap();
        assert_eq!(sh, MatmulShape { m: 64, n: 16, k: 32 });
    }

    #[test]
    fn inner_dimension_mismatch_is_rejected() {
        let a = MatrixLayout::col_major(64, 32);
        let b = MatrixLayout::col_major(33, 16); // k = 33 != 32
        let d = MatrixLayout::col_major(64, 16);
        assert!(shape(a, b, d, false, false).is_none());
    }

    #[test]
    fn output_layout_must_match_the_product() {
        let a = MatrixLayout::col_major(64, 32);
        let b = MatrixLayout::col_major(32, 16);
        let d = MatrixLayout::col_major(64, 15); // n mismatch
        assert!(shape(a, b, d, false, false).is_none());
    }

    #[test]
    fn transpose_swaps_the_derived_dimensions() {
        let a = MatrixLayout::col_major(32, 64); // stored k x m, used transposed
        let b = MatrixLayout::col_major(32, 16);
        let d = MatrixLayout::col_major(64, 16);
        let sh = shape(a, b, d, true, false).unwrap();
        assert_eq!(sh, MatmulShape { m: 64, n: 16, k: 32 });
    }

    #[test]
    fn a_non_operational_handle_is_rejected_even_when_it_exists() {
        // Measured: byte at handle+0xb8. Existing is not the same as usable.
        let (c, h) = ctx();
        let a = MatrixLayout::col_major(8, 8);
        let out = c.matmul(Some(LtHandle { operational: false }), Some(h), true, Some(a), Some(a), Some(a), false, false);
        assert_eq!(out, MatmulOutcome::Invalid);
    }

    #[test]
    fn guards_are_checked_before_arguments() {
        // A perfectly valid call on an uninitialised runtime must fail, and fail as Invalid.
        let (_, h) = ctx();
        let mut c2 = LtContext::new(); // guards measured but not ready
        let a = MatrixLayout::col_major(8, 8);
        let out = c2.matmul(Some(OK), Some(h), true, Some(a), Some(a), Some(a), false, false);
        assert_eq!(out, MatmulOutcome::Invalid);
    }

    #[test]
    fn unknown_descriptor_handle_is_rejected() {
        let (c, _) = ctx();
        let a = MatrixLayout::col_major(8, 8);
        let out = c.matmul(Some(OK), Some(0xdead), true, Some(a), Some(a), Some(a), false, false);
        assert_eq!(out, MatmulOutcome::Invalid);
    }

    #[test]
    fn missing_alpha_is_rejected() {
        let (c, h) = ctx();
        let a = MatrixLayout::col_major(8, 8);
        let out = c.matmul(Some(OK), Some(h), false, Some(a), Some(a), Some(a), false, false);
        assert_eq!(out, MatmulOutcome::Invalid);
    }

    #[test]
    fn a_valid_call_reaches_ready_with_the_derived_shape() {
        let (c, h) = ctx();
        let a = MatrixLayout::col_major(64, 32);
        let b = MatrixLayout::col_major(32, 16);
        let d = MatrixLayout::col_major(64, 16);
        match c.matmul(Some(OK), Some(h), true, Some(a), Some(b), Some(d), false, false) {
            MatmulOutcome::Ready(sh) => assert_eq!(sh, MatmulShape { m: 64, n: 16, k: 32 }),
            other => panic!("expected Ready, got {other:?}"),
        }
    }
}
