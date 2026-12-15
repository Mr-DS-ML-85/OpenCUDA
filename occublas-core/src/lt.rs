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

/// The measured `0x40`-stride guard table (§4).
///
/// Modelled explicitly so that "each API owns its own init bytes" is a type-level fact rather than a
/// convention someone has to remember.
#[derive(Debug, Default)]
pub struct GuardTable {
    /// One entry per API, two guards each, `0x10` apart inside an entry and `0x40` between entries.
    guards: Vec<ApiGuards>,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct ApiGuards {
    /// Guard at `base`, i.e. the one checked first.
    pub primary: bool,
    /// Guard `0x10` below `primary`.
    pub secondary: bool,
}

/// Offsets relative to the guard region base, matching the measurement.
pub const GUARD_STRIDE: usize = 0x40;
pub const GUARD_PAIR_GAP: usize = 0x10;

impl GuardTable {
    pub fn new(apis: usize) -> Self {
        Self { guards: vec![ApiGuards::default(); apis] }
    }

    pub fn ensure(&mut self, api: usize) -> &mut ApiGuards {
        if api >= self.guards.len() {
            self.guards.resize(api + 1, ApiGuards::default());
        }
        &mut self.guards[api]
    }

    /// Address of a guard, so the modelled layout can be compared with the measured one.
    pub fn offset_of(api: usize, secondary: bool) -> usize {
        api * GUARD_STRIDE + if secondary { GUARD_PAIR_GAP } else { 0 }
    }

    pub fn ready(&self, api: usize) -> bool {
        self.guards.get(api).map(|g| g.primary && g.secondary).unwrap_or(false)
    }
}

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
        Self { next: 0x1000, ..Default::default() }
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
        if !self.guards.ready(0) {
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
        for api in 0..4 {
            let g = c.guards.ensure(api);
            g.primary = true;
            g.secondary = true;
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
    fn guard_offsets_reproduce_the_measured_grid() {
        // Measured: Create at 0x…ac88/0x…ac78, SetAttribute at 0x…ac48/0x…ac38.
        assert_eq!(GuardTable::offset_of(0, false), 0x00);
        assert_eq!(GuardTable::offset_of(0, true), 0x10);
        assert_eq!(GuardTable::offset_of(1, true), 0x50);
        // The step from Create's secondary to SetAttribute's primary is 0x40: 0x10 + 0x30.
        assert_eq!(GuardTable::offset_of(1, false) - GuardTable::offset_of(0, false), 0x40);
    }

    #[test]
    fn guards_are_per_api_not_global() {
        let mut c = LtContext::new();
        let g = c.guards.ensure(0);
        g.primary = true;
        g.secondary = true;
        assert!(c.guards.ready(0));
        assert!(!c.guards.ready(1), "api 1 must not inherit api 0's init state");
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
