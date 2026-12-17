//! Clean-room Kepler (sm_35) SASS encoder.
//!
//! Every constant in this file comes from `spec/oc-0016`, which records encodings
//! harvested from a vendor `ptxas` cubin by `tests/harvest_sass.py` and field positions
//! verified by `tests/sass_fields.py` and `tests/sass_encode.py`. No vendor binary is
//! linked, disassembled or consulted at build or run time; the vendor words appear only
//! as test vectors.
//!
//! The rule this file follows, and the reason it exists: a format is implemented only
//! when the spec can state its bit layout and a test can reproduce a measured word. An
//! unverified guess about a bit position would corrupt silently, which is the failure
//! mode `spec/oc-0017` documents three times.
//!
//! Status: MOV32I only. Eleven other formats are specified-by-observation but not yet
//! proven, and are deliberately absent rather than partly guessed.

/// Kepler instructions are one 64-bit word.
pub type Word = u64;

/// Destination register field, bits 2..=9. Verified 8 of 8 against operand text
/// (`spec/oc-0016` §5).
pub const DST_BIT: u32 = 2;
pub const DST_WIDTH: u32 = 8;

/// `MOV32I` immediate field, bits 23..=54. Derived from the XOR of two instructions
/// whose only difference is the immediate (`spec/oc-0016` §7).
pub const MOV32I_IMM_BIT: u32 = 23;
pub const MOV32I_IMM_WIDTH: u32 = 32;

/// Fixed bits of `MOV32I`: opcode plus the 0xF0 marker in the second operand slot that
/// distinguishes the immediate form from a register form.
pub const MOV32I_BASE: Word = 0x7400_0000_001f_c002;

fn field(v: u64, bit: u32, width: u32) -> u64 {
    (v >> bit) & ((1u64 << width) - 1)
}

fn insert(word: Word, value: u64, bit: u32, width: u32) -> Word {
    let mask = ((1u64 << width) - 1) << bit;
    (word & !mask) | ((value & ((1u64 << width) - 1)) << bit)
}

/// `MOV32I dst, imm` — load a 32-bit immediate into a register.
pub fn mov32i(dst: u8, imm: u32) -> Word {
    let w = insert(MOV32I_BASE, dst as u64, DST_BIT, DST_WIDTH);
    insert(w, imm as u64, MOV32I_IMM_BIT, MOV32I_IMM_WIDTH)
}

/// Decode a word we believe is `MOV32I`. Returns `None` when the base bits do not match,
/// so an unrecognised word is refused rather than misread.
pub fn decode_mov32i(word: Word) -> Option<(u8, u32)> {
    let base_mask = !(((1u64 << DST_WIDTH) - 1) << DST_BIT)
        & !(((1u64 << MOV32I_IMM_WIDTH) - 1) << MOV32I_IMM_BIT);
    if word & base_mask != MOV32I_BASE & base_mask {
        return None;
    }
    let dst = field(word, DST_BIT, DST_WIDTH) as u8;
    let imm = field(word, MOV32I_IMM_BIT, MOV32I_IMM_WIDTH) as u32;
    Some((dst, imm))
}

/// `S2R` fixed bits.
pub const S2R_BASE: Word = 0x8640_0000_001c_0002;

/// Special-register selector, bits 23..=31.
///
/// Four samples leave this position ambiguous: offsets 20, 21, 22 and 23 all produce a
/// constant base with four distinct selectors. The disambiguating fact is external to the
/// samples: only bit 23 yields `0x21, 0x25, 0x26, 0x27` for `TID.X`, `CTAID.X`,
/// `CTAID.Y`, `CTAID.Z`, which is the documented SASS special-register numbering. A field
/// position that agrees with an independent source beats one that only agrees with itself.
pub const SR_BIT: u32 = 23;
pub const SR_WIDTH: u32 = 9;

pub const SR_TID_X: u32 = 0x21;
pub const SR_CTAID_X: u32 = 0x25;
pub const SR_CTAID_Y: u32 = 0x26;
pub const SR_CTAID_Z: u32 = 0x27;

/// `S2R dst, sr` — read a special register.
pub fn s2r(dst: u8, sr: u32) -> Word {
    let w = insert(S2R_BASE, dst as u64, DST_BIT, DST_WIDTH);
    insert(w, sr as u64, SR_BIT, SR_WIDTH)
}

/// Decode a word we believe is `S2R`. Refuses anything whose base bits differ.
pub fn decode_s2r(word: Word) -> Option<(u8, u32)> {
    let base_mask = !(((1u64 << DST_WIDTH) - 1) << DST_BIT)
        & !(((1u64 << SR_WIDTH) - 1) << SR_BIT);
    if word & base_mask != S2R_BASE & base_mask {
        return None;
    }
    Some((
        field(word, DST_BIT, DST_WIDTH) as u8,
        field(word, SR_BIT, SR_WIDTH) as u32,
    ))
}

// ---- operand-free and immediate-only formats ---------------------------------

/// `BAR.SYNC` fixed bits.
pub const BAR_SYNC_BASE: Word = 0x8540_dc00_001c_0002;
/// Barrier id, bits 10..=13. Three samples (`id` = 0, 1, 2) differ by exactly `0x400`
/// each, so the field is bit 10 and the step is uniform — a stronger check than a
/// constant base, because the *increment* is what an off-by-one would break.
pub const BAR_ID_BIT: u32 = 10;
pub const BAR_ID_WIDTH: u32 = 4;

/// `BAR.SYNC id` — block-wide barrier.
pub fn bar_sync(id: u8) -> Word {
    insert(BAR_SYNC_BASE, id as u64, BAR_ID_BIT, BAR_ID_WIDTH)
}

/// Decode a word we believe is `BAR.SYNC`.
pub fn decode_bar_sync(word: Word) -> Option<u8> {
    let m = !(((1u64 << BAR_ID_WIDTH) - 1) << BAR_ID_BIT);
    if word & m != BAR_SYNC_BASE & m {
        return None;
    }
    Some(field(word, BAR_ID_BIT, BAR_ID_WIDTH) as u8)
}

/// `EXIT` — no operands.
pub const EXIT: Word = 0x1800_0000_001c_003c;

/// `NOP` — no operands; used for scheduling slots.
pub const NOP: Word = 0x8580_0000_001c_3c02;


// ---------------------------------------------------------------------------------------------------------------
// Decoder: the inverse of the encoders above.
//
// B2 of the roadmap asks for a disassembler whose gate is "decode a vendor cubin and re-encode it byte-identically
// for every instruction we support; report the count of unsupported instructions rather than silently skipping".
// Skipping quietly is the failure mode this exists to avoid: an instruction we cannot decode is a hole in the
// encoder, and a hole that nobody counts is a hole that ships.
//
// Only formats that have a proven encoder and decoder are admitted. The set is small on purpose.

/// One decoded instruction.
#[derive(Debug, PartialEq, Eq)]
pub enum Insn {
    /// `MOV32I Rd, imm`
    Mov32i { dst: u8, imm: u32 },
    /// `S2R Rd, sr`
    S2r { dst: u8, sr: u32 },
    /// `BAR.SYNC id`
    BarSync { id: u8 },
    /// `EXIT`
    Exit,
    /// `NOP`
    Nop,
}

/// Decode one 64-bit Kepler instruction, or `None` if this encoder has no proven format for it.
pub fn decode(word: Word) -> Option<Insn> {
    if word == EXIT {
        return Some(Insn::Exit);
    }
    if word == NOP {
        return Some(Insn::Nop);
    }
    if let Some((dst, imm)) = decode_mov32i(word) {
        return Some(Insn::Mov32i { dst, imm });
    }
    if let Some((dst, sr)) = decode_s2r(word) {
        return Some(Insn::S2r { dst, sr });
    }
    if let Some(id) = decode_bar_sync(word) {
        return Some(Insn::BarSync { id });
    }
    None
}

/// Re-encode a decoded instruction. The round trip is the gate: `decode` then `encode` must reproduce the word
/// byte for byte, which is what catches a decoder that accepts a superset of what the encoder can produce.
pub fn encode(insn: &Insn) -> Word {
    match *insn {
        Insn::Mov32i { dst, imm } => mov32i(dst, imm),
        Insn::S2r { dst, sr } => s2r(dst, sr),
        Insn::BarSync { id } => bar_sync(id),
        Insn::Exit => EXIT,
        Insn::Nop => NOP,
    }
}

/// What a scan of a code section found.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Scan {
    pub total: usize,
    pub decoded: usize,
    pub unknown: usize,
    /// Instructions that decoded but did not re-encode to the same word: a decoder bug, and never silent.
    pub mismatched: usize,
}

impl Scan {
    pub fn note(&mut self, word: Word) {
        self.total += 1;
        match decode(word) {
            Some(i) => {
                self.decoded += 1;
                if encode(&i) != word {
                    self.mismatched += 1;
                }
            }
            None => self.unknown += 1,
        }
    }
    /// Scan a byte slice as little-endian 64-bit instructions, ignoring a trailing partial word.
    pub fn of_bytes(bytes: &[u8]) -> Scan {
        let mut s = Scan::default();
        for c in bytes.chunks_exact(8) {
            let mut w = [0u8; 8];
            w.copy_from_slice(c);
            s.note(Word::from_le_bytes(w));
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Test vectors measured from a vendor ptxas cubin on a GT 710 (spec/oc-0016 §7).
    const VENDOR_R6_1P0: Word = 0x741f_c000_001f_c01a;
    const VENDOR_R3_4: Word = 0x7400_0000_021f_c00e;

    #[test]
    fn reproduces_vendor_words_exactly() {
        assert_eq!(mov32i(6, 0x3f80_0000), VENDOR_R6_1P0, "MOV32I R6, 0x3f800000");
        assert_eq!(mov32i(3, 4), VENDOR_R3_4, "MOV32I R3, 0x4");
    }

    #[test]
    fn base_is_shared_across_instances() {
        // The property that makes the field split real rather than a masked identity:
        // two different instructions must reduce to the same base constant.
        let strip = |w: Word| {
            let m = !(((1u64 << DST_WIDTH) - 1) << DST_BIT)
                & !(((1u64 << MOV32I_IMM_WIDTH) - 1) << MOV32I_IMM_BIT);
            w & m
        };
        assert_eq!(strip(VENDOR_R6_1P0), strip(VENDOR_R3_4));
        assert_eq!(strip(VENDOR_R6_1P0), MOV32I_BASE);
    }

    #[test]
    fn round_trips() {
        for dst in [0u8, 1, 3, 6, 31, 63, 127, 254] {
            for imm in [0u32, 1, 4, 0x3f80_0000, 0xffff_ffff, 0x1234_5678] {
                let w = mov32i(dst, imm);
                assert_eq!(decode_mov32i(w), Some((dst, imm)), "dst={dst} imm={imm:#x}");
            }
        }
    }

    // Measured from a ptxas cubin built for sm_35 from an explicit probe kernel
    // (/tmp/probe_s2r.ptx), four S2R instructions with distinct dst and distinct sr.
    const V_S2R_TID: Word = 0x8640_0000_109c_0012;
    const V_S2R_CTAID_X: Word = 0x8640_0000_129c_0016;
    const V_S2R_CTAID_Y: Word = 0x8640_0000_131c_001a;
    const V_S2R_CTAID_Z: Word = 0x8640_0000_139c_001e;

    #[test]
    fn s2r_reproduces_vendor_words() {
        assert_eq!(s2r(4, SR_TID_X), V_S2R_TID);
        assert_eq!(s2r(5, SR_CTAID_X), V_S2R_CTAID_X);
        assert_eq!(s2r(6, SR_CTAID_Y), V_S2R_CTAID_Y);
        assert_eq!(s2r(7, SR_CTAID_Z), V_S2R_CTAID_Z);
    }

    #[test]
    fn s2r_base_is_shared_across_all_four() {
        let m = !(((1u64 << DST_WIDTH) - 1) << DST_BIT) & !(((1u64 << SR_WIDTH) - 1) << SR_BIT);
        for w in [V_S2R_TID, V_S2R_CTAID_X, V_S2R_CTAID_Y, V_S2R_CTAID_Z] {
            assert_eq!(w & m, S2R_BASE);
        }
    }

    #[test]
    fn s2r_round_trips_and_refuses_other_formats() {
        for dst in [0u8, 4, 5, 6, 7, 100, 254] {
            for sr in [SR_TID_X, SR_CTAID_X, SR_CTAID_Y, SR_CTAID_Z, 0x3f] {
                assert_eq!(decode_s2r(s2r(dst, sr)), Some((dst, sr)));
            }
        }
        // a MOV32I word must not decode as S2R, and vice versa
        assert_eq!(decode_s2r(VENDOR_R6_1P0), None);
        assert_eq!(decode_mov32i(V_S2R_TID), None);
    }

    // Measured from /tmp/probe_bar.ptx on sm_35: three BAR.SYNC ids 0,1,2 plus EXIT.
    const V_BAR0: Word = 0x8540_dc00_001c_0002;
    const V_BAR1: Word = 0x8540_dc00_001c_0402;
    const V_BAR2: Word = 0x8540_dc00_001c_0802;
    const V_EXIT: Word = 0x1800_0000_001c_003c;
    const V_NOP: Word = 0x8580_0000_001c_3c02;

    #[test]
    fn bar_sync_reproduces_vendor_words() {
        assert_eq!(bar_sync(0), V_BAR0);
        assert_eq!(bar_sync(1), V_BAR1);
        assert_eq!(bar_sync(2), V_BAR2);
        // the increment is uniform, which is what proves the field position
        assert_eq!(V_BAR1 - V_BAR0, 0x400);
        assert_eq!(V_BAR2 - V_BAR1, 0x400);
    }

    #[test]
    fn bar_sync_round_trips() {
        for id in 0u8..16 {
            assert_eq!(decode_bar_sync(bar_sync(id)), Some(id));
        }
        assert_eq!(decode_bar_sync(V_EXIT), None);
    }

    #[test]
    fn operand_free_formats_match_vendor() {
        assert_eq!(EXIT, V_EXIT);
        assert_eq!(NOP, V_NOP);
    }

    #[test]
    fn refuses_to_decode_other_formats() {
        // MOV R1, c[0x0][0x44] and EXIT are not MOV32I and must not be misread.
        assert_eq!(decode_mov32i(0x64c0_3c00_089c_0006), None);
        assert_eq!(decode_mov32i(0x1800_0000_001c_003c), None);
    }
}

#[cfg(test)]
mod decode_tests {
    use super::*;

    /// The gate in miniature: every format we can encode must survive decode -> encode unchanged, across a spread
    /// of operands rather than one example each.
    #[test]
    fn round_trip_every_supported_format() {
        let mut n = 0;
        for dst in [0u8, 1, 7, 15, 31, 63, 100, 200, 255] {
            for imm in [0u32, 1, 4, 0x3f80_0000, 0xffff_ffff, 0x8000_0000] {
                let w = mov32i(dst, imm);
                let d = decode(w).expect("mov32i must decode");
                assert_eq!(encode(&d), w, "mov32i({dst}, {imm:#x}) did not round-trip");
                n += 1;
            }
            for sr in [SR_TID_X as u32, SR_CTAID_X as u32, 0, 1, 0x1ff] {
                let w = s2r(dst, sr);
                assert_eq!(encode(&decode(w).expect("s2r must decode")), w);
                n += 1;
            }
            for id in 0u8..16 {
                let w = bar_sync(id);
                assert_eq!(encode(&decode(w).expect("bar.sync must decode")), w);
                n += 1;
            }
        }
        for w in [EXIT, NOP] {
            assert_eq!(encode(&decode(w).expect("constant must decode")), w);
            n += 1;
        }
        assert!(n > 100, "the round trip should cover more than a token few operands");
    }

    /// A word the encoder cannot produce must not be claimed by the decoder.
    #[test]
    fn unknown_words_are_counted_not_guessed() {
        let mut s = Scan::default();
        s.note(0xdead_beef_dead_beef);
        assert_eq!((s.total, s.decoded, s.unknown, s.mismatched), (1, 0, 0 + 1, 0));
        let claim = Scan::of_bytes(&EXIT.to_le_bytes());
        assert_eq!((claim.total, claim.decoded, claim.unknown, claim.mismatched), (1, 1, 0, 0));
    }
}
