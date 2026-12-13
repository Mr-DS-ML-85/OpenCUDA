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

    #[test]
    fn refuses_to_decode_other_formats() {
        // MOV R1, c[0x0][0x44] and EXIT are not MOV32I and must not be misread.
        assert_eq!(decode_mov32i(0x64c0_3c00_089c_0006), None);
        assert_eq!(decode_mov32i(0x1800_0000_001c_003c), None);
    }
}
