//! `.oc` container — OpenCUDA interchange format, v1.
//!
//! A container, not a language. Frontends (CUDA `.cu`, C, C++, Rust, Python)
//! all pack into the same sections, so the loader never needs to know which
//! language a kernel came from.
//!
//! Layout (little-endian):
//!   header  32 B : magic[8] version u16 header_size u16 flags u32
//!                  section_count u32 section_table_off u32 reserved u64
//!   table   N*16 : name_off u32 off u32 len u32 crc32 u32
//!   payload      : section bytes
//!   names        : UTF-8 name blob, NUL separated
//!
//! Design rules:
//!   * `.ir` is authoritative; `.ptx`/`.cubin`/`.spirv` are caches a loader may ignore.
//!   * every section carries its own CRC32 so partial corruption is detectable.
//!   * unknown sections are preserved verbatim (forward compatibility).

use std::collections::BTreeMap;

pub const MAGIC: [u8; 8] = *b"OCUDA\0\0\0";
pub const VERSION: u16 = 1;
pub const HEADER_SIZE: u16 = 32;
pub const TABLE_ENTRY: usize = 16;

pub const FLAG_SIGNED: u32 = 1 << 0;
pub const FLAG_DEBUG: u32 = 1 << 1;

/// Source language of a packed kernel. All optional except `.ir` at load time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lang {
    /// CUDA C++ (`.cu`) — parsed as C++ with `__global__` annotations
    Cu,
    /// plain C (`.c`)
    C,
    /// C++ (`.cpp`, `.cc`, `.cxx`)
    Cpp,
    /// Rust frontend
    Rust,
    /// Python frontend
    Python,
    /// `.otx` — OpenCUDA Target eXecutable (our own textual ISA)
    Otx,
    /// already-lowered LLVM bitcode
    Ir,
}

impl Lang {
    pub fn from_extension(ext: &str) -> Option<Lang> {
        match ext.to_ascii_lowercase().as_str() {
            "cu" => Some(Lang::Cu),
            "c" => Some(Lang::C),
            "cpp" | "cc" | "cxx" | "c++" => Some(Lang::Cpp),
            "rs" => Some(Lang::Rust),
            "otx" => Some(Lang::Otx),
            "py" => Some(Lang::Python),
            "bc" | "ll" => Some(Lang::Ir),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Lang::Cu => "cu",
            Lang::C => "c",
            Lang::Cpp => "cpp",
            Lang::Rust => "rust",
            Lang::Python => "python",
            Lang::Otx => "otx",
            Lang::Ir => "ir",
        }
    }

    /// Section name the source is stored under.
    pub fn section(&self) -> &'static str {
        match self {
            Lang::Ir => ".ir",
            Lang::Otx => ".otx",
            _ => ".src",
        }
    }

    /// Which backend eventually lowers this language to `.ir`.
    pub fn backend(&self) -> &'static str {
        match self {
            Lang::Cu => "clang++ -x cuda (LLVM NVPTX)",
            Lang::C => "clang (LLVM)",
            Lang::Cpp => "clang++ (LLVM)",
            Lang::Rust => "rustc --emit=llvm-ir",
            Lang::Python => "ocpy frontend -> LLVM",
            Lang::Otx => "ocgen compile -> PTX (our own ISA)",
            Lang::Ir => "(none, already IR)",
        }
    }
}

#[derive(Debug, Default)]
pub struct Container {
    pub flags: u32,
    /// Kept sorted (BTreeMap) so serialisation is deterministic.
    pub sections: BTreeMap<String, Vec<u8>>,
}

#[derive(Debug)]
pub enum OcError {
    TooShort,
    BadMagic,
    UnsupportedVersion(u16),
    BadTable,
    Corrupt(String),
}

impl std::fmt::Display for OcError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OcError::TooShort => write!(f, ".oc too short"),
            OcError::BadMagic => write!(f, "bad magic: not an .oc file"),
            OcError::UnsupportedVersion(v) => write!(f, "unsupported .oc version {v}"),
            OcError::BadTable => write!(f, "section table out of bounds"),
            OcError::Corrupt(s) => write!(f, "corrupt section {s}"),
        }
    }
}
impl std::error::Error for OcError {}

/// CRC-32/IEEE (the one zlib and PNG use).
pub fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

impl Container {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, name: &str, data: Vec<u8>) {
        self.sections.insert(name.to_string(), data);
    }

    pub fn get(&self, name: &str) -> Option<&[u8]> {
        self.sections.get(name).map(|v| v.as_slice())
    }

    /// Pack a source file: records the language in `.manifest` and stores the
    /// source (or IR) verbatim. Lowering to `.ir` is a later milestone; the
    /// container is honest about what it holds via the manifest's `language`.
    pub fn pack_source(&mut self, name: &str, lang: Lang, source: &[u8]) {
        let manifest = format!(
            "{{\n  \"name\": \"{}\",\n  \"oc_version\": {},\n  \"abi\": \"opencuda-1\",\n  \
             \"language\": \"{}\",\n  \"backend\": \"{}\",\n  \"targets\": [\"sm_35\", \"sm_80\"],\n  \
             \"kernels\": []\n}}\n",
            name,
            VERSION,
            lang.as_str(),
            lang.backend()
        );
        self.insert(".manifest", manifest.into_bytes());
        self.insert(lang.section(), source.to_vec());
        if lang == Lang::Ir {
            self.flags |= FLAG_DEBUG;
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let count = self.sections.len() as u32;
        let table_off = HEADER_SIZE as u32;

        // name blob
        let mut names = Vec::new();
        let mut name_off = BTreeMap::new();
        for k in self.sections.keys() {
            name_off.insert(k.clone(), names.len() as u32);
            names.extend_from_slice(k.as_bytes());
            names.push(0);
        }

        let mut out = Vec::new();
        out.extend_from_slice(&MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&HEADER_SIZE.to_le_bytes());
        out.extend_from_slice(&self.flags.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&table_off.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());

        // reserve table
        let table_start = out.len();
        out.resize(table_start + count as usize * TABLE_ENTRY, 0);

        let mut entries = Vec::new();
        for (k, v) in &self.sections {
            let off = out.len() as u32;
            out.extend_from_slice(v);
            entries.push((name_off[k], off, v.len() as u32, crc32(v)));
        }

        let names_off = out.len() as u32;
        out.extend_from_slice(&names);
        // the header's 8-byte "reserved" field carries the name-blob offset
        out[24..32].copy_from_slice(&(names_off as u64).to_le_bytes());

        for (i, (no, off, len, crc)) in entries.iter().enumerate() {
            let p = table_start + i * TABLE_ENTRY;
            out[p..p + 4].copy_from_slice(&no.to_le_bytes());
            out[p + 4..p + 8].copy_from_slice(&off.to_le_bytes());
            out[p + 8..p + 12].copy_from_slice(&len.to_le_bytes());
            out[p + 12..p + 16].copy_from_slice(&crc.to_le_bytes());
        }
        out
    }

    pub fn from_bytes(b: &[u8]) -> Result<Container, OcError> {
        if b.len() < HEADER_SIZE as usize {
            return Err(OcError::TooShort);
        }
        if b[0..8] != MAGIC {
            return Err(OcError::BadMagic);
        }
        let ver = u16::from_le_bytes([b[8], b[9]]);
        if ver != VERSION {
            return Err(OcError::UnsupportedVersion(ver));
        }
        let flags = u32::from_le_bytes([b[12], b[13], b[14], b[15]]);
        let count = u32::from_le_bytes([b[16], b[17], b[18], b[19]]) as usize;
        let table_off = u32::from_le_bytes([b[20], b[21], b[22], b[23]]) as usize;
        // name-blob offset lives in the header's 8-byte reserved field
        let names_off = u64::from_le_bytes([
            b[24], b[25], b[26], b[27], b[28], b[29], b[30], b[31],
        ]) as usize;

        if count > 4096 || table_off + count * TABLE_ENTRY > b.len() || names_off > b.len() {
            return Err(OcError::BadTable);
        }

        let mut c = Container { flags, sections: BTreeMap::new() };
        for i in 0..count {
            let p = table_off + i * TABLE_ENTRY;
            let name_off = u32::from_le_bytes([b[p], b[p + 1], b[p + 2], b[p + 3]]) as usize;
            let off = u32::from_le_bytes([b[p + 4], b[p + 5], b[p + 6], b[p + 7]]) as usize;
            let len = u32::from_le_bytes([b[p + 8], b[p + 9], b[p + 10], b[p + 11]]) as usize;
            let crc = u32::from_le_bytes([b[p + 12], b[p + 13], b[p + 14], b[p + 15]]);

            // name lives in the trailing name blob
            let nb = &b[names_off..];
            if name_off >= nb.len() {
                return Err(OcError::BadTable);
            }
            let end = nb[name_off..].iter().position(|&x| x == 0).unwrap_or(0) + name_off;
            let name = String::from_utf8_lossy(&nb[name_off..end]).to_string();

            if off + len > b.len() {
                return Err(OcError::BadTable);
            }
            let data = &b[off..off + len];
            if crc32(data) != crc {
                return Err(OcError::Corrupt(name));
            }
            c.sections.insert(name, data.to_vec());
        }
        Ok(c)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_all_languages() {
        for (lang, src) in [
            (Lang::Cu, "extern \"C\" __global__ void k(float*p){p[0]=1.f;}\n"),
            (Lang::C, "void k(float *p){p[0]=1.0f;}\n"),
            (Lang::Cpp, "extern \"C\" void k(float*p){p[0]=1.f;}\n"),
            (Lang::Rust, "#[oc::kernel] fn k(p: &mut [f32]) { p[0] = 1.0; }\n"),
            (Lang::Python, "@oc.kernel\ndef k(p): p[0] = 1.0\n"),
            (Lang::Otx, ".otx 1\n.arch sm_80\n.entry k\n---\nret\n"),
        ] {
            let mut c = Container::new();
            c.pack_source("k", lang, src.as_bytes());
            let bytes = c.to_bytes();
            assert_eq!(&bytes[0..8], &MAGIC);
            let back = Container::from_bytes(&bytes).expect("parse");
            assert_eq!(back.get(lang.section()).unwrap(), src.as_bytes());
            let man = String::from_utf8_lossy(back.get(".manifest").unwrap()).to_string();
            assert!(man.contains(&format!("\"language\": \"{}\"", lang.as_str())));
        }
    }

    #[test]
    fn corruption_is_detected() {
        // BUGFIX: the old version of this test used `pack_source`, which adds
        // TWO sections (.manifest + .src). The comment claimed it corrupted
        // "the first payload byte at header(32) + one table entry(16) = 48",
        // but with two sections the table is 32 bytes, so byte 48 is actually
        // inside the second table entry, not the payload. The test still
        // passed (corrupting the table is also detected) but it was testing
        // table-integrity, not CRC-32 detection as advertised.
        //
        // Use a single-section container so the math actually matches the
        // comment, and corrupt a real payload byte so the CRC-32 path is
        // exercised.
        let mut c = Container::new();
        c.insert(".src", b"hello kernel".to_vec());
        let mut bytes = c.to_bytes();
        // header(32) + one table entry(16) = 48 = first payload byte
        assert!(bytes.len() > 48, "container too small to corrupt");
        bytes[48] ^= 0xFF;
        assert!(Container::from_bytes(&bytes).is_err(),
            "corruption of a payload byte must be detected by CRC-32");
    }

    #[test]
    fn crc32_known_vector() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }
}
