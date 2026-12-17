//! ocgen CLI — `.otx` source of record, PTX as an optional backend.
//!
//!   ocgen otx vadd                     emit .otx text (our own format)
//!   ocgen otx scale
//!   ocgen compile in.otx [-o out.ptx]  .otx -> PTX (NVIDIA backend)
//!   ocgen ptx vadd [-a sm_80] [-o f]   direct PTX template (legacy path)
//!   ocgen list
//!
//! No nvcc, no clang, no LLVM, no crates.

use ocgen::otx;
use ocgen::Ptx;
use std::process::exit;

fn usage() -> ! {
    eprintln!(
        "ocgen — OpenCUDA code generator (pure Rust, zero dependencies)\n\n\
         usage:\n  \
         ocgen otx vadd|scale|persist|persistb  emit .otx\n  \
         ocgen compile <in.otx> [-o out.ptx]  .otx -> PTX\n  \
         ocgen cu <in.cu> [-o out.ptx] [--otx out.otx]   .cu -> PTX/.otx\n  \
         ocgen ptx vadd|scale [-a ARCH] [-o FILE] [-n ENTRY]\n  \
         ocgen list\n"
    );
    exit(2);
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.is_empty() {
        usage();
    }
    match a[0].as_str() {
        "list" => {
            println!("OTX   (native, ours)   otx vadd | otx scale");
            println!("PTX   (NVIDIA backend)  ptx vadd | ptx scale | compile <file.otx>");
            println!("arch    default sm_80   (use -a sm_35 for Kepler)");
        }
        "otx" => {
            let which = a.get(1).map(|s| s.as_str()).unwrap_or_else(|| usage());
            let text = match which {
                "vadd" => otx::VADD_OTX,
                "scale" => otx::SCALE_OTX,
                "persist" => otx::PERSIST_OTX,
                "persistb" => otx::PERSISTB_OTX,
                _ => usage(),
            };
            print!("{text}");
        }
        // `ocgen layout <file.cu>` - print the struct layouts this frontend computes, so they can be compared with
        // `offsetof` from the same header. A guessed offset compiles cleanly and reads the wrong number, so this
        // dump exists to be checked, not to be trusted.
        "layout" => {
            let path = a.get(1).map(|s| s.as_str()).unwrap_or_else(|| usage());
            let src = match std::fs::read_to_string(path) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("ocgen: {path}: {e}");
                    std::process::exit(2);
                }
            };
            match ocgen::cu::layout_report(&src) {
                Ok(lines) => {
                    for l in lines {
                        println!("{l}");
                    }
                }
                Err(e) => {
                    eprintln!("ocgen: {e}");
                    std::process::exit(1);
                }
            }
        }
        "disasm" => {
            // B2 gate: decode what we support, re-encode it, and COUNT what we do not rather than skipping it.
            // A disassembler that silently ignores instructions it cannot read is worse than none: it makes an
            // incomplete encoder look complete.
            let path = a.get(1).unwrap_or_else(|| usage());
            if path == "--vectors" {
                // the two vendor words recorded in spec/oc-0016 §7, plus the operand-free formats
                let vectors: [(u64, &str); 5] = [
                    (0x741f_c000_001f_c01a, "MOV32I R6, 0x3f800000"),
                    (0x7400_0000_021f_c00e, "MOV32I R3, 0x4"),
                    (ocgen::sass::EXIT, "EXIT"),
                    (ocgen::sass::NOP, "NOP"),
                    (ocgen::sass::s2r(2, 0x21), "S2R R2, SR_TID.X"),
                ];
                let mut ok = 0;
                for (w, label) in vectors {
                    match ocgen::sass::decode(w) {
                        Some(i) => {
                            let same = ocgen::sass::encode(&i) == w;
                            println!("{:016x}  {:<24} decoded -> {:?}  re-encoded {}",
                                     w, label, i, if same { "IDENTICAL" } else { "DIFFERS (bug)" });
                            if same { ok += 1; }
                        }
                        None => println!("{w:016x}  {label:<24} NOT DECODED (a hole in the encoder)"),
                    }
                }
                if ok == vectors.len() {
                    println!("PASS: {ok}/{} vectors decode and re-encode byte-identically", vectors.len());
                    return;
                }
                eprintln!("FAIL: only {ok}/{} vectors round-trip", vectors.len());
                exit(1);
            }
            let bytes = std::fs::read(path).unwrap_or_else(|e| {
                eprintln!("ocgen: cannot read {path}: {e}");
                exit(1);
            });
            // minimal ELF read: section headers only, enough to find .text.* and their payloads
            if bytes.len() < 64 || &bytes[0..4] != b"\x7fELF" {
                eprintln!("ocgen: {path} is not an ELF cubin");
                exit(2);
            }
            let u16at = |o: usize| u16::from_le_bytes([bytes[o], bytes[o + 1]]) as usize;
            let u32at = |o: usize| u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]) as usize;
            let u64at = |o: usize| {
                let mut b = [0u8; 8];
                b.copy_from_slice(&bytes[o..o + 8]);
                u64::from_le_bytes(b)
            };
            // REFUSE other architectures rather than misreading them. Kepler instructions are 8 bytes and sm_80
            // instructions are 16: scanning an sm_80 section in 8-byte steps would "decode" nothing and report a
            // tidy 0 % success, which reads as "we support nothing" when the truth is "we are reading it wrongly".
            let eflags = u32at(0x30);
            // e_flags is (sm << 16) | 0x0500 | sm - the low half is NOT the arch, and reading it that way gave
            // "sm_1360" for an sm_80 cubin and refused an sm_35 one it should have accepted.
            let sm = (eflags >> 16) & 0xffff;
            if sm != 35 {
                eprintln!("ocgen: {path} is sm_{sm}; this decoder implements sm_35 (Kepler) only");
                exit(3);
            }
            let shoff = u64at(0x28) as usize;
            let (shnum, shstrndx) = (u16at(0x3c), u16at(0x3e));
            if shoff == 0 || shnum == 0 {
                eprintln!("ocgen: {path} has no section headers; nothing to decode");
                exit(2);
            }
            let strtab_at = u64at(shoff + shstrndx * 64 + 24) as usize;
            let mut total = ocgen::sass::Scan::default();
            let mut sections = 0;
            for i in 0..shnum {
                let h = shoff + i * 64;
                let name_off = u32at(h);
                let off = u64at(h + 24) as usize;
                let size = u64at(h + 32) as usize;
                let mut end = strtab_at + name_off;
                while end < bytes.len() && bytes[end] != 0 {
                    end += 1;
                }
                let name = String::from_utf8_lossy(&bytes[strtab_at + name_off..end]).to_string();
                if !name.starts_with(".text.") || size == 0 {
                    continue;
                }
                sections += 1;
                let s = ocgen::sass::Scan::of_bytes(&bytes[off..(off + size).min(bytes.len())]);
                println!("  {:<28} {:>6} words  decoded {:>4}  unknown {:>4}  mismatched {}",
                         &name[..name.len().min(28)], s.total, s.decoded, s.unknown, s.mismatched);
                total.total += s.total;
                total.decoded += s.decoded;
                total.unknown += s.unknown;
                total.mismatched += s.mismatched;
            }
            if sections == 0 {
                eprintln!("ocgen: {path} has no non-empty .text section; decode nothing, claim nothing");
                exit(2);
            }
            println!("  total {} words: {}/{} decoded, {} unknown, {} mismatched",
                     total.total, total.decoded, total.total, total.unknown, total.mismatched);
            if total.mismatched > 0 {
                eprintln!("FAIL: {} instructions decoded but did not re-encode identically", total.mismatched);
                exit(1);
            }
            println!("PASS: every decoded instruction re-encodes byte-identically; {} were not attempted",
                     total.unknown);
        }
        "compile" => {
            let src = a.get(1).unwrap_or_else(|| usage());
            let out = a.iter().position(|s| s == "-o").and_then(|i| a.get(i + 1)).cloned();
            let arch = a.iter().position(|s| s == "-a").and_then(|i| a.get(i + 1)).cloned();
            let text = std::fs::read_to_string(src).unwrap_or_else(|e| {
                eprintln!("ocgen: cannot read {src}: {e}");
                exit(1);
            });
            let mut prog = match otx::parse(&text) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("ocgen: {src}: {e}");
                    exit(1);
                }
            };
            if let Some(ar) = arch {
                prog.arch = ar;
            }
            let ptx = otx::to_ptx(&prog);
            match out {
                Some(path) => {
                    std::fs::write(&path, ptx.as_bytes()).unwrap_or_else(|e| {
                        eprintln!("ocgen: cannot write {path}: {e}");
                        exit(1);
                    });
                    println!(
                        "ocgen: {src} -> {path} ({} bytes, entry={}, target={})",
                        ptx.len(),
                        prog.entry,
                        prog.arch
                    );
                }
                None => print!("{ptx}"),
            }
        }
        "cu" => {
            let src = a.get(1).unwrap_or_else(|| usage());
            let out = a.iter().position(|s| s == "-o").and_then(|i| a.get(i + 1)).cloned();
            let otx_out = a.iter().position(|s| s == "--otx").and_then(|i| a.get(i + 1)).cloned();
            let arch = a.iter().position(|s| s == "-a").and_then(|i| a.get(i + 1)).cloned();
            let text = std::fs::read_to_string(src).unwrap_or_else(|e| {
                eprintln!("ocgen: cannot read {src}: {e}");
                exit(1);
            });
            let mut prog = match ocgen::cu::compile(&text) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("ocgen: {src}: {e}");
                    exit(1);
                }
            };
            if let Some(ar) = arch {
                prog.arch = ar;
            }
            if let Some(path) = otx_out {
                std::fs::write(&path, ocgen::otx::to_otx(&prog).as_bytes()).unwrap_or_else(|e| {
                    eprintln!("ocgen: cannot write {path}: {e}");
                    exit(1);
                });
                println!("ocgen: {src} -> {path} (.otx)");
            }
            let ptx = ocgen::otx::to_ptx(&prog);
            match out {
                Some(path) => {
                    std::fs::write(&path, ptx.as_bytes()).unwrap_or_else(|e| {
                        eprintln!("ocgen: cannot write {path}: {e}");
                        exit(1);
                    });
                    println!(
                        "ocgen: {src} -> {path} ({} bytes, entry={}, target={})",
                        ptx.len(),
                        prog.entry,
                        prog.arch
                    );
                }
                None => print!("{ptx}"),
            }
        }
        "ptx" => {
            let which = a.get(1).map(|s| s.as_str()).unwrap_or_else(|| usage());
            let arch = a.iter().position(|s| s == "-a").and_then(|i| a.get(i + 1)).cloned()
                .unwrap_or_else(|| "sm_80".into());
            let entry = a.iter().position(|s| s == "-n").and_then(|i| a.get(i + 1)).cloned();
            let out = a.iter().position(|s| s == "-o").and_then(|i| a.get(i + 1)).cloned();
            let (text, name) = match which {
                "vadd" => (Ptx::vadd(&arch, entry.as_deref().unwrap_or("vadd")), entry.unwrap_or_else(|| "vadd".into())),
                "scale" => (Ptx::scale(&arch, entry.as_deref().unwrap_or("scale")), entry.unwrap_or_else(|| "scale".into())),
                _ => usage(),
            };
            match out {
                Some(p) => {
                    std::fs::write(&p, text.as_bytes()).unwrap();
                    println!("ocgen: wrote {p} ({} bytes, entry={name}, target={arch})", text.len());
                }
                None => print!("{text}"),
            }
        }
        _ => usage(),
    }
}
