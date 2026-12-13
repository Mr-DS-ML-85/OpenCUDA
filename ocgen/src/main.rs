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
