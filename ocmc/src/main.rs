//! ocmc — OpenCUDA `.oc` toolchain CLI.
//!
//! usage:
//!   ocmc pack <source> [-o out.oc]   pack .cu/.c/.cpp/.rs/.py/.bc/.ll into .oc
//!   ocmc inspect <file.oc>           list sections, CRC status and manifest
//!   ocmc langs                       list accepted source languages

use ocmc::{Container, Lang};
use std::path::Path;
use std::process::exit;

fn usage() -> ! {
    eprintln!(
        "ocmc — OpenCUDA .oc toolchain\n\n\
         usage:\n  \
         ocmc pack <source> [-o out.oc]\n  \
         ocmc put <out.oc> <section>=<path> [...]\n  \
         ocmc inspect <file.oc>\n  \
         ocmc langs\n"
    );
    exit(2);
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.is_empty() {
        usage();
    }
    match a[0].as_str() {
        "pack" => {
            let src = a.get(1).unwrap_or_else(|| usage());
            let out = if a.len() > 3 && a[2] == "-o" {
                a[3].clone()
            } else {
                Path::new(src).with_extension("oc").to_string_lossy().to_string()
            };
            let ext = Path::new(src).extension().and_then(|e| e.to_str()).unwrap_or("");
            let lang = match Lang::from_extension(ext) {
                Some(l) => l,
                None => {
                    eprintln!("ocmc: unsupported source extension '{}'", ext);
                    eprintln!("      accepted: cu c cpp cc cxx rs py bc ll");
                    exit(1);
                }
            };
            let bytes = std::fs::read(src).unwrap_or_else(|e| {
                eprintln!("ocmc: cannot read {src}: {e}");
                exit(1);
            });
            let name = Path::new(src).file_stem().unwrap_or_default().to_string_lossy().to_string();
            let mut c = Container::new();
            c.pack_source(&name, lang, &bytes);
            let packed = c.to_bytes();
            std::fs::write(&out, &packed).unwrap_or_else(|e| {
                eprintln!("ocmc: cannot write {out}: {e}");
                exit(1);
            });
            println!(
                "packed {} ({}, {} bytes source) -> {} ({} bytes container)",
                src,
                lang.as_str(),
                bytes.len(),
                out,
                packed.len()
            );
            println!("  backend for {}: {}", lang.as_str(), lang.backend());
        }
        "put" => {
            // ocmc put out.oc .ptx=file.ptx [.cubin=file.cubin ...]
            let out = a.get(1).unwrap_or_else(|| usage());
            let mut c = match std::fs::read(out) {
                Ok(b) => Container::from_bytes(&b).unwrap_or_else(|e| {
                    eprintln!("ocmc: {out}: {e}");
                    exit(1);
                }),
                Err(_) => Container::new(),
            };
            for spec in &a[2..] {
                let (sec, path) = match spec.split_once('=') {
                    Some(v) => v,
                    None => { eprintln!("ocmc: expected section=path, got '{spec}'"); exit(1); }
                };
                let data = std::fs::read(path).unwrap_or_else(|e| {
                    eprintln!("ocmc: cannot read {path}: {e}");
                    exit(1);
                });
                c.insert(sec, data);
                println!("put {:<9} <- {} ({} bytes)", sec, path, std::fs::metadata(path).map(|m| m.len()).unwrap_or(0));
            }
            std::fs::write(out, c.to_bytes()).unwrap_or_else(|e| {
                eprintln!("ocmc: cannot write {out}: {e}");
                exit(1);
            });
            println!("wrote {out}");
        }
        "inspect" => {
            let f = a.get(1).unwrap_or_else(|| usage());
            let bytes = std::fs::read(f).unwrap_or_else(|e| {
                eprintln!("ocmc: cannot read {f}: {e}");
                exit(1);
            });
            let c = Container::from_bytes(&bytes).unwrap_or_else(|e| {
                eprintln!("ocmc: {f}: {e}");
                exit(1);
            });
            println!("{}: valid .oc v{}, flags=0x{:x}", f, ocmc::VERSION, c.flags);
            for (k, v) in &c.sections {
                println!("  {:<10} {:>8} bytes  crc32=0x{:08x}", k, v.len(), ocmc::crc32(v));
            }
            if let Some(m) = c.get(".manifest") {
                println!("\nmanifest:\n{}", String::from_utf8_lossy(m));
            }
        }
        "langs" => {
            for (ext, lang) in [
                ("cu", Lang::Cu),
                ("c", Lang::C),
                ("cpp", Lang::Cpp),
                ("rs", Lang::Rust),
                ("py", Lang::Python),
                ("bc/ll", Lang::Ir),
            ] {
                println!("  {:<6} -> {:<7} section={:<6} backend={}", ext, lang.as_str(), lang.section(), lang.backend());
            }
        }
        _ => usage(),
    }
}
