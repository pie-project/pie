//! The fingerprint of the code that emits a fire's program (this crate's
//! lowering sources): a traced fire's record (`Device::trace_record`)
//! holds while it is unchanged, whatever else of pie changes.

use std::path::{Path, PathBuf};

fn sources(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            sources(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

fn fnv_tree(root: &Path) -> u64 {
    let mut files = Vec::new();
    sources(root, &mut files);
    files.sort();
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |bytes: &[u8]| {
        for &b in bytes {
            hash = (hash ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for file in &files {
        let rel = file.strip_prefix(root).unwrap_or(file);
        eat(rel.to_string_lossy().as_bytes());
        eat(&std::fs::read(file).unwrap_or_default());
    }
    hash
}

fn main() {
    let here = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("cargo states it"));
    let src_root = here.join("src");
    let stablehlo_root = src_root.join("lower/stablehlo");
    println!("cargo:rerun-if-changed={}", src_root.display());
    println!("cargo:rerun-if-changed={}", stablehlo_root.display());
    let full = fnv_tree(&src_root);
    let stablehlo = fnv_tree(&stablehlo_root);
    println!("cargo:rustc-env=XLA_LOWERING_FINGERPRINT={full:016x}");
    println!("cargo:rustc-env=XLA_STABLEHLO_SOURCE_FINGERPRINT={stablehlo:016x}");
}
