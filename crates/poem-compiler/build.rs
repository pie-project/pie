//! Compile-time `.poem` kernel catalog generator (v6).
//!
//! Evaluates `kernels/patterns/*.poem` and `kernels/<backend>/**/*.poem`
//! during `cargo build`, embeds device kernel sources (`.cu`, `.hip`, `.metal`,
//! `.slang`, `.wgsl`, `.csl`), and emits `OUT_DIR/builtin_kernels.rs` with
//! static `PatternSpec` and `KernelSpec` tables — zero `.star`, zero `.piepack`,
//! zero Starlark dependency on `wasm32`.

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use poem_ir::{KernelSpec, PatternSpec};

const PATTERN_FILES: &[&str] = &[
    "norm.poem",
    "elemwise.poem",
    "hc.poem",
    "linear.poem",
    "moe.poem",
    "attn.poem",
    "ssm.poem",
];

const BACKENDS: &[&str] = &["cuda", "rocm", "metal", "vulkan", "wgpu", "cerebras", "xla"];

const SOURCE_EXTS: &[&str] = &["cu", "cuh", "hip", "h", "metal", "slang", "wgsl", "csl"];

fn walk_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
    paths.sort();
    for p in paths {
        if p.is_dir() {
            walk_files(&p, out);
        } else {
            out.push(p);
        }
    }
}

fn collect_libs(models_lib_dir: &Path) -> Vec<(String, String)> {
    let mut libs = Vec::new();
    let Ok(entries) = fs::read_dir(models_lib_dir) else {
        return libs;
    };
    let mut paths: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("poem"))
        .collect();
    paths.sort();
    for path in paths {
        println!("cargo:rerun-if-changed={}", path.display());
        let name = path.file_name().unwrap().to_string_lossy();
        let src = fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        libs.push((format!("//lib/{name}"), src));
    }
    libs
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let workspace_root = manifest_dir
        .parent()
        .and_then(Path::parent)
        .expect("crates/poem-compiler lives two levels below workspace root");
    let kernels_dir = workspace_root.join("kernels");
    let patterns_dir = kernels_dir.join("patterns");
    let models_lib_dir = workspace_root.join("models/lib");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    let kernels_canon = fs::canonicalize(&kernels_dir).unwrap_or_else(|_| kernels_dir.clone());
    println!("cargo:rerun-if-changed={}", kernels_dir.display());
    println!("cargo:rerun-if-changed={}", patterns_dir.display());
    println!("cargo:rerun-if-changed=build.rs");

    let libs_owned = collect_libs(&models_lib_dir);
    let lib_refs: Vec<(&str, &str)> = libs_owned
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();

    // 1. Evaluate all shared `kernels/patterns/*.poem` files.
    let mut patterns: Vec<PatternSpec> = Vec::new();
    for file in PATTERN_FILES {
        let path = patterns_dir.join(file);
        println!("cargo:rerun-if-changed={}", path.display());
        let src = fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        let mut evaluated = poem::star::pattern::eval_pattern_source(file, &src, &lib_refs)
            .unwrap_or_else(|e| panic!("failed to evaluate {}: {e}", path.display()));
        patterns.append(&mut evaluated);
    }

    let mut seen_pats = BTreeSet::new();
    for p in &patterns {
        assert!(
            seen_pats.insert((p.symbol.as_str(), p.form.as_str())),
            "duplicate pattern_def for ({:?}, {:?})",
            p.symbol,
            p.form
        );
    }

    // 2. Evaluate all backend `kernels/<backend>/**/*.poem` manifests and collect
    //    only the kernel source assets referenced by `.poem` manifests (plus
    //    `kernels/<backend>/include/` headers) so `poem-compiler` stays lean on
    //    all targets including `wasm32`.
    let mut backend_specs: BTreeMap<&str, Vec<KernelSpec>> = BTreeMap::new();
    let mut embedded_sources: BTreeMap<String, PathBuf> = BTreeMap::new();
    for &target in BACKENDS {
        let target_dir = kernels_dir.join(target);
        println!("cargo:rerun-if-changed={}", target_dir.display());
        let mut all_files = Vec::new();
        walk_files(&target_dir, &mut all_files);

        let mut specs_for_target: Vec<KernelSpec> = Vec::new();
        let mut spec_idx: BTreeMap<(String, String), usize> = BTreeMap::new();

        for path in all_files {
            let rel = path
                .strip_prefix(&kernels_dir)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/");
            let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("");
            if ext == "poem" {
                println!("cargo:rerun-if-changed={}", path.display());
                let src = fs::read_to_string(&path)
                    .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
                let parent_dir = path.parent().unwrap_or(&target_dir);
                // Discover referenced kernel source files (inline `source = "..."` or
                // variable-bound `"foo.metal"` / `"../bar.csl"` paths) for embedding + impl_hash.
                let mut ref_sources: Vec<(String, PathBuf)> = Vec::new();
                for chunk in src.split('"').skip(1).step_by(2) {
                    let sref = chunk;
                    let has_ext = SOURCE_EXTS
                        .iter()
                        .any(|ext| sref.ends_with(&format!(".{ext}")));
                    if !has_ext {
                        continue;
                    }
                    let candidate = if kernels_dir.join(sref).is_file() {
                        Some(kernels_dir.join(sref))
                    } else if parent_dir.join(sref).is_file() {
                        Some(parent_dir.join(sref))
                    } else if target_dir.join(sref).is_file() {
                        Some(target_dir.join(sref))
                    } else {
                        None
                    };
                    if let Some(raw_src) = candidate {
                        let abs_src = fs::canonicalize(&raw_src).unwrap_or(raw_src);
                        if let Ok(stripped) = abs_src.strip_prefix(&kernels_canon) {
                            let rel_src = stripped.to_string_lossy().replace('\\', "/");
                            println!("cargo:rerun-if-changed={}", abs_src.display());
                            embedded_sources
                                .entry(rel_src.clone())
                                .or_insert_with(|| abs_src.clone());
                            ref_sources.push((rel_src, abs_src));
                        }
                    }
                }
                ref_sources.sort();
                ref_sources.dedup();
                let mut src_hasher = blake3::Hasher::new();
                src_hasher.update(src.as_bytes());
                for (rel_src, abs_src) in &ref_sources {
                    src_hasher.update(rel_src.as_bytes());
                    src_hasher.update(&fs::read(abs_src).unwrap_or_default());
                }
                let manifest_digest = *src_hasher.finalize().as_bytes();

                let evaluated = poem::star::pattern::eval_manifest_source(&rel, &src, &lib_refs)
                    .unwrap_or_else(|e| panic!("failed to evaluate {rel}: {e}"));
                for mut s in evaluated {
                    if s.symbol.starts_with("fused.") {
                        assert!(
                            seen_pats.contains(&(s.symbol.as_str(), s.form.as_str()))
                                || seen_pats.contains(&(s.symbol.as_str(), "")),
                            "{rel} references unknown pattern ({:?}, {:?})",
                            s.symbol,
                            s.form
                        );
                    }
                    let mut h = blake3::Hasher::new();
                    h.update(&s.impl_hash);
                    h.update(&manifest_digest);
                    s.impl_hash = *h.finalize().as_bytes();
                    let key = (s.symbol.clone(), s.form.clone());
                    if let Some(&idx) = spec_idx.get(&key) {
                        specs_for_target[idx] = s;
                    } else {
                        spec_idx.insert(key, specs_for_target.len());
                        specs_for_target.push(s);
                    }
                }
            } else if rel.contains("/include/") && SOURCE_EXTS.contains(&ext) {
                println!("cargo:rerun-if-changed={}", path.display());
                embedded_sources.entry(rel).or_insert(path);
            }
        }
        backend_specs.insert(target, specs_for_target);
    }

    // 3. Emit pre-compiled static tables into `OUT_DIR`.
    let pat_bytes = rmp_serde::to_vec_named(&patterns).expect("encode builtin patterns");
    fs::write(out_dir.join("builtin_patterns.bin"), &pat_bytes)
        .expect("write builtin_patterns.bin");

    let mut generated = String::from(
        "// Auto-generated by crates/poem-compiler/build.rs from kernels/**/*.poem.\n\
         // Do not edit by hand.\n\n\
         pub(crate) const BUILTIN_PATTERNS_BYTES: &[u8] = include_bytes!(concat!(env!(\"OUT_DIR\"), \"/builtin_patterns.bin\"));\n\n",
    );

    generated.push_str(
        "#[cfg(not(target_arch = \"wasm32\"))]\npub(crate) const BUILTIN_MODEL_LIBS: &[(&str, &str)] = &[\n",
    );
    for (name, src) in &libs_owned {
        generated.push_str(&format!("    ({name:?}, {src:?}),\n"));
    }
    generated.push_str("];\n\n");

    generated.push_str("pub(crate) const BUILTIN_KERNEL_SOURCES: &[(&str, &str)] = &[\n");
    for (rel, path) in &embedded_sources {
        let abs = path.to_string_lossy();
        if rel.starts_with("wgpu/") || rel.starts_with("include/") {
            generated.push_str(&format!("    ({rel:?}, include_str!({abs:?})),\n"));
        } else {
            generated.push_str(&format!(
                "    #[cfg(not(target_arch = \"wasm32\"))]\n    ({rel:?}, include_str!({abs:?})),\n"
            ));
        }
    }
    generated.push_str("];\n\n");

    for (&target, specs) in &backend_specs {
        let fname = format!("builtin_specs_{target}.bin");
        let bytes = rmp_serde::to_vec_named(specs).expect("encode builtin specs");
        fs::write(out_dir.join(&fname), &bytes).expect("write builtin specs");
        let upper = target.to_ascii_uppercase();
        generated.push_str(&format!(
            "pub(crate) const BUILTIN_SPECS_{upper}_BYTES: &[u8] = include_bytes!(concat!(env!(\"OUT_DIR\"), \"/{fname}\"));\n"
        ));
    }

    fs::write(out_dir.join("builtin_kernels.rs"), generated).expect("write builtin_kernels.rs");
}
