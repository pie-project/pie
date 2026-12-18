//! Compile-time static `.poem` kernel catalog + native `$PIE_HOME/kernels/` overlay (v6).
//!
//! Each backend's `kernels/<backend>/**/*.poem` manifests (both `pattern_def`
//! fusion rules and `kernel`/`optim` specs) are evaluated at `cargo build` time
//! by `build.rs` and linked directly into the binary with zero `.star`, zero
//! `.piepack`, and zero Starlark runtime on `wasm32`.
//! On native targets, user drop-ins under `$PIE_HOME/kernels/<target>/` are
//! parsed once at startup and overlaid on top (restart-only activation; no file-watcher).

#[cfg(all(feature = "star", not(target_arch = "wasm32")))]
use std::collections::BTreeMap;
use std::sync::LazyLock;

use poem_ir::{KernelSpec, PatternSpec};

use crate::fuse::select::CompiledCatalog;

mod generated {
    include!(concat!(env!("OUT_DIR"), "/builtin_kernels.rs"));
}

static PATTERNS_CUDA: LazyLock<Vec<PatternSpec>> = LazyLock::new(|| {
    rmp_serde::from_slice(generated::BUILTIN_PATTERNS_CUDA_BYTES).expect("cuda patterns")
});
static PATTERNS_ROCM: LazyLock<Vec<PatternSpec>> = LazyLock::new(|| {
    rmp_serde::from_slice(generated::BUILTIN_PATTERNS_ROCM_BYTES).expect("rocm patterns")
});
static PATTERNS_METAL: LazyLock<Vec<PatternSpec>> = LazyLock::new(|| {
    rmp_serde::from_slice(generated::BUILTIN_PATTERNS_METAL_BYTES).expect("metal patterns")
});
static PATTERNS_VULKAN: LazyLock<Vec<PatternSpec>> = LazyLock::new(|| {
    rmp_serde::from_slice(generated::BUILTIN_PATTERNS_VULKAN_BYTES).expect("vulkan patterns")
});
static PATTERNS_WGPU: LazyLock<Vec<PatternSpec>> = LazyLock::new(|| {
    rmp_serde::from_slice(generated::BUILTIN_PATTERNS_WGPU_BYTES).expect("wgpu patterns")
});
static PATTERNS_CEREBRAS: LazyLock<Vec<PatternSpec>> = LazyLock::new(|| {
    rmp_serde::from_slice(generated::BUILTIN_PATTERNS_CEREBRAS_BYTES).expect("cerebras patterns")
});
static PATTERNS_XLA: LazyLock<Vec<PatternSpec>> = LazyLock::new(|| {
    rmp_serde::from_slice(generated::BUILTIN_PATTERNS_XLA_BYTES).expect("xla patterns")
});
/// The retired fusion patterns the compiler's tests still fold by
/// (`fixtures/retired_patterns.poem`), read and evaluated against the
/// checkout's `models/lib` on first use. No backend ships them.
#[cfg(all(feature = "star", any(test, feature = "test-support")))]
static PATTERNS_RETIRED: LazyLock<Vec<PatternSpec>> = LazyLock::new(|| {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/fixtures/retired_patterns.poem"
    );
    let src = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let library = crate::catalog::read_library(crate::catalog::models_dir())
        .unwrap_or_else(|e| panic!("{e}"));
    let libs: Vec<(&str, &str)> = library
        .iter()
        .map(|(name, text)| (name.as_str(), text.as_str()))
        .collect();
    poem::star::pattern::eval_pattern_source("fixtures/retired_patterns.poem", &src, &libs)
        .unwrap_or_else(|e| panic!("evaluate {path}: {e:#}"))
});

static SPECS_CUDA: LazyLock<Vec<KernelSpec>> = LazyLock::new(|| {
    rmp_serde::from_slice(generated::BUILTIN_SPECS_CUDA_BYTES).expect("cuda specs")
});
static SPECS_ROCM: LazyLock<Vec<KernelSpec>> = LazyLock::new(|| {
    rmp_serde::from_slice(generated::BUILTIN_SPECS_ROCM_BYTES).expect("rocm specs")
});
static SPECS_METAL: LazyLock<Vec<KernelSpec>> = LazyLock::new(|| {
    rmp_serde::from_slice(generated::BUILTIN_SPECS_METAL_BYTES).expect("metal specs")
});
static SPECS_VULKAN: LazyLock<Vec<KernelSpec>> = LazyLock::new(|| {
    rmp_serde::from_slice(generated::BUILTIN_SPECS_VULKAN_BYTES).expect("vulkan specs")
});
static SPECS_WGPU: LazyLock<Vec<KernelSpec>> = LazyLock::new(|| {
    rmp_serde::from_slice(generated::BUILTIN_SPECS_WGPU_BYTES).expect("wgpu specs")
});
static SPECS_CEREBRAS: LazyLock<Vec<KernelSpec>> = LazyLock::new(|| {
    rmp_serde::from_slice(generated::BUILTIN_SPECS_CEREBRAS_BYTES).expect("cerebras specs")
});
static SPECS_XLA: LazyLock<Vec<KernelSpec>> =
    LazyLock::new(|| rmp_serde::from_slice(generated::BUILTIN_SPECS_XLA_BYTES).expect("xla specs"));

/// Looks up an embedded kernel source asset (e.g. `"cuda/elemwise/norm_k1.cu"`).
#[must_use]
pub fn builtin_kernel_source(rel_path: &str) -> Option<&'static str> {
    generated::BUILTIN_KERNEL_SOURCES
        .iter()
        .find(|(k, _)| *k == rel_path)
        .map(|(_, v)| *v)
}

/// Global explicit kernel overlay directory configured by the host process
/// (`config.toml` `[engine] kernels_dir` or `pie-tune --kernels-dir`).
///
/// Pie never reads `PIE_HOME` or any implicit home directory for kernel overlays.
#[cfg(not(target_arch = "wasm32"))]
static KERNEL_OVERLAY_DIR: std::sync::RwLock<Option<std::path::PathBuf>> =
    std::sync::RwLock::new(None);

/// Configures (or clears) the explicit user kernel overlay directory for this process.
pub fn set_kernel_overlay_dir(dir: Option<std::path::PathBuf>) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let mut slot = KERNEL_OVERLAY_DIR
            .write()
            .expect("kernel overlay lock poisoned");
        *slot = dir;
    }
    #[cfg(target_arch = "wasm32")]
    let _ = dir;
}

/// Returns the explicit user kernel overlay directory configured for this process, if any.
#[must_use]
pub fn kernel_overlay_dir() -> Option<std::path::PathBuf> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        KERNEL_OVERLAY_DIR
            .read()
            .expect("kernel overlay lock poisoned")
            .clone()
    }
    #[cfg(target_arch = "wasm32")]
    {
        None
    }
}

/// Reads a user-overlaid kernel source file from `<kernels_dir>/<rel_path>`
/// when an explicit kernel overlay directory is configured (returns `None` on
/// `wasm32` or if unconfigured / absent).
#[must_use]
pub fn read_user_kernel_source(rel_path: &str) -> Option<String> {
    #[cfg(target_arch = "wasm32")]
    {
        let _ = rel_path;
        None
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let root = kernel_overlay_dir()?;
        std::fs::read_to_string(root.join(rel_path)).ok()
    }
}

/// All built-in algebraic [`PatternSpec`]s for `target` (`"cuda"`, `"rocm"`,
/// `"metal"`, `"vulkan"`, `"wgpu"`, `"cerebras"`, `"xla"`, plus `"gpu"` alias -> `"vulkan"`).
#[must_use]
pub fn builtin_patterns(target: &str) -> &'static [PatternSpec] {
    match target {
        "cuda" => &PATTERNS_CUDA,
        "rocm" => &PATTERNS_ROCM,
        "metal" => &PATTERNS_METAL,
        "vulkan" | "gpu" => &PATTERNS_VULKAN,
        "wgpu" => &PATTERNS_WGPU,
        "cerebras" => &PATTERNS_CEREBRAS,
        "xla" => &PATTERNS_XLA,
        _ => &[],
    }
}

/// Union of every backend's [`builtin_patterns`], deduplicated by
/// `(symbol, form)`.
#[must_use]
pub fn all_builtin_patterns() -> Vec<PatternSpec> {
    let mut seen = std::collections::BTreeSet::new();
    let mut out = Vec::new();
    for target in ["cuda", "rocm", "metal", "vulkan", "wgpu", "cerebras", "xla"] {
        for p in builtin_patterns(target) {
            if seen.insert((p.symbol.clone(), p.form.clone())) {
                out.push(p.clone());
            }
        }
    }
    out
}

/// All built-in [`KernelSpec`]s for `target` (`"cuda"`, `"rocm"`, `"metal"`,
/// `"vulkan"`, `"wgpu"`, `"cerebras"`, `"xla"`, plus `"gpu"` alias -> `"vulkan"`).
#[must_use]
pub fn builtin_specs(target: &str) -> &'static [KernelSpec] {
    match target {
        "cuda" => &SPECS_CUDA,
        "rocm" => &SPECS_ROCM,
        "metal" => &SPECS_METAL,
        "vulkan" | "gpu" => &SPECS_VULKAN,
        "wgpu" => &SPECS_WGPU,
        "cerebras" => &SPECS_CEREBRAS,
        "xla" => &SPECS_XLA,
        _ => &[],
    }
}

/// Builds a [`CompiledCatalog`] from the built-in tables for `target` alone
/// (no disk I/O, zero Starlark runtime).
#[must_use]
pub fn builtin_catalog(target: &str) -> CompiledCatalog {
    CompiledCatalog::compile(
        builtin_patterns(target).to_vec(),
        builtin_specs(target).to_vec(),
    )
}

/// Returns `true` when the `--no-kernels` Reference Floor mode is active via
/// the `PIE_NO_KERNELS` environment variable (`1`, `true`, `yes`).
#[must_use]
pub fn reference_floor_enabled() -> bool {
    #[cfg(target_arch = "wasm32")]
    {
        false
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::env::var("PIE_NO_KERNELS")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
    }
}

/// Returns an empty [`CompiledCatalog`] with `0` custom kernel specs (used by
/// `--no-kernels` Reference Floor execution).
#[must_use]
pub fn empty_catalog() -> CompiledCatalog {
    CompiledCatalog::compile(Vec::new(), Vec::new())
}

/// Builds a [`CompiledCatalog`] for `target`, overlaying any user drop-ins
/// found under the explicitly configured `kernels_dir` (or [`kernel_overlay_dir`])
/// on native platforms (on `wasm32`, returns [`builtin_catalog`] with zero Starlark runtime).
///
/// When `--no-kernels` (`PIE_NO_KERNELS=1`) is set, returns [`empty_catalog`].
#[must_use]
pub fn load_catalog(target: &str) -> CompiledCatalog {
    let configured = kernel_overlay_dir();
    load_catalog_with_overlay(target, configured.as_deref())
}

/// Builds a [`CompiledCatalog`] for `target` with an optional explicit `kernels_dir` overlay.
#[must_use]
pub fn load_catalog_with_overlay(
    target: &str,
    kernels_dir: Option<&std::path::Path>,
) -> CompiledCatalog {
    if reference_floor_enabled() {
        return empty_catalog();
    }
    #[cfg(not(all(feature = "star", not(target_arch = "wasm32"))))]
    {
        let _ = kernels_dir;
        builtin_catalog(target)
    }
    #[cfg(all(feature = "star", not(target_arch = "wasm32")))]
    {
        let mut patterns = builtin_patterns(target).to_vec();
        let specs_base = builtin_specs(target).to_vec();
        let mut specs = specs_base;
        if let Some(root) = kernels_dir {
            overlay_user_dir(root, target, &mut patterns, &mut specs);
        }
        CompiledCatalog::compile(patterns, specs)
    }
}

/// Builds a [`CompiledCatalog`] covering every built-in pattern and the
/// retired ones the compiler's tests fold by.
#[cfg(all(feature = "star", any(test, feature = "test-support")))]
#[must_use]
pub fn all_catalog() -> CompiledCatalog {
    let mut all_pats = all_builtin_patterns();
    for p in PATTERNS_RETIRED.iter() {
        if !all_pats
            .iter()
            .any(|q| q.symbol == p.symbol && q.form == p.form)
        {
            all_pats.push(p.clone());
        }
    }
    let mut specs = Vec::with_capacity(all_pats.len());
    for pat in &all_pats {
        let mut spec = KernelSpec::builtin("all", pat.symbol.clone(), pat.form.clone());
        spec.priority = pat.priority;
        spec.unconditional = crate::fuse::cover::is_unconditional_pack_rule(&pat.symbol);
        spec.may_decline = !spec.unconditional;
        spec.forbids_aliasing = matches!(
            pat.symbol.as_str(),
            "fused.residual_add_rmsnorm_matmul"
                | "fused.residual_add_rmsnorm_matmul_swiglu_matmul"
                | "fused.rmsnorm_residual_add_rmsnorm_matmul_glu_matmul"
                | "fused.lse_sink"
        );
        if matches!(
            pat.symbol.as_str(),
            "fused.residual_add" | "fused.residual_add_rmsnorm" | "fused.rmsnorm_residual_add"
        ) {
            spec.inplace.push(("y_out".into(), "y".into()));
        }
        if pat.symbol.as_str() == "fused.softcap" {
            spec.inplace.push(("y_out".into(), "x".into()));
        }
        specs.push(spec);
    }
    CompiledCatalog::compile(all_pats, specs)
}

/// Builds a [`CompiledCatalog`] activating only the named cover `symbols`
/// (and all their built-in forms), panicking if a symbol is unknown.
#[cfg(all(feature = "star", any(test, feature = "test-support")))]
#[must_use]
pub fn catalog_for_symbols(symbols: &[&str]) -> CompiledCatalog {
    let all = all_catalog();
    let specs: Vec<KernelSpec> = all
        .specs
        .into_iter()
        .filter(|s| symbols.contains(&s.symbol.as_str()))
        .collect();
    for sym in symbols {
        assert!(
            specs.iter().any(|s| s.symbol == *sym),
            "`{sym}` is not a known built-in kernel pattern symbol"
        );
    }
    CompiledCatalog::compile(all.patterns, specs)
}

/// Builds a [`CompiledCatalog`] activating specific `(symbol, form)` pairs.
#[cfg(all(feature = "star", any(test, feature = "test-support")))]
#[must_use]
pub fn catalog_for_forms(pairs: &[(&str, &str)]) -> CompiledCatalog {
    let all = all_catalog();
    let specs: Vec<KernelSpec> = all
        .specs
        .into_iter()
        .filter(|s| pairs.contains(&(s.symbol.as_str(), s.form.as_str())))
        .collect();
    for &(sym, form) in pairs {
        assert!(
            specs.iter().any(|s| s.symbol == sym && s.form == form),
            "(`{sym}`, `{form}`) is not a known built-in kernel pattern"
        );
    }
    CompiledCatalog::compile(all.patterns, specs)
}

/// Computes a deterministic 32-byte BLAKE3 consensus digest over `target` and
/// every active [`KernelSpec`]'s `(symbol, form, priority, impl_hash)` in
/// sorted order. Multi-rank TP/EP deployments compare this digest across ranks
/// so any mismatched `$PIE_HOME/kernels/` overlay or mutated `.cu`/`.poem`
/// asset is caught before launching collectives.
#[must_use]
pub fn catalog_consensus_digest(target: &str, specs: &[KernelSpec]) -> [u8; 32] {
    let mut rows: Vec<(&str, &str, u32, [u8; 32])> = specs
        .iter()
        .map(|s| (s.symbol.as_str(), s.form.as_str(), s.priority, s.impl_hash))
        .collect();
    rows.sort_unstable();
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"pie-kernel-consensus-v1:");
    hasher.update(target.as_bytes());
    for (sym, form, prio, impl_hash) in rows {
        hasher.update(&[0]);
        hasher.update(sym.as_bytes());
        hasher.update(&[1]);
        hasher.update(form.as_bytes());
        hasher.update(&prio.to_le_bytes());
        hasher.update(&impl_hash);
    }
    *hasher.finalize().as_bytes()
}

/// Overlays user drop-in `.poem` manifests from `dir` (`<target>/**/*.poem`)
/// onto `(patterns, specs)` — user entries supersede built-ins on matching
/// `(symbol, form)`.
///
/// Atomic fallback: if any user drop-in fails to parse or resolve, `(patterns,
/// specs)` are left completely untouched at the clean built-in catalog.
#[cfg(all(feature = "star", not(target_arch = "wasm32")))]
pub fn overlay_user_dir(
    dir: &std::path::Path,
    target: &str,
    patterns: &mut Vec<PatternSpec>,
    specs: &mut Vec<KernelSpec>,
) {
    let mut next_patterns = patterns.clone();
    let mut next_specs = specs.clone();
    match try_overlay_user_dir(dir, target, &mut next_patterns, &mut next_specs) {
        Ok(()) => {
            *patterns = next_patterns;
            *specs = next_specs;
        }
        Err(err) => {
            eprintln!(
                "pie: ignoring invalid user kernel overlay `{}` ({err}); falling back to built-in catalog",
                dir.display()
            );
        }
    }
}

/// Like [`overlay_user_dir`], returning an error if any drop-in `.star` fails
/// to read or evaluate.
#[cfg(all(feature = "star", not(target_arch = "wasm32")))]
pub fn try_overlay_user_dir(
    dir: &std::path::Path,
    target: &str,
    patterns: &mut Vec<PatternSpec>,
    specs: &mut Vec<KernelSpec>,
) -> Result<(), String> {
    if !dir.is_dir() {
        return Ok(());
    }
    let mut pat_idx: BTreeMap<(String, String), usize> = patterns
        .iter()
        .enumerate()
        .map(|(i, p)| ((p.symbol.clone(), p.form.clone()), i))
        .collect();
    let mut spec_idx: BTreeMap<(String, String), usize> = specs
        .iter()
        .enumerate()
        .map(|(i, s)| ((s.symbol.clone(), s.form.clone()), i))
        .collect();

    // User manifests under `<dir>/<target>/**/*.poem` (co-located `pattern_def`s + specs).
    fn walk_poem(root: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        let Ok(entries) = std::fs::read_dir(root) else {
            return;
        };
        let mut paths: Vec<_> = entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
        paths.sort();
        for p in paths {
            if p.is_dir() {
                walk_poem(&p, out);
            } else if p.extension().and_then(|s| s.to_str()) == Some("poem") {
                out.push(p);
            }
        }
    }
    let canonical_target = match target {
        "gpu" => "vulkan",
        other => other,
    };
    let mut optim_files = Vec::new();
    let target_dir = dir.join(canonical_target);
    if target_dir.is_dir() {
        walk_poem(&target_dir, &mut optim_files);
    }
    optim_files.sort();
    let library = if optim_files.is_empty() {
        Vec::new()
    } else {
        crate::catalog::models_dirs()
            .into_iter()
            .find(|dir| dir.is_dir())
            .map(|dir| crate::catalog::read_library(&dir))
            .transpose()
            .map_err(|e| e.to_string())?
            .unwrap_or_default()
    };
    let libs: Vec<(&str, &str)> = library
        .iter()
        .map(|(name, text)| (name.as_str(), text.as_str()))
        .collect();
    for path in optim_files {
        let src = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let fname = path.to_string_lossy();
        let base_dir = path.parent().unwrap_or(dir);
        let (user_pats, user_specs) = poem::star::pattern::eval_backend_source(&fname, &src, &libs)
            .map_err(|e| format!("{}: {e:#}", path.display()))?;
        for p in user_pats {
            let key = (p.symbol.clone(), p.form.clone());
            if let Some(&idx) = pat_idx.get(&key) {
                patterns[idx] = p;
            } else {
                pat_idx.insert(key, patterns.len());
                patterns.push(p);
            }
        }
        for mut s in user_specs {
            if s.target != canonical_target && s.target != target && s.target != "any" {
                continue;
            }
            resolve_and_hash_impl(base_dir, &mut s)?;
            let key = (s.symbol.clone(), s.form.clone());
            if let Some(&idx) = spec_idx.get(&key) {
                specs[idx] = s;
            } else {
                spec_idx.insert(key, specs.len());
                specs.push(s);
            }
        }
    }
    Ok(())
}

/// Resolves relative file paths in `spec.impl_` against `base_dir`, loads
/// Layer-1 binary/MLIR payloads, and updates `spec.impl_hash` with the BLAKE3
/// digest of the resolved binary/library bytes for TP/EP consensus.
#[cfg(all(feature = "star", not(target_arch = "wasm32")))]
fn resolve_and_hash_impl(base_dir: &std::path::Path, spec: &mut KernelSpec) -> Result<(), String> {
    let mut hasher = blake3::Hasher::new();
    hasher.update(spec.target.as_bytes());
    hasher.update(b":");
    hasher.update(spec.symbol.as_bytes());
    hasher.update(b":");
    hasher.update(spec.form.as_bytes());
    resolve_impl_rec(base_dir, &mut spec.impl_, &mut hasher)?;
    spec.impl_hash = *hasher.finalize().as_bytes();
    Ok(())
}

#[cfg(all(feature = "star", not(target_arch = "wasm32")))]
fn resolve_path(base_dir: &std::path::Path, rel: &str) -> std::path::PathBuf {
    let p = std::path::Path::new(rel);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        let direct = base_dir.join(p);
        if direct.is_file() {
            return direct;
        }
        if let Some(parent) = base_dir.parent() {
            let sibling = parent.join(p);
            if sibling.is_file() {
                return sibling;
            }
        }
        direct
    }
}

#[cfg(all(feature = "star", not(target_arch = "wasm32")))]
fn resolve_impl_rec(
    base_dir: &std::path::Path,
    kimpl: &mut poem_ir::KernelImpl,
    hasher: &mut blake3::Hasher,
) -> Result<(), String> {
    match kimpl {
        poem_ir::KernelImpl::Builtin => {
            hasher.update(b":builtin");
        }
        poem_ir::KernelImpl::PoemConfigure(cfg) => {
            cfg.base_dir = base_dir.to_string_lossy().into_owned();
            hasher.update(b":poem_configure:");
            hasher.update(cfg.manifest_source.as_bytes());
            for (name, text) in &cfg.libraries {
                hasher.update(name.as_bytes());
                hasher.update(text.as_bytes());
            }
            // Hash any referenced device kernel source files (`source = "..."`)
            // so mutating a `.cu`/`.hip`/`.metal`/`.slang`/`.csl` overlay file
            // deterministically changes `spec.impl_hash` and multi-rank consensus.
            let mut ref_paths: Vec<String> = cfg
                .manifest_source
                .split("source = \"")
                .skip(1)
                .filter_map(|chunk| chunk.split('"').next().map(str::to_owned))
                .collect();
            ref_paths.sort();
            ref_paths.dedup();
            for sref in ref_paths {
                let resolved = resolve_path(base_dir, &sref);
                if resolved.is_file() {
                    let bytes = std::fs::read(&resolved).map_err(|e| {
                        format!("failed to read kernel source `{}`: {e}", resolved.display())
                    })?;
                    hasher.update(b":src:");
                    hasher.update(sref.as_bytes());
                    hasher.update(&bytes);
                }
            }
        }
        poem_ir::KernelImpl::Launch(plan) => {
            hasher.update(b":launch_plan:");
            hasher.update(&(plan.passes.len() as u32).to_le_bytes());
        }
        poem_ir::KernelImpl::CudaLaunch(g)
        | poem_ir::KernelImpl::RocmLaunch(g)
        | poem_ir::KernelImpl::MetalLaunch(g)
        | poem_ir::KernelImpl::GpuLaunch(g) => {
            let resolved = resolve_path(base_dir, &g.binary);
            let bytes = std::fs::read(&resolved).map_err(|e| {
                format!(
                    "failed to read Layer-1 kernel binary `{}`: {e}",
                    resolved.display()
                )
            })?;
            hasher.update(b":launch:");
            hasher.update(&bytes);
            g.binary = resolved.to_string_lossy().into_owned();
            g.binary_bytes = bytes;
        }
        poem_ir::KernelImpl::MosaicCall(m) => {
            let resolved = resolve_path(base_dir, &m.mlir_path);
            let body = std::fs::read_to_string(&resolved)
                .map_err(|e| format!("failed to read Mosaic MLIR `{}`: {e}", resolved.display()))?;
            hasher.update(b":mosaic:");
            hasher.update(body.as_bytes());
            m.mlir_path = resolved.to_string_lossy().into_owned();
            m.mlir_body = body;
        }
        poem_ir::KernelImpl::SoPlugin { library, entry, .. } => {
            let resolved = resolve_path(base_dir, library);
            let bytes = std::fs::read(&resolved).map_err(|e| {
                format!(
                    "failed to read Layer-2 plugin library `{}`: {e}",
                    resolved.display()
                )
            })?;
            hasher.update(b":so:");
            hasher.update(entry.as_bytes());
            hasher.update(&bytes);
            *library = resolved.to_string_lossy().into_owned();
        }
        poem_ir::KernelImpl::ByBucketRows(arms) => {
            hasher.update(b":buckets:");
            for arm in arms {
                hasher.update(&arm.max_rows.unwrap_or(u32::MAX).to_le_bytes());
                resolve_impl_rec(base_dir, &mut arm.impl_, hasher)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_catalog_loads_all_70_symbols_and_all_backends_with_zero_star_files() {
        let pats = all_builtin_patterns();
        let unique_syms: std::collections::BTreeSet<&str> =
            pats.iter().map(|p| p.symbol.as_str()).collect();
        assert_eq!(unique_syms.len(), 69, "expected 69 unique symbols");
        for target in ["cuda", "rocm", "metal", "vulkan", "wgpu", "cerebras", "xla"] {
            assert!(
                !builtin_patterns(target).is_empty(),
                "[{target}] must have its own per-backend builtin_patterns"
            );
        }
        assert!(builtin_specs("cuda").len() >= 25);
        assert!(builtin_specs("rocm").len() >= 4);
        assert!(builtin_specs("metal").len() >= 5);
        assert!(builtin_specs("vulkan").len() >= 3);
        assert!(builtin_specs("wgpu").len() >= 3);
        assert!(builtin_specs("cerebras").len() >= 2);
        assert_eq!(builtin_specs("xla").len(), 31);
        assert!(builtin_kernel_source("cuda/elemwise/norm_k1.cu").is_some());
        assert!(builtin_kernel_source("cuda/attn/paged.cu").is_some());
        assert!(builtin_kernel_source("cuda/ssm/ssm_k3.cu").is_some());
        assert!(builtin_kernel_source("cuda/collective/all_reduce_k3.cu").is_some());

        // Phase K3 hard gate: 0 `KernelImpl::Builtin` across all 6 GPU/spatial backends.
        for target in ["cuda", "rocm", "metal", "vulkan", "wgpu", "cerebras"] {
            let builtins: Vec<&str> = builtin_specs(target)
                .iter()
                .filter(|s| matches!(s.impl_, poem_ir::KernelImpl::Builtin))
                .map(|s| s.symbol.as_str())
                .collect();
            assert!(
                builtins.is_empty(),
                "[{target}] must have 0 KernelImpl::Builtin specs after Phase K3, found: {builtins:?}"
            );
        }

        // Enforce Phase K1 hard gate: 0 `.star` files under `kernels/`.
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(std::path::Path::parent)
            .expect("workspace root")
            .join("kernels");
        fn count_star(dir: &std::path::Path) -> usize {
            let mut n = 0;
            if let Ok(rd) = std::fs::read_dir(dir) {
                for e in rd.flatten() {
                    let p = e.path();
                    if p.is_dir() {
                        n += count_star(&p);
                    } else if p.extension().and_then(|s| s.to_str()) == Some("star") {
                        n += 1;
                    }
                }
            }
            n
        }
        assert_eq!(
            count_star(&root),
            0,
            "zero .star files allowed under kernels/"
        );

        let mut top_dirs: Vec<String> = std::fs::read_dir(&root)
            .expect("read kernels/")
            .filter_map(|e| e.ok())
            .filter(|e| e.path().is_dir())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        top_dirs.sort();
        assert_eq!(
            top_dirs,
            vec!["cerebras", "cuda", "metal", "rocm", "vulkan", "wgpu", "xla"],
            "kernels/ must contain ONLY per-backend directories (no patterns/ or include/)"
        );
    }

    /// The formats each program is swept at.
    const TARGETS: &[(poem_ir::Dtype, poem_ir::Dtype)] = &[
        (poem_ir::Dtype::Bf16, poem_ir::Dtype::Bf16),
        (poem_ir::Dtype::U4g64, poem_ir::Dtype::Bf16),
    ];

    /// A split, a part and each kind of drafter, each on a small program that
    /// has it.
    const ROWS: &[&str] = &[
        "qwen35(size=d9b)-u4g64-kv-bf16-tp2",
        "qwen35(size=d9b)-vision-u4g64-kv-bf16",
        "qwen35(drafter=mtp,size=d9b)-mtp-u4g64-kv-bf16",
        "qwen35(drafter=dflash,size=d9b)-dflash-u4g64-kv-bf16",
        "qwen35(drafter=eagle,size=d0p8b)-eagle-u4g64-kv-bf16",
        "qwen35(drafter=dflash2,size=3p6_35b_a3b)-dflash2-u4g64-kv-bf16",
        "qwen35(drafter=dspark,size=3p8_27b)-dspark-u4g64-kv-bf16",
    ];

    #[test]
    fn star_catalog_annotates_laminar_bound_calls_across_all_packages() {
        use std::collections::{BTreeMap, BTreeSet};

        let mut smallest_by_pkg: BTreeMap<&str, &crate::catalog::Deployment> = BTreeMap::new();
        for row in crate::testing::targets(TARGETS).chain(crate::testing::rows(ROWS)) {
            let name = row.origin_name();
            smallest_by_pkg
                .entry(name)
                .and_modify(|cur| {
                    if row.model.layers < cur.model.layers {
                        *cur = row;
                    }
                })
                .or_insert(row);
        }
        assert!(smallest_by_pkg.len() >= 25);

        let all_cat = all_catalog();
        let mut total_covers = 0usize;
        let mut seen_symbols = BTreeSet::new();
        for row in smallest_by_pkg.into_values() {
            let Ok(base) = row.try_trace(poem_ir::Platform::Cuda) else {
                continue;
            };
            let fused_a =
                crate::fuse::select::annotate_specs(base.clone(), &all_cat, &BTreeMap::new());
            let fused_b = crate::fuse::select::annotate_specs(base, &all_cat, &BTreeMap::new());
            assert_eq!(
                poem_ir::cover::verify_laminar(&fused_a.covers, fused_a.nodes.len()),
                Ok(()),
                "{}: non-laminar covers",
                row.name
            );
            assert_eq!(
                poem_ir::cover::covers_digest(&fused_a),
                poem_ir::cover::covers_digest(&fused_b),
                "{}: BoundCall digest must be deterministic",
                row.name
            );
            for cover in &fused_a.covers {
                for cand in &cover.candidates {
                    if let poem_ir::Binding::Pack(_) = cand.binding {
                        let call = cand.call.as_ref().expect("BoundCall populated");
                        seen_symbols.insert(call.symbol.clone());
                        total_covers += 1;
                    }
                }
            }
        }
        assert!(
            total_covers > 500,
            "expected >500 covers, got {total_covers}"
        );
        assert!(
            seen_symbols.len() >= 30,
            "expected >=30 distinct symbols, got {}",
            seen_symbols.len()
        );
    }

    #[test]
    fn all_packages_compile_under_no_kernels_reference_floor() {
        use std::collections::BTreeMap;

        let mut smallest_by_pkg: BTreeMap<&str, &crate::catalog::Deployment> = BTreeMap::new();
        for row in crate::testing::targets(TARGETS).chain(crate::testing::rows(ROWS)) {
            let name = row.origin_name();
            smallest_by_pkg
                .entry(name)
                .and_modify(|cur| {
                    if row.model.layers < cur.model.layers {
                        *cur = row;
                    }
                })
                .or_insert(row);
        }
        assert!(smallest_by_pkg.len() >= 25);

        let empty = empty_catalog();
        assert!(empty.specs.is_empty());
        let profile = crate::DeviceProfile::default();
        let mut compiled_count = 0usize;
        for row in smallest_by_pkg.into_values() {
            let Ok(mut trace) = row.try_trace(poem_ir::Platform::Cuda) else {
                continue;
            };
            let _ = crate::regime::desugar_with_defaults(&mut trace, &[]).expect("desugar");
            let trace = crate::fuse::select::annotate_specs(trace, &empty, &BTreeMap::new());
            assert!(
                trace.covers.is_empty(),
                "{}: --no-kernels Reference Floor must attach 0 custom covers",
                row.name
            );
            let mut budgets = crate::Budgets::of(crate::Budget::new(4, 64));
            if crate::unit::axes_stated(&trace).contains(&poem_ir::RowAxis::Patches) {
                budgets.patches = Some(crate::PatchLadder::new(64, 2));
            }
            if crate::unit::axes_stated(&trace).contains(&poem_ir::RowAxis::Voxels) {
                budgets.voxels = Some(crate::VoxelLadder::new(64, 1));
            }
            let compiled = crate::compile_axes(&trace, &budgets, &profile)
                .unwrap_or_else(|e| panic!("{}: failed Reference Floor compile: {e}", row.name));
            assert!(compiled.arena.bytes > 0, "{}: non-empty arena", row.name);
            compiled_count += 1;
        }
        assert!(
            compiled_count >= 25,
            "expected >=25 packages compiled on --no-kernels Reference Floor, got {compiled_count}"
        );
    }

    #[cfg(all(feature = "star", not(target_arch = "wasm32")))]
    #[test]
    fn every_poem_configure_variant_across_all_6_backends_matches_at_least_once() {
        use poem::star::pattern::{CallSnapshot, DevSnapshot, eval_configure_variants};
        use poem_ir::{BoundAttr, Dtype, KernelImpl};

        let mut total_checked = 0usize;
        for target in ["cuda", "rocm", "metal", "vulkan", "wgpu", "cerebras"] {
            let specs = builtin_specs(target);
            let dev = DevSnapshot {
                target: target.to_owned(),
                sm_major: 8,
                sm_minor: 9,
                sm_count: 142,
                max_smem: 49152,
                max_smem_optin: 101376,
                ipc_p2p: true,
                max_storage_buffers: 8,
                launch_ns: None,
                cached_gbps: None,
                rows_vec: false,
                ..Default::default()
            };
            for spec in specs {
                let KernelImpl::PoemConfigure(cfg) = &spec.impl_ else {
                    panic!(
                        "[{target}] `{}` must be PoemConfigure (no Builtin specs allowed)",
                        spec.symbol
                    );
                };
                // `kernels/metal/arms.poem` declares covers backend-metal's Rust
                // arms fire: its configure launches nothing by design (a
                // stopgap its own test pins, each entry to become a manifest).
                if target == "metal" && cfg.manifest_path.ends_with("arms.poem") {
                    continue;
                }
                let mut call = CallSnapshot {
                    symbol: spec.symbol.clone(),
                    bucket_rows: 16,
                    ..Default::default()
                };
                for slot in [
                    "x", "y", "y_out", "out", "weight", "bias", "scale", "alpha", "beta", "gate",
                    "packed", "up", "routed", "shared", "act", "w", "q", "kv", "o1", "o2", "o",
                    "lse", "streams", "normed", "gates", "hyper", "key", "query", "value", "m",
                    "ba", "dt_bias", "a_log", "kv_a", "kv_c", "k_pe", "q_nope", "q_pe", "base_y",
                    "lora_y", "weights", "peer0", "peer1", "peer2", "qg", "k", "v", "q_norm",
                    "k_norm", "q_out", "z", "gate_up", "down",
                ] {
                    call.dtypes.insert(slot.into(), Dtype::Bf16);
                    call.cols.insert(slot.into(), 128);
                    call.rows.insert(slot.into(), 16);
                }
                call.dtypes.insert("lse1".into(), Dtype::F32);
                call.dtypes.insert("lse2".into(), Dtype::F32);
                call.cols.insert("lse1".into(), 4);
                call.cols.insert("lse2".into(), 4);
                call.dtypes.insert("alpha".into(), Dtype::F32);
                call.dtypes.insert("beta".into(), Dtype::F32);
                call.dtypes.insert("a_log".into(), Dtype::F32);
                call.dtypes.insert("gates".into(), Dtype::F32);
                if spec.symbol == "fused.rmsnorm_gated"
                    && matches!(target, "vulkan" | "wgpu" | "metal")
                {
                    call.dtypes.insert("x".into(), Dtype::F32);
                    call.dtypes.insert("weight".into(), Dtype::F32);
                }
                if spec.symbol == "fused.moe_sigmoid_gate_add" {
                    call.cols.insert("gate".into(), 1);
                }
                if matches!(
                    spec.symbol.as_str(),
                    "fused.mul_rounded" | "fused.add_scaled_rounded"
                ) {
                    for slot in ["a", "b"] {
                        call.dtypes.insert(slot.into(), Dtype::Bf16);
                        call.cols.insert(slot.into(), 128);
                        call.rows.insert(slot.into(), 16);
                    }
                }
                if spec.symbol == "fused.glu" {
                    call.dtypes.remove("weights");
                    call.cols.remove("weights");
                    call.rows.remove("weights");
                }
                call.cols.insert("packed".into(), 768);
                call.cols.insert("qg".into(), 256);
                call.cols.insert("kv_a".into(), 576);
                call.cols.insert("k_pe".into(), 64);
                call.cols.insert("normed".into(), 512);
                call.attrs.insert("head_dim".into(), BoundAttr::U32(64));
                call.attrs.insert("group_dim".into(), BoundAttr::U32(64));
                call.attrs.insert("q_heads".into(), BoundAttr::U32(8));
                call.attrs.insert("kv_heads".into(), BoundAttr::U32(2));
                call.attrs.insert("q_width".into(), BoundAttr::U32(512));
                call.attrs.insert("kv_width".into(), BoundAttr::U32(128));
                call.attrs.insert("rotary".into(), BoundAttr::U32(64));
                call.attrs.insert("span".into(), BoundAttr::U32(32));
                call.attrs.insert("theta".into(), BoundAttr::F32(10000.0));
                call.attrs.insert("kv_bf16".into(), BoundAttr::Bool(true));
                call.attrs.insert("kv_page_size".into(), BoundAttr::U32(16));
                call.attrs.insert("heads".into(), BoundAttr::U32(2));
                call.attrs.insert("streams".into(), BoundAttr::U32(4));
                call.attrs.insert("hidden".into(), BoundAttr::U32(128));
                call.attrs
                    .insert("kv_lora_rank".into(), BoundAttr::U32(512));
                call.attrs.insert("pe_dim".into(), BoundAttr::U32(64));
                call.attrs.insert("top_k".into(), BoundAttr::U32(2));
                call.attrs.insert("experts".into(), BoundAttr::U32(8));
                call.attrs
                    .insert("score_kind".into(), BoundAttr::Str("softmax".into()));
                call.attrs
                    .insert("renormalize".into(), BoundAttr::Bool(false));
                call.attrs.insert("scaling".into(), BoundAttr::F32(1.0));
                call.attrs.insert("world_size".into(), BoundAttr::U32(2));
                call.attrs.insert("scale".into(), BoundAttr::F32(0.5));
                call.attrs.insert("eps".into(), BoundAttr::F32(1e-5));
                call.attrs.insert("cap".into(), BoundAttr::F32(30.0));
                call.attrs.insert("lo".into(), BoundAttr::F32(-5.0));
                call.attrs.insert("hi".into(), BoundAttr::F32(5.0));
                call.attrs.insert("inter".into(), BoundAttr::U32(128));
                call.attrs
                    .insert("intermediate".into(), BoundAttr::U32(128));
                call.attrs
                    .insert("act".into(), BoundAttr::Str("swiglu".into()));
                call.attrs
                    .insert("form".into(), BoundAttr::Str("scale_shift".into()));
                call.attrs.insert("causal".into(), BoundAttr::Bool(true));
                call.attrs.insert("sm_scale".into(), BoundAttr::F32(0.125));
                if spec.symbol == "fused.gate_sigmoid_mul" {
                    call.attrs.insert("per_head".into(), BoundAttr::Bool(false));
                }
                call.attrs.insert("threshold".into(), BoundAttr::F32(8.0));
                let set_slot =
                    |c: &mut CallSnapshot, name: &str, dt: Dtype, rows: u32, cols: u32| {
                        c.dtypes.insert(name.into(), dt);
                        c.rows.insert(name.into(), rows);
                        c.cols.insert(name.into(), cols);
                    };
                match spec.symbol.as_str() {
                    // The fused router is the tcgen05 gate alone: every other
                    // call declines to the unfused GEMM + pick pair, as on main.
                    "fused.matmul_moe_route" => {
                        for slot in ["bias", "scale", "hint"] {
                            call.dtypes.remove(slot);
                            call.cols.remove(slot);
                            call.rows.remove(slot);
                            call.attrs.remove(slot);
                        }
                        set_slot(&mut call, "w", Dtype::Bf16, 8, 128);
                        set_slot(&mut call, "routes", Dtype::I32, 16, 2);
                        set_slot(&mut call, "weights", Dtype::F32, 16, 2);
                        call.tuning
                            .insert("gate_tc5_until".into(), BoundAttr::U32(16));
                    }
                    "sampling.argmax" => {
                        set_slot(&mut call, "y", Dtype::I32, 16, 4);
                        call.attrs.insert("column".into(), BoundAttr::U32(0));
                    }
                    "sampling.top_k" => {
                        set_slot(&mut call, "values", Dtype::F32, 16, 8);
                        set_slot(&mut call, "indices", Dtype::I32, 16, 8);
                        call.attrs.insert("k".into(), BoundAttr::U32(8));
                    }
                    "sampling.markov_walk" => {
                        set_slot(&mut call, "logits", Dtype::Bf16, 16, 128);
                        set_slot(&mut call, "biased", Dtype::Bf16, 16, 128);
                        set_slot(&mut call, "picks", Dtype::I32, 16, 1);
                        set_slot(&mut call, "tokens", Dtype::I32, 16, 1);
                        set_slot(&mut call, "positions", Dtype::I32, 16, 1);
                        set_slot(&mut call, "ends", Dtype::I32, 16, 1);
                        set_slot(&mut call, "embed", Dtype::Bf16, 128, 256);
                        set_slot(&mut call, "head", Dtype::Bf16, 128, 256);
                        call.attrs.insert("block".into(), BoundAttr::U32(2));
                    }
                    "sampling.selector_walk" => {
                        set_slot(&mut call, "cand", Dtype::I32, 16, 8);
                        set_slot(&mut call, "unary", Dtype::F32, 16, 8);
                        set_slot(&mut call, "hp", Dtype::Bf16, 16, 64);
                        set_slot(&mut call, "tokens", Dtype::I32, 16, 1);
                        set_slot(&mut call, "pred", Dtype::Bf16, 128, 64);
                        set_slot(&mut call, "succ", Dtype::Bf16, 128, 64);
                        set_slot(&mut call, "picks", Dtype::I32, 16, 1);
                        call.attrs.insert("first".into(), BoundAttr::U32(1));
                        call.attrs.insert("lanes".into(), BoundAttr::U32(4));
                    }
                    "attn.channel" => {
                        set_slot(&mut call, "grid", Dtype::I32, 2, 4);
                        call.attrs.insert("q_rows".into(), BoundAttr::U32(16));
                        call.attrs.insert("lanes".into(), BoundAttr::U32(2));
                    }
                    "conv.upsample" => {
                        set_slot(&mut call, "grid", Dtype::I32, 2, 4);
                        set_slot(&mut call, "y_grid", Dtype::I32, 2, 4);
                        call.attrs.insert("ft".into(), BoundAttr::U32(1));
                        call.attrs.insert("fh".into(), BoundAttr::U32(2));
                        call.attrs.insert("fw".into(), BoundAttr::U32(2));
                        call.attrs
                            .insert("keep_first".into(), BoundAttr::Bool(false));
                    }
                    "conv.pixel_shuffle" | "conv.unpatchify" => {
                        set_slot(&mut call, "x", Dtype::Bf16, 16, 128);
                        set_slot(&mut call, "y", Dtype::Bf16, 16, 16);
                        set_slot(&mut call, "grid", Dtype::I32, 2, 4);
                        set_slot(&mut call, "y_grid", Dtype::I32, 2, 4);
                        call.attrs.insert("r1".into(), BoundAttr::U32(2));
                        call.attrs.insert("r2".into(), BoundAttr::U32(2));
                        call.attrs.insert("r3".into(), BoundAttr::U32(2));
                        call.attrs.insert("trim_t".into(), BoundAttr::U32(0));
                    }
                    "conv.pixel_unshuffle" | "conv.patchify" => {
                        set_slot(&mut call, "x", Dtype::Bf16, 16, 16);
                        set_slot(&mut call, "y", Dtype::Bf16, 16, 128);
                        set_slot(&mut call, "grid", Dtype::I32, 2, 4);
                        set_slot(&mut call, "y_grid", Dtype::I32, 2, 4);
                        call.attrs.insert("r1".into(), BoundAttr::U32(2));
                        call.attrs.insert("r2".into(), BoundAttr::U32(2));
                        call.attrs.insert("r3".into(), BoundAttr::U32(2));
                    }
                    "conv.avg_down" => {
                        set_slot(&mut call, "x", Dtype::Bf16, 16, 32);
                        set_slot(&mut call, "y", Dtype::Bf16, 16, 64);
                        set_slot(&mut call, "grid", Dtype::I32, 2, 4);
                        set_slot(&mut call, "y_grid", Dtype::I32, 2, 4);
                        call.attrs.insert("r1".into(), BoundAttr::U32(2));
                        call.attrs.insert("r2".into(), BoundAttr::U32(2));
                        call.attrs.insert("r3".into(), BoundAttr::U32(2));
                        call.attrs.insert("group".into(), BoundAttr::U32(4));
                    }
                    "conv.max_down" => {
                        set_slot(&mut call, "x", Dtype::Bf16, 16, 32);
                        set_slot(&mut call, "y", Dtype::Bf16, 16, 32);
                        set_slot(&mut call, "grid", Dtype::I32, 2, 4);
                        set_slot(&mut call, "y_grid", Dtype::I32, 2, 4);
                        call.attrs.insert("r1".into(), BoundAttr::U32(1));
                        call.attrs.insert("r2".into(), BoundAttr::U32(2));
                        call.attrs.insert("r3".into(), BoundAttr::U32(2));
                    }
                    "conv.windows" | "conv.unwindows" => {
                        set_slot(&mut call, "x", Dtype::Bf16, 16, 32);
                        set_slot(&mut call, "y", Dtype::Bf16, 16, 32);
                        set_slot(&mut call, "indptr", Dtype::I32, 16, 1);
                        set_slot(&mut call, "grid", Dtype::I32, 2, 4);
                        call.attrs.insert("wh".into(), BoundAttr::U32(2));
                        call.attrs.insert("ww".into(), BoundAttr::U32(2));
                    }
                    "conv.group_norm" => {
                        set_slot(&mut call, "x", Dtype::Bf16, 16, 128);
                        set_slot(&mut call, "y", Dtype::Bf16, 16, 128);
                        set_slot(&mut call, "grid", Dtype::I32, 2, 4);
                        set_slot(&mut call, "weight", Dtype::F32, 1, 128);
                        set_slot(&mut call, "bias", Dtype::F32, 1, 128);
                        call.attrs.insert("groups".into(), BoundAttr::U32(32));
                        call.attrs.insert("eps".into(), BoundAttr::F32(1e-5));
                        call.attrs.insert("silu".into(), BoundAttr::Bool(true));
                    }
                    "conv.cache_store" => {
                        set_slot(&mut call, "x", Dtype::Bf16, 16, 128);
                        set_slot(&mut call, "cache_in", Dtype::Bf16, 16, 128);
                        set_slot(&mut call, "cache", Dtype::Bf16, 16, 128);
                        set_slot(&mut call, "grid", Dtype::I32, 2, 4);
                        set_slot(&mut call, "x_out", Dtype::Bf16, 16, 128);
                        call.attrs.insert("frames".into(), BoundAttr::U32(2));
                        call.attrs.insert("atoms".into(), BoundAttr::U32(4));
                        call.attrs.insert("row_elems".into(), BoundAttr::U32(512));
                        call.attrs.insert("clip_lanes_lo".into(), BoundAttr::U32(0));
                        call.attrs.insert("clip_lanes_hi".into(), BoundAttr::U32(0));
                        call.attrs.insert("lane_base".into(), BoundAttr::U32(0));
                    }
                    "conv.conv3d" => {
                        set_slot(&mut call, "x", Dtype::Bf16, 16, 16);
                        set_slot(&mut call, "y", Dtype::Bf16, 16, 32);
                        set_slot(&mut call, "w", Dtype::Bf16, 32, 16);
                        set_slot(&mut call, "bias", Dtype::F32, 1, 32);
                        set_slot(&mut call, "grid", Dtype::I32, 2, 4);
                        set_slot(&mut call, "y_grid", Dtype::I32, 2, 4);
                        call.attrs.insert("kt".into(), BoundAttr::U32(1));
                        call.attrs.insert("kh".into(), BoundAttr::U32(1));
                        call.attrs.insert("kw".into(), BoundAttr::U32(1));
                        call.attrs.insert("st".into(), BoundAttr::U32(1));
                        call.attrs.insert("sh".into(), BoundAttr::U32(1));
                        call.attrs.insert("sw".into(), BoundAttr::U32(1));
                        call.attrs.insert("pt".into(), BoundAttr::U32(0));
                        call.attrs.insert("ph".into(), BoundAttr::U32(0));
                        call.attrs.insert("pw".into(), BoundAttr::U32(0));
                        call.attrs.insert("causal".into(), BoundAttr::Bool(false));
                        call.attrs
                            .insert("replicate".into(), BoundAttr::Bool(false));
                        call.attrs.insert("dt".into(), BoundAttr::U32(1));
                        call.attrs.insert("dh".into(), BoundAttr::U32(1));
                        call.attrs.insert("dw".into(), BoundAttr::U32(1));
                        call.attrs
                            .insert("depthwise".into(), BoundAttr::Bool(false));
                        call.attrs.insert("aligned16".into(), BoundAttr::Bool(true));
                    }
                    "conv.grid" => {
                        set_slot(&mut call, "grid", Dtype::I32, 2, 4);
                        set_slot(&mut call, "y", Dtype::I32, 2, 4);
                        for (k, v) in [
                            ("kind", 0u32),
                            ("a0", 3),
                            ("a1", 3),
                            ("a2", 3),
                            ("b0", 1),
                            ("b1", 1),
                            ("b2", 1),
                            ("c0", 1),
                            ("c1", 1),
                            ("c2", 1),
                            ("d0", 1),
                            ("d1", 1),
                            ("d2", 1),
                            ("flag", 0),
                        ] {
                            call.attrs.insert(k.into(), BoundAttr::U32(v));
                        }
                    }
                    "conv.cells" => {
                        set_slot(&mut call, "tgrid", Dtype::I32, 2, 4);
                        set_slot(&mut call, "positions", Dtype::I32, 16, 1);
                        set_slot(&mut call, "y", Dtype::F32, 16, 6);
                        call.attrs.insert("axis".into(), BoundAttr::U32(0));
                    }
                    "gather.split_heads" => {
                        set_slot(&mut call, "x", Dtype::Bf16, 16, 256);
                        set_slot(&mut call, "left", Dtype::Bf16, 16, 128);
                        set_slot(&mut call, "right", Dtype::Bf16, 16, 128);
                        call.attrs.insert("heads".into(), BoundAttr::U32(2));
                        call.attrs.insert("left_dim".into(), BoundAttr::U32(64));
                        call.attrs.insert("right_dim".into(), BoundAttr::U32(64));
                        call.attrs.insert("aligned16".into(), BoundAttr::Bool(true));
                    }
                    "gather.split_cols" => {
                        set_slot(&mut call, "x", Dtype::Bf16, 16, 384);
                        set_slot(&mut call, "o0", Dtype::Bf16, 16, 128);
                        set_slot(&mut call, "o1", Dtype::Bf16, 16, 128);
                        set_slot(&mut call, "o2", Dtype::Bf16, 16, 128);
                        call.attrs.insert("aligned16".into(), BoundAttr::Bool(true));
                    }
                    "gather.split_qkv_padded" => {
                        set_slot(&mut call, "packed", Dtype::Bf16, 16, 256);
                        set_slot(&mut call, "q", Dtype::Bf16, 16, 256);
                        set_slot(&mut call, "k", Dtype::Bf16, 16, 128);
                        set_slot(&mut call, "v", Dtype::Bf16, 16, 128);
                        call.attrs.insert("q_heads".into(), BoundAttr::U32(2));
                        call.attrs.insert("kv_heads".into(), BoundAttr::U32(1));
                        call.attrs.insert("qk_width".into(), BoundAttr::U32(64));
                        call.attrs.insert("v_width".into(), BoundAttr::U32(64));
                        call.attrs.insert("head_dim".into(), BoundAttr::U32(128));
                        call.attrs.insert("aligned16".into(), BoundAttr::Bool(true));
                    }
                    "gather.concat_cols" => {
                        set_slot(&mut call, "x0", Dtype::Bf16, 16, 64);
                        set_slot(&mut call, "x1", Dtype::Bf16, 16, 64);
                        set_slot(&mut call, "y", Dtype::Bf16, 16, 128);
                        call.attrs.insert("repeat".into(), BoundAttr::U32(0));
                        call.attrs.insert("base_byte_off".into(), BoundAttr::U32(0));
                        call.attrs.insert("align_mask".into(), BoundAttr::U32(3));
                    }
                    "gather.rows" => {
                        set_slot(&mut call, "x", Dtype::Bf16, 32, 128);
                        set_slot(&mut call, "rows", Dtype::I32, 16, 1);
                        set_slot(&mut call, "y", Dtype::Bf16, 16, 128);
                        call.attrs.insert("wide_x".into(), BoundAttr::Bool(false));
                        call.attrs.insert("aligned16".into(), BoundAttr::Bool(true));
                        call.attrs.insert("aligned4".into(), BoundAttr::Bool(true));
                    }
                    "gather.slice" => {
                        set_slot(&mut call, "x", Dtype::Bf16, 16, 128);
                        set_slot(&mut call, "y", Dtype::Bf16, 16, 64);
                        call.attrs.insert("offset".into(), BoundAttr::U32(0));
                        call.attrs.insert("width".into(), BoundAttr::U32(64));
                    }
                    "gather.transpose" => {
                        set_slot(&mut call, "x", Dtype::Bf16, 16, 128);
                        set_slot(&mut call, "y", Dtype::Bf16, 16, 128);
                        for (k, v) in [
                            ("d0", 1i32),
                            ("d1", 1),
                            ("d2", 8),
                            ("d3", 16),
                            ("s0", 0),
                            ("s1", 0),
                            ("s2", 1),
                            ("s3", 8),
                        ] {
                            call.attrs.insert(k.into(), BoundAttr::I32(v));
                        }
                    }
                    "gather.scatter_live_rows" => {
                        set_slot(&mut call, "src", Dtype::Bf16, 16, 128);
                        set_slot(&mut call, "routes", Dtype::I32, 16, 1);
                        set_slot(&mut call, "y", Dtype::Bf16, 32, 128);
                    }
                    "gather.pack_rows" => {
                        set_slot(&mut call, "x", Dtype::Bf16, 32, 128);
                        set_slot(&mut call, "perm", Dtype::I32, 16, 1);
                        set_slot(&mut call, "y", Dtype::Bf16, 16, 128);
                        call.attrs.insert("aligned16".into(), BoundAttr::Bool(true));
                        call.attrs.insert("aligned4".into(), BoundAttr::Bool(true));
                    }
                    "gather.segment_pool" => {
                        // 4 lanes' rows (csr `[lanes + 1]`) pooled to one f32 row a lane, by mean.
                        set_slot(&mut call, "x", Dtype::Bf16, 16, 128);
                        set_slot(&mut call, "csr", Dtype::I32, 5, 1);
                        set_slot(&mut call, "y", Dtype::F32, 4, 128);
                        call.attrs.insert("pooling".into(), BoundAttr::U32(2));
                    }
                    "gather.unpack_rows" => {
                        set_slot(&mut call, "x", Dtype::Bf16, 16, 128);
                        set_slot(&mut call, "perm", Dtype::I32, 16, 1);
                        set_slot(&mut call, "y", Dtype::Bf16, 32, 128);
                        call.attrs.insert("aligned16".into(), BoundAttr::Bool(true));
                        call.attrs.insert("aligned4".into(), BoundAttr::Bool(true));
                    }
                    "gather.group_rows" => {
                        set_slot(&mut call, "csr", Dtype::I32, 5, 1);
                        set_slot(&mut call, "groups", Dtype::I32, 4, 1);
                        set_slot(&mut call, "lanes", Dtype::I32, 16, 1);
                        set_slot(&mut call, "y", Dtype::F32, 16, 1);
                    }
                    "gather.group_first" => {
                        set_slot(&mut call, "x", Dtype::F32, 8, 4);
                        set_slot(&mut call, "csr", Dtype::I32, 5, 1);
                        set_slot(&mut call, "groups", Dtype::I32, 4, 1);
                        set_slot(&mut call, "lanes", Dtype::I32, 16, 1);
                        set_slot(&mut call, "y", Dtype::F32, 16, 4);
                    }
                    "gather.pool_rows" => {
                        set_slot(&mut call, "x", Dtype::Bf16, 16, 128);
                        set_slot(&mut call, "y", Dtype::Bf16, 4, 128);
                        call.attrs.insert("side".into(), BoundAttr::U32(2));
                    }
                    "gather.merge_rows" => {
                        set_slot(&mut call, "x", Dtype::Bf16, 16, 128);
                        set_slot(&mut call, "y", Dtype::Bf16, 4, 512);
                        call.attrs.insert("side".into(), BoundAttr::U32(2));
                    }
                    "gather.pixels" => {
                        set_slot(&mut call, "x", Dtype::U8, 16, 12);
                        set_slot(&mut call, "y", Dtype::Bf16, 16, 24);
                        call.attrs.insert("patch".into(), BoundAttr::U32(2));
                        call.attrs.insert("order".into(), BoundAttr::U32(0));
                        call.attrs.insert("temporal".into(), BoundAttr::U32(2));
                        call.attrs.insert("mean0".into(), BoundAttr::F32(0.5));
                        call.attrs.insert("mean1".into(), BoundAttr::F32(0.5));
                        call.attrs.insert("mean2".into(), BoundAttr::F32(0.5));
                        call.attrs.insert("std0".into(), BoundAttr::F32(0.5));
                        call.attrs.insert("std1".into(), BoundAttr::F32(0.5));
                        call.attrs.insert("std2".into(), BoundAttr::F32(0.5));
                    }
                    "gather.grid_taps" => {
                        set_slot(&mut call, "positions", Dtype::I32, 16, 3);
                        set_slot(&mut call, "grids", Dtype::I32, 2, 3);
                        set_slot(&mut call, "segments", Dtype::I32, 3, 1);
                        set_slot(&mut call, "ids", Dtype::I32, 16, 4);
                        set_slot(&mut call, "weights", Dtype::F32, 16, 4);
                        call.attrs.insert("bilinear".into(), BoundAttr::Bool(true));
                        call.attrs.insert("side".into(), BoundAttr::U32(16));
                    }
                    "gather.embed" => {
                        set_slot(&mut call, "ids", Dtype::I32, 16, 1);
                        set_slot(&mut call, "table", Dtype::Bf16, 128, 128);
                        set_slot(&mut call, "y", Dtype::Bf16, 16, 128);
                        call.attrs.insert("mode".into(), BoundAttr::U32(0));
                        call.attrs.insert("vocab".into(), BoundAttr::U32(128));
                        call.attrs.insert("concat".into(), BoundAttr::Bool(false));
                        call.attrs.insert("aligned16".into(), BoundAttr::Bool(true));
                        call.attrs.insert("vocab_offset".into(), BoundAttr::U32(0));
                        call.attrs.insert("band".into(), BoundAttr::U32(0));
                        call.attrs.insert("group".into(), BoundAttr::U32(0));
                        call.attrs.insert("code_bits".into(), BoundAttr::U32(0));
                        call.attrs.insert("codes_lo".into(), BoundAttr::U32(0));
                        call.attrs.insert("codes_hi".into(), BoundAttr::U32(0));
                    }
                    "gather.ngram_ids" => {
                        set_slot(&mut call, "ids", Dtype::I32, 16, 1);
                        set_slot(&mut call, "state", Dtype::I32, 4, 2);
                        set_slot(&mut call, "ngram_ids", Dtype::I32, 16, 8);
                        call.attrs.insert("chunked".into(), BoundAttr::Bool(false));
                        call.attrs.insert("lanes".into(), BoundAttr::U32(0));
                        call.attrs.insert("ngram".into(), BoundAttr::U32(3));
                        call.attrs.insert("heads".into(), BoundAttr::U32(8));
                        call.attrs
                            .insert("heads_per_ngram".into(), BoundAttr::U32(4));
                        call.attrs.insert("eos".into(), BoundAttr::U32(0));
                        call.attrs.insert("atoms".into(), BoundAttr::U32(1));
                        call.attrs
                            .insert("write_state".into(), BoundAttr::Bool(true));
                    }
                    "ssm.dyn_conv" => {
                        set_slot(&mut call, "x", Dtype::Bf16, 16, 64);
                        set_slot(&mut call, "coeff", Dtype::Bf16, 16, 64);
                        set_slot(&mut call, "base", Dtype::Bf16, 8, 64);
                        set_slot(&mut call, "y", Dtype::Bf16, 16, 64);
                        call.attrs.insert("side".into(), BoundAttr::U32(0));
                        call.attrs.insert("taps".into(), BoundAttr::U32(4));
                        call.attrs.insert("group".into(), BoundAttr::U32(8));
                        call.attrs.insert("lanes".into(), BoundAttr::U32(2));
                    }
                    "ssm.causal_conv1d" => {
                        set_slot(&mut call, "x", Dtype::Bf16, 16, 128);
                        set_slot(&mut call, "weight", Dtype::Bf16, 128, 4);
                        set_slot(&mut call, "bias", Dtype::Bf16, 1, 128);
                        set_slot(&mut call, "state", Dtype::Bf16, 16, 512);
                        set_slot(&mut call, "y", Dtype::Bf16, 16, 128);
                        call.attrs.insert("conv_width".into(), BoundAttr::U32(4));
                        call.attrs.insert("dilation".into(), BoundAttr::U32(1));
                        call.attrs.insert("residual".into(), BoundAttr::Bool(false));
                        call.attrs.insert("chunked".into(), BoundAttr::Bool(false));
                        call.attrs.insert("lanes".into(), BoundAttr::U32(0));
                        call.attrs.insert("atoms".into(), BoundAttr::U32(128));
                        call.attrs
                            .insert("write_state".into(), BoundAttr::Bool(true));
                        call.attrs.insert("vec8_ok".into(), BoundAttr::Bool(true));
                    }
                    "ssm.gated_delta" => {
                        set_slot(&mut call, "qkv", Dtype::Bf16, 16, 512);
                        set_slot(&mut call, "gates", Dtype::F32, 16, 4);
                        set_slot(&mut call, "state", Dtype::Bf16, 16, 128);
                        set_slot(&mut call, "y", Dtype::F32, 16, 256);
                        call.attrs.insert("k_heads".into(), BoundAttr::U32(1));
                        call.attrs.insert("v_heads".into(), BoundAttr::U32(2));
                        call.attrs.insert("k_dim".into(), BoundAttr::U32(128));
                        call.attrs.insert("v_dim".into(), BoundAttr::U32(128));
                        call.attrs
                            .insert("q_scale".into(), BoundAttr::F32(0.08838835));
                        call.attrs.insert("chunked".into(), BoundAttr::Bool(false));
                        call.attrs.insert("lanes".into(), BoundAttr::U32(0));
                        call.attrs
                            .insert("write_state".into(), BoundAttr::Bool(true));
                        call.attrs
                            .insert("fused_decay".into(), BoundAttr::Bool(false));
                        call.attrs.insert("fused_ok".into(), BoundAttr::Bool(true));
                        call.attrs
                            .insert("fla_aligned".into(), BoundAttr::Bool(true));
                    }
                    "ssm.kda" => {
                        set_slot(&mut call, "mixed", Dtype::Bf16, 16, 768);
                        set_slot(&mut call, "f", Dtype::Bf16, 16, 256);
                        set_slot(&mut call, "b", Dtype::Bf16, 16, 2);
                        set_slot(&mut call, "dt_bias", Dtype::F32, 1, 256);
                        set_slot(&mut call, "a_log", Dtype::F32, 1, 2);
                        set_slot(&mut call, "state", Dtype::F32, 16, 128);
                        set_slot(&mut call, "y", Dtype::F32, 16, 256);
                        call.attrs.insert("heads".into(), BoundAttr::U32(2));
                        call.attrs.insert("head_dim".into(), BoundAttr::U32(128));
                        call.attrs.insert("norm_eps".into(), BoundAttr::F32(1e-5));
                        call.attrs.insert("gate_floor".into(), BoundAttr::F32(0.0));
                        call.attrs.insert("chunked".into(), BoundAttr::Bool(false));
                        call.attrs.insert("lanes".into(), BoundAttr::U32(0));
                        call.attrs
                            .insert("write_state".into(), BoundAttr::Bool(true));
                    }
                    "ssm.mamba2" => {
                        set_slot(&mut call, "xbc", Dtype::Bf16, 16, 512);
                        set_slot(&mut call, "dt", Dtype::Bf16, 16, 4);
                        set_slot(&mut call, "z", Dtype::Bf16, 16, 256);
                        set_slot(&mut call, "a_log", Dtype::F32, 1, 4);
                        set_slot(&mut call, "dt_bias", Dtype::F32, 1, 4);
                        set_slot(&mut call, "d", Dtype::F32, 1, 4);
                        set_slot(&mut call, "norm", Dtype::Bf16, 1, 256);
                        set_slot(&mut call, "state", Dtype::F32, 16, 128);
                        set_slot(&mut call, "y", Dtype::Bf16, 16, 256);
                        call.attrs.insert("heads".into(), BoundAttr::U32(4));
                        call.attrs.insert("groups".into(), BoundAttr::U32(1));
                        call.attrs.insert("state_dim".into(), BoundAttr::U32(128));
                        call.attrs.insert("eps".into(), BoundAttr::F32(1e-5));
                        call.attrs.insert("chunked".into(), BoundAttr::Bool(false));
                        call.attrs.insert("lanes".into(), BoundAttr::U32(0));
                        call.attrs
                            .insert("write_state".into(), BoundAttr::Bool(true));
                    }
                    "elemwise.rope" => {
                        set_slot(&mut call, "q", Dtype::Bf16, 16, 256);
                        set_slot(&mut call, "k", Dtype::Bf16, 16, 128);
                        set_slot(&mut call, "positions", Dtype::I32, 16, 1);
                        set_slot(&mut call, "q_out", Dtype::Bf16, 16, 256);
                        set_slot(&mut call, "k_out", Dtype::Bf16, 16, 128);
                        call.attrs
                            .insert("mode".into(), BoundAttr::Str("full".into()));
                        call.attrs.insert("head_dim".into(), BoundAttr::U32(64));
                        call.attrs.insert("rotary_dim".into(), BoundAttr::U32(64));
                        call.attrs.insert("span".into(), BoundAttr::U32(32));
                        call.attrs.insert("theta".into(), BoundAttr::F32(10000.0));
                        call.attrs
                            .insert("interleaved".into(), BoundAttr::Bool(false));
                        call.attrs.insert("inverse".into(), BoundAttr::Bool(false));
                        call.attrs.insert("s0".into(), BoundAttr::U32(0));
                        call.attrs.insert("s1".into(), BoundAttr::U32(0));
                        call.attrs.insert("s2".into(), BoundAttr::U32(0));
                        call.attrs.insert("factor".into(), BoundAttr::F32(1.0));
                        call.attrs.insert("low_dim".into(), BoundAttr::F32(0.0));
                        call.attrs.insert("high_dim".into(), BoundAttr::F32(0.0));
                        call.attrs
                            .insert("attention_factor".into(), BoundAttr::F32(1.0));
                        call.attrs.insert("aligned16".into(), BoundAttr::Bool(true));
                    }
                    "elemwise.rope_axes" => {
                        set_slot(&mut call, "x", Dtype::Bf16, 16, 128);
                        set_slot(&mut call, "positions", Dtype::F32, 16, 2);
                        set_slot(&mut call, "y", Dtype::Bf16, 16, 128);
                        call.attrs.insert("d0".into(), BoundAttr::U32(32));
                        call.attrs.insert("d1".into(), BoundAttr::U32(32));
                        call.attrs.insert("d2".into(), BoundAttr::U32(0));
                        call.attrs.insert("d3".into(), BoundAttr::U32(0));
                        call.attrs.insert("t0".into(), BoundAttr::F32(10000.0));
                        call.attrs.insert("t1".into(), BoundAttr::F32(10000.0));
                        call.attrs.insert("t2".into(), BoundAttr::F32(10000.0));
                        call.attrs.insert("t3".into(), BoundAttr::F32(10000.0));
                        call.attrs.insert("form".into(), BoundAttr::U32(0));
                        call.attrs.insert("rotary_dim".into(), BoundAttr::U32(64));
                        call.attrs.insert("head_dim".into(), BoundAttr::U32(64));
                    }
                    "elemwise.relative_bucket_bias" => {
                        set_slot(&mut call, "embedding", Dtype::Bf16, 32, 8);
                        set_slot(&mut call, "y", Dtype::F32, 8, 31);
                        call.attrs.insert("max_len".into(), BoundAttr::U32(16));
                        call.attrs.insert("num_buckets".into(), BoundAttr::U32(32));
                        call.attrs
                            .insert("bidirectional".into(), BoundAttr::Bool(true));
                        call.attrs
                            .insert("log_ratio".into(), BoundAttr::F32(2.7725887));
                    }
                    "elemwise.unary" => {
                        set_slot(&mut call, "x", Dtype::Bf16, 16, 128);
                        set_slot(&mut call, "y", Dtype::Bf16, 16, 128);
                        call.attrs
                            .insert("op".into(), BoundAttr::Str("silu".into()));
                        call.attrs.insert("fan".into(), BoundAttr::U32(1));
                    }
                    "elemwise.binary" => {
                        set_slot(&mut call, "x", Dtype::Bf16, 16, 128);
                        set_slot(&mut call, "y", Dtype::Bf16, 16, 128);
                        set_slot(&mut call, "z", Dtype::Bf16, 16, 128);
                        call.attrs.insert("op".into(), BoundAttr::Str("add".into()));
                    }
                    "elemwise.cast" => {
                        set_slot(&mut call, "x", Dtype::Bf16, 16, 128);
                        set_slot(&mut call, "y", Dtype::Bf16, 16, 128);
                        call.attrs.insert("aligned16".into(), BoundAttr::Bool(true));
                    }
                    "elemwise.select" => {
                        set_slot(&mut call, "cond", Dtype::F32, 16, 1);
                        set_slot(&mut call, "a", Dtype::Bf16, 16, 128);
                        set_slot(&mut call, "b", Dtype::Bf16, 1, 128);
                        set_slot(&mut call, "y", Dtype::Bf16, 16, 128);
                    }
                    "elemwise.reduce" => {
                        set_slot(&mut call, "x", Dtype::Bf16, 16, 128);
                        set_slot(&mut call, "y", Dtype::F32, 16, 1);
                        call.attrs.insert("op".into(), BoundAttr::Str("sum".into()));
                        call.attrs.insert("axis".into(), BoundAttr::U32(0));
                        call.attrs.insert("span".into(), BoundAttr::U32(0));
                    }
                    "elemwise.iota" => {
                        set_slot(&mut call, "y", Dtype::F32, 16, 128);
                    }
                    "elemwise.peer" => {
                        set_slot(&mut call, "x", Dtype::Bf16, 16, 128);
                        set_slot(&mut call, "at", Dtype::F32, 16, 64);
                        set_slot(&mut call, "y", Dtype::Bf16, 16, 64);
                    }
                    "attn.mla_absorb_q" => {
                        set_slot(&mut call, "q_nope", Dtype::Bf16, 16, 16 * 128);
                        set_slot(&mut call, "kv_b", Dtype::Bf16, 16 * 256, 512);
                        set_slot(&mut call, "q_latent", Dtype::Bf16, 16, 16 * 512);
                        call.attrs.insert("heads".into(), BoundAttr::U32(16));
                        call.attrs
                            .insert("kv_lora_rank".into(), BoundAttr::U32(512));
                        call.attrs.insert("nope_dim".into(), BoundAttr::U32(128));
                        call.attrs.insert("v_head_dim".into(), BoundAttr::U32(128));
                    }
                    "attn.mla_absorb_out" => {
                        set_slot(&mut call, "latent", Dtype::Bf16, 16, 16 * 512);
                        set_slot(&mut call, "kv_b", Dtype::Bf16, 16 * 256, 512);
                        set_slot(&mut call, "o", Dtype::Bf16, 16, 16 * 128);
                        call.attrs.insert("heads".into(), BoundAttr::U32(16));
                        call.attrs
                            .insert("kv_lora_rank".into(), BoundAttr::U32(512));
                        call.attrs.insert("v_head_dim".into(), BoundAttr::U32(128));
                        call.attrs.insert("nope_dim".into(), BoundAttr::U32(128));
                    }
                    "attn.ragged" => {
                        set_slot(&mut call, "q", Dtype::Bf16, 16, 256);
                        set_slot(&mut call, "k", Dtype::Bf16, 16, 128);
                        set_slot(&mut call, "v", Dtype::Bf16, 16, 128);
                        set_slot(&mut call, "q_indptr", Dtype::I32, 3, 1);
                        set_slot(&mut call, "kv_indptr", Dtype::I32, 3, 1);
                        set_slot(&mut call, "o", Dtype::Bf16, 16, 256);
                        call.attrs.insert("head_dim".into(), BoundAttr::U32(64));
                        call.attrs.insert("kv_heads".into(), BoundAttr::U32(2));
                        call.attrs.insert("sm_scale".into(), BoundAttr::F32(0.125));
                        call.attrs.insert("self_kv".into(), BoundAttr::Bool(true));
                        call.attrs.insert("has_mask".into(), BoundAttr::Bool(false));
                    }
                    "attn.kv_append" => {
                        set_slot(&mut call, "k", Dtype::Bf16, 16, 1024);
                        set_slot(&mut call, "v", Dtype::Bf16, 16, 1024);
                        set_slot(&mut call, "write_page", Dtype::U32, 16, 1);
                        set_slot(&mut call, "write_offset", Dtype::U32, 16, 1);
                        call.attrs.insert("k_rows".into(), BoundAttr::U32(16));
                        call.attrs.insert("num_requests".into(), BoundAttr::U32(2));
                        call.attrs.insert("kv_bf16".into(), BoundAttr::Bool(true));
                        call.attrs.insert("kv_fp8".into(), BoundAttr::Bool(false));
                        call.attrs
                            .insert("kv_layout_hnd".into(), BoundAttr::Bool(false));
                        call.attrs
                            .insert("kv_has_envelopes".into(), BoundAttr::Bool(false));
                        call.attrs.insert("kv_page_size".into(), BoundAttr::U32(16));
                        call.attrs
                            .insert("kv_head_stride".into(), BoundAttr::U32(128));
                        call.attrs
                            .insert("kv_seq_stride".into(), BoundAttr::U32(1024));
                        call.attrs
                            .insert("kv_page_stride_k_elems".into(), BoundAttr::U32(16 * 1024));
                        call.attrs
                            .insert("kv_page_stride_v_elems".into(), BoundAttr::U32(16 * 1024));
                    }
                    "attn.dense" => {
                        set_slot(&mut call, "q", Dtype::Bf16, 16, 1024);
                        set_slot(&mut call, "k", Dtype::Bf16, 16, 512);
                        set_slot(&mut call, "v", Dtype::Bf16, 16, 512);
                        set_slot(&mut call, "segments", Dtype::I32, 3, 1);
                        set_slot(&mut call, "o", Dtype::Bf16, 16, 1024);
                        call.attrs.insert("head_dim".into(), BoundAttr::U32(128));
                        call.attrs
                            .insert("sm_scale".into(), BoundAttr::F32(0.08838835));
                        call.attrs.insert("q_rows".into(), BoundAttr::U32(16));
                        call.attrs.insert("num_segments".into(), BoundAttr::U32(2));
                    }
                    "attn.voxel" => {
                        set_slot(&mut call, "q", Dtype::Bf16, 16, 256);
                        set_slot(&mut call, "k", Dtype::Bf16, 16, 256);
                        set_slot(&mut call, "v", Dtype::Bf16, 16, 256);
                        set_slot(&mut call, "grid", Dtype::I32, 2, 4);
                        set_slot(&mut call, "o", Dtype::Bf16, 16, 256);
                        call.attrs.insert("seg_frames".into(), BoundAttr::I32(0));
                        call.attrs.insert("sm_scale".into(), BoundAttr::F32(0.0625));
                        call.attrs.insert("q_rows".into(), BoundAttr::U32(16));
                        call.attrs.insert("lanes".into(), BoundAttr::U32(2));
                        call.attrs.insert("aligned16".into(), BoundAttr::Bool(true));
                    }
                    "attn.rel_pos" => {
                        // 2 heads of 64 over 16 voxel rows in 2 clips, 4-row chunks.
                        set_slot(&mut call, "q", Dtype::Bf16, 16, 128);
                        set_slot(&mut call, "k", Dtype::Bf16, 16, 128);
                        set_slot(&mut call, "v", Dtype::Bf16, 16, 128);
                        set_slot(&mut call, "grid", Dtype::I32, 2, 4);
                        set_slot(&mut call, "rel_k", Dtype::Bf16, 128, 128);
                        set_slot(&mut call, "bias_u", Dtype::F32, 2, 64);
                        set_slot(&mut call, "bias_v", Dtype::F32, 2, 64);
                        set_slot(&mut call, "o", Dtype::Bf16, 16, 128);
                        call.attrs.insert("heads".into(), BoundAttr::U32(2));
                        call.attrs.insert("sm_scale".into(), BoundAttr::F32(0.125));
                        call.attrs.insert("base".into(), BoundAttr::F32(10_000.0));
                        call.attrs.insert("chunk".into(), BoundAttr::U32(4));
                        call.attrs.insert("left".into(), BoundAttr::U32(1));
                        call.attrs.insert("q_rows".into(), BoundAttr::U32(16));
                        call.attrs.insert("lanes".into(), BoundAttr::U32(2));
                    }
                    "attn.replay_floor" => {
                        set_slot(&mut call, "positions", Dtype::I32, 16, 1);
                        set_slot(&mut call, "floor", Dtype::I32, 16, 1);
                        call.attrs.insert("mark".into(), BoundAttr::Bool(true));
                        call.attrs.insert("lanes".into(), BoundAttr::U32(4));
                        call.attrs.insert("atoms".into(), BoundAttr::U32(1));
                        call.attrs
                            .insert("write_state".into(), BoundAttr::Bool(true));
                    }
                    "attn.kv_ends" => {
                        set_slot(&mut call, "request_of_token", Dtype::I32, 16, 1);
                        set_slot(&mut call, "ends", Dtype::I32, 16, 1);
                        call.attrs.insert("rows".into(), BoundAttr::U32(16));
                        call.attrs.insert("kv_page_size".into(), BoundAttr::U32(16));
                    }
                    "attn.mla_kv_append" => {
                        set_slot(&mut call, "kv_c", Dtype::Bf16, 16, 512);
                        set_slot(&mut call, "k_pe", Dtype::Bf16, 16, 64);
                        call.attrs.insert("ckv_rows".into(), BoundAttr::U32(16));
                        call.attrs.insert("num_requests".into(), BoundAttr::U32(2));
                        call.attrs.insert("kv_page_size".into(), BoundAttr::U32(16));
                        call.attrs
                            .insert("kv_keys_dtype".into(), BoundAttr::Str("bf16".into()));
                        call.attrs
                            .insert("kv_values_dtype".into(), BoundAttr::Str("bf16".into()));
                        call.attrs
                            .insert("kv_keys_width".into(), BoundAttr::U32(512));
                        call.attrs
                            .insert("kv_page_stride_k_elems".into(), BoundAttr::U32(16 * 512));
                        call.attrs
                            .insert("kv_page_stride_v_elems".into(), BoundAttr::U32(16 * 64));
                    }
                    "attn.index_block_mean" => {
                        set_slot(&mut call, "boundary_pos", Dtype::I32, 16, 1);
                        set_slot(&mut call, "boundary_req", Dtype::I32, 16, 1);
                        set_slot(&mut call, "entries", Dtype::Bf16, 16, 128);
                        call.attrs.insert("head_dim".into(), BoundAttr::U32(128));
                        call.attrs.insert("ratio".into(), BoundAttr::U32(4));
                        call.attrs.insert("rows".into(), BoundAttr::U32(16));
                        call.attrs.insert("kv_bf16".into(), BoundAttr::Bool(true));
                        call.attrs
                            .insert("kv_layout_hnd".into(), BoundAttr::Bool(false));
                        call.attrs
                            .insert("kv_seq_stride".into(), BoundAttr::U32(128));
                        call.attrs.insert("kv_page_size".into(), BoundAttr::U32(16));
                        call.attrs
                            .insert("kv_page_stride_k_elems".into(), BoundAttr::U32(16 * 128));
                    }
                    "attn.pool_boundary" => {
                        set_slot(&mut call, "positions", Dtype::I32, 16, 1);
                        set_slot(&mut call, "row_valid", Dtype::U8, 16, 1);
                        set_slot(&mut call, "boundary_pos", Dtype::I32, 16, 1);
                        set_slot(&mut call, "boundary_req", Dtype::I32, 16, 1);
                        set_slot(&mut call, "boundary_rope", Dtype::I32, 16, 1);
                        call.attrs.insert("ratio".into(), BoundAttr::U32(4));
                        call.attrs.insert("rows".into(), BoundAttr::U32(16));
                        call.attrs.insert("is_step".into(), BoundAttr::Bool(true));
                        call.attrs.insert("num_requests".into(), BoundAttr::U32(2));
                    }
                    "attn.pool_kv_append" => {
                        set_slot(&mut call, "entries", Dtype::Bf16, 16, 512);
                        set_slot(&mut call, "boundary_pos", Dtype::I32, 16, 1);
                        set_slot(&mut call, "boundary_req", Dtype::I32, 16, 1);
                        call.attrs.insert("rows".into(), BoundAttr::U32(16));
                        call.attrs.insert("kv_bf16".into(), BoundAttr::Bool(true));
                        call.attrs
                            .insert("kv_seq_stride".into(), BoundAttr::U32(128));
                        call.attrs.insert("kv_page_size".into(), BoundAttr::U32(16));
                        call.attrs
                            .insert("kv_page_stride_k_elems".into(), BoundAttr::U32(16 * 128));
                    }
                    "attn.pool_lse" => {
                        set_slot(&mut call, "q", Dtype::Bf16, 16, 16 * 128);
                        set_slot(&mut call, "positions", Dtype::I32, 16, 1);
                        set_slot(&mut call, "request_of_token", Dtype::I32, 16, 1);
                        set_slot(&mut call, "o", Dtype::Bf16, 16, 16 * 128);
                        set_slot(&mut call, "lse", Dtype::F32, 16, 16);
                        call.attrs.insert("ratio".into(), BoundAttr::U32(4));
                        call.attrs.insert("top_k".into(), BoundAttr::U32(0));
                        call.attrs.insert("heads".into(), BoundAttr::U32(16));
                        call.attrs.insert("head_dim".into(), BoundAttr::U32(128));
                        call.attrs
                            .insert("sm_scale".into(), BoundAttr::F32(0.08838835));
                        call.attrs.insert("o_rows".into(), BoundAttr::U32(16));
                        call.attrs
                            .insert("kv_layout_hnd".into(), BoundAttr::Bool(false));
                        call.attrs
                            .insert("kv_seq_stride".into(), BoundAttr::U32(32));
                        call.attrs.insert("kv_page_size".into(), BoundAttr::U32(16));
                        call.attrs
                            .insert("kv_page_stride_k_elems".into(), BoundAttr::U32(16 * 32));
                    }
                    "attn.selected" => {
                        set_slot(&mut call, "q", Dtype::Bf16, 16, 32 * 128);
                        set_slot(&mut call, "selection", Dtype::I32, 16, 64);
                        set_slot(&mut call, "o", Dtype::Bf16, 16, 32 * 128);
                        call.attrs.insert("head_dim".into(), BoundAttr::U32(128));
                        call.attrs.insert("kv_heads".into(), BoundAttr::U32(4));
                        call.attrs
                            .insert("sm_scale".into(), BoundAttr::F32(0.08838835));
                        call.attrs.insert("ratio".into(), BoundAttr::U32(16));
                        call.attrs.insert("per_head".into(), BoundAttr::Bool(false));
                        call.attrs.insert("o_rows".into(), BoundAttr::U32(16));
                        call.attrs.insert("num_requests".into(), BoundAttr::U32(2));
                        call.attrs.insert("kv_page_size".into(), BoundAttr::U32(16));
                        call.attrs
                            .insert("kv_max_pages_per_request".into(), BoundAttr::U32(128));
                        call.attrs.insert(
                            "kv_page_stride_k_elems".into(),
                            BoundAttr::U32(16 * 4 * 128),
                        );
                        call.attrs.insert(
                            "kv_page_stride_v_elems".into(),
                            BoundAttr::U32(16 * 4 * 128),
                        );
                    }
                    "attn.pool_state_write" => {
                        set_slot(&mut call, "kv", Dtype::Bf16, 16, 512);
                        set_slot(&mut call, "score", Dtype::Bf16, 16, 512);
                        set_slot(&mut call, "write_page", Dtype::U32, 16, 1);
                        set_slot(&mut call, "write_offset", Dtype::U32, 16, 1);
                        call.attrs.insert("head_dim".into(), BoundAttr::U32(512));
                        call.attrs.insert("ratio".into(), BoundAttr::U32(4));
                        call.attrs.insert("rows".into(), BoundAttr::U32(16));
                        call.attrs.insert("state_pitch".into(), BoundAttr::U32(512));
                        call.attrs.insert("kv_page_size".into(), BoundAttr::U32(16));
                        call.attrs
                            .insert("kv_slab_stride".into(), BoundAttr::I32(16 * 512));
                    }
                    "attn.pool_gather" => {
                        set_slot(&mut call, "boundary_pos", Dtype::I32, 16, 1);
                        set_slot(&mut call, "boundary_req", Dtype::I32, 16, 1);
                        set_slot(&mut call, "ape", Dtype::F32, 4, 512);
                        set_slot(&mut call, "entries", Dtype::Bf16, 16, 512);
                        call.attrs.insert("head_dim".into(), BoundAttr::U32(512));
                        call.attrs.insert("ratio".into(), BoundAttr::U32(4));
                        call.attrs.insert("rows".into(), BoundAttr::U32(16));
                        call.attrs.insert("state_pitch".into(), BoundAttr::U32(512));
                        call.attrs.insert("ape_width".into(), BoundAttr::U32(512));
                        call.attrs.insert("kv_page_size".into(), BoundAttr::U32(16));
                        call.attrs
                            .insert("kv_slab_stride".into(), BoundAttr::I32(16 * 512));
                    }
                    "attn.index_topk" => {
                        call.dtypes.remove("weights");
                        call.rows.remove("weights");
                        call.cols.remove("weights");
                        set_slot(&mut call, "q", Dtype::Bf16, 16, 16 * 128);
                        set_slot(&mut call, "selection", Dtype::I32, 16, 64);
                        call.attrs
                            .insert("score_kind".into(), BoundAttr::Str("pooled".into()));
                        call.attrs.insert("heads".into(), BoundAttr::U32(16));
                        call.attrs.insert("head_dim".into(), BoundAttr::U32(128));
                        call.attrs.insert("top_k".into(), BoundAttr::U32(64));
                        call.attrs.insert("ratio".into(), BoundAttr::U32(4));
                        call.attrs.insert("rows".into(), BoundAttr::U32(16));
                        call.attrs.insert("num_requests".into(), BoundAttr::U32(2));
                        call.attrs
                            .insert("kv_keys_dtype".into(), BoundAttr::Str("bf16".into()));
                        call.attrs
                            .insert("kv_layout_hnd".into(), BoundAttr::Bool(false));
                        call.attrs
                            .insert("kv_seq_stride".into(), BoundAttr::U32(128));
                        call.attrs.insert("kv_page_size".into(), BoundAttr::U32(16));
                        call.attrs
                            .insert("kv_page_stride_k_elems".into(), BoundAttr::U32(16 * 128));
                        call.attrs
                            .insert("kv_max_pages_per_request".into(), BoundAttr::U32(64));
                    }
                    "fused.layer_scale_add" => {
                        set_slot(&mut call, "ls", Dtype::F32, 1, 128);
                    }
                    "fused.index_rope" => {
                        set_slot(&mut call, "q", Dtype::Bf16, 16, 16 * 128);
                        set_slot(&mut call, "positions", Dtype::I32, 16, 1);
                        set_slot(&mut call, "q_out", Dtype::Bf16, 16, 16 * 128);
                        call.attrs.insert("heads".into(), BoundAttr::U32(16));
                        call.attrs.insert("head_dim".into(), BoundAttr::U32(128));
                        call.attrs.insert("rope_dim".into(), BoundAttr::U32(64));
                        call.attrs.insert("theta".into(), BoundAttr::F32(10000.0));
                    }
                    "fused.index_layernorm_rope" => {
                        set_slot(&mut call, "k", Dtype::Bf16, 16, 128);
                        set_slot(&mut call, "positions", Dtype::I32, 16, 1);
                        set_slot(&mut call, "weight", Dtype::Bf16, 1, 128);
                        set_slot(&mut call, "bias", Dtype::Bf16, 1, 128);
                        set_slot(&mut call, "k_out", Dtype::Bf16, 16, 128);
                        call.attrs.insert("eps".into(), BoundAttr::F32(1e-6));
                        call.attrs.insert("rope_dim".into(), BoundAttr::U32(64));
                        call.attrs.insert("theta".into(), BoundAttr::F32(10000.0));
                    }
                    "attn.mla_paged" => {
                        set_slot(&mut call, "q", Dtype::Bf16, 16, 64 * 512);
                        set_slot(&mut call, "q_pe", Dtype::Bf16, 16, 64 * 64);
                        set_slot(&mut call, "selection", Dtype::I32, 16, 128);
                        set_slot(&mut call, "o", Dtype::Bf16, 16, 64 * 512);
                        set_slot(&mut call, "lse", Dtype::F32, 16, 64);
                        call.attrs.insert("heads".into(), BoundAttr::U32(64));
                        call.attrs
                            .insert("kv_lora_rank".into(), BoundAttr::U32(512));
                        call.attrs
                            .insert("sm_scale".into(), BoundAttr::F32(0.08838835));
                        call.attrs.insert("causal".into(), BoundAttr::Bool(true));
                        call.attrs.insert("window".into(), BoundAttr::U32(0));
                        call.attrs.insert("o_rows".into(), BoundAttr::U32(16));
                        call.attrs.insert("num_requests".into(), BoundAttr::U32(2));
                        call.attrs
                            .insert("kv_keys_dtype".into(), BoundAttr::Str("bf16".into()));
                        call.attrs.insert("kv_page_size".into(), BoundAttr::U32(16));
                        call.attrs
                            .insert("kv_page_stride_k_elems".into(), BoundAttr::U32(16 * 512));
                        call.attrs
                            .insert("kv_page_stride_v_elems".into(), BoundAttr::U32(16 * 64));
                    }
                    "fused.qkv_fused_qknorm_rope_vnorm_write" => {
                        set_slot(&mut call, "packed", Dtype::Bf16, 16, (8 + 2 * 2) * 128);
                        set_slot(&mut call, "positions", Dtype::I32, 16, 1);
                        set_slot(&mut call, "write_page", Dtype::U32, 16, 1);
                        set_slot(&mut call, "write_offset", Dtype::U32, 16, 1);
                        set_slot(&mut call, "q_norm", Dtype::Bf16, 1, 128);
                        set_slot(&mut call, "k_norm", Dtype::Bf16, 1, 128);
                        set_slot(&mut call, "q", Dtype::Bf16, 16, 8 * 128);
                        call.attrs
                            .insert("form".into(), BoundAttr::Str("weighted_v".into()));
                        call.attrs.insert("head_dim".into(), BoundAttr::U32(128));
                        call.attrs.insert("q_width".into(), BoundAttr::U32(8 * 128));
                        call.attrs
                            .insert("kv_width".into(), BoundAttr::U32(2 * 128));
                        call.attrs
                            .insert("rope_kind".into(), BoundAttr::Str("full".into()));
                        call.attrs.insert("theta".into(), BoundAttr::F32(10000.0));
                        call.attrs.insert("eps".into(), BoundAttr::F32(1e-6));
                        call.attrs.insert("kv_cells".into(), BoundAttr::U32(256));
                        call.attrs.insert("kv_bf16".into(), BoundAttr::Bool(true));
                        call.attrs
                            .insert("kv_layout_hnd".into(), BoundAttr::Bool(false));
                        call.attrs
                            .insert("kv_has_envelopes".into(), BoundAttr::Bool(false));
                        call.attrs.insert("kv_page_size".into(), BoundAttr::U32(16));
                        call.attrs.insert(
                            "kv_page_stride_k_elems".into(),
                            BoundAttr::U32(16 * 2 * 128),
                        );
                        call.attrs.insert(
                            "kv_page_stride_v_elems".into(),
                            BoundAttr::U32(16 * 2 * 128),
                        );
                    }
                    "attn.window_sink" => {
                        set_slot(&mut call, "q", Dtype::Bf16, 16, 64 * 512);
                        set_slot(&mut call, "positions", Dtype::I32, 16, 1);
                        set_slot(&mut call, "request_of_token", Dtype::I32, 16, 1);
                        set_slot(&mut call, "sink", Dtype::F32, 1, 64);
                        set_slot(&mut call, "o", Dtype::Bf16, 16, 64 * 512);
                        call.attrs.insert("window".into(), BoundAttr::U32(512));
                        call.attrs.insert("head_dim".into(), BoundAttr::U32(512));
                        call.attrs
                            .insert("sm_scale".into(), BoundAttr::F32(0.04419417));
                        call.attrs.insert("o_rows".into(), BoundAttr::U32(16));
                        call.attrs
                            .insert("kv_keys_dtype".into(), BoundAttr::Str("bf16".into()));
                        call.attrs
                            .insert("kv_layout_hnd".into(), BoundAttr::Bool(false));
                        call.attrs
                            .insert("kv_seq_stride".into(), BoundAttr::U32(512));
                        call.attrs.insert("kv_page_size".into(), BoundAttr::U32(16));
                        call.attrs
                            .insert("kv_page_stride_k_elems".into(), BoundAttr::U32(16 * 512));
                    }
                    "fused.hc_gates" => {
                        set_slot(&mut call, "mixes", Dtype::F32, 16, 24);
                        set_slot(&mut call, "streams", Dtype::Bf16, 16, 4 * 256);
                        set_slot(&mut call, "scale", Dtype::F32, 1, 3);
                        set_slot(&mut call, "base", Dtype::F32, 1, 24);
                        set_slot(&mut call, "x", Dtype::Bf16, 16, 256);
                        set_slot(&mut call, "post", Dtype::F32, 16, 4);
                        set_slot(&mut call, "comb", Dtype::F32, 16, 16);
                        call.attrs
                            .insert("independent".into(), BoundAttr::Bool(false));
                        call.attrs.insert("streams".into(), BoundAttr::U32(4));
                        call.attrs.insert("gate_eps".into(), BoundAttr::F32(1e-6));
                        call.attrs.insert("alpha".into(), BoundAttr::F32(2.0));
                        call.attrs.insert("sinkhorn".into(), BoundAttr::U32(20));
                    }
                    "fused.hc_gates_norm" => {
                        set_slot(&mut call, "mixes", Dtype::F32, 16, 24);
                        set_slot(&mut call, "streams", Dtype::Bf16, 16, 4 * 256);
                        set_slot(&mut call, "scale", Dtype::F32, 1, 3);
                        set_slot(&mut call, "base", Dtype::F32, 1, 24);
                        set_slot(&mut call, "weight", Dtype::Bf16, 1, 256);
                        set_slot(&mut call, "post", Dtype::F32, 16, 4);
                        set_slot(&mut call, "comb", Dtype::F32, 16, 16);
                        set_slot(&mut call, "y", Dtype::Bf16, 16, 256);
                        call.attrs.insert("streams".into(), BoundAttr::U32(4));
                        call.attrs.insert("gate_eps".into(), BoundAttr::F32(1e-6));
                        call.attrs.insert("alpha".into(), BoundAttr::F32(2.0));
                        call.attrs.insert("sinkhorn".into(), BoundAttr::U32(20));
                        call.attrs.insert("norm_eps".into(), BoundAttr::F32(1e-5));
                    }
                    "fused.hc_fold" => {
                        set_slot(&mut call, "x", Dtype::Bf16, 16, 256);
                        set_slot(&mut call, "streams", Dtype::Bf16, 16, 4 * 256);
                        set_slot(&mut call, "post_mix", Dtype::F32, 16, 4);
                        set_slot(&mut call, "comb_mix", Dtype::F32, 16, 16);
                        set_slot(&mut call, "y", Dtype::Bf16, 16, 4 * 256);
                    }
                    "fused.hc_collapse" => {
                        set_slot(&mut call, "mixes", Dtype::F32, 16, 4);
                        set_slot(&mut call, "streams", Dtype::Bf16, 16, 4 * 256);
                        set_slot(&mut call, "scale", Dtype::F32, 1, 1);
                        set_slot(&mut call, "base", Dtype::F32, 1, 4);
                        set_slot(&mut call, "y", Dtype::Bf16, 16, 256);
                        call.attrs.insert("streams".into(), BoundAttr::U32(4));
                        call.attrs.insert("hc_eps".into(), BoundAttr::F32(1e-6));
                    }
                    "fused.hc_prenorm_project" => {
                        set_slot(&mut call, "streams", Dtype::Bf16, 16, 4 * 256);
                        set_slot(&mut call, "weight", Dtype::F32, 24, 4 * 256);
                        set_slot(&mut call, "mixes", Dtype::F32, 16, 24);
                        call.attrs.insert("eps".into(), BoundAttr::F32(1e-6));
                        call.attrs.insert("streams".into(), BoundAttr::U32(4));
                    }
                    "fused.hc_pre" => {
                        set_slot(&mut call, "streams", Dtype::Bf16, 16, 4 * 256);
                        set_slot(&mut call, "plane", Dtype::F32, 24, 4 * 256);
                        set_slot(&mut call, "scale", Dtype::F32, 1, 3);
                        set_slot(&mut call, "base", Dtype::F32, 1, 24);
                        set_slot(&mut call, "weight", Dtype::Bf16, 1, 256);
                        set_slot(&mut call, "post", Dtype::F32, 16, 4);
                        set_slot(&mut call, "comb", Dtype::F32, 16, 16);
                        set_slot(&mut call, "y", Dtype::Bf16, 16, 256);
                        call.attrs.insert("mix_eps".into(), BoundAttr::F32(1e-6));
                        call.attrs.insert("streams".into(), BoundAttr::U32(4));
                        call.attrs.insert("gate_eps".into(), BoundAttr::F32(1e-6));
                        call.attrs.insert("alpha".into(), BoundAttr::F32(2.0));
                        call.attrs.insert("sinkhorn".into(), BoundAttr::U32(20));
                        call.attrs.insert("norm_eps".into(), BoundAttr::F32(1e-5));
                    }
                    "fused.hc_fold_pre" => {
                        call.bucket_rows = 128;
                        set_slot(&mut call, "x", Dtype::Bf16, 128, 1024);
                        set_slot(&mut call, "residual", Dtype::Bf16, 128, 4096);
                        set_slot(&mut call, "post_in", Dtype::F32, 128, 4);
                        set_slot(&mut call, "comb_in", Dtype::F32, 128, 16);
                        set_slot(&mut call, "plane", Dtype::F32, 24, 4096);
                        set_slot(&mut call, "scale", Dtype::F32, 1, 3);
                        set_slot(&mut call, "base", Dtype::F32, 1, 24);
                        set_slot(&mut call, "weight", Dtype::Bf16, 1, 1024);
                        set_slot(&mut call, "folded", Dtype::Bf16, 128, 4096);
                        set_slot(&mut call, "post", Dtype::F32, 128, 4);
                        set_slot(&mut call, "comb", Dtype::F32, 128, 16);
                        set_slot(&mut call, "y", Dtype::Bf16, 128, 1024);
                        call.attrs.insert("mix_eps".into(), BoundAttr::F32(1e-6));
                        call.attrs.insert("streams".into(), BoundAttr::U32(4));
                        call.attrs.insert("gate_eps".into(), BoundAttr::F32(1e-6));
                        call.attrs.insert("alpha".into(), BoundAttr::F32(2.0));
                        call.attrs.insert("sinkhorn".into(), BoundAttr::U32(20));
                        call.attrs.insert("norm_eps".into(), BoundAttr::F32(1e-5));
                        call.tuning
                            .insert("hc_mega_from".into(), BoundAttr::U32(43));
                        call.tuning
                            .insert("hc_mega_until".into(), BoundAttr::U32(1120));
                    }
                    "fused.hc_fold_pre_shifted" | "fused.hc_pre_shifted" => {
                        let streams = if spec.symbol == "fused.hc_fold_pre_shifted" {
                            set_slot(&mut call, "x", Dtype::Bf16, 16, 256);
                            set_slot(&mut call, "post_in", Dtype::F32, 16, 4);
                            set_slot(&mut call, "comb_in", Dtype::F32, 16, 16);
                            set_slot(&mut call, "folded", Dtype::Bf16, 16, 4 * 256);
                            "residual"
                        } else {
                            "streams"
                        };
                        set_slot(&mut call, streams, Dtype::Bf16, 16, 4 * 256);
                        set_slot(&mut call, "plane", Dtype::F32, 24, 4 * 256);
                        set_slot(&mut call, "scale", Dtype::F32, 1, 3);
                        set_slot(&mut call, "base", Dtype::F32, 1, 24);
                        set_slot(&mut call, "prev", Dtype::F32, 16, 24);
                        set_slot(&mut call, "prev_scale", Dtype::F32, 1, 3);
                        set_slot(&mut call, "prev_base", Dtype::F32, 1, 24);
                        set_slot(&mut call, "weight", Dtype::Bf16, 1, 256);
                        set_slot(&mut call, "mixes", Dtype::F32, 16, 24);
                        set_slot(&mut call, "post", Dtype::F32, 16, 4);
                        set_slot(&mut call, "comb", Dtype::F32, 16, 16);
                        set_slot(&mut call, "y", Dtype::Bf16, 16, 256);
                        call.attrs.insert("mix_eps".into(), BoundAttr::F32(1e-6));
                        call.attrs.insert("streams".into(), BoundAttr::U32(4));
                        call.attrs.insert("gate_eps".into(), BoundAttr::F32(1e-6));
                        call.attrs.insert("alpha".into(), BoundAttr::F32(2.0));
                        call.attrs.insert("sinkhorn".into(), BoundAttr::U32(20));
                        call.attrs.insert("norm_eps".into(), BoundAttr::F32(1e-5));
                        call.attrs
                            .insert("prev_gate_eps".into(), BoundAttr::F32(1e-6));
                    }
                    "fused.pool_attention" | "fused.pool_attention_floored" => {
                        call.bucket_rows = 16;
                        set_slot(&mut call, "q", Dtype::Bf16, 16, 64 * 512);
                        set_slot(&mut call, "positions", Dtype::I32, 16, 1);
                        set_slot(&mut call, "requests", Dtype::I32, 16, 1);
                        set_slot(&mut call, "sink", Dtype::F32, 1, 64);
                        set_slot(&mut call, "o_out", Dtype::Bf16, 16, 64 * 512);
                        for drop_slot in ["selection", "floor"] {
                            call.dtypes.remove(drop_slot);
                            call.rows.remove(drop_slot);
                            call.cols.remove(drop_slot);
                        }
                        call.attrs.insert("d".into(), BoundAttr::U32(512));
                        call.attrs.insert("heads".into(), BoundAttr::U32(64));
                        call.attrs.insert("kv_heads".into(), BoundAttr::U32(1));
                        call.attrs.insert("ratio".into(), BoundAttr::U32(4));
                        call.attrs
                            .insert("sm_scale".into(), BoundAttr::F32(0.044_194_17));
                        call.attrs.insert("window".into(), BoundAttr::U32(128));
                        call.attrs.insert("top_k".into(), BoundAttr::U32(0));
                        call.attrs.insert("rotated".into(), BoundAttr::Bool(false));
                        call.attrs.insert("kv_page_size".into(), BoundAttr::U32(16));
                        call.attrs
                            .insert("kv_seq_stride".into(), BoundAttr::U32(512));
                        call.attrs
                            .insert("kv_layout_hnd".into(), BoundAttr::Bool(false));
                        call.attrs.insert("kv_packed".into(), BoundAttr::Bool(true));
                        call.attrs
                            .insert("kv_keys_dtype".into(), BoundAttr::Str("bf16".into()));
                        call.attrs.insert("kv_cells".into(), BoundAttr::U32(1024));
                    }
                    "fused.norm_gate" => {
                        set_slot(&mut call, "x", Dtype::Bf16, 16, 512);
                        set_slot(&mut call, "scale", Dtype::Bf16, 1, 512);
                        set_slot(&mut call, "res", Dtype::Bf16, 16, 512);
                        set_slot(&mut call, "gate", Dtype::F32, 1, 512);
                        set_slot(&mut call, "next_weight", Dtype::Bf16, 1, 512);
                        set_slot(&mut call, "y", Dtype::Bf16, 16, 512);
                        set_slot(&mut call, "z", Dtype::Bf16, 16, 512);
                        call.attrs.insert("eps".into(), BoundAttr::F32(1e-6));
                        call.attrs.insert("temperature".into(), BoundAttr::F32(1.0));
                        call.attrs.insert("next_eps".into(), BoundAttr::F32(1e-6));
                        call.attrs
                            .insert("next_plus_one".into(), BoundAttr::Bool(false));
                    }
                    "fused.norm_rope" => {
                        set_slot(&mut call, "x", Dtype::Bf16, 16, 4 * 128);
                        set_slot(&mut call, "positions", Dtype::I32, 16, 1);
                        set_slot(&mut call, "weight", Dtype::Bf16, 1, 128);
                        set_slot(&mut call, "q_out", Dtype::Bf16, 16, 4 * 128);
                        // The spec's form names which pairs it rotates
                        // (`last`, or Gemma's shared-KV query's `first`).
                        let rotated = if spec.form == "first" {
                            "first"
                        } else {
                            "last"
                        };
                        call.attrs
                            .insert("rotated".into(), BoundAttr::Str(rotated.into()));
                        call.attrs.insert("head_dim".into(), BoundAttr::U32(128));
                        call.attrs.insert("rotary_dim".into(), BoundAttr::U32(64));
                        call.attrs.insert("span".into(), BoundAttr::U32(64));
                        call.attrs.insert("theta".into(), BoundAttr::F32(10000.0));
                        call.attrs.insert("eps".into(), BoundAttr::F32(1e-6));
                        call.attrs
                            .insert("interleaved".into(), BoundAttr::Bool(true));
                        call.attrs.insert("inverse".into(), BoundAttr::Bool(false));
                        call.tuning.insert("rows_vec".into(), BoundAttr::Bool(true));
                    }
                    "fused.norm_rope_last_append" => {
                        set_slot(&mut call, "x", Dtype::Bf16, 16, 512);
                        set_slot(&mut call, "weight", Dtype::Bf16, 1, 512);
                        set_slot(&mut call, "positions", Dtype::I32, 16, 1);
                        set_slot(&mut call, "write_page", Dtype::U32, 16, 1);
                        set_slot(&mut call, "write_offset", Dtype::U32, 16, 1);
                        call.attrs.insert("head_dim".into(), BoundAttr::U32(512));
                        call.attrs.insert("rotary_dim".into(), BoundAttr::U32(64));
                        call.attrs.insert("theta".into(), BoundAttr::F32(10000.0));
                        call.attrs.insert("eps".into(), BoundAttr::F32(1e-6));
                        call.attrs
                            .insert("interleaved".into(), BoundAttr::Bool(true));
                        call.attrs.insert("inverse".into(), BoundAttr::Bool(false));
                        call.attrs
                            .insert("kv_keys_dtype".into(), BoundAttr::Str("u8".into()));
                        call.attrs
                            .insert("kv_layout_hnd".into(), BoundAttr::Bool(false));
                        call.attrs
                            .insert("kv_seq_stride".into(), BoundAttr::U32(584));
                        call.attrs.insert("kv_page_size".into(), BoundAttr::U32(16));
                        call.attrs
                            .insert("kv_page_stride_k_elems".into(), BoundAttr::U32(16 * 584));
                        call.tuning.insert("rows_vec".into(), BoundAttr::Bool(true));
                    }
                    "fused.norm_rope_pair" => {
                        set_slot(&mut call, "q", Dtype::Bf16, 16, 64 * 512);
                        set_slot(&mut call, "kv", Dtype::Bf16, 16, 512);
                        set_slot(&mut call, "weight", Dtype::Bf16, 1, 512);
                        set_slot(&mut call, "positions", Dtype::I32, 16, 1);
                        set_slot(&mut call, "write_page", Dtype::U32, 16, 1);
                        set_slot(&mut call, "write_offset", Dtype::U32, 16, 1);
                        set_slot(&mut call, "q_out", Dtype::Bf16, 16, 64 * 512);
                        call.attrs.insert("head_dim".into(), BoundAttr::U32(512));
                        call.attrs.insert("rotary_dim".into(), BoundAttr::U32(64));
                        call.attrs.insert("theta".into(), BoundAttr::F32(10000.0));
                        call.attrs.insert("q_eps".into(), BoundAttr::F32(1e-6));
                        call.attrs.insert("kv_eps".into(), BoundAttr::F32(1e-6));
                        call.attrs
                            .insert("interleaved".into(), BoundAttr::Bool(true));
                        call.attrs.insert("inverse".into(), BoundAttr::Bool(false));
                        call.attrs
                            .insert("kv_keys_dtype".into(), BoundAttr::Str("u8".into()));
                        call.attrs
                            .insert("kv_layout_hnd".into(), BoundAttr::Bool(false));
                        call.attrs
                            .insert("kv_seq_stride".into(), BoundAttr::U32(584));
                        call.attrs.insert("kv_page_size".into(), BoundAttr::U32(16));
                        call.attrs
                            .insert("kv_page_stride_k_elems".into(), BoundAttr::U32(16 * 584));
                        call.tuning.insert("rows_vec".into(), BoundAttr::Bool(true));
                    }
                    "linear.matmul" => {
                        set_slot(&mut call, "act", Dtype::Bf16, 16, 256);
                        set_slot(&mut call, "w", Dtype::Bf16, 128, 256);
                        set_slot(&mut call, "y", Dtype::Bf16, 16, 128);
                        call.attrs.insert("logits".into(), BoundAttr::Bool(false));
                    }
                    "linear.batched_matmul" => {
                        set_slot(&mut call, "act", Dtype::Bf16, 16, 8 * 64);
                        set_slot(&mut call, "w", Dtype::Bf16, 8 * 32, 64);
                        set_slot(&mut call, "y", Dtype::Bf16, 16, 8 * 32);
                        call.attrs.insert("heads".into(), BoundAttr::U32(8));
                        call.attrs.insert("k".into(), BoundAttr::U32(64));
                        call.attrs.insert("n".into(), BoundAttr::U32(32));
                        call.attrs
                            .insert("w_transposed".into(), BoundAttr::Bool(true));
                    }
                    "linear.group_routes" => {
                        set_slot(&mut call, "routes", Dtype::I32, 16, 4);
                        call.attrs.insert("groups".into(), BoundAttr::U32(4));
                    }
                    "linear.matmul_grouped" => {
                        set_slot(&mut call, "x", Dtype::Bf16, 16, 4 * 64);
                        set_slot(&mut call, "w", Dtype::Bf16, 4 * 32, 64);
                        set_slot(&mut call, "y", Dtype::Bf16, 16, 4 * 32);
                        call.attrs.insert("groups".into(), BoundAttr::U32(4));
                    }
                    "linear.moe_route" => {
                        for k in ["bias", "scale", "ids", "table"] {
                            call.dtypes.remove(k);
                            call.rows.remove(k);
                            call.cols.remove(k);
                            call.attrs.remove(k);
                        }
                        set_slot(&mut call, "logits", Dtype::Bf16, 16, 64);
                        set_slot(&mut call, "routes", Dtype::I32, 16, 4);
                        set_slot(&mut call, "weights", Dtype::F32, 16, 4);
                        call.attrs
                            .insert("score_kind".into(), BoundAttr::Str("softmax".into()));
                        call.attrs.insert("experts".into(), BoundAttr::U32(64));
                        call.attrs.insert("top_k".into(), BoundAttr::U32(4));
                    }
                    "linear.weighted_sum" => {
                        call.dtypes.remove("shared");
                        call.rows.remove("shared");
                        call.cols.remove("shared");
                        set_slot(&mut call, "routed", Dtype::Bf16, 64, 256);
                        set_slot(&mut call, "weights", Dtype::F32, 16, 4);
                        set_slot(&mut call, "y", Dtype::Bf16, 16, 256);
                        call.attrs.insert("aligned16".into(), BoundAttr::Bool(true));
                    }
                    "linear.indexed_matmul" => {
                        set_slot(&mut call, "x", Dtype::Bf16, 16, 256);
                        set_slot(&mut call, "bank", Dtype::Bf16, 8, 128 * 256);
                        set_slot(&mut call, "routes", Dtype::I32, 16, 4);
                        set_slot(&mut call, "y", Dtype::Bf16, 64, 128);
                    }
                    "linear.rel_bias" => {
                        set_slot(&mut call, "x", Dtype::Bf16, 16, 8 * 32);
                        set_slot(&mut call, "w", Dtype::Bf16, 32, 64);
                        set_slot(&mut call, "y", Dtype::F32, 16, 8 * 64);
                        call.attrs.insert("heads".into(), BoundAttr::U32(8));
                        call.attrs.insert("d_rel".into(), BoundAttr::U32(32));
                        call.attrs.insert("extent".into(), BoundAttr::U32(64));
                    }
                    "linear.matmul_kquant" => {
                        set_slot(&mut call, "act", Dtype::Bf16, 4, 256);
                        set_slot(&mut call, "w", Dtype::U8, 128, 144);
                        set_slot(&mut call, "y", Dtype::Bf16, 4, 128);
                    }
                    "linear.matmul_fp8_gemv" => {
                        set_slot(&mut call, "act", Dtype::Bf16, 2, 1024);
                        set_slot(&mut call, "w", Dtype::E4m3, 128, 1024);
                        set_slot(&mut call, "scales", Dtype::U8, 128, 8);
                        set_slot(&mut call, "y", Dtype::Bf16, 2, 128);
                        call.attrs.insert("gran".into(), BoundAttr::U32(128));
                        call.attrs.insert("aligned16".into(), BoundAttr::Bool(true));
                        call.tuning
                            .insert("gemm_fp8_gemv_until".into(), BoundAttr::U32(4));
                    }
                    "linear.matmul_affine" => {
                        set_slot(&mut call, "act", Dtype::Bf16, 4, 256);
                        set_slot(&mut call, "w", Dtype::U8, 128, 128);
                        set_slot(&mut call, "y", Dtype::Bf16, 4, 128);
                        call.attrs.insert("tiled".into(), BoundAttr::Bool(true));
                        call.attrs.insert("bits".into(), BoundAttr::U32(4));
                        call.attrs.insert("group".into(), BoundAttr::U32(64));
                        call.attrs
                            .insert("offset_kind".into(), BoundAttr::Str("post".into()));
                        call.attrs
                            .insert("factor_f16".into(), BoundAttr::Bool(false));
                        call.attrs
                            .insert("has_biases".into(), BoundAttr::Bool(true));
                        call.attrs
                            .insert("use_dense".into(), BoundAttr::Bool(false));
                        call.attrs.insert("logits".into(), BoundAttr::Bool(false));
                    }
                    "linear.matmul_nvfp4" => {
                        set_slot(&mut call, "act", Dtype::Bf16, 4, 256);
                        set_slot(&mut call, "w", Dtype::Nvfp4, 128, 128);
                        set_slot(&mut call, "y", Dtype::Bf16, 4, 128);
                        call.attrs.insert("logits".into(), BoundAttr::Bool(false));
                    }
                    "linear.matmul_fp8_w8a16" => {
                        set_slot(&mut call, "act", Dtype::Bf16, 8, 512);
                        set_slot(&mut call, "w", Dtype::E4m3, 128, 512);
                        set_slot(&mut call, "scales", Dtype::U8, 128, 4);
                        set_slot(&mut call, "y", Dtype::Bf16, 8, 128);
                        call.attrs.insert("gran".into(), BoundAttr::U32(128));
                        call.attrs.insert("aligned16".into(), BoundAttr::Bool(true));
                    }
                    "fused.lora_shrink_expand" => {
                        set_slot(&mut call, "x", Dtype::Bf16, 8, 256);
                        set_slot(&mut call, "bank_a", Dtype::Bf16, 16, 256);
                        set_slot(&mut call, "bank_b", Dtype::Bf16, 128, 16);
                        set_slot(&mut call, "routes", Dtype::I32, 8, 1);
                        set_slot(&mut call, "y", Dtype::Bf16, 8, 128);
                        set_slot(&mut call, "y_out", Dtype::Bf16, 8, 128);
                        call.attrs.insert("scaling".into(), BoundAttr::F32(1.0));
                        call.attrs.insert("seg_count".into(), BoundAttr::U32(0));
                        call.attrs.insert("seg_cap".into(), BoundAttr::U32(0));
                        call.attrs.insert("seg_max_rows".into(), BoundAttr::U32(0));
                    }
                    "linear.moe_select_quant" => {
                        call.dtypes.remove("bias");
                        call.rows.remove("bias");
                        call.cols.remove("bias");
                        set_slot(&mut call, "x", Dtype::Bf16, 4, 256);
                        set_slot(&mut call, "bank", Dtype::U8, 8, 128 * 128);
                        set_slot(&mut call, "routes", Dtype::I32, 4, 2);
                        set_slot(&mut call, "y", Dtype::Bf16, 8, 128);
                        call.attrs
                            .insert("kind".into(), BoundAttr::Str("mxfp4".into()));
                        call.attrs.insert("bits".into(), BoundAttr::U32(0));
                        call.attrs.insert("group".into(), BoundAttr::U32(0));
                        call.attrs.insert("tabled".into(), BoundAttr::Bool(false));
                    }
                    "fused.res_blend" => {
                        for slot in ["prefix", "norm", "proj", "b0"] {
                            set_slot(&mut call, slot, Dtype::Bf16, 16, 128);
                        }
                    }
                    "fused.message_mix" => {
                        for slot in ["h", "m", "forget", "gain"] {
                            set_slot(&mut call, slot, Dtype::Bf16, 16, 128);
                        }
                    }
                    "fused.gdn_step" => {
                        // Qwen3.5-0.8B's block: 16 key and 16 value heads of 128.
                        set_slot(&mut call, "qkvz", Dtype::Bf16, 1, 8192);
                        set_slot(&mut call, "conv_weight", Dtype::Bf16, 6144, 4);
                        set_slot(&mut call, "ba", Dtype::Bf16, 1, 32);
                        set_slot(&mut call, "dt_bias", Dtype::Bf16, 1, 16);
                        set_slot(&mut call, "a_log", Dtype::F32, 1, 16);
                        set_slot(&mut call, "qkv", Dtype::Bf16, 1, 6144);
                        set_slot(&mut call, "z", Dtype::Bf16, 1, 2048);
                        set_slot(&mut call, "y", Dtype::F32, 1, 2048);
                        for (name, v) in [
                            ("width", 6144),
                            ("conv_width", 4),
                            ("dilation", 1),
                            ("k_heads", 16),
                            ("v_heads", 16),
                            ("k_dim", 128),
                            ("v_dim", 128),
                        ] {
                            call.attrs.insert(name.into(), BoundAttr::U32(v));
                        }
                    }
                    "fused.moe_bias_sum" => {
                        // gpt-oss-20b: 2880 wide, four routes a row.
                        set_slot(&mut call, "x", Dtype::Bf16, 1, 2880);
                        set_slot(&mut call, "bias", Dtype::Bf16, 32, 2880);
                        set_slot(&mut call, "routes", Dtype::I32, 1, 4);
                        set_slot(&mut call, "weights", Dtype::F32, 1, 4);
                        set_slot(&mut call, "y", Dtype::Bf16, 1, 2880);
                    }
                    "fused.sink" | "fused.sink_rows" => {
                        set_slot(&mut call, "o", Dtype::Bf16, 16, 512);
                        set_slot(&mut call, "lse", Dtype::F32, 16, 4);
                        set_slot(&mut call, "sink", Dtype::Bf16, 16, 4);
                    }
                    "fused.moe_select_glu" => {
                        call.bucket_rows = 256;
                        set_slot(&mut call, "x", Dtype::Bf16, 256, 256);
                        set_slot(&mut call, "bank", Dtype::Mxfp4, 8, 256 * 256);
                        set_slot(&mut call, "routes", Dtype::I32, 256, 4);
                        set_slot(&mut call, "y", Dtype::Bf16, 1024, 256);
                        call.dtypes.remove("bias");
                        call.rows.remove("bias");
                        call.cols.remove("bias");
                        call.attrs
                            .insert("quantized".into(), BoundAttr::Bool(false));
                        call.attrs.insert("quant".into(), BoundAttr::None);
                        call.attrs
                            .insert("act".into(), BoundAttr::Str("swiglu_alpha".into()));
                        call.attrs.insert("act_param".into(), BoundAttr::F32(1.702));
                        call.attrs.insert("limit".into(), BoundAttr::F32(7.0));
                        call.attrs
                            .insert("intermediate".into(), BoundAttr::U32(256));
                        call.tuning
                            .insert("mxfp4_mma_from".into(), BoundAttr::U32(49));
                        call.tuning
                            .insert("mxfp4_mma_until".into(), BoundAttr::U32(65536));
                    }
                    "fused.moe_experts" => {
                        call.bucket_rows = 256;
                        set_slot(&mut call, "x", Dtype::Bf16, 256, 256);
                        set_slot(&mut call, "routes", Dtype::I32, 256, 4);
                        set_slot(&mut call, "weights", Dtype::F32, 256, 4);
                        set_slot(&mut call, "bank", Dtype::Mxfp4, 8, 256 * 256);
                        set_slot(&mut call, "down", Dtype::Mxfp4, 8, 256 * 128);
                        set_slot(&mut call, "y", Dtype::Bf16, 256, 256);
                        for drop_slot in ["bias", "down_bias", "route_scale", "shared", "gate"] {
                            call.dtypes.remove(drop_slot);
                            call.rows.remove(drop_slot);
                            call.cols.remove(drop_slot);
                        }
                        call.attrs
                            .insert("bank_quantized".into(), BoundAttr::Bool(false));
                        call.attrs.insert("bank_quant".into(), BoundAttr::None);
                        call.attrs
                            .insert("down_quantized".into(), BoundAttr::Bool(false));
                        call.attrs.insert("down_quant".into(), BoundAttr::None);
                        call.attrs
                            .insert("act".into(), BoundAttr::Str("swiglu_alpha".into()));
                        call.attrs.insert("act_param".into(), BoundAttr::F32(1.702));
                        call.attrs.insert("limit".into(), BoundAttr::F32(7.0));
                        call.attrs
                            .insert("intermediate".into(), BoundAttr::U32(256));
                        call.attrs
                            .insert("weights_first".into(), BoundAttr::Bool(false));
                        call.attrs
                            .insert("gated_shared".into(), BoundAttr::Bool(false));
                        call.tuning
                            .insert("mxfp4_mma_from".into(), BoundAttr::U32(49));
                        call.tuning
                            .insert("mxfp4_mma_until".into(), BoundAttr::U32(65536));
                    }
                    "fused.moe_mega" => {
                        call.bucket_rows = 16;
                        set_slot(&mut call, "x", Dtype::Bf16, 16, 1024);
                        set_slot(&mut call, "routes", Dtype::I32, 16, 4);
                        set_slot(&mut call, "weights", Dtype::F32, 16, 4);
                        set_slot(&mut call, "bank", Dtype::Bf16, 8, 2 * 256 * 1024);
                        set_slot(&mut call, "down", Dtype::Bf16, 8, 1024 * 256);
                        set_slot(&mut call, "y", Dtype::Bf16, 16, 1024);
                        for drop_slot in ["bank_in_s", "down_in_s", "shared", "gate"] {
                            call.dtypes.remove(drop_slot);
                            call.rows.remove(drop_slot);
                            call.cols.remove(drop_slot);
                        }
                        call.attrs
                            .insert("bank_quantized".into(), BoundAttr::Bool(false));
                        call.attrs.insert("bank_quant".into(), BoundAttr::None);
                        call.attrs
                            .insert("down_quantized".into(), BoundAttr::Bool(false));
                        call.attrs.insert("down_quant".into(), BoundAttr::None);
                        call.attrs
                            .insert("act".into(), BoundAttr::Str("swiglu".into()));
                        call.attrs.insert("act_param".into(), BoundAttr::None);
                        call.attrs.insert("limit".into(), BoundAttr::None);
                        call.attrs
                            .insert("intermediate".into(), BoundAttr::U32(256));
                        call.attrs
                            .insert("weights_first".into(), BoundAttr::Bool(false));
                        call.attrs
                            .insert("gated_shared".into(), BoundAttr::Bool(false));
                    }
                    "fused.rmsnorm_residual_add_rmsnorm_matmul_glu_matmul" => {
                        // Gemma 4 E4B's MLP behind its post-norm residual at
                        // eight rows, where the ROCm kernel serves it.
                        call.bucket_rows = 8;
                        for slot in ["x", "y", "y_out", "out", "t", "weight", "pre_weight"] {
                            set_slot(&mut call, slot, Dtype::Bf16, 8, 2560);
                        }
                        set_slot(&mut call, "gate_up", Dtype::Bf16, 20_480, 2560);
                        set_slot(&mut call, "down", Dtype::Bf16, 2560, 10_240);
                        set_slot(&mut call, "z", Dtype::Bf16, 8, 2560);
                        call.attrs
                            .insert("intermediate".into(), BoundAttr::U32(10_240));
                        call.attrs
                            .insert("act".into(), BoundAttr::Str("geglu_tanh".into()));
                    }
                    _ => {}
                }

                let dev_sm100 = DevSnapshot {
                    sm_major: 10,
                    sm_minor: 0,
                    sm_count: 148,
                    max_smem: 232_448,
                    max_smem_optin: 232_448,
                    tcgen05: target == "cuda",
                    warp_block_scale: false,
                    max_cluster: if target == "cuda" { 16 } else { 1 },
                    ..dev.clone()
                };
                let mut call_b1 = call.clone();
                call_b1.bucket_rows = 1;
                let plan = eval_configure_variants(cfg, &call, &dev)
                    .unwrap_or_else(|e| {
                        panic!("[{target}] `{}` configure() errored: {e}", spec.symbol)
                    })
                    .or_else(|| {
                        eval_configure_variants(cfg, &call_b1, &dev).unwrap_or_else(|e| {
                            panic!("[{target}] `{}` configure(b=1) errored: {e}", spec.symbol)
                        })
                    })
                    .or_else(|| {
                        eval_configure_variants(cfg, &call, &dev_sm100).unwrap_or_else(|e| {
                            panic!("[{target}] `{}` configure(sm100) errored: {e}", spec.symbol)
                        })
                    })
                    .unwrap_or_else(|| {
                        panic!(
                            "[{target}] `{}` had 0 matching variants on synthetic input",
                            spec.symbol
                        )
                    });
                assert!(
                    !plan.passes.is_empty(),
                    "[{target}] `{}` returned empty pass list",
                    spec.symbol
                );
                let resolve_rel = |base: &str, rel: &str| -> String {
                    if rel.starts_with("cuda/")
                        || rel.starts_with("rocm/")
                        || rel.starts_with("vulkan/")
                        || rel.starts_with("wgpu/")
                    {
                        return rel.to_owned();
                    }
                    let target_rel = format!("{target}/{rel}");
                    if builtin_kernel_source(&target_rel).is_some() {
                        return target_rel;
                    }
                    let mut parts: Vec<&str> = base
                        .split('/')
                        .filter(|s| !s.is_empty() && *s != ".")
                        .collect();
                    for seg in rel.split('/') {
                        match seg {
                            "" | "." => {}
                            ".." => {
                                parts.pop();
                            }
                            s => parts.push(s),
                        }
                    }
                    parts.join("/")
                };
                let check_pass = |pass: &poem_ir::LaunchPass| {
                    let full = resolve_rel(&cfg.base_dir, &pass.source);
                    let src = builtin_kernel_source(&full).unwrap_or_else(|| {
                        panic!(
                            "[{target}] `{}` launch source `{full}` not embedded in builtin_kernel_source",
                            spec.symbol
                        )
                    });
                    match target {
                        "cuda" | "rocm" => {
                            let base_entry = pass
                                .entry
                                .split('<')
                                .next()
                                .unwrap_or(&pass.entry)
                                .rsplit("::")
                                .next()
                                .unwrap_or(&pass.entry);
                            assert!(
                                src.contains(&pass.entry) || src.contains(base_entry),
                                "[{target}] `{}` entry `{}` (base `{base_entry}`) missing from `{full}`",
                                spec.symbol,
                                pass.entry
                            );
                            if let Some(param_cnt) =
                                abi_check::cuda_or_hip_param_count(src, base_entry)
                            {
                                // `RS_WRITE` lands as two parameters (the flag, then
                                // the mask); every other argument as one.
                                let params: usize = pass
                                    .args
                                    .iter()
                                    .map(|a| {
                                        if matches!(a, poem_ir::LaunchArg::RsWrite { .. }) {
                                            2
                                        } else {
                                            1
                                        }
                                    })
                                    .sum();
                                assert_eq!(
                                    params,
                                    param_cnt,
                                    "[{target}] `{}` entry `{}` in `{full}`: manifest passes {} args, shader takes {param_cnt} params",
                                    spec.symbol,
                                    pass.entry,
                                    pass.args.len()
                                );
                            }
                        }
                        "cerebras" => assert!(
                            src.contains(&format!("fn {}", pass.entry)),
                            "[{target}] `{}` CSL fn `{}` missing from `{full}`",
                            spec.symbol,
                            pass.entry
                        ),
                        "metal" => {
                            let stem = pass
                                .entry
                                .split("_bfloat16")
                                .next()
                                .unwrap_or(&pass.entry)
                                .split("_float32")
                                .next()
                                .unwrap_or(&pass.entry)
                                .split("_float16")
                                .next()
                                .unwrap_or(&pass.entry);
                            // A macro instantiation: `host_name("P_" #name)`
                            // with `name` the rest of the entry
                            // (`instantiate_x(f32_bfloat16, ...)`).
                            let pasted = pass.entry.match_indices('_').any(|(at, _)| {
                                let (prefix, suffix) = (&pass.entry[..=at], &pass.entry[at + 1..]);
                                src.contains(&format!("\"{prefix}\" #"))
                                    && (src.contains(&format!("({suffix},"))
                                        || src.contains(&format!("({suffix})"))
                                        || src.contains(&format!(", {suffix},"))
                                        || src.contains(&format!(", {suffix})")))
                            });
                            assert!(
                                src.contains(&pass.entry)
                                    || pasted
                                    || src.contains(&format!("\"{stem}_\""))
                                    || src.contains(&format!("void {stem}("))
                                    || src.contains(&format!("void {stem}<")),
                                "[{target}] `{}` MSL entry `{}` missing from `{full}`",
                                spec.symbol,
                                pass.entry
                            );
                            if let Some(buf_cnt) =
                                abi_check::metal_buffer_count(src, &pass.entry, stem)
                            {
                                assert_eq!(
                                    pass.args.len(),
                                    buf_cnt,
                                    "[{target}] `{}` MSL entry `{}` in `{full}`: manifest passes {} args, shader declares {buf_cnt} [[buffer(N)]] slots",
                                    spec.symbol,
                                    pass.entry,
                                    pass.args.len()
                                );
                            }
                        }
                        "vulkan" | "wgpu" => {
                            assert!(!src.is_empty(), "[{target}] empty source `{full}`");
                            abi_check::verify_slang_pass_abi(target, &spec.symbol, &full, pass);
                        }
                        _ => assert!(!src.is_empty(), "[{target}] empty source `{full}`"),
                    }
                };
                if let Some(prep) = &plan.step_prepare {
                    check_pass(&prep.pass);
                }
                for op in &plan.passes {
                    if let poem_ir::PassOp::Launch(pass) = op {
                        check_pass(pass);
                    }
                }
                // Exercise additional multi-branch variants on Vulkan/wgpu (unscaled, grouped,
                // learned clamp, split/situ GLU, gated residual_add) so every shader entry's
                // uniform/storage ABI is verified.
                if matches!(target, "vulkan" | "wgpu") {
                    for extra_call in abi_check::extra_gpu_snapshots(&spec.symbol, &call) {
                        if let Some(extra_plan) = eval_configure_variants(cfg, &extra_call, &dev)
                            .unwrap_or_else(|e| {
                                panic!(
                                    "[{target}] `{}` extra configure() errored: {e}",
                                    spec.symbol
                                )
                            })
                        {
                            for op in &extra_plan.passes {
                                if let poem_ir::PassOp::Launch(pass) = op {
                                    check_pass(pass);
                                }
                            }
                        }
                    }
                }
                total_checked += 1;
            }
        }
        assert!(
            total_checked >= 44,
            "expected >= 44 Tier-1 PoemConfigure kernels across 6 backends, got {total_checked}"
        );

        // Verify Phase K3 P2P topology guard: `collective.all_reduce` declines when `ipc_p2p == false`.
        let p2p_ar = builtin_specs("cuda")
            .iter()
            .find(|s| s.symbol == "collective.all_reduce")
            .expect("cuda collective.all_reduce");
        let KernelImpl::PoemConfigure(ar_cfg) = &p2p_ar.impl_ else {
            panic!("expected PoemConfigure on collective.all_reduce");
        };
        let mut ar_call = CallSnapshot {
            symbol: "collective.all_reduce".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        ar_call.dtypes.insert("x".into(), Dtype::Bf16);
        ar_call.cols.insert("x".into(), 128);
        ar_call.attrs.insert("world_size".into(), BoundAttr::U32(2));
        let no_p2p_dev = DevSnapshot {
            target: "cuda".into(),
            ipc_p2p: false,
            ..Default::default()
        };
        assert!(
            eval_configure_variants(ar_cfg, &ar_call, &no_p2p_dev)
                .expect("eval no_p2p")
                .is_none(),
            "collective.all_reduce must decline when dev.ipc_p2p == false"
        );
        let p2p_dev = DevSnapshot {
            target: "cuda".into(),
            ipc_p2p: true,
            ..Default::default()
        };
        assert!(
            eval_configure_variants(ar_cfg, &ar_call, &p2p_dev)
                .expect("eval p2p")
                .is_some(),
            "collective.all_reduce must match when dev.ipc_p2p == true"
        );

        // Verify WebGPU vs Vulkan capability split: `wgpu` declines `fused.layernorm`
        // (4 storage buffers) when `max_storage_buffers < 4`.
        let wgpu_ln = builtin_specs("wgpu")
            .iter()
            .find(|s| s.symbol == "fused.layernorm")
            .expect("wgpu fused.layernorm");
        let KernelImpl::PoemConfigure(cfg) = &wgpu_ln.impl_ else {
            panic!("expected PoemConfigure on wgpu");
        };
        let mut call = CallSnapshot {
            symbol: "fused.layernorm".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        call.dtypes.insert("x".into(), Dtype::Bf16);
        call.dtypes.insert("weight".into(), Dtype::Bf16);
        call.dtypes.insert("bias".into(), Dtype::Bf16);
        call.cols.insert("x".into(), 128);
        let constrained_wgpu = DevSnapshot {
            target: "wgpu".into(),
            max_storage_buffers: 3,
            launch_ns: None,
            cached_gbps: None,
            rows_vec: false,
            max_smem: 16384,
            ..Default::default()
        };
        assert!(
            eval_configure_variants(cfg, &call, &constrained_wgpu)
                .expect("eval constrained wgpu")
                .is_none(),
            "wgpu must decline scaled fused.layernorm when max_storage_buffers < 4"
        );
    }

    #[cfg(all(feature = "star", not(target_arch = "wasm32")))]
    mod abi_check {
        use std::collections::BTreeSet;
        use std::path::PathBuf;
        use std::process::Command;

        use poem::star::pattern::CallSnapshot;
        use poem_ir::{BoundAttr, LaunchArg, LaunchPass};

        fn strip_c_comments(src: &str) -> String {
            let bytes = src.as_bytes();
            let mut out = String::with_capacity(src.len());
            let mut i = 0;
            while i < bytes.len() {
                if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
                    while i < bytes.len() && bytes[i] != b'\n' {
                        i += 1;
                    }
                } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    i += 2;
                    while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                        i += 1;
                    }
                    i = (i + 2).min(bytes.len());
                } else {
                    out.push(bytes[i] as char);
                    i += 1;
                }
            }
            out
        }

        /// The value of a preprocessed unsigned constant expression of
        /// literals, `+ - * /` and parentheses (`(4 * 32)`), or `None`.
        fn const_u32(expr: &str) -> Option<u32> {
            fn sum(t: &[u8], i: &mut usize) -> Option<u32> {
                let mut v = product(t, i)?;
                while let Some(&op @ (b'+' | b'-')) = t.get(*i) {
                    *i += 1;
                    let r = product(t, i)?;
                    v = if op == b'+' {
                        v.checked_add(r)?
                    } else {
                        v.checked_sub(r)?
                    };
                }
                Some(v)
            }
            fn product(t: &[u8], i: &mut usize) -> Option<u32> {
                let mut v = atom(t, i)?;
                while let Some(&op @ (b'*' | b'/')) = t.get(*i) {
                    *i += 1;
                    let r = atom(t, i)?;
                    v = if op == b'*' {
                        v.checked_mul(r)?
                    } else {
                        v.checked_div(r)?
                    };
                }
                Some(v)
            }
            fn atom(t: &[u8], i: &mut usize) -> Option<u32> {
                if t.get(*i) == Some(&b'(') {
                    *i += 1;
                    let v = sum(t, i)?;
                    (t.get(*i) == Some(&b')')).then(|| *i += 1)?;
                    return Some(v);
                }
                let start = *i;
                while t.get(*i).is_some_and(u8::is_ascii_digit) {
                    *i += 1;
                }
                let v: u32 = std::str::from_utf8(&t[start..*i]).ok()?.parse().ok()?;
                // An unsigned literal's `u`/`U` suffix.
                if matches!(t.get(*i), Some(b'u' | b'U')) {
                    *i += 1;
                }
                Some(v)
            }
            let t: Vec<u8> = expr.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
            let mut i = 0;
            let v = sum(&t, &mut i)?;
            (i == t.len()).then_some(v)
        }

        fn extract_paren_body(s: &str, open_paren: usize) -> Option<&str> {
            let bytes = s.as_bytes();
            if bytes.get(open_paren) != Some(&b'(') {
                return None;
            }
            let mut depth = 1usize;
            let mut i = open_paren + 1;
            while i < bytes.len() && depth > 0 {
                match bytes[i] {
                    b'(' => depth += 1,
                    b')' => depth -= 1,
                    _ => {}
                }
                i += 1;
            }
            (depth == 0).then(|| &s[open_paren + 1..i - 1])
        }

        fn expand_object_macro(clean: &str, macro_name: &str) -> Option<String> {
            let mut lines = clean.lines().peekable();
            while let Some(line) = lines.next() {
                let trimmed = line.trim_start();
                let Some(rest) = trimmed.strip_prefix("#define") else {
                    continue;
                };
                let rest = rest.trim_start();
                let Some(after_name) = rest.strip_prefix(macro_name) else {
                    continue;
                };
                if after_name
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_' || c == '(')
                {
                    continue;
                }
                let mut body = after_name.trim().to_owned();
                while body.ends_with('\\') {
                    body.pop();
                    body.push(' ');
                    if let Some(next_line) = lines.next() {
                        body.push_str(next_line.trim());
                    } else {
                        break;
                    }
                }
                return Some(body);
            }
            None
        }

        pub fn cuda_or_hip_param_count(src: &str, entry: &str) -> Option<usize> {
            let clean = strip_c_comments(src);
            let mut search_from = 0usize;
            while let Some(rel) = clean[search_from..].find(entry) {
                let pos = search_from + rel;
                let after = pos + entry.len();
                let prev_ch = clean[..pos].chars().next_back();
                let next_ch = clean[after..].chars().next();
                search_from = after;
                if prev_ch.is_some_and(|c| c.is_ascii_alphanumeric() || c == '_') {
                    continue;
                }
                if next_ch.is_some_and(|c| c.is_ascii_alphanumeric() || c == '_') {
                    continue;
                }
                if !clean[after..].trim_start().starts_with('(') {
                    continue;
                }
                // Confirm `__global__` and `void` precede this `<entry>(` within the signature header
                // (allowing `__launch_bounds__(...)` or `__attribute__(...)` between `void` and `<entry>`).
                let prefix = &clean[pos.saturating_sub(160)..pos];
                if !prefix.contains("__global__") || !prefix.contains("void") {
                    continue;
                }
                let paren_rel = clean[after..].find('(')?;
                let raw_params = extract_paren_body(&clean, after + paren_rel)?.trim();
                let expanded;
                let params = if !raw_params.is_empty()
                    && raw_params != "void"
                    && raw_params
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || c == '_')
                {
                    expanded = expand_object_macro(&clean, raw_params)?;
                    expanded.trim()
                } else {
                    raw_params
                };
                if params.is_empty() || params == "void" {
                    return Some(0);
                }
                let mut depth = 0i32;
                let mut count = 1usize;
                for ch in params.chars() {
                    match ch {
                        '(' | '<' | '[' => depth += 1,
                        ')' | '>' | ']' => depth -= 1,
                        ',' if depth == 0 => count += 1,
                        _ => {}
                    }
                }
                return Some(count);
            }
            None
        }

        pub fn metal_buffer_count(src: &str, entry: &str, stem: &str) -> Option<usize> {
            let clean = strip_c_comments(src);
            let candidates: Vec<&str> = if entry == stem {
                vec![entry]
            } else {
                vec![entry, stem]
            };
            for name in candidates {
                let needle = format!("void {name}");
                let mut search_from = 0usize;
                while let Some(rel) = clean[search_from..].find(&needle) {
                    let pos = search_from + rel;
                    let after = pos + needle.len();
                    search_from = after;
                    let next_ch = clean[after..].chars().next();
                    if next_ch.is_some_and(|c| c.is_ascii_alphanumeric() || c == '_') {
                        continue;
                    }
                    let prefix = &clean[pos.saturating_sub(120)..pos];
                    if !prefix.contains("kernel") {
                        continue;
                    }
                    let paren_rel = clean[after..].find('(')?;
                    let params = extract_paren_body(&clean, after + paren_rel)?;
                    let mut slots = BTreeSet::new();
                    let mut rem = params;
                    while let Some(bpos) = rem.find("[[buffer(") {
                        rem = &rem[bpos + "[[buffer(".len()..];
                        if let Some(end) = rem.find(")]]")
                            && let Ok(idx) = rem[..end].trim().parse::<u32>()
                        {
                            slots.insert(idx);
                        }
                    }
                    if let Some(&max_slot) = slots.last() {
                        return Some(max_slot as usize + 1);
                    }
                }
            }
            None
        }

        fn pass_gpu_abi(pass: &LaunchPass) -> (usize, usize) {
            let mut storage = 0usize;
            let mut scalar_bytes = 0usize;
            for arg in &pass.args {
                match arg {
                    LaunchArg::PoolSegments { .. } => storage += 4,
                    LaunchArg::InPtr { .. }
                    | LaunchArg::InWidePtr { .. }
                    | LaunchArg::InAuxPtr { .. }
                    | LaunchArg::OutPtr { .. }
                    | LaunchArg::OutWidePtr { .. }
                    | LaunchArg::KvPages { .. }
                    | LaunchArg::SeqKvMeta
                    | LaunchArg::StepPlan
                    | LaunchArg::RaggedIndptr { .. }
                    | LaunchArg::ExpertTable { .. }
                    | LaunchArg::ExpertWindowBase { .. }
                    | LaunchArg::TmaMap { .. }
                    | LaunchArg::TmaNull
                    | LaunchArg::ScratchPtr
                    | LaunchArg::ScratchPtrOffset(_)
                    | LaunchArg::ExtraPtr
                    | LaunchArg::ZeroedScratchPtr
                    | LaunchArg::NullPtr => storage += 1,
                    LaunchArg::StateRows { .. } => scalar_bytes += 56,
                    LaunchArg::RsWrite { .. } => {
                        scalar_bytes += 4;
                        storage += 1;
                    }
                    LaunchArg::Tickets { .. } => storage += 1,
                    LaunchArg::DeviceWindowPtr
                    | LaunchArg::GridBase { .. }
                    | LaunchArg::LiveRows
                    | LaunchArg::BucketRows
                    | LaunchArg::Cols { .. }
                    | LaunchArg::Stride { .. }
                    | LaunchArg::ConstU32(_)
                    | LaunchArg::ConstI32(_)
                    | LaunchArg::ConstF32(_)
                    | LaunchArg::ConstU64(_)
                    | LaunchArg::Attr { .. } => scalar_bytes += 4,
                }
            }
            (storage, scalar_bytes)
        }

        #[derive(Debug, PartialEq, Eq)]
        pub struct SlangLayout {
            pub storage_bindings: usize,
            pub params_bytes: usize,
            pub threads: [u32; 3],
        }

        fn slang_defines_for_entry(
            slang_src: &str,
            entry: &str,
            target: &str,
            tier: u8,
        ) -> Option<Vec<(String, String)>> {
            let want_tier: Option<&str> = match tier {
                0 => None,
                1 => Some("subgroup"),
                2 => Some("fp16"),
                3 => Some("coopmat"),
                _ => return None,
            };
            let want_target = if target == "wgpu" { "wgsl" } else { "spirv" };
            for line in slang_src.lines() {
                let Some(rest) = line.trim().strip_prefix("// pie:instantiate ") else {
                    continue;
                };
                let mut words = rest.split_whitespace();
                let name = words.next()?;
                if name != entry {
                    continue;
                }
                let mut defines = Vec::new();
                let mut line_tier: Option<String> = None;
                let mut line_target: Option<String> = None;
                for w in words {
                    let (k, v) = w.split_once('=')?;
                    if k == "PIE_TIER" {
                        line_tier = Some(v.to_owned());
                    } else if k == "PIE_TARGET" {
                        line_target = Some(v.to_owned());
                    } else {
                        defines.push((k.to_owned(), v.to_owned()));
                    }
                }
                if line_tier.as_deref() != want_tier {
                    continue;
                }
                if let Some(ref lt) = line_target
                    && lt != want_target
                {
                    continue;
                }
                match want_tier {
                    Some("subgroup") => defines.push(("PIE_SUBGROUP".to_owned(), "1".to_owned())),
                    Some("fp16") => defines.push(("PIE_FP16".to_owned(), "1".to_owned())),
                    Some("coopmat") => defines.push(("PIE_COOPMAT".to_owned(), "1".to_owned())),
                    _ => {}
                }
                return Some(defines);
            }
            None
        }

        fn try_slangc_reflection(
            slang_root: &std::path::Path,
            slang_file: &std::path::Path,
            target: &str,
            defines: &[(String, String)],
        ) -> Option<SlangLayout> {
            let slangc = std::env::var_os("PIE_SLANGC")
                .map_or_else(|| PathBuf::from("slangc"), PathBuf::from);
            let tmp_dir =
                std::env::temp_dir().join(format!("pie-slang-refl-{}", std::process::id()));
            let _ = std::fs::create_dir_all(&tmp_dir);
            let out_bin = tmp_dir.join(format!(
                "{}.{}",
                slang_file.file_stem()?.to_string_lossy(),
                if target == "wgpu" { "wgsl" } else { "spv" }
            ));
            let refl_json = tmp_dir.join("refl.json");
            let mut cmd = Command::new(&slangc);
            cmd.arg("-target")
                .arg(if target == "wgpu" { "wgsl" } else { "spirv" })
                .arg("-stage")
                .arg("compute")
                .arg("-entry")
                .arg("main")
                .arg("-I")
                .arg(slang_root);
            if target == "wgpu" {
                cmd.arg("-DPIE_WGSL=1");
            } else {
                cmd.arg("-emit-spirv-directly").arg("-allow-glsl");
            }
            for (k, v) in defines {
                cmd.arg(format!("-D{k}={v}"));
            }
            cmd.arg("-reflection-json")
                .arg(&refl_json)
                .arg("-o")
                .arg(&out_bin)
                .arg(slang_file);
            let output = cmd.output().ok()?;
            if !output.status.success() {
                return None;
            }
            let text = std::fs::read_to_string(&refl_json).ok()?;
            let _ = std::fs::remove_file(&refl_json);
            let _ = std::fs::remove_file(&out_bin);
            Some(parse_slangc_reflection_json(&text))
        }

        /// Parses `slangc -reflection-json` using `serde_json`:
        /// - Counts top-level entries in `"parameters"` whose `"type.kind"` is
        ///   `"resource"` (ignoring repeated `"kind": "resource"` inside nested
        ///   `"typeLayout"` or `"entryPoints"`).
        /// - Extracts the `Params` struct byte size from the `constantBuffer` /
        ///   `parameterBlock` entry's `elementVarLayout.binding.size` /
        ///   `elementType.layout.size` / `elementType.size`, or by summing
        ///   `max(field.binding.offset + field.binding.size)` over its struct
        ///   fields — never matching an individual nested field's `"size": 4`.
        /// - Extracts `"threadGroupSize": [X, Y, Z]` from `"entryPoints"`.
        pub fn parse_slangc_reflection_json(text: &str) -> SlangLayout {
            fn u64_size(v: Option<&serde_json::Value>) -> Option<usize> {
                v.and_then(serde_json::Value::as_u64)
                    .and_then(|n| usize::try_from(n).ok())
                    .filter(|&n| n > 0)
            }

            fn fields_span(fields: Option<&serde_json::Value>) -> usize {
                let Some(arr) = fields.and_then(serde_json::Value::as_array) else {
                    return 0;
                };
                let mut end = 0usize;
                for f in arr {
                    if let Some(b) = f.get("binding") {
                        let off = b
                            .get("offset")
                            .and_then(serde_json::Value::as_u64)
                            .unwrap_or(0) as usize;
                        let sz = b
                            .get("size")
                            .and_then(serde_json::Value::as_u64)
                            .unwrap_or(0) as usize;
                        end = end.max(off + sz);
                    }
                    if let Some(bs) = f.get("bindings").and_then(serde_json::Value::as_array) {
                        for b in bs {
                            if b.get("kind").and_then(serde_json::Value::as_str) == Some("uniform")
                            {
                                let off =
                                    b.get("offset")
                                        .and_then(serde_json::Value::as_u64)
                                        .unwrap_or(0) as usize;
                                let sz = b
                                    .get("size")
                                    .and_then(serde_json::Value::as_u64)
                                    .unwrap_or(0) as usize;
                                end = end.max(off + sz);
                            }
                        }
                    }
                }
                end
            }

            fn cb_struct_size(param: &serde_json::Value) -> usize {
                let ty = param.get("type");
                let evl = ty.and_then(|t| t.get("elementVarLayout"));
                let elem_ty = ty
                    .and_then(|t| t.get("elementType"))
                    .or_else(|| evl.and_then(|e| e.get("type")));

                // 1. Prefer the unpadded struct field extent `max(offset + size)`.
                //    For WGSL/std140 uniform buffers, slangc rounds the outer
                //    `elementVarLayout.binding.size` up to a 16-byte multiple
                //    (e.g., a 6x4 = 24 B Params struct reports uniform size 32),
                //    whereas manifests pack the unpadded scalar fields.
                let span = fields_span(elem_ty.and_then(|t| t.get("fields"))).max(fields_span(
                    evl.and_then(|e| e.get("type"))
                        .and_then(|t| t.get("fields")),
                ));
                if span > 0 {
                    return span;
                }
                // 2. Direct outer elementVarLayout uniform binding size (when
                //    reflection omits individual struct `fields`).
                if let Some(sz) = u64_size(
                    evl.and_then(|e| e.get("binding"))
                        .and_then(|b| b.get("size")),
                ) {
                    return sz;
                }
                if let Some(bs) = evl
                    .and_then(|e| e.get("bindings"))
                    .and_then(serde_json::Value::as_array)
                {
                    for b in bs {
                        if b.get("kind").and_then(serde_json::Value::as_str) == Some("uniform")
                            && let Some(sz) = u64_size(b.get("size"))
                        {
                            return sz;
                        }
                    }
                }
                // 3. Direct elementType / layout / type-level binding size
                //    (never descending into `fields`).
                if let Some(sz) = u64_size(
                    elem_ty
                        .and_then(|t| t.get("layout"))
                        .and_then(|l| l.get("size")),
                )
                .or_else(|| {
                    u64_size(
                        elem_ty
                            .and_then(|t| t.get("binding"))
                            .and_then(|b| b.get("size")),
                    )
                })
                .or_else(|| u64_size(elem_ty.and_then(|t| t.get("size"))))
                .or_else(|| u64_size(evl.and_then(|e| e.get("size"))))
                {
                    return sz;
                }
                // 4. Fallback: top-level uniform binding size on the parameter itself.
                if param
                    .get("binding")
                    .and_then(|b| b.get("kind"))
                    .and_then(serde_json::Value::as_str)
                    == Some("uniform")
                    && let Some(sz) = u64_size(param.get("binding").and_then(|b| b.get("size")))
                {
                    return sz;
                }
                0
            }

            let root: serde_json::Value = match serde_json::from_str(text) {
                Ok(v) => v,
                Err(_) => {
                    return SlangLayout {
                        storage_bindings: 0,
                        params_bytes: 0,
                        threads: [256, 1, 1],
                    };
                }
            };

            let mut storage_bindings = 0usize;
            let mut params_bytes = 0usize;
            if let Some(params) = root.get("parameters").and_then(serde_json::Value::as_array) {
                for param in params {
                    let kind = param
                        .get("type")
                        .and_then(|t| t.get("kind"))
                        .and_then(serde_json::Value::as_str);
                    match kind {
                        Some("constantBuffer" | "parameterBlock") => {
                            if params_bytes == 0 {
                                params_bytes = cb_struct_size(param);
                            }
                        }
                        Some("resource") => {
                            storage_bindings += 1;
                        }
                        _ => {}
                    }
                }
            }

            let mut threads = [256u32, 1, 1];
            if let Some(eps) = root
                .get("entryPoints")
                .and_then(serde_json::Value::as_array)
            {
                for ep in eps {
                    if let Some(arr) = ep
                        .get("threadGroupSize")
                        .and_then(serde_json::Value::as_array)
                        && arr.len() == 3
                        && let (Some(x), Some(y), Some(z)) =
                            (arr[0].as_u64(), arr[1].as_u64(), arr[2].as_u64())
                    {
                        threads = [x as u32, y as u32, z as u32];
                        break;
                    }
                }
            }

            SlangLayout {
                storage_bindings,
                params_bytes,
                threads,
            }
        }

        fn try_cpp_slang_layout(
            slang_root: &std::path::Path,
            slang_file: &std::path::Path,
            target: &str,
            defines: &[(String, String)],
        ) -> Option<SlangLayout> {
            let mut pp_out = None;
            for cc in ["gcc", "clang", "cc"] {
                let mut cmd = Command::new(cc);
                cmd.arg("-E")
                    .arg("-P")
                    .arg("-x")
                    .arg("c")
                    .arg(format!("-I{}", slang_root.display()));
                if target == "wgpu" {
                    cmd.arg("-DPIE_WGSL=1");
                }
                for (k, v) in defines {
                    cmd.arg(format!("-D{k}={v}"));
                }
                cmd.arg(slang_file);
                if let Ok(out) = cmd.output()
                    && out.status.success()
                {
                    pp_out = Some(String::from_utf8_lossy(&out.stdout).into_owned());
                    break;
                }
            }
            let pp = strip_c_comments(&pp_out?);

            // 1. Storage bindings: `[[vk::binding(N)]] StructuredBuffer/RWStructuredBuffer ...;`
            let mut storage_slots = BTreeSet::new();
            let mut rem = pp.as_str();
            while let Some(pos) = rem.find("[[vk::binding(") {
                rem = &rem[pos + "[[vk::binding(".len()..];
                let Some(close) = rem.find(")]]") else {
                    break;
                };
                let binding_spec = &rem[..close];
                let binding_idx = binding_spec.split(',').next().and_then(const_u32);
                let after = &rem[close + ")]]".len()..];
                let decl = after.split(';').next().unwrap_or("");
                if let Some(idx) = binding_idx
                    && !decl.contains("ConstantBuffer")
                {
                    storage_slots.insert(idx);
                }
                rem = after;
            }

            // 2. Uniform `struct Params { ... }` byte size.
            let mut params_bytes = 0usize;
            if let Some(ppos) = pp.find("struct Params") {
                let after = &pp[ppos + "struct Params".len()..];
                if let Some(ob) = after.find('{')
                    && let Some(cb) = after[ob + 1..].find('}')
                {
                    let body = &after[ob + 1..ob + 1 + cb];
                    for stmt in body.split(';') {
                        let s = stmt.trim();
                        if s.is_empty() {
                            continue;
                        }
                        let ty = s.split_whitespace().next().unwrap_or("");
                        let elem = match ty {
                            "uint4" | "int4" | "float4" => 16,
                            "uint2" | "int2" | "float2" | "uint64_t" | "int64_t" | "double" => 8,
                            _ => 4,
                        };
                        let arr_mul = if let Some(lb) = s.find('[')
                            && let Some(rb) = s[lb + 1..].find(']')
                        {
                            s[lb + 1..lb + 1 + rb].trim().parse::<usize>().unwrap_or(1)
                        } else {
                            1
                        };
                        params_bytes += elem * arr_mul;
                    }
                }
            }

            // 3. `[numthreads(X, Y, Z)]`, each a constant expression once
            // preprocessed (`PIE_STRIPS * PIE_LANES` reads `(4 * 32)`).
            let mut threads = [256u32, 1, 1];
            if let Some(npos) = pp.find("[numthreads(")
                && let Some(body) = extract_paren_body(&pp, npos + "[numthreads".len())
            {
                let dims: Vec<u32> = body.split(',').filter_map(const_u32).collect();
                assert!(
                    dims.len() == 3,
                    "{}: `[numthreads({body})]` is not three constant expressions",
                    slang_file.display()
                );
                threads = [dims[0], dims[1], dims[2]];
            }

            Some(SlangLayout {
                storage_bindings: storage_slots.len(),
                params_bytes,
                threads,
            })
        }

        pub fn verify_slang_pass_abi(
            target: &str,
            symbol: &str,
            full_rel: &str,
            pass: &LaunchPass,
        ) {
            let kernels_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../kernels");
            let slang_root = kernels_root.join(target);
            let slang_file = kernels_root.join(full_rel);
            let slang_src = std::fs::read_to_string(&slang_file).unwrap_or_else(|e| {
                panic!(
                    "[{target}] `{symbol}` cannot read {}: {e}",
                    slang_file.display()
                )
            });
            let defines = slang_defines_for_entry(&slang_src, &pass.entry, target, pass.tier)
                .unwrap_or_else(|| {
                    panic!(
                        "[{target}] `{symbol}` entry `{}` (tier={}) has no matching `// pie:instantiate` in `{full_rel}`",
                        pass.entry, pass.tier
                    )
                });

            let layout = try_slangc_reflection(&slang_root, &slang_file, target, &defines)
                .or_else(|| try_cpp_slang_layout(&slang_root, &slang_file, target, &defines))
                .expect("either `slangc` or a C preprocessor (`gcc`/`clang`/`cc`) must be available for Slang ABI reflection");

            let (pass_storage, pass_scalar_bytes) = pass_gpu_abi(pass);
            assert_eq!(
                pass_storage, layout.storage_bindings,
                "[{target}] `{symbol}` entry `{}` ({full_rel}): manifest binds {pass_storage} storage buffers, shader declares {}",
                pass.entry, layout.storage_bindings
            );
            assert_eq!(
                pass_scalar_bytes, layout.params_bytes,
                "[{target}] `{symbol}` entry `{}` ({full_rel}): manifest packs {pass_scalar_bytes} B scalars, shader Params uniform is {} B",
                pass.entry, layout.params_bytes
            );
            assert_eq!(
                pass.block, layout.threads,
                "[{target}] `{symbol}` entry `{}` ({full_rel}): manifest block {:?} != shader [numthreads({:?})]",
                pass.entry, pass.block, layout.threads
            );
        }

        pub fn extra_gpu_snapshots(symbol: &str, base: &CallSnapshot) -> Vec<CallSnapshot> {
            let mut out = Vec::new();
            match symbol {
                "fused.rmsnorm" => {
                    let mut unscaled = base.clone();
                    unscaled.dtypes.remove("weight");
                    unscaled.cols.remove("weight");
                    out.push(unscaled);

                    let mut grouped = base.clone();
                    grouped
                        .attrs
                        .insert("axis".into(), BoundAttr::Str("grouped".into()));
                    grouped.attrs.insert("group_dim".into(), BoundAttr::U32(64));
                    out.push(grouped);
                }
                "fused.layernorm" => {
                    let mut unscaled = base.clone();
                    unscaled.dtypes.remove("weight");
                    unscaled.cols.remove("weight");
                    unscaled.dtypes.remove("bias");
                    unscaled.cols.remove("bias");
                    out.push(unscaled);
                }
                "fused.clamp" => {
                    let mut learned = base.clone();
                    learned.attrs.remove("lo");
                    learned.attrs.remove("hi");
                    learned.dtypes.insert("lo".into(), poem_ir::Dtype::Bf16);
                    learned.dtypes.insert("hi".into(), poem_ir::Dtype::Bf16);
                    out.push(learned);
                }
                "fused.glu" => {
                    let mut situ = base.clone();
                    situ.attrs
                        .insert("act".into(), BoundAttr::Str("situ".into()));
                    situ.attrs.insert("param".into(), BoundAttr::F32(2.0));
                    situ.attrs.insert("up_cap".into(), BoundAttr::F32(10.0));
                    out.push(situ);

                    let mut geglu = base.clone();
                    geglu.dtypes.remove("packed");
                    geglu.cols.remove("packed");
                    geglu
                        .attrs
                        .insert("act".into(), BoundAttr::Str("geglu_tanh".into()));
                    out.push(geglu);
                }
                "fused.residual_add" => {
                    let mut gated = base.clone();
                    gated.attrs.insert("gated".into(), BoundAttr::Bool(true));
                    gated.dtypes.insert("g".into(), poem_ir::Dtype::Bf16);
                    gated.cols.insert("g".into(), 128);
                    out.push(gated);
                }
                _ => {}
            }
            out
        }
    }

    #[cfg(all(feature = "star", not(target_arch = "wasm32")))]
    #[test]
    fn phase_k4_zero_kernel_crates_consensus_digest_and_overlay_fallback() {
        // 1. Hard gate: 0 `crates/kernels-*` or `crates/pie-kernels-*` crates remain.
        let crates_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("crates dir");
        let stray: Vec<String> = std::fs::read_dir(crates_dir)
            .expect("read crates/")
            .flatten()
            .filter_map(|e| {
                let name = e.file_name().into_string().ok()?;
                if name.starts_with("kernels-") || name.starts_with("pie-kernels-") {
                    Some(name)
                } else {
                    None
                }
            })
            .collect();
        assert!(
            stray.is_empty(),
            "Phase K4 hard gate violated: stray kernel crates remain: {stray:?}"
        );

        // 2. Built-in consensus digest is non-zero and deterministic.
        let base_specs = builtin_specs("cuda");
        let base_digest = catalog_consensus_digest("cuda", base_specs);
        assert_ne!(base_digest, [0u8; 32]);
        assert_eq!(base_digest, catalog_consensus_digest("cuda", base_specs));

        // 3. Valid `$PIE_HOME/kernels/` overlay matches across identical ranks,
        //    and mutating the overlay `.cu` source on Rank 1 deterministically
        //    changes `impl_hash` and `catalog_consensus_digest` (catching rank drift).
        let tmp =
            std::env::temp_dir().join(format!("pie-k4-consensus-overlay-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let rank0_dir = tmp.join("rank0/cuda/elemwise");
        let rank1_dir = tmp.join("rank1/cuda/elemwise");
        std::fs::create_dir_all(&rank0_dir).unwrap();
        std::fs::create_dir_all(&rank1_dir).unwrap();

        let overlay_poem = r#"
def _cfg(call, dev):
    return launch(
        source = "custom_softcap.cu",
        entry = "pie_custom_softcap",
        grid = [call.bucket_rows, 1, 1],
        block = [64, 1, 1],
        args = [IN("x"), OUT("y"), WINDOW, LIVE_ROWS, call.cols("x"), call.attr("cap", 30.0)],
    )

kernel(
    "fused.softcap",
    target = "cuda",
    stage = "post_chain",
    unconditional = True,
    variants = [variant(when = {"x.dtype": dtype.bf16}, configure = _cfg)],
)
"#;
        std::fs::write(rank0_dir.join("override.poem"), overlay_poem).unwrap();
        std::fs::write(rank0_dir.join("custom_softcap.cu"), "// rank 0 v1\n").unwrap();
        std::fs::write(rank1_dir.join("override.poem"), overlay_poem).unwrap();
        std::fs::write(rank1_dir.join("custom_softcap.cu"), "// rank 0 v1\n").unwrap();

        let mut p0 = builtin_patterns("cuda").to_vec();
        let mut s0 = builtin_specs("cuda").to_vec();
        try_overlay_user_dir(&tmp.join("rank0"), "cuda", &mut p0, &mut s0).expect("rank0 overlay");
        let d0 = catalog_consensus_digest("cuda", &s0);
        assert_ne!(
            d0, base_digest,
            "overlay must change consensus digest vs built-in"
        );

        let mut p1 = builtin_patterns("cuda").to_vec();
        let mut s1 = builtin_specs("cuda").to_vec();
        try_overlay_user_dir(&tmp.join("rank1"), "cuda", &mut p1, &mut s1).expect("rank1 overlay");
        assert_eq!(
            d0,
            catalog_consensus_digest("cuda", &s1),
            "identical ranks must agree"
        );

        // Mutate ONLY the `.cu` file on Rank 1 -> consensus MUST diverge!
        std::fs::write(rank1_dir.join("custom_softcap.cu"), "// rank 1 DRIFT v2\n").unwrap();
        let mut p1_drift = builtin_patterns("cuda").to_vec();
        let mut s1_drift = builtin_specs("cuda").to_vec();
        try_overlay_user_dir(&tmp.join("rank1"), "cuda", &mut p1_drift, &mut s1_drift)
            .expect("rank1 drifted overlay");
        assert_ne!(
            d0,
            catalog_consensus_digest("cuda", &s1_drift),
            "mutated .cu source on Rank 1 must diverge consensus digest"
        );

        // 4. Broken user overlay (syntax error) returns Err from `try_overlay_user_dir`
        //    and leaves `overlay_user_dir` atomically unchanged at the clean built-in catalog.
        let bad_dir = tmp.join("broken/cuda/elemwise");
        std::fs::create_dir_all(&bad_dir).unwrap();
        std::fs::write(bad_dir.join("01_valid.poem"), overlay_poem).unwrap();
        std::fs::write(
            bad_dir.join("02_broken.poem"),
            "def broken(:\n    return ???\n",
        )
        .unwrap();
        let mut p_err = builtin_patterns("cuda").to_vec();
        let mut s_err = builtin_specs("cuda").to_vec();
        assert!(
            try_overlay_user_dir(&tmp.join("broken"), "cuda", &mut p_err, &mut s_err).is_err(),
            "broken overlay must fail try_overlay_user_dir"
        );
        let mut p_fb = builtin_patterns("cuda").to_vec();
        let mut s_fb = builtin_specs("cuda").to_vec();
        overlay_user_dir(&tmp.join("broken"), "cuda", &mut p_fb, &mut s_fb);
        assert_eq!(
            catalog_consensus_digest("cuda", &s_fb),
            base_digest,
            "broken overlay must atomically roll back to clean built-in catalog"
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[cfg(all(feature = "star", not(target_arch = "wasm32")))]
    #[test]
    fn parse_slangc_reflection_json_handles_duplicate_resource_kinds() {
        // Slang 2026.17 emits `"kind": "resource"` twice per StructuredBuffer
        // (once in parameter `"type"` and again in `"typeLayout"`/`"entryPoints"`),
        // and emits nested field `"binding": {"kind": "uniform", "offset": 0, "size": 4}`
        // BEFORE the outer `elementVarLayout.binding.size: 16` inside `constantBuffer`.
        // Verify our checked-in slangc JSON fixture reports 4 storage bindings,
        // 16-byte Params (NOT the first nested field's 4), and [256, 1, 1] threads.
        let slang_2026_fixture = include_str!("../tests/fixtures/slangc_mla_reflection.json");
        let layout = abi_check::parse_slangc_reflection_json(slang_2026_fixture);
        assert_eq!(layout.storage_bindings, 4);
        assert_eq!(layout.params_bytes, 16);
        assert_eq!(layout.threads, [256, 1, 1]);

        // Also verify fallback when `elementVarLayout` omits top-level `size`
        // and only struct `fields` carry `offset` + `size`, AND when size sits
        // on `elementVarLayout.type.binding.size`.
        let fields_only_json = r#"{
  "parameters": [
    {"name": "buf0", "type": {"kind": "resource"}},
    {"name": "params", "type": {
      "kind": "constantBuffer",
      "elementType": {
        "kind": "struct",
        "fields": [
          {"name": "a", "binding": {"kind": "uniform", "offset": 0, "size": 4}},
          {"name": "b", "binding": {"kind": "uniform", "offset": 4, "size": 4}},
          {"name": "c", "binding": {"kind": "uniform", "offset": 8, "size": 4}},
          {"name": "d", "binding": {"kind": "uniform", "offset": 12, "size": 4}}
        ]
      }
    }}
  ],
  "entryPoints": [{"name": "ep", "threadGroupSize": [128, 1, 1]}]
}"#;
        let layout2 = abi_check::parse_slangc_reflection_json(fields_only_json);
        assert_eq!(layout2.storage_bindings, 1);
        assert_eq!(layout2.params_bytes, 16);
        assert_eq!(layout2.threads, [128, 1, 1]);

        let type_binding_json = r#"{
  "parameters": [
    {"name": "params", "binding": {"kind": "pushConstantBuffer", "index": 0}, "type": {
      "kind": "constantBuffer",
      "elementVarLayout": {
        "type": {
          "kind": "struct",
          "binding": {"kind": "uniform", "size": 16}
        }
      }
    }}
  ],
  "entryPoints": [{"name": "main", "threadGroupSize": [256, 1, 1]}]
}"#;
        let layout3 = abi_check::parse_slangc_reflection_json(type_binding_json);
        assert_eq!(layout3.storage_bindings, 0);
        assert_eq!(layout3.params_bytes, 16);
        assert_eq!(layout3.threads, [256, 1, 1]);

        // WGSL/std140 uniform buffer rounds a 6x4 = 24 B Params struct up to
        // 32 B in `elementVarLayout.binding.size`. Reflection must return the
        // unpadded field extent (24 B), not the 16-byte-rounded uniform size.
        let wgsl_padded_uniform_json = r#"{
  "parameters": [
    {"name": "x", "type": {"kind": "resource"}},
    {"name": "w", "type": {"kind": "resource"}},
    {"name": "y", "type": {"kind": "resource"}},
    {"name": "params", "type": {
      "kind": "constantBuffer",
      "elementVarLayout": {
        "binding": {"kind": "uniform", "offset": 0, "size": 32},
        "type": {
          "kind": "struct",
          "fields": [
            {"name": "eps", "binding": {"kind": "uniform", "offset": 0, "size": 4}},
            {"name": "axis_size", "binding": {"kind": "uniform", "offset": 4, "size": 4}},
            {"name": "w_stride", "binding": {"kind": "uniform", "offset": 8, "size": 4}},
            {"name": "plus_one", "binding": {"kind": "uniform", "offset": 12, "size": 4}},
            {"name": "gain", "binding": {"kind": "uniform", "offset": 16, "size": 4}},
            {"name": "first", "binding": {"kind": "uniform", "offset": 20, "size": 4}}
          ]
        }
      }
    }}
  ],
  "entryPoints": [{"name": "main", "threadGroupSize": [256, 1, 1]}]
}"#;
        let layout4 = abi_check::parse_slangc_reflection_json(wgsl_padded_uniform_json);
        assert_eq!(layout4.storage_bindings, 3);
        assert_eq!(layout4.params_bytes, 24);
        assert_eq!(layout4.threads, [256, 1, 1]);
    }

    #[cfg(all(feature = "star", not(target_arch = "wasm32")))]
    #[test]
    fn every_manifest_configure_succeeds_on_catalog_bound_calls() {
        use poem_ir::{Dim, KernelImpl, Platform, Ty};
        use std::collections::HashMap;

        let deployments = [
            "qwen3(size=0p6b)-bf16-kv-bf16",
            "qwen35(drafter=mtp,size=d0p8b)-vision-mtp-bf16-kv-bf16",
            "gemma4(size=e2b)-bf16-kv-bf16",
            "gpt_oss(drafter=dflash,size=20b)-u4g64-mxfp4-kv-bf16@table=u4g64,head=u4g64,proj=u4g64,router=u8g64,experts=mxfp4,drafter=u4g64",
            "gpt_oss(size=20b)-bf16-kv-bf16",
            "dots3_note(experts=16,layers=6)-bf16-kv-bf16",
        ];
        let targets = [
            (
                "cuda",
                Platform::Cuda,
                poem::star::pattern::DevSnapshot {
                    target: "cuda".into(),
                    sm_major: 12,
                    sm_minor: 0,
                    sm_count: 142,
                    max_smem: 49152,
                    max_smem_optin: 101376,
                    ipc_p2p: false,
                    max_storage_buffers: 16,
                    launch_ns: None,
                    cached_gbps: None,
                    rows_vec: false,
                    tcgen05: false,
                    warp_block_scale: true,
                    max_cluster: 8,
                },
            ),
            (
                "rocm",
                Platform::Cuda,
                poem::star::pattern::DevSnapshot {
                    target: "rocm".into(),
                    sm_major: 9,
                    sm_minor: 4,
                    sm_count: 304,
                    max_smem: 65536,
                    max_smem_optin: 65536,
                    ipc_p2p: false,
                    max_storage_buffers: 16,
                    launch_ns: None,
                    cached_gbps: None,
                    rows_vec: false,
                    ..Default::default()
                },
            ),
            (
                "metal",
                Platform::Metal,
                poem::star::pattern::DevSnapshot {
                    target: "metal".into(),
                    sm_major: 3,
                    sm_minor: 0,
                    sm_count: 40,
                    max_smem: 32768,
                    max_smem_optin: 32768,
                    ipc_p2p: false,
                    max_storage_buffers: 31,
                    launch_ns: None,
                    cached_gbps: None,
                    rows_vec: false,
                    ..Default::default()
                },
            ),
            (
                "vulkan",
                Platform::Vulkan,
                poem::star::pattern::DevSnapshot {
                    target: "vulkan".into(),
                    sm_major: 1,
                    sm_minor: 3,
                    sm_count: 64,
                    max_smem: 32768,
                    max_smem_optin: 32768,
                    ipc_p2p: false,
                    max_storage_buffers: 16,
                    launch_ns: None,
                    cached_gbps: None,
                    rows_vec: false,
                    ..Default::default()
                },
            ),
            (
                "wgpu",
                Platform::Wgpu,
                poem::star::pattern::DevSnapshot {
                    target: "wgpu".into(),
                    sm_major: 1,
                    sm_minor: 0,
                    sm_count: 32,
                    max_smem: 16384,
                    max_smem_optin: 16384,
                    ipc_p2p: false,
                    max_storage_buffers: 8,
                    launch_ns: None,
                    cached_gbps: None,
                    rows_vec: false,
                    ..Default::default()
                },
            ),
            (
                "cerebras",
                Platform::Cuda,
                poem::star::pattern::DevSnapshot {
                    target: "cerebras".into(),
                    sm_major: 3,
                    sm_minor: 0,
                    sm_count: 900_000,
                    max_smem: 49152,
                    max_smem_optin: 49152,
                    ipc_p2p: false,
                    max_storage_buffers: 16,
                    launch_ns: None,
                    cached_gbps: None,
                    rows_vec: false,
                    ..Default::default()
                },
            ),
        ];

        type PatternSlots<'a> = (&'a [String], &'a [String], &'a [String]);
        let mut total_checked = 0usize;
        for (target, platform, dev) in &targets {
            let catalog = builtin_catalog(target);
            let slots_by_sym: HashMap<&str, PatternSlots<'_>> = catalog
                .patterns
                .iter()
                .map(|p| {
                    (
                        p.symbol.as_str(),
                        (p.ins.as_slice(), p.outs.as_slice(), p.attrs.as_slice()),
                    )
                })
                .collect();
            for dep in &deployments {
                let Some(d) =
                    crate::testing::mixed(dep).or_else(|| crate::catalog::deployment(dep).cloned())
                else {
                    continue;
                };
                let Ok(traced) = d.try_trace(*platform) else {
                    continue;
                };
                let annotated = crate::fuse::select::annotate_specs(
                    traced,
                    &catalog,
                    &std::collections::BTreeMap::new(),
                );
                for cover in &annotated.covers {
                    for cand in &cover.candidates {
                        let Some(call) = &cand.call else { continue };
                        let Some(&(in_names, out_names, attr_names)) =
                            slots_by_sym.get(call.symbol.as_str())
                        else {
                            continue;
                        };
                        let matching_specs: Vec<_> = catalog
                            .specs
                            .iter()
                            .filter(|s| s.symbol == call.symbol)
                            .collect();
                        for spec in matching_specs {
                            let KernelImpl::PoemConfigure(cfg) = &spec.impl_ else {
                                continue;
                            };
                            for bucket_rows in [1u32, 32] {
                                let mut snap = poem::star::pattern::CallSnapshot {
                                    symbol: call.symbol.clone(),
                                    alt: u32::from(call.alt),
                                    bucket_rows,
                                    fan: 1,
                                    ..Default::default()
                                };
                                let shape_rows = |shape: &[Dim]| -> u32 {
                                    match shape.first() {
                                        Some(Dim::Const(c)) => u32::try_from(*c).unwrap_or(0),
                                        Some(Dim::TokensTimes(k)) => {
                                            bucket_rows.saturating_mul((*k).max(1))
                                        }
                                        Some(_) => bucket_rows,
                                        None => 0,
                                    }
                                };
                                for (i, opt_vid) in call.ins.iter().enumerate() {
                                    let Some(vid) = opt_vid else { continue };
                                    let name =
                                        in_names.get(i).cloned().unwrap_or_else(|| i.to_string());
                                    if let Some(Ty::Tensor { dtype, shape }) =
                                        annotated.values.get(vid.0 as usize).map(|v| &v.ty)
                                    {
                                        let cols = shape
                                            .last()
                                            .and_then(|d| match d {
                                                Dim::Const(c) => u32::try_from(*c).ok(),
                                                _ => None,
                                            })
                                            .unwrap_or(0);
                                        snap.dtypes.insert(name.clone(), *dtype);
                                        snap.rows.insert(name.clone(), shape_rows(shape));
                                        snap.cols.insert(name.clone(), cols);
                                        snap.strides.insert(name, cols);
                                    }
                                }
                                for (i, opt_vid) in call.outs.iter().enumerate() {
                                    let Some(vid) = opt_vid else { continue };
                                    let name = out_names
                                        .get(i)
                                        .cloned()
                                        .unwrap_or_else(|| format!("out{i}"));
                                    if let Some(Ty::Tensor { dtype, shape }) =
                                        annotated.values.get(vid.0 as usize).map(|v| &v.ty)
                                    {
                                        let cols = shape
                                            .last()
                                            .and_then(|d| match d {
                                                Dim::Const(c) => u32::try_from(*c).ok(),
                                                _ => None,
                                            })
                                            .unwrap_or(0);
                                        snap.dtypes.entry(name.clone()).or_insert(*dtype);
                                        snap.rows.entry(name.clone()).or_insert(shape_rows(shape));
                                        snap.cols.entry(name.clone()).or_insert(cols);
                                        snap.strides.entry(name).or_insert(cols);
                                    }
                                }
                                for (i, val) in call.attrs.iter().enumerate() {
                                    let name = attr_names
                                        .get(i)
                                        .cloned()
                                        .unwrap_or_else(|| format!("attr{i}"));
                                    snap.attrs.insert(name, val.clone());
                                }
                                if let Err(e) =
                                    poem::star::pattern::eval_configure_variants(cfg, &snap, dev)
                                {
                                    panic!(
                                        "[{target}] `{dep}` `{}` (bucket={bucket_rows}) configure() errored: {e}",
                                        call.symbol
                                    );
                                }
                                // Also verify quantized/unresolvable weight slot (`w` removed) declines cleanly!
                                if snap.dtypes.contains_key("w") {
                                    let mut missing_w = snap.clone();
                                    missing_w.dtypes.remove("w");
                                    if let Err(e) = poem::star::pattern::eval_configure_variants(
                                        cfg, &missing_w, dev,
                                    ) {
                                        panic!(
                                            "[{target}] `{dep}` `{}` with quantized/unresolvable `w` errored: {e}",
                                            call.symbol
                                        );
                                    }
                                }
                                total_checked += 1;
                            }
                        }
                    }
                }
            }
        }
        assert!(
            total_checked > 50,
            "expected >50 catalog bound calls checked, got {total_checked}"
        );
    }

    #[cfg(all(feature = "star", not(target_arch = "wasm32")))]
    #[test]
    fn cuda_elemwise_primitives_cover_all_modes_and_match_cuda_abi() {
        use poem::star::pattern::{CallSnapshot, DevSnapshot, eval_configure_variants};
        use poem_ir::{BoundAttr, Dtype, KernelImpl, PassOp};

        let specs = builtin_specs("cuda");
        let dev = DevSnapshot {
            target: "cuda".into(),
            sm_major: 9,
            sm_minor: 0,
            sm_count: 132,
            max_smem: 49152,
            max_smem_optin: 232448,
            ipc_p2p: true,
            max_storage_buffers: 16,
            ..DevSnapshot::default()
        };
        let get_cfg = |sym: &str| {
            let s = specs.iter().find(|s| s.symbol == sym).expect(sym);
            let KernelImpl::PoemConfigure(cfg) = &s.impl_ else {
                panic!("{sym} must be PoemConfigure");
            };
            cfg
        };
        let set_slot = |c: &mut CallSnapshot, name: &str, dt: Dtype, rows: u32, cols: u32| {
            c.dtypes.insert(name.into(), dt);
            c.rows.insert(name.into(), rows);
            c.cols.insert(name.into(), cols);
        };
        let assert_entry = |sym: &str, call: &CallSnapshot, expected_entry: &str| {
            let cfg = get_cfg(sym);
            let plan = eval_configure_variants(cfg, call, &dev)
                .unwrap_or_else(|e| panic!("{sym} errored: {e}"))
                .unwrap_or_else(|| panic!("{sym} unexpectedly declined for `{expected_entry}`"));
            assert_eq!(plan.passes.len(), 1);
            let PassOp::Launch(pass) = &plan.passes[0] else {
                panic!("{sym} expected LaunchPass");
            };
            assert_eq!(pass.entry, expected_entry);
            let src = builtin_kernel_source(&pass.source)
                .unwrap_or_else(|| panic!("{sym} missing embedded source `{}`", pass.source));
            let base = pass
                .entry
                .split('<')
                .next()
                .unwrap_or(&pass.entry)
                .rsplit("::")
                .next()
                .unwrap_or(&pass.entry);
            let param_cnt = abi_check::cuda_or_hip_param_count(src, base)
                .unwrap_or_else(|| panic!("could not find `{base}` in `{}`", pass.source));
            assert_eq!(
                pass.args.len(),
                param_cnt,
                "{sym} `{}` passes {} args, shader takes {param_cnt}",
                pass.entry,
                pass.args.len()
            );
        };

        // 1. elemwise.rope — all 9 kernel branches
        let rope_base = |mode: &str, with_k: bool| {
            let mut c = CallSnapshot {
                symbol: "elemwise.rope".into(),
                bucket_rows: 16,
                ..Default::default()
            };
            set_slot(&mut c, "q", Dtype::Bf16, 16, 256);
            set_slot(&mut c, "q_out", Dtype::Bf16, 16, 256);
            if with_k {
                set_slot(&mut c, "k", Dtype::Bf16, 16, 128);
                set_slot(&mut c, "k_out", Dtype::Bf16, 16, 128);
            }
            set_slot(&mut c, "positions", Dtype::I32, 16, 1);
            c.attrs.insert("mode".into(), BoundAttr::Str(mode.into()));
            c.attrs.insert("head_dim".into(), BoundAttr::U32(64));
            c.attrs.insert("rotary_dim".into(), BoundAttr::U32(64));
            c.attrs.insert("span".into(), BoundAttr::U32(32));
            c.attrs.insert("theta".into(), BoundAttr::F32(10000.0));
            c.attrs.insert("interleaved".into(), BoundAttr::Bool(false));
            c.attrs.insert("inverse".into(), BoundAttr::Bool(false));
            c.attrs.insert("s0".into(), BoundAttr::U32(8));
            c.attrs.insert("s1".into(), BoundAttr::U32(12));
            c.attrs.insert("s2".into(), BoundAttr::U32(12));
            c.attrs.insert("factor".into(), BoundAttr::F32(2.0));
            c.attrs.insert("low_dim".into(), BoundAttr::F32(4.0));
            c.attrs.insert("high_dim".into(), BoundAttr::F32(24.0));
            c.attrs
                .insert("attention_factor".into(), BoundAttr::F32(1.07));
            c.attrs.insert("aligned16".into(), BoundAttr::Bool(true));
            c
        };
        assert_entry(
            "elemwise.rope",
            &rope_base("full", true),
            "::pie::elemwise::rope_full<::pie::false_type::value, false>",
        );
        assert_entry(
            "elemwise.rope",
            &rope_base("partial", true),
            "::pie::elemwise::rope_partial<::pie::bf16>",
        );
        assert_entry(
            "elemwise.rope",
            &rope_base("partial", false),
            "::pie::elemwise::rope_partial<::pie::bf16>",
        );
        let mut mrope_i = rope_base("mrope_interleaved", true);
        set_slot(&mut mrope_i, "positions", Dtype::I32, 16, 3);
        assert_entry(
            "elemwise.rope",
            &mrope_i,
            "::pie::elemwise::rope_mrope<::pie::bf16>",
        );
        let mut mrope_b = rope_base("mrope_blocked", true);
        set_slot(&mut mrope_b, "positions", Dtype::I32, 16, 3);
        assert_entry(
            "elemwise.rope",
            &mrope_b,
            "::pie::elemwise::rope_mrope_blocked<::pie::bf16>",
        );
        let mut mrope_s = rope_base("mrope_sections", true);
        set_slot(&mut mrope_s, "positions", Dtype::I32, 16, 3);
        assert_entry(
            "elemwise.rope",
            &mrope_s,
            "::pie::elemwise::rope_mrope_sections<::pie::bf16>",
        );
        assert_entry(
            "elemwise.rope",
            &rope_base("last", false),
            "::pie::elemwise::rope_partial_last_vec",
        );
        let mut last_spread = rope_base("last", false);
        last_spread
            .attrs
            .insert("aligned16".into(), BoundAttr::Bool(false));
        assert_entry(
            "elemwise.rope",
            &last_spread,
            "::pie::elemwise::rope_partial_last_spread",
        );
        let mut last_generic = rope_base("last", false);
        set_slot(&mut last_generic, "q", Dtype::Bf16, 16, 600);
        set_slot(&mut last_generic, "q_out", Dtype::Bf16, 16, 600);
        last_generic
            .attrs
            .insert("head_dim".into(), BoundAttr::U32(600));
        last_generic
            .attrs
            .insert("rotary_dim".into(), BoundAttr::U32(600));
        assert_entry(
            "elemwise.rope",
            &last_generic,
            "::pie::elemwise::rope_partial_last",
        );
        assert_entry(
            "elemwise.rope",
            &rope_base("yarn", true),
            "::pie::elemwise::rope_yarn",
        );

        // 2. elemwise.rope_axes — forms 0..=3 across bf16 & f16
        for (dt, dt_cpp) in [(Dtype::Bf16, "::pie::bf16"), (Dtype::F16, "::pie::f16")] {
            for form in 0u32..=3 {
                let mut c = CallSnapshot {
                    symbol: "elemwise.rope_axes".into(),
                    bucket_rows: 16,
                    ..Default::default()
                };
                set_slot(&mut c, "x", dt, 16, 128);
                set_slot(&mut c, "positions", Dtype::F32, 16, 2);
                set_slot(&mut c, "y", dt, 16, 128);
                c.attrs.insert("d0".into(), BoundAttr::U32(32));
                c.attrs.insert("d1".into(), BoundAttr::U32(32));
                c.attrs.insert("d2".into(), BoundAttr::U32(0));
                c.attrs.insert("d3".into(), BoundAttr::U32(0));
                c.attrs.insert("t0".into(), BoundAttr::F32(10000.0));
                c.attrs.insert("t1".into(), BoundAttr::F32(10000.0));
                c.attrs.insert("t2".into(), BoundAttr::F32(10000.0));
                c.attrs.insert("t3".into(), BoundAttr::F32(10000.0));
                c.attrs.insert("form".into(), BoundAttr::U32(form));
                c.attrs.insert("rotary_dim".into(), BoundAttr::U32(64));
                c.attrs.insert("head_dim".into(), BoundAttr::U32(64));
                assert_entry(
                    "elemwise.rope_axes",
                    &c,
                    &format!("::pie::elemwise::rope_axes<{dt_cpp}, {form}>"),
                );
            }
        }

        // 3. elemwise.relative_bucket_bias
        for (dt, dt_cpp) in [(Dtype::Bf16, "::pie::bf16"), (Dtype::F32, "float")] {
            let mut c = CallSnapshot {
                symbol: "elemwise.relative_bucket_bias".into(),
                bucket_rows: 8,
                ..Default::default()
            };
            set_slot(&mut c, "embedding", dt, 32, 8);
            set_slot(&mut c, "y", Dtype::F32, 8, 31);
            c.attrs.insert("max_len".into(), BoundAttr::U32(16));
            c.attrs.insert("num_buckets".into(), BoundAttr::U32(32));
            c.attrs
                .insert("bidirectional".into(), BoundAttr::Bool(true));
            c.attrs
                .insert("log_ratio".into(), BoundAttr::F32(2.7725887));
            assert_entry(
                "elemwise.relative_bucket_bias",
                &c,
                &format!("::pie::elemwise::relative_bucket_bias<{dt_cpp}>"),
            );
        }

        // 4. elemwise.unary — silu, tanh, sqrt, gelu_erf, gelu_tanh
        for (op, expected) in [
            ("silu", "::pie::elemwise::activation<::pie::bf16, 0>"),
            ("tanh", "::pie::elemwise::activation<::pie::bf16, 1>"),
            ("sqrt", "::pie::elemwise::activation<::pie::bf16, 2>"),
            ("gelu_erf", "::pie::elemwise::activation<::pie::bf16, 3>"),
            ("gelu_tanh", "::pie::linear::act<::pie::bf16, false>"),
        ] {
            let mut c = CallSnapshot {
                symbol: "elemwise.unary".into(),
                bucket_rows: 16,
                ..Default::default()
            };
            set_slot(&mut c, "x", Dtype::Bf16, 16, 128);
            set_slot(&mut c, "y", Dtype::Bf16, 16, 128);
            c.attrs.insert("op".into(), BoundAttr::Str(op.into()));
            c.attrs.insert("fan".into(), BoundAttr::U32(2));
            assert_entry("elemwise.unary", &c, expected);
        }

        // 5. elemwise.binary — add/mul/div/mod + broadcast decline
        for (op, id) in [("add", 0), ("mul", 1), ("div", 2), ("mod", 3)] {
            let mut c = CallSnapshot {
                symbol: "elemwise.binary".into(),
                bucket_rows: 16,
                ..Default::default()
            };
            set_slot(&mut c, "x", Dtype::Bf16, 16, 128);
            set_slot(&mut c, "y", Dtype::Bf16, 16, 128);
            set_slot(&mut c, "z", Dtype::Bf16, 16, 128);
            c.attrs.insert("op".into(), BoundAttr::Str(op.into()));
            assert_entry(
                "elemwise.binary",
                &c,
                &format!("::pie::elemwise::binary<::pie::bf16, {id}>"),
            );
        }
        let mut bcast = CallSnapshot {
            symbol: "elemwise.binary".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut bcast, "x", Dtype::Bf16, 16, 128);
        set_slot(&mut bcast, "y", Dtype::Bf16, 1, 128);
        set_slot(&mut bcast, "z", Dtype::Bf16, 16, 128);
        bcast
            .attrs
            .insert("op".into(), BoundAttr::Str("add".into()));
        assert!(
            eval_configure_variants(get_cfg("elemwise.binary"), &bcast, &dev)
                .unwrap()
                .is_none(),
            "elemwise.binary must decline broadcast shapes"
        );

        // 6. elemwise.cast — same-dtype, f32->bf16, f32->f16, unsupported decline
        let mut cast_same = CallSnapshot {
            symbol: "elemwise.cast".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut cast_same, "x", Dtype::Bf16, 16, 128);
        set_slot(&mut cast_same, "y", Dtype::Bf16, 16, 128);
        cast_same
            .attrs
            .insert("aligned16".into(), BoundAttr::Bool(true));
        assert_entry("elemwise.cast", &cast_same, "::pie::gather::concat_cols");

        for (dst_dt, dt_cpp) in [(Dtype::Bf16, "::pie::bf16"), (Dtype::F16, "::pie::f16")] {
            let mut c = CallSnapshot {
                symbol: "elemwise.cast".into(),
                bucket_rows: 16,
                ..Default::default()
            };
            set_slot(&mut c, "x", Dtype::F32, 16, 128);
            set_slot(&mut c, "y", dst_dt, 16, 128);
            c.attrs.insert("aligned16".into(), BoundAttr::Bool(true));
            assert_entry(
                "elemwise.cast",
                &c,
                &format!("::pie::linear::cast_f32_to<{dt_cpp}>"),
            );
        }
        let mut cast_decl = CallSnapshot {
            symbol: "elemwise.cast".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut cast_decl, "x", Dtype::Bf16, 16, 128);
        set_slot(&mut cast_decl, "y", Dtype::F32, 16, 128);
        assert!(
            eval_configure_variants(get_cfg("elemwise.cast"), &cast_decl, &dev)
                .unwrap()
                .is_none(),
            "elemwise.cast must decline bf16->f32 so floor::dispatch_cast runs"
        );
    }

    #[cfg(all(feature = "star", not(target_arch = "wasm32")))]
    #[test]
    fn cuda_attn_primitives_cover_all_modes_and_match_cuda_abi() {
        use poem::star::pattern::{CallSnapshot, DevSnapshot, eval_configure_variants};
        use poem_ir::{BoundAttr, Dtype, KernelImpl, PassOp};

        let specs = builtin_specs("cuda");
        let dev = DevSnapshot {
            target: "cuda".into(),
            sm_major: 9,
            sm_minor: 0,
            sm_count: 132,
            max_smem: 49152,
            max_smem_optin: 232448,
            ipc_p2p: true,
            max_storage_buffers: 16,
            ..DevSnapshot::default()
        };
        let get_cfg = |sym: &str| {
            let s = specs.iter().find(|s| s.symbol == sym).expect(sym);
            let KernelImpl::PoemConfigure(cfg) = &s.impl_ else {
                panic!("{sym} must be PoemConfigure");
            };
            cfg
        };
        let set_slot = |c: &mut CallSnapshot, name: &str, dt: Dtype, rows: u32, cols: u32| {
            c.dtypes.insert(name.into(), dt);
            c.rows.insert(name.into(), rows);
            c.cols.insert(name.into(), cols);
        };
        let assert_passes = |sym: &str, call: &CallSnapshot, expected: &[&str]| {
            let cfg = get_cfg(sym);
            let plan = eval_configure_variants(cfg, call, &dev)
                .unwrap_or_else(|e| panic!("{sym} errored: {e}"))
                .unwrap_or_else(|| panic!("{sym} unexpectedly declined for `{expected:?}`"));
            assert_eq!(plan.passes.len(), expected.len(), "{sym} pass count");
            for (op, &exp_entry) in plan.passes.iter().zip(expected.iter()) {
                let PassOp::Launch(pass) = op else {
                    panic!("{sym} expected LaunchPass");
                };
                assert_eq!(pass.entry, exp_entry);
                let src = builtin_kernel_source(&pass.source)
                    .unwrap_or_else(|| panic!("{sym} missing embedded source `{}`", pass.source));
                let base = pass
                    .entry
                    .split('<')
                    .next()
                    .unwrap_or(&pass.entry)
                    .rsplit("::")
                    .next()
                    .unwrap_or(&pass.entry);
                let param_cnt = abi_check::cuda_or_hip_param_count(src, base)
                    .or_else(|| {
                        // `selected_sm80.cu` defines MMA/tile kernels in `selected.cuh`.
                        let hdr = pass.source.replace("_sm80.cu", ".cuh");
                        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                            .join("../../kernels")
                            .join(&hdr);
                        std::fs::read_to_string(path)
                            .ok()
                            .and_then(|h| abi_check::cuda_or_hip_param_count(&h, base))
                    })
                    .unwrap_or_else(|| panic!("could not find `{base}` in `{}`", pass.source));
                assert_eq!(
                    pass.args.len(),
                    param_cnt,
                    "{sym} `{}` passes {} args, shader takes {param_cnt}",
                    pass.entry,
                    pass.args.len()
                );
            }
        };

        // 1. attn.kv_append — BF16 NHD, E4M3 HND, shared K=V, BF16 + kv_envelope 2-pass
        let kv_append_base = |hnd: bool, fp8: bool, has_v: bool, env: bool| {
            let mut c = CallSnapshot {
                symbol: "attn.kv_append".into(),
                bucket_rows: 8,
                ..Default::default()
            };
            set_slot(&mut c, "k", Dtype::Bf16, 8, 1024);
            if has_v {
                set_slot(&mut c, "v", Dtype::Bf16, 8, 1024);
            }
            set_slot(&mut c, "write_page", Dtype::U32, 8, 1);
            set_slot(&mut c, "write_offset", Dtype::U32, 8, 1);
            c.attrs.insert("k_rows".into(), BoundAttr::U32(8));
            c.attrs.insert("num_requests".into(), BoundAttr::U32(2));
            c.attrs.insert("kv_bf16".into(), BoundAttr::Bool(!fp8));
            c.attrs.insert("kv_fp8".into(), BoundAttr::Bool(fp8));
            c.attrs.insert("kv_layout_hnd".into(), BoundAttr::Bool(hnd));
            c.attrs
                .insert("kv_has_envelopes".into(), BoundAttr::Bool(env));
            c.attrs.insert("kv_page_size".into(), BoundAttr::U32(16));
            c.attrs.insert("kv_head_stride".into(), BoundAttr::U32(128));
            c.attrs.insert(
                "kv_seq_stride".into(),
                BoundAttr::U32(if hnd { 128 } else { 1024 }),
            );
            c.attrs
                .insert("kv_page_stride_k_elems".into(), BoundAttr::U32(16 * 1024));
            c.attrs
                .insert("kv_page_stride_v_elems".into(), BoundAttr::U32(16 * 1024));
            c
        };
        assert_passes(
            "attn.kv_append",
            &kv_append_base(false, false, true, false),
            &["::pie::attn::kv_append_explicit<::pie::false_type::value, ::pie::bf16>"],
        );
        assert_passes(
            "attn.kv_append",
            &kv_append_base(true, true, true, false),
            &["::pie::attn::kv_append_explicit<::pie::true_type::value, __nv_fp8_e4m3>"],
        );
        assert_passes(
            "attn.kv_append",
            &kv_append_base(false, false, false, false),
            &["::pie::attn::kv_append_explicit<::pie::false_type::value, ::pie::bf16>"],
        );
        assert_passes(
            "attn.kv_append",
            &kv_append_base(false, false, true, true),
            &[
                "::pie::attn::kv_append_explicit<::pie::false_type::value, ::pie::bf16>",
                "::pie::attn::update_appended<::pie::bf16>",
            ],
        );

        // 2. attn.dense — the tensor-core kernel up to 96 columns, the
        // warp-a-row kernel's stamps 128 and 256 past it
        for (hd, entry) in [
            (48u32, "::pie::attn::dense_bidirectional_mma<48>"),
            (72, "::pie::attn::dense_bidirectional_mma<72>"),
            (128, "::pie::attn::dense_bidirectional<128, 4>"),
            (192, "::pie::attn::dense_bidirectional<256, 4>"),
        ] {
            let mut c = CallSnapshot {
                symbol: "attn.dense".into(),
                bucket_rows: 16,
                ..Default::default()
            };
            set_slot(&mut c, "q", Dtype::Bf16, 16, hd * 8);
            set_slot(&mut c, "k", Dtype::Bf16, 16, hd * 4);
            set_slot(&mut c, "v", Dtype::Bf16, 16, hd * 4);
            set_slot(&mut c, "segments", Dtype::I32, 3, 1);
            set_slot(&mut c, "o", Dtype::Bf16, 16, hd * 8);
            c.attrs.insert("head_dim".into(), BoundAttr::U32(hd));
            c.attrs.insert("sm_scale".into(), BoundAttr::F32(0.125));
            c.attrs.insert("q_rows".into(), BoundAttr::U32(16));
            c.attrs.insert("num_segments".into(), BoundAttr::U32(2));
            assert_passes("attn.dense", &c, &[entry]);
        }

        // 3. attn.voxel — all 6 widths
        for (w, qpw) in [
            (64u32, 8),
            (128, 4),
            (256, 4),
            (512, 2),
            (640, 1),
            (1024, 1),
        ] {
            let mut c = CallSnapshot {
                symbol: "attn.voxel".into(),
                bucket_rows: 32,
                ..Default::default()
            };
            set_slot(&mut c, "q", Dtype::Bf16, 32, w);
            set_slot(&mut c, "k", Dtype::Bf16, 32, w);
            set_slot(&mut c, "v", Dtype::Bf16, 32, w);
            set_slot(&mut c, "grid", Dtype::I32, 2, 4);
            set_slot(&mut c, "o", Dtype::Bf16, 32, w);
            c.attrs.insert("seg_frames".into(), BoundAttr::I32(0));
            c.attrs
                .insert("sm_scale".into(), BoundAttr::F32(0.08838835));
            c.attrs.insert("q_rows".into(), BoundAttr::U32(32));
            c.attrs.insert("lanes".into(), BoundAttr::U32(2));
            c.attrs.insert("aligned16".into(), BoundAttr::Bool(true));
            assert_passes(
                "attn.voxel",
                &c,
                &[&format!("::pie::attn::voxel::attention<{w}, {qpw}>")],
            );
        }

        // 4. attn.replay_floor & attn.kv_ends
        let mut rf = CallSnapshot {
            symbol: "attn.replay_floor".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut rf, "positions", Dtype::I32, 16, 1);
        set_slot(&mut rf, "floor", Dtype::I32, 16, 1);
        rf.attrs.insert("mark".into(), BoundAttr::Bool(true));
        rf.attrs.insert("lanes".into(), BoundAttr::U32(4));
        rf.attrs.insert("atoms".into(), BoundAttr::U32(1));
        rf.attrs.insert("write_state".into(), BoundAttr::Bool(true));
        assert_passes("attn.replay_floor", &rf, &["::pie::attn::replay_floor"]);

        let mut ke = CallSnapshot {
            symbol: "attn.kv_ends".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut ke, "request_of_token", Dtype::I32, 16, 1);
        set_slot(&mut ke, "ends", Dtype::I32, 16, 1);
        ke.attrs.insert("rows".into(), BoundAttr::U32(16));
        ke.attrs.insert("kv_page_size".into(), BoundAttr::U32(16));
        assert_passes("attn.kv_ends", &ke, &["::pie::attn::kv_ends"]);

        // 5. attn.mla_kv_append — BF16, FP8, & index-only (k_pe absent)
        let mut mla_bf16 = CallSnapshot {
            symbol: "attn.mla_kv_append".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        set_slot(&mut mla_bf16, "kv_c", Dtype::Bf16, 8, 512);
        set_slot(&mut mla_bf16, "k_pe", Dtype::Bf16, 8, 64);
        mla_bf16.attrs.insert("ckv_rows".into(), BoundAttr::U32(8));
        mla_bf16
            .attrs
            .insert("num_requests".into(), BoundAttr::U32(2));
        mla_bf16
            .attrs
            .insert("kv_page_size".into(), BoundAttr::U32(16));
        mla_bf16
            .attrs
            .insert("kv_keys_dtype".into(), BoundAttr::Str("bf16".into()));
        mla_bf16
            .attrs
            .insert("kv_values_dtype".into(), BoundAttr::Str("bf16".into()));
        mla_bf16
            .attrs
            .insert("kv_keys_width".into(), BoundAttr::U32(512));
        mla_bf16
            .attrs
            .insert("kv_page_stride_k_elems".into(), BoundAttr::U32(16 * 512));
        mla_bf16
            .attrs
            .insert("kv_page_stride_v_elems".into(), BoundAttr::U32(16 * 64));
        assert_passes(
            "attn.mla_kv_append",
            &mla_bf16,
            &["::pie::attn::mla::mla_kv_append"],
        );
        let mut mla_fp8 = mla_bf16.clone();
        mla_fp8
            .attrs
            .insert("kv_keys_dtype".into(), BoundAttr::Str("u8".into()));
        mla_fp8
            .attrs
            .insert("kv_keys_width".into(), BoundAttr::U32(576));
        assert_passes(
            "attn.mla_kv_append",
            &mla_fp8,
            &["::pie::attn::mla::mla_kv_append_fp8"],
        );
        let mut idx_kv = CallSnapshot {
            symbol: "attn.mla_kv_append".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        set_slot(&mut idx_kv, "kv_c", Dtype::Bf16, 8, 128);
        idx_kv.attrs.insert("ckv_rows".into(), BoundAttr::U32(8));
        idx_kv
            .attrs
            .insert("num_requests".into(), BoundAttr::U32(2));
        idx_kv.attrs.insert("kv_bf16".into(), BoundAttr::Bool(true));
        idx_kv
            .attrs
            .insert("kv_layout_hnd".into(), BoundAttr::Bool(false));
        idx_kv
            .attrs
            .insert("kv_seq_stride".into(), BoundAttr::U32(128));
        idx_kv
            .attrs
            .insert("kv_page_size".into(), BoundAttr::U32(16));
        idx_kv
            .attrs
            .insert("kv_page_stride_k_elems".into(), BoundAttr::U32(16 * 128));
        idx_kv
            .attrs
            .insert("kv_page_stride_v_elems".into(), BoundAttr::U32(16 * 128));
        assert_passes(
            "attn.mla_kv_append",
            &idx_kv,
            &["::pie::attn::mla::mla_kv_append"],
        );

        // 6. attn.index_block_mean

        let mut ibm = CallSnapshot {
            symbol: "attn.index_block_mean".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        set_slot(&mut ibm, "boundary_pos", Dtype::I32, 8, 1);
        set_slot(&mut ibm, "boundary_req", Dtype::I32, 8, 1);
        set_slot(&mut ibm, "entries", Dtype::Bf16, 8, 128);
        ibm.attrs.insert("head_dim".into(), BoundAttr::U32(128));
        ibm.attrs.insert("ratio".into(), BoundAttr::U32(4));
        ibm.attrs.insert("rows".into(), BoundAttr::U32(8));
        ibm.attrs.insert("kv_bf16".into(), BoundAttr::Bool(true));
        ibm.attrs
            .insert("kv_layout_hnd".into(), BoundAttr::Bool(false));
        ibm.attrs
            .insert("kv_seq_stride".into(), BoundAttr::U32(128));
        ibm.attrs.insert("kv_page_size".into(), BoundAttr::U32(16));
        ibm.attrs
            .insert("kv_page_stride_k_elems".into(), BoundAttr::U32(16 * 128));
        assert_passes(
            "attn.index_block_mean",
            &ibm,
            &["::pie::attn::compressed::index_block_mean_paged<::pie::bf16>"],
        );

        // 7. attn.pool_boundary — decode & prefill
        for (is_step, exp) in [
            (
                true,
                "::pie::attn::compressed::pool_boundary_decode<::pie::i32>",
            ),
            (
                false,
                "::pie::attn::compressed::pool_boundary_prefill<::pie::i32>",
            ),
        ] {
            let mut pb = CallSnapshot {
                symbol: "attn.pool_boundary".into(),
                bucket_rows: 8,
                ..Default::default()
            };
            set_slot(&mut pb, "positions", Dtype::I32, 8, 1);
            set_slot(&mut pb, "row_valid", Dtype::U8, 8, 1);
            set_slot(&mut pb, "boundary_pos", Dtype::I32, 8, 1);
            set_slot(&mut pb, "boundary_req", Dtype::I32, 8, 1);
            set_slot(&mut pb, "boundary_rope", Dtype::I32, 8, 1);
            pb.attrs.insert("ratio".into(), BoundAttr::U32(4));
            pb.attrs.insert("rows".into(), BoundAttr::U32(8));
            pb.attrs.insert("is_step".into(), BoundAttr::Bool(is_step));
            pb.attrs.insert("num_requests".into(), BoundAttr::U32(2));
            assert_passes("attn.pool_boundary", &pb, &[exp]);
        }

        // 8. attn.pool_kv_append
        let mut pkv = CallSnapshot {
            symbol: "attn.pool_kv_append".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        set_slot(&mut pkv, "entries", Dtype::Bf16, 8, 512);
        set_slot(&mut pkv, "boundary_pos", Dtype::I32, 8, 1);
        set_slot(&mut pkv, "boundary_req", Dtype::I32, 8, 1);
        pkv.attrs.insert("rows".into(), BoundAttr::U32(8));
        pkv.attrs.insert("kv_bf16".into(), BoundAttr::Bool(true));
        pkv.attrs
            .insert("kv_seq_stride".into(), BoundAttr::U32(128));
        pkv.attrs.insert("kv_page_size".into(), BoundAttr::U32(16));
        pkv.attrs
            .insert("kv_page_stride_k_elems".into(), BoundAttr::U32(16 * 128));
        assert_passes(
            "attn.pool_kv_append",
            &pkv,
            &["::pie::attn::compressed::pool_store_entries<::pie::bf16>"],
        );

        // 9. attn.pool_lse — MMA & scalar, dense & selected
        for (mma, sel, exp) in [
            (
                true,
                false,
                "::pie::attn::compressed::pool_lse_mma<128, false>",
            ),
            (
                true,
                true,
                "::pie::attn::compressed::pool_lse_mma<128, true>",
            ),
            (
                false,
                false,
                "::pie::attn::compressed::pool_lse_paged<false>",
            ),
            (false, true, "::pie::attn::compressed::pool_lse_paged<true>"),
        ] {
            let mut pl = CallSnapshot {
                symbol: "attn.pool_lse".into(),
                bucket_rows: 8,
                ..Default::default()
            };
            set_slot(&mut pl, "q", Dtype::Bf16, 8, 16 * 128);
            set_slot(&mut pl, "positions", Dtype::I32, 8, 1);
            set_slot(&mut pl, "request_of_token", Dtype::I32, 8, 1);
            if sel {
                set_slot(&mut pl, "selection", Dtype::I32, 8, 64);
            }
            set_slot(&mut pl, "o", Dtype::Bf16, 8, 16 * 128);
            set_slot(&mut pl, "lse", Dtype::F32, 8, 16);
            pl.attrs.insert("ratio".into(), BoundAttr::U32(4));
            pl.attrs
                .insert("top_k".into(), BoundAttr::U32(if sel { 64 } else { 0 }));
            pl.attrs.insert("heads".into(), BoundAttr::U32(16));
            pl.attrs.insert("head_dim".into(), BoundAttr::U32(128));
            pl.attrs
                .insert("sm_scale".into(), BoundAttr::F32(0.08838835));
            pl.attrs.insert("o_rows".into(), BoundAttr::U32(8));
            pl.attrs
                .insert("kv_layout_hnd".into(), BoundAttr::Bool(false));
            pl.attrs.insert("kv_seq_stride".into(), BoundAttr::U32(32));
            pl.attrs.insert("kv_page_size".into(), BoundAttr::U32(16));
            pl.attrs
                .insert("kv_page_stride_k_elems".into(), BoundAttr::U32(16 * 32));
            pl.tuning.insert("pool_mma".into(), BoundAttr::Bool(mma));
            assert_passes("attn.pool_lse", &pl, &[exp]);
        }

        // 10. attn.selected — tile MMA, cluster MMA, warps MMA, scalar
        let sel_base = |o_rows: u32, mma: bool, cluster: u32| {
            let mut c = CallSnapshot {
                symbol: "attn.selected".into(),
                bucket_rows: o_rows,
                ..Default::default()
            };
            set_slot(&mut c, "q", Dtype::Bf16, o_rows, 32 * 128);
            set_slot(&mut c, "selection", Dtype::I32, o_rows, 64);
            set_slot(&mut c, "o", Dtype::Bf16, o_rows, 32 * 128);
            c.attrs.insert("head_dim".into(), BoundAttr::U32(128));
            c.attrs.insert("kv_heads".into(), BoundAttr::U32(4));
            c.attrs
                .insert("sm_scale".into(), BoundAttr::F32(0.08838835));
            c.attrs.insert("ratio".into(), BoundAttr::U32(16));
            c.attrs.insert("per_head".into(), BoundAttr::Bool(false));
            c.attrs.insert("o_rows".into(), BoundAttr::U32(o_rows));
            c.attrs.insert("num_requests".into(), BoundAttr::U32(1));
            c.attrs.insert("kv_page_size".into(), BoundAttr::U32(16));
            c.attrs
                .insert("kv_max_pages_per_request".into(), BoundAttr::U32(128));
            c.attrs.insert(
                "kv_page_stride_k_elems".into(),
                BoundAttr::U32(16 * 4 * 128),
            );
            c.attrs.insert(
                "kv_page_stride_v_elems".into(),
                BoundAttr::U32(16 * 4 * 128),
            );
            c.tuning.insert("selected_mma".into(), BoundAttr::Bool(mma));
            c.tuning
                .insert("selected_cluster".into(), BoundAttr::U32(cluster));
            c
        };
        assert_passes(
            "attn.selected",
            &sel_base(16, true, 0),
            &["::pie::attn::selected::mma::sdpa_paged_selected_tile_kernel<128>"],
        );
        assert_passes(
            "attn.selected",
            &sel_base(1, true, 4),
            &["::pie::attn::selected::mma::sdpa_paged_selected_mma_kernel<128, 8, 4>"],
        );
        assert_passes(
            "attn.selected",
            &sel_base(1, true, 0),
            &["::pie::attn::selected::mma::sdpa_paged_selected_mma_kernel<128, 16>"],
        );
        assert_passes(
            "attn.selected",
            &sel_base(1, false, 0),
            &["::pie::attn::selected::sdpa_paged_selected_kernel<::pie::bf16>"],
        );
    }

    #[cfg(all(feature = "star", not(target_arch = "wasm32")))]
    #[test]
    fn cuda_linear_primitives_cover_all_modes_and_match_cuda_abi() {
        use poem::star::pattern::{CallSnapshot, DevSnapshot, eval_configure_variants};
        use poem_ir::kernel::BlasGemmKind;
        use poem_ir::{BoundAttr, Dtype, KernelImpl, PassOp};

        let specs = builtin_specs("cuda");
        let dev = DevSnapshot {
            target: "cuda".into(),
            sm_major: 8,
            sm_minor: 9,
            sm_count: 142,
            max_smem: 101376,
            max_smem_optin: 101376,
            ipc_p2p: true,
            max_storage_buffers: 16,
            ..DevSnapshot::default()
        };
        let get_cfg = |sym: &str| {
            let s = specs.iter().find(|s| s.symbol == sym).expect(sym);
            let KernelImpl::PoemConfigure(cfg) = &s.impl_ else {
                panic!("{sym} must be PoemConfigure");
            };
            cfg
        };
        let set_slot = |c: &mut CallSnapshot, name: &str, dt: Dtype, rows: u32, cols: u32| {
            c.dtypes.insert(name.into(), dt);
            c.rows.insert(name.into(), rows);
            c.cols.insert(name.into(), cols);
        };
        let assert_launch = |sym: &str, call: &CallSnapshot, exp_entry: &str, exp_pdl: bool| {
            let plan = eval_configure_variants(get_cfg(sym), call, &dev)
                .unwrap_or_else(|e| panic!("{sym} errored: {e}"))
                .unwrap_or_else(|| panic!("{sym} unexpectedly declined for `{exp_entry}`"));
            assert_eq!(plan.passes.len(), 1, "{sym} pass count");
            let PassOp::Launch(pass) = &plan.passes[0] else {
                panic!("{sym} expected LaunchPass");
            };
            assert_eq!(pass.entry, exp_entry);
            assert_eq!(
                pass.programmatic, exp_pdl,
                "{sym} `{exp_entry}` programmatic mismatch"
            );
            let src = builtin_kernel_source(&pass.source)
                .unwrap_or_else(|| panic!("{sym} missing embedded source `{}`", pass.source));
            let base = pass
                .entry
                .split('<')
                .next()
                .unwrap_or(&pass.entry)
                .rsplit("::")
                .next()
                .unwrap_or(&pass.entry);
            let param_cnt = abi_check::cuda_or_hip_param_count(src, base)
                .unwrap_or_else(|| panic!("{sym} could not parse `{base}` in `{}`", pass.source));
            assert_eq!(
                pass.args.len(),
                param_cnt,
                "{sym} `{}` arg count mismatch vs `{}`",
                pass.entry,
                pass.source
            );
        };
        let assert_blas = |sym: &str,
                           call: &CallSnapshot,
                           exp_kind: BlasGemmKind,
                           exp_trans_b: bool,
                           exp_mnk: (u32, u32, u32)| {
            let plan = eval_configure_variants(get_cfg(sym), call, &dev)
                .unwrap_or_else(|e| panic!("{sym} errored: {e}"))
                .unwrap_or_else(|| panic!("{sym} unexpectedly declined for `{exp_kind:?}`"));
            assert_eq!(plan.passes.len(), 1, "{sym} pass count");
            let PassOp::BlasGemm(bg) = &plan.passes[0] else {
                panic!("{sym} expected BlasGemm pass");
            };
            assert_eq!(bg.kind, exp_kind);
            assert_eq!(bg.trans_b, exp_trans_b);
            assert_eq!((bg.m, bg.n, bg.k), exp_mnk);
        };

        // 1. linear.matmul: dense bf16, f32_out, lm_head, and f32 lane_gemm
        for (y_dt, logits, exp_kind) in [
            (Dtype::Bf16, false, BlasGemmKind::Bf16),
            (Dtype::F32, false, BlasGemmKind::F32Out),
            (Dtype::Bf16, true, BlasGemmKind::LmHead),
        ] {
            let mut c = CallSnapshot {
                symbol: "linear.matmul".into(),
                bucket_rows: 16,
                ..Default::default()
            };
            set_slot(&mut c, "act", Dtype::Bf16, 16, 512);
            set_slot(&mut c, "w", Dtype::Bf16, 256, 512);
            set_slot(&mut c, "y", y_dt, 16, 256);
            c.attrs.insert("logits".into(), BoundAttr::Bool(logits));
            assert_blas("linear.matmul", &c, exp_kind, true, (16, 256, 512));
        }
        let mut lane_c = CallSnapshot {
            symbol: "linear.matmul".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        set_slot(&mut lane_c, "act", Dtype::F32, 8, 64);
        set_slot(&mut lane_c, "w", Dtype::Bf16, 32, 64);
        set_slot(&mut lane_c, "y", Dtype::F32, 8, 32);
        lane_c.attrs.insert("logits".into(), BoundAttr::Bool(false));
        assert_launch(
            "linear.matmul",
            &lane_c,
            "::pie::linear::lane_gemm<float, ::pie::bf16, float>",
            false,
        );

        // 2. linear.batched_matmul (both trans_b = true and false)
        for trans_b in [true, false] {
            let mut c = CallSnapshot {
                symbol: "linear.batched_matmul".into(),
                bucket_rows: 4,
                ..Default::default()
            };
            set_slot(&mut c, "act", Dtype::Bf16, 4, 16 * 128);
            set_slot(&mut c, "w", Dtype::Bf16, 16 * 64, 128);
            set_slot(&mut c, "y", Dtype::Bf16, 4, 16 * 64);
            c.attrs.insert("heads".into(), BoundAttr::U32(16));
            c.attrs.insert("k".into(), BoundAttr::U32(128));
            c.attrs.insert("n".into(), BoundAttr::U32(64));
            c.attrs
                .insert("w_transposed".into(), BoundAttr::Bool(trans_b));
            assert_blas(
                "linear.batched_matmul",
                &c,
                BlasGemmKind::StridedBatched { batch: 16 },
                trans_b,
                (4, 64, 128),
            );
        }

        // 3. linear.group_routes
        let mut gr = CallSnapshot {
            symbol: "linear.group_routes".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        set_slot(&mut gr, "routes", Dtype::I32, 8, 4);
        gr.attrs.insert("groups".into(), BoundAttr::U32(4));
        assert_launch(
            "linear.group_routes",
            &gr,
            "::pie::linear::group_routes",
            false,
        );

        // 4. linear.matmul_grouped
        let mut mg = CallSnapshot {
            symbol: "linear.matmul_grouped".into(),
            bucket_rows: 1,
            ..Default::default()
        };
        set_slot(&mut mg, "x", Dtype::Bf16, 1, 4 * 128);
        set_slot(&mut mg, "w", Dtype::Bf16, 4 * 64, 128);
        set_slot(&mut mg, "y", Dtype::Bf16, 1, 4 * 64);
        mg.attrs.insert("groups".into(), BoundAttr::U32(4));
        assert_blas(
            "linear.matmul_grouped",
            &mg,
            BlasGemmKind::StridedBatched { batch: 4 },
            true,
            (1, 64, 128),
        );

        // 5. linear.moe_route — all 6 score variants + lane vs block softmax
        let route_base = |sk: &str, experts: u32, top_k: u32, dt: Dtype| {
            let mut c = CallSnapshot {
                symbol: "linear.moe_route".into(),
                bucket_rows: 8,
                ..Default::default()
            };
            set_slot(&mut c, "logits", dt, 8, experts);
            set_slot(&mut c, "routes", Dtype::I32, 8, top_k);
            set_slot(&mut c, "weights", Dtype::F32, 8, top_k);
            c.attrs
                .insert("score_kind".into(), BoundAttr::Str(sk.into()));
            c.attrs.insert("experts".into(), BoundAttr::U32(experts));
            c.attrs.insert("top_k".into(), BoundAttr::U32(top_k));
            c.attrs.insert("renormalize".into(), BoundAttr::Bool(true));
            c.attrs.insert("scaling".into(), BoundAttr::F32(1.0));
            c.attrs.insert("sink".into(), BoundAttr::U32(0));
            c.attrs.insert("vocab".into(), BoundAttr::U32(0));
            c.tuning.insert("pdl".into(), BoundAttr::Bool(true));
            c
        };
        assert_launch(
            "linear.moe_route",
            &route_base("softmax", 64, 8, Dtype::Bf16),
            "::pie::linear::moe_topk_softmax_lane<::pie::bf16, 2>",
            true,
        );
        assert_launch(
            "linear.moe_route",
            &route_base("softmax", 64, 24, Dtype::Bf16),
            "::pie::linear::moe_topk_softmax<::pie::bf16>",
            false,
        );
        let mut r_sc = route_base("softmax_scaled", 128, 8, Dtype::Bf16);
        set_slot(&mut r_sc, "scale", Dtype::Bf16, 1, 128);
        assert_launch(
            "linear.moe_route",
            &r_sc,
            "::pie::linear::moe_topk_softmax_lane<::pie::bf16, 4>",
            true,
        );
        let mut r_sc_blk = route_base("softmax_scaled", 128, 24, Dtype::Bf16);
        set_slot(&mut r_sc_blk, "scale", Dtype::Bf16, 1, 128);
        assert_launch(
            "linear.moe_route",
            &r_sc_blk,
            "::pie::linear::moe_topk_softmax_scaled<::pie::bf16>",
            false,
        );
        let mut r_sig = route_base("sigmoid", 256, 8, Dtype::F32);
        set_slot(&mut r_sig, "bias", Dtype::F32, 1, 256);
        assert_launch(
            "linear.moe_route",
            &r_sig,
            "::pie::linear::moe_topk_ranked<float, false, 8>",
            true,
        );
        let mut r_sp = route_base("sqrt_softplus", 128, 6, Dtype::Bf16);
        set_slot(&mut r_sp, "bias", Dtype::F32, 1, 128);
        assert_launch(
            "linear.moe_route",
            &r_sp,
            "::pie::linear::moe_topk_ranked<::pie::bf16, true, 4>",
            true,
        );
        let mut r_sink = route_base("sigmoid_sink", 64, 4, Dtype::Bf16);
        set_slot(&mut r_sink, "logits", Dtype::Bf16, 8, 66);
        set_slot(&mut r_sink, "routes", Dtype::I32, 8, 6);
        set_slot(&mut r_sink, "weights", Dtype::F32, 8, 6);
        set_slot(&mut r_sink, "bias", Dtype::F32, 1, 66);
        set_slot(&mut r_sink, "scale", Dtype::F32, 1, 1);
        r_sink.attrs.insert("sink".into(), BoundAttr::U32(2));
        assert_launch(
            "linear.moe_route",
            &r_sink,
            "::pie::linear::moe_topk_sigmoid_sink<::pie::bf16>",
            false,
        );
        let mut r_hash = route_base("hash", 64, 4, Dtype::Bf16);
        set_slot(&mut r_hash, "ids", Dtype::I32, 8, 1);
        set_slot(&mut r_hash, "table", Dtype::I64, 32000, 4);
        r_hash.attrs.insert("vocab".into(), BoundAttr::U32(32000));
        assert_launch(
            "linear.moe_route",
            &r_hash,
            "::pie::linear::hash_route_gather",
            false,
        );

        // 6. linear.moe_combine (vec8 PDL, scalar, sum_add)
        let mut mc_vec8 = CallSnapshot {
            symbol: "linear.weighted_sum".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        set_slot(&mut mc_vec8, "routed", Dtype::Bf16, 32, 512);
        set_slot(&mut mc_vec8, "weights", Dtype::F32, 8, 4);
        set_slot(&mut mc_vec8, "y", Dtype::Bf16, 8, 512);
        mc_vec8
            .attrs
            .insert("aligned16".into(), BoundAttr::Bool(true));
        mc_vec8.tuning.insert("pdl".into(), BoundAttr::Bool(true));
        assert_launch(
            "linear.weighted_sum",
            &mc_vec8,
            "::pie::linear::moe_weighted_sum_vec8<::pie::bf16>",
            true,
        );
        let mut mc_scalar = mc_vec8.clone();
        mc_scalar
            .attrs
            .insert("aligned16".into(), BoundAttr::Bool(false));
        assert_launch(
            "linear.weighted_sum",
            &mc_scalar,
            "::pie::linear::moe_weighted_sum<::pie::bf16>",
            false,
        );
        let mut mc_add = CallSnapshot {
            symbol: "linear.weighted_sum".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        set_slot(&mut mc_add, "routed", Dtype::Bf16, 32, 512);
        set_slot(&mut mc_add, "shared", Dtype::Bf16, 8, 512);
        set_slot(&mut mc_add, "y", Dtype::Bf16, 8, 512);
        mc_add
            .attrs
            .insert("aligned16".into(), BoundAttr::Bool(false));
        assert_launch(
            "linear.weighted_sum",
            &mc_add,
            "::pie::linear::moe_sum_add<::pie::bf16>",
            false,
        );

        // 7. linear.moe_select (by_token and by_route with PDL)
        for (x_rows, form) in [(4u32, "by_token"), (16u32, "by_route")] {
            let mut ms = CallSnapshot {
                symbol: "linear.indexed_matmul".into(),
                bucket_rows: 4,
                ..Default::default()
            };
            set_slot(&mut ms, "x", Dtype::Bf16, x_rows, 512);
            set_slot(&mut ms, "bank", Dtype::Bf16, 8, 256 * 512);
            set_slot(&mut ms, "routes", Dtype::I32, 4, 4);
            set_slot(&mut ms, "y", Dtype::Bf16, 16, 256);
            ms.tuning.insert("pdl".into(), BoundAttr::Bool(true));
            assert_launch(
                "linear.indexed_matmul",
                &ms,
                &format!("::pie::linear::moe_matmul_select_gemv_{form}<::pie::bf16, 4>"),
                true,
            );
        }

        // 8. linear.rel_bias
        let mut rb = CallSnapshot {
            symbol: "linear.rel_bias".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        set_slot(&mut rb, "x", Dtype::Bf16, 8, 16 * 64);
        set_slot(&mut rb, "w", Dtype::Bf16, 64, 128);
        set_slot(&mut rb, "y", Dtype::F32, 8, 16 * 128);
        rb.attrs.insert("heads".into(), BoundAttr::U32(16));
        rb.attrs.insert("d_rel".into(), BoundAttr::U32(64));
        rb.attrs.insert("extent".into(), BoundAttr::U32(128));
        assert_launch(
            "linear.rel_bias",
            &rb,
            "::pie::elemwise::rel_bias<::pie::bf16>",
            false,
        );

        let dev_sm90 = DevSnapshot {
            sm_major: 9,
            sm_minor: 0,
            sm_count: 132,
            max_smem: 232448,
            max_smem_optin: 232448,
            max_cluster: 16,
            ..dev.clone()
        };
        let dev_sm100 = DevSnapshot {
            sm_major: 10,
            sm_minor: 0,
            sm_count: 148,
            max_smem: 232448,
            max_smem_optin: 232448,
            tcgen05: true,
            max_cluster: 16,
            ..dev.clone()
        };
        let assert_plan_abi =
            |sym: &str, call: &CallSnapshot, d: &DevSnapshot, exp_entries: &[Option<&str>]| {
                let plan = eval_configure_variants(get_cfg(sym), call, d)
                    .unwrap_or_else(|e| panic!("{sym} errored: {e}"))
                    .unwrap_or_else(|| panic!("{sym} unexpectedly declined"));
                assert_eq!(
                    plan.passes.len(),
                    exp_entries.len(),
                    "{sym} pass count mismatch"
                );
                for (pass, exp) in plan.passes.iter().zip(exp_entries.iter()) {
                    match (pass, exp) {
                        (PassOp::Launch(lp), Some(exp_entry)) => {
                            assert_eq!(lp.entry, *exp_entry, "{sym} entry mismatch");
                            let src = builtin_kernel_source(&lp.source).unwrap_or_else(|| {
                                panic!("{sym} missing embedded source `{}`", lp.source)
                            });
                            let base = lp
                                .entry
                                .split('<')
                                .next()
                                .unwrap_or(&lp.entry)
                                .rsplit("::")
                                .next()
                                .unwrap_or(&lp.entry);
                            let param_cnt = abi_check::cuda_or_hip_param_count(src, base)
                                .unwrap_or_else(|| {
                                    panic!("{sym} could not parse `{base}` in `{}`", lp.source)
                                });
                            assert_eq!(
                                lp.args.len(),
                                param_cnt,
                                "{sym} `{}` arg count mismatch vs `{}`",
                                lp.entry,
                                lp.source
                            );
                        }
                        (PassOp::BlasGemm(_), None) => {}
                        other => panic!("{sym} unexpected pass shape: {other:?}"),
                    }
                }
                plan
            };

        // 9. linear.matmul F32 HC project (tile, split+fold, scalar)
        let mut hc_tile = CallSnapshot {
            symbol: "linear.matmul".into(),
            bucket_rows: 128,
            ..Default::default()
        };
        set_slot(&mut hc_tile, "act", Dtype::F32, 128, 2048);
        set_slot(&mut hc_tile, "w", Dtype::F32, 24, 2048);
        set_slot(&mut hc_tile, "y", Dtype::F32, 128, 24);
        hc_tile
            .attrs
            .insert("logits".into(), BoundAttr::Bool(false));
        hc_tile
            .attrs
            .insert("aligned16".into(), BoundAttr::Bool(true));
        hc_tile
            .tuning
            .insert("hc_tile".into(), BoundAttr::Bool(true));
        assert_plan_abi(
            "linear.matmul",
            &hc_tile,
            &dev,
            &[
                Some("::pie::elemwise::hc_project_tile<64, 4, 64, 2>"),
                Some("::pie::elemwise::hc_project_fold"),
            ],
        );
        let mut hc_split = CallSnapshot {
            symbol: "linear.matmul".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        set_slot(&mut hc_split, "act", Dtype::F32, 8, 1024);
        set_slot(&mut hc_split, "w", Dtype::F32, 24, 1024);
        set_slot(&mut hc_split, "y", Dtype::F32, 8, 24);
        hc_split
            .attrs
            .insert("logits".into(), BoundAttr::Bool(false));
        hc_split
            .attrs
            .insert("aligned16".into(), BoundAttr::Bool(true));
        assert_plan_abi(
            "linear.matmul",
            &hc_split,
            &dev,
            &[
                Some("::pie::elemwise::hc_project_split<4, 3>"),
                Some("::pie::elemwise::hc_project_fold"),
            ],
        );
        let mut hc_scalar = CallSnapshot {
            symbol: "linear.matmul".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        set_slot(&mut hc_scalar, "act", Dtype::F32, 8, 102);
        set_slot(&mut hc_scalar, "w", Dtype::F32, 24, 102);
        set_slot(&mut hc_scalar, "y", Dtype::F32, 8, 24);
        hc_scalar
            .attrs
            .insert("logits".into(), BoundAttr::Bool(false));
        assert_plan_abi(
            "linear.matmul",
            &hc_scalar,
            &dev,
            &[Some("::pie::elemwise::hc_project<256>")],
        );

        // 10. linear.matmul_grouped extensions (GEMV, FP8 MMA, wide FP8 dequant -> cuBLAS)
        let mut mg_gemv = mg.clone();
        mg_gemv
            .attrs
            .insert("aligned16".into(), BoundAttr::Bool(true));
        mg_gemv.attrs.insert("fp8".into(), BoundAttr::Bool(false));
        mg_gemv
            .tuning
            .insert("grouped_gemv".into(), BoundAttr::Bool(true));
        assert_launch(
            "linear.matmul_grouped",
            &mg_gemv,
            "::pie::linear::gemv_bf16_grouped_kernel<::pie::i32(4)>",
            false,
        );
        let mut mg_fp8_narrow = CallSnapshot {
            symbol: "linear.matmul_grouped".into(),
            bucket_rows: 4,
            ..Default::default()
        };
        set_slot(&mut mg_fp8_narrow, "x", Dtype::Bf16, 4, 4 * 512);
        set_slot(&mut mg_fp8_narrow, "w", Dtype::Bf16, 4 * 128, 512);
        set_slot(&mut mg_fp8_narrow, "y", Dtype::Bf16, 4, 4 * 128);
        mg_fp8_narrow
            .attrs
            .insert("groups".into(), BoundAttr::U32(4));
        mg_fp8_narrow
            .attrs
            .insert("aligned16".into(), BoundAttr::Bool(false));
        mg_fp8_narrow
            .attrs
            .insert("fp8".into(), BoundAttr::Bool(true));
        assert_plan_abi(
            "linear.matmul_grouped",
            &mg_fp8_narrow,
            &dev,
            &[Some(
                "::pie::linear::grouped_mma_fp8b128<::pie::i32(4), ::pie::i32(4), ::pie::i32(2)>",
            )],
        );
        let mut mg_fp8_wide = mg_fp8_narrow.clone();
        mg_fp8_wide.bucket_rows = 32;
        set_slot(&mut mg_fp8_wide, "x", Dtype::Bf16, 32, 4 * 512);
        set_slot(&mut mg_fp8_wide, "y", Dtype::Bf16, 32, 4 * 128);
        assert_plan_abi(
            "linear.matmul_grouped",
            &mg_fp8_wide,
            &dev,
            &[Some("::pie::linear::dequantize_fp8b128"), None],
        );

        // 11. linear.matmul_kquant (all 5 schemes)
        for (row_bytes, name) in [
            (84u32, "matmul_q2k"),
            (110, "matmul_q3k"),
            (144, "matmul_q4k"),
            (176, "matmul_q5k"),
            (210, "matmul_q6k"),
        ] {
            let mut kq = CallSnapshot {
                symbol: "linear.matmul_kquant".into(),
                bucket_rows: 4,
                ..Default::default()
            };
            set_slot(&mut kq, "act", Dtype::Bf16, 4, 256);
            set_slot(&mut kq, "w", Dtype::U8, 128, row_bytes);
            set_slot(&mut kq, "y", Dtype::Bf16, 4, 128);
            assert_launch(
                "linear.matmul_kquant",
                &kq,
                &format!("::pie::linear::{name}<::pie::bf16, ::pie::i32(4)>"),
                false,
            );
        }

        // 12. linear.matmul_fp8_gemv (gran=128 and gran=32)
        for (gran, suffix) in [(128u32, ""), (32, ", 32")] {
            let mut fg = CallSnapshot {
                symbol: "linear.matmul_fp8_gemv".into(),
                bucket_rows: 2,
                ..Default::default()
            };
            set_slot(&mut fg, "act", Dtype::Bf16, 2, 1024);
            set_slot(&mut fg, "w", Dtype::E4m3, 256, 1024);
            set_slot(&mut fg, "scales", Dtype::U8, 256, 1024 / gran);
            set_slot(&mut fg, "y", Dtype::Bf16, 2, 256);
            fg.attrs.insert("gran".into(), BoundAttr::U32(gran));
            fg.attrs.insert("aligned16".into(), BoundAttr::Bool(true));
            fg.tuning
                .insert("gemm_fp8_gemv_until".into(), BoundAttr::U32(4));
            fg.tuning.insert("pdl".into(), BoundAttr::Bool(true));
            assert_launch(
                "linear.matmul_fp8_gemv",
                &fg,
                &format!("::pie::linear::fp8_block_gemv<8, 4, 2{suffix}>"),
                true,
            );
        }

        // 13. linear.matmul_affine (tiled GEMM, tiled GEMV, tiled GEMV-MMA, row-major GEMV, w4a16 MMA, dequant->cuBLAS)
        let affine_base = |m: u32, tiled: bool, use_dense: bool| {
            let mut c = CallSnapshot {
                symbol: "linear.matmul_affine".into(),
                bucket_rows: m,
                ..Default::default()
            };
            set_slot(&mut c, "act", Dtype::Bf16, m, 256);
            set_slot(&mut c, "w", Dtype::U8, 128, 128);
            set_slot(&mut c, "y", Dtype::Bf16, m, 128);
            c.attrs.insert("tiled".into(), BoundAttr::Bool(tiled));
            c.attrs.insert("bits".into(), BoundAttr::U32(4));
            c.attrs.insert("group".into(), BoundAttr::U32(64));
            c.attrs
                .insert("offset_kind".into(), BoundAttr::Str("post".into()));
            c.attrs.insert("factor_f16".into(), BoundAttr::Bool(false));
            c.attrs.insert("has_biases".into(), BoundAttr::Bool(true));
            c.attrs
                .insert("use_dense".into(), BoundAttr::Bool(use_dense));
            c.attrs.insert("logits".into(), BoundAttr::Bool(false));
            c
        };
        assert_plan_abi(
            "linear.matmul_affine",
            &affine_base(32, true, false),
            &dev,
            &[Some(
                "::pie::linear::matmul_affine_tiled<::pie::bf16, ::pie::i32(4), ::pie::i32(64), ::pie::i32(32), ::pie::i32(128), ::pie::i32(256), ::pie::i32(4)>",
            )],
        );
        assert_plan_abi(
            "linear.matmul_affine",
            &affine_base(1, true, false),
            &dev,
            &[Some(
                "::pie::linear::gemv_affine_tiled<::pie::bf16, ::pie::i32(4), ::pie::i32(64), ::pie::i32(1), ::pie::i32(1), ::pie::i32(32)>",
            )],
        );
        assert_plan_abi(
            "linear.matmul_affine",
            &affine_base(4, true, false),
            &dev,
            &[Some(
                "::pie::linear::gemv_affine_tiled_mma<::pie::bf16, ::pie::i32(4), ::pie::i32(64), ::pie::i32(8), ::pie::i32(1), ::pie::i32(32)>",
            )],
        );
        assert_plan_abi(
            "linear.matmul_affine",
            &affine_base(4, false, false),
            &dev,
            &[Some(
                "::pie::linear::matmul_affine<::pie::bf16, ::pie::bf16, ::pie::i32(4), ::pie::linear::kOffPost, ::pie::i32(64), ::pie::i32(4)>",
            )],
        );
        let mut aff_mma = affine_base(4, false, false);
        aff_mma
            .tuning
            .insert("affine_mma".into(), BoundAttr::Bool(true));
        assert_plan_abi(
            "linear.matmul_affine",
            &aff_mma,
            &dev,
            &[Some("::pie::linear::affine_w4a16_mma<1, 4, 1, 8, 2, 3>")],
        );
        assert_plan_abi(
            "linear.matmul_affine",
            &affine_base(32, false, true),
            &dev,
            &[
                Some(
                    "::pie::linear::dequant_affine<::pie::bf16, ::pie::i32(4), ::pie::linear::kOffPost, ::pie::i32(64)>",
                ),
                None,
            ],
        );

        // 14. linear.matmul_nvfp4 (narrow SM89, narrow SM100 cvt, wide 2-pass dequant->cuBLAS)
        let mut nv_narrow = CallSnapshot {
            symbol: "linear.matmul_nvfp4".into(),
            bucket_rows: 4,
            ..Default::default()
        };
        set_slot(&mut nv_narrow, "act", Dtype::Bf16, 4, 256);
        set_slot(&mut nv_narrow, "w", Dtype::Nvfp4, 128, 128);
        set_slot(&mut nv_narrow, "y", Dtype::Bf16, 4, 128);
        nv_narrow
            .attrs
            .insert("logits".into(), BoundAttr::Bool(false));
        assert_plan_abi(
            "linear.matmul_nvfp4",
            &nv_narrow,
            &dev,
            &[Some(
                "::pie::linear::moe_matmul_select_nvfp4<::pie::bf16, ::pie::i32(4)>",
            )],
        );
        let mut nv_cvt = nv_narrow.clone();
        nv_cvt
            .tuning
            .insert("mxfp4_cvt".into(), BoundAttr::Bool(true));
        let p_nv_cvt = assert_plan_abi(
            "linear.matmul_nvfp4",
            &nv_cvt,
            &dev_sm100,
            &[Some(
                "::pie::linear::moe_matmul_select_nvfp4_cvt<::pie::bf16, 4>",
            )],
        );
        assert!(matches!(&p_nv_cvt.passes[0], PassOp::Launch(lp) if lp.arch_accelerated));
        let mut nv_wide = nv_narrow.clone();
        nv_wide.bucket_rows = 32;
        set_slot(&mut nv_wide, "act", Dtype::Bf16, 32, 256);
        set_slot(&mut nv_wide, "y", Dtype::Bf16, 32, 128);
        assert_plan_abi(
            "linear.matmul_nvfp4",
            &nv_wide,
            &dev,
            &[Some("::pie::linear::dequant_nvfp4<::pie::bf16>"), None],
        );

        // 15. linear.matmul_fp8_w8a16 (MMA, tiled GEMM+fold, widen+cuBLAS, SM90 WGMMA)
        let w8_base = |m: u32, n: u32, k: u32| {
            let mut c = CallSnapshot {
                symbol: "linear.matmul_fp8_w8a16".into(),
                bucket_rows: m,
                ..Default::default()
            };
            set_slot(&mut c, "act", Dtype::Bf16, m, k);
            set_slot(&mut c, "w", Dtype::E4m3, n, k);
            set_slot(&mut c, "scales", Dtype::U8, n, k / 128);
            set_slot(&mut c, "y", Dtype::Bf16, m, n);
            c.attrs.insert("gran".into(), BoundAttr::U32(128));
            c.attrs.insert("aligned16".into(), BoundAttr::Bool(true));
            c
        };
        assert_plan_abi(
            "linear.matmul_fp8_w8a16",
            &w8_base(8, 256, 512),
            &dev,
            &[Some("::pie::linear::fp8_w8a16_mma<1, 2, 1, 8, 4, 128>")],
        );
        assert_plan_abi(
            "linear.matmul_fp8_w8a16",
            &w8_base(48, 256, 512),
            &dev,
            &[
                Some("::pie::linear::fp8_w8a16_gemm<64, 4, 128>"),
                Some("::pie::linear::fp8_w8a16_fold"),
            ],
        );
        assert_plan_abi(
            "linear.matmul_fp8_w8a16",
            &w8_base(128, 256, 512),
            &dev,
            &[Some("::pie::linear::fp8_atoms_to_bf16<128>"), None],
        );
        let p_wgmma = assert_plan_abi(
            "linear.matmul_fp8_w8a16",
            &w8_base(32, 256, 512),
            &dev_sm90,
            &[
                Some("::pie::linear::fp8_w8a16_wgmma<128, 3, 64>"),
                Some("::pie::linear::fp8_w8a16_fold"),
            ],
        );
        assert!(matches!(&p_wgmma.passes[0], PassOp::Launch(lp) if lp.arch_accelerated));

        // 16. fused.lora_shrink_expand (unsegmented and segmented)
        let mut lc_unseg = CallSnapshot {
            symbol: "fused.lora_shrink_expand".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        set_slot(&mut lc_unseg, "x", Dtype::Bf16, 8, 256);
        set_slot(&mut lc_unseg, "bank_a", Dtype::Bf16, 16, 256);
        set_slot(&mut lc_unseg, "bank_b", Dtype::Bf16, 128, 16);
        set_slot(&mut lc_unseg, "routes", Dtype::I32, 8, 1);
        set_slot(&mut lc_unseg, "y", Dtype::Bf16, 8, 128);
        set_slot(&mut lc_unseg, "y_out", Dtype::Bf16, 8, 128);
        lc_unseg.attrs.insert("scaling".into(), BoundAttr::F32(1.0));
        lc_unseg.attrs.insert("seg_count".into(), BoundAttr::U32(0));
        lc_unseg.attrs.insert("seg_cap".into(), BoundAttr::U32(0));
        lc_unseg
            .attrs
            .insert("seg_max_rows".into(), BoundAttr::U32(0));
        assert_plan_abi(
            "fused.lora_shrink_expand",
            &lc_unseg,
            &dev,
            &[
                Some("::pie::linear::lora_project<::pie::bf16>"),
                Some("::pie::linear::lora_combine<::pie::bf16>"),
            ],
        );
        let mut lc_seg = lc_unseg.clone();
        lc_seg.attrs.insert("seg_count".into(), BoundAttr::U32(2));
        lc_seg.attrs.insert("seg_cap".into(), BoundAttr::U32(4));
        lc_seg
            .attrs
            .insert("seg_max_rows".into(), BoundAttr::U32(4));
        assert_plan_abi(
            "fused.lora_shrink_expand",
            &lc_seg,
            &dev,
            &[
                Some("::pie::linear::lora_project<::pie::bf16>"),
                Some("::pie::linear::lora_combine<::pie::bf16>"),
            ],
        );

        // 17. linear.moe_select_quant (MXFP4, NVFP4, MLXU4, SM100 cvt, BF16 MMA, SM90 BF16 WGMMA)
        let mut mq_mx = CallSnapshot {
            symbol: "linear.moe_select_quant".into(),
            bucket_rows: 4,
            ..Default::default()
        };
        set_slot(&mut mq_mx, "x", Dtype::Bf16, 4, 256);
        set_slot(&mut mq_mx, "bank", Dtype::U8, 8, 128 * 128);
        set_slot(&mut mq_mx, "routes", Dtype::I32, 4, 2);
        set_slot(&mut mq_mx, "y", Dtype::Bf16, 8, 128);
        mq_mx
            .attrs
            .insert("kind".into(), BoundAttr::Str("mxfp4".into()));
        mq_mx.attrs.insert("bits".into(), BoundAttr::U32(0));
        mq_mx.attrs.insert("group".into(), BoundAttr::U32(0));
        mq_mx.attrs.insert("tabled".into(), BoundAttr::Bool(false));
        assert_plan_abi(
            "linear.moe_select_quant",
            &mq_mx,
            &dev,
            &[Some(
                "::pie::linear::moe_matmul_select_mxfp4<::pie::bf16, ::pie::i32(4)>",
            )],
        );
        let mut mq_mx_cvt = mq_mx.clone();
        mq_mx_cvt
            .tuning
            .insert("mxfp4_cvt".into(), BoundAttr::Bool(true));
        let p_mx_cvt = assert_plan_abi(
            "linear.moe_select_quant",
            &mq_mx_cvt,
            &dev_sm100,
            &[Some(
                "::pie::linear::moe_matmul_select_mxfp4_cvt<::pie::bf16, 4>",
            )],
        );
        assert!(matches!(&p_mx_cvt.passes[0], PassOp::Launch(lp) if lp.arch_accelerated));

        let mut mq_nv = mq_mx.clone();
        set_slot(&mut mq_nv, "bank", Dtype::Nvfp4, 8, 128 * 128);
        mq_nv
            .attrs
            .insert("kind".into(), BoundAttr::Str("nvfp4".into()));
        assert_plan_abi(
            "linear.moe_select_quant",
            &mq_nv,
            &dev,
            &[Some(
                "::pie::linear::moe_matmul_select_nvfp4<::pie::bf16, ::pie::i32(4)>",
            )],
        );

        let mut mq_mlxu4 = mq_mx.clone();
        mq_mlxu4
            .attrs
            .insert("kind".into(), BoundAttr::Str("mlxu4".into()));
        mq_mlxu4.attrs.insert("bits".into(), BoundAttr::U32(4));
        mq_mlxu4.attrs.insert("group".into(), BoundAttr::U32(64));
        assert_plan_abi(
            "linear.moe_select_quant",
            &mq_mlxu4,
            &dev,
            &[Some(
                "::pie::linear::moe_matmul_select_mlxu4<::pie::bf16, ::pie::i32(4), ::pie::i32(64), ::pie::i32(4)>",
            )],
        );

        let mut mq_bf16_mma = mq_mx.clone();
        set_slot(&mut mq_bf16_mma, "bank", Dtype::Bf16, 8, 128 * 256);
        mq_bf16_mma
            .attrs
            .insert("kind".into(), BoundAttr::Str("bf16_mma".into()));
        assert_plan_abi(
            "linear.moe_select_quant",
            &mq_bf16_mma,
            &dev,
            &[
                Some("::pie::linear::moe_route_order_scan"),
                Some("::pie::linear::moe_select_bf16_mma<1>"),
            ],
        );

        let mut mq_bf16_wg = mq_bf16_mma.clone();
        mq_bf16_wg
            .attrs
            .insert("kind".into(), BoundAttr::Str("bf16_wgmma".into()));
        let p_wg = assert_plan_abi(
            "linear.moe_select_quant",
            &mq_bf16_wg,
            &dev_sm90,
            &[
                Some("::pie::linear::moe_route_order_scan"),
                Some("::pie::linear::moe_select_bf16_wgmma<16, 2>"),
            ],
        );
        assert!(matches!(&p_wg.passes[1], PassOp::Launch(lp) if lp.arch_accelerated));

        // 18. fused.moe_select_glu (2-pass) and fused.moe_experts (4-pass, shared route scan)
        let dev_sm120 = DevSnapshot {
            target: "cuda".into(),
            sm_major: 12,
            sm_minor: 0,
            sm_count: 82,
            max_smem: 101376,
            max_smem_optin: 101376,
            ipc_p2p: true,
            max_storage_buffers: 16,
            warp_block_scale: true,
            max_cluster: 8,
            ..DevSnapshot::default()
        };
        let mut msg = CallSnapshot {
            symbol: "fused.moe_select_glu".into(),
            bucket_rows: 900,
            ..Default::default()
        };
        set_slot(&mut msg, "x", Dtype::Bf16, 900, 2880);
        set_slot(&mut msg, "bank", Dtype::Mxfp4, 32, 5760 * 1440);
        set_slot(&mut msg, "routes", Dtype::I32, 900, 4);
        set_slot(&mut msg, "bias", Dtype::Bf16, 32, 5760);
        set_slot(&mut msg, "y", Dtype::Bf16, 3600, 2880);
        msg.attrs.insert("quantized".into(), BoundAttr::Bool(false));
        msg.attrs.insert("quant".into(), BoundAttr::None);
        msg.attrs
            .insert("act".into(), BoundAttr::Str("swiglu_alpha".into()));
        msg.attrs.insert("act_param".into(), BoundAttr::F32(1.702));
        msg.attrs.insert("limit".into(), BoundAttr::F32(7.0));
        msg.attrs
            .insert("intermediate".into(), BoundAttr::U32(2880));
        msg.tuning
            .insert("mxfp4_mma_from".into(), BoundAttr::U32(49));
        msg.tuning
            .insert("mxfp4_mma_until".into(), BoundAttr::U32(65536));
        msg.tuning
            .insert("mxfp4_staged_from".into(), BoundAttr::U32(16));
        assert_plan_abi(
            "fused.moe_select_glu",
            &msg,
            &dev_sm120,
            &[
                Some("::pie::linear::moe_route_order_scan"),
                Some("::pie::linear::moe_select_mxfp4_mma_staged<8, 3, 3, false, 8>"),
            ],
        );

        let mut me = CallSnapshot {
            symbol: "fused.moe_experts".into(),
            bucket_rows: 900,
            ..Default::default()
        };
        set_slot(&mut me, "x", Dtype::Bf16, 900, 2880);
        set_slot(&mut me, "routes", Dtype::I32, 900, 4);
        set_slot(&mut me, "weights", Dtype::F32, 900, 4);
        set_slot(&mut me, "bank", Dtype::Mxfp4, 32, 5760 * 1440);
        set_slot(&mut me, "down", Dtype::Mxfp4, 32, 2880 * 1440);
        set_slot(&mut me, "bias", Dtype::Bf16, 32, 5760);
        set_slot(&mut me, "y", Dtype::Bf16, 900, 2880);
        me.attrs
            .insert("bank_quantized".into(), BoundAttr::Bool(false));
        me.attrs.insert("bank_quant".into(), BoundAttr::None);
        me.attrs
            .insert("down_quantized".into(), BoundAttr::Bool(true));
        me.attrs.insert("down_quant".into(), BoundAttr::None);
        me.attrs
            .insert("bank_streamed".into(), BoundAttr::Bool(true));
        me.attrs
            .insert("down_streamed".into(), BoundAttr::Bool(true));
        me.attrs
            .insert("act".into(), BoundAttr::Str("swiglu_alpha".into()));
        me.attrs.insert("act_param".into(), BoundAttr::F32(1.702));
        me.attrs.insert("limit".into(), BoundAttr::F32(7.0));
        me.attrs.insert("intermediate".into(), BoundAttr::U32(2880));
        me.attrs
            .insert("weights_first".into(), BoundAttr::Bool(false));
        me.attrs
            .insert("gated_shared".into(), BoundAttr::Bool(false));
        me.tuning
            .insert("mxfp4_mma_from".into(), BoundAttr::U32(49));
        me.tuning
            .insert("mxfp4_mma_until".into(), BoundAttr::U32(65536));
        me.tuning
            .insert("mxfp4_staged_from".into(), BoundAttr::U32(16));
        assert_plan_abi(
            "fused.moe_experts",
            &me,
            &dev_sm120,
            &[
                Some("::pie::linear::moe_route_order_scan"),
                Some("::pie::linear::moe_select_mxfp4_mma_staged<8, 3, 3, false, 8>"),
                Some("::pie::linear::moe_select_mxfp4_mma_staged<8, 3, 0, false, 8>"),
                Some("::pie::linear::moe_weighted_sum_vec8<::pie::bf16>"),
            ],
        );

        // Decode below `mxfp4_mma_from` declines cleanly so laminar fallback takes per-route select.
        let mut me_dec = me.clone();
        me_dec.bucket_rows = 1;
        set_slot(&mut me_dec, "x", Dtype::Bf16, 1, 2880);
        set_slot(&mut me_dec, "routes", Dtype::I32, 1, 4);
        set_slot(&mut me_dec, "weights", Dtype::F32, 1, 4);
        set_slot(&mut me_dec, "y", Dtype::Bf16, 1, 2880);
        assert!(
            eval_configure_variants(get_cfg("fused.moe_experts"), &me_dec, &dev_sm120)
                .unwrap()
                .is_none(),
            "fused.moe_experts must decline when route_count < mxfp4_mma_from"
        );
    }

    #[cfg(all(feature = "star", not(target_arch = "wasm32")))]
    #[test]
    fn cuda_step4_attn_and_elemwise_covers_match_cuda_abi() {
        use poem::star::pattern::{CallSnapshot, DevSnapshot, eval_configure_variants};
        use poem_ir::{BoundAttr, Dtype, KernelImpl, PassOp};

        let specs = builtin_specs("cuda");
        let dev = DevSnapshot {
            target: "cuda".into(),
            sm_major: 8,
            sm_minor: 9,
            sm_count: 142,
            max_smem: 49152,
            max_smem_optin: 101376,
            ipc_p2p: true,
            max_storage_buffers: 16,
            ..DevSnapshot::default()
        };
        let dev_sm90 = DevSnapshot {
            sm_major: 9,
            sm_minor: 0,
            sm_count: 132,
            max_smem_optin: 232448,
            max_cluster: 16,
            ..dev.clone()
        };
        let get_cfg = |sym: &str| {
            let s = specs.iter().find(|s| s.symbol == sym).expect(sym);
            let KernelImpl::PoemConfigure(cfg) = &s.impl_ else {
                panic!("{sym} must be PoemConfigure");
            };
            cfg
        };
        let set_slot = |c: &mut CallSnapshot, name: &str, dt: Dtype, rows: u32, cols: u32| {
            c.dtypes.insert(name.into(), dt);
            c.rows.insert(name.into(), rows);
            c.cols.insert(name.into(), cols);
            c.strides.insert(name.into(), cols);
        };
        let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("repo root");
        let assert_plan_abi =
            |sym: &str, call: &CallSnapshot, d: &DevSnapshot, expected_entries: &[Option<&str>]| {
                let plan = eval_configure_variants(get_cfg(sym), call, d)
                    .unwrap_or_else(|e| panic!("{sym} configure error: {e}"))
                    .unwrap_or_else(|| panic!("{sym} declined unexpectedly"));
                assert_eq!(
                    plan.passes.len(),
                    expected_entries.len(),
                    "{sym} pass count mismatch"
                );
                for (i, (pass, exp)) in plan.passes.iter().zip(expected_entries).enumerate() {
                    let PassOp::Launch(lp) = pass else {
                        panic!("{sym} pass {i} must be Launch");
                    };
                    if let Some(exp_entry) = exp {
                        assert_eq!(lp.entry, *exp_entry, "{sym} pass {i} entry mismatch");
                    }
                    let src_path = repo_root.join("kernels").join(&lp.source);
                    let src = std::fs::read_to_string(&src_path)
                        .unwrap_or_else(|e| panic!("cannot read {}: {e}", src_path.display()));
                    let bare = lp
                        .entry
                        .split('<')
                        .next()
                        .unwrap()
                        .rsplit("::")
                        .next()
                        .unwrap();
                    let needle = format!(" {bare}(");
                    let start = src
                        .find(&needle)
                        .unwrap_or_else(|| panic!("{bare} not found in {}", src_path.display()));
                    let after = &src[start + needle.len()..];
                    let end = after.find(')').expect("closing paren for kernel params");
                    let param_list = &after[..end];
                    let expected_params = if param_list.trim().is_empty() {
                        0
                    } else {
                        param_list.split(',').count()
                    };
                    assert_eq!(
                        lp.args.len(),
                        expected_params,
                        "{sym} pass {i} ({}) arg count {} != CUDA param count {}",
                        lp.entry,
                        lp.args.len(),
                        expected_params
                    );
                }
                plan
            };

        // 1. attn.kv_append DS FP8/MX8/NV4 formats
        for (fmt, bytes) in [(1u32, 584u32), (2, 528), (3, 288)] {
            let mut c = CallSnapshot {
                symbol: "attn.kv_append".into(),
                bucket_rows: 16,
                ..Default::default()
            };
            set_slot(&mut c, "k", Dtype::Bf16, 16, 512);
            set_slot(&mut c, "write_page", Dtype::U32, 16, 1);
            set_slot(&mut c, "write_offset", Dtype::U32, 16, 1);
            c.attrs.insert("k_rows".into(), BoundAttr::U32(16));
            c.attrs.insert("num_requests".into(), BoundAttr::U32(2));
            c.attrs
                .insert("kv_keys_dtype".into(), BoundAttr::Str("u8".into()));
            c.attrs
                .insert("kv_layout_hnd".into(), BoundAttr::Bool(false));
            c.attrs
                .insert("kv_seq_stride".into(), BoundAttr::U32(bytes));
            c.attrs.insert("kv_page_size".into(), BoundAttr::U32(16));
            c.attrs
                .insert("kv_page_stride_k_elems".into(), BoundAttr::U32(16 * bytes));
            let expected = format!("::pie::attn::compressed::rows_append<{fmt}>");
            assert_plan_abi("attn.kv_append", &c, &dev, &[Some(expected.as_str())]);
        }

        // 2. attn.pool_kv_append DS rows + FP4 index keys
        let mut pkv_ds = CallSnapshot {
            symbol: "attn.pool_kv_append".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut pkv_ds, "entries", Dtype::Bf16, 16, 512);
        set_slot(&mut pkv_ds, "boundary_pos", Dtype::I32, 16, 1);
        set_slot(&mut pkv_ds, "boundary_req", Dtype::I32, 16, 1);
        pkv_ds.attrs.insert("rows".into(), BoundAttr::U32(16));
        pkv_ds
            .attrs
            .insert("kv_keys_dtype".into(), BoundAttr::Str("u8".into()));
        pkv_ds
            .attrs
            .insert("kv_layout_hnd".into(), BoundAttr::Bool(false));
        pkv_ds
            .attrs
            .insert("kv_seq_stride".into(), BoundAttr::U32(146)); // 584 / 4
        pkv_ds
            .attrs
            .insert("kv_page_size".into(), BoundAttr::U32(16));
        pkv_ds
            .attrs
            .insert("kv_page_stride_k_elems".into(), BoundAttr::U32(16 * 146));
        assert_plan_abi(
            "attn.pool_kv_append",
            &pkv_ds,
            &dev,
            &[Some("::pie::attn::compressed::rows_store_entries<1>")],
        );

        let mut pkv_fp4 = pkv_ds.clone();
        set_slot(&mut pkv_fp4, "entries", Dtype::Bf16, 16, 128);
        pkv_fp4
            .attrs
            .insert("kv_seq_stride".into(), BoundAttr::U32(17)); // 68 / 4
        pkv_fp4
            .attrs
            .insert("kv_page_stride_k_elems".into(), BoundAttr::U32(16 * 17));
        assert_plan_abi(
            "attn.pool_kv_append",
            &pkv_fp4,
            &dev,
            &[Some("::pie::attn::index::index_store_fp4")],
        );

        // 3. attn.pool_state_write & attn.pool_gather (paged + vec)
        let mut psw = CallSnapshot {
            symbol: "attn.pool_state_write".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut psw, "kv", Dtype::Bf16, 16, 512);
        set_slot(&mut psw, "score", Dtype::Bf16, 16, 512);
        set_slot(&mut psw, "write_page", Dtype::U32, 16, 1);
        set_slot(&mut psw, "write_offset", Dtype::U32, 16, 1);
        psw.attrs.insert("head_dim".into(), BoundAttr::U32(512));
        psw.attrs.insert("ratio".into(), BoundAttr::U32(4));
        psw.attrs.insert("rows".into(), BoundAttr::U32(16));
        psw.attrs.insert("state_pitch".into(), BoundAttr::U32(512));
        psw.attrs.insert("kv_page_size".into(), BoundAttr::U32(16));
        psw.attrs
            .insert("kv_slab_stride".into(), BoundAttr::I32(16 * 512));
        assert_plan_abi(
            "attn.pool_state_write",
            &psw,
            &dev,
            &[Some(
                "::pie::attn::compressed::pool_state_write<::pie::bf16>",
            )],
        );

        let mut pg = CallSnapshot {
            symbol: "attn.pool_gather".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut pg, "boundary_pos", Dtype::I32, 16, 1);
        set_slot(&mut pg, "boundary_req", Dtype::I32, 16, 1);
        set_slot(&mut pg, "entries", Dtype::Bf16, 16, 512);
        pg.attrs.insert("head_dim".into(), BoundAttr::U32(512));
        pg.attrs.insert("ratio".into(), BoundAttr::U32(4));
        pg.attrs.insert("rows".into(), BoundAttr::U32(16));
        pg.attrs.insert("state_pitch".into(), BoundAttr::U32(512));
        pg.attrs.insert("ape_width".into(), BoundAttr::U32(0));
        pg.attrs.insert("kv_page_size".into(), BoundAttr::U32(16));
        pg.attrs
            .insert("kv_slab_stride".into(), BoundAttr::I32(16 * 512));
        assert_plan_abi(
            "attn.pool_gather",
            &pg,
            &dev,
            &[Some(
                "::pie::attn::compressed::pool_gather_paged<::pie::bf16>",
            )],
        );
        let mut pg_vec = pg.clone();
        pg_vec
            .tuning
            .insert("rows_vec".into(), BoundAttr::Bool(true));
        assert_plan_abi(
            "attn.pool_gather",
            &pg_vec,
            &dev,
            &[Some(
                "::pie::attn::compressed::pool_gather_vec<::pie::bf16>",
            )],
        );

        // 4. attn.index_topk (block_max, pooled scalar, pooled MMA)
        let mut it_bm = CallSnapshot {
            symbol: "attn.index_topk".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut it_bm, "q", Dtype::Bf16, 16, 4 * 128);
        set_slot(&mut it_bm, "selection", Dtype::I32, 16, 4 * 32);
        it_bm
            .attrs
            .insert("score_kind".into(), BoundAttr::Str("block_max".into()));
        it_bm.attrs.insert("heads".into(), BoundAttr::U32(4));
        it_bm.attrs.insert("head_dim".into(), BoundAttr::U32(128));
        it_bm.attrs.insert("top_k".into(), BoundAttr::U32(32));
        it_bm.attrs.insert("ratio".into(), BoundAttr::U32(16));
        it_bm.attrs.insert("rows".into(), BoundAttr::U32(16));
        it_bm.attrs.insert("num_requests".into(), BoundAttr::U32(2));
        it_bm
            .attrs
            .insert("kv_keys_dtype".into(), BoundAttr::Str("bf16".into()));
        it_bm
            .attrs
            .insert("kv_layout_hnd".into(), BoundAttr::Bool(false));
        it_bm
            .attrs
            .insert("kv_seq_stride".into(), BoundAttr::U32(128));
        it_bm
            .attrs
            .insert("kv_page_size".into(), BoundAttr::U32(16));
        it_bm
            .attrs
            .insert("kv_page_stride_k_elems".into(), BoundAttr::U32(16 * 128));
        it_bm
            .attrs
            .insert("kv_max_pages_per_request".into(), BoundAttr::U32(64));
        assert_plan_abi(
            "attn.index_topk",
            &it_bm,
            &dev,
            &[Some(
                "::pie::attn::index::index_topk_block_max<::pie::bf16>",
            )],
        );

        let mut it_pool = it_bm.clone();
        set_slot(&mut it_pool, "q", Dtype::Bf16, 16, 64 * 128);
        set_slot(&mut it_pool, "weights", Dtype::Bf16, 16, 64);
        set_slot(&mut it_pool, "selection", Dtype::I32, 16, 64);
        it_pool
            .attrs
            .insert("score_kind".into(), BoundAttr::Str("pooled".into()));
        it_pool.attrs.insert("heads".into(), BoundAttr::U32(64));
        it_pool.attrs.insert("top_k".into(), BoundAttr::U32(64));
        it_pool.attrs.insert("ratio".into(), BoundAttr::U32(4));
        assert_plan_abi(
            "attn.index_topk",
            &it_pool,
            &dev,
            &[Some(
                "::pie::attn::index::index_topk_paged<::pie::bf16, false>",
            )],
        );
        let mut it_mma = it_pool.clone();
        it_mma
            .tuning
            .insert("index_mma".into(), BoundAttr::Bool(true));
        it_mma
            .tuning
            .insert("index_radix".into(), BoundAttr::Bool(true));
        assert_plan_abi(
            "attn.index_topk",
            &it_mma,
            &dev,
            &[Some(
                "::pie::attn::index::index_topk_paged_mma<::pie::bf16, 4, true, false>",
            )],
        );

        // 5. fused.index_rope & fused.index_layernorm_rope (default + rows_vec)
        let mut ir = CallSnapshot {
            symbol: "fused.index_rope".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut ir, "q", Dtype::Bf16, 16, 64 * 128);
        set_slot(&mut ir, "positions", Dtype::I32, 16, 1);
        set_slot(&mut ir, "q_out", Dtype::Bf16, 16, 64 * 128);
        ir.attrs.insert("0".into(), BoundAttr::U32(64));
        ir.attrs.insert("1".into(), BoundAttr::U32(128));
        ir.attrs.insert("2".into(), BoundAttr::U32(64));
        ir.attrs.insert("3".into(), BoundAttr::F32(10000.0));
        assert_plan_abi(
            "fused.index_rope",
            &ir,
            &dev,
            &[Some("::pie::attn::index::index_q_rope<::pie::bf16>")],
        );
        ir.tuning.insert("rows_vec".into(), BoundAttr::Bool(true));
        assert_plan_abi(
            "fused.index_rope",
            &ir,
            &dev,
            &[Some("::pie::attn::index::index_q_rope_pairs<::pie::bf16>")],
        );

        let mut ikr = CallSnapshot {
            symbol: "fused.index_layernorm_rope".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut ikr, "k", Dtype::Bf16, 16, 128);
        set_slot(&mut ikr, "positions", Dtype::I32, 16, 1);
        set_slot(&mut ikr, "weight", Dtype::Bf16, 1, 128);
        set_slot(&mut ikr, "bias", Dtype::Bf16, 1, 128);
        set_slot(&mut ikr, "k_out", Dtype::Bf16, 16, 128);
        ikr.attrs.insert("0".into(), BoundAttr::F32(1e-6));
        ikr.attrs.insert("1".into(), BoundAttr::U32(64));
        ikr.attrs.insert("2".into(), BoundAttr::F32(10000.0));
        assert_plan_abi(
            "fused.index_layernorm_rope",
            &ikr,
            &dev,
            &[Some("::pie::attn::index::index_knorm_rope<::pie::bf16>")],
        );
        ikr.tuning.insert("rows_vec".into(), BoundAttr::Bool(true));
        assert_plan_abi(
            "fused.index_layernorm_rope",
            &ikr,
            &dev,
            &[Some(
                "::pie::attn::index::index_knorm_rope_warp<::pie::bf16>",
            )],
        );

        // 6. attn.mla_paged (SM80 MMA + fold, SM90 WGMMA + fold, naive windowed)
        let mut mla = CallSnapshot {
            symbol: "attn.mla_paged".into(),
            bucket_rows: 4,
            ..Default::default()
        };
        set_slot(&mut mla, "q", Dtype::Bf16, 4, 64 * 512);
        set_slot(&mut mla, "q_pe", Dtype::Bf16, 4, 64 * 64);
        set_slot(&mut mla, "selection", Dtype::I32, 4, 256);
        set_slot(&mut mla, "o", Dtype::Bf16, 4, 64 * 512);
        set_slot(&mut mla, "lse", Dtype::F32, 4, 64);
        mla.attrs.insert("heads".into(), BoundAttr::U32(64));
        mla.attrs.insert("kv_lora_rank".into(), BoundAttr::U32(512));
        mla.attrs
            .insert("sm_scale".into(), BoundAttr::F32(0.08838835));
        mla.attrs.insert("causal".into(), BoundAttr::Bool(false));
        mla.attrs.insert("window".into(), BoundAttr::U32(0));
        mla.attrs.insert("o_rows".into(), BoundAttr::U32(4));
        mla.attrs.insert("num_requests".into(), BoundAttr::U32(4));
        mla.attrs
            .insert("kv_keys_dtype".into(), BoundAttr::Str("bf16".into()));
        mla.attrs.insert("kv_page_size".into(), BoundAttr::U32(16));
        mla.attrs
            .insert("kv_page_stride_k_elems".into(), BoundAttr::U32(16 * 512));
        mla.attrs
            .insert("kv_page_stride_v_elems".into(), BoundAttr::U32(16 * 64));
        let p_mla_mma = assert_plan_abi(
            "attn.mla_paged",
            &mla,
            &dev,
            &[
                Some("::pie::attn::mla::mla_naive::mma_detail::mla_mma_paged_kernel<64>"),
                Some("::pie::attn::mla::mla_naive::mma_detail::mla_mma_fold"),
            ],
        );
        assert!(p_mla_mma.scratch_bytes > 0);

        let mut mla_wg = mla.clone();
        mla_wg
            .tuning
            .insert("mla_wgmma".into(), BoundAttr::Bool(true));
        let p_mla_wg = assert_plan_abi(
            "attn.mla_paged",
            &mla_wg,
            &dev_sm90,
            &[
                Some("::pie::attn::mla::wg::mla_wgmma_paged_kernel"),
                Some("::pie::attn::mla::mla_naive::mma_detail::mla_mma_fold"),
            ],
        );
        assert!(matches!(&p_mla_wg.passes[0], PassOp::Launch(lp) if lp.arch_accelerated));

        let mut mla_naive = mla.clone();
        mla_naive.dtypes.remove("selection");
        mla_naive.rows.remove("selection");
        mla_naive.cols.remove("selection");
        mla_naive.attrs.insert("window".into(), BoundAttr::U32(512));
        assert_plan_abi(
            "attn.mla_paged",
            &mla_naive,
            &dev,
            &[Some(
                "::pie::attn::mla::mla_naive::mla_naive_paged_kernel<16>",
            )],
        );

        // 7. fused.qkv_fused_qknorm_rope_vnorm_write (warp + rows + fallback)
        let mut qkv = CallSnapshot {
            symbol: "fused.qkv_fused_qknorm_rope_vnorm_write".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut qkv, "packed", Dtype::Bf16, 16, (8 + 2 * 2) * 128);
        set_slot(&mut qkv, "positions", Dtype::I32, 16, 1);
        set_slot(&mut qkv, "write_page", Dtype::U32, 16, 1);
        set_slot(&mut qkv, "write_offset", Dtype::U32, 16, 1);
        set_slot(&mut qkv, "q_norm", Dtype::Bf16, 1, 128);
        set_slot(&mut qkv, "k_norm", Dtype::Bf16, 1, 128);
        set_slot(&mut qkv, "q", Dtype::Bf16, 16, 8 * 128);
        qkv.attrs
            .insert("form".into(), BoundAttr::Str("weighted_v".into()));
        qkv.attrs.insert("head_dim".into(), BoundAttr::U32(128));
        qkv.attrs.insert("q_width".into(), BoundAttr::U32(8 * 128));
        qkv.attrs.insert("kv_width".into(), BoundAttr::U32(2 * 128));
        qkv.attrs
            .insert("rope_kind".into(), BoundAttr::Str("full".into()));
        qkv.attrs.insert("theta".into(), BoundAttr::F32(10000.0));
        qkv.attrs.insert("eps".into(), BoundAttr::F32(1e-6));
        qkv.attrs.insert("kv_cells".into(), BoundAttr::U32(256));
        qkv.attrs.insert("kv_bf16".into(), BoundAttr::Bool(true));
        qkv.attrs
            .insert("kv_layout_hnd".into(), BoundAttr::Bool(false));
        qkv.attrs
            .insert("kv_has_envelopes".into(), BoundAttr::Bool(false));
        qkv.attrs.insert("kv_page_size".into(), BoundAttr::U32(16));
        qkv.attrs.insert(
            "kv_page_stride_k_elems".into(),
            BoundAttr::U32(16 * 2 * 128),
        );
        qkv.attrs.insert(
            "kv_page_stride_v_elems".into(),
            BoundAttr::U32(16 * 2 * 128),
        );
        assert_plan_abi(
            "fused.qkv_fused_qknorm_rope_vnorm_write",
            &qkv,
            &dev,
            &[Some(
                "::pie::attn::qkv_decode_qk_norm_rope_vnorm_write_kv_warp<::pie::i32(128), false>",
            )],
        );
        let mut qkv_rows = qkv.clone();
        qkv_rows.bucket_rows = 128;
        assert_plan_abi(
            "fused.qkv_fused_qknorm_rope_vnorm_write",
            &qkv_rows,
            &dev,
            &[Some(
                "::pie::attn::qkv_qk_norm_rope_vnorm_write_kv_rows<::pie::i32(128), ::pie::i32(8)>",
            )],
        );
        let mut qkv_fb = qkv.clone();
        set_slot(&mut qkv_fb, "packed", Dtype::Bf16, 16, (8 + 2 * 2) * 512);
        set_slot(&mut qkv_fb, "q", Dtype::Bf16, 16, 8 * 512);
        qkv_fb.attrs.insert("head_dim".into(), BoundAttr::U32(512));
        qkv_fb
            .attrs
            .insert("q_width".into(), BoundAttr::U32(8 * 512));
        qkv_fb
            .attrs
            .insert("kv_width".into(), BoundAttr::U32(2 * 512));
        assert_plan_abi(
            "fused.qkv_fused_qknorm_rope_vnorm_write",
            &qkv_fb,
            &dev,
            &[Some(
                "::pie::attn::qkv_decode_qk_norm_rope_vnorm_write_kv<128, false>",
            )],
        );

        // 8. attn.window_sink (BF16 + DS FP8 on SM90)
        let mut ws = CallSnapshot {
            symbol: "attn.window_sink".into(),
            bucket_rows: 4,
            ..Default::default()
        };
        set_slot(&mut ws, "q", Dtype::Bf16, 4, 64 * 512);
        set_slot(&mut ws, "positions", Dtype::I32, 4, 1);
        set_slot(&mut ws, "request_of_token", Dtype::I32, 4, 1);
        set_slot(&mut ws, "sink", Dtype::F32, 1, 64);
        set_slot(&mut ws, "o", Dtype::Bf16, 4, 64 * 512);
        ws.attrs.insert("window".into(), BoundAttr::U32(512));
        ws.attrs.insert("head_dim".into(), BoundAttr::U32(512));
        ws.attrs
            .insert("sm_scale".into(), BoundAttr::F32(0.04419417));
        ws.attrs.insert("o_rows".into(), BoundAttr::U32(4));
        ws.attrs
            .insert("kv_keys_dtype".into(), BoundAttr::Str("bf16".into()));
        ws.attrs
            .insert("kv_layout_hnd".into(), BoundAttr::Bool(false));
        ws.attrs.insert("kv_seq_stride".into(), BoundAttr::U32(512));
        ws.attrs.insert("kv_page_size".into(), BoundAttr::U32(16));
        ws.attrs
            .insert("kv_page_stride_k_elems".into(), BoundAttr::U32(16 * 512));
        assert_plan_abi(
            "attn.window_sink",
            &ws,
            &dev,
            &[Some(
                "::pie::attn::compressed::decode_flat<512, float, 1, 0, 0>",
            )],
        );
        let mut ws_fp8 = ws.clone();
        ws_fp8
            .attrs
            .insert("kv_keys_dtype".into(), BoundAttr::Str("u8".into()));
        ws_fp8
            .attrs
            .insert("kv_seq_stride".into(), BoundAttr::U32(584));
        ws_fp8
            .attrs
            .insert("kv_page_stride_k_elems".into(), BoundAttr::U32(16 * 584));
        assert_plan_abi(
            "attn.window_sink",
            &ws_fp8,
            &dev_sm90,
            &[Some(
                "::pie::attn::compressed::decode_flat<512, float, 8, 1, 1>",
            )],
        );

        // 9. fused.hc_gates (warp, split, independent), hc_gates_norm, hc_fold (scalar, vec8, rows4), hc_collapse
        let mut hg = CallSnapshot {
            symbol: "fused.hc_gates".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut hg, "mixes", Dtype::F32, 16, 24);
        set_slot(&mut hg, "streams", Dtype::Bf16, 16, 4 * 512);
        set_slot(&mut hg, "scale", Dtype::F32, 1, 3);
        set_slot(&mut hg, "base", Dtype::F32, 1, 24);
        set_slot(&mut hg, "x", Dtype::Bf16, 16, 512);
        set_slot(&mut hg, "post", Dtype::F32, 16, 4);
        set_slot(&mut hg, "comb", Dtype::F32, 16, 16);
        hg.attrs.insert("0".into(), BoundAttr::Bool(false));
        hg.attrs.insert("1".into(), BoundAttr::U32(4));
        hg.attrs.insert("2".into(), BoundAttr::F32(1e-6));
        hg.attrs.insert("3".into(), BoundAttr::F32(2.0));
        hg.attrs.insert("4".into(), BoundAttr::U32(20));
        assert_plan_abi(
            "fused.hc_gates",
            &hg,
            &dev,
            &[Some("::pie::elemwise::hc_gates_warp<::pie::bf16, 256>")],
        );
        let mut hg_split = hg.clone();
        hg_split
            .tuning
            .insert("hc_tile".into(), BoundAttr::Bool(true));
        assert_plan_abi(
            "fused.hc_gates",
            &hg_split,
            &dev,
            &[Some("::pie::elemwise::hc_gates_split<::pie::bf16, 256>")],
        );
        let mut hg_ind = hg.clone();
        set_slot(&mut hg_ind, "mixes", Dtype::F32, 16, 8);
        hg_ind.attrs.insert("0".into(), BoundAttr::Bool(true));
        assert_plan_abi(
            "fused.hc_gates",
            &hg_ind,
            &dev,
            &[Some("::pie::elemwise::hc_gates<::pie::bf16, 256>")],
        );

        let mut hgn = CallSnapshot {
            symbol: "fused.hc_gates_norm".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut hgn, "mixes", Dtype::F32, 16, 24);
        set_slot(&mut hgn, "streams", Dtype::Bf16, 16, 4 * 1024);
        set_slot(&mut hgn, "scale", Dtype::F32, 1, 3);
        set_slot(&mut hgn, "base", Dtype::F32, 1, 24);
        set_slot(&mut hgn, "weight", Dtype::Bf16, 1, 1024);
        set_slot(&mut hgn, "post", Dtype::F32, 16, 4);
        set_slot(&mut hgn, "comb", Dtype::F32, 16, 16);
        set_slot(&mut hgn, "y", Dtype::Bf16, 16, 1024);
        hgn.attrs.insert("0".into(), BoundAttr::U32(4));
        hgn.attrs.insert("1".into(), BoundAttr::F32(1e-6));
        hgn.attrs.insert("2".into(), BoundAttr::F32(2.0));
        hgn.attrs.insert("3".into(), BoundAttr::U32(20));
        hgn.attrs.insert("4".into(), BoundAttr::F32(1e-5));
        assert_plan_abi(
            "fused.hc_gates_norm",
            &hgn,
            &dev,
            &[Some(
                "::pie::elemwise::hc_gates_norm<::pie::bf16, 4, false, 1024, false>",
            )],
        );

        let mut hf = CallSnapshot {
            symbol: "fused.hc_fold".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut hf, "x", Dtype::Bf16, 16, 512);
        set_slot(&mut hf, "streams", Dtype::Bf16, 16, 4 * 512);
        set_slot(&mut hf, "post_mix", Dtype::F32, 16, 4);
        set_slot(&mut hf, "comb_mix", Dtype::F32, 16, 16);
        set_slot(&mut hf, "y", Dtype::Bf16, 16, 4 * 512);
        assert_plan_abi(
            "fused.hc_fold",
            &hf,
            &dev,
            &[Some("::pie::elemwise::hc_fold<::pie::bf16>")],
        );
        let mut hf_v8 = hf.clone();
        hf_v8.tuning.insert("hc_tile".into(), BoundAttr::Bool(true));
        assert_plan_abi(
            "fused.hc_fold",
            &hf_v8,
            &dev,
            &[Some("::pie::elemwise::hc_fold_vec8<::pie::bf16>")],
        );
        let mut hf_r4 = hf.clone();
        hf_r4.bucket_rows = 256;
        hf_r4.tuning.insert("hc_mma".into(), BoundAttr::Bool(true));
        assert_plan_abi(
            "fused.hc_fold",
            &hf_r4,
            &dev,
            &[Some("::pie::elemwise::hc_fold_rows4<::pie::bf16>")],
        );

        let mut hcol = CallSnapshot {
            symbol: "fused.hc_collapse".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut hcol, "mixes", Dtype::F32, 16, 4);
        set_slot(&mut hcol, "streams", Dtype::Bf16, 16, 4 * 512);
        set_slot(&mut hcol, "scale", Dtype::F32, 1, 1);
        set_slot(&mut hcol, "base", Dtype::F32, 1, 4);
        set_slot(&mut hcol, "y", Dtype::Bf16, 16, 512);
        hcol.attrs.insert("0".into(), BoundAttr::U32(4));
        hcol.attrs.insert("1".into(), BoundAttr::F32(1e-6));
        assert_plan_abi(
            "fused.hc_collapse",
            &hcol,
            &dev,
            &[Some(
                "::pie::elemwise::hc_head_postprocess<::pie::bf16, 256>",
            )],
        );

        // 10. fused.hc_prenorm_project (tile+fold, MMA+fold) & fused.hc_pre
        let mut hpp = CallSnapshot {
            symbol: "fused.hc_prenorm_project".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        set_slot(&mut hpp, "streams", Dtype::Bf16, 8, 4 * 1024);
        set_slot(&mut hpp, "weight", Dtype::F32, 24, 4 * 1024);
        set_slot(&mut hpp, "mixes", Dtype::F32, 8, 24);
        hpp.attrs.insert("0".into(), BoundAttr::F32(1e-6));
        hpp.attrs.insert("1".into(), BoundAttr::U32(4));
        assert_plan_abi(
            "fused.hc_prenorm_project",
            &hpp,
            &dev,
            &[
                Some("::pie::elemwise::hc_prenorm_project_tile<32, 8, 64, 2>"),
                Some("::pie::elemwise::hc_prenorm_project_fold"),
            ],
        );
        let mut hpp_mma = hpp.clone();
        hpp_mma.bucket_rows = 256;
        hpp_mma
            .tuning
            .insert("hc_mma".into(), BoundAttr::Bool(true));
        assert_plan_abi(
            "fused.hc_prenorm_project",
            &hpp_mma,
            &dev,
            &[
                Some("::pie::elemwise::hc_fn_split"),
                Some("::pie::elemwise::hc_prenorm_project_mma_t<2, 8>"),
                Some("::pie::elemwise::hc_prenorm_project_fold_rows"),
            ],
        );

        let mut hpre = CallSnapshot {
            symbol: "fused.hc_pre".into(),
            bucket_rows: 8,
            ..Default::default()
        };
        set_slot(&mut hpre, "streams", Dtype::Bf16, 8, 4 * 1024);
        set_slot(&mut hpre, "plane", Dtype::F32, 24, 4 * 1024);
        set_slot(&mut hpre, "scale", Dtype::F32, 1, 3);
        set_slot(&mut hpre, "base", Dtype::F32, 1, 24);
        set_slot(&mut hpre, "weight", Dtype::Bf16, 1, 1024);
        set_slot(&mut hpre, "post", Dtype::F32, 8, 4);
        set_slot(&mut hpre, "comb", Dtype::F32, 8, 16);
        set_slot(&mut hpre, "y", Dtype::Bf16, 8, 1024);
        hpre.attrs.insert("0".into(), BoundAttr::F32(1e-6));
        hpre.attrs.insert("1".into(), BoundAttr::U32(4));
        hpre.attrs.insert("2".into(), BoundAttr::F32(1e-6));
        hpre.attrs.insert("3".into(), BoundAttr::F32(2.0));
        hpre.attrs.insert("4".into(), BoundAttr::U32(20));
        hpre.attrs.insert("5".into(), BoundAttr::F32(1e-5));
        assert_plan_abi(
            "fused.hc_pre",
            &hpre,
            &dev,
            &[
                Some("::pie::elemwise::hc_prenorm_project_tile<32, 8, 64, 2>"),
                Some("::pie::elemwise::hc_gates_norm<::pie::bf16, 4, true, 1024, false>"),
            ],
        );

        // 11. fused.norm_gate (short + long walk)
        let mut ng = CallSnapshot {
            symbol: "fused.norm_gate".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut ng, "x", Dtype::Bf16, 16, 512);
        set_slot(&mut ng, "scale", Dtype::Bf16, 1, 512);
        set_slot(&mut ng, "res", Dtype::Bf16, 16, 512);
        set_slot(&mut ng, "gate", Dtype::F32, 1, 512);
        set_slot(&mut ng, "next_weight", Dtype::Bf16, 1, 512);
        set_slot(&mut ng, "y", Dtype::Bf16, 16, 512);
        set_slot(&mut ng, "z", Dtype::Bf16, 16, 512);
        ng.attrs.insert("0".into(), BoundAttr::F32(1e-6));
        ng.attrs.insert("1".into(), BoundAttr::F32(1.0));
        ng.attrs.insert("2".into(), BoundAttr::F32(1e-6));
        ng.attrs.insert("3".into(), BoundAttr::Bool(true));
        assert_plan_abi(
            "fused.norm_gate",
            &ng,
            &dev,
            &[Some("::pie::elemwise::norm_gate<::pie::bf16, 64, true>")],
        );
        let mut ng_long = ng.clone();
        ng_long.bucket_rows = 8192;
        assert_plan_abi(
            "fused.norm_gate",
            &ng_long,
            &dev,
            &[Some(
                "::pie::elemwise::norm_gate_rows<::pie::bf16, 64, true, 16>",
            )],
        );

        // 12. fused.norm_rope (with YaRN), fused.norm_rope_last_append, fused.norm_rope_pair
        let mut nr = CallSnapshot {
            symbol: "fused.norm_rope".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut nr, "x", Dtype::Bf16, 16, 4 * 128);
        set_slot(&mut nr, "positions", Dtype::I32, 16, 1);
        set_slot(&mut nr, "weight", Dtype::Bf16, 1, 128);
        set_slot(&mut nr, "q_out", Dtype::Bf16, 16, 4 * 128);
        nr.attrs.insert("0".into(), BoundAttr::Str("last".into()));
        nr.attrs.insert("1".into(), BoundAttr::U32(128));
        nr.attrs.insert("2".into(), BoundAttr::U32(64));
        nr.attrs.insert("4".into(), BoundAttr::F32(10000.0));
        nr.attrs.insert("5".into(), BoundAttr::F32(1e-6));
        nr.attrs.insert("6".into(), BoundAttr::Bool(true));
        nr.attrs.insert("7".into(), BoundAttr::Bool(false));
        nr.attrs.insert("8".into(), BoundAttr::F32(40.0));
        nr.attrs.insert("9".into(), BoundAttr::F32(32.0));
        nr.attrs.insert("10".into(), BoundAttr::F32(1.0));
        nr.attrs.insert("11".into(), BoundAttr::U32(4096));
        nr.tuning.insert("rows_vec".into(), BoundAttr::Bool(true));
        assert_plan_abi(
            "fused.norm_rope",
            &nr,
            &dev,
            &[Some("::pie::elemwise::norm_rope_last<4, true, false>")],
        );

        let mut nrla = CallSnapshot {
            symbol: "fused.norm_rope_last_append".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut nrla, "x", Dtype::Bf16, 16, 512);
        set_slot(&mut nrla, "weight", Dtype::Bf16, 1, 512);
        set_slot(&mut nrla, "positions", Dtype::I32, 16, 1);
        set_slot(&mut nrla, "write_page", Dtype::U32, 16, 1);
        set_slot(&mut nrla, "write_offset", Dtype::U32, 16, 1);
        nrla.attrs.insert("0".into(), BoundAttr::U32(512));
        nrla.attrs.insert("1".into(), BoundAttr::U32(64));
        nrla.attrs.insert("2".into(), BoundAttr::F32(10000.0));
        nrla.attrs.insert("3".into(), BoundAttr::F32(1e-6));
        nrla.attrs.insert("4".into(), BoundAttr::Bool(true));
        nrla.attrs.insert("5".into(), BoundAttr::Bool(false));
        nrla.attrs
            .insert("kv_keys_dtype".into(), BoundAttr::Str("u8".into()));
        nrla.attrs
            .insert("kv_layout_hnd".into(), BoundAttr::Bool(false));
        nrla.attrs
            .insert("kv_seq_stride".into(), BoundAttr::U32(584));
        nrla.attrs.insert("kv_page_size".into(), BoundAttr::U32(16));
        nrla.attrs
            .insert("kv_page_stride_k_elems".into(), BoundAttr::U32(16 * 584));
        nrla.tuning.insert("rows_vec".into(), BoundAttr::Bool(true));
        assert_plan_abi(
            "fused.norm_rope_last_append",
            &nrla,
            &dev,
            &[Some("::pie::elemwise::norm_rope_last<16, true, true>")],
        );

        let mut nrp = CallSnapshot {
            symbol: "fused.norm_rope_pair".into(),
            bucket_rows: 16,
            ..Default::default()
        };
        set_slot(&mut nrp, "q", Dtype::Bf16, 16, 64 * 512);
        set_slot(&mut nrp, "kv", Dtype::Bf16, 16, 512);
        set_slot(&mut nrp, "weight", Dtype::Bf16, 1, 512);
        set_slot(&mut nrp, "positions", Dtype::I32, 16, 1);
        set_slot(&mut nrp, "write_page", Dtype::U32, 16, 1);
        set_slot(&mut nrp, "write_offset", Dtype::U32, 16, 1);
        set_slot(&mut nrp, "q_out", Dtype::Bf16, 16, 64 * 512);
        nrp.attrs.insert("0".into(), BoundAttr::U32(512));
        nrp.attrs.insert("1".into(), BoundAttr::U32(64));
        nrp.attrs.insert("2".into(), BoundAttr::F32(10000.0));
        nrp.attrs.insert("3".into(), BoundAttr::F32(1e-6));
        nrp.attrs.insert("4".into(), BoundAttr::F32(1e-6));
        nrp.attrs.insert("5".into(), BoundAttr::Bool(true));
        nrp.attrs.insert("6".into(), BoundAttr::Bool(false));
        nrp.attrs
            .insert("kv_keys_dtype".into(), BoundAttr::Str("u8".into()));
        nrp.attrs
            .insert("kv_layout_hnd".into(), BoundAttr::Bool(false));
        nrp.attrs
            .insert("kv_seq_stride".into(), BoundAttr::U32(584));
        nrp.attrs.insert("kv_page_size".into(), BoundAttr::U32(16));
        nrp.attrs
            .insert("kv_page_stride_k_elems".into(), BoundAttr::U32(16 * 584));
        nrp.tuning.insert("rows_vec".into(), BoundAttr::Bool(true));
        assert_plan_abi(
            "fused.norm_rope_pair",
            &nrp,
            &dev,
            &[Some("::pie::elemwise::norm_rope_pair<16, true>")],
        );
    }
}
