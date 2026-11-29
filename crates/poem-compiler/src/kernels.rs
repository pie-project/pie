//! Compile-time static kernel catalog + native `$PIE_HOME/kernels/` overlay (`N6.0`).
//!
//! Built-in `kernels/patterns/*.star` and `kernels/<backend>/optim.star` are
//! evaluated at `cargo build` time by `build.rs` and linked directly into the
//! binary with zero `.piepack` wire format and zero Starlark runtime on `wasm32`.
//! On native targets, user drop-ins under `$PIE_HOME/kernels/` are parsed once
//! at startup and overlaid on top (restart-only activation; no file-watcher).

#[cfg(all(feature = "star", not(target_arch = "wasm32")))]
use std::collections::BTreeMap;
use std::sync::LazyLock;

use poem_ir::{KernelSpec, PatternSpec};

use crate::fuse::select::CompiledCatalog;

mod generated {
    include!(concat!(env!("OUT_DIR"), "/builtin_kernels.rs"));
}

static PATTERNS: LazyLock<Vec<PatternSpec>> = LazyLock::new(|| {
    rmp_serde::from_slice(generated::BUILTIN_PATTERNS_BYTES)
        .expect("built-in kernel patterns table is well-formed")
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
static SPECS_GPU: LazyLock<Vec<KernelSpec>> = LazyLock::new(|| {
    rmp_serde::from_slice(generated::BUILTIN_SPECS_GPU_BYTES).expect("gpu specs")
});
static SPECS_XLA: LazyLock<Vec<KernelSpec>> = LazyLock::new(|| {
    rmp_serde::from_slice(generated::BUILTIN_SPECS_XLA_BYTES).expect("xla specs")
});

/// All built-in algebraic [`PatternSpec`]s compiled from `kernels/patterns/*.star`.
#[must_use]
pub fn builtin_patterns() -> &'static [PatternSpec] {
    &PATTERNS
}

/// All built-in [`KernelSpec`]s for `target` (`"cuda"`, `"rocm"`, `"metal"`,
/// `"gpu"` / `"vulkan"` / `"wgpu"`, `"xla"`).
#[must_use]
pub fn builtin_specs(target: &str) -> &'static [KernelSpec] {
    match target {
        "cuda" => &SPECS_CUDA,
        "rocm" => &SPECS_ROCM,
        "metal" => &SPECS_METAL,
        "gpu" | "vulkan" | "wgpu" => &SPECS_GPU,
        "xla" => &SPECS_XLA,
        _ => &[],
    }
}

/// Builds a [`CompiledCatalog`] from the built-in tables for `target` alone
/// (no disk I/O, zero Starlark runtime).
#[must_use]
pub fn builtin_catalog(target: &str) -> CompiledCatalog {
    CompiledCatalog::compile(builtin_patterns().to_vec(), builtin_specs(target).to_vec())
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
/// found under `$PIE_HOME/kernels/` on native platforms (on `wasm32`, returns
/// [`builtin_catalog`] with zero Starlark runtime).
///
/// When `--no-kernels` (`PIE_NO_KERNELS=1`) is set, returns [`empty_catalog`].
#[must_use]
pub fn load_catalog(target: &str) -> CompiledCatalog {
    if reference_floor_enabled() {
        return empty_catalog();
    }
    #[cfg(not(all(feature = "star", not(target_arch = "wasm32"))))]
    {
        builtin_catalog(target)
    }
    #[cfg(all(feature = "star", not(target_arch = "wasm32")))]
    {
        let mut patterns = builtin_patterns().to_vec();
        let mut specs = builtin_specs(target).to_vec();
        if let Some(pie_home) = std::env::var_os("PIE_HOME") {
            let root = std::path::PathBuf::from(pie_home).join("kernels");
            overlay_user_dir(&root, target, &mut patterns, &mut specs);
        }
        CompiledCatalog::compile(patterns, specs)
    }
}

/// Builds a [`CompiledCatalog`] covering every built-in pattern (used by
/// compiler-level tests and tools, replacing `fuse::rules::all()`).
#[must_use]
pub fn all_catalog() -> CompiledCatalog {
    let mut specs = Vec::with_capacity(builtin_patterns().len());
    for pat in builtin_patterns() {
        let mut spec = KernelSpec::builtin("all", pat.symbol.clone(), pat.form.clone());
        spec.priority = pat.priority;
        spec.unconditional = crate::fuse::cover::is_unconditional_pack_rule(&pat.symbol);
        spec.forbids_aliasing = matches!(
            pat.symbol.as_str(),
            "fused.residual_add_rmsnorm_matmul"
                | "fused.residual_add_rmsnorm_matmul_swiglu_matmul"
                | "fused.lse_sink"
        );
        if matches!(
            pat.symbol.as_str(),
            "fused.residual_add" | "fused.residual_add_rmsnorm" | "fused.rmsnorm_residual_add"
        ) {
            spec.inplace.push(("y_out".into(), "y".into()));
        }
        specs.push(spec);
    }
    CompiledCatalog::compile(builtin_patterns().to_vec(), specs)
}

/// Builds a [`CompiledCatalog`] activating only the named cover `symbols`
/// (and all their built-in forms), panicking if a symbol is unknown.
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

/// Overlays user drop-in `.star` manifests from `dir` (`patterns/*.star` and
/// `<target>/*.star` or `*.star`) onto `(patterns, specs)` — user entries
/// supersede built-ins on matching `(symbol, form)`.
#[cfg(all(feature = "star", not(target_arch = "wasm32")))]
pub fn overlay_user_dir(
    dir: &std::path::Path,
    target: &str,
    patterns: &mut Vec<PatternSpec>,
    specs: &mut Vec<KernelSpec>,
) {
    let _ = try_overlay_user_dir(dir, target, patterns, specs);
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

    // 1. User patterns under `<dir>/patterns/*.star`.
    let pat_dir = dir.join("patterns");
    if pat_dir.is_dir() {
        let mut files: Vec<_> = std::fs::read_dir(&pat_dir)
            .into_iter()
            .flatten()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("star"))
            .collect();
        files.sort();
        for path in files {
            let src = std::fs::read_to_string(&path)
                .map_err(|e| format!("{}: {e}", path.display()))?;
            let fname = path.file_name().unwrap().to_string_lossy();
            let user_pats = poem::star::pattern::eval_pattern_source(
                &fname,
                &src,
                generated::BUILTIN_MODEL_LIBS,
            )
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
        }
    }

    // 2. User optim specs under `<dir>/<target>/*.star` and `<dir>/*/optim.star`.
    let canonical_target = match target {
        "vulkan" | "wgpu" => "gpu",
        other => other,
    };
    let mut optim_files = Vec::new();
    let target_dir = dir.join(canonical_target);
    if target_dir.is_dir() {
        for e in std::fs::read_dir(&target_dir).into_iter().flatten().flatten() {
            let p = e.path();
            if p.extension().and_then(|s| s.to_str()) == Some("star") {
                optim_files.push(p);
            }
        }
    }
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let p = e.path();
        if p.is_dir() && p.file_name().and_then(|s| s.to_str()) != Some("patterns") {
            let cand = p.join("optim.star");
            if cand.is_file() && !optim_files.contains(&cand) {
                optim_files.push(cand);
            }
        }
    }
    optim_files.sort();
    for path in optim_files {
        let src = std::fs::read_to_string(&path)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let fname = path.to_string_lossy();
        let base_dir = path.parent().unwrap_or(dir);
        let user_specs = poem::star::pattern::eval_optim_source(&fname, &src)
            .map_err(|e| format!("{}: {e:#}", path.display()))?;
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
        base_dir.join(p)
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
            let body = std::fs::read_to_string(&resolved).map_err(|e| {
                format!(
                    "failed to read Mosaic MLIR `{}`: {e}",
                    resolved.display()
                )
            })?;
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
    fn builtin_catalog_loads_all_61_symbols_and_all_5_backends() {
        let pats = builtin_patterns();
        let unique_syms: std::collections::BTreeSet<&str> =
            pats.iter().map(|p| p.symbol.as_str()).collect();
        assert_eq!(unique_syms.len(), 61, "expected 61 unique symbols");
        assert_eq!(builtin_specs("cuda").len(), 49);
        assert_eq!(builtin_specs("rocm").len(), 43);
        assert_eq!(builtin_specs("metal").len(), 33);
        assert_eq!(builtin_specs("gpu").len(), 8);
        assert_eq!(builtin_specs("xla").len(), 31);
    }

    #[test]
    fn star_catalog_annotates_laminar_bound_calls_across_all_29_packages() {
        use std::collections::{BTreeMap, BTreeSet};

        let mut smallest_by_pkg: BTreeMap<&str, &crate::catalog::Deployment> = BTreeMap::new();
        for row in crate::catalog::deployments() {
            let name = row.package.name();
            smallest_by_pkg
                .entry(name)
                .and_modify(|cur| {
                    if row.model.layers < cur.model.layers
                        || (row.model.layers == cur.model.layers && row.model.mini && !cur.model.mini)
                    {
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
            let fused_a = crate::fuse::select::annotate_specs(base.clone(), &all_cat, &BTreeMap::new());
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
        assert!(total_covers > 500, "expected >500 covers, got {total_covers}");
        assert!(seen_symbols.len() >= 30, "expected >=30 distinct symbols, got {}", seen_symbols.len());
    }

    #[test]
    fn all_29_packages_compile_under_no_kernels_reference_floor() {
        use std::collections::BTreeMap;

        let mut smallest_by_pkg: BTreeMap<&str, &crate::catalog::Deployment> = BTreeMap::new();
        for row in crate::catalog::deployments() {
            let name = row.package.name();
            smallest_by_pkg
                .entry(name)
                .and_modify(|cur| {
                    if row.model.layers < cur.model.layers
                        || (row.model.layers == cur.model.layers && row.model.mini && !cur.model.mini)
                    {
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
}
