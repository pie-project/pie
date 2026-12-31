//! Compile-time static `.poem` kernel catalog + native `<kernels_dir>/` overlay (v6).
//!
//! Each backend's `kernels/<backend>/**/*.poem` manifests (both `pattern_def`
//! fusion rules and `kernel`/`optim` specs) are evaluated at `cargo build` time
//! by `build.rs` and linked directly into the binary with zero `.star`, zero
//! `.piepack`, and zero Starlark runtime on `wasm32`.
//! On native targets, user drop-ins under `<kernels_dir>/<target>/` are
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
/// sorted order, and over every source `target` was built with: a header no
/// manifest names, and a file a laid-over manifest leans on, are kernels too.
/// Multi-rank TP/EP deployments compare this digest across ranks
/// so any mismatched `<kernels_dir>/` overlay or mutated `.cu`/`.poem`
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
    let built = match target {
        "gpu" => "vulkan",
        other => other,
    };
    for (_, digest) in (generated::SOURCES_DIGESTS.iter()).filter(|(of, _)| *of == built) {
        hasher.update(digest);
    }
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

/// [`catalog_consensus_digest`] of the kernels a load of `target` in this
/// process runs: the built-in ones and those `kernels_dir` lays over them.
#[must_use]
pub fn loaded_consensus_digest(target: &str) -> [u8; 32] {
    catalog_consensus_digest(target, &load_catalog(target).specs)
}

/// What an engine states of a fused call by name beside its declared
/// attributes: of a paged attention, its layout and its fire.
const ENGINE_STATED: &[&str] = &[
    "ahead",
    "causal",
    "has_mask",
    "hnd_layout",
    "is_decode",
    "k_page_stride_elems",
    "max_lanes",
    "q_heads",
    "softcap",
    "v_page_stride_elems",
];

/// The attributes a fused kernel's launch reads by name that neither the
/// kernel nor its pattern declares, a line each. Such a read answers its
/// default whatever the op states: a cover's attributes are named by the
/// declared list alone. Left out are the engine's own ([`ENGINE_STATED`], the
/// kv pool's, a routed bank's) and those read by place.
#[must_use]
pub fn undeclared_attrs(patterns: &[PatternSpec], specs: &[KernelSpec]) -> Vec<String> {
    let mut found = Vec::new();
    for spec in specs {
        let poem_ir::KernelImpl::PoemConfigure(launch) = &spec.impl_ else {
            continue;
        };
        if !spec.symbol.starts_with("fused.") {
            continue;
        }
        let source = launch.manifest_source.as_str();
        let body_of = |name: &str| {
            let (_, body) = source.split_once(format!("\ndef {name}(").as_str())?;
            let ends = ["\nkernel(", "\ndef ", "\npattern_def("];
            let end = ends.iter().filter_map(|end| body.find(end)).min();
            Some(&body[..end.unwrap_or(body.len())])
        };
        // The launch's functions, and those they hand the call to.
        let mut todo: Vec<&str> = (launch.variants.iter())
            .map(|variant| variant.configure_fn.as_str())
            .collect();
        let mut read = std::collections::BTreeSet::<&str>::new();
        let mut at = 0;
        while let Some(&name) = todo.get(at) {
            at += 1;
            let Some(body) = body_of(name) else {
                continue;
            };
            read.extend(body.split("call.attr(\"").skip(1).filter_map(|rest| {
                let (name, rest) = rest.split_once('"')?;
                rest.starts_with([',', ')']).then_some(name)
            }));
            for before in body.split("(call,").chain(body.split("(call)")) {
                let called = before
                    .rsplit(|c: char| !c.is_alphanumeric() && c != '_')
                    .next()
                    .unwrap_or_default();
                if !called.is_empty() && !todo.contains(&called) {
                    todo.push(called);
                }
            }
        }
        let declared = |name: &str| {
            let mut stated = (spec.attrs.iter()).chain(
                (patterns.iter().filter(|p| p.symbol == spec.symbol)).flat_map(|p| &p.attrs),
            );
            name.starts_with("kv_")
                || name.ends_with("_streamed")
                || name.ends_with("_scale_atoms")
                || name.bytes().all(|b| b.is_ascii_digit())
                || ENGINE_STATED.contains(&name)
                || stated.any(|attr| attr == name)
        };
        let missing: Vec<&str> = read.into_iter().filter(|name| !declared(name)).collect();
        if !missing.is_empty() {
            found.push(format!(
                "`{}` of `{}` reads the attributes {missing:?}, and neither it nor its pattern declares them",
                spec.symbol, launch.manifest_path
            ));
        }
    }
    found.sort();
    found.dedup();
    found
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
            .map_err(|e| {
                let none = match libs.is_empty() {
                    true => "; no `models/` directory was found, whose `lib/` it loads from",
                    false => "",
                };
                format!("{}: {e:#}{none}", path.display())
            })?;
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
    let mut read = BTreeMap::new();
    for spec in specs.iter_mut() {
        let mut hasher = blake3::Hasher::new();
        hasher.update(&spec.impl_hash);
        if hash_overlaid_sources(dir, canonical_target, &spec.impl_, &mut read, &mut hasher)? {
            spec.impl_hash = *hasher.finalize().as_bytes();
        }
    }
    match undeclared_attrs(patterns, specs) {
        found if found.is_empty() => Ok(()),
        found => Err(found.join("; ")),
    }
}

/// What a kernel source's name ends in, as the build script finds them.
#[cfg(all(feature = "star", not(target_arch = "wasm32")))]
const SOURCE_EXTS: &[&str] = &["cu", "cuh", "hip", "h", "metal", "slang", "wgsl", "csl"];

/// Hashes the kernel files under `dir` that the manifests of `kimpl` quote,
/// however a launch comes by the name, and whether it found any. A built-in
/// manifest's count too: a file laid without one replaces the built-in's.
/// `read` holds each manifest's digest, its kernels sharing one.
#[cfg(all(feature = "star", not(target_arch = "wasm32")))]
fn hash_overlaid_sources(
    dir: &std::path::Path,
    target: &str,
    kimpl: &poem_ir::KernelImpl,
    read: &mut BTreeMap<String, Option<[u8; 32]>>,
    hasher: &mut blake3::Hasher,
) -> Result<bool, String> {
    let cfg = match kimpl {
        poem_ir::KernelImpl::PoemConfigure(cfg) => cfg,
        poem_ir::KernelImpl::ByBucketRows(arms) => {
            let mut found = false;
            for arm in arms {
                found |= hash_overlaid_sources(dir, target, &arm.impl_, read, hasher)?;
            }
            return Ok(found);
        }
        _ => return Ok(false),
    };
    if !read.contains_key(&cfg.manifest_path) {
        let quoted: std::collections::BTreeSet<&str> = (cfg.manifest_source.split('"'))
            .skip(1)
            .step_by(2)
            .filter(|name| {
                name.rsplit_once('.')
                    .is_some_and(|(_, ext)| SOURCE_EXTS.contains(&ext))
            })
            .collect();
        let mut files = blake3::Hasher::new();
        let mut found = false;
        for name in quoted {
            let at = [
                dir.join(name),
                dir.join(&cfg.base_dir).join(name),
                dir.join(target).join(name),
            ];
            let Some(path) = at.iter().find(|path| path.is_file()) else {
                continue;
            };
            let bytes = std::fs::read(path)
                .map_err(|e| format!("failed to read kernel source `{}`: {e}", path.display()))?;
            files.update(name.as_bytes());
            files.update(&(bytes.len() as u64).to_le_bytes());
            files.update(&bytes);
            found = true;
        }
        let digest = found.then(|| *files.finalize().as_bytes());
        read.insert(cfg.manifest_path.clone(), digest);
    }
    if let Some(digest) = &read[&cfg.manifest_path] {
        hasher.update(digest);
    }
    Ok(read[&cfg.manifest_path].is_some())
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
            let base = row.trace(poem_ir::Platform::Cuda);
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
            let mut trace = row.trace(poem_ir::Platform::Cuda);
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
        // Kernels in a catalog for their pattern alone: each declines every
        // call, and its engine's dispatch fires the op.
        const HOST_FIRED: &[(&str, &str)] = &[
            ("vulkan", "fused.moe_bias_sum"),
            ("wgpu", "fused.moe_bias_sum"),
        ];
        // The ops whose CUDA and ROCm kernels take f32 rows too, asked with
        // their sample's bf16 slots widened.
        const WIDE: &[&str] = &[
            "attn.channel",
            "attn.dense",
            "attn.kv_append",
            "attn.mla_kv_append",
            "attn.paged_plain",
            "attn.pool_lse",
            "attn.rel_pos",
            "attn.voxel",
            "attn.window_sink",
            "conv.avg_down",
            "conv.cache_store",
            "conv.conv3d",
            "conv.group_norm",
            "conv.max_down",
            "conv.resize_bilinear",
            "conv.unwindows",
            "conv.upsample",
            "conv.windows",
            "elemwise.rope",
            "elemwise.rope_axes",
            "gather.embed",
            "gather.merge_rows",
            "gather.pool_rows",
            "gather.split_heads",
            "gather.split_qkv_padded",
            "linear.indexed_matmul",
            "linear.matmul",
            "linear.rel_bias",
            "linear.weighted_sum",
            "sampling.markov_walk",
            "sampling.selector_walk",
            "ssm.dyn_conv",
        ];
        use poem::star::pattern::{CallSnapshot, DevSnapshot, eval_configure_variants};
        use poem_ir::{BoundAttr, Dtype, KernelImpl};

        let mut total_checked = 0usize;
        let mut declined: Vec<String> = Vec::new();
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
                        for slot in ["bias", "scale"] {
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
                    "conv.resize_bilinear" => {
                        set_slot(&mut call, "x", Dtype::Bf16, 16, 32);
                        set_slot(&mut call, "y", Dtype::Bf16, 64, 32);
                        set_slot(&mut call, "grid", Dtype::I32, 2, 4);
                        set_slot(&mut call, "y_grid", Dtype::I32, 2, 4);
                        call.attrs
                            .insert("align_corners".into(), BoundAttr::Bool(true));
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
                        call.attrs.insert("replicate".into(), BoundAttr::U32(0));
                        call.attrs.insert("reflect".into(), BoundAttr::U32(0));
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
                        call.attrs.insert("kind".into(), BoundAttr::U32(0));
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
                        set_slot(&mut call, "state", Dtype::F32, 16, 128);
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
                        call.attrs.insert("fan".into(), BoundAttr::U32(1));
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
                        call.attrs.insert("fire_rows".into(), BoundAttr::U32(16));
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
                    "attn.paged_plain" => {
                        call.attrs.insert("causal".into(), BoundAttr::I32(1));
                        call.attrs
                            .insert("kv_page_stride_k_elems".into(), BoundAttr::U32(16 * 128));
                        call.attrs
                            .insert("kv_page_stride_v_elems".into(), BoundAttr::U32(16 * 128));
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
                    "attn.voxel_window" => {
                        // 2 heads of 64 over 16 voxel rows in 2 clips.
                        for slot in ["q", "k", "v", "o"] {
                            set_slot(&mut call, slot, Dtype::Bf16, 16, 128);
                        }
                        set_slot(&mut call, "grid", Dtype::I32, 2, 4);
                        for (name, value) in [
                            ("window_t", 3),
                            ("window_h", 5),
                            ("window_w", 5),
                            ("head_dim", 64),
                            ("q_rows", 16),
                            ("lanes", 2),
                            ("tile_t", 4),
                            ("tile_h", 4),
                            ("tile_w", 4),
                            ("tiles", 2),
                        ] {
                            call.attrs.insert(name.into(), BoundAttr::U32(value));
                        }
                        call.attrs.insert("sm_scale".into(), BoundAttr::F32(0.125));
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
                    "fused.merge_lse" => {
                        call.dtypes.insert("lse".into(), Dtype::F32);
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
                        call.attrs.insert("groups".into(), BoundAttr::U32(0));
                        call.attrs.insert("sinks".into(), BoundAttr::U32(0));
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
                        set_slot(&mut call, "w", Dtype::U8, 128, 84); // Q2_K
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
                    "linear.matmul_nvfp4" | "linear.matmul_mxfp4" => {
                        let codes = if spec.symbol.ends_with("nvfp4") {
                            Dtype::Nvfp4
                        } else {
                            Dtype::Mxfp4
                        };
                        set_slot(&mut call, "act", Dtype::Bf16, 4, 256);
                        set_slot(&mut call, "w", codes, 128, 128);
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
                        for slot in ["prefix", "norm", "proj", "b0", "y"] {
                            set_slot(&mut call, slot, Dtype::Bf16, 16, 128);
                        }
                        call.attrs.insert("blocks".into(), BoundAttr::U32(1));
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
                    });
                if HOST_FIRED.contains(&(target, spec.symbol.as_str())) {
                    assert!(plan.is_none(), "[{target}] `{}` launches", spec.symbol);
                    continue;
                }
                let Some(plan) = plan else {
                    declined.push(format!("[{target}] `{}`", spec.symbol));
                    continue;
                };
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
                if matches!(target, "cuda" | "rocm") && WIDE.contains(&spec.symbol.as_str()) {
                    let mut wide = call.clone();
                    for dtype in wide.dtypes.values_mut() {
                        if *dtype == Dtype::Bf16 {
                            *dtype = Dtype::F32;
                        }
                    }
                    wide.attrs.insert("kv_bf16".into(), BoundAttr::Bool(false));
                    wide.attrs.insert("kv_f32".into(), BoundAttr::Bool(true));
                    let wide = eval_configure_variants(cfg, &wide, &dev).unwrap_or_else(|e| {
                        panic!("[{target}] `{}` in f32 errored: {e}", spec.symbol)
                    });
                    let Some(wide) = wide else {
                        declined.push(format!("[{target}] `{}` in f32", spec.symbol));
                        continue;
                    };
                    for op in &wide.passes {
                        if let poem_ir::PassOp::Launch(pass) = op {
                            check_pass(pass);
                        }
                    }
                }
                total_checked += 1;
            }
        }
        assert!(
            declined.is_empty(),
            "no variant matched on synthetic input: {}",
            declined.join(", ")
        );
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
                    | LaunchArg::FirstElement { .. }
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
                4 => Some("bf16matrix"),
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
                    Some("bf16matrix") => {
                        defines.push(("PIE_BF16_MATRIX".to_owned(), "1".to_owned()))
                    }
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

    /// Its manifest names the file by a variable and from the kernels' root;
    /// laid without the manifest, it replaces the built-in's all the same.
    #[cfg(all(feature = "star", not(target_arch = "wasm32")))]
    #[test]
    fn an_edit_to_a_kernel_file_laid_over_the_built_in_moves_the_consensus_digest() {
        const FILE: &str = "cuda/linear/moe/select_fp4_sm80.cu";
        const MANIFEST: &str = "cuda/linear/linear.poem";
        let kernels = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../kernels");
        let text = builtin_kernel_source(FILE).expect("the file is built in");
        let digest = |manifest: bool, text: &str| {
            let dir = tempfile::tempdir().unwrap();
            std::fs::create_dir_all(dir.path().join(FILE).parent().unwrap()).unwrap();
            std::fs::write(dir.path().join(FILE), text).unwrap();
            if manifest {
                std::fs::copy(kernels.join(MANIFEST), dir.path().join(MANIFEST)).unwrap();
            }
            let mut patterns = builtin_patterns("cuda").to_vec();
            let mut specs = builtin_specs("cuda").to_vec();
            try_overlay_user_dir(dir.path(), "cuda", &mut patterns, &mut specs).unwrap();
            catalog_consensus_digest("cuda", &specs)
        };
        for manifest in [true, false] {
            let held = digest(manifest, text);
            assert_eq!(
                held,
                digest(manifest, text),
                "alike, with its manifest: {manifest}"
            );
            let edited = digest(manifest, &format!("{text}\n"));
            assert_ne!(held, edited, "edited, with its manifest: {manifest}");
        }
    }

    #[cfg(all(feature = "star", not(target_arch = "wasm32")))]
    #[test]
    fn an_overlay_moves_the_consensus_digest_and_a_broken_one_rolls_back() {
        // Built-in consensus digest is non-zero and deterministic.
        let base_specs = builtin_specs("cuda");
        let base_digest = catalog_consensus_digest("cuda", base_specs);
        assert_ne!(base_digest, [0u8; 32]);
        assert_eq!(base_digest, catalog_consensus_digest("cuda", base_specs));

        // Valid `<kernels_dir>/` overlay matches across identical ranks,
        // and mutating the overlay `.cu` source on Rank 1 deterministically
        // changes `impl_hash` and `catalog_consensus_digest` (catching rank drift).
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

        // Broken user overlay (syntax error) returns Err from `try_overlay_user_dir`
        // and leaves `overlay_user_dir` atomically unchanged at the clean built-in catalog.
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
    fn every_manifest_configure_succeeds_on_catalog_bound_calls() {
        use poem_ir::{Dim, KernelImpl, Platform, Ty};
        use std::collections::HashMap;

        // The most rows, and lanes, a fire of Vulkan or WebGPU takes
        // (`FireCeiling`): a readout is a row a lane.
        const WIDEST: u32 = 10_240;
        const LANES: u32 = 512;

        let deployments = [
            "qwen3(size=0p6b)-bf16-kv-bf16",
            "qwen35(drafter=mtp,size=d0p8b)-vision-mtp-bf16-kv-bf16",
            "gemma4(size=e2b)-bf16-kv-bf16",
            "gpt_oss(drafter=dflash,size=20b)-u4g64-mxfp4-kv-bf16@experts=mxfp4",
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
                let traced = d.trace(*platform);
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
                            let read_out = (call.outs.iter().flatten()).any(|vid| {
                                matches!(
                                    annotated.values.get(vid.0 as usize).map(|v| &v.ty),
                                    Some(Ty::Tensor { shape, .. })
                                        if shape.first() == Some(&Dim::Readouts)
                                )
                            });
                            let widest = if read_out { LANES } else { WIDEST };
                            for bucket_rows in [1, 32, widest] {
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
                                let plan =
                                    poem::star::pattern::eval_configure_variants(cfg, &snap, dev);
                                if let Ok(Some(plan)) = &plan
                                    && ["vulkan", "wgpu"].contains(target)
                                {
                                    for pass in &plan.passes {
                                        let poem_ir::PassOp::Launch(pass) = pass else {
                                            continue;
                                        };
                                        assert!(
                                            pass.grid.iter().all(|&groups| groups <= 65_535),
                                            "[{target}] `{dep}` `{}` launches {:?} of `{}` at \
                                             {bucket_rows} rows, past the 65535 an axis takes",
                                            call.symbol,
                                            pass.grid,
                                            pass.entry
                                        );
                                    }
                                }
                                if let Err(e) = plan {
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
}
