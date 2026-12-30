//! Compile every `// pie:instantiate NAME KEY=VALUE...` line under
//! `kernels/` with slangc, once a target the features ask for: SPIR-V
//! (`spirv`, backend-vulkan's) and WGSL (`wgsl`, backend-wgpu's, with
//! `PIE_WGSL` defined). An instantiation naming `PIE_TARGET=spirv` (or
//! `wgsl`) is built for that target alone. `PIE_TIER=<tier>` builds it at an
//! architecture tier (`subgroup`, `fp16`, `coopmat`, `bf16matrix`; `baseline` without
//! one), defining `PIE_SUBGROUP`, `PIE_FP16`, `PIE_COOPMAT` or
//! `PIE_BF16_MATRIX`: one name may
//! be instantiated once a tier, and a tier never shows in a name. The tables
//! land in OUT_DIR as `census.rs`, `spirv.rs` and `wgsl.rs`, keyed by
//! `name` at the baseline and `name.tier` above it; a target not asked for
//! is an empty table.
//!
//! A unit binding the state pool's segments (`PIE_POOL_SEGMENTS`, or
//! `pie_seg0` declared itself) is built once more for WGSL with
//! `PIE_POOL_SEG_COUNT=1`, keyed `<key>.s1`: the form an adapter binding a
//! stage too few storage buffers for four segments beside a kernel's own
//! takes (`kernels/prim/pool.slang`). It is in the WGSL table only, never
//! in the census; SPIR-V is built as before. `wgsl.rs` also states
//! `POOL_OWN_MAX`: the most storage buffers any four-segment pool form
//! declares for itself beside its four segments.
//!
//! The tree's rules, checked here: `prim/` holds the headers and no
//! instantiation; every other unit instantiates at least one entry, and
//! every entry is named for its path (`linear/moe/route.slang` instantiates
//! `linear_moe_route` or `linear_moe_route_<variant>`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

/// The architecture tiers above the baseline, and the define each sets.
const TIERS: [(&str, &str); 4] = [
    ("subgroup", "PIE_SUBGROUP"),
    ("fp16", "PIE_FP16"),
    ("coopmat", "PIE_COOPMAT"),
    ("bf16matrix", "PIE_BF16_MATRIX"),
];

#[derive(Clone)]
struct Variant {
    name: String,
    file: PathBuf,
    defines: Vec<(String, String)>,
    /// The one target this instantiation is built for, when it names one.
    only: Option<String>,
    /// The tier it is built at; `None` is the baseline.
    tier: Option<String>,
    /// The one-segment form of a pool unit (WGSL only, keyed `<key>.s1`).
    one_segment: bool,
    /// Whether the unit binds the pool's segments.
    pool: bool,
}

impl Variant {
    /// The table key: the name, and the tier above the baseline.
    fn key(&self) -> String {
        let key = match &self.tier {
            Some(t) => format!("{}.{t}", self.name),
            None => self.name.clone(),
        };
        if self.one_segment {
            format!("{key}.s1")
        } else {
            key
        }
    }

    fn builds_for(&self, target: Target) -> bool {
        self.only.as_deref().is_none_or(|t| t == target.slang())
    }
}

#[derive(Clone, Copy)]
enum Target {
    Spirv,
    Wgsl,
}

impl Target {
    fn slang(self) -> &'static str {
        match self {
            Target::Spirv => "spirv",
            Target::Wgsl => "wgsl",
        }
    }

    fn ext(self) -> &'static str {
        match self {
            Target::Spirv => "spv",
            Target::Wgsl => "wgsl",
        }
    }
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=PIE_SLANGC");

    let root = manifest_dir();
    let vulkan_kernels = root.join("../../kernels/vulkan");
    let wgpu_kernels = root.join("../../kernels/wgpu");
    // Absolute, through the package's root: a relative path is the same in
    // every checkout, and one's kernels would stand for another's in a target
    // directory they share.
    for kernels in [&vulkan_kernels, &wgpu_kernels] {
        println!("cargo:rerun-if-changed={}", kernels.display());
    }
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("cargo sets OUT_DIR"));
    let vulkan_variants = collect(&vulkan_kernels);
    let wgpu_variants = collect(&wgpu_kernels);
    assert!(
        !vulkan_variants.is_empty(),
        "no `// pie:instantiate` line under {}",
        vulkan_kernels.display()
    );
    assert!(
        !wgpu_variants.is_empty(),
        "no `// pie:instantiate` line under {}",
        wgpu_kernels.display()
    );
    let mut census_variants = vulkan_variants.clone();
    for (k, v) in &wgpu_variants {
        census_variants.entry(k.clone()).or_insert_with(|| Variant {
            name: v.name.clone(),
            file: v.file.clone(),
            defines: v.defines.clone(),
            only: v.only.clone(),
            tier: v.tier.clone(),
            one_segment: v.one_segment,
            pool: v.pool,
        });
    }
    emit_census(&out, &census_variants);

    let slangc =
        std::env::var_os("PIE_SLANGC").map_or_else(|| PathBuf::from("slangc"), PathBuf::from);
    for (target, feature, table, kernels, variants) in [
        (
            Target::Spirv,
            "CARGO_FEATURE_SPIRV",
            "spirv.rs",
            &vulkan_kernels,
            &vulkan_variants,
        ),
        (
            Target::Wgsl,
            "CARGO_FEATURE_WGSL",
            "wgsl.rs",
            &wgpu_kernels,
            &wgpu_variants,
        ),
    ] {
        let rows = if std::env::var_os(feature).is_some() {
            let dir = out.join(target.ext());
            std::fs::create_dir_all(&dir).expect("OUT_DIR is writable");
            compile_all(&slangc, kernels, &dir, variants, target);
            variants
                .iter()
                .filter(|(_, v)| v.builds_for(target))
                .map(|(key, v)| {
                    (
                        key.clone(),
                        v.file.to_string_lossy().replace('\\', "/"),
                        dir.join(format!("{key}.{}", target.ext())),
                    )
                })
                .collect()
        } else {
            Vec::new()
        };
        emit_table(&out, table, target, &rows);
        emit_elements(&out, table, target, &rows);
        if let Target::Wgsl = target {
            let own_max = rows
                .iter()
                .filter(|(key, _, _)| variants.get(key).is_some_and(|v| v.pool && !v.one_segment))
                .map(|(_, _, path)| {
                    let text = std::fs::read_to_string(path).expect("slangc wrote it");
                    text.matches("var<storage").count().saturating_sub(4)
                })
                .max()
                .unwrap_or(0);
            let mut table = std::fs::OpenOptions::new()
                .append(true)
                .open(out.join("wgsl.rs"))
                .expect("emit_table wrote it");
            std::io::Write::write_all(
                &mut table,
                format!(
                    "/// The most storage buffers a four-segment pool form declares beside its four segments.\n\
                     pub const POOL_OWN_MAX: u32 = {own_max};\n"
                )
                .as_bytes(),
            )
            .expect("OUT_DIR is writable");
        }
    }
}

#[allow(
    clippy::disallowed_methods,
    reason = "a build script runs on the host, not in the tab"
)]
fn compile_all(
    slangc: &Path,
    kernels: &Path,
    dir: &Path,
    variants: &BTreeMap<String, Variant>,
    target: Target,
) {
    let jobs: Vec<(&String, &Variant)> = variants
        .iter()
        .filter(|(_, v)| v.builds_for(target))
        .collect();
    let width = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let failures = std::sync::Mutex::new(Vec::<String>::new());
    std::thread::scope(|scope| {
        for _ in 0..width.min(jobs.len().max(1)) {
            scope.spawn(|| {
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some((name, variant)) = jobs.get(i) else {
                        return;
                    };
                    if let Err(why) = compile(slangc, kernels, dir, name, variant, target) {
                        failures.lock().expect("no panicking worker").push(why);
                    }
                }
            });
        }
    });
    let failures = failures.into_inner().expect("no panicking worker");
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

fn compile(
    slangc: &Path,
    kernels: &Path,
    dir: &Path,
    name: &str,
    variant: &Variant,
    target: Target,
) -> Result<(), String> {
    let src = kernels.join(&variant.file);
    let dst = dir.join(format!("{name}.{}", target.ext()));
    let mut cmd = Command::new(slangc);
    cmd.arg("-target")
        .arg(target.slang())
        .arg("-stage")
        .arg("compute")
        .arg("-entry")
        .arg("main")
        .arg("-I")
        .arg(kernels)
        .arg("-O2");
    if let Target::Spirv = target {
        // GLSL intrinsics too: the kernels that came from kernels-vulkan use
        // `subgroupShuffleXor` and `gl_LocalInvocationIndex`.
        cmd.arg("-emit-spirv-directly").arg("-allow-glsl");
    } else {
        cmd.arg("-DPIE_WGSL=1");
    }
    for (key, value) in &variant.defines {
        cmd.arg(format!("-D{key}={value}"));
    }
    if variant.one_segment {
        cmd.arg("-DPIE_POOL_SEG_COUNT=1");
    }
    if let Some(tier) = &variant.tier {
        let define = TIERS
            .iter()
            .find(|(t, _)| t == tier)
            .map(|(_, d)| d)
            .expect("collect checks the tier");
        cmd.arg(format!("-D{define}=1"));
    }
    cmd.arg("-reflection-json").arg(dst.with_extension("json"));
    cmd.arg("-o").arg(&dst).arg(&src);
    let output = cmd.output().map_err(|e| {
        format!(
            "cannot run `{}` for `{name}`: {e}. Put slangc on PATH or set PIE_SLANGC.",
            slangc.display()
        )
    })?;
    if output.status.success() {
        return Ok(());
    }
    Err(format!(
        "slangc refused `{name}` ({}, {}): {}\n{}",
        variant.file.display(),
        target.slang(),
        output.status,
        String::from_utf8_lossy(&output.stderr)
    ))
}

fn emit_census(out: &Path, variants: &BTreeMap<String, Variant>) {
    let mut text = String::from(
        "// Generated by build.rs: every instantiation by key, its name, its tier and its unit.\n\
         pub static CENSUS: &[(&str, &str, &str, &str)] = &[\n",
    );
    for (key, v) in variants.iter().filter(|(_, v)| !v.one_segment) {
        let file = v.file.to_string_lossy().replace('\\', "/");
        let tier = v.tier.as_deref().unwrap_or("baseline");
        text.push_str(&format!(
            "    ({key:?}, {:?}, {tier:?}, {file:?}),\n",
            v.name
        ));
    }
    text.push_str("];\n");
    std::fs::write(out.join("census.rs"), text).expect("OUT_DIR is writable");
}

/// A target's table: a unit's modules are one zstd frame, end to end, since
/// they are near the same bytes, and a row states its module's place in it.
fn emit_table(out: &Path, table: &str, target: Target, rows: &[(String, String, PathBuf)]) {
    let konst = table.trim_end_matches(".rs").to_uppercase();
    let mut units: BTreeMap<&str, Vec<u8>> = BTreeMap::new();
    let mut places = Vec::new();
    for (key, file, path) in rows {
        let unit = units.entry(file).or_default();
        let start = unit.len();
        unit.extend(std::fs::read(path).expect("slangc wrote it"));
        places.push((key, file, start..unit.len()));
    }
    let mut text = format!(
        "// Generated by build.rs: every unit's {}, packed, and the bytes it unpacks to.\n\
         pub static {konst}_UNITS: &[(&[u8], usize)] = &[\n",
        target.slang()
    );
    for (at, (unit, frame)) in units.values().zip(pack(&units)).enumerate() {
        let path = out.join(target.ext()).join(format!("{at}.zst"));
        std::fs::write(&path, frame).expect("OUT_DIR is writable");
        let path = path.to_string_lossy().replace('\\', "/");
        text.push_str(&format!(
            "    (include_bytes!({path:?}), {}),\n",
            unit.len()
        ));
    }
    text.push_str(&format!(
        "];\n/// Every compiled instantiation by key, its unit and its place there.\n\
         pub static {konst}: &[(&str, usize, std::ops::Range<usize>)] = &[\n"
    ));
    for (key, file, place) in places {
        let unit = (units.keys().position(|held| held == file)).expect("a row's unit");
        text.push_str(&format!("    ({key:?}, {unit}, {place:?}),\n"));
    }
    text.push_str("];\n");
    std::fs::write(out.join(table), text).expect("OUT_DIR is writable");
}

/// Each unit's frame: small for a build that ships, quick for a debug one.
#[allow(
    clippy::disallowed_methods,
    reason = "a build script runs on the host, not in the tab"
)]
fn pack(units: &BTreeMap<&str, Vec<u8>>) -> Vec<Vec<u8>> {
    let level = match std::env::var("OPT_LEVEL").as_deref() {
        Ok("0") => 3,
        _ => 19,
    };
    std::thread::scope(|scope| {
        let packing: Vec<_> = (units.values())
            .map(|unit| scope.spawn(move || zstd::bulk::compress(unit, level)))
            .collect();
        (packing.into_iter())
            .map(|unit| {
                unit.join()
                    .expect("no panicking worker")
                    .expect("zstd packs")
            })
            .collect()
    })
}

/// Each instantiation's storage bindings by number, its name and the element
/// the module reads there, appended to its target's table: `Any` where it
/// reads none, or words of any (`[Words]`; `prim/params.slang`'s marks).
fn emit_elements(out: &Path, table: &str, target: Target, rows: &[(String, String, PathBuf)]) {
    let konst = table.trim_end_matches(".rs").to_uppercase();
    let mut text = format!(
        "/// Every compiled instantiation's storage bindings in {}, by key.\n\
         pub static {konst}_ELEMENTS: &[(&str, &[(&str, super::Element)])] = &[\n",
        target.slang()
    );
    for (key, _, path) in rows {
        text.push_str(&format!("    ({key:?}, &["));
        for (name, element) in elements(&path.with_extension("json")) {
            text.push_str(&format!("({name:?}, super::Element::{element}), "));
        }
        text.push_str("]),\n");
    }
    text.push_str(&format!(
        "];\n/// The fewest lanes a subgroup may hold for each instantiation that states them.\n\
         pub static {konst}_LANES: &[(&str, u32)] = &[\n"
    ));
    for (key, _, path) in rows {
        if let Some(least) = lanes(&path.with_extension("json")) {
            text.push_str(&format!("    ({key:?}, {least}),\n"));
        }
    }
    text.push_str("];\n");
    let mut table = std::fs::OpenOptions::new()
        .append(true)
        .open(out.join(table))
        .expect("emit_table wrote it");
    std::io::Write::write_all(&mut table, text.as_bytes()).expect("OUT_DIR is writable");
}

/// The lanes the entry slangc reflected at `path` asks of a subgroup
/// (`[Lanes]`, `prim/params.slang`), where it states them.
fn lanes(path: &Path) -> Option<u64> {
    let text = std::fs::read_to_string(path).expect("slangc wrote it");
    let module: serde_json::Value = serde_json::from_str(&text).expect("slangc writes JSON");
    let marks = module["entryPoints"][0]["userAttribs"].as_array()?;
    let mark = marks.iter().find(|held| held["name"] == "Lanes")?;
    Some(
        mark["arguments"][0]
            .as_u64()
            .expect("`[Lanes]` states a count"),
    )
}

/// The storage bindings slangc's reflection at `path` states, by number.
fn elements(path: &Path) -> Vec<(String, &'static str)> {
    let text = std::fs::read_to_string(path).expect("slangc wrote it");
    let module: serde_json::Value = serde_json::from_str(&text).expect("slangc writes JSON");
    let list = |of: &serde_json::Value| of.as_array().cloned().unwrap_or_default();
    let at = |of: &serde_json::Value| {
        (of["binding"]["kind"] == "descriptorTableSlot")
            .then(|| of["binding"]["index"].as_u64())
            .flatten()
            .map(|at| at as usize)
    };
    let read: Vec<usize> = (list(&module["entryPoints"][0]["bindings"]).iter())
        .filter(|bound| bound["binding"]["used"] == 1)
        .filter_map(at)
        .collect();
    let mut held: Vec<(String, &'static str)> = Vec::new();
    for bound in list(&module["parameters"]) {
        let (Some(at), "structuredBuffer") = (
            at(&bound),
            bound["type"]["baseShape"].as_str().unwrap_or(""),
        ) else {
            continue;
        };
        let name = bound["name"].as_str().expect("a binding is named");
        let of = &bound["type"]["resultType"];
        let scalar = (of["scalarType"].as_str())
            .or_else(|| of["elementType"]["scalarType"].as_str())
            .unwrap_or_else(|| panic!("{}: `{name}` holds no scalars", path.display()));
        let marks = list(&bound["userAttribs"]);
        let marked = |mark: &str| marks.iter().any(|held| held["name"] == mark);
        let element = match scalar {
            _ if marked("Words") || !read.contains(&at) => "Any",
            _ if marked("Floats") => "Float",
            "float32" => "Float",
            "int32" => "Int",
            "uint32" | "uint16" | "uint8" | "bfloat16" => "Uint",
            _ => panic!("{}: `{name}` holds {scalar}", path.display()),
        };
        if held.len() <= at {
            held.resize(at + 1, (String::new(), "Any"));
        }
        held[at] = (name.to_string(), element);
    }
    held
}

fn collect(kernels: &Path) -> BTreeMap<String, Variant> {
    let mut out = BTreeMap::new();
    let mut files = Vec::new();
    walk(kernels, &mut files);
    files.sort();
    // The headers that bind the pool's segments for the units including
    // them (`prim/experts.slang`); `prim/pool.slang` only defines the macro.
    let pool_headers: Vec<String> = files
        .iter()
        .filter_map(|path| {
            let rel = path
                .strip_prefix(kernels)
                .ok()?
                .to_string_lossy()
                .replace('\\', "/");
            let text = std::fs::read_to_string(path).ok()?;
            (rel.starts_with("prim/")
                && rel != "prim/pool.slang"
                && text.contains("PIE_POOL_SEGMENTS("))
            .then_some(rel)
        })
        .collect();
    for path in files {
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
        let rel = path
            .strip_prefix(kernels)
            .expect("walk yields paths under kernels/")
            .to_path_buf();
        let unit = rel.with_extension("").to_string_lossy().replace('\\', "/");
        let header = unit.starts_with("prim/");
        let pool = text.contains("PIE_POOL_SEGMENTS(")
            || text.contains("> pie_seg0;")
            || pool_headers
                .iter()
                .any(|header| text.contains(&format!("#include \"{header}\"")));
        let stem = unit.replace('/', "_");
        let mut entries = 0;
        for (lineno, line) in text.lines().enumerate() {
            let Some(rest) = line.trim().strip_prefix("// pie:instantiate ") else {
                continue;
            };
            let at = format!("{}:{}", rel.display(), lineno + 1);
            let mut words = rest.split_whitespace();
            let name = words
                .next()
                .unwrap_or_else(|| panic!("{at}: a `pie:instantiate` names its entrypoint first"))
                .to_string();
            assert!(
                !header,
                "{at}: `prim/` holds headers; `{name}` is instantiated in one"
            );
            assert!(
                name == stem || name.starts_with(&format!("{stem}_")),
                "{at}: `{name}` is not named for its path: `{stem}` or `{stem}_<variant>`"
            );
            entries += 1;
            let mut defines: Vec<(String, String)> = words
                .map(|w| {
                    let (k, v) = w
                        .split_once('=')
                        .unwrap_or_else(|| panic!("{at}: `{w}` is not a `KEY=VALUE` define"));
                    (k.to_string(), v.to_string())
                })
                .collect();
            let only = defines
                .iter()
                .position(|(k, _)| k == "PIE_TARGET")
                .map(|i| defines.remove(i).1);
            if let Some(t) = &only {
                assert!(
                    t == "spirv" || t == "wgsl",
                    "{at}: `PIE_TARGET={t}` names no target (spirv, wgsl)"
                );
            }
            let tier = defines
                .iter()
                .position(|(k, _)| k == "PIE_TIER")
                .map(|i| defines.remove(i).1);
            if let Some(t) = &tier {
                assert!(
                    TIERS.iter().any(|(name, _)| name == t),
                    "{at}: `PIE_TIER={t}` names no tier (subgroup, fp16, coopmat, bf16matrix)"
                );
            }
            for (key, _) in &defines {
                assert!(
                    TIERS.iter().all(|(_, d)| d != key),
                    "{at}: `{key}` is a tier's define; say `PIE_TIER=` instead"
                );
            }
            if pool && only.as_deref() != Some("spirv") {
                let form = Variant {
                    name: name.clone(),
                    file: rel.clone(),
                    defines: defines.clone(),
                    only: Some("wgsl".to_string()),
                    tier: tier.clone(),
                    one_segment: true,
                    pool,
                };
                out.insert(form.key(), form);
            }
            let variant = Variant {
                name,
                file: rel.clone(),
                defines,
                only,
                tier,
                one_segment: false,
                pool,
            };
            if let Some(prior) = out.insert(variant.key(), variant) {
                panic!(
                    "`{}` is instantiated twice at one tier: {} and {}",
                    prior.name,
                    prior.file.display(),
                    rel.display()
                );
            }
        }
        assert!(
            header || entries > 0,
            "{}: a unit outside `prim/` instantiates at least one entry; a header \
             belongs in `prim/`",
            rel.display()
        );
    }
    out
}

fn walk(dir: &Path, files: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display())) {
        let path = entry.expect("a directory entry").path();
        if path.is_dir() {
            walk(&path, files);
        } else if path.extension().is_some_and(|e| e == "slang") {
            files.push(path);
        }
    }
}

/// This crate's directory, read when the build script runs: a path baked in
/// when the script was compiled would name another checkout's crate where
/// worktrees share a target directory.
fn manifest_dir() -> std::path::PathBuf {
    std::env::var_os("CARGO_MANIFEST_DIR")
        .expect("cargo sets CARGO_MANIFEST_DIR for a build script")
        .into()
}
