//! The fingerprint of the code that shapes what a deployment's bodies hold
//! (`serve::measured`), committed bodies records, and embedded NVRTC header
//! shims (`shim/`) + public CUDA device headers (`kernels/cuda/include/`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            files(&path, out);
        } else {
            out.push(path);
        }
    }
}

fn walk_rel(dir: &Path, base: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut sorted: Vec<_> = entries.filter_map(Result::ok).map(|e| e.path()).collect();
    sorted.sort();
    for path in sorted {
        if path.is_dir() {
            walk_rel(&path, base, out);
        } else {
            out.push(
                path.strip_prefix(base)
                    .expect("walked from base")
                    .to_path_buf(),
            );
        }
    }
}

fn spell(rel: &Path) -> String {
    rel.components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join("/")
}

/// The end (exclusive) of the item starting at `at`: through its block's
/// closing brace, or its `;`, whichever ends it at depth zero; strings,
/// chars and comments skipped.
fn item_end(src: &[u8], mut at: usize) -> usize {
    let mut paren = 0i32;
    let mut braces = 0i32;
    let mut opened = false;
    while at < src.len() {
        let c = src[at];
        match c {
            b'/' if src.get(at + 1) == Some(&b'/') => {
                while at < src.len() && src[at] != b'\n' {
                    at += 1;
                }
                continue;
            }
            b'/' if src.get(at + 1) == Some(&b'*') => {
                at += 2;
                while at + 1 < src.len() && !(src[at] == b'*' && src[at + 1] == b'/') {
                    at += 1;
                }
                at += 2;
                continue;
            }
            b'r' if matches!(src.get(at + 1), Some(b'"' | b'#'))
                && (at == 0 || !(src[at - 1].is_ascii_alphanumeric() || src[at - 1] == b'_')) =>
            {
                let mut hashes = 0;
                let mut k = at + 1;
                while src.get(k) == Some(&b'#') {
                    hashes += 1;
                    k += 1;
                }
                if src.get(k) == Some(&b'"') {
                    k += 1;
                    'raw: while k < src.len() {
                        if src[k] == b'"' && (0..hashes).all(|h| src.get(k + 1 + h) == Some(&b'#'))
                        {
                            k += 1 + hashes;
                            break 'raw;
                        }
                        k += 1;
                    }
                    at = k;
                    continue;
                }
            }
            b'"' => {
                at += 1;
                while at < src.len() && src[at] != b'"' {
                    if src[at] == b'\\' {
                        at += 1;
                    }
                    at += 1;
                }
                at += 1;
                continue;
            }
            b'\'' => {
                let close = if src.get(at + 1) == Some(&b'\\') {
                    src[at + 2..]
                        .iter()
                        .position(|&b| b == b'\'')
                        .map(|p| at + 2 + p)
                } else if src.get(at + 2) == Some(&b'\'') {
                    Some(at + 2)
                } else {
                    None
                };
                if let Some(close) = close {
                    at = close + 1;
                    continue;
                }
            }
            b'(' | b'[' => paren += 1,
            b')' | b']' => paren -= 1,
            b'{' => {
                braces += 1;
                opened = true;
            }
            b'}' => {
                braces -= 1;
                if opened && braces == 0 && paren == 0 {
                    return at + 1;
                }
            }
            b';' if !opened && paren == 0 && braces == 0 => return at + 1,
            _ => {}
        }
        at += 1;
    }
    src.len()
}

fn strip_tests(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut at = 0;
    while at < bytes.len() {
        let rest = &src[at..];
        let line_start = at == 0 || bytes[at - 1] == b'\n';
        let trimmed = rest.trim_start_matches([' ', '\t']);
        if line_start
            && (trimmed.starts_with("#[cfg(test)]") || trimmed.starts_with("#[cfg(all(test,"))
        {
            let open = at + (rest.len() - trimmed.len()) + 1;
            let mut depth = 0i32;
            let mut k = open;
            while k < bytes.len() {
                match bytes[k] {
                    b'[' => depth += 1,
                    b']' => {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                    _ => {}
                }
                k += 1;
            }
            at = item_end(bytes, k + 1);
            continue;
        }
        let next = rest.find('\n').map_or(src.len(), |n| at + n + 1);
        out.push_str(&src[at..next]);
        at = next;
    }
    out
}

fn emit_cuda_headers(manifest: &Path, out: &Path) {
    let workspace = manifest
        .parent()
        .and_then(Path::parent)
        .expect("crates/backend-cuda lives two levels below workspace root");
    let shim_dir = manifest.join("shim");
    let include_dir = workspace.join("kernels/cuda/include");

    println!("cargo:rerun-if-changed={}", shim_dir.display());
    println!("cargo:rerun-if-changed={}", include_dir.display());

    let mut shim_files = Vec::new();
    walk_rel(&shim_dir, &shim_dir, &mut shim_files);
    let mut include_files = Vec::new();
    walk_rel(&include_dir, &include_dir, &mut include_files);

    let mut shim_map: BTreeMap<String, PathBuf> = BTreeMap::new();
    for rel in shim_files {
        shim_map.insert(spell(&rel), rel);
    }
    let mut include_map: BTreeMap<String, PathBuf> = BTreeMap::new();
    for rel in include_files {
        include_map.insert(spell(&rel), rel);
    }

    let mut shim_rows = String::new();
    for (name, rel) in &shim_map {
        let rel_s = spell(rel);
        println!("cargo:rerun-if-changed={}", shim_dir.join(rel).display());
        shim_rows.push_str(&format!(
            "    Header {{ name: {name:?}, text: include_str!(concat!(env!(\"CARGO_MANIFEST_DIR\"), \"/shim/{rel_s}\")) }},\n"
        ));
    }

    let mut include_rows = String::new();
    for (name, rel) in &include_map {
        let rel_s = spell(rel);
        println!("cargo:rerun-if-changed={}", include_dir.join(rel).display());
        include_rows.push_str(&format!(
            "    Header {{ name: {name:?}, text: include_str!(concat!(env!(\"CARGO_MANIFEST_DIR\"), \"/../../kernels/cuda/include/{rel_s}\")) }},\n"
        ));
        if !name.contains('/') {
            let compat = format!("prim/{name}");
            include_rows.push_str(&format!(
                "    Header {{ name: {compat:?}, text: include_str!(concat!(env!(\"CARGO_MANIFEST_DIR\"), \"/../../kernels/cuda/include/{rel_s}\")) }},\n"
            ));
        }
    }

    std::fs::write(
        out.join("cuda_headers.rs"),
        format!(
            "// GENERATED by crates/backend-cuda/build.rs. Do not edit.\n\
             #[rustfmt::skip]\n\
             pub const SHIM: &[Header] = &[\n{shim_rows}];\n\n\
             #[rustfmt::skip]\n\
             pub const INCLUDE: &[Header] = &[\n{include_rows}];\n"
        ),
    )
    .expect("OUT_DIR is writable");

    // Also emit `OUT_DIR/headers.rs` consumed by internalized `kernels_{cuda,rocm}::source`,
    // reading directly from `root/kernels/{cuda,rocm}/` (single source of truth).
    let is_rocm = std::env::var_os("CARGO_FEATURE_ROCM").is_some();
    let backend_dir = if is_rocm { "rocm" } else { "cuda" };
    let kernels_root = manifest.join("../../kernels").join(backend_dir);
    println!("cargo:rerun-if-changed={}", kernels_root.display());
    let mut kfiles = Vec::new();
    walk_rel(&kernels_root, &kernels_root, &mut kfiles);

    let mut lib_rows = String::new();
    for rel in &kfiles {
        if rel.extension().and_then(|s| s.to_str()) == Some("poem") {
            continue;
        }
        let name = spell(rel);
        lib_rows.push_str(&format!(
            "    Header {{ name: {name:?}, text: include_str!(concat!(env!(\"CARGO_MANIFEST_DIR\"), \"/../../kernels/{backend_dir}/{name}\")) }},\n"
        ));
        if let Some(short) = name.strip_prefix("include/") {
            lib_rows.push_str(&format!(
                "    Header {{ name: {short:?}, text: include_str!(concat!(env!(\"CARGO_MANIFEST_DIR\"), \"/../../kernels/{backend_dir}/{name}\")) }},\n"
            ));
        }
    }
    let headers_rs = if is_rocm {
        format!(
            "// GENERATED by crates/backend-cuda/build.rs from `kernels/rocm/`. Do not edit.\n\
             #[rustfmt::skip]\n\
             pub const LIBRARY: &[Header] = &[\n{lib_rows}];\n"
        )
    } else {
        format!(
            "// GENERATED by crates/backend-cuda/build.rs from `kernels/cuda/` and `shim/`. Do not edit.\n\
             #[rustfmt::skip]\n\
             pub const SHIM: &[Header] = &[\n{shim_rows}];\n\n\
             #[rustfmt::skip]\n\
             pub const LIBRARY: &[Header] = &[\n{lib_rows}];\n"
        )
    };
    std::fs::write(out.join("headers.rs"), headers_rs).expect("OUT_DIR is writable");
}

/// FlashAttention-3's Hopper forward (`vendor/fa3`) and its pie entry
/// (`native/fa3_prefill.cu`), compiled with nvcc for `sm_90a` into a static
/// library the crate links, the CUDA runtime with it; `cfg(pie_fa3)` says it
/// is there. Without the `cuda` feature or nvcc, nothing: the arm is off.
/// The archive is kept in `OUT_DIR` under the hash of its inputs, so a
/// rebuild of the crate does not recompile it.
fn build_fa3(manifest: &Path, out: &Path) {
    println!("cargo::rustc-check-cfg=cfg(pie_fa3)");
    println!("cargo:rerun-if-env-changed=PIE_NVCC");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    if std::env::var_os("CARGO_FEATURE_CUDA").is_none()
        || std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux")
    {
        return;
    }
    let cuda_home = std::env::var_os("CUDA_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/usr/local/cuda"));
    let nvcc = std::env::var_os("PIE_NVCC")
        .map(PathBuf::from)
        .unwrap_or_else(|| cuda_home.join("bin/nvcc"));
    if !nvcc.exists() {
        println!(
            "cargo:warning=nvcc not found at {}: the FA3 prefill arm is off",
            nvcc.display()
        );
        return;
    }
    let vendor = manifest.join("vendor/fa3");
    let native = manifest.join("native");
    println!("cargo:rerun-if-changed={}", vendor.display());
    println!("cargo:rerun-if-changed={}", native.display());
    let units = [
        native.join("fa3_prefill.cu"),
        vendor.join("hopper/flash_prepare_scheduler.cu"),
        vendor.join("hopper/instantiations/flash_fwd_hdim256_bf16_paged_sm90.cu"),
    ];
    let flags: Vec<String> = [
        "-O3",
        "-std=c++17",
        "--use_fast_math",
        "--expt-relaxed-constexpr",
        "-Xcompiler=-fPIC",
        "-DCUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED",
        "-DCUTLASS_ENABLE_GDC_FOR_SM90",
        "-DCUTLASS_DEBUG_TRACE_LEVEL=0",
        "-DNDEBUG",
        "-DFLASHATTENTION_DISABLE_BACKWARD",
        "-DFLASHATTENTION_DISABLE_FP8",
        "-DFLASHATTENTION_DISABLE_SM8x",
        "-gencode=arch=compute_90a,code=sm_90a",
    ]
    .iter()
    .map(|s| (*s).to_owned())
    .chain([
        format!("-I{}", vendor.join("hopper").display()),
        format!("-I{}", vendor.join("cutlass/include").display()),
    ])
    .collect();

    let mut inputs = Vec::new();
    files(&vendor, &mut inputs);
    files(&native, &mut inputs);
    inputs.sort();
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut eat = |bytes: &[u8]| {
        for byte in bytes {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for path in &inputs {
        eat(path.to_string_lossy().as_bytes());
        eat(&std::fs::read(path).unwrap_or_default());
    }
    for flag in &flags {
        eat(flag.as_bytes());
    }
    eat(nvcc.to_string_lossy().as_bytes());
    let dir = out.join(format!("fa3-{hash:016x}"));
    let lib = dir.join("libpie_fa3.a");
    if !lib.exists() {
        std::fs::create_dir_all(&dir).expect("OUT_DIR is writable");
        let jobs: Vec<_> = units
            .iter()
            .enumerate()
            .map(|(i, unit)| {
                let obj = dir.join(format!("u{i}.o"));
                let child = std::process::Command::new(&nvcc)
                    .args(&flags)
                    .arg("-c")
                    .arg(unit)
                    .arg("-o")
                    .arg(&obj)
                    .stderr(std::process::Stdio::piped())
                    .spawn()
                    .expect("nvcc starts");
                (unit, obj, child)
            })
            .collect();
        let mut objs = Vec::new();
        for (unit, obj, child) in jobs {
            let done = child.wait_with_output().expect("nvcc runs");
            assert!(
                done.status.success(),
                "nvcc failed on {}:\n{}",
                unit.display(),
                String::from_utf8_lossy(&done.stderr)
            );
            objs.push(obj);
        }
        let partial = dir.join("libpie_fa3.a.part");
        let _ = std::fs::remove_file(&partial);
        let status = std::process::Command::new("ar")
            .arg("crs")
            .arg(&partial)
            .args(&objs)
            .status()
            .expect("ar runs");
        assert!(status.success(), "ar failed");
        std::fs::rename(&partial, &lib).expect("the archive moves into place");
    }
    println!("cargo:rustc-link-search=native={}", dir.display());
    println!("cargo:rustc-link-lib=static=pie_fa3");
    println!(
        "cargo:rustc-link-search=native={}",
        cuda_home.join("lib64").display()
    );
    println!("cargo:rustc-link-lib=static=cudart_static");
    println!("cargo:rustc-link-lib=dylib=stdc++");
    println!("cargo:rustc-link-lib=dylib=dl");
    println!("cargo:rustc-link-lib=dylib=rt");
    println!("cargo:rustc-cfg=pie_fa3");
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("cargo sets it"));
    let out = PathBuf::from(std::env::var("OUT_DIR").expect("cargo sets it"));

    emit_cuda_headers(&manifest, &out);
    build_fa3(&manifest, &out);

    let backend_dir = if std::env::var_os("CARGO_FEATURE_ROCM").is_some() {
        "rocm"
    } else {
        "cuda"
    };
    let roots = [
        manifest.join("src"),
        manifest.join("shim"),
        manifest.join("../../kernels").join(backend_dir),
    ];
    let mut paths = Vec::new();
    for root in &roots {
        println!("cargo:rerun-if-changed={}", root.display());
        files(root, &mut paths);
    }
    let base = manifest.join("..");
    let mut named: Vec<(String, PathBuf)> = paths
        .into_iter()
        .map(|path| {
            let name = path
                .strip_prefix(&base)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            (name, path)
        })
        .collect();
    named.sort();
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut eat = |bytes: &[u8]| {
        for byte in bytes {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for (name, path) in &named {
        let bytes = std::fs::read(path).unwrap_or_default();
        let kept = if name.ends_with(".rs") {
            String::from_utf8(bytes)
                .map(|text| strip_tests(&text).into_bytes())
                .unwrap_or_default()
        } else {
            bytes
        };
        eat(name.as_bytes());
        eat(&[0]);
        eat(&kept);
        eat(&[0]);
    }
    std::fs::write(out.join("bodies_build"), format!("{hash:016x}")).expect("OUT_DIR is writable");
    println!("cargo:rustc-env=PIE_BODIES_BUILD={hash:016x}");

    let committed = manifest.join("profiles").join("bodies");
    println!("cargo:rerun-if-changed={}", committed.display());
    let mut records: Vec<(String, PathBuf)> = std::fs::read_dir(&committed)
        .map(|entries| {
            entries
                .flatten()
                .map(|entry| entry.path())
                .filter(|path| path.is_file())
                .filter_map(|path| {
                    let name = path.file_name()?.to_str()?.to_string();
                    Some((name, path))
                })
                .collect()
        })
        .unwrap_or_default();
    records.sort();
    let mut table = String::from(
        "/// The committed bodies records, by key.\npub(crate) const COMMITTED: &[(&str, &str)] = &[\n",
    );
    for (name, path) in &records {
        table.push_str(&format!(
            "    ({name:?}, include_str!({:?})),\n",
            path.display().to_string()
        ));
    }
    table.push_str("];\n");
    std::fs::write(out.join("committed_bodies.rs"), table).expect("OUT_DIR is writable");
}
