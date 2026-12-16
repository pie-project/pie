//!
//! The inferlets are a separate cargo workspace (they target wasm), so this
//! runs cargo for it, into that workspace's own target directory, on the
//! toolchain the repository's `rust-toolchain.toml` pins, which carries
//! `wasm32-wasip3`; without the target the build fails here with how to add
//! it.
//!
//! It builds the drivers of `drivers/` too, and embeds none: pie reads a
//! driver at run time (`daemon::paths::driver_component`), in a checkout from
//! `drivers/target/wasm32-wasip3/release`, which a build of pie so keeps
//! fresh. `scripts/build-drivers.sh` fills an install's.
//!
//! `PIE_BUILTINS=skip` builds nothing — for a host that cannot build wasm
//! at all. A pie built that way answers 404 on every compat route and
//! `pie doctor` says so.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

/// The guest crates every built-in is built on.
const GUEST_CRATES: &[&str] = &[
    "crates/inferlet/src",
    "crates/inferlet/wit",
    "crates/client/src",
    "crates/inferlet-macros/src",
    "crates/eta-dsl/src",
];

/// What the drivers are built on beside them.
const WIRE: &[&str] = &["crates/inferlet-wire/src"];

struct Builtin {
    name: String,
    dir: PathBuf,
}

fn main() {
    let root = workspace_root();
    let inferlets = manifest_dir().join("inferlets");
    let drivers = root.join("drivers");
    let policies = root.join("policies");
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let target_dir = env::var_os("PIE_BUILTINS_TARGET_DIR").map(PathBuf::from);

    println!("cargo:rerun-if-env-changed=PIE_BUILTINS");
    println!("cargo:rerun-if-env-changed=PIE_BUILTINS_TARGET_DIR");
    for dep in ["compat", "Cargo.toml", "Cargo.lock"] {
        println!("cargo:rerun-if-changed={}", inferlets.join(dep).display());
    }
    for dep in ["chat", "Cargo.toml", "Cargo.lock"] {
        println!("cargo:rerun-if-changed={}", drivers.join(dep).display());
    }
    for dep in GUEST_CRATES.iter().chain(WIRE) {
        println!("cargo:rerun-if-changed={}", root.join(dep).display());
    }

    let builtins = find_builtins(&inferlets);
    let driver_builtins = find_builtins(&drivers);
    // Policies are no binary's: pie loads them at run time
    // (`daemon::paths::policy_component`). The `test-policies` feature, a
    // dev-dependency's, builds every one of `policies/` for the policy
    // hosts' tests, embeds them, and stages them in `policies/target/
    // components`, the checkout's fallback where no install has them.
    let test_policies = env::var_os("CARGO_FEATURE_TEST_POLICIES").is_some();
    let policy_builtins: Vec<Builtin> = if test_policies {
        for dep in [
            "cluster-defaults",
            "worker-defaults",
            "Cargo.toml",
            "Cargo.lock",
        ] {
            println!("cargo:rerun-if-changed={}", policies.join(dep).display());
        }
        for dep in ["crates/policy/src", "crates/policy/wit"] {
            println!("cargo:rerun-if-changed={}", root.join(dep).display());
        }
        find_builtins(&policies)
    } else {
        Vec::new()
    };
    let components = policies.join("target").join("components");
    for builtin in builtins
        .iter()
        .chain(&driver_builtins)
        .chain(&policy_builtins)
    {
        println!("cargo:rerun-if-changed={}", builtin.dir.display());
    }

    let skip = env::var("PIE_BUILTINS").is_ok_and(|v| v == "skip");
    if skip {
        println!("cargo:warning=PIE_BUILTINS=skip: this pie embeds no built-in inferlets");
    }
    // What the built-ins are built from, by content: every file of the
    // inputs above (the inferlets' workspace, its manifests
    // and lockfiles, the guest crates they build on), each by its path
    // under the repository and its bytes, sorted. Two trees of the same
    // source give the same fingerprint, where the built bytes differ (cargo
    // keys a path crate's symbols by where it lies), so a key on a
    // built-in's behaviour (a committed host cover's) takes this, not the
    // component's hash.
    let of = |workspace: &PathBuf, deps: &[&[&str]]| {
        let mut inputs = vec![workspace.clone()];
        inputs.extend(deps.iter().copied().flatten().map(|dep| root.join(dep)));
        source_fingerprint(&root, &inputs)
    };
    let source = of(&inferlets, &[GUEST_CRATES]);
    let mut generated = format!(
        "/// What the built-ins are built from, by content.\npub const SOURCE: &str = {source:?};\n"
    );
    // Inferlets are WASI 0.3 components as built. PLEX 1.1 policies are
    // core modules carrying their component type, made components here: a
    // policy imports only the contract, no WASI.
    for (name, workspace, set, target) in [
        ("ALL", &inferlets, &builtins, "wasm32-wasip3"),
        (
            "POLICIES",
            &policies,
            &policy_builtins,
            "wasm32-unknown-unknown",
        ),
    ] {
        let staged_dir = out_dir.join(name.to_lowercase());
        fs::create_dir_all(&staged_dir).expect("create staging directory");
        generated.push_str(&format!("static {name}: &[Builtin] = &[\n"));
        if !skip && !set.is_empty() {
            let target_dir = target_dir
                .clone()
                .unwrap_or_else(|| workspace.join("target"));
            build(workspace, &target_dir, set, target);
            for builtin in set {
                let wasm = target_dir
                    .join(target)
                    .join("release")
                    .join(format!("{}.wasm", builtin.name.replace('-', "_")));
                let staged = staged_dir.join(format!("{}.wasm", builtin.name));
                if target == "wasm32-unknown-unknown" {
                    let module = fs::read(&wasm)
                        .unwrap_or_else(|e| panic!("{} was not built: {e}", wasm.display()));
                    let component = wit_component::ComponentEncoder::default()
                        .module(&module)
                        .and_then(|encoder| encoder.validate(true).encode())
                        .unwrap_or_else(|e| {
                            panic!("{} is not a PLEX component: {e:#}", wasm.display())
                        });
                    let out = components.join(format!("{}.wasm", builtin.name));
                    fs::create_dir_all(&components).expect("create policies/target/components");
                    fs::write(&out, &component)
                        .expect("stage the policy in policies/target/components");
                    fs::write(&staged, component).expect("stage the policy");
                } else {
                    fs::copy(&wasm, &staged)
                        .unwrap_or_else(|e| panic!("{} was not built: {e}", wasm.display()));
                }
                generated.push_str(&format!(
                    "    Builtin {{ name: {:?}, component: include_bytes!({:?}), source: SOURCE }},\n",
                    builtin.name,
                    staged.display().to_string(),
                ));
            }
        }
        generated.push_str("];\n");
    }
    fs::write(out_dir.join("builtins.rs"), generated).expect("write builtins.rs");
    if !skip {
        stage_drivers(&drivers, target_dir.as_deref(), &driver_builtins);
    }
}

/// Builds the drivers, and leaves each where a checkout's pie finds it by its
/// name, wherever they were built.
fn stage_drivers(workspace: &Path, target_dir: Option<&Path>, drivers: &[Builtin]) {
    let target = "wasm32-wasip3";
    let checkout = workspace.join("target");
    let target_dir = target_dir.unwrap_or(&checkout);
    build(workspace, target_dir, drivers, target);
    let found = checkout.join(target).join("release");
    fs::create_dir_all(&found).expect("create the drivers' directory");
    for driver in drivers {
        let wasm = target_dir
            .join(target)
            .join("release")
            .join(format!("{}.wasm", driver.name.replace('-', "_")));
        let staged = found.join(format!("{}.wasm", driver.name));
        if wasm != staged {
            fs::copy(&wasm, &staged)
                .unwrap_or_else(|e| panic!("{} was not built: {e}", wasm.display()));
        }
    }
}

/// A fingerprint of every file under `inputs` (no `target` directory),
/// each by its path relative to `root` and its bytes, in sorted order.
fn source_fingerprint(root: &Path, inputs: &[PathBuf]) -> String {
    let mut files: Vec<PathBuf> = Vec::new();
    let mut walk: Vec<PathBuf> = inputs.to_vec();
    while let Some(at) = walk.pop() {
        let Ok(entries) = fs::read_dir(&at) else {
            if at.is_file() {
                files.push(at);
            }
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                if path
                    .file_name()
                    .is_some_and(|n| n == "target" || n == ".git")
                {
                    continue;
                }
                walk.push(path);
            } else {
                files.push(path);
            }
        }
    }
    let mut keyed: Vec<(String, PathBuf)> = files
        .into_iter()
        .map(|p| {
            let rel = p
                .strip_prefix(root)
                .unwrap_or(&p)
                .to_string_lossy()
                .replace('\\', "/");
            (rel, p)
        })
        .collect();
    keyed.sort();
    keyed.dedup_by(|a, b| a.0 == b.0);
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut eat = |bytes: &[u8]| {
        for &b in bytes {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for (rel, path) in &keyed {
        eat(rel.as_bytes());
        eat(&[0]);
        eat(&fs::read(path).unwrap_or_default());
        eat(&[0]);
    }
    format!("{hash:016x}")
}

fn find_builtins(workspace: &Path) -> Vec<Builtin> {
    let mut builtins = Vec::new();
    let entries =
        fs::read_dir(workspace).unwrap_or_else(|e| panic!("reading {}: {e}", workspace.display()));
    for entry in entries.flatten() {
        let cargo_toml = entry.path().join("Cargo.toml");
        let Ok(text) = fs::read_to_string(&cargo_toml) else {
            continue;
        };
        if !text.lines().any(|line| {
            line.split_once('=')
                .is_some_and(|(k, v)| k.trim() == "crate-type" && v.contains("cdylib"))
        }) {
            continue;
        }
        let name = entry.file_name().to_string_lossy().to_string();
        builtins.push(Builtin {
            name,
            dir: entry.path(),
        });
    }
    builtins.sort_by(|a, b| a.name.cmp(&b.name));
    assert!(
        !builtins.is_empty(),
        "no crate under {} builds a component",
        workspace.display()
    );
    builtins
}

fn build(workspace: &Path, target_dir: &Path, builtins: &[Builtin], target: &str) {
    // rustup's `cargo`, so the pinned toolchain applies rather than one a
    // `cargo +toolchain` of the host build named.
    let mut command = Command::new("cargo");
    command.current_dir(workspace);
    command
        .arg("build")
        .arg("--manifest-path")
        .arg(workspace.join("Cargo.toml"))
        .arg("--release")
        .arg("--target")
        .arg(target);
    for builtin in builtins {
        command.arg("-p").arg(&builtin.name);
    }
    // The outer build's toolchain and flags are for the host; the built-ins
    // are wasm.
    for var in [
        "RUSTUP_TOOLCHAIN",
        "RUSTC",
        "RUSTDOC",
        "CARGO_ENCODED_RUSTFLAGS",
        "CARGO_BUILD_RUSTFLAGS",
        "RUSTFLAGS",
        "CARGO_BUILD_TARGET",
        "CARGO_TARGET_DIR",
        "RUSTC_WORKSPACE_WRAPPER",
    ] {
        command.env_remove(var);
    }
    // Nor do the components name this checkout: a panic in a crate from
    // outside the workspace states its file by its whole path.
    let root = workspace_root();
    let remap: Vec<String> = [
        Some((root.display().to_string(), "/pie")),
        root.to_str()
            .and_then(|root| root.strip_prefix(r"\\?\"))
            .map(|root| (root.to_string(), "/pie")),
        cargo_home().map(|home| (home.display().to_string(), "/cargo")),
    ]
    .into_iter()
    .flatten()
    .map(|(from, to)| format!("--remap-path-prefix={from}={to}"))
    .collect();
    command.env("CARGO_ENCODED_RUSTFLAGS", remap.join("\x1f"));
    command.env("CARGO_TARGET_DIR", target_dir);

    let output = command
        .output()
        .unwrap_or_else(|e| panic!("running cargo for {}: {e}", workspace.display()));
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let hint = if stderr.contains("target may not be installed") {
            "\n\nthe wasm target is missing: `rustup toolchain install` at the repository root adds it"
        } else {
            ""
        };
        panic!(
            "building the built-ins in {} for {target} failed:\n{stderr}{hint}\n\n\
             PIE_BUILTINS=skip builds a pie with no built-in inferlets (every compat route then answers 404)",
            workspace.display()
        );
    }
}

fn workspace_root() -> PathBuf {
    manifest_dir()
        .join("../..")
        .canonicalize()
        .expect("repository root")
}

/// Where cargo keeps the dependencies' sources.
fn cargo_home() -> Option<PathBuf> {
    env::var_os("CARGO_HOME").map(PathBuf::from).or_else(|| {
        let home = env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" })?;
        Some(PathBuf::from(home).join(".cargo"))
    })
}

/// This crate's directory, read when the build script runs: a path baked in
/// when the script was compiled would name another checkout's crate where
/// worktrees share a target directory.
fn manifest_dir() -> std::path::PathBuf {
    std::env::var_os("CARGO_MANIFEST_DIR")
        .expect("cargo sets CARGO_MANIFEST_DIR for a build script")
        .into()
}
