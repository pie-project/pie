//! Builds the runtime's own inferlets (`inferlets/`) as wasm32-wasip3
//! components and stages them in `OUT_DIR`, where
//! `translate::RUNTIME_INFERLETS` embeds them. A wasm32 build (the browser's)
//! carries none, so builds none.

use std::path::{Path, PathBuf};
use std::process::Command;

/// Each inferlet's crate directory and the package it builds.
const INFERLETS: [(&str, &str); 2] = [("prefill", "inferlet-prefill"), ("warm", "inferlet-warm")];

const TARGET: &str = "wasm32-wasip3";

fn main() {
    println!("cargo:rerun-if-env-changed=PIE_WASM_TARGET_DIR");
    if std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("wasm32") {
        return;
    }
    let manifest =
        PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let workspace = manifest.join("inferlets");
    let crates = manifest.join("..");
    for watched in [workspace.join("Cargo.toml"), workspace.join("Cargo.lock")]
        .into_iter()
        .chain(INFERLETS.iter().flat_map(|(dir, _)| {
            [
                workspace.join(dir).join("Cargo.toml"),
                workspace.join(dir).join("src"),
            ]
        }))
        .chain(
            ["inferlet", "inferlet-macros", "eta-dsl", "eta-ir", "dtype"]
                .iter()
                .map(|sdk| crates.join(sdk)),
        )
    {
        println!("cargo:rerun-if-changed={}", watched.display());
    }

    let target_dir = std::env::var_os("PIE_WASM_TARGET_DIR")
        .map_or_else(|| workspace.join("target"), PathBuf::from);
    build(&workspace, &target_dir);

    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR"));
    let release = target_dir.join(TARGET).join("release");
    for (dir, package) in INFERLETS {
        let built = release.join(format!("{}.wasm", package.replace('-', "_")));
        std::fs::copy(&built, out.join(format!("{dir}.wasm")))
            .unwrap_or_else(|e| panic!("staging {}: {e}", built.display()));
    }
}

/// `cargo build --release` of the inferlets' workspace for [`TARGET`], on the
/// toolchain the repository pins, with this checkout's and cargo's paths
/// remapped so a component names neither.
fn build(workspace: &Path, target_dir: &Path) {
    // (`fs::canonicalize` answers `\\?\C:\..` on Windows, which rustc never writes)
    let root = (workspace.ancestors().nth(3)).expect("the checkout the inferlets lie in");
    let mut flags = vec![format!("--remap-path-prefix={}=/pie", root.display())];
    let cargo_home = std::env::var_os("CARGO_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|home| Path::new(&home).join(".cargo")));
    if let Some(cargo_home) = cargo_home {
        flags.push(format!(
            "--remap-path-prefix={}=/cargo",
            cargo_home.display()
        ));
    }
    flags.push(format!(
        "--remap-path-prefix={}=/target",
        target_dir.display()
    ));

    let mut command = Command::new("cargo");
    command
        .current_dir(workspace)
        .args(["build", "--release", "--workspace", "--target", TARGET]);
    // This build's toolchain, flags and wrappers (clippy's among them) are
    // the host's; the inferlets are wasm, on the toolchain the repository
    // pins.
    for var in [
        "RUSTUP_TOOLCHAIN",
        "RUSTC",
        "RUSTDOC",
        "RUSTC_WRAPPER",
        "RUSTC_WORKSPACE_WRAPPER",
        "RUSTFLAGS",
        "CARGO_BUILD_RUSTFLAGS",
        "CARGO_BUILD_TARGET",
        "CARGO_TARGET_DIR",
        "CARGO_BUILD_TARGET_DIR",
    ] {
        command.env_remove(var);
    }
    command
        .env("CARGO_TARGET_DIR", target_dir)
        .env("CARGO_ENCODED_RUSTFLAGS", flags.join("\x1f"));
    let output = command
        .output()
        .unwrap_or_else(|e| panic!("running cargo in {}: {e}", workspace.display()));
    assert!(
        output.status.success(),
        "building the runtime's inferlets in {} failed (they need the {TARGET} target):\n{}",
        workspace.display(),
        String::from_utf8_lossy(&output.stderr)
    );
}
