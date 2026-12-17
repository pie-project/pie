//! The stock policies of `policies/`, `test-*` ones included, for the policy
//! hosts' tests: built once a process, at test time, into that workspace's
//! own target directory (`PIE_WASM_TARGET_DIR`, where set), and read from
//! it. Nothing is embedded at compile time.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

/// The policies' workspace.
fn workspace() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../policies")
}

fn release_dir() -> PathBuf {
    let target = std::env::var_os("PIE_WASM_TARGET_DIR")
        .map_or_else(|| workspace().join("target"), PathBuf::from);
    target.join("wasm32-unknown-unknown").join("release")
}

/// Builds every policy, once a process.
///
/// # Panics
///
/// Where the build fails: a policy test has nothing to run without it.
fn built() -> &'static Path {
    static BUILT: OnceLock<PathBuf> = OnceLock::new();
    BUILT.get_or_init(|| {
        let workspace = workspace();
        let mut command = Command::new("cargo");
        command
            .current_dir(&workspace)
            .args(["build", "--release", "--workspace", "--target"])
            .arg("wasm32-unknown-unknown");
        // The test's toolchain and flags are the host's; the policies are
        // wasm, on the toolchain the repository pins.
        for var in [
            "RUSTUP_TOOLCHAIN",
            "RUSTC",
            "RUSTDOC",
            "RUSTC_WRAPPER",
            "RUSTC_WORKSPACE_WRAPPER",
            "CARGO_ENCODED_RUSTFLAGS",
            "CARGO_BUILD_RUSTFLAGS",
            "RUSTFLAGS",
            "CARGO_BUILD_TARGET",
            "CARGO_TARGET_DIR",
        ] {
            command.env_remove(var);
        }
        if let Some(target) = std::env::var_os("PIE_WASM_TARGET_DIR") {
            command.env("CARGO_TARGET_DIR", target);
        }
        let output = command
            .output()
            .unwrap_or_else(|e| panic!("running cargo in {}: {e}", workspace.display()));
        assert!(
            output.status.success(),
            "building the policies in {} failed:\n{}",
            workspace.display(),
            String::from_utf8_lossy(&output.stderr)
        );
        release_dir()
    })
}

/// The policy `name` (`default`, `test-pause`, ...) as built: a core module
/// carrying its component type, which [`crate::runtime::Program::load`]
/// takes.
///
/// # Panics
///
/// Where the policies do not build, or none is named `name`.
#[must_use]
pub fn component(name: &str) -> Vec<u8> {
    let path = built().join(format!("{}.wasm", name.replace('-', "_")));
    std::fs::read(&path).unwrap_or_else(|e| panic!("policy `{name}`: {}: {e}", path.display()))
}

/// The name of every policy of the workspace, `test-*` ones included.
#[must_use]
pub fn names() -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(workspace())
        .expect("the policies' workspace")
        .flatten()
        .filter(|entry| {
            std::fs::read_to_string(entry.path().join("Cargo.toml")).is_ok_and(|manifest| {
                manifest.lines().any(|line| {
                    line.split_once('=')
                        .is_some_and(|(k, v)| k.trim() == "crate-type" && v.contains("cdylib"))
                })
            })
        })
        .filter_map(|entry| entry.file_name().into_string().ok())
        .collect();
    names.sort();
    names
}
