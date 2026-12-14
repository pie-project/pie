//! Stateless default OS cache and executable-adjacent asset discovery paths.
//!
//! Pie maintains no `~/.pie` home directory and reads no `PIE_HOME` environment
//! variable. Disposable derived caches live under the OS cache directory
//! (`~/Library/Caches/pie` on macOS, `~/.cache/pie` on Linux,
//! `%LOCALAPPDATA%\pie` on Windows) unless overridden in `config.toml`.

use std::path::{Path, PathBuf};

/// Default OS cache root for disposable derived artifacts (`<os_cache>/pie`).
#[must_use]
pub fn default_cache_dir() -> PathBuf {
    dirs::cache_dir()
        .map(|dir| dir.join("pie"))
        .unwrap_or_else(|| std::env::temp_dir().join("pie"))
}

/// Default directory for cached device tuning profiles (`<cache_dir>/profiles`).
#[must_use]
pub fn default_profiles_dir() -> PathBuf {
    default_cache_dir().join("profiles")
}

/// Package-manager friendly executable-relative search directories for optional
/// language runtime components (`python.wasm`, `javascript.wasm`):
/// 1. `<exe_dir>/../share/pie/languages`
/// 2. `<exe_dir>/languages`
#[must_use]
pub fn exe_languages_dirs() -> Vec<PathBuf> {
    let Ok(exe) = std::env::current_exe() else {
        return Vec::new();
    };
    let mut dirs = Vec::with_capacity(4);
    let mut push_for = |exe_path: &std::path::Path| {
        let Some(exe_dir) = exe_path.parent() else {
            return;
        };
        if let Some(prefix) = exe_dir.parent() {
            let share = prefix.join("share").join("pie").join("languages");
            if !dirs.contains(&share) {
                dirs.push(share);
            }
        }
        let sibling = exe_dir.join("languages");
        if !dirs.contains(&sibling) {
            dirs.push(sibling);
        }
    };
    push_for(&exe);
    if let Ok(real) = std::fs::canonicalize(&exe) {
        push_for(&real);
    }
    dirs
}

/// The worker policy a worker runs when its configuration names none.
pub const DEFAULT_WORKER_POLICY: &str = "default";

/// The cluster policy a controller runs when its configuration names none.
pub const DEFAULT_CLUSTER_POLICY: &str = "default-cluster";

/// Where a policy named by name (`default`, not `./p.wasm`) is looked for,
/// as `<dir>/<name>.wasm`, first found wins:
/// 1. `<exe_dir>/../share/pie/policies` (of the executable as invoked, then
///    with its links resolved): an install's;
/// 2. `<checkout>/policies/target/components`, the checkout this crate was
///    built in: a development build's, filled by `scripts/build-policies.sh`
///    and by any build of `builtins` with `test-policies` (the policy hosts'
///    tests).
#[must_use]
pub fn policy_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::with_capacity(3);
    if let Ok(exe) = std::env::current_exe() {
        let real = std::fs::canonicalize(&exe).ok();
        for exe in std::iter::once(exe).chain(real) {
            if let Some(prefix) = exe.parent().and_then(Path::parent) {
                let share = prefix.join("share").join("pie").join("policies");
                if !dirs.contains(&share) {
                    dirs.push(share);
                }
            }
        }
    }
    dirs.push(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../policies/target/components"));
    dirs
}

/// The component `spec` names: a path (one with a `/` or `\\`, or ending
/// `.wasm`) is that file; anything else is a stock policy's name, read
/// from the first of [`policy_dirs`] holding `<name>.wasm`.
pub fn policy_component(spec: &str) -> std::io::Result<Vec<u8>> {
    let is_path = spec.contains('/') || spec.contains('\\') || spec.ends_with(".wasm");
    if is_path {
        return std::fs::read(spec)
            .map_err(|e| std::io::Error::new(e.kind(), format!("policy `{spec}`: {e}")));
    }
    let candidates: Vec<PathBuf> = policy_dirs()
        .into_iter()
        .map(|dir| dir.join(format!("{spec}.wasm")))
        .collect();
    for path in &candidates {
        if let Ok(bytes) = std::fs::read(path) {
            return Ok(bytes);
        }
    }
    let searched = candidates
        .iter()
        .map(|p| p.display().to_string())
        .collect::<Vec<_>>()
        .join(", ");
    Err(std::io::Error::new(
        std::io::ErrorKind::NotFound,
        format!(
            "no policy `{spec}`: none of {searched} (in a checkout, `scripts/build-policies.sh` builds them; a policy of your own is named by its `.wasm` path)"
        ),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_cache_dir_ends_with_pie() {
        assert_eq!(
            default_cache_dir().file_name().and_then(|s| s.to_str()),
            Some("pie")
        );
    }

    #[test]
    fn a_policy_path_is_read_and_a_missing_name_says_where_it_looked() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("mine.wasm");
        std::fs::write(&file, b"\0asm").unwrap();
        assert_eq!(policy_component(file.to_str().unwrap()).unwrap(), b"\0asm");
        let why = policy_component("no-such-policy").unwrap_err().to_string();
        assert!(
            why.contains("share/pie/policies") || why.contains("share\\pie\\policies"),
            "{why}"
        );
        assert!(why.contains("no-such-policy.wasm"), "{why}");
    }
}
