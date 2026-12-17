//! Stateless default OS cache and executable-adjacent asset discovery paths.
//!
//! Pie maintains no `~/.pie` home directory and reads no `PIE_HOME` environment
//! variable. Disposable derived caches live under the OS cache directory
//! (`~/Library/Caches/pie` on macOS, `~/.cache/pie` on Linux,
//! `%LOCALAPPDATA%\pie` on Windows) unless overridden in `config.toml`.

use std::path::{Path, PathBuf};
use std::sync::RwLock;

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

/// The cluster policy a controller runs when its configuration names none.
pub const DEFAULT_CLUSTER_POLICY: &str = "default-cluster";

/// The share directory an embedding package stated ([`set_share_dir`]).
static SHARE_DIR: RwLock<Option<PathBuf>> = RwLock::new(None);

/// States the `share/pie` directory of this process: the only one
/// [`share_dirs`] looks in from now on. For a host whose executable is not
/// pie's (`python`, `node`, an app), which ships the directory in its own
/// package and knows where that is.
pub fn set_share_dir(dir: impl Into<PathBuf>) {
    *SHARE_DIR
        .write()
        .expect("the share directory's lock is poisoned") = Some(dir.into());
}

/// Where pie looks for the files of `share/pie/<kind>` (`models`, `drivers`,
/// `inferlets`, `policies`, `languages`), in order:
/// 1. the directory [`set_share_dir`] stated, and then nowhere else;
/// 2. `<exe_dir>/../share/pie/<kind>` (of the executable as invoked, then
///    with its links resolved): an install's, and what a checkout's scripts
///    fill beside `target/<profile>/` for the binaries they run;
/// 3. where a checkout of pie keeps them, for an executable under one
///    (`target/release/pie-server`), and, in a build with debug assertions
///    alone, whose target directory may be anywhere, for the checkout this
///    crate was built in. No optimized build names that path, so none
///    distributed does.
#[must_use]
pub fn share_dirs(kind: &str) -> Vec<PathBuf> {
    let stated = SHARE_DIR
        .read()
        .expect("the share directory's lock is poisoned");
    if let Some(share) = &*stated {
        return vec![share.join(kind)];
    }
    let mut dirs = Vec::with_capacity(3);
    if let Ok(exe) = std::env::current_exe() {
        let real = std::fs::canonicalize(&exe).ok();
        for exe in std::iter::once(exe).chain(real) {
            if let Some(prefix) = exe.parent().and_then(Path::parent) {
                let share = prefix.join("share").join("pie").join(kind);
                if !dirs.contains(&share) {
                    dirs.push(share);
                }
            }
        }
    }
    dirs.extend(checkout_dirs(kind));
    dirs
}

/// Where the checkouts [`share_dirs`] knows of keep `share/pie/<kind>`.
fn checkout_dirs(kind: &str) -> Vec<PathBuf> {
    let built = match kind {
        // Filled by `scripts/build-policies.sh`.
        "policies" => "policies/target/components",
        // Filled by `scripts/build-drivers.sh`.
        "drivers" => "drivers/target/wasm32-wasip3/release",
        // Filled by `scripts/build-inferlets.sh`.
        "inferlets" => "inferlets/target/wasm32-wasip3/release",
        "models" => "models",
        _ => return Vec::new(),
    };
    checkouts().map(|root| root.join(built)).collect()
}

/// The checkouts [`share_dirs`] knows of: the one the executable lies under,
/// and, in a debug build, the one it was built from.
fn checkouts() -> impl Iterator<Item = PathBuf> {
    let above = std::env::current_exe()
        .ok()
        .and_then(|exe| checkout_above(&exe).map(Path::to_path_buf));
    #[cfg(debug_assertions)]
    let own = Some(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."));
    #[cfg(not(debug_assertions))]
    let own = None;
    above.into_iter().chain(own)
}

/// The drivers' README, whose table lists the route (`driver` and `args`)
/// each model entry takes: `share/pie/drivers/README.md` (beside the
/// drivers, as `scripts/build-drivers.sh` places it), else a checkout's
/// `drivers/README.md`. `None` where there is none.
#[must_use]
pub fn drivers_readme() -> Option<PathBuf> {
    share_dirs("drivers")
        .into_iter()
        .map(|dir| dir.join("README.md"))
        .chain(checkouts().map(|root| root.join("drivers/README.md")))
        .find(|path| path.is_file())
}

/// The checkout of pie `exe` lies under, told by this crate in it.
fn checkout_above(exe: &Path) -> Option<&Path> {
    exe.ancestors()
        .skip(1)
        .find(|dir| dir.join("crates/daemon/Cargo.toml").is_file())
}

/// Where an optional language runtime component (`python.wasm`,
/// `javascript.wasm`) is looked for: [`share_dirs`] of `languages`, then
/// `<exe_dir>/languages`.
#[must_use]
pub fn languages_dirs() -> Vec<PathBuf> {
    let mut dirs = share_dirs("languages");
    if let Ok(exe) = std::env::current_exe() {
        let real = std::fs::canonicalize(&exe).ok();
        for exe in std::iter::once(exe).chain(real) {
            if let Some(sibling) = exe.parent().map(|dir| dir.join("languages"))
                && !dirs.contains(&sibling)
            {
                dirs.push(sibling);
            }
        }
    }
    dirs
}

/// Whether `spec` is a path to a component (one with a `/` or `\\`) and
/// not a stock one's name: `./mine.wasm` is a file, `mine.wasm` a stock
/// driver and `mine` a stock policy.
#[must_use]
pub fn names_a_path(spec: &str) -> bool {
    spec.contains('/') || spec.contains('\\')
}

/// The component `spec` names among `share/pie/<kind>`'s, and the file it was
/// read from: a path ([`names_a_path`]) is that file; anything else is a
/// stock one, read from the first of [`share_dirs`] holding the file `file`.
/// `what` is what an error calls it. `NotFound` where no such file is,
/// naming the places looked; the read's own error where one is there and
/// cannot be read.
fn component(
    kind: &str,
    what: &str,
    spec: &str,
    file: &str,
) -> std::io::Result<(PathBuf, Vec<u8>)> {
    let candidates: Vec<PathBuf> = if names_a_path(spec) {
        vec![PathBuf::from(spec)]
    } else {
        share_dirs(kind)
            .into_iter()
            .map(|dir| dir.join(file))
            .collect()
    };
    for path in &candidates {
        match std::fs::read(path) {
            Ok(bytes) => return Ok((path.clone(), bytes)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                return Err(std::io::Error::new(
                    e.kind(),
                    format!("{what} `{spec}`: {}: {e}", path.display()),
                ));
            }
        }
    }
    let searched = candidates
        .iter()
        .map(|p| p.display().to_string())
        .collect::<Vec<_>>()
        .join(", ");
    let hint = if names_a_path(spec) {
        String::new()
    } else {
        format!(
            " (in a checkout, `scripts/build-{kind}.sh <dir>` fills one; a {what} of your own is named by its path, `./<name>.wasm`)"
        )
    };
    Err(std::io::Error::new(
        std::io::ErrorKind::NotFound,
        format!("no {what} `{spec}`: none of {searched}{hint}"),
    ))
}

/// The policy `spec` names: a path ([`names_a_path`]), or a stock policy's name
/// (`share/pie/policies/<name>.wasm`, as [`share_dirs`] finds it).
pub fn policy_component(spec: &str) -> std::io::Result<Vec<u8>> {
    component("policies", "policy", spec, &format!("{spec}.wasm")).map(|(_, bytes)| bytes)
}

/// The driver `spec` names, and the file it was read from: a path
/// ([`names_a_path`]), or a stock driver's file exactly
/// (`share/pie/drivers/<name>.wasm`, as [`share_dirs`] finds it). A name
/// without its `.wasm` is refused.
pub fn driver_component(spec: &str) -> std::io::Result<(PathBuf, Vec<u8>)> {
    if !names_a_path(spec) && !spec.ends_with(".wasm") {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("driver `{spec}`: a driver is named by its file, `{spec}.wasm`"),
        ));
    }
    component("drivers", "driver", spec, spec)
}

/// The runtime's own inferlet `name` (`share/pie/inferlets/<name>.wasm`, as
/// [`share_dirs`] finds it), and the file it was read from.
pub fn inferlet_component(name: &str) -> std::io::Result<(PathBuf, Vec<u8>)> {
    component("inferlets", "inferlet", name, &format!("{name}.wasm"))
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
    fn a_kind_is_looked_for_beside_the_executable_then_in_the_checkout() {
        let exe = std::env::current_exe().unwrap();
        let prefix = exe.parent().and_then(Path::parent).unwrap();
        for kind in ["models", "drivers", "inferlets", "policies", "languages"] {
            let dirs = share_dirs(kind);
            assert_eq!(dirs[0], prefix.join("share").join("pie").join(kind));
        }
        #[cfg(debug_assertions)]
        assert!(
            share_dirs("models")
                .iter()
                .any(|dir| dir.join("lib/nn.poem").is_file())
        );
        #[cfg(debug_assertions)]
        assert!(drivers_readme().is_some_and(|readme| readme.ends_with("README.md")));
        let why = driver_component("no-such-driver").unwrap_err().to_string();
        assert!(why.contains("`no-such-driver.wasm`"), "{why}");
        let why = driver_component("no-such-driver.wasm")
            .unwrap_err()
            .to_string();
        assert!(why.contains("no driver `no-such-driver.wasm`"), "{why}");
        assert!(why.contains("scripts/build-drivers.sh"), "{why}");
        let why = inferlet_component("no-such").unwrap_err().to_string();
        assert!(why.contains("scripts/build-inferlets.sh"), "{why}");
    }

    #[test]
    fn an_executable_under_a_checkout_finds_it_and_an_installed_one_none() {
        let root = tempfile::tempdir().unwrap();
        let checkout = root.path().join("pie");
        std::fs::create_dir_all(checkout.join("crates/daemon")).unwrap();
        std::fs::write(checkout.join("crates/daemon/Cargo.toml"), "").unwrap();
        for exe in ["target/release/pie-server", "target/x/dist/pie-server"] {
            assert_eq!(checkout_above(&checkout.join(exe)), Some(&*checkout));
        }
        assert_eq!(checkout_above(&root.path().join("bin/pie-server")), None);
    }

    #[test]
    fn a_policy_path_is_read_and_a_missing_name_says_where_it_looked() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("mine.wasm");
        std::fs::write(&file, b"\0asm").unwrap();
        assert_eq!(policy_component(file.to_str().unwrap()).unwrap(), b"\0asm");
        assert_eq!(
            driver_component(file.to_str().unwrap()).unwrap(),
            (file, b"\0asm".to_vec())
        );
        // A path is that file alone.
        let gone = dir.path().join("gone.wasm");
        let why = driver_component(gone.to_str().unwrap()).unwrap_err();
        assert_eq!(why.kind(), std::io::ErrorKind::NotFound);
        assert!(!why.to_string().contains("share"), "{why}");
        let why = policy_component("no-such-policy").unwrap_err().to_string();
        assert!(
            why.contains("share/pie/policies") || why.contains("share\\pie\\policies"),
            "{why}"
        );
        assert!(why.contains("no-such-policy.wasm"), "{why}");
    }
}
