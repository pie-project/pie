//! Stateless default OS cache and executable-adjacent asset discovery paths.
//!
//! Pie maintains no `~/.pie` home directory and reads no `PIE_HOME` environment
//! variable. Disposable derived caches live under the OS cache directory
//! (`~/Library/Caches/pie` on macOS, `~/.cache/pie` on Linux,
//! `%LOCALAPPDATA%\pie` on Windows) unless overridden in `config.toml`.

use std::path::PathBuf;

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
}
