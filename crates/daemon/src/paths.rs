//! Standard `$PIE_HOME` directory layout shared across local Pie binaries and tools.

use std::path::PathBuf;

#[must_use]
pub fn pie_home() -> PathBuf {
    if let Ok(dir) = std::env::var("PIE_HOME")
        && !dir.trim().is_empty()
    {
        return PathBuf::from(dir);
    }
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".pie")
}

#[must_use]
pub fn pie_home_file(name: &str) -> PathBuf {
    pie_home().join(name)
}

/// Where model packages live (`$PIE_HOME/models`), seeded from what the binary embeds.
#[must_use]
pub fn models_dir() -> PathBuf {
    pie_home().join("models")
}

/// Where imported `.zt` artifacts live (`$PIE_HOME/artifacts/<model>/<slug>.<deployment>.<backend>.zt`).
#[must_use]
pub fn artifacts_dir() -> PathBuf {
    pie_home().join("artifacts")
}

/// Where installed inferlets live (`$PIE_HOME/inferlets/<name>/<version>.{wasm,py,js}`).
#[must_use]
pub fn inferlets_dir() -> PathBuf {
    pie_home().join("inferlets")
}

/// Where language runtime components live (`$PIE_HOME/languages/<language>.wasm`).
#[must_use]
pub fn languages_dir() -> PathBuf {
    pie_home().join("languages")
}
