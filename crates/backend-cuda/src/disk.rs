//! Engine-owned on-disk compiled kernel cache directory (`$PIE_CACHE/cubins` or
//! `code_objects` on ROCm).

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Subdirectory name for compiled CUDA cubins.
pub const CUBINS: &str = "cubins";

/// Subdirectory name for compiled ROCm/HIP code objects.
pub const CODE_OBJECTS: &str = "code_objects";

static ROOT: OnceLock<Option<PathBuf>> = OnceLock::new();

/// Installs the process-wide cache root directory, and the kernel modules'
/// (`kernels_cuda::disk`) with it, so both JIT caches share one directory.
pub fn install(root: Option<&Path>) {
    let _ = ROOT.set(root.map(Path::to_path_buf));
    crate::kernels_cuda::disk::install(root);
}

/// The installed cache root.
#[must_use]
pub fn root() -> Option<PathBuf> {
    ROOT.get()?.clone()
}

/// Resolves a named subdirectory inside the installed cache root.
#[must_use]
pub fn dir(name: &str) -> Option<PathBuf> {
    ROOT.get()?.as_ref().map(|root| root.join(name))
}
