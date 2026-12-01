//! Engine-owned on-disk compiled kernel cache directory (`$PIE_CACHE/cubins` or
//! `code_objects` on ROCm).

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Subdirectory name for compiled CUDA cubins.
pub const CUBINS: &str = "cubins";

/// Subdirectory name for compiled ROCm/HIP code objects.
pub const CODE_OBJECTS: &str = "code_objects";

static ROOT: OnceLock<Option<PathBuf>> = OnceLock::new();

/// Installs the process-wide cache root directory.
///
/// While `crates/kernels-{cuda,rocm}` remain present during Phases K0a–K3,
/// also forwards to their cache root so both legacy and engine-owned JIT
/// caches share the same on-disk directory.
pub fn install(root: Option<&Path>) {
    let _ = ROOT.set(root.map(Path::to_path_buf));
    crate::kernels_cuda::disk::install(root);
}

/// Resolves a named subdirectory inside the installed cache root.
#[must_use]
pub fn dir(name: &str) -> Option<PathBuf> {
    ROOT.get()?.as_ref().map(|root| root.join(name))
}
