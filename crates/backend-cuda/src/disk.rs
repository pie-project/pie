//! Where compiled code is kept on disk, under the kernel modules' one root
//! (`kernels_cuda::disk`).

use std::path::PathBuf;

pub use crate::kernels_cuda::disk::{dir, install};

/// The directory of compiled CUDA cubins.
pub const CUBINS: &str = "cubins";

/// The directory of the guests' compiled ROCm code objects.
pub const CODE_OBJECTS: &str = "code_objects";

/// The installed cache root.
#[must_use]
pub fn root() -> Option<PathBuf> {
    dir("")
}
