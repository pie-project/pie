//! Layer 0: Engine-owned Cerebras WSE Reference Floor (`--no-kernels`).
//!
//! Cerebras lowers traces AOT into spatial wafer programs; when `--no-kernels`
//! is enabled, custom fusion specs remain empty (`FUSIONS = []`) and spatial
//! lowering runs strictly through the unoptimized reference floor.

/// Returns `true` when `--no-kernels` / `PIE_NO_KERNELS=1` Reference Floor mode
/// is active for Cerebras lowering.
#[must_use]
pub fn active() -> bool {
    poem_compiler::kernels::reference_floor_enabled()
}
