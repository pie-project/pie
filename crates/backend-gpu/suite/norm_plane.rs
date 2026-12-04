//! Which of a trace's planes a seeded fixture fills as a norm's scale (near
//! one) rather than as a weight (near zero). A norm's plane is named by its
//! module (`final_norm`), by the poem's weight leaf (`final_norm.w`), or by a
//! checkpoint's (`final_norm.weight`): a test that knew only the first
//! seeded every renamed norm near zero, which leaves a model's logits a
//! fraction of their spread.
//!
//! One file for every backend's tests: each test binary that seeds a fixture
//! includes it by `#[path]`, as the shared GPU suite is included.

/// Whether `name` is a norm's scale plane.
#[must_use]
#[allow(dead_code)] // a binary that includes this file may seed no fixture under some features
pub fn is_norm_plane(name: &str) -> bool {
    let module = name
        .strip_suffix(".w")
        .or_else(|| name.strip_suffix(".weight"))
        .unwrap_or(name);
    module.ends_with("norm")
}

/// Whether `name` is a head's q or k norm (`q_norm`, `k_norm`, under any of
/// [`is_norm_plane`]'s leaves).
#[must_use]
#[allow(dead_code)] // only backend-cuda's joined projection scales its heads' norms
pub fn is_qk_norm_plane(name: &str) -> bool {
    let module = name
        .strip_suffix(".w")
        .or_else(|| name.strip_suffix(".weight"))
        .unwrap_or(name);
    module.ends_with("q_norm") || module.ends_with("k_norm")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_norm_plane_is_named_by_its_module_or_either_leaf() {
        for name in [
            "final_norm",
            "final_norm.w",
            "model.norm.weight",
            "layers.0.attn.q_norm.w",
            "layers.3.mixer_norm",
        ] {
            assert!(is_norm_plane(name), "{name}");
        }
        for name in [
            "layers.0.mlp.up",
            "layers.0.attn.q_proj.w",
            "final_norm.w.scales",
            "norm_proj.w",
        ] {
            assert!(!is_norm_plane(name), "{name}");
        }
        assert!(is_qk_norm_plane("layers.0.attn.k_norm.w"));
        assert!(is_qk_norm_plane("layers.0.attn.q_norm"));
        assert!(!is_qk_norm_plane("layers.0.mlp_norm.w"));
    }
}
