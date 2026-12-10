//! Which model a piece of state belongs to, and how it was computed.

use serde::{Deserialize, Serialize};

use crate::key::{Hash256, cache_domain};

/// The model, independent of how it is served: not its quantization, its
/// tensor parallelism, its page size or its engine. Two workers whose
/// identities are equal compute state with the same meaning.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ModelIdentity {
    /// The package's model id, such as `qwen-3.5-0.8b`.
    pub model: String,
    /// Which weights. Until artifacts carry a digest of their source weights
    /// this is the package's model id: two workers of one model agree, and
    /// nothing yet tells a fine-tune apart from its base.
    pub weights: String,
    /// A digest of the tokenizer's objects: a different tokenizer gives the
    /// same text different tokens, and so different keys.
    pub tokenizer: String,
}

impl ModelIdentity {
    /// The domain every content key of this model is derived under.
    pub fn domain(&self) -> Hash256 {
        cache_domain(&self.seed())
    }

    fn seed(&self) -> Vec<u8> {
        let mut seed = Vec::new();
        for part in [&self.model, &self.weights, &self.tokenizer] {
            seed.extend_from_slice(&(part.len() as u64).to_le_bytes());
            seed.extend_from_slice(part.as_bytes());
        }
        seed
    }
}

/// How state was computed: by which engine, from which weight variant, into
/// which KV dtype. Same-class state is interchangeable bit for bit; other
/// classes are close, and using them is a policy's grant.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct NumericsClass {
    /// `cuda`, `metal`, `vulkan`, `wgpu`, `xla`, `cpu`.
    pub engine: String,
    /// The served variant of the weights, such as `bf16` or `q4`.
    pub weights: String,
    /// The KV cache's element type, such as `bf16` or `fp8-e4m3`.
    pub kv: String,
    /// Optional digest of the active `.piepack` / `Cover` schedule so strict
    /// deterministic prefix lookups distinguish different kernel realizations
    /// without blocking physical wire transfers ([`crate::ShardLayout`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cover_fingerprint: Option<String>,
}

impl NumericsClass {
    /// Whether two workers share the same physical KV wire class
    /// (`engine`, `weights`, `kv`) regardless of their active `.piepack` /
    /// `Cover` schedule (`cover_fingerprint`). Disaggregated Prefill/Decode
    /// workers with different kernel schedules remain wire-compatible while
    /// strict equality (`==`) still distinguishes `cover_fingerprint` for
    /// bit-exact deterministic prefix lookups.
    #[must_use]
    pub fn wire_compatible(&self, other: &Self) -> bool {
        self.engine == other.engine && self.weights == other.weights && self.kv == other.kv
    }
}

impl std::fmt::Display for NumericsClass {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.cover_fingerprint {
            Some(fp) => write!(f, "{}/{}/kv-{}/{fp}", self.engine, self.weights, self.kv),
            None => write!(f, "{}/{}/kv-{}", self.engine, self.weights, self.kv),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity(model: &str, weights: &str) -> ModelIdentity {
        ModelIdentity {
            model: model.into(),
            weights: weights.into(),
            tokenizer: "t".into(),
        }
    }

    #[test]
    fn every_part_of_the_identity_moves_the_domain() {
        let base = identity("m", "w").domain();
        assert_ne!(base, identity("m", "w2").domain());
        assert_ne!(base, identity("m2", "w").domain());
        // Length-prefixed: moving bytes between parts is a different seed.
        assert_ne!(identity("ab", "c").domain(), identity("a", "bc").domain());
    }

    #[test]
    fn cover_fingerprint_splits_strict_class_but_preserves_wire_compatibility() {
        let prefill = NumericsClass {
            engine: "cuda".into(),
            weights: "bf16".into(),
            kv: "bf16".into(),
            cover_fingerprint: Some("pack-v1".into()),
        };
        let decode = NumericsClass {
            engine: "cuda".into(),
            weights: "bf16".into(),
            kv: "bf16".into(),
            cover_fingerprint: Some("pack-v2".into()),
        };
        let other_kv = NumericsClass {
            engine: "cuda".into(),
            weights: "bf16".into(),
            kv: "fp8-e4m3".into(),
            cover_fingerprint: Some("pack-v1".into()),
        };
        assert_ne!(prefill, decode);
        assert!(prefill.wire_compatible(&decode));
        assert!(!prefill.wire_compatible(&other_kv));
    }
}
