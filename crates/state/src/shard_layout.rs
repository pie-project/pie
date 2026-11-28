//! Per-shard heterogeneous state layout descriptors and composite numerics
//! classes for sharded P/D disaggregation and Pool nodes (Rev 7 §2.7).
//!
//! Covers full/windowed KV caches, MLA replicated latents, FP8/FP4 block-scaled
//! KV rows, and hybrid recurrent/SSM boundary state without pulling in any
//! compiler or engine crate dependencies.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::identity::NumericsClass;

/// Per-stage numerics class descriptor for heterogeneous pipeline-parallel
/// deployments (e.g., Stage 0 on CUDA bf16 + Stage 1 on Metal fp16).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CompositeNumericsClass {
    /// Ordered `(pp_stage, NumericsClass)` entries covering every stage of the pipeline.
    pub stage_classes: Vec<(u32, NumericsClass)>,
}

impl CompositeNumericsClass {
    /// Constructs a single-stage or homogeneous composite class.
    #[must_use]
    pub fn homogeneous(stages: u32, class: NumericsClass) -> Self {
        Self {
            stage_classes: (0..stages).map(|s| (s, class.clone())).collect(),
        }
    }

    /// True if every stage shares the exact same [`NumericsClass`].
    #[must_use]
    pub fn is_homogeneous(&self) -> bool {
        let Some((_, first)) = self.stage_classes.first() else {
            return true;
        };
        self.stage_classes.iter().all(|(_, c)| c == first)
    }

    /// Returns the [`NumericsClass`] for `stage`, if present.
    #[must_use]
    pub fn for_stage(&self, stage: u32) -> Option<&NumericsClass> {
        self.stage_classes
            .iter()
            .find_map(|(s, c)| (*s == stage).then_some(c))
    }
}

impl fmt::Display for CompositeNumericsClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, (stage, class)) in self.stage_classes.iter().enumerate() {
            if i > 0 {
                f.write_str("+")?;
            }
            write!(f, "s{stage}:{class}")?;
        }
        Ok(())
    }
}

/// Logical state category held by one model layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LayerKind {
    /// Standard full-context key/value attention cache.
    FullKv,
    /// Sliding-window key/value attention cache retaining the last `window` tokens.
    WindowedKv { window: u32 },
    /// Multi-head Latent Attention (MLA) compressed latent cache.
    Latent { latent_dim: u32 },
    /// Recurrent / SSM / DeltaNet / Conv fixed-size per-sequence state.
    Recurrent { state_bytes: u64 },
}

/// How a layer's heads are distributed across tensor-parallel shards.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HeadDistribution {
    /// Contiguous slice `[head_start .. head_start + head_count)` of `total_heads`.
    HeadSharded {
        total_heads: u32,
        head_start: u32,
        head_count: u32,
    },
    /// Identical copy on every TP rank within the stage (MLA latent or GQA with `tp > kv_heads`).
    Replicated,
}

impl HeadDistribution {
    /// Number of heads physically stored on this shard for this layer.
    #[must_use]
    pub const fn local_heads(self) -> u32 {
        match self {
            HeadDistribution::HeadSharded { head_count, .. } => head_count,
            HeadDistribution::Replicated => 1,
        }
    }
}

/// Intra-page axis order for KV tensor storage.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PageAxisOrder {
    /// `[token, head, dim]` (token-major).
    #[default]
    Nhd,
    /// `[head, token, dim]` (head-major).
    Hnd,
}

/// Block-scaled quantized KV row format (1-to-1 mirror of `poem_ir::KvRows`
/// keeping `crates/state` a zero-compiler-dependency leaf crate).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BlockScaleFormat {
    /// DeepSeek V4 (`fp8_ds_mla`): 576 data bytes + 8 scale bytes per position.
    V4,
    /// V4.1 window (`mx8`): 512 data bytes + 16 scale bytes per position.
    Mx8,
    /// V4.1 compressed (`nv4`): 256 data bytes + 32 scale bytes per position.
    Nv4,
    /// V4.1 FP4 index keys: 64 data bytes + 4 scale bytes per position.
    Fp4Keys,
    /// Standard FP8 e4m3 latent rows of `width` columns with unit scale.
    Fp8 { width: u32 },
}

impl BlockScaleFormat {
    #[must_use]
    pub const fn data_bytes(self) -> u64 {
        match self {
            Self::V4 => 576,
            Self::Mx8 => 512,
            Self::Nv4 => 256,
            Self::Fp4Keys => 64,
            Self::Fp8 { width } => width as u64,
        }
    }

    #[must_use]
    pub const fn scale_bytes(self) -> u64 {
        match self {
            Self::V4 => 8,
            Self::Mx8 => 16,
            Self::Nv4 => 32,
            Self::Fp4Keys => 4,
            Self::Fp8 { .. } => 0,
        }
    }

    #[must_use]
    pub const fn row_bytes(self) -> u64 {
        self.data_bytes() + self.scale_bytes()
    }
}

/// Per-element storage encoding of a KV/latent layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ElementEncoding {
    /// Uniform dense elements of `dtype_bits` bits per scalar (e.g., 16 for BF16/FP16, 8 for FP8).
    Dense { dtype_bits: u32 },
    /// Quantized block-scaled rows (data + per-block scale factors).
    BlockScaled(BlockScaleFormat),
}

/// Hybrid P/D boundary snapshot (Mamba/GDN recurrent state + sliding-window rings)
/// attached alongside KV pages at a prefill boundary (Rev 7 §4.1).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HybridBoundarySnapshot {
    /// Serialized recurrent layer state bytes (`layer_idx`, raw state slab).
    #[serde(default)]
    pub recurrent: Vec<(u32, Vec<u8>)>,
    /// Serialized sliding-window ring snapshots (`layer_idx`, raw window ring).
    #[serde(default)]
    pub windowed: Vec<(u32, Vec<u8>)>,
}

impl HybridBoundarySnapshot {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.recurrent.is_empty() && self.windowed.is_empty()
    }

    #[must_use]
    pub fn total_bytes(&self) -> usize {
        self.recurrent
            .iter()
            .chain(&self.windowed)
            .map(|(_, bytes)| bytes.len())
            .sum()
    }
}

/// Storage layout of one model layer owned by a shard.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct LayerLayout {
    pub layer: u32,
    pub kind: LayerKind,
    /// Number of planes (`2` for K+V, `1` for MLA Latent, `0` for pure Recurrent).
    pub planes: u32,
    pub heads: HeadDistribution,
    pub head_dim: u32,
    pub axis_order: PageAxisOrder,
    pub encoding: ElementEncoding,
}

impl LayerLayout {
    /// Bytes consumed by one page of `page_tokens` positions for this layer
    /// (returns `0` for fixed-size [`LayerKind::Recurrent`] layers whose state
    /// lives outside paged KV).
    #[must_use]
    pub fn page_bytes(&self, page_tokens: u32) -> u64 {
        if matches!(self.kind, LayerKind::Recurrent { .. }) {
            return 0;
        }
        match self.encoding {
            ElementEncoding::Dense { dtype_bits } => {
                let elements = u64::from(self.planes)
                    * u64::from(self.heads.local_heads())
                    * u64::from(self.head_dim)
                    * u64::from(page_tokens);
                (elements * u64::from(dtype_bits)).div_ceil(8)
            }
            ElementEncoding::BlockScaled(fmt) => {
                u64::from(self.planes)
                    * u64::from(self.heads.local_heads())
                    * u64::from(page_tokens)
                    * fmt.row_bytes()
            }
        }
    }
}

/// Boundary state descriptor for hybrid models combining recurrent/SSM layers
/// and/or sliding-window attention layers (transferred once at P/D handoff).
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HybridBoundaryLayout {
    /// Global layer indices holding fixed-size recurrent/SSM state.
    pub recurrent_layers: Vec<u32>,
    /// Global `(layer, window_tokens)` entries for sliding-window KV layers.
    pub windowed_layers: Vec<(u32, u32)>,
    /// Total bytes of recurrent boundary state across `recurrent_layers` on this shard.
    pub recurrent_state_bytes: u64,
}

/// Complete immutable description of the state layout held by one shard
/// (published in `ShardFacts` during `Open` and used by `state::reshard::plan`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ShardLayout {
    /// Unique shard identifier within a replica or Pool group.
    pub shard_id: u32,
    /// Pipeline stage index (`0..pp_size`).
    pub pp_stage: u32,
    /// Tensor-parallel rank within `pp_stage` (`0..tp_size`).
    pub tp_rank: u32,
    /// Tensor-parallel degree of `pp_stage`.
    pub tp_size: u32,
    /// Tokens per KV page.
    pub page_tokens: u32,
    /// Ordered layer layouts owned by this shard.
    pub layers: Vec<LayerLayout>,
    /// Optional hybrid recurrent/windowed boundary state descriptor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hybrid_boundary: Option<HybridBoundaryLayout>,
}

impl ShardLayout {
    /// Inclusive `(min_layer, max_layer)` span owned by this shard, if non-empty.
    #[must_use]
    pub fn layer_range(&self) -> Option<(u32, u32)> {
        let mut iter = self.layers.iter().map(|l| l.layer);
        let first = iter.next()?;
        let (min, max) = iter.fold((first, first), |(lo, hi), l| (lo.min(l), hi.max(l)));
        Some((min, max))
    }

    /// Total paged KV bytes per page across all layers owned by this shard.
    #[must_use]
    pub fn page_bytes(&self) -> u64 {
        self.layers
            .iter()
            .map(|l| l.page_bytes(self.page_tokens))
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn composite_numerics_class_tracks_heterogeneous_stages() {
        let cuda = NumericsClass {
            engine: "cuda".into(),
            weights: "bf16".into(),
            kv: "bf16".into(),
        };
        let metal = NumericsClass {
            engine: "metal".into(),
            weights: "bf16".into(),
            kv: "bf16".into(),
        };
        let homo = CompositeNumericsClass::homogeneous(2, cuda.clone());
        assert!(homo.is_homogeneous());
        assert_eq!(homo.for_stage(1), Some(&cuda));

        let hetero = CompositeNumericsClass {
            stage_classes: vec![(0, cuda), (1, metal)],
        };
        assert!(!hetero.is_homogeneous());
        assert_eq!(
            hetero.to_string(),
            "s0:cuda/bf16/kv-bf16+s1:metal/bf16/kv-bf16"
        );
    }

    #[test]
    fn block_scaled_and_dense_page_bytes_match_spec() {
        let dense = LayerLayout {
            layer: 0,
            kind: LayerKind::FullKv,
            planes: 2,
            heads: HeadDistribution::HeadSharded {
                total_heads: 8,
                head_start: 0,
                head_count: 4,
            },
            head_dim: 128,
            axis_order: PageAxisOrder::Nhd,
            encoding: ElementEncoding::Dense { dtype_bits: 16 },
        };
        // 2 planes * 4 heads * 128 dim * 16 tokens * 2 bytes = 32768
        assert_eq!(dense.page_bytes(16), 32_768);

        let mla = LayerLayout {
            layer: 1,
            kind: LayerKind::Latent { latent_dim: 576 },
            planes: 1,
            heads: HeadDistribution::Replicated,
            head_dim: 576,
            axis_order: PageAxisOrder::Nhd,
            encoding: ElementEncoding::BlockScaled(BlockScaleFormat::V4),
        };
        // 1 plane * 1 * 16 tokens * (576 + 8) bytes = 9344
        assert_eq!(mla.page_bytes(16), 16 * 584);
    }
}
