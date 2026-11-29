//! Deterministic topology-aware KV and hybrid-state resharding planner
//! (`state::reshard::plan`, Rev 7 §2.7).
//!
//! Computes the exact zero-coordinator-copy `Shard -> Shard` / `Shard -> Pool`
//! transfer schedule between arbitrary source and destination `ShardLayout` sets:
//! - Symmetric and asymmetric TP (`TP=4 -> TP=2`, `TP=2 -> TP=4`, `TP=4 -> TP=1`)
//! - Symmetric and asymmetric PP (`PP=1 -> PP=2`, `PP=2 -> PP=1`, `PP=4 -> PP=2`)
//! - MLA / `Replicated` deduplication (exactly one source shard transfers to each
//!   destination shard — zero redundant bandwidth)
//! - Block-scaled FP8/FP4 KV and NHD <-> HND axis transpose flagging
//! - Hybrid `Recurrent` + `WindowedKv` boundary state transfers

use std::collections::{BTreeMap, HashSet};
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::shard_layout::{ElementEncoding, HeadDistribution, LayerKind, LayerLayout, ShardLayout};

/// Planning error when source and destination shard topologies are incompatible
/// or incomplete.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReshardError {
    EmptySource,
    EmptyDestination,
    DuplicateShardId {
        side: String,
        shard_id: u32,
    },
    PageTokensMismatch {
        src: u32,
        dst: u32,
    },
    MissingLayer {
        layer: u32,
    },
    IncompatibleLayer {
        layer: u32,
        reason: String,
    },
    IncompleteHeadCoverage {
        layer: u32,
        dst_shard: u32,
        missing_head: u32,
    },
}

impl fmt::Display for ReshardError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ReshardError::EmptySource => f.write_str("source shard list is empty"),
            ReshardError::EmptyDestination => f.write_str("destination shard list is empty"),
            ReshardError::DuplicateShardId { side, shard_id } => {
                write!(f, "duplicate {side} shard_id {shard_id}")
            }
            ReshardError::PageTokensMismatch { src, dst } => {
                write!(f, "page_tokens mismatch: source {src} vs destination {dst}")
            }
            ReshardError::MissingLayer { layer } => {
                write!(f, "no source shard owns layer {layer}")
            }
            ReshardError::IncompatibleLayer { layer, reason } => {
                write!(f, "incompatible layout on layer {layer}: {reason}")
            }
            ReshardError::IncompleteHeadCoverage {
                layer,
                dst_shard,
                missing_head,
            } => write!(
                f,
                "layer {layer} head {missing_head} required by destination shard {dst_shard} is not covered by any source shard"
            ),
        }
    }
}

impl std::error::Error for ReshardError {}

/// One direct `src_shard -> dst_shard` paged KV / latent transfer operation.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TransferOp {
    pub src_shard: u32,
    pub dst_shard: u32,
    pub layer: u32,
    /// Starting local head index on `src_shard` (`0` for `replicated`).
    pub src_head_offset: u32,
    /// Starting local head index on `dst_shard` (`0` for `replicated`).
    pub dst_head_offset: u32,
    /// Number of contiguous heads transferred (`1` for `replicated`).
    pub head_count: u32,
    /// True when the layer is `HeadDistribution::Replicated` (MLA / replicated GQA).
    pub replicated: bool,
    /// True when `src.axis_order != dst.axis_order` (receiver/sender transposes NHD <-> HND).
    pub transpose_axes: bool,
    pub encoding: ElementEncoding,
}

/// One direct `src_shard -> dst_shard` fixed-size recurrent boundary transfer.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HybridTransferOp {
    pub src_shard: u32,
    pub dst_shard: u32,
    pub layer: u32,
    pub state_bytes: u64,
}

/// Complete deterministic direct transfer plan from `src_shards` to `dst_shards`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReshardPlan {
    pub ops: Vec<TransferOp>,
    pub hybrid_ops: Vec<HybridTransferOp>,
}

impl ReshardPlan {
    /// True if every paged transfer is a direct 1-to-1 copy with no axis transpose,
    /// no head offset re-slicing, and no 1-to-many / many-to-1 shard fan-out/fan-in.
    #[must_use]
    pub fn is_one_to_one_direct(&self) -> bool {
        if self
            .ops
            .iter()
            .any(|op| op.transpose_axes || op.src_head_offset != 0 || op.dst_head_offset != 0)
        {
            return false;
        }
        let mut seen_dst = HashSet::new();
        let mut seen_src = HashSet::new();
        for op in &self.ops {
            if !seen_dst.insert((op.dst_shard, op.layer))
                || !seen_src.insert((op.src_shard, op.layer))
            {
                return false;
            }
        }
        true
    }
}

fn validate_shard_set(side: &str, shards: &[ShardLayout]) -> Result<u32, ReshardError> {
    let mut ids = HashSet::new();
    let mut page_tokens: Option<u32> = None;
    for shard in shards {
        if !ids.insert(shard.shard_id) {
            return Err(ReshardError::DuplicateShardId {
                side: side.to_string(),
                shard_id: shard.shard_id,
            });
        }
        if let Some(prev) = page_tokens {
            if prev != shard.page_tokens {
                return Err(ReshardError::PageTokensMismatch {
                    src: prev,
                    dst: shard.page_tokens,
                });
            }
        } else {
            page_tokens = Some(shard.page_tokens);
        }
    }
    Ok(page_tokens.unwrap_or(0))
}

fn check_layer_compat(src: &LayerLayout, dst: &LayerLayout) -> Result<(), ReshardError> {
    if src.kind != dst.kind {
        return Err(ReshardError::IncompatibleLayer {
            layer: dst.layer,
            reason: format!("kind {:?} vs {:?}", src.kind, dst.kind),
        });
    }
    if src.planes != dst.planes {
        return Err(ReshardError::IncompatibleLayer {
            layer: dst.layer,
            reason: format!("planes {} vs {}", src.planes, dst.planes),
        });
    }
    if src.head_dim != dst.head_dim {
        return Err(ReshardError::IncompatibleLayer {
            layer: dst.layer,
            reason: format!("head_dim {} vs {}", src.head_dim, dst.head_dim),
        });
    }
    if src.encoding != dst.encoding {
        return Err(ReshardError::IncompatibleLayer {
            layer: dst.layer,
            reason: format!("encoding {:?} vs {:?}", src.encoding, dst.encoding),
        });
    }
    Ok(())
}

/// Plans direct `Shard -> Shard` / `Shard -> Pool` state transfers from
/// `src_shards` to `dst_shards`.
pub fn plan(src_shards: &[ShardLayout], dst_shards: &[ShardLayout]) -> Result<ReshardPlan, ReshardError> {
    if src_shards.is_empty() {
        return Err(ReshardError::EmptySource);
    }
    if dst_shards.is_empty() {
        return Err(ReshardError::EmptyDestination);
    }
    let src_pt = validate_shard_set("source", src_shards)?;
    let dst_pt = validate_shard_set("destination", dst_shards)?;
    if src_pt != dst_pt {
        return Err(ReshardError::PageTokensMismatch {
            src: src_pt,
            dst: dst_pt,
        });
    }

    // Index source layers by global layer id, ordered deterministically by shard_id.
    let mut src_by_layer: BTreeMap<u32, Vec<(&ShardLayout, &LayerLayout)>> = BTreeMap::new();
    for shard in src_shards {
        for layer in &shard.layers {
            src_by_layer.entry(layer.layer).or_default().push((shard, layer));
        }
    }
    for entries in src_by_layer.values_mut() {
        entries.sort_by_key(|(shard, _)| shard.shard_id);
    }

    let mut dst_sorted: Vec<&ShardLayout> = dst_shards.iter().collect();
    dst_sorted.sort_by_key(|s| s.shard_id);

    let mut ops = Vec::new();
    let mut hybrid_ops = Vec::new();

    for dst_shard in dst_sorted {
        let mut dst_layers: Vec<&LayerLayout> = dst_shard.layers.iter().collect();
        dst_layers.sort_by_key(|l| l.layer);

        for dst_layer in dst_layers {
            let Some(candidates) = src_by_layer.get(&dst_layer.layer) else {
                return Err(ReshardError::MissingLayer {
                    layer: dst_layer.layer,
                });
            };

            if let LayerKind::Recurrent { state_bytes } = dst_layer.kind {
                // Pick one deterministic source shard for recurrent boundary state
                // (load-balanced by dst tp_rank modulo source count).
                let chosen_idx = (dst_shard.tp_rank as usize) % candidates.len();
                let (src_shard, src_layer) = candidates[chosen_idx];
                check_layer_compat(src_layer, dst_layer)?;
                hybrid_ops.push(HybridTransferOp {
                    src_shard: src_shard.shard_id,
                    dst_shard: dst_shard.shard_id,
                    layer: dst_layer.layer,
                    state_bytes,
                });
                continue;
            }

            match dst_layer.heads {
                HeadDistribution::Replicated => {
                    // MLA / replicated layer: deduplicate so each destination shard
                    // pulls from exactly ONE source shard (round-robin by dst tp_rank
                    // to spread egress bandwidth across source TP ranks).
                    let chosen_idx = (dst_shard.tp_rank as usize) % candidates.len();
                    let (src_shard, src_layer) = candidates[chosen_idx];
                    check_layer_compat(src_layer, dst_layer)?;
                    if !matches!(src_layer.heads, HeadDistribution::Replicated) {
                        return Err(ReshardError::IncompatibleLayer {
                            layer: dst_layer.layer,
                            reason: "cannot transfer HeadSharded source into Replicated destination"
                                .into(),
                        });
                    }
                    ops.push(TransferOp {
                        src_shard: src_shard.shard_id,
                        dst_shard: dst_shard.shard_id,
                        layer: dst_layer.layer,
                        src_head_offset: 0,
                        dst_head_offset: 0,
                        head_count: 1,
                        replicated: true,
                        transpose_axes: src_layer.axis_order != dst_layer.axis_order,
                        encoding: dst_layer.encoding,
                    });
                }
                HeadDistribution::HeadSharded {
                    total_heads: dst_total,
                    head_start: dst_start,
                    head_count: dst_count,
                } => {
                    // Validate compatibility of all source candidates for this layer once.
                    for &(_, src_layer) in candidates {
                        check_layer_compat(src_layer, dst_layer)?;
                        if let HeadDistribution::HeadSharded {
                            total_heads: src_total,
                            ..
                        } = src_layer.heads
                            && src_total != dst_total
                        {
                            return Err(ReshardError::IncompatibleLayer {
                                layer: dst_layer.layer,
                                reason: format!("total_heads {src_total} vs {dst_total}"),
                            });
                        }
                    }

                    let dst_end = dst_start.saturating_add(dst_count);
                    let mut cursor = dst_start;

                    while cursor < dst_end {
                        // Collect all source shards covering `cursor` and load-balance
                        // across identical copies (e.g. replicated GQA when tp > kv_heads).
                        let mut matches: Vec<(&ShardLayout, &LayerLayout, u32, u32)> = Vec::new();
                        for &(src_shard, src_layer) in candidates {
                            match src_layer.heads {
                                HeadDistribution::HeadSharded {
                                    head_start: src_start,
                                    head_count: src_count,
                                    ..
                                } => {
                                    let src_end = src_start.saturating_add(src_count);
                                    if cursor >= src_start && cursor < src_end {
                                        let chunk = (dst_end.min(src_end)) - cursor;
                                        let src_offset = cursor - src_start;
                                        matches.push((src_shard, src_layer, src_offset, chunk));
                                    }
                                }
                                HeadDistribution::Replicated => {
                                    return Err(ReshardError::IncompatibleLayer {
                                        layer: dst_layer.layer,
                                        reason: "cannot transfer Replicated source into HeadSharded destination"
                                            .into(),
                                    });
                                }
                            }
                        }

                        if matches.is_empty() {
                            return Err(ReshardError::IncompleteHeadCoverage {
                                layer: dst_layer.layer,
                                dst_shard: dst_shard.shard_id,
                                missing_head: cursor,
                            });
                        }
                        // Prefer widest contiguous span, breaking ties by round-robin across dst tp_rank.
                        let max_chunk = matches.iter().map(|m| m.3).max().unwrap_or(0);
                        let best: Vec<_> = matches
                            .into_iter()
                            .filter(|m| m.3 == max_chunk)
                            .collect();
                        let (src_shard, src_layer, src_head_offset, chunk) =
                            best[(dst_shard.tp_rank as usize) % best.len()];

                        ops.push(TransferOp {
                            src_shard: src_shard.shard_id,
                            dst_shard: dst_shard.shard_id,
                            layer: dst_layer.layer,
                            src_head_offset,
                            dst_head_offset: cursor - dst_start,
                            head_count: chunk,
                            replicated: false,
                            transpose_axes: src_layer.axis_order != dst_layer.axis_order,
                            encoding: dst_layer.encoding,
                        });
                        cursor += chunk;
                    }
                }
            }
        }
    }

    Ok(ReshardPlan { ops, hybrid_ops })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shard_layout::{BlockScaleFormat, HybridBoundaryLayout, PageAxisOrder};

    fn dense_grid(
        pp: u32,
        tp: u32,
        total_layers: u32,
        total_heads: u32,
        axis_order: PageAxisOrder,
    ) -> Vec<ShardLayout> {
        let layers_per_stage = total_layers / pp;
        let heads_per_rank = total_heads / tp;
        let mut shards = Vec::new();
        let mut shard_id = 0u32;
        for stage in 0..pp {
            let l0 = stage * layers_per_stage;
            let l1 = l0 + layers_per_stage;
            for rank in 0..tp {
                let layers = (l0..l1)
                    .map(|layer| LayerLayout {
                        layer,
                        kind: LayerKind::FullKv,
                        planes: 2,
                        heads: HeadDistribution::HeadSharded {
                            total_heads,
                            head_start: rank * heads_per_rank,
                            head_count: heads_per_rank,
                        },
                        head_dim: 128,
                        axis_order,
                        encoding: ElementEncoding::Dense { dtype_bits: 16 },
                    })
                    .collect();
                shards.push(ShardLayout {
                    shard_id,
                    pp_stage: stage,
                    tp_rank: rank,
                    tp_size: tp,
                    page_tokens: 16,
                    layers,
                    hybrid_boundary: None,
                });
                shard_id += 1;
            }
        }
        shards
    }

    #[test]
    fn asymmetric_tp_4_to_2_and_2_to_4() {
        let src4 = dense_grid(1, 4, 2, 8, PageAxisOrder::Nhd);
        let dst2 = dense_grid(1, 2, 2, 8, PageAxisOrder::Nhd);

        // TP=4 -> TP=2: each dst shard gathers 2 heads from 2 src shards per layer (2*2*2 = 8 ops)
        let down = plan(&src4, &dst2).unwrap();
        assert_eq!(down.ops.len(), 8);
        assert!(!down.is_one_to_one_direct());
        assert_eq!(down.ops[0].src_shard, 0);
        assert_eq!(down.ops[0].dst_shard, 0);
        assert_eq!(down.ops[0].dst_head_offset, 0);
        assert_eq!(down.ops[0].head_count, 2);
        assert_eq!(down.ops[1].src_shard, 1);
        assert_eq!(down.ops[1].dst_shard, 0);
        assert_eq!(down.ops[1].dst_head_offset, 2);
        assert_eq!(down.ops[1].head_count, 2);

        // TP=2 -> TP=4: each dst shard slices 2 heads from 1 src shard per layer (4*2 = 8 ops, requires head slicing)
        let up = plan(&dst2, &src4).unwrap();
        assert_eq!(up.ops.len(), 8);
        assert!(!up.is_one_to_one_direct());
        // dst shard 1 gets heads [2..4) from src shard 0 at src_head_offset=2
        let dst1_l0 = up
            .ops
            .iter()
            .find(|op| op.dst_shard == 1 && op.layer == 0)
            .unwrap();
        assert_eq!(dst1_l0.src_shard, 0);
        assert_eq!(dst1_l0.src_head_offset, 2);
        assert_eq!(dst1_l0.dst_head_offset, 0);
        assert_eq!(dst1_l0.head_count, 2);
    }

    #[test]
    fn asymmetric_pp_and_tp_with_axis_transpose() {
        // Prefill: PP=2 x TP=2 (4 shards, 4 layers) NHD -> Decode: PP=1 x TP=4 (4 shards) HND
        let src = dense_grid(2, 2, 4, 8, PageAxisOrder::Nhd);
        let dst = dense_grid(1, 4, 4, 8, PageAxisOrder::Hnd);
        let p = plan(&src, &dst).unwrap();
        // 4 dst shards * 4 layers = 16 ops, all flagged transpose_axes = true
        assert_eq!(p.ops.len(), 16);
        assert!(p.ops.iter().all(|op| op.transpose_axes));
        assert!(!p.is_one_to_one_direct());
    }

    #[test]
    fn mla_replicated_deduplicates_to_single_source_per_dst() {
        let make_mla = |tp: u32| -> Vec<ShardLayout> {
            (0..tp)
                .map(|r| ShardLayout {
                    shard_id: r,
                    pp_stage: 0,
                    tp_rank: r,
                    tp_size: tp,
                    page_tokens: 16,
                    layers: vec![LayerLayout {
                        layer: 0,
                        kind: LayerKind::Latent { latent_dim: 576 },
                        planes: 1,
                        heads: HeadDistribution::Replicated,
                        head_dim: 576,
                        axis_order: PageAxisOrder::Nhd,
                        encoding: ElementEncoding::BlockScaled(BlockScaleFormat::V4),
                    }],
                    hybrid_boundary: None,
                })
                .collect()
        };
        let src = make_mla(4);
        let dst = make_mla(2);
        let p = plan(&src, &dst).unwrap();
        // Exactly 2 ops (one per dst shard), never 4*2=8!
        assert_eq!(p.ops.len(), 2);
        assert!(p.ops.iter().all(|op| op.replicated));
        assert_eq!(p.ops[0].src_shard, 0);
        assert_eq!(p.ops[0].dst_shard, 0);
        assert_eq!(p.ops[1].src_shard, 1);
        assert_eq!(p.ops[1].dst_shard, 1);
    }

    #[test]
    fn hybrid_recurrent_and_windowed_plan_transfers_both() {
        let make_hybrid = |shard_id: u32| ShardLayout {
            shard_id,
            pp_stage: 0,
            tp_rank: 0,
            tp_size: 1,
            page_tokens: 16,
            layers: vec![
                LayerLayout {
                    layer: 0,
                    kind: LayerKind::Recurrent {
                        state_bytes: 131_072,
                    },
                    planes: 0,
                    heads: HeadDistribution::Replicated,
                    head_dim: 0,
                    axis_order: PageAxisOrder::Nhd,
                    encoding: ElementEncoding::Dense { dtype_bits: 16 },
                },
                LayerLayout {
                    layer: 1,
                    kind: LayerKind::WindowedKv { window: 1024 },
                    planes: 2,
                    heads: HeadDistribution::HeadSharded {
                        total_heads: 4,
                        head_start: 0,
                        head_count: 4,
                    },
                    head_dim: 128,
                    axis_order: PageAxisOrder::Nhd,
                    encoding: ElementEncoding::Dense { dtype_bits: 16 },
                },
            ],
            hybrid_boundary: Some(HybridBoundaryLayout {
                recurrent_layers: vec![0],
                windowed_layers: vec![(1, 1024)],
                recurrent_state_bytes: 131_072,
            }),
        };

        let p = plan(&[make_hybrid(0)], &[make_hybrid(10)]).unwrap();
        assert_eq!(p.ops.len(), 1);
        assert_eq!(p.ops[0].layer, 1);
        assert_eq!(p.hybrid_ops.len(), 1);
        assert_eq!(
            p.hybrid_ops[0],
            HybridTransferOp {
                src_shard: 0,
                dst_shard: 10,
                layer: 0,
                state_bytes: 131_072,
            }
        );
    }

    #[test]
    fn rejects_mismatched_page_tokens_encoding_and_missing_heads() {
        let src = dense_grid(1, 2, 1, 8, PageAxisOrder::Nhd);
        let mut bad_pt = dense_grid(1, 2, 1, 8, PageAxisOrder::Nhd);
        bad_pt[0].page_tokens = 32;
        bad_pt[1].page_tokens = 32;
        assert!(matches!(
            plan(&src, &bad_pt),
            Err(ReshardError::PageTokensMismatch { src: 16, dst: 32 })
        ));

        let mut bad_enc = dense_grid(1, 2, 1, 8, PageAxisOrder::Nhd);
        bad_enc[0].layers[0].encoding = ElementEncoding::BlockScaled(BlockScaleFormat::Fp8 {
            width: 128,
        });
        assert!(matches!(
            plan(&src, &bad_enc),
            Err(ReshardError::IncompatibleLayer { layer: 0, .. })
        ));

        // Drop source shard 1 -> heads 4..8 missing
        let incomplete_src = vec![src[0].clone()];
        let dst = dense_grid(1, 1, 1, 8, PageAxisOrder::Nhd);
        assert!(matches!(
            plan(&incomplete_src, &dst),
            Err(ReshardError::IncompleteHeadCoverage {
                layer: 0,
                dst_shard: 0,
                missing_head: 4
            })
        ));
    }

    #[test]
    fn is_one_to_one_direct_is_false_for_tp_split_and_replicated_sources_load_balance() {
        let src_tp1 = dense_grid(1, 1, 2, 8, PageAxisOrder::Nhd);
        let dst_tp2 = dense_grid(1, 2, 2, 8, PageAxisOrder::Nhd);
        let split_plan = plan(&src_tp1, &dst_tp2).unwrap();
        assert!(
            !split_plan.is_one_to_one_direct(),
            "TP=1 -> TP=2 head-splitting must NOT report is_one_to_one_direct() == true"
        );

        let same_plan = plan(&dst_tp2, &dst_tp2).unwrap();
        assert!(same_plan.is_one_to_one_direct());

        // Two replicated GQA source shards holding the same heads -> two dst ranks load-balance.
        let mut dup_src = dense_grid(1, 1, 1, 4, PageAxisOrder::Nhd);
        let mut s1 = dup_src[0].clone();
        s1.shard_id = 1;
        s1.tp_rank = 1;
        dup_src.push(s1);
        let dst = dense_grid(1, 2, 1, 4, PageAxisOrder::Nhd);
        let balanced = plan(&dup_src, &dst).unwrap();
        let src_ids: HashSet<u32> = balanced.ops.iter().map(|o| o.src_shard).collect();
        assert_eq!(src_ids.len(), 2, "must load-balance across identical source shards");
    }
}
