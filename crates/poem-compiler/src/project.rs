//! "Analyze Globally, Project Late" distributed mesh compiler (Rev 7 §2.3).
//!
//! Operates on a single canonical whole-model [`Trace`]:
//! 1. Freezes whole-model [`GlobalAnalysis`] (`ClassTable`, `Facts` bit positions,
//!    global `decoder_layers`, permanent `PortId`s) BEFORE any stage/rank splitting.
//! 2. Detects cache-sharing cut-forbidden intervals (e.g. Gemma 4 `shared_tail`)
//!    and partitions layers across `P` pipeline stages by weighted memory + FLOPs
//!    cost (accounting for `lm_head` + Eta tail overhead).
//! 3. Lowers `TP` (`comm_tp`) and `EP` (`comm_ep`), then projects each pipeline
//!    stage `s in 0..P`:
//!    - Automatically replicates `tied` embedding weights on Stage `0` and Stage `P-1`.
//!    - Rematerializes cross-stage `Ty::Struct` plan ops locally on consuming stages.
//!    - Inserts guard-matched `Collective::Send` / `Collective::Recv` in deterministic
//!      tag order across single-hop and multi-hop cut edges (residual stream, AttnRes
//!      blocks, Qwen 4 hyper-connections, PLE, MTP hidden taps).
//!    - Compacts `params`, `caches`, `values`, `inputs`, `outputs` per stage while
//!      preserving global `trace.facts` verbatim, and verifies `poem_ir::check`.

use std::collections::{BTreeMap, BTreeSet};

use poem_ir::{
    Collective, CommId, Def, GlobalAnalysis, Guard, Node, Operands, Operation, Output, PortKind,
    Trace, Ty, ValueDecl, ValueId,
};

use crate::shard::infer::{Experts, Policy};
use crate::tree;

/// Default intra-stage tensor-parallel communicator ID.
pub const COMM_TP: CommId = CommId::DEFAULT_TP;
/// Default stage-scoped expert-parallel communicator ID.
pub const COMM_EP: CommId = CommId(1);
/// Base communicator ID for pipeline edges (`Stage s -> Stage s+1` uses `COMM_PP_BASE + s`).
pub const COMM_PP_BASE: u32 = 100;

/// Communicator ID for the point-to-point edge `Stage src_stage -> Stage src_stage + 1`.
#[must_use]
pub const fn pp_edge_comm(src_stage: u32) -> CommId {
    CommId(COMM_PP_BASE + src_stage)
}

/// How decoder layers are partitioned across `pp` pipeline stages.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StageCut {
    /// Weighted FLOPs + weight-memory balanced partition respecting cut-forbidden
    /// cache-sharing intervals (`shared_tail`).
    Balanced,
    /// Relative capacity weights per stage (e.g. `[1, 2, 2]` or `[64, 128, 128]`
    /// for 64 GiB + 128 GiB + 128 GiB hosts), minimizing max cost-per-unit-weight
    /// while respecting cut-forbidden cache-sharing intervals (`shared_tail`).
    Weighted(Vec<u64>),
    /// Explicit `[layer_start, layer_end)` half-open intervals, one per stage.
    Explicit(Vec<(u32, u32)>),
}

/// Complete `PP x TP x EP` projection plan for a canonical whole-model [`Trace`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeshPlan {
    pub pp: u32,
    pub tp: u32,
    pub ep: u32,
    pub extra_experts: u32,
    pub stage_cuts: StageCut,
    /// Optional per-stage TP widths (`len == pp`, every entry `>= 1`), enabling
    /// non-uniform `TP x PP` meshes (e.g. `[1, 2]` for a 64 GiB TP=1 Stage 0 +
    /// 2x 128 GiB TP=2 Stage 1). When empty, every stage uses uniform `tp`.
    pub tp_per_stage: Vec<u32>,
    /// Optional per-stage cut of the routed experts (`len == pp`): a stage
    /// at [`Experts::Cut`] holds whole experts a rank. When empty, every
    /// stage cuts them as products ([`Experts::Contract`]).
    pub experts_per_stage: Vec<Experts>,
    /// Optional expected trunk block count (`deploy.layers` / `num_hidden_layers`).
    /// When `pp > 1`, `project_all_stages` verifies the recovered block count
    /// matches this value (or the catalog deployment's declared layer count)
    /// and refuses with `"PP cuts need N recovered blocks, found M"` on mismatch.
    pub expected_layers: Option<u32>,
}

impl MeshPlan {
    #[must_use]
    pub fn new(pp: u32, tp: u32, ep: u32) -> Self {
        Self {
            pp,
            tp,
            ep,
            extra_experts: 0,
            stage_cuts: StageCut::Balanced,
            tp_per_stage: Vec::new(),
            experts_per_stage: Vec::new(),
            expected_layers: None,
        }
    }

    #[must_use]
    pub fn with_stage_cuts(mut self, stage_cuts: StageCut) -> Self {
        self.stage_cuts = stage_cuts;
        self
    }

    #[must_use]
    pub fn with_tp_per_stage(mut self, tp_per_stage: Vec<u32>) -> Self {
        self.tp_per_stage = tp_per_stage;
        self
    }

    #[must_use]
    pub fn with_experts_per_stage(mut self, experts_per_stage: Vec<Experts>) -> Self {
        self.experts_per_stage = experts_per_stage;
        self
    }

    #[must_use]
    pub fn with_expected_layers(mut self, expected_layers: u32) -> Self {
        self.expected_layers = Some(expected_layers);
        self
    }

    /// Resolves effective per-stage TP widths (length `pp`, every entry `>= 1`).
    pub fn effective_tp_per_stage(&self) -> Result<Vec<u32>, String> {
        if self.pp == 0 || self.ep == 0 {
            return Err(format!("invalid mesh dimensions: {self:?}"));
        }
        if self.tp_per_stage.is_empty() {
            if self.tp == 0 {
                return Err(format!("invalid mesh dimensions: {self:?}"));
            }
            return Ok(vec![self.tp; self.pp as usize]);
        }
        if self.tp_per_stage.len() != self.pp as usize {
            return Err(format!(
                "tp_per_stage has {} entries, expected pp={}",
                self.tp_per_stage.len(),
                self.pp
            ));
        }
        if let Some((idx, &w)) = self.tp_per_stage.iter().enumerate().find(|&(_, &w)| w == 0) {
            return Err(format!("tp_per_stage[{idx}] must be >= 1, got {w}"));
        }
        Ok(self.tp_per_stage.clone())
    }

    /// Resolves the per-stage cut of the routed experts (length `pp`).
    pub fn effective_experts_per_stage(&self) -> Result<Vec<Experts>, String> {
        if self.experts_per_stage.is_empty() {
            return Ok(vec![Experts::default(); self.pp as usize]);
        }
        if self.experts_per_stage.len() != self.pp as usize {
            return Err(format!(
                "experts_per_stage has {} entries, expected pp={}",
                self.experts_per_stage.len(),
                self.pp
            ));
        }
        Ok(self.experts_per_stage.clone())
    }
}

/// Layer range and weighted cost estimate for one pipeline stage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageSpec {
    pub pp_stage: u32,
    pub layer_start: u32,
    pub layer_end: u32,
    pub estimated_weight_bytes: u64,
    pub estimated_flops: u64,
}

/// Result of projecting one pipeline stage (shared across its `TP x EP` ranks).
#[derive(Debug, Clone, PartialEq)]
pub struct RankProjection {
    pub trace: Trace,
    pub global: GlobalAnalysis,
    pub stage: StageSpec,
    pub comm_tp: CommId,
    pub comm_ep: CommId,
    pub comm_pp_in: Option<CommId>,
    pub comm_pp_out: Option<CommId>,
    /// Parameter names replicated across Stage `0` and Stage `P-1` (e.g. tied embeddings).
    pub replicated_tied_params: Vec<String>,
}

fn max_producer_node(trace: &Trace, v: ValueId) -> Option<usize> {
    match &trace.values.get(v.0 as usize)?.def {
        Def::Op(n) => Some(*n as usize),
        Def::Merge(arms) => arms
            .iter()
            .filter_map(|&(arm, _)| max_producer_node(trace, arm))
            .max(),
        _ => None,
    }
}

/// Extracts a trunk decoder layer index from a weight/cache name as a fallback
/// for synthetic mixer-free traces (e.g. MLP-only unit tests without `Attn`/`Ssm`).
///
/// Recognizes `layers.<N>.`, `blk.<N>.`, `blocks.<N>.`, `layer_<N>.`; the
/// drafter's own params and caches (`Trace::drafting`) are no trunk layer's,
/// so post-trunk drafter blocks stay on Stage `P-1`.
fn parse_trunk_layer(trace: &Trace, name: &str) -> Option<u32> {
    if trace.drafting.contains(name) {
        return None;
    }
    for prefix in ["layers.", "blk.", "blocks.", "layer_", "layer."] {
        let mut search = name;
        while let Some(pos) = search.find(prefix) {
            let at_boundary =
                pos == 0 || matches!(search.as_bytes()[pos - 1], b'.' | b'/' | b'_' | b'-');
            let rest = &search[pos + prefix.len()..];
            if at_boundary {
                let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
                if !digits.is_empty()
                    && rest[digits.len()..].starts_with(|c: char| !c.is_ascii_alphanumeric())
                    && let Ok(n) = digits.parse::<u32>()
                {
                    return Some(n);
                }
            }
            search = rest;
        }
    }
    None
}

fn validate_recovered_blocks(
    pp: u32,
    recovered_blocks: u32,
    expected_layers: Option<u32>,
) -> Result<(), String> {
    if pp <= 1 {
        return Ok(());
    }
    if let Some(expected) = expected_layers
        && recovered_blocks != expected
    {
        return Err(format!(
            "PP cuts need {expected} recovered blocks, found {recovered_blocks}"
        ));
    }
    Ok(())
}

/// Returns effective `(node_layers, total_blocks)` for `trace` purely from
/// graph structure (no `Node.layer` tags):
/// 1. Discovers repeating trunk residual blocks via
///    [`crate::spatial::partition::partition_trunk`] (using `BlockId.ordinal`
///    as the PP layer index and masking post-`"logits"` / drafter nodes so
///    drafters stay on Stage `P-1`).
/// 2. Falls back to weight/cache name inference ONLY for synthetic mixer-free
///    traces where `partition_trunk` recovers 0 blocks (never guesses on real
///    models with a block-count mismatch).
/// 3. Keeps atomic M9 RMSNorm spans and `cover_hints`/`covers` whole inside a
///    single block so PP cuts never split them across stages.
fn effective_node_layers(trace: &Trace) -> (Vec<Option<u32>>, u32) {
    let param_layer: Vec<Option<u32>> = trace
        .params
        .iter()
        .map(|p| parse_trunk_layer(trace, &p.name))
        .collect();
    let cache_layer: Vec<Option<u32>> = trace
        .caches
        .iter()
        .map(|c| match c {
            poem_ir::CacheRow::Kv { name, .. } | poem_ir::CacheRow::State { name, .. } => {
                parse_trunk_layer(trace, name)
            }
        })
        .collect();
    let bank_layer: Vec<Option<u32>> = trace
        .banks
        .iter()
        .map(|b| parse_trunk_layer(trace, &b.name))
        .collect();

    // Mask out post-`"logits"` nodes (MTP/drafter heads) and nodes touching
    // the drafter's weights/caches (`Trace::drafting`) before running
    // `partition_trunk`, so drafters neither add spurious trunk blocks nor
    // cause the final trunk block to absorb `final_norm`/`lm_head`/`mtp.fc`.
    let logits_max_node = trace
        .outputs
        .iter()
        .find(|o| o.name == "logits")
        .and_then(|o| max_producer_node(trace, o.value));
    let mut trunk_running = vec![true; trace.nodes.len()];
    let mut ins = Vec::new();
    for (i, node) in trace.nodes.iter().enumerate() {
        if logits_max_node.is_some_and(|ln| i > ln) {
            trunk_running[i] = false;
            continue;
        }
        ins.clear();
        node.op.inputs(&mut ins);
        let touches_drafter = ins.iter().any(|&v| match trace.values[v.0 as usize].def {
            Def::Weight(p) => trace.drafting.contains(&trace.params[p as usize].name),
            Def::Cache(c) => match &trace.caches[c as usize] {
                poem_ir::CacheRow::Kv { name, .. } | poem_ir::CacheRow::State { name, .. } => {
                    trace.drafting.contains(name)
                }
            },
            Def::Bank(b) => trace.drafting.contains(&trace.banks[b as usize].name),
            _ => false,
        });
        if touches_drafter {
            trunk_running[i] = false;
        }
    }
    let (_, blocks) = crate::spatial::partition::partition_trunk(trace, &trunk_running);

    let mut layers = vec![None; trace.nodes.len()];
    let mut total = 0u32;

    if blocks.iter().any(Option::is_some) {
        let mut distinct: BTreeSet<u32> = BTreeSet::new();
        for (i, slot) in blocks.iter().enumerate() {
            if let Some(bid) = slot {
                layers[i] = Some(bid.ordinal);
                distinct.insert(bid.ordinal);
            }
        }
        total = distinct.len() as u32;
    }

    let total_from_blocks = total > 0;
    // Fallback ONLY for synthetic mixer-free traces (no Attn/Ssm ops -> 0
    // recovered blocks). Never guess on real models when `partition_trunk`
    // recovers a non-zero count that mismatches `expected_layers`.
    if total == 0 {
        let mut val_layer: Vec<Option<u32>> = vec![None; trace.values.len()];
        let mut max_layer: Option<u32> = None;
        let mut ins = Vec::new();
        let mut outs = Vec::new();
        for (i, node) in trace.nodes.iter().enumerate() {
            if !trunk_running[i] {
                continue;
            }
            ins.clear();
            node.op.inputs(&mut ins);
            let mut from_weight_or_op: Option<u32> = None;
            let mut from_cache: Option<u32> = None;
            for &v in &ins {
                match trace.values[v.0 as usize].def {
                    Def::Weight(p) => {
                        if let Some(l) = param_layer[p as usize] {
                            from_weight_or_op = Some(from_weight_or_op.map_or(l, |cur| cur.max(l)));
                        }
                    }
                    Def::Bank(b) => {
                        if let Some(l) = bank_layer[b as usize] {
                            from_weight_or_op = Some(from_weight_or_op.map_or(l, |cur| cur.max(l)));
                        }
                    }
                    Def::Op(_) => {
                        if let Some(l) = val_layer[v.0 as usize] {
                            from_weight_or_op = Some(from_weight_or_op.map_or(l, |cur| cur.max(l)));
                        }
                    }
                    Def::Merge(ref arms) => {
                        for &(arm, _) in arms {
                            if let Some(l) = val_layer[arm.0 as usize] {
                                from_weight_or_op =
                                    Some(from_weight_or_op.map_or(l, |cur| cur.max(l)));
                            }
                        }
                    }
                    Def::Cache(c) => {
                        if let Some(l) = cache_layer[c as usize] {
                            from_cache = Some(from_cache.map_or(l, |cur| cur.max(l)));
                        }
                    }
                    Def::Input(_) => {}
                }
            }
            let is_non_trunk_weight = ins.iter().any(|&v| {
                matches!(trace.values[v.0 as usize].def, Def::Weight(p) if param_layer[p as usize].is_none())
            });
            let found = if is_non_trunk_weight {
                None
            } else {
                from_weight_or_op.or(from_cache)
            };
            if let Some(l) = found {
                layers[i] = Some(l);
                max_layer = Some(max_layer.map_or(l, |m| m.max(l)));
                outs.clear();
                node.op.outputs(&mut outs);
                for v in &outs {
                    val_layer[v.0 as usize] = Some(l);
                }
            }
        }
        total = max_layer.map_or(0, |m| m + 1);
    }

    // Keep atomic M9 RMSNorm spans (and cover_hints / covers whose weight names
    // a layer or post-trunk weight) whole inside that block's layer so PP cuts
    // never split `Cast..Rsqrt..Mul(xf, r)` onto Stage s-1 while `Mul(_, w)` runs
    // on Stage s.
    let assign_atomic_span = |start: usize, end: usize, layers: &mut [Option<u32>]| {
        if start >= end || end > trace.nodes.len() {
            return;
        }
        let mut span_layer: Option<u32> = None;
        let mut touches_non_trunk_weight = false;
        let mut span_ins = Vec::new();
        for (offset, node) in trace.nodes[start..end].iter().enumerate() {
            if let Some(l) = layers[start + offset] {
                span_layer = Some(span_layer.map_or(l, |cur| cur.max(l)));
            }
            span_ins.clear();
            node.op.inputs(&mut span_ins);
            for &v in &span_ins {
                if let Def::Weight(p) = trace.values[v.0 as usize].def
                    && param_layer[p as usize].is_none()
                    && layers[start + offset].is_none()
                {
                    touches_non_trunk_weight = true;
                }
            }
        }
        if let Some(l) = span_layer {
            for slot in &mut layers[start..end] {
                *slot = Some(l);
            }
        } else if touches_non_trunk_weight {
            for slot in &mut layers[start..end] {
                *slot = None;
            }
        }
    };

    for hint in &trace.cover_hints {
        assign_atomic_span(
            hint.nodes.start as usize,
            hint.nodes.end as usize,
            &mut layers,
        );
    }
    // Where no residual block is recovered (DeepSeek-V4's hyper-connected
    // streams fold through mixes, not a skip add) the layers above follow
    // the weights read, which split what runs as one kernel: a single-pass
    // mHC pre-mix reads the previous sublayer's gate weights. There a trace
    // whose covers are matched per stage after the cut has the platform's
    // matched here, so no fused kernel straddles a cut.
    let matched;
    let covers = if total_from_blocks || !trace.covers.is_empty() {
        &trace.covers
    } else {
        let catalog = crate::kernels::load_catalog(platform_target(trace.platform));
        matched =
            crate::fuse::select::annotate_specs(trace.clone(), &catalog, &BTreeMap::new()).covers;
        &matched
    };
    for cover in covers {
        assign_atomic_span(
            cover.span.start as usize,
            cover.span.end as usize,
            &mut layers,
        );
    }
    let mut idx = 0usize;
    while idx < trace.nodes.len() {
        if let Some((len, _)) = poem_ir::decode_rmsnorm_ops_prefix(&trace.nodes[idx..]) {
            assign_atomic_span(idx, idx + len, &mut layers);
            idx += len;
        } else {
            idx += 1;
        }
    }

    (layers, total)
}

/// Detects inclusive layer spans `[first_layer, last_layer]` that share any
/// `CacheRow` (such as Gemma 4 E4B/E2B `shared_tail` layers borrowing KV caches
/// from earlier layers). Cuts strictly inside a returned interval are forbidden.
#[must_use]
pub fn find_cut_forbidden_intervals(trace: &Trace) -> Vec<(u32, u32)> {
    let (node_layers, _) = effective_node_layers(trace);
    find_cut_forbidden_intervals_with_layers(trace, &node_layers)
}

fn find_cut_forbidden_intervals_with_layers(
    trace: &Trace,
    node_layers: &[Option<u32>],
) -> Vec<(u32, u32)> {
    let mut cache_spans: BTreeMap<u32, (u32, u32)> = BTreeMap::new();
    let mut ins = Vec::new();

    for (i, node) in trace.nodes.iter().enumerate() {
        let Some(layer) = node_layers[i] else {
            continue;
        };
        ins.clear();
        node.op.inputs(&mut ins);
        for v in &ins {
            if let Def::Cache(c) = trace.values[v.0 as usize].def {
                cache_spans
                    .entry(c)
                    .and_modify(|(lo, hi)| {
                        *lo = (*lo).min(layer);
                        *hi = (*hi).max(layer);
                    })
                    .or_insert((layer, layer));
            }
        }
    }

    let mut spans: Vec<(u32, u32)> = cache_spans
        .into_values()
        .filter(|(lo, hi)| lo < hi)
        .collect();
    spans.sort_unstable();

    let mut merged: Vec<(u32, u32)> = Vec::new();
    for (lo, hi) in spans {
        if let Some(last) = merged.last_mut()
            && lo <= last.1
        {
            last.1 = last.1.max(hi);
        } else {
            merged.push((lo, hi));
        }
    }
    merged
}

/// Estimates per-layer `(weight_bytes, proxy_flops)`, Stage 0 head overhead (embeddings),
/// and Stage `P-1` tail overhead (`lm_head` + final norm + drafter) for weighted stage balancing.
fn layer_costs(
    trace: &Trace,
    node_layers: &[Option<u32>],
    total_layers: u32,
) -> (Vec<(u64, u64)>, u64, u64) {
    let n_layers = total_layers as usize;
    let first_layered = node_layers.iter().position(|l| l.is_some());
    let mut costs = vec![(0u64, 0u64); n_layers];
    let mut seen_layer_param: BTreeSet<(usize, u32)> = BTreeSet::new();
    let mut seen_head_param: BTreeSet<u32> = BTreeSet::new();
    let mut seen_tail_param: BTreeSet<u32> = BTreeSet::new();
    let mut head_weight_bytes = 0u64;
    let mut tail_weight_bytes = 0u64;
    let mut ins = Vec::new();

    let param_bytes = |p: u32| -> u64 {
        let param = &trace.params[p as usize];
        let elems: u64 = param.shape.iter().copied().product();
        elems.saturating_mul(2)
    };

    for (i, node) in trace.nodes.iter().enumerate() {
        let eff_layer = node_layers[i];
        ins.clear();
        node.op.inputs(&mut ins);
        let mut node_w = 0u64;
        for &v in &ins {
            if let Def::Weight(p) = trace.values[v.0 as usize].def {
                let bytes = param_bytes(p);
                if let Some(l) = eff_layer {
                    if seen_layer_param.insert((l as usize, p)) {
                        node_w = node_w.saturating_add(bytes);
                    }
                } else if first_layered.is_some_and(|first| i < first) {
                    if seen_head_param.insert(p) {
                        head_weight_bytes = head_weight_bytes.saturating_add(bytes);
                    }
                } else if seen_tail_param.insert(p) {
                    tail_weight_bytes = tail_weight_bytes.saturating_add(bytes);
                }
            }
        }
        if let Some(l) = eff_layer
            && (l as usize) < n_layers
        {
            let entry = &mut costs[l as usize];
            entry.0 = entry.0.saturating_add(node_w);
            // Proxy FLOPs: 2 * weight elements + baseline op weight so weightless
            // layers (e.g. attention-only) still carry non-zero compute cost.
            entry.1 = entry.1.saturating_add(node_w.saturating_add(1024));
        }
    }
    (costs, head_weight_bytes, tail_weight_bytes)
}

/// Partitions `0..effective_decoder_layers` into `pp` contiguous stages minimizing
/// maximum stage cost (memory + FLOPs + Stage 0 embed + Stage `P-1` tail overhead)
/// while never cutting inside a cache-sharing interval ([`find_cut_forbidden_intervals`]).
pub fn partition_stages(trace: &Trace, pp: u32) -> Result<Vec<StageSpec>, String> {
    partition_stages_inner(trace, pp, None, None)
}

/// Partitions `0..effective_decoder_layers` into `pp` contiguous stages weighted by
/// per-stage capacity ratios `weights` (e.g. `[64, 128, 128]` or `[1, 2, 2]`),
/// minimizing the maximum normalized stage pressure (`stage_cost / weights[s]`)
/// while never cutting inside a cache-sharing interval ([`find_cut_forbidden_intervals`]).
pub fn partition_stages_weighted(
    trace: &Trace,
    pp: u32,
    weights: &[u64],
) -> Result<Vec<StageSpec>, String> {
    if weights.len() != pp as usize {
        return Err(format!(
            "pp_weights has {} entries, expected pp={pp}",
            weights.len()
        ));
    }
    if let Some((idx, &w)) = weights.iter().enumerate().find(|&(_, &w)| w == 0) {
        return Err(format!("pp_weights[{idx}] must be > 0, got {w}"));
    }
    partition_stages_inner(trace, pp, Some(weights), None)
}

fn partition_stages_inner(
    trace: &Trace,
    pp: u32,
    weights: Option<&[u64]>,
    expected_layers: Option<u32>,
) -> Result<Vec<StageSpec>, String> {
    if pp == 0 {
        return Err("pp must be >= 1".into());
    }
    let (node_layers, total_layers) = effective_node_layers(trace);
    validate_recovered_blocks(pp, total_layers, expected_layers)?;
    let (costs, head_overhead, tail_overhead) = layer_costs(trace, &node_layers, total_layers);
    if pp == 1 {
        let wb: u64 = costs
            .iter()
            .map(|c| c.0)
            .sum::<u64>()
            .saturating_add(head_overhead)
            .saturating_add(tail_overhead);
        let fl: u64 = costs.iter().map(|c| c.1).sum();
        return Ok(vec![StageSpec {
            pp_stage: 0,
            layer_start: 0,
            layer_end: total_layers,
            estimated_weight_bytes: wb,
            estimated_flops: fl,
        }]);
    }
    if total_layers < pp {
        return Err(format!(
            "cannot partition {total_layers} decoder layers across pp={pp} stages"
        ));
    }

    let forbidden = find_cut_forbidden_intervals_with_layers(trace, &node_layers);
    let cut_allowed = |boundary: u32| -> bool {
        // Boundary `b` splits `0..b` from `b..L`; forbidden if `lo < b <= hi`.
        !forbidden
            .iter()
            .any(|&(lo, hi)| lo < boundary && boundary <= hi)
    };

    // Build atomic indivisible layer blocks [b_start, b_end).
    let mut blocks: Vec<(u32, u32)> = Vec::new();
    let mut cur = 0u32;
    for l in 1..total_layers {
        if cut_allowed(l) {
            blocks.push((cur, l));
            cur = l;
        }
    }
    blocks.push((cur, total_layers));

    if blocks.len() < pp as usize {
        return Err(format!(
            "cache-sharing intervals leave only {} cuttable blocks for pp={pp} stages: forbidden={forbidden:?}",
            blocks.len()
        ));
    }

    let block_cost: Vec<(u64, u64)> = blocks
        .iter()
        .map(|&(s, e)| {
            let mut wb = 0u64;
            let mut fl = 0u64;
            for l in s..e {
                wb = wb.saturating_add(costs[l as usize].0);
                fl = fl.saturating_add(costs[l as usize].1);
            }
            (wb, fl)
        })
        .collect();

    // Combined weighted scalar cost per block (memory + FLOPs).
    let scalar: Vec<u64> = block_cost
        .iter()
        .map(|&(wb, fl)| wb.saturating_add(fl).max(1))
        .collect();

    let nb = blocks.len();
    let p = pp as usize;
    let mut prefix = vec![0u64; nb + 1];
    for i in 0..nb {
        prefix[i + 1] = prefix[i].saturating_add(scalar[i]);
    }
    // Credit pre-layer embeddings to Stage 0 and post-layer lm_head/norm to Stage P-1.
    let head_bonus = head_overhead / 2;
    let tail_bonus = tail_overhead / 2;
    let total_weight: u128 =
        weights.map_or(p as u128, |ws| ws.iter().map(|&w| u128::from(w)).sum());

    // DP: dp[s][i] = min over splits of max normalized stage cost when partitioning first `i` blocks into `s` stages.
    let mut dp = vec![vec![u128::MAX; nb + 1]; p + 1];
    let mut choice = vec![vec![0usize; nb + 1]; p + 1];
    dp[0][0] = 0;

    for s in 1..=p {
        let is_first = s == 1;
        let is_last = s == p;
        let stage_w: u128 = weights.map_or(1, |ws| u128::from(ws[s - 1]));
        for i in s..=nb {
            for k in (s - 1)..i {
                if dp[s - 1][k] == u128::MAX {
                    continue;
                }
                let seg = u128::from(
                    prefix[i]
                        .saturating_sub(prefix[k])
                        .saturating_add(if is_first { head_bonus } else { 0 })
                        .saturating_add(if is_last { tail_bonus } else { 0 }),
                );
                let norm = if weights.is_some() {
                    seg.saturating_mul(total_weight).saturating_add(stage_w - 1) / stage_w
                } else {
                    seg
                };
                let worst = dp[s - 1][k].max(norm);
                if worst < dp[s][i] {
                    dp[s][i] = worst;
                    choice[s][i] = k;
                }
            }
        }
    }

    let mut stage_blocks = vec![(0usize, 0usize); p];
    let mut end_idx = nb;
    for s in (1..=p).rev() {
        let start_idx = choice[s][end_idx];
        stage_blocks[s - 1] = (start_idx, end_idx);
        end_idx = start_idx;
    }

    let mut out = Vec::with_capacity(p);
    for (s, (b0, b1)) in stage_blocks.into_iter().enumerate() {
        let layer_start = blocks[b0].0;
        let layer_end = blocks[b1 - 1].1;
        let wb: u64 = (b0..b1).map(|b| block_cost[b].0).sum();
        let fl: u64 = (b0..b1).map(|b| block_cost[b].1).sum();
        out.push(StageSpec {
            pp_stage: s as u32,
            layer_start,
            layer_end,
            estimated_weight_bytes: wb,
            estimated_flops: fl,
        });
    }
    Ok(out)
}

fn lower_tp_ep_trace(
    mut trace: Trace,
    tp: u32,
    experts: Experts,
    ep: u32,
    extra_experts: u32,
) -> Result<Trace, String> {
    let shape = crate::pack::shape(&trace);
    crate::shard::infer::resolve_with(&mut trace, tp, Policy { experts });
    let trace = crate::pack::pack_as(trace, &shape);
    let trace = crate::shard::shard_with_comm(trace, tp, COMM_TP).map_err(|why| why.to_string())?;
    let trace = crate::tile::tile(trace);
    crate::expert::lower_with_comm(trace, ep, extra_experts, COMM_EP).map_err(|why| why.to_string())
}

/// Projects ALL `pp` stages of `whole_trace` under `mesh` (analyzing globally once,
/// lowering `TP` + `EP` uniformly or per-stage when `tp_per_stage` is heterogeneous,
/// and extracting each stage `0..mesh.pp`).
pub fn project_all_stages(
    whole_trace: &Trace,
    mesh: &MeshPlan,
) -> Result<Vec<RankProjection>, String> {
    let stage_tps = mesh.effective_tp_per_stage()?;
    let stage_experts = mesh.effective_experts_per_stage()?;
    let uniform = stage_tps.iter().all(|&t| t == stage_tps[0])
        && stage_experts.iter().all(|&e| e == stage_experts[0]);

    // 1. Freeze global whole-model analysis BEFORE any rank/stage projection.
    let mut global = GlobalAnalysis::from_trace(whole_trace)
        .map_err(|faults| format!("global class analysis failed: {faults:?}"))?;

    // 2. Compute or validate stage layer partitions on the canonical trace.
    let stages = match &mesh.stage_cuts {
        StageCut::Balanced => {
            partition_stages_inner(whole_trace, mesh.pp, None, mesh.expected_layers)?
        }
        StageCut::Weighted(weights) => {
            if weights.len() != mesh.pp as usize {
                return Err(format!(
                    "pp_weights has {} entries, expected pp={}",
                    weights.len(),
                    mesh.pp
                ));
            }
            if let Some((idx, &w)) = weights.iter().enumerate().find(|&(_, &w)| w == 0) {
                return Err(format!("pp_weights[{idx}] must be > 0, got {w}"));
            }
            partition_stages_inner(whole_trace, mesh.pp, Some(weights), mesh.expected_layers)?
        }
        StageCut::Explicit(cuts) => {
            if cuts.len() != mesh.pp as usize {
                return Err(format!(
                    "explicit stage_cuts has {} entries, expected pp={}",
                    cuts.len(),
                    mesh.pp
                ));
            }
            let (node_layers, total_layers) = effective_node_layers(whole_trace);
            validate_recovered_blocks(mesh.pp, total_layers, mesh.expected_layers)?;
            let (costs, _, _) = layer_costs(whole_trace, &node_layers, total_layers);
            let forbidden = find_cut_forbidden_intervals_with_layers(whole_trace, &node_layers);
            let mut prev = 0u32;
            let mut specs = Vec::with_capacity(cuts.len());
            for (idx, &(lo, hi)) in cuts.iter().enumerate() {
                if lo != prev || hi < lo {
                    return Err(format!(
                        "explicit stage_cuts[{idx}] = ({lo}, {hi}) is not contiguous from {prev}"
                    ));
                }
                if total_layers > 0 && hi > total_layers {
                    return Err(format!(
                        "explicit stage_cuts[{idx}] = ({lo}, {hi}) exceeds model layers {total_layers}"
                    ));
                }
                if idx > 0 && forbidden.iter().any(|&(flo, fhi)| flo < lo && lo <= fhi) {
                    return Err(format!(
                        "explicit cut at layer {lo} splits cache-sharing interval {forbidden:?}"
                    ));
                }
                let wb: u64 = (lo..hi)
                    .filter_map(|l| costs.get(l as usize))
                    .map(|c| c.0)
                    .sum();
                let fl: u64 = (lo..hi)
                    .filter_map(|l| costs.get(l as usize))
                    .map(|c| c.1)
                    .sum();
                specs.push(StageSpec {
                    pp_stage: idx as u32,
                    layer_start: lo,
                    layer_end: hi,
                    estimated_weight_bytes: wb,
                    estimated_flops: fl,
                });
                prev = hi;
            }
            if total_layers > 0 && prev != total_layers {
                return Err(format!(
                    "explicit stage_cuts ends at layer {prev}, expected model total {total_layers}"
                ));
            }
            specs
        }
    };

    let had_covers = !whole_trace.covers.is_empty();
    if mesh.pp == 1 {
        let mut lowered = lower_tp_ep_trace(
            whole_trace.clone(),
            stage_tps[0],
            stage_experts[0],
            mesh.ep,
            mesh.extra_experts,
        )?;
        if had_covers && lowered.covers.is_empty() {
            let catalog = crate::kernels::load_catalog(platform_target(lowered.platform));
            lowered = crate::fuse::select::annotate_specs(lowered, &catalog, &BTreeMap::new());
        }
        poem_ir::cover::verify_laminar(&lowered.covers, lowered.nodes.len())
            .map_err(|e| format!("P=1 lowered covers failed verify_laminar: {e:?}"))?;
        poem_ir::check(&lowered)
            .map_err(|faults| format!("P=1 lowered trace failed check: {faults:?}"))?;
        // Named as any stage is, its place and its ranks: the name is what a
        // load reads its ranks' cut by (`Catalog::contract_for`).
        if stage_tps[0] > 1 {
            lowered.name = format!("{}-pp0of1-tp{}", lowered.name, stage_tps[0]);
        }
        return Ok(vec![RankProjection {
            trace: lowered,
            global,
            stage: stages[0].clone(),
            comm_tp: COMM_TP,
            comm_ep: COMM_EP,
            comm_pp_in: None,
            comm_pp_out: None,
            replicated_tied_params: Vec::new(),
        }]);
    }

    // 3. For one TP width and expert cut across all stages, lower TP+EP once before PP extraction.
    //    For heterogeneous stages (`tp_per_stage`, `experts_per_stage`), extract PP stages first
    //    on the canonical trace so `Collective::Send`/`Recv` act as `Rule::Whole`
    //    replicated boundaries, then lower each stage with its own `tp_s` width.
    let pp_source = if uniform {
        lower_tp_ep_trace(
            whole_trace.clone(),
            stage_tps[0],
            stage_experts[0],
            mesh.ep,
            mesh.extra_experts,
        )?
    } else {
        whole_trace.clone()
    };

    // 4. Assign every node and value a monotonically non-decreasing stage owner.
    let node_stage = assign_node_stages(&pp_source, &stages);
    let val_stage = assign_value_stages(&pp_source, &node_stage);

    // Update global port routes with stage ownership (Eta outputs routed to Stage P-1).
    let tail_stage = mesh.pp - 1;
    for port in &mut global.ports {
        match port.kind {
            PortKind::HostInput => {
                // Find all stages reading this guest input.
                let mut consumers = BTreeSet::new();
                if let Some(input_idx) = pp_source.inputs.iter().position(|gi| gi.name == port.name)
                {
                    for (node_idx, node) in pp_source.nodes.iter().enumerate() {
                        let mut ins = Vec::new();
                        node.op.inputs(&mut ins);
                        for v in ins {
                            if matches!(
                                pp_source.values[v.0 as usize].def,
                                Def::Input(poem_ir::RuntimeInput::Guest { id, .. })
                                    if id as usize == input_idx
                            ) {
                                consumers.insert(node_stage[node_idx]);
                            }
                        }
                    }
                }
                port.consumer_stages = if consumers.is_empty() {
                    vec![0]
                } else {
                    consumers.into_iter().collect()
                };
            }
            PortKind::EtaOutput => {
                port.producer_stage = Some(tail_stage);
                port.consumer_stages = vec![tail_stage];
            }
            PortKind::BulkOutput => {
                let prod = pp_source
                    .outputs
                    .iter()
                    .find(|o| o.name == port.name)
                    .and_then(|o| val_stage[o.value.0 as usize])
                    .unwrap_or(0);
                port.producer_stage = Some(prod);
                port.consumer_stages.clear();
            }
            PortKind::DeviceFeed => {}
        }
    }

    // 5. Discover every tensor value crossing a stage boundary (s_src < s_dst) and assign
    //    canonical deterministic P2P tags in ValueId order.
    let cut_edges = compute_cut_edges(&pp_source, &node_stage, &val_stage, tail_stage);

    // Detect tied params read in both Stage 0 and Stage P-1.
    let replicated_tied_params = detect_tied_params(&pp_source, &node_stage, tail_stage);

    // 6. Extract each stage `s in 0..mesh.pp`.
    let mut projections = Vec::with_capacity(mesh.pp as usize);
    for stage_spec in &stages {
        let s = stage_spec.pp_stage;
        let mut stage_trace = extract_stage_trace(
            &pp_source,
            &global,
            &node_stage,
            &val_stage,
            &cut_edges,
            s,
            mesh.pp,
            uniform && (had_covers || !pp_source.covers.is_empty()),
        )?;
        if !uniform {
            let tp_s = stage_tps[s as usize];
            stage_trace = lower_tp_ep_trace(
                stage_trace,
                tp_s,
                stage_experts[s as usize],
                mesh.ep,
                mesh.extra_experts,
            )
            .map_err(|e| format!("stage {s} (tp={tp_s}) TP/EP lowering failed: {e}"))?;
            if had_covers && stage_trace.covers.is_empty() {
                let catalog = crate::kernels::load_catalog(platform_target(stage_trace.platform));
                stage_trace =
                    crate::fuse::select::annotate_specs(stage_trace, &catalog, &BTreeMap::new());
            }
            poem_ir::cover::verify_laminar(&stage_trace.covers, stage_trace.nodes.len()).map_err(
                |e| format!("stage {s} (tp={tp_s}) covers failed verify_laminar: {e:?}"),
            )?;
        }
        let tp_s = stage_tps[s as usize];
        if tp_s > 1 && !stage_trace.name.ends_with(&format!("-tp{tp_s}")) {
            stage_trace.name = format!("{}-tp{tp_s}", stage_trace.name);
        }
        poem_ir::check(&stage_trace).map_err(|faults| {
            format!(
                "projected stage {s}/{} trace failed poem_ir::check: {faults:?}",
                mesh.pp
            )
        })?;
        projections.push(RankProjection {
            trace: stage_trace,
            global: global.clone(),
            stage: stage_spec.clone(),
            comm_tp: COMM_TP,
            comm_ep: COMM_EP,
            comm_pp_in: (s > 0).then(|| pp_edge_comm(s - 1)),
            comm_pp_out: (s + 1 < mesh.pp).then(|| pp_edge_comm(s)),
            replicated_tied_params: if s == 0 || s == tail_stage {
                replicated_tied_params.clone()
            } else {
                Vec::new()
            },
        });
    }

    Ok(projections)
}

fn stage_for_layer(stages: &[StageSpec], layer: u32) -> u32 {
    for spec in stages {
        if layer >= spec.layer_start && layer < spec.layer_end {
            return spec.pp_stage;
        }
    }
    stages.last().map_or(0, |s| s.pp_stage)
}

fn assign_node_stages(trace: &Trace, stages: &[StageSpec]) -> Vec<u32> {
    let (node_layers, _) = effective_node_layers(trace);
    let n = trace.nodes.len();
    let tail_stage = stages.last().map_or(0, |s| s.pp_stage);
    let last_layered = node_layers.iter().rposition(|l| l.is_some());
    let first_layered = node_layers.iter().position(|l| l.is_some());

    // Precompute the stage of the immediately following block for `None` nodes
    // between blocks (Entry before first block -> Stage 0, Exit after last block
    // -> tail_stage, inter-block `None` -> following block's stage).
    let mut next_block_stage: Vec<Option<u32>> = vec![None; n];
    let mut upcoming: Option<u32> = None;
    for i in (0..n).rev() {
        if let Some(l) = node_layers[i] {
            upcoming = Some(stage_for_layer(stages, l));
        }
        next_block_stage[i] = upcoming;
    }

    let mut owner = vec![0u32; n];
    let mut val_owner: Vec<Option<u32>> = vec![None; trace.values.len()];
    let mut ins = Vec::new();

    for (i, node) in trace.nodes.iter().enumerate() {
        let base = if let Some(l) = node_layers[i] {
            stage_for_layer(stages, l)
        } else if last_layered.is_some_and(|last| i > last) {
            tail_stage
        } else if first_layered.is_some_and(|first| i < first) {
            0
        } else {
            next_block_stage[i].unwrap_or_default()
        };

        // Enforce topological monotonicity: a node's stage is always >= max stage
        // of its op-produced inputs (ignoring Ty::Struct plan ops which get cloned).
        ins.clear();
        node.op.inputs(&mut ins);
        let mut min_stage = base;
        for &v in &ins {
            if matches!(trace.values[v.0 as usize].ty, Ty::Struct(_)) {
                continue;
            }
            if let Some(s) = resolve_val_stage(trace, v, &val_owner) {
                min_stage = min_stage.max(s);
            }
        }
        owner[i] = min_stage;

        let mut outs = Vec::new();
        node.op.outputs(&mut outs);
        for v in outs {
            val_owner[v.0 as usize] = Some(min_stage);
        }
    }

    owner
}

fn resolve_val_stage(trace: &Trace, v: ValueId, val_owner: &[Option<u32>]) -> Option<u32> {
    if let Some(s) = val_owner[v.0 as usize] {
        return Some(s);
    }
    if let Def::Merge(arms) = &trace.values[v.0 as usize].def {
        let mut best: Option<u32> = None;
        for &(arm, _) in arms {
            if let Some(s) = resolve_val_stage(trace, arm, val_owner) {
                best = Some(best.map_or(s, |b| b.max(s)));
            }
        }
        return best;
    }
    None
}

fn assign_value_stages(trace: &Trace, node_stage: &[u32]) -> Vec<Option<u32>> {
    let mut val_owner: Vec<Option<u32>> = vec![None; trace.values.len()];
    for (idx, decl) in trace.values.iter().enumerate() {
        if let Def::Op(n) = decl.def {
            val_owner[idx] = Some(node_stage[n as usize]);
        }
    }
    // Resolve Def::Merge values iteratively (handles nested merges).
    let mut changed = true;
    while changed {
        changed = false;
        for (idx, decl) in trace.values.iter().enumerate() {
            if val_owner[idx].is_some() {
                continue;
            }
            if let Def::Merge(arms) = &decl.def {
                let mut best: Option<u32> = None;
                for &(arm, _) in arms {
                    if let Some(s) = val_owner[arm.0 as usize] {
                        best = Some(best.map_or(s, |b| b.max(s)));
                    }
                }
                if best.is_some() {
                    val_owner[idx] = best;
                    changed = true;
                }
            }
        }
    }
    val_owner
}

/// One tensor value crossing from `src_stage` to every stage up through `max_dst_stage`.
#[derive(Debug, Clone)]
struct CutEdge {
    value: ValueId,
    tag: u32,
    src_stage: u32,
    max_dst_stage: u32,
    guard: Guard,
}

fn value_guard(trace: &Trace, v: ValueId) -> Guard {
    match &trace.values[v.0 as usize].def {
        Def::Op(i) => trace.nodes[*i as usize].guard.clone(),
        Def::Merge(arms) => {
            let mut acc: Option<Guard> = None;
            for (arm, arm_guard) in arms {
                let eff = Guard::and(arm_guard.clone(), value_guard(trace, *arm));
                acc = Some(match acc {
                    None => eff,
                    Some(prev) => Guard::or(prev, eff),
                });
            }
            acc.unwrap_or(Guard::Always)
        }
        _ => Guard::Always,
    }
}

fn compute_cut_edges(
    trace: &Trace,
    node_stage: &[u32],
    val_stage: &[Option<u32>],
    tail_stage: u32,
) -> Vec<CutEdge> {
    let mut max_use: BTreeMap<ValueId, u32> = BTreeMap::new();

    let mut record_use = |v: ValueId, dst: u32| {
        if matches!(trace.values[v.0 as usize].ty, Ty::Struct(_)) {
            return;
        }
        if let Some(src) = val_stage[v.0 as usize]
            && src < dst
        {
            max_use
                .entry(v)
                .and_modify(|hi| *hi = (*hi).max(dst))
                .or_insert(dst);
        }
    };

    let mut ins = Vec::new();
    for (i, node) in trace.nodes.iter().enumerate() {
        let dst = node_stage[i];
        ins.clear();
        node.op.inputs(&mut ins);
        for &v in &ins {
            record_use(v, dst);
        }
    }

    // Merge arms crossing from an earlier stage into a merge consumed later.
    for (idx, decl) in trace.values.iter().enumerate() {
        if let Def::Merge(arms) = &decl.def
            && let Some(dst) = val_stage[idx]
        {
            for &(arm, _) in arms {
                record_use(arm, dst);
            }
        }
    }

    // Eta-consumed outputs ride to Stage P-1 (sole Eta owner); external-only
    // BulkOutputs (`Taps`, non-Eta `Voxels`) direct-exit from their producing stage,
    // carrying their optional `grid` value if produced on an earlier stage.
    for output in &trace.outputs {
        if poem_ir::distributed::is_bulk_output(output) {
            if let (Some(dst), Some(grid)) = (val_stage[output.value.0 as usize], output.grid) {
                record_use(grid, dst);
            }
            continue;
        }
        for v in output.values() {
            record_use(v, tail_stage);
        }
    }

    max_use
        .into_iter()
        .enumerate()
        .map(|(tag_idx, (value, max_dst_stage))| CutEdge {
            value,
            tag: tag_idx as u32,
            src_stage: val_stage[value.0 as usize].expect("cut value has owner stage"),
            max_dst_stage,
            guard: value_guard(trace, value),
        })
        .collect()
}

fn detect_tied_params(trace: &Trace, node_stage: &[u32], tail_stage: u32) -> Vec<String> {
    let mut stage0_params = BTreeSet::new();
    let mut tail_params = BTreeSet::new();
    let mut ins = Vec::new();

    for (i, node) in trace.nodes.iter().enumerate() {
        let s = node_stage[i];
        if s != 0 && s != tail_stage {
            continue;
        }
        ins.clear();
        node.op.inputs(&mut ins);
        for &v in &ins {
            if let Def::Weight(p) = trace.values[v.0 as usize].def {
                if s == 0 {
                    stage0_params.insert(p);
                }
                if s == tail_stage {
                    tail_params.insert(p);
                }
            }
        }
    }

    stage0_params
        .intersection(&tail_params)
        .map(|&p| trace.params[p as usize].name.clone())
        .collect()
}

struct StageBuilder<'a> {
    whole: &'a Trace,
    val_stage: &'a [Option<u32>],
    stage: u32,
    new_params: Vec<poem_ir::Param>,
    param_map: BTreeMap<u32, u32>,
    /// Whether a value of the whole trace reads each param.
    read: Vec<bool>,
    new_caches: Vec<poem_ir::CacheRow>,
    cache_map: BTreeMap<u32, u32>,
    new_banks: Vec<poem_ir::BankDecl>,
    bank_map: BTreeMap<u32, u32>,
    new_inputs: Vec<poem_ir::GuestInput>,
    guest_input_map: BTreeMap<u32, u32>,
    new_values: Vec<ValueDecl>,
    val_map: BTreeMap<ValueId, ValueId>,
    new_nodes: Vec<Node>,
    /// Maps each original node index in `whole.nodes` emitted as a local node
    /// of this stage to its new index in `new_nodes` (for shifting `cover_hints`).
    node_map: Vec<Option<u32>>,
    cloned_struct_nodes: BTreeSet<usize>,
}

impl<'a> StageBuilder<'a> {
    /// Carries in, right behind the weight `p` (where a loader looks for
    /// them: `poem_ir::residency::leads`), the planes stored beside it
    /// (`name.scales`, `name.biases`, ...) that no value of the whole trace
    /// reads on its own: a loader pairs them with their weight by name, so a
    /// stage holding the weight holds them too.
    fn carry_planes(&mut self, p: u32) {
        let stem = format!("{}.", self.whole.params[p as usize].name);
        for (at, plane) in self.whole.params.iter().enumerate() {
            let at = at as u32;
            if self.read[at as usize]
                || self.param_map.contains_key(&at)
                || !plane.name.starts_with(&stem)
            {
                continue;
            }
            self.param_map.insert(at, self.new_params.len() as u32);
            self.new_params.push(plane.clone());
        }
    }

    fn new(whole: &'a Trace, val_stage: &'a [Option<u32>], stage: u32) -> Self {
        Self {
            whole,
            val_stage,
            stage,
            new_params: Vec::new(),
            param_map: BTreeMap::new(),
            read: {
                let mut read = vec![false; whole.params.len()];
                for v in &whole.values {
                    if let Def::Weight(p) = v.def {
                        read[p as usize] = true;
                    }
                }
                read
            },
            new_caches: Vec::new(),
            cache_map: BTreeMap::new(),
            new_banks: Vec::new(),
            bank_map: BTreeMap::new(),
            new_inputs: Vec::new(),
            guest_input_map: BTreeMap::new(),
            new_values: Vec::new(),
            val_map: BTreeMap::new(),
            new_nodes: Vec::new(),
            node_map: vec![None; whole.nodes.len()],
            cloned_struct_nodes: BTreeSet::new(),
        }
    }

    fn push_value(&mut self, orig: ValueId, def: Def, ty: Ty) -> ValueId {
        let id = ValueId(self.new_values.len() as u32);
        self.new_values.push(ValueDecl { def, ty });
        self.val_map.insert(orig, id);
        id
    }

    /// Imports a value from `whole` into this stage, rematerializing cross-stage
    /// `Ty::Struct` plan ops directly in topological dependency order.
    fn import_value(&mut self, v: ValueId) -> Result<ValueId, String> {
        if let Some(&mapped) = self.val_map.get(&v) {
            return Ok(mapped);
        }
        let decl = &self.whole.values[v.0 as usize];
        let ty = decl.ty.clone();
        let def = match &decl.def {
            Def::Input(ri) => Def::Input(match *ri {
                poem_ir::RuntimeInput::Guest {
                    id,
                    axis,
                    width,
                    dtype,
                } => {
                    let mapped_id = *self.guest_input_map.entry(id).or_insert_with(|| {
                        let next = self.new_inputs.len() as u32;
                        self.new_inputs.push(self.whole.inputs[id as usize].clone());
                        next
                    });
                    poem_ir::RuntimeInput::Guest {
                        id: mapped_id,
                        axis,
                        width,
                        dtype,
                    }
                }
                other => other,
            }),
            Def::Bank(idx) => {
                let mapped_b = *self.bank_map.entry(*idx).or_insert_with(|| {
                    let next = self.new_banks.len() as u32;
                    self.new_banks.push(self.whole.banks[*idx as usize].clone());
                    next
                });
                Def::Bank(mapped_b)
            }
            Def::Weight(p) => {
                if let Some(&mapped_p) = self.param_map.get(p) {
                    Def::Weight(mapped_p)
                } else {
                    let mapped_p = self.new_params.len() as u32;
                    self.param_map.insert(*p, mapped_p);
                    self.new_params.push(self.whole.params[*p as usize].clone());
                    self.carry_planes(*p);
                    Def::Weight(mapped_p)
                }
            }
            Def::Cache(c) => {
                let mapped_c = *self.cache_map.entry(*c).or_insert_with(|| {
                    let next = self.new_caches.len() as u32;
                    self.new_caches.push(self.whole.caches[*c as usize].clone());
                    next
                });
                Def::Cache(mapped_c)
            }
            Def::Merge(arms) => {
                let mut mapped_arms = Vec::with_capacity(arms.len());
                for (arm, g) in arms {
                    mapped_arms.push((self.import_value(*arm)?, g.clone()));
                }
                Def::Merge(mapped_arms)
            }
            Def::Op(n) => {
                let node_idx = *n as usize;
                if matches!(decl.ty, Ty::Struct(_))
                    && self.val_stage[v.0 as usize] != Some(self.stage)
                {
                    self.emit_cloned_struct_node(node_idx)?;
                    return self.val_map.get(&v).copied().ok_or_else(|| {
                        format!(
                            "stage {}: cloned struct node {node_idx} did not produce value {v:?}",
                            self.stage
                        )
                    });
                }
                return Err(format!(
                    "stage {}: unmapped op value {v:?} (owner stage {:?}, node {node_idx})",
                    self.stage, self.val_stage[v.0 as usize]
                ));
            }
        };
        Ok(self.push_value(v, def, ty))
    }

    fn emit_cloned_struct_node(&mut self, node_idx: usize) -> Result<(), String> {
        if !self.cloned_struct_nodes.insert(node_idx) {
            return Ok(());
        }
        let orig = &self.whole.nodes[node_idx];
        let mut ins = Vec::new();
        orig.op.inputs(&mut ins);
        for dep in ins {
            let _ = self.import_value(dep)?;
        }
        self.emit_node(orig);
        Ok(())
    }

    fn emit_node(&mut self, orig: &Node) -> u32 {
        let mut outs = Vec::new();
        orig.op.outputs(&mut outs);
        let new_node_id = self.new_nodes.len() as u32;
        for v in outs {
            let mapped = ValueId(self.new_values.len() as u32);
            self.new_values.push(ValueDecl {
                def: Def::Op(new_node_id),
                ty: self.whole.values[v.0 as usize].ty.clone(),
            });
            self.val_map.insert(v, mapped);
        }
        let remapped_op = tree::remap(&orig.op, &|v| self.val_map[&v]);
        self.new_nodes.push(Node {
            op: remapped_op,
            guard: orig.guard.clone(),
        });
        new_node_id
    }
}

fn platform_target(platform: poem_ir::Platform) -> &'static str {
    match platform {
        poem_ir::Platform::Cuda => "cuda",
        poem_ir::Platform::Metal => "metal",
        poem_ir::Platform::Vulkan => "vulkan",
        poem_ir::Platform::Wgpu => "wgpu",
        poem_ir::Platform::Xla => "xla",
        poem_ir::Platform::Cerebras => "cerebras",
    }
}

#[allow(clippy::too_many_arguments)]
fn extract_stage_trace(
    whole: &Trace,
    global: &GlobalAnalysis,
    node_stage: &[u32],
    val_stage: &[Option<u32>],
    cut_edges: &[CutEdge],
    stage: u32,
    pp_size: u32,
    rematch_covers: bool,
) -> Result<Trace, String> {
    let is_tail = stage + 1 == pp_size;
    let mut b = StageBuilder::new(whole, val_stage, stage);

    // 1. Emit incoming Collective::Recv nodes from stage - 1 in canonical tag order.
    if stage > 0 {
        let comm_in = pp_edge_comm(stage - 1);
        for edge in cut_edges {
            if edge.src_stage < stage && edge.max_dst_stage >= stage {
                let recv_y = ValueId(b.new_values.len() as u32);
                let node_idx = b.new_nodes.len() as u32;
                b.new_values.push(ValueDecl {
                    def: Def::Op(node_idx),
                    ty: whole.values[edge.value.0 as usize].ty.clone(),
                });
                b.new_nodes.push(Node {
                    op: Operation::Collective(Collective::Recv {
                        comm: comm_in,
                        src_stage: stage - 1,
                        tag: edge.tag,
                        y: recv_y,
                    }),
                    guard: edge.guard.clone(),
                });
                b.val_map.insert(edge.value, recv_y);
            }
        }
    }

    // 2. Emit local nodes in original topological order; any cross-stage Ty::Struct
    //    plan op referenced by a local node is emitted on-demand ahead of first use.
    let mut ins = Vec::new();
    for (i, orig) in whole.nodes.iter().enumerate() {
        if node_stage[i] != stage {
            continue;
        }
        ins.clear();
        orig.op.inputs(&mut ins);
        for &v in &ins {
            let _ = b.import_value(v)?;
        }
        let new_id = b.emit_node(orig);
        b.node_map[i] = Some(new_id);
    }

    // 3. Emit outgoing Collective::Send nodes to stage + 1 in canonical tag order.
    if !is_tail {
        let comm_out = pp_edge_comm(stage);
        for edge in cut_edges {
            if edge.src_stage <= stage && edge.max_dst_stage > stage {
                let local_x = b.import_value(edge.value)?;
                b.new_nodes.push(Node {
                    op: Operation::Collective(Collective::Send {
                        x: local_x,
                        comm: comm_out,
                        dst_stage: stage + 1,
                        tag: edge.tag,
                    }),
                    guard: edge.guard.clone(),
                });
            }
        }
    }

    // 4. Emit Eta outputs on Stage P-1 (sole Eta owner) and direct-exit
    //    BulkOutputs (`Taps`, non-Eta `Voxels`) on their producing stage.
    let mut new_outputs = Vec::new();
    for out in &whole.outputs {
        let is_bulk = poem_ir::distributed::is_bulk_output(out);
        let emit_here = if is_bulk {
            val_stage[out.value.0 as usize] == Some(stage)
        } else {
            is_tail
        };
        if !emit_here {
            continue;
        }
        let value = b.import_value(out.value)?;
        let grid = match out.grid {
            Some(g) => Some(b.import_value(g)?),
            None => None,
        };
        new_outputs.push(Output {
            name: out.name.clone(),
            value,
            grid,
            planes: out.planes.clone(),
        });
    }

    // 5. Shift cover_hints that lie fully and contiguously inside this stage;
    //    drop any hint crossing a stage boundary.
    let mut new_cover_hints = Vec::new();
    for hint in &whole.cover_hints {
        if hint.nodes.is_empty() {
            continue;
        }
        let mut mapped_start: Option<u32> = None;
        let mut expected_next: u32 = 0;
        let mut intact = true;
        for orig_idx in hint.nodes.start..hint.nodes.end {
            let Some(new_idx) = b.node_map.get(orig_idx as usize).copied().flatten() else {
                intact = false;
                break;
            };
            match mapped_start {
                None => {
                    mapped_start = Some(new_idx);
                    expected_next = new_idx + 1;
                }
                Some(_) if new_idx == expected_next => {
                    expected_next += 1;
                }
                Some(_) => {
                    intact = false;
                    break;
                }
            }
        }
        if intact && let Some(start) = mapped_start {
            new_cover_hints.push(poem_ir::CoverHint {
                role: hint.role.clone(),
                nodes: start..expected_next,
            });
        }
    }

    let mut stage_trace = Trace {
        name: format!("{}-pp{stage}of{pp_size}", whole.name),
        platform: whole.platform,
        params: b.new_params,
        caches: b.new_caches,
        values: b.new_values,
        nodes: b.new_nodes,
        outputs: new_outputs,
        drafter: if is_tail { whole.drafter } else { None },
        // Preserve global Facts bit layout verbatim so lane.word never shifts across stages!
        facts: global.facts.clone(),
        inputs: b.new_inputs,
        banks: b.new_banks,
        drafting: whole.drafting.clone(),
        ragged_axes: whole.ragged_axes.clone(),
        cover_hints: new_cover_hints,
        covers: Vec::new(),
    };

    // 6. Re-run cover matching per projected stage when the whole trace had
    //    covers attached, then verify laminar cover invariants on every stage.
    if rematch_covers {
        let catalog = crate::kernels::load_catalog(platform_target(whole.platform));
        stage_trace = crate::fuse::select::annotate_specs(stage_trace, &catalog, &BTreeMap::new());
    }
    poem_ir::cover::verify_laminar(&stage_trace.covers, stage_trace.nodes.len())
        .map_err(|e| format!("stage {stage}: projected covers failed verify_laminar: {e:?}"))?;

    Ok(stage_trace)
}

#[cfg(test)]
mod tests {
    use super::*;
    use poem_ir::{Platform, Split};

    #[test]
    fn shared_tail_cut_forbidden_keeps_shared_cache_together() {
        // Real Gemma 4 E4B model has shared_tail (layers 24..42 borrow earlier KV caches).
        let dep = crate::catalog::deployment("gemma4(size=e4b)-bf16-kv-bf16")
            .expect("gemma4(size=e4b)-bf16-kv-bf16 in catalog");
        let trace = dep
            .recorded(Platform::Cuda)
            .expect("trace gemma4(size=e4b)");

        let forbidden = find_cut_forbidden_intervals(&trace);
        assert!(
            !forbidden.is_empty(),
            "gemma4(size=e4b) must detect shared_tail cut-forbidden intervals"
        );

        let stages = partition_stages(&trace, 2).expect("partition gemma4(size=e4b) into 2 stages");
        assert_eq!(stages.len(), 2);
        let cut_layer = stages[1].layer_start;
        for &(lo, hi) in &forbidden {
            assert!(
                !(lo < cut_layer && cut_layer <= hi),
                "cut at layer {cut_layer} violated forbidden interval ({lo}, {hi})"
            );
        }
    }

    #[test]
    fn projects_gemma4_qwen4_and_dsv41_passing_poem_ir_check() {
        // Verify real catalog models: Gemma 4 (tied + shared_tail), Qwen 4 (MoE + MTP),
        // DeepSeek-V4.1 (mHC + MoE + MLA).
        let cases = [
            (
                "gemma4(layers=6,size=e4b,vision=false)-bf16-kv-bf16",
                MeshPlan::new(2, 2, 1),
            ),
            (
                "qwen4(experts=16,layers=4,size=3p8_flash_next)-bf16-kv-bf16",
                MeshPlan::new(2, 2, 2),
            ),
            (
                "deepseek4(size=v4p1_flash_mini)-fp8b32a8g32-mxfp4a8g32-kv-bf16@proj=fp8b32a8g32,experts=mxfp4a8g32,table=mxfp8",
                MeshPlan::new(2, 2, 2),
            ),
        ];

        for (dep_name, mesh) in cases {
            let whole = crate::testing::deployment(dep_name)
                .recorded(Platform::Cuda)
                .unwrap_or_else(|e| panic!("trace `{dep_name}`: {}", e.0));
            let stages = project_all_stages(&whole, &mesh)
                .unwrap_or_else(|e| panic!("project `{dep_name}` with {mesh:?}: {e}"));
            assert_eq!(stages.len(), mesh.pp as usize);
            // Global Facts & decoder_layers must remain 100% invariant across every stage.
            for (s, proj) in stages.iter().enumerate() {
                assert_eq!(
                    proj.trace.facts, whole.facts,
                    "{dep_name} stage {s} facts drift"
                );
                assert_eq!(proj.global.decoder_layers, whole.decoder_layers());
                if s + 1 < mesh.pp as usize {
                    assert!(
                        proj.trace.nodes.iter().any(|n| matches!(
                            n.op,
                            Operation::Collective(Collective::Send { .. })
                        )),
                        "{dep_name} stage {s} must emit Collective::Send"
                    );
                }
                if s > 0 {
                    assert!(
                        proj.trace.nodes.iter().any(|n| matches!(
                            n.op,
                            Operation::Collective(Collective::Recv { .. })
                        )),
                        "{dep_name} stage {s} must emit Collective::Recv"
                    );
                }
            }
            // Verify tied embedding replication on Gemma 4.
            if dep_name.starts_with("gemma4") {
                assert!(
                    !stages[0].replicated_tied_params.is_empty(),
                    "gemma4 must replicate tied embeddings on Stage 0 and Stage P-1"
                );
                assert_eq!(
                    stages[0].replicated_tied_params,
                    stages[1].replicated_tied_params
                );
            }
            // Verify no Split::Inferred or dangling Def::Op(u32::MAX) survives.
            for proj in &stages {
                assert!(
                    proj.trace
                        .params
                        .iter()
                        .all(|p| !matches!(p.shard, Split::Inferred)),
                    "{dep_name}: Split::Inferred leaked into projected stage"
                );
                assert!(
                    proj.trace
                        .values
                        .iter()
                        .all(|v| !matches!(v.def, Def::Op(u32::MAX))),
                    "{dep_name}: dangling Def::Op(u32::MAX) leaked into projected stage"
                );
            }
        }
    }

    #[test]
    fn stage_builder_rejects_unmapped_op_and_tracks_head_vs_tail_costs() {
        let dep = crate::catalog::deployment("gemma4(layers=6,size=e4b,vision=false)-bf16-kv-bf16")
            .expect("gemma4 mini in catalog");
        let whole = dep.recorded(Platform::Cuda).unwrap();
        let (node_layers, total_layers) = effective_node_layers(&whole);
        let (_, head_w, tail_w) = layer_costs(&whole, &node_layers, total_layers);
        assert!(
            head_w > 0,
            "Stage 0 embedding bytes must be credited to head_w"
        );
        assert!(
            tail_w > 0,
            "Stage P-1 lm_head/norm bytes must be credited to tail_w"
        );

        // Directly verify StageBuilder returns Err instead of fabricating Def::Op(u32::MAX)
        // when asked to import a non-struct Def::Op from another stage.
        let val_stage: Vec<Option<u32>> = vec![Some(0); whole.values.len()];
        let mut b = StageBuilder::new(&whole, &val_stage, 1);
        let non_struct_op = whole
            .values
            .iter()
            .enumerate()
            .find(|(_, d)| matches!(d.def, Def::Op(_)) && !matches!(d.ty, Ty::Struct(_)))
            .map(|(i, _)| ValueId(i as u32))
            .expect("at least one tensor Def::Op");
        assert!(
            b.import_value(non_struct_op).is_err(),
            "unmapped cross-stage tensor Def::Op must return Err, never Def::Op(u32::MAX)"
        );
    }

    #[test]
    fn project_filters_banks_shifts_cover_hints_and_rematches_covers() {
        let dep = crate::catalog::deployment("gemma4(layers=6,size=e4b,vision=false)-bf16-kv-bf16")
            .expect("gemma4 mini in catalog");
        let whole_raw = dep.recorded(Platform::Cuda).unwrap();
        // Attach platform covers on the whole trace and inject a cross-stage hint
        // (spanning node 0 to the final node) plus a single-node stage-0 hint.
        let cat = crate::kernels::builtin_catalog("cuda");
        let mut whole = crate::fuse::select::annotate_specs(whole_raw, &cat, &BTreeMap::new());
        assert!(
            !whole.covers.is_empty(),
            "whole trace must have covers before PP projection"
        );
        whole.cover_hints.push(poem_ir::CoverHint {
            role: "cross_stage_should_drop".into(),
            nodes: 0..(whole.nodes.len() as u32),
        });
        // Add an unreferenced bank; projected stages must drop unreferenced banks.
        whole.banks.push(poem_ir::BankDecl {
            name: "unused.bank".into(),
            shape: vec![4, 4],
            dtype: poem_ir::Dtype::Bf16,
            shard: Split::Replicated,
            kind: poem_ir::BankKind::Experts,
        });

        let stages = project_all_stages(&whole, &MeshPlan::new(2, 1, 1)).expect("project PP=2");
        assert_eq!(stages.len(), 2);
        for (s, proj) in stages.iter().enumerate() {
            assert!(
                !proj.trace.banks.iter().any(|b| b.name == "unused.bank"),
                "stage {s} must drop unreferenced bank"
            );
            assert!(
                !proj
                    .trace
                    .cover_hints
                    .iter()
                    .any(|h| h.role == "cross_stage_should_drop"),
                "stage {s} must drop cross-stage cover_hint"
            );
            assert!(
                !proj.trace.covers.is_empty(),
                "stage {s} must re-match covers per projected stage"
            );
            assert_eq!(
                poem_ir::cover::verify_laminar(&proj.trace.covers, proj.trace.nodes.len()),
                Ok(()),
                "stage {s} covers must pass verify_laminar"
            );
        }
    }

    #[test]
    fn m9_rmsnorm_at_stage_boundary_stays_atomic_single_cut() {
        let dep = crate::catalog::deployment("qwen3(size=0p6b)-bf16-kv-bf16")
            .expect("qwen3(size=0p6b) in catalog");
        let whole = dep.recorded(Platform::Cuda).unwrap();
        let stages = project_all_stages(&whole, &MeshPlan::new(2, 1, 1)).expect("project PP=2");
        assert_eq!(stages.len(), 2);
        let always_sends: Vec<_> = stages[0]
            .trace
            .nodes
            .iter()
            .filter(|n| {
                matches!(n.op, Operation::Collective(Collective::Send { .. }))
                    && n.guard == poem_ir::Guard::Always
            })
            .collect();
        let always_recvs: Vec<_> = stages[1]
            .trace
            .nodes
            .iter()
            .filter(|n| {
                matches!(n.op, Operation::Collective(Collective::Recv { .. }))
                    && n.guard == poem_ir::Guard::Always
            })
            .collect();
        assert_eq!(
            always_sends.len(),
            1,
            "Stage 0 must send only the single unconditional residual stream (never split Stage 1's M9 RMSNorm)"
        );
        assert_eq!(always_recvs.len(), 1);
    }

    #[test]
    fn weighted_stage_partition_scales_and_respects_shared_tail() {
        // Qwen3-0.6B has 28 uniform decoder layers: 1:2:2 (and 64:128:128) must
        // assign noticeably fewer layers to Stage 0 than Stages 1 and 2, identically.
        let qdep = crate::catalog::deployment("qwen3(size=0p6b)-bf16-kv-bf16")
            .expect("qwen3(size=0p6b) in catalog");
        let qtrace = qdep.recorded(Platform::Cuda).unwrap();
        let w_small = partition_stages_weighted(&qtrace, 3, &[1, 2, 2]).expect("1:2:2 split");
        let w_gb = partition_stages_weighted(&qtrace, 3, &[64, 128, 128]).expect("64:128:128");
        assert_eq!(w_small, w_gb, "weighted partition must be scale-invariant");
        let l0 = w_small[0].layer_end - w_small[0].layer_start;
        let l1 = w_small[1].layer_end - w_small[1].layer_start;
        let l2 = w_small[2].layer_end - w_small[2].layer_start;
        assert_eq!(l0 + l1 + l2, 28);
        assert!(
            l0 < l1 && l0 < l2,
            "Stage 0 (weight 1) must hold fewer layers than Stages 1/2 (weight 2): {l0}/{l1}/{l2}"
        );
        assert!(partition_stages_weighted(&qtrace, 3, &[1, 0, 2]).is_err());
        assert!(partition_stages_weighted(&qtrace, 3, &[1, 2]).is_err());

        // Gemma 4 E4B weighted partition must still respect shared_tail forbidden intervals.
        let gdep = crate::catalog::deployment("gemma4(size=e4b)-bf16-kv-bf16")
            .expect("gemma4(size=e4b) in catalog");
        let gtrace = gdep.recorded(Platform::Cuda).unwrap();
        let forbidden = find_cut_forbidden_intervals(&gtrace);
        let gstages =
            partition_stages_weighted(&gtrace, 2, &[64, 256]).expect("gemma4 64:256 split");
        let cut = gstages[1].layer_start;
        for &(lo, hi) in &forbidden {
            assert!(
                !(lo < cut && cut <= hi),
                "weighted cut at {cut} violated forbidden interval ({lo}, {hi})"
            );
        }
    }

    #[test]
    fn non_uniform_tp_per_stage_projects_cleanly_with_replicated_boundaries() {
        for dep_name in [
            "qwen3(size=0p6b)-bf16-kv-bf16",
            "gemma4(layers=6,size=e4b,vision=false)-bf16-kv-bf16",
        ] {
            let dep = crate::catalog::deployment(dep_name)
                .unwrap_or_else(|| panic!("missing `{dep_name}`"));
            let whole = dep.recorded(Platform::Cuda).unwrap();

            for tp_per_stage in [vec![1, 2], vec![2, 1], vec![1, 2, 1]] {
                let pp = tp_per_stage.len() as u32;
                let mesh = MeshPlan::new(pp, 1, 1)
                    .with_stage_cuts(if pp == 2 {
                        StageCut::Weighted(vec![1, 2])
                    } else {
                        StageCut::Balanced
                    })
                    .with_tp_per_stage(tp_per_stage.clone());
                let stages = project_all_stages(&whole, &mesh).unwrap_or_else(|e| {
                    panic!("project `{dep_name}` tp_per_stage={tp_per_stage:?}: {e}")
                });
                assert_eq!(stages.len(), tp_per_stage.len());

                for (s, proj) in stages.iter().enumerate() {
                    let tp_s = tp_per_stage[s];
                    let has_tp_collective =
                        proj.trace.nodes.iter().any(
                            |n| matches!(n.op, Operation::Collective(ref c) if c.is_tp_reduce()),
                        );
                    if tp_s == 1 {
                        assert!(
                            !has_tp_collective,
                            "{dep_name} stage {s} (tp=1) must not emit TP collectives"
                        );
                    } else {
                        assert!(
                            has_tp_collective,
                            "{dep_name} stage {s} (tp={tp_s}) must emit TP collectives"
                        );
                    }
                    assert!(
                        proj.trace
                            .params
                            .iter()
                            .all(|p| !matches!(p.shard, Split::Inferred)),
                        "{dep_name} stage {s}: Split::Inferred leaked"
                    );
                    // On a sending TP>1 stage, no TP reduce may follow the final Send.
                    if s + 1 < tp_per_stage.len() && tp_s > 1 {
                        let last_send = proj
                            .trace
                            .nodes
                            .iter()
                            .rposition(|n| {
                                matches!(n.op, Operation::Collective(Collective::Send { .. }))
                            })
                            .expect("non-tail stage must emit Collective::Send");
                        assert!(
                            !proj.trace.nodes[last_send + 1..].iter().any(|n| {
                                matches!(n.op, Operation::Collective(ref c) if c.is_tp_reduce())
                            }),
                            "{dep_name} stage {s}: TP reduce appeared after Collective::Send"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn partition_based_layer_counts_and_explicit_cuts_without_node_layer() {
        for (dep_name, expected_layers) in [
            ("qwen3(size=0p6b)-bf16-kv-bf16", 28u32),
            ("llama3(size=8b)-bf16-kv-bf16", 32u32),
            ("gemma4(size=e4b)-bf16-kv-bf16", 42u32),
            ("gemma4(layers=6,size=e4b,vision=false)-bf16-kv-bf16", 6u32),
            (
                "qwen35(drafter=mtp,size=d0p8b)-vision-mtp-bf16-kv-bf16",
                24u32,
            ),
            (
                "qwen4(experts=16,layers=4,size=3p8_flash_next)-bf16-kv-bf16",
                4u32,
            ),
            (
                "deepseek4(size=v4p1_flash_mini)-fp8b32a8g32-mxfp4a8g32-kv-bf16@proj=fp8b32a8g32,experts=mxfp4a8g32,table=mxfp8",
                8u32,
            ),
            (
                "gpt_oss(experts=16,layers=5,size=20b)-bf16-mxfp4-kv-bf16@experts=mxfp4",
                5u32,
            ),
        ] {
            let whole = crate::testing::deployment(dep_name)
                .recorded(Platform::Cuda)
                .unwrap_or_else(|e| panic!("trace `{dep_name}`: {}", e.0));
            let (_, total) = effective_node_layers(&whole);
            assert_eq!(
                total, expected_layers,
                "{dep_name}: partition recovered blocks must match trunk depth without Node.layer"
            );
        }

        // Explicit --pp-cuts indexing must place layers 0..8 on Stage 0 and 8..28 on Stage 1.
        let qdep = crate::catalog::deployment("qwen3(size=0p6b)-bf16-kv-bf16")
            .expect("qwen3(size=0p6b) in catalog");
        let qwhole = qdep.recorded(Platform::Cuda).unwrap();
        let mesh =
            MeshPlan::new(2, 1, 1).with_stage_cuts(StageCut::Explicit(vec![(0, 8), (8, 28)]));
        let stages = project_all_stages(&qwhole, &mesh).expect("explicit 0:8,8:28");
        assert_eq!(stages[0].stage.layer_start, 0);
        assert_eq!(stages[0].stage.layer_end, 8);
        assert_eq!(stages[1].stage.layer_start, 8);
        assert_eq!(stages[1].stage.layer_end, 28);
        assert!(
            stages[0]
                .trace
                .params
                .iter()
                .any(|p| p.name.contains("layers.7."))
        );
        assert!(
            !stages[0]
                .trace
                .params
                .iter()
                .any(|p| p.name.contains("layers.8."))
        );
        assert!(
            stages[1]
                .trace
                .params
                .iter()
                .any(|p| p.name.contains("layers.8."))
        );
        assert!(
            !stages[1]
                .trace
                .params
                .iter()
                .any(|p| p.name.contains("layers.7."))
        );

        // Explicit expected_layers mismatch must be refused with the exact error
        // message (never silently guess).
        let mismatch =
            project_all_stages(&qwhole, &MeshPlan::new(2, 1, 1).with_expected_layers(24))
                .expect_err("expected_layers mismatch must fail");
        assert_eq!(mismatch, "PP cuts need 24 recovered blocks, found 28");

        // Models where `spatial::partition` does not recover 1 block per layer
        // (Kimi-K3 fresh=True AttnRes, Nemotron-H mixer-free E layers) must be
        // refused with `"PP cuts need N recovered blocks, found M"`.
        for (dep_name, expected_err) in [
            (
                "kimi_k3(experts=32,layers=8,size=2p8t)-bf16-mxfp4-kv-bf16@experts=mxfp4",
                "PP cuts need 8 recovered blocks, found 7",
            ),
            (
                "nemotron_h(layers=9,size=super)-bf16-nvfp4a4-e4m3tile128a8-kv-e4m3@proj=e4m3tile128a8,shared=e4m3tile128a8,experts=nvfp4a4",
                "PP cuts need 9 recovered blocks, found 5",
            ),
        ] {
            let dep = crate::testing::deployment(dep_name);
            let whole = dep.trace(Platform::Cuda);
            let expected = dep.deploy.layers.unwrap_or(dep.model.layers);
            let err = project_all_stages(
                &whole,
                &MeshPlan::new(2, 1, 1).with_expected_layers(expected),
            )
            .expect_err("recovered block mismatch must refuse PP");
            assert_eq!(err, expected_err, "{dep_name} error message");
        }
    }

    /// A program's drafting heads (`program(..., drafting = ["mtp"])`) are
    /// the trace's `drafting`: their own params and caches, no trunk
    /// layer's, and not the table the head shares with the trunk.
    #[test]
    fn the_drafting_heads_are_what_the_trace_states_them() {
        let whole =
            crate::testing::deployment("qwen35(drafter=mtp,size=d0p8b)-vision-mtp-bf16-kv-bf16")
                .recorded(Platform::Cuda)
                .unwrap_or_else(|e| panic!("{}", e.0));
        let params: BTreeSet<&str> = whole.params.iter().map(|p| p.name.as_str()).collect();
        let drafted: Vec<&str> = params
            .iter()
            .copied()
            .filter(|n| whole.drafting.contains(*n))
            .collect();
        assert!(!drafted.is_empty(), "the MTP head's params are drafting");
        assert!(
            drafted.iter().all(|n| n.starts_with("mtp.")),
            "only the head's own params draft: {drafted:?}"
        );
        assert!(
            params
                .iter()
                .filter(|n| n.starts_with("mtp."))
                .all(|n| whole.drafting.contains(*n)),
            "every param of the head drafts"
        );
        let plain = crate::testing::deployment("qwen35(size=d0p8b)-bf16-kv-bf16")
            .recorded(Platform::Cuda)
            .unwrap_or_else(|e| panic!("{}", e.0));
        assert!(plain.drafting.is_empty(), "{:?}", plain.drafting);
    }
}
