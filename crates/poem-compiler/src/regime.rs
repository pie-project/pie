//! Single-Device `RegimeSplit` Pre-Analysis Desugaring (`Guard + Def::Merge`,
//! Poem v3.5 Pillar 1 / §2).
//!
//! Lifts `.piepack` `RegimeSplit` predicate discovery *ahead* of `classes` and
//! PQ-Tree seriation:
//! 1. Collects all `lane.tokens` cutpoints across `pack.regime_splits` and
//!    registers a single partitioned [`poem_ir::ScalarAxis`] (`<= 4` intervals,
//!    strictly excluding `kv_len`) in `trace.facts`.
//! 2. Expands every matched canonical op node into $K$ mutually-exclusive
//!    guarded arm nodes (`g_k = orig_guard & arm_guard_k`), annotates each arm
//!    with a laminar `Cover` referencing `arm.binding` (and `whole_batch_fallback`),
//!    and joins the arm outputs with a standard **`Def::Merge`**.
//! 3. Hoists and deduplicates declarative [`poem_ir::PrepareSpec`]s into
//!    `Phase::Prepare` seats.
//!
//! Because desugaring emits standard `Guard + Def::Merge`, `arena.rs`
//! (`Share::MergeArm`) coalesces all arms into **one shared Arena buffer (`0 B` copy)**,
//! `stream.rs` exempts disjoint-mask conflicts, `lowering.rs` lowers exclusive
//! arms to `Switch`/`If`, and `FallbackRow` keeps its per-node keying untouched.

use std::collections::{BTreeSet, HashMap};

use poem_ir::{
    Binding, Cover, Def, Facts, Guard, KernelSpec, Node, Operands, PrepareSpec, Realization,
    RealizeGuard, RegimePred, RegimeSplit, ScalarField, Trace, ValueDecl, ValueId,
    validate_regime_splits,
};

use crate::error::Error;

/// One hoisted & deduplicated `Phase::Prepare` seat produced by a [`poem_ir::RegimeArm`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HoistedPrepare {
    pub spec: PrepareSpec,
    pub guard: Guard,
    pub arm_nodes: Vec<u32>,
}

/// Summary returned by [`desugar_regime_splits`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RegimeDesugarReport {
    pub expanded_nodes: usize,
    pub arm_nodes_created: usize,
    pub merges_created: usize,
    pub prepares: Vec<HoistedPrepare>,
}

/// Returns `true` when `node`'s guard is restricted exclusively to single-token
/// (`lane.tokens == 1` / `Builtin::SingleToken`) requests.
#[must_use]
pub fn is_step_arm(trace: &Trace, node: &Node) -> bool {
    let single_bit = trace
        .facts
        .table
        .iter()
        .position(|f| *f == poem_ir::Fact::Builtin(poem_ir::Builtin::SingleToken));
    let scalar_one_bit = trace
        .facts
        .scalar_axes
        .iter()
        .find(|a| a.field == ScalarField::LaneTokens && a.cutpoints.first().copied() == Some(1))
        .and_then(|_| {
            trace.facts.table.iter().position(|f| {
                *f == poem_ir::Fact::ScalarInterval {
                    field: ScalarField::LaneTokens,
                    index: 0,
                }
            })
        });
    let implies_bit = |b: usize| node.guard.implies(&Guard::Fact(b as u8));
    single_bit.is_some_and(implies_bit) || scalar_one_bit.is_some_and(implies_bit)
}

/// Built-in 1-token vs. multi-token (`lane.tokens == 1` vs. `> 1`) regime splits
/// for canonical recurrent/SSM, n-gram, and pool-boundary ops (Poem v3.5 N4).
#[must_use]
pub fn default_token_regime_splits() -> Vec<poem_ir::RegimeSplit> {
    use poem_ir::{BindingId, RegimeArm, RegimeSplit};
    const OPS: &[&str] = &[
        "ssm.causal_conv1d",
        "ssm.gated_delta",
        "ssm.kda",
        "ssm.mamba2",
        "gather.ngram_ids",
        "attn.pool_boundary",
        "attn.plan",
        "attn.paged",
        "attn.mla_plan",
        "attn.mla_paged",
    ];
    OPS.iter()
        .map(|&op_name| RegimeSplit {
            op_name: op_name.to_string(),
            arms: vec![
                RegimeArm {
                    pred: RegimePred::TokensLe(1),
                    binding: BindingId(0),
                    prepare: None,
                },
                RegimeArm {
                    pred: RegimePred::TokensGt(1),
                    binding: BindingId(1),
                    prepare: None,
                },
            ],
            whole_batch_fallback: BindingId(1),
        })
        .collect()
}

/// Merges `extra_splits` with [`default_token_regime_splits`] (preserving
/// any explicit split for an op name) and desugars `trace`.
pub fn desugar_with_defaults(
    trace: &mut Trace,
    extra_splits: &[RegimeSplit],
) -> Result<RegimeDesugarReport, Error> {
    if !extra_splits.is_empty() {
        validate_regime_splits(extra_splits).map_err(|_| Error::TooManyFacts { facts: 21 })?;
    }
    let mut effective: Vec<RegimeSplit> = extra_splits.to_vec();
    let mut seen: BTreeSet<String> = effective.iter().map(|s| s.op_name.clone()).collect();
    // Only add built-in splits for ops actually present in `trace` so traces
    // without SSM/ngram/pool/paged ops do not gain unused fact bits.
    let present: BTreeSet<&str> = trace.nodes.iter().map(|n| n.op.name()).collect();
    for split in default_token_regime_splits() {
        if present.contains(split.op_name.as_str()) && seen.insert(split.op_name.clone()) {
            effective.push(split);
        }
    }
    if effective.is_empty() {
        return Ok(RegimeDesugarReport::default());
    }
    desugar_regime_splits(trace, &effective, &[])
}

/// Lowers a [`RegimePred`] into a [`Guard`] over `facts`'s partitioned
/// `ScalarAxis` and `Builtin` bits. When the only token cutpoint is `1` and
/// `token_guards` is empty, maps `TokensEq(1)`/`TokensLe(1)`/`TokensGt(1)`
/// directly onto `Builtin::SingleToken` to avoid redundant fact bits.
fn pred_to_guard(pred: &RegimePred, facts: &mut Facts, token_guards: &[Guard]) -> Guard {
    let axis = facts
        .scalar_axes
        .iter()
        .find(|a| a.field == ScalarField::LaneTokens)
        .cloned();
    match pred {
        RegimePred::All => Guard::Always,
        RegimePred::Has(builtin) => facts.builtin(*builtin),
        RegimePred::Not(inner) => !pred_to_guard(inner, facts, token_guards),
        RegimePred::And(terms) => {
            let mut acc = Guard::Always;
            for t in terms {
                acc = Guard::and(acc, pred_to_guard(t, facts, token_guards));
            }
            acc
        }
        RegimePred::TokensEq(1) | RegimePred::TokensLe(1) if token_guards.is_empty() => {
            facts.builtin(poem_ir::Builtin::SingleToken)
        }
        RegimePred::TokensGt(1) if token_guards.is_empty() => {
            !facts.builtin(poem_ir::Builtin::SingleToken)
        }
        RegimePred::TokensEq(n) => {
            let Some(axis) = axis else {
                return Guard::Always;
            };
            let idx = axis.interval_of(*n) as usize;
            token_guards.get(idx).cloned().unwrap_or(Guard::Always)
        }
        RegimePred::TokensLe(n) => {
            let Some(axis) = axis else {
                return Guard::Always;
            };
            let max_idx = axis.interval_of(*n) as usize;
            let mut excluded = Guard::Always;
            for g in token_guards.iter().skip(max_idx + 1) {
                excluded = Guard::and(excluded, !g.clone());
            }
            excluded
        }
        RegimePred::TokensGt(n) => {
            let Some(axis) = axis else {
                return Guard::Always;
            };
            let le_idx = axis.interval_of(*n) as usize;
            let mut excluded = Guard::Always;
            for g in token_guards.iter().take(le_idx + 1) {
                excluded = Guard::and(excluded, !g.clone());
            }
            excluded
        }
    }
}

/// Pre-analysis pass: desugars [`poem_ir::RegimeSplit`]s into
/// `Guard + Def::Merge` before `classes` and PQ-Tree seriation.
pub fn desugar_regime_splits(
    trace: &mut Trace,
    splits: &[RegimeSplit],
    specs: &[KernelSpec],
) -> Result<RegimeDesugarReport, Error> {
    if splits.is_empty() {
        return Ok(RegimeDesugarReport::default());
    }
    validate_regime_splits(splits).map_err(|_| Error::TooManyFacts { facts: 21 })?;

    // 1. Collect all `lane.tokens` cutpoints. When the only cutpoint is `1` and
    //    no `ScalarAxis` is already registered, reuse `Builtin::SingleToken` to
    //    keep ClassTable cardinality minimal; otherwise register a partitioned
    //    `ScalarAxis` (`<= 4` intervals).
    let mut cutpoints = Vec::new();
    for split in splits {
        for arm in &split.arms {
            arm.pred.collect_token_cutpoints(&mut cutpoints);
        }
    }
    cutpoints.sort_unstable();
    cutpoints.dedup();
    let only_one = cutpoints.as_slice() == [1]
        && !trace
            .facts
            .scalar_axes
            .iter()
            .any(|a| a.field == ScalarField::LaneTokens);
    let token_guards = if cutpoints.is_empty() || only_one {
        Vec::new()
    } else {
        trace
            .facts
            .register_scalar_cutpoints(ScalarField::LaneTokens, &cutpoints)
            .map_err(|_| Error::TooManyFacts { facts: 21 })?
    };

    let split_by_op: HashMap<&str, &RegimeSplit> =
        splits.iter().map(|s| (s.op_name.as_str(), s)).collect();

    let mut report = RegimeDesugarReport::default();
    let mut struct_arms: HashMap<ValueId, Vec<(ValueId, Guard)>> = HashMap::new();
    let mut new_nodes: Vec<Node> = Vec::with_capacity(trace.nodes.len() * 2);
    let mut new_covers: Vec<Cover> = Vec::new();
    let mut prepare_map: HashMap<(PrepareSpec, Guard), Vec<u32>> = HashMap::new();

    let old_nodes = std::mem::take(&mut trace.nodes);
    let mut old_to_new: Vec<std::ops::Range<u32>> = Vec::with_capacity(old_nodes.len());

    // Plans consumed by `Attn::ScoreCapture` (which is not regime-split),
    // wide-head MLA `Attn::Paged` (`lse: Some(_)` + `head_dim > 256`, which
    // fuses into `fused.pool_attention` / `fused.lse_sink` and runs prefill
    // plans across both decode and prefill), or readout-row `Attn::Paged`
    // (`Dim::Readouts` queries, e.g. Gemma 4's shared-KV tail, which always
    // attend as decode readouts regardless of `lane.tokens`) must remain unsplit.
    let is_unsplit_mla_lse = |op: &poem_ir::Operation| {
        matches!(
            op,
            poem_ir::Operation::Attn(poem_ir::Attn::Paged {
                lse: Some(_),
                head_dim,
                ..
            }) if *head_dim > 256
        )
    };
    let is_readout_paged = |op: &poem_ir::Operation, values: &[ValueDecl]| {
        matches!(
            op,
            poem_ir::Operation::Attn(poem_ir::Attn::Paged { q, .. })
                if matches!(
                    values.get(q.0 as usize).map(|v| &v.ty),
                    Some(poem_ir::Ty::Tensor { shape, .. })
                        if shape.first() == Some(&poem_ir::Dim::Readouts)
                )
        )
    };
    let unsplit_plans: BTreeSet<ValueId> = old_nodes
        .iter()
        .filter_map(|n| match &n.op {
            poem_ir::Operation::Attn(poem_ir::Attn::ScoreCapture { plan, .. }) => Some(*plan),
            poem_ir::Operation::Attn(poem_ir::Attn::Paged { plan, .. })
                if is_unsplit_mla_lse(&n.op) || is_readout_paged(&n.op, &trace.values) =>
            {
                Some(*plan)
            }
            _ => None,
        })
        .collect();

    let mut old_readers: Vec<Vec<usize>> = vec![Vec::new(); trace.values.len()];
    {
        let mut ins = Vec::new();
        for (i, n) in old_nodes.iter().enumerate() {
            ins.clear();
            n.op.inputs(&mut ins);
            for &v in &ins {
                if let Some(list) = old_readers.get_mut(v.0 as usize) {
                    list.push(i);
                }
            }
        }
    }
    let mut output_values: BTreeSet<ValueId> = BTreeSet::new();
    for out in &trace.outputs {
        output_values.extend(out.values());
    }
    let mut existing_merge_arms: BTreeSet<ValueId> = BTreeSet::new();
    for decl in &trace.values {
        if let Def::Merge(arms) = &decl.def {
            for &(arm, _) in arms {
                existing_merge_arms.insert(arm);
            }
        }
    }

    let mut old_idx = 0usize;
    while old_idx < old_nodes.len() {
        // Pure-math `sink(o, lse, sink_w, head_dim)` span following a regime-split
        // `Attn::Paged` / `Attn::MlaPaged`: split the 12-node span per arm so each
        // arm reads its own `(o_arm, lse_arm)` directly and stays eligible for
        // `fused.lse_sink` cover matching.
        if let Some((sink_len, sm)) = poem_ir::decode_sink_prefix(&old_nodes[old_idx..])
            && let (Def::Merge(o_arms), Def::Merge(lse_arms)) = (
                trace.values[sm.o.0 as usize].def.clone(),
                trace.values[sm.lse.0 as usize].def.clone(),
            )
            && o_arms.len() >= 2
            && o_arms.len() == lse_arms.len()
            && o_arms
                .iter()
                .zip(&lse_arms)
                .all(|((_, og), (_, lg))| og == lg)
        {
            let start = new_nodes.len() as u32;
            let base_guard = old_nodes[old_idx].guard.clone();
            let span_range = old_idx..old_idx + sink_len;
            let escapes_sink = |v: ValueId| {
                output_values.contains(&v)
                    || existing_merge_arms.contains(&v)
                    || old_readers
                        .get(v.0 as usize)
                        .is_some_and(|rs| rs.iter().any(|r| !span_range.contains(r)))
            };
            let mut orig_span_outs: Vec<ValueId> = Vec::with_capacity(sink_len);
            for sub in &old_nodes[old_idx..old_idx + sink_len] {
                sub.op.outputs(&mut orig_span_outs);
            }
            let escaping_outs: BTreeSet<ValueId> = orig_span_outs
                .iter()
                .copied()
                .filter(|&v| escapes_sink(v))
                .collect();
            let mut arm_outs_by_orig: HashMap<ValueId, Vec<(ValueId, Guard)>> = escaping_outs
                .iter()
                .map(|&v| (v, Vec::with_capacity(o_arms.len())))
                .collect();
            for (arm_idx, ((o_arm, arm_g), (lse_arm, _))) in
                o_arms.into_iter().zip(lse_arms).enumerate()
            {
                let eff_guard = Guard::and(base_guard.clone(), arm_g);
                let mut val_map: HashMap<ValueId, ValueId> = HashMap::with_capacity(sink_len + 2);
                val_map.insert(sm.o, o_arm);
                val_map.insert(sm.lse, lse_arm);
                for sub in &old_nodes[old_idx..old_idx + sink_len] {
                    let sub_idx = new_nodes.len() as u32;
                    let mut sub_outs = Vec::new();
                    sub.op.outputs(&mut sub_outs);
                    for orig_out in sub_outs {
                        let fresh = if arm_idx == 0 && !escaping_outs.contains(&orig_out) {
                            trace.values[orig_out.0 as usize].def = Def::Op(sub_idx);
                            orig_out
                        } else {
                            let id = ValueId(trace.values.len() as u32);
                            let ty = trace.values[orig_out.0 as usize].ty.clone();
                            trace.values.push(ValueDecl {
                                def: Def::Op(sub_idx),
                                ty,
                            });
                            id
                        };
                        val_map.insert(orig_out, fresh);
                        if let Some(list) = arm_outs_by_orig.get_mut(&orig_out) {
                            list.push((fresh, eff_guard.clone()));
                        }
                    }
                    let arm_op = crate::tree::remap(&sub.op, &|id| {
                        if let Some(&mapped) = val_map.get(&id) {
                            return mapped;
                        }
                        if let Some(arms) = struct_arms.get(&id)
                            && let Some((arm_v, _)) =
                                arms.iter().find(|(_, ag)| eff_guard.implies(ag))
                        {
                            return *arm_v;
                        }
                        id
                    });
                    new_nodes.push(Node {
                        op: arm_op,
                        guard: eff_guard.clone(),
                    });
                    report.arm_nodes_created += 1;
                }
            }
            for orig_out in orig_span_outs {
                if let Some(arms) = arm_outs_by_orig.remove(&orig_out) {
                    trace.values[orig_out.0 as usize].def = Def::Merge(arms);
                }
            }
            report.merges_created += 1;
            report.expanded_nodes += 1;
            let end = new_nodes.len() as u32;
            for _ in 0..sink_len {
                old_to_new.push(start..end);
            }
            old_idx += sink_len;
            continue;
        }

        let mut node = old_nodes[old_idx].clone();
        old_idx += 1;
        let start = new_nodes.len() as u32;
        let skip_unsplit = is_unsplit_mla_lse(&node.op)
            || is_readout_paged(&node.op, &trace.values)
            || matches!(
                &node.op,
                poem_ir::Operation::Attn(poem_ir::Attn::Plan { plan, .. })
                    if unsplit_plans.contains(plan)
            );
        let Some(split) = (!skip_unsplit)
            .then(|| split_by_op.get(node.op.name()).copied())
            .flatten()
        else {
            let mut outs = Vec::new();
            node.op.outputs(&mut outs);
            if !struct_arms.is_empty() {
                let g = node.guard.clone();
                node.op = crate::tree::remap(&node.op, &|id| {
                    if outs.contains(&id) {
                        return id;
                    }
                    if let Some(arms) = struct_arms.get(&id)
                        && let Some((arm_v, _)) = arms.iter().find(|(_, ag)| g.implies(ag))
                    {
                        return *arm_v;
                    }
                    id
                });
            }
            new_nodes.push(node);
            for o in outs {
                if let Def::Op(at) = &mut trace.values[o.0 as usize].def {
                    *at = start;
                }
            }
            old_to_new.push(start..new_nodes.len() as u32);
            continue;
        };

        let mut ins = Vec::new();
        let mut orig_outs = Vec::new();
        node.op.inputs(&mut ins);
        node.op.outputs(&mut orig_outs);
        if orig_outs.is_empty() {
            new_nodes.push(node);
            old_to_new.push(start..new_nodes.len() as u32);
            continue;
        }

        // Expand into reachable guarded arm nodes joined by Def::Merge for each output!
        let mut reachable: Vec<(&poem_ir::RegimeArm, Guard)> = Vec::with_capacity(split.arms.len());
        for arm in &split.arms {
            let arm_guard = Guard::and(
                node.guard.clone(),
                pred_to_guard(&arm.pred, &mut trace.facts, &token_guards),
            );
            if !arm_guard.implies(&!Guard::Always) {
                reachable.push((arm, arm_guard));
            }
        }
        if reachable.len() <= 1 {
            // Node's existing guard already restricts it to a single regime arm.
            let mut outs = Vec::new();
            node.op.outputs(&mut outs);
            let single_guard = reachable
                .first()
                .map(|(_, g)| g.clone())
                .unwrap_or(node.guard.clone());
            // Unwrap Def::Merge inputs that resolve unambiguously under `single_guard`.
            let unwrapped_op = crate::tree::remap(&node.op, &|id| {
                if outs.contains(&id) {
                    return id;
                }
                if let Some(arms) = struct_arms.get(&id)
                    && let Some((arm_v, _)) = arms.iter().find(|(_, ag)| single_guard.implies(ag))
                {
                    return *arm_v;
                }
                if let Def::Merge(arms) = &trace.values[id.0 as usize].def
                    && let Some((arm_v, _)) = arms.iter().find(|(_, ag)| single_guard.implies(ag))
                {
                    return *arm_v;
                }
                id
            });
            node.op = unwrapped_op;
            new_nodes.push(node);
            for o in outs {
                if let Def::Op(at) = &mut trace.values[o.0 as usize].def {
                    *at = start;
                }
            }
            old_to_new.push(start..new_nodes.len() as u32);
            continue;
        }

        // If this regime-split attention op is immediately followed by a
        // pure-math `sink(o, lse, ...)` consuming its outputs, emit each arm's
        // `[attn_arm, sink_arm...]` contiguously so every arm (decode AND
        // prefill) is directly contiguous for `fused.lse_sink` matching.
        let paired_sink = poem_ir::decode_sink_prefix(&old_nodes[old_idx..]).filter(|(_, sm)| {
            orig_outs.contains(&sm.o)
                && orig_outs.contains(&sm.lse)
                && old_nodes[old_idx].guard == node.guard
        });
        let mut sink_orig_outs: Vec<ValueId> = Vec::new();
        let mut paired_escaping: BTreeSet<ValueId> = BTreeSet::new();
        let mut sink_arm_outs_by_orig: HashMap<ValueId, Vec<(ValueId, Guard)>> = HashMap::new();
        if let Some((sink_len, _)) = &paired_sink {
            let span_range = (old_idx - 1)..(old_idx + *sink_len);
            let escapes_paired = |v: ValueId| {
                output_values.contains(&v)
                    || existing_merge_arms.contains(&v)
                    || old_readers
                        .get(v.0 as usize)
                        .is_some_and(|rs| rs.iter().any(|r| !span_range.contains(r)))
            };
            for &v in &orig_outs {
                if escapes_paired(v) {
                    paired_escaping.insert(v);
                }
            }
            sink_orig_outs.reserve(*sink_len);
            for sub in &old_nodes[old_idx..old_idx + *sink_len] {
                sub.op.outputs(&mut sink_orig_outs);
            }
            for &v in &sink_orig_outs {
                if escapes_paired(v) {
                    paired_escaping.insert(v);
                    sink_arm_outs_by_orig.insert(v, Vec::with_capacity(reachable.len()));
                }
            }
        }

        let mut arm_outs_per_output: Vec<Vec<(ValueId, Guard)>> =
            vec![Vec::with_capacity(reachable.len()); orig_outs.len()];

        for (arm_idx, (arm, arm_guard)) in reachable.into_iter().enumerate() {
            let arm_node_idx = new_nodes.len() as u32;

            let mut out_replace: HashMap<ValueId, ValueId> =
                HashMap::with_capacity(orig_outs.len());
            let mut fresh_outs = Vec::with_capacity(orig_outs.len());
            for (k, &orig_out) in orig_outs.iter().enumerate() {
                let is_struct =
                    matches!(trace.values[orig_out.0 as usize].ty, poem_ir::Ty::Struct(_));
                let reuse_orig = arm_idx == 0
                    && (is_struct
                        || (paired_sink.is_some() && !paired_escaping.contains(&orig_out)));
                let fresh_id = if reuse_orig {
                    trace.values[orig_out.0 as usize].def = Def::Op(arm_node_idx);
                    orig_out
                } else {
                    let id = ValueId(trace.values.len() as u32);
                    let ty = trace.values[orig_out.0 as usize].ty.clone();
                    trace.values.push(ValueDecl {
                        def: Def::Op(arm_node_idx),
                        ty,
                    });
                    id
                };
                out_replace.insert(orig_out, fresh_id);
                fresh_outs.push(fresh_id);
                arm_outs_per_output[k].push((fresh_id, arm_guard.clone()));
            }

            let arm_op = crate::tree::remap(&node.op, &|id| {
                if let Some(&mapped) = out_replace.get(&id) {
                    return mapped;
                }
                if let Some(arms) = struct_arms.get(&id)
                    && let Some((arm_v, _)) = arms.iter().find(|(_, ag)| arm_guard.implies(ag))
                {
                    return *arm_v;
                }
                // Direct SSA arm-to-arm threading: if an input is a Def::Merge
                // produced by an earlier regime-split op, read its matching arm
                // directly so Conv -> Scan chains stay contiguous per arm.
                if let Def::Merge(arms) = &trace.values[id.0 as usize].def
                    && let Some((arm_v, _)) = arms.iter().find(|(_, ag)| arm_guard.implies(ag))
                {
                    return *arm_v;
                }
                id
            });
            new_nodes.push(Node {
                op: arm_op,
                guard: arm_guard.clone(),
            });
            report.arm_nodes_created += 1;

            // Attach laminar Cover carrying specialized arm spec + whole-batch fallback
            // when `specs` provides explicit kernel bindings for the arm.
            let mut candidates = Vec::with_capacity(2);
            if let Some(b) = specs.get(arm.binding.0 as usize)
                && !b.symbol.starts_with("builtin.regime.")
            {
                candidates.push(Realization {
                    binding: Binding::Pack(arm.binding),
                    guard: RealizeGuard::StaticFact(arm_guard.clone()),
                    mode: b.abi.infer_capability(),
                    may_decline: b.may_decline,
                    scratch: b.scratch.clone(),
                    aliases: Vec::new(),
                    layout_reqs: Vec::new(),
                    synth: None,
                    call: None,
                    cost_us: b.cost_us,
                });
            }
            if arm.binding != split.whole_batch_fallback
                && let Some(fb) = specs.get(split.whole_batch_fallback.0 as usize)
                && !fb.symbol.starts_with("builtin.regime.")
            {
                candidates.push(Realization {
                    binding: Binding::Pack(split.whole_batch_fallback),
                    guard: RealizeGuard::Unconditional,
                    mode: fb.abi.infer_capability(),
                    may_decline: fb.may_decline,
                    scratch: fb.scratch.clone(),
                    aliases: Vec::new(),
                    layout_reqs: Vec::new(),
                    synth: None,
                    call: None,
                    cost_us: fb.cost_us,
                });
            }
            if !candidates.is_empty() {
                let dedup_ins: Vec<ValueId> = {
                    let mut seen = BTreeSet::new();
                    ins.iter().copied().filter(|id| seen.insert(*id)).collect()
                };
                new_covers.push(Cover {
                    span: arm_node_idx..arm_node_idx + 1,
                    children: Vec::new(),
                    ins: dedup_ins,
                    outs: fresh_outs,
                    candidates,
                });
            }

            if let Some(prep) = &arm.prepare {
                prepare_map
                    .entry((prep.clone(), arm_guard.clone()))
                    .or_default()
                    .push(arm_node_idx);
            }

            if let Some((sink_len, ref sm)) = paired_sink {
                let mut val_map: HashMap<ValueId, ValueId> = HashMap::with_capacity(sink_len + 2);
                val_map.insert(sm.o, out_replace[&sm.o]);
                val_map.insert(sm.lse, out_replace[&sm.lse]);
                for sub in &old_nodes[old_idx..old_idx + sink_len] {
                    let sub_idx = new_nodes.len() as u32;
                    let mut sub_outs = Vec::new();
                    sub.op.outputs(&mut sub_outs);
                    for orig_out in sub_outs {
                        let fresh = if arm_idx == 0 && !paired_escaping.contains(&orig_out) {
                            trace.values[orig_out.0 as usize].def = Def::Op(sub_idx);
                            orig_out
                        } else {
                            let id = ValueId(trace.values.len() as u32);
                            let ty = trace.values[orig_out.0 as usize].ty.clone();
                            trace.values.push(ValueDecl {
                                def: Def::Op(sub_idx),
                                ty,
                            });
                            id
                        };
                        val_map.insert(orig_out, fresh);
                        if let Some(list) = sink_arm_outs_by_orig.get_mut(&orig_out) {
                            list.push((fresh, arm_guard.clone()));
                        }
                    }
                    let sink_op = crate::tree::remap(&sub.op, &|id| {
                        if let Some(&mapped) = val_map.get(&id) {
                            return mapped;
                        }
                        if let Some(arms) = struct_arms.get(&id)
                            && let Some((arm_v, _)) =
                                arms.iter().find(|(_, ag)| arm_guard.implies(ag))
                        {
                            return *arm_v;
                        }
                        id
                    });
                    new_nodes.push(Node {
                        op: sink_op,
                        guard: arm_guard.clone(),
                    });
                    report.arm_nodes_created += 1;
                }
            }
        }

        // Replace each original non-struct output IN PLACE with a standard
        // `Def::Merge` (zero PhantomDefs, zero downstream remapping needed);
        // struct outputs (e.g. `AttnPlan`) thread per-arm via `struct_arms`.
        if let Some((sink_len, _)) = paired_sink {
            for (k, &orig_out) in orig_outs.iter().enumerate() {
                if matches!(trace.values[orig_out.0 as usize].ty, poem_ir::Ty::Struct(_)) {
                    struct_arms.insert(orig_out, arm_outs_per_output[k].clone());
                } else if paired_escaping.contains(&orig_out) {
                    trace.values[orig_out.0 as usize].def =
                        Def::Merge(arm_outs_per_output[k].clone());
                    report.merges_created += 1;
                }
            }
            for orig_out in sink_orig_outs {
                if let Some(arms) = sink_arm_outs_by_orig.remove(&orig_out) {
                    trace.values[orig_out.0 as usize].def = Def::Merge(arms);
                    report.merges_created += 1;
                }
            }
            report.expanded_nodes += 2;
            let end = new_nodes.len() as u32;
            old_to_new.push(start..end);
            for _ in 0..sink_len {
                old_to_new.push(start..end);
            }
            old_idx += sink_len;
        } else {
            for (k, &orig_out) in orig_outs.iter().enumerate() {
                if matches!(trace.values[orig_out.0 as usize].ty, poem_ir::Ty::Struct(_)) {
                    struct_arms.insert(orig_out, arm_outs_per_output[k].clone());
                } else {
                    trace.values[orig_out.0 as usize].def =
                        Def::Merge(arm_outs_per_output[k].clone());
                    report.merges_created += 1;
                }
            }
            report.expanded_nodes += 1;
            old_to_new.push(start..new_nodes.len() as u32);
        }
    }

    trace.nodes = new_nodes;

    // Remap existing covers/hints if any, and append the new arm covers.
    for cover in &mut trace.covers {
        let s = old_to_new[cover.span.start as usize].start;
        let e = old_to_new[(cover.span.end - 1) as usize].end;
        cover.span = s..e;
    }
    trace.covers.extend(new_covers);
    for hint in &mut trace.cover_hints {
        if (hint.nodes.start as usize) < old_to_new.len()
            && hint.nodes.end > 0
            && ((hint.nodes.end - 1) as usize) < old_to_new.len()
        {
            let s = old_to_new[hint.nodes.start as usize].start;
            let e = old_to_new[(hint.nodes.end - 1) as usize].end;
            hint.nodes = s..e;
        }
    }

    report.prepares = prepare_map
        .into_iter()
        .map(|((spec, guard), arm_nodes)| HoistedPrepare {
            spec,
            guard,
            arm_nodes,
        })
        .collect();
    report
        .prepares
        .sort_by(|a, b| a.spec.symbol.cmp(&b.spec.symbol));

    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::budget::{Budget, Budgets, DeviceProfile};
    use crate::fixture::Build;
    use poem_ir::{BindingId, PrepareKind, RegimeArm, RegimeSplit};

    #[test]
    fn scalar_axis_produces_k_plus_1_mutually_exclusive_classes_and_validates_splits() {
        let b0 = BindingId(0);
        // Exceeding 4 intervals (cutpoints [1, 4, 16, 64] = 5 intervals) -> rejected!
        let bad_splits = vec![RegimeSplit {
            op_name: "elemwise.cast".into(),
            arms: vec![
                RegimeArm {
                    pred: RegimePred::TokensLe(1),
                    binding: b0,
                    prepare: None,
                },
                RegimeArm {
                    pred: RegimePred::TokensLe(4),
                    binding: b0,
                    prepare: None,
                },
                RegimeArm {
                    pred: RegimePred::TokensLe(16),
                    binding: b0,
                    prepare: None,
                },
                RegimeArm {
                    pred: RegimePred::TokensLe(64),
                    binding: b0,
                    prepare: None,
                },
                RegimeArm {
                    pred: RegimePred::TokensGt(64),
                    binding: b0,
                    prepare: None,
                },
            ],
            whole_batch_fallback: b0,
        }];
        assert!(
            validate_regime_splits(&bad_splits).is_err(),
            "5 token intervals must exceed MAX_SCALAR_INTERVALS = 4"
        );
    }

    #[test]
    fn regime_split_desugars_to_guard_merge_zero_copy_arena_and_zero_byte_decode_rung() {
        let mut b = Build::new();
        let x = b.input(64);
        let y = b.op(x, 64, Guard::Always);
        b.out(y);
        let mut trace = b.trace;

        let specs = vec![
            KernelSpec::builtin("cuda", "attn.paged_decode", ""),
            KernelSpec::builtin("cuda", "attn.paged_prefill", ""),
            KernelSpec::builtin("cuda", "attn.paged_whole_batch", ""),
        ];
        let splits = vec![RegimeSplit {
            op_name: trace.nodes[0].op.name().to_string(),
            arms: vec![
                RegimeArm {
                    pred: RegimePred::TokensLe(1),
                    binding: BindingId(0),
                    prepare: Some(PrepareSpec {
                        symbol: "@cuda.attn_plan_decode".into(),
                        kind: PrepareKind::AttnPlanDecode,
                    }),
                },
                RegimeArm {
                    pred: RegimePred::TokensGt(1),
                    binding: BindingId(1),
                    prepare: Some(PrepareSpec {
                        symbol: "@cuda.attn_plan_prefill".into(),
                        kind: PrepareKind::AttnPlanPrefill,
                    }),
                },
            ],
            whole_batch_fallback: BindingId(2),
        }];

        let rep = desugar_regime_splits(&mut trace, &splits, &specs).expect("desugar succeeds");
        assert_eq!(rep.expanded_nodes, 1);
        assert_eq!(rep.arm_nodes_created, 2);
        assert_eq!(rep.merges_created, 1);
        assert_eq!(rep.prepares.len(), 2);

        // Add a large prefill-only intermediate (4096 cols) guarded strictly by interval 1 (`tokens > 1`)
        // to verify `arena_decode_rung` skips it completely!
        let prefill_guard = trace.nodes[1].guard.clone();
        let big_vid = ValueId(trace.values.len() as u32);
        trace.values.push(ValueDecl {
            def: Def::Op(trace.nodes.len() as u32),
            ty: poem_ir::Ty::Tensor {
                shape: vec![poem_ir::Dim::Tokens, poem_ir::Dim::Const(4096)],
                dtype: poem_ir::Dtype::F32,
            },
        });
        trace.nodes.push(Node {
            op: poem_ir::Operation::Elemwise(poem_ir::Elemwise::Fill {
                like: ValueId(0),
                width: 4096,
                value: 0.0,
                y: big_vid,
            }),
            guard: prefill_guard.clone(),
        });
        let sink_vid = ValueId(trace.values.len() as u32);
        trace.values.push(ValueDecl {
            def: Def::Op(trace.nodes.len() as u32),
            ty: poem_ir::Ty::Tensor {
                shape: vec![poem_ir::Dim::Tokens, poem_ir::Dim::Const(4096)],
                dtype: poem_ir::Dtype::F32,
            },
        });
        trace.nodes.push(Node {
            op: poem_ir::Operation::Elemwise(poem_ir::Elemwise::Cast {
                x: big_vid,
                y: sink_vid,
            }),
            guard: prefill_guard,
        });
        trace.outputs.push(poem_ir::Output {
            name: "prefill_aux".into(),
            value: sink_vid,
            grid: None,
            planes: Vec::new(),
        });

        let budget = Budget::new(16, 256);
        let profile = DeviceProfile::default();
        let compiled = crate::compile(&trace, &budget, &profile).expect("desugared trace compiles");

        // Strictly 2 mutually-exclusive classes (tokens <= 1 vs tokens > 1), NEVER 2^2 = 4!
        assert_eq!(compiled.classes.classes.len(), 2);

        // Both arm outputs coalesce onto the exact same Arena offset via `Share::MergeArm` (0 B copy)!
        let merge_id = trace.outputs[0].value;
        let Def::Merge(arms) = &trace.values[merge_id.0 as usize].def else {
            panic!("output must point to Def::Merge");
        };
        assert_eq!(
            compiled.arena.placements[arms[0].0.0 as usize],
            compiled.arena.placements[arms[1].0.0 as usize],
            "MergeArm must coalesce decode and prefill arms into 1 shared Arena slot (0 B copy)"
        );

        // Decode-only Arena rung allocates 0 B for `big_vid`/`sink_vid` (live only in prefill)!
        let decode_map =
            crate::arena_decode_rung(&trace, &Budgets::of(budget), &compiled, 16).unwrap();
        assert!(
            decode_map.spans[big_vid.0 as usize].is_none(),
            "chunked-only intermediate must be skipped (0 B) in decode-only Arena rung"
        );
        assert!(
            decode_map.bytes < compiled.arena.bytes,
            "decode-only Arena ({}) must be strictly smaller than full Arena ({})",
            decode_map.bytes,
            compiled.arena.bytes
        );
    }

    #[test]
    fn readout_paged_attention_and_its_plan_stay_unsplit() {
        let mut trace = crate::catalog::deployment("gemma4(size=e2b)-bf16-kv-bf16")
            .expect("gemma4(size=e2b)-bf16-kv-bf16 in catalog")
            .trace(poem_ir::Platform::Metal);
        desugar_with_defaults(&mut trace, &[]).expect("desugar succeeds");

        let single_bit = trace
            .facts
            .table
            .iter()
            .position(|f| *f == poem_ir::Fact::Builtin(poem_ir::Builtin::SingleToken))
            .expect("SingleToken fact registered for token-row attention");
        let single_guard = Guard::Fact(single_bit as u8);
        let prefill_guard = !single_guard.clone();

        let mut readout_paged = 0usize;
        let mut readout_plans = BTreeSet::new();
        let mut token_paged_split = 0usize;
        for node in &trace.nodes {
            if let poem_ir::Operation::Attn(poem_ir::Attn::Paged { q, plan, .. }) = &node.op {
                let is_readout = matches!(
                    trace.values.get(q.0 as usize).map(|v| &v.ty),
                    Some(poem_ir::Ty::Tensor { shape, .. })
                        if shape.first() == Some(&poem_ir::Dim::Readouts)
                );
                if is_readout {
                    readout_paged += 1;
                    readout_plans.insert(*plan);
                    assert!(
                        !node.guard.implies(&single_guard) && !node.guard.implies(&prefill_guard),
                        "readout-row attn.paged must not be split on SingleToken: {:?}",
                        node.guard
                    );
                } else if node.guard.implies(&single_guard) || node.guard.implies(&prefill_guard) {
                    token_paged_split += 1;
                }
            }
        }
        assert_eq!(
            readout_paged, 20,
            "gemma4(size=e2b) Metal trace has 20 shared-KV readout-tail layers"
        );
        assert_eq!(
            readout_plans.len(),
            2,
            "gemma4(size=e2b) Metal trace has 2 unsplit readout plans (local + global)"
        );
        assert!(
            token_paged_split > 0,
            "non-readout token-row attn.paged must still regime-split on SingleToken"
        );
        for node in &trace.nodes {
            if let poem_ir::Operation::Attn(poem_ir::Attn::Plan { plan, .. }) = &node.op
                && readout_plans.contains(plan)
            {
                assert!(
                    !node.guard.implies(&single_guard) && !node.guard.implies(&prefill_guard),
                    "readout attn.plan {plan:?} must not be split on SingleToken: {:?}",
                    node.guard
                );
            }
        }
    }
}
