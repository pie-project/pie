//! Parts the ops whose one-token rows an engine runs otherwise than a prompt's
//! ([`PARTED`]) from the rest, ahead of the classes: each becomes two nodes,
//! guarded by `Builtin::SingleToken` and by its negation, joined by a
//! `Def::Merge` of what they make, which one arena column holds.

use std::collections::{BTreeSet, HashMap};

use poem_ir::{Def, Guard, Node, Operands, ScalarField, Trace, ValueDecl, ValueId};

use crate::error::Error;

/// What [`desugar_with_defaults`] did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RegimeDesugarReport {
    pub expanded_nodes: usize,
    pub arm_nodes_created: usize,
    pub merges_created: usize,
    /// None: backend-cuda says how many.
    pub prepares: Vec<()>,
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

/// The ops parted: the recurrences, the n-gram ids, the pools' boundaries and
/// the attentions with their plans.
const PARTED: &[&str] = &[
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

/// Parts each op of [`PARTED`] of `trace` by whether a lane brings one token.
/// A trace of none gains no fact.
pub fn desugar_with_defaults(
    trace: &mut Trace,
    _extra: &[()],
) -> Result<RegimeDesugarReport, Error> {
    let parted = |node: &Node| PARTED.contains(&node.op.name());
    if !trace.nodes.iter().any(parted) {
        return Ok(RegimeDesugarReport::default());
    }

    let mut report = RegimeDesugarReport::default();
    let mut struct_arms: HashMap<ValueId, Vec<(ValueId, Guard)>> = HashMap::new();
    let mut new_nodes: Vec<Node> = Vec::with_capacity(trace.nodes.len() * 2);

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
        if skip_unsplit || !parted(&node) {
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
        }

        let mut orig_outs = Vec::new();
        node.op.outputs(&mut orig_outs);
        if orig_outs.is_empty() {
            new_nodes.push(node);
            old_to_new.push(start..new_nodes.len() as u32);
            continue;
        }

        // Expand into reachable guarded arm nodes joined by Def::Merge for each output!
        let one_token = trace.facts.builtin(poem_ir::Builtin::SingleToken);
        let reachable: Vec<Guard> = [one_token.clone(), !one_token]
            .into_iter()
            .map(|arm| Guard::and(node.guard.clone(), arm))
            .filter(|arm| !arm.implies(&!Guard::Always))
            .collect();
        if reachable.len() <= 1 {
            // Node's existing guard already restricts it to a single regime arm.
            let mut outs = Vec::new();
            node.op.outputs(&mut outs);
            let single_guard = reachable.first().cloned().unwrap_or(node.guard.clone());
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

        for (arm_idx, arm_guard) in reachable.into_iter().enumerate() {
            let arm_node_idx = new_nodes.len() as u32;

            let mut out_replace: HashMap<ValueId, ValueId> =
                HashMap::with_capacity(orig_outs.len());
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

    // Remap existing covers if any.
    for cover in &mut trace.covers {
        let s = old_to_new[cover.span.start as usize].start;
        let e = old_to_new[(cover.span.end - 1) as usize].end;
        cover.span = s..e;
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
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
