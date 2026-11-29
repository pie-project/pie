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
    Binding, Cover, Def, Facts, Guard, Node, Operands, Piepack, PrepareSpec, Realization,
    RealizeGuard, RegimePred, ScalarField, Trace, ValueDecl, ValueId,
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
        "ssm.short_conv",
        "ssm.gated_delta",
        "ssm.kda",
        "ssm.mamba2",
        "gather.ngram_ids",
        "attn.pool_boundary",
        "attn.plan",
        "attn.paged",
        "attn.sink",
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

/// Merges `pack.regime_splits` with [`default_token_regime_splits`] (preserving
/// any explicit `.piepack` split for an op name) and desugars `trace`.
pub fn desugar_with_defaults(
    trace: &mut Trace,
    pack: &Piepack,
) -> Result<RegimeDesugarReport, Error> {
    if !pack.regime_splits.is_empty() {
        pack.validate_regime_splits()
            .map_err(|_| Error::TooManyFacts { facts: 21 })?;
    }
    let mut effective = pack.clone();
    let step_id = effective.push_binding(
        "builtin.regime.step",
        poem_ir::ExecCapability::CaptureSafe,
        1.0,
        Vec::new(),
        Vec::new(),
        false,
    );
    let chunked_id = effective.push_binding(
        "builtin.regime.chunked",
        poem_ir::ExecCapability::CaptureSafe,
        1.0,
        Vec::new(),
        Vec::new(),
        false,
    );
    let mut seen: BTreeSet<String> = effective
        .regime_splits
        .iter()
        .map(|s| s.op_name.clone())
        .collect();
    // Only add built-in splits for ops actually present in `trace` so traces
    // without SSM/ngram/pool/paged ops do not gain unused fact bits.
    let present: BTreeSet<&str> = trace.nodes.iter().map(|n| n.op.name()).collect();
    for mut split in default_token_regime_splits() {
        if present.contains(split.op_name.as_str()) && seen.insert(split.op_name.clone()) {
            for arm in &mut split.arms {
                arm.binding = if arm.binding.0 == 0 {
                    step_id
                } else {
                    chunked_id
                };
            }
            split.whole_batch_fallback = chunked_id;
            effective.regime_splits.push(split);
        }
    }
    if effective.regime_splits.is_empty() {
        return Ok(RegimeDesugarReport::default());
    }
    desugar_regime_splits(trace, &effective)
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

/// Pre-analysis pass: desugars `.piepack` [`poem_ir::RegimeSplit`]s into
/// `Guard + Def::Merge` before `classes` and PQ-Tree seriation.
pub fn desugar_regime_splits(
    trace: &mut Trace,
    pack: &Piepack,
) -> Result<RegimeDesugarReport, Error> {
    if pack.regime_splits.is_empty() {
        return Ok(RegimeDesugarReport::default());
    }
    pack.validate_regime_splits()
        .map_err(|_| Error::TooManyFacts { facts: 21 })?;

    // 1. Collect all `lane.tokens` cutpoints. When the only cutpoint is `1` and
    //    no `ScalarAxis` is already registered, reuse `Builtin::SingleToken` to
    //    keep ClassTable cardinality minimal; otherwise register a partitioned
    //    `ScalarAxis` (`<= 4` intervals).
    let mut cutpoints = Vec::new();
    for split in &pack.regime_splits {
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

    let split_by_op: HashMap<&str, &poem_ir::RegimeSplit> = pack
        .regime_splits
        .iter()
        .map(|s| (s.op_name.as_str(), s))
        .collect();

    let mut report = RegimeDesugarReport::default();
    let mut struct_arms: HashMap<ValueId, Vec<(ValueId, Guard)>> = HashMap::new();
    let mut new_nodes: Vec<Node> = Vec::with_capacity(trace.nodes.len() * 2);
    let mut new_covers: Vec<Cover> = Vec::new();
    let mut prepare_map: HashMap<(PrepareSpec, Guard), Vec<u32>> = HashMap::new();

    let old_nodes = std::mem::take(&mut trace.nodes);
    let mut old_to_new: Vec<std::ops::Range<u32>> = Vec::with_capacity(old_nodes.len());

    // Plans consumed by `Attn::ScoreCapture` (which is not regime-split) must
    // remain unsplit so `ScoreCapture` reads a single `Def::Op` plan.
    let score_capture_plans: BTreeSet<ValueId> = old_nodes
        .iter()
        .filter_map(|n| match &n.op {
            poem_ir::Operation::Attn(poem_ir::Attn::ScoreCapture { plan, .. }) => Some(*plan),
            _ => None,
        })
        .collect();

    for mut node in old_nodes {
        let start = new_nodes.len() as u32;
        let skip_score_plan = matches!(
            &node.op,
            poem_ir::Operation::Attn(poem_ir::Attn::Plan { plan, .. })
                if score_capture_plans.contains(plan)
        );
        let Some(split) = (!skip_score_plan)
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
            let arm_guard =
                Guard::and(node.guard.clone(), pred_to_guard(&arm.pred, &mut trace.facts, &token_guards));
            if !arm_guard.implies(&!Guard::Always) {
                reachable.push((arm, arm_guard));
            }
        }
        if reachable.len() <= 1 {
            // Node's existing guard already restricts it to a single regime arm.
            let mut outs = Vec::new();
            node.op.outputs(&mut outs);
            let single_guard = reachable.first().map(|(_, g)| g.clone()).unwrap_or(node.guard.clone());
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

        let mut arm_outs_per_output: Vec<Vec<(ValueId, Guard)>> =
            vec![Vec::with_capacity(reachable.len()); orig_outs.len()];

        for (arm_idx, (arm, arm_guard)) in reachable.into_iter().enumerate() {
            let arm_node_idx = new_nodes.len() as u32;

            let mut out_replace: HashMap<ValueId, ValueId> = HashMap::with_capacity(orig_outs.len());
            let mut fresh_outs = Vec::with_capacity(orig_outs.len());
            for (k, &orig_out) in orig_outs.iter().enumerate() {
                let is_struct = matches!(trace.values[orig_out.0 as usize].ty, poem_ir::Ty::Struct(_));
                let fresh_id = if is_struct && arm_idx == 0 {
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
                layer: node.layer,
            });
            report.arm_nodes_created += 1;

            // Attach laminar Cover carrying specialized arm binding + whole-batch fallback
            // (skip synthetic built-in regime placeholders so native dispatch & rule covers match).
            let mut candidates = Vec::with_capacity(2);
            if let Some(b) = pack.get(arm.binding)
                && !b.symbol.starts_with("builtin.regime.")
            {
                candidates.push(Realization {
                    binding: Binding::Pack(arm.binding),
                    guard: RealizeGuard::StaticFact(arm_guard.clone()),
                    mode: b.mode,
                    aliases: Vec::new(),
                    layout_reqs: b.layout_reqs.clone(),
                    synth: None,
                    call: None,
                    cost_us: b.cost_us,
                });
            }
            if arm.binding != split.whole_batch_fallback
                && let Some(fb) = pack.get(split.whole_batch_fallback)
                && !fb.symbol.starts_with("builtin.regime.")
            {
                candidates.push(Realization {
                    binding: Binding::Pack(split.whole_batch_fallback),
                    guard: RealizeGuard::Unconditional,
                    mode: fb.mode,
                    aliases: Vec::new(),
                    layout_reqs: fb.layout_reqs.clone(),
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
                    .entry((prep.clone(), arm_guard))
                    .or_default()
                    .push(arm_node_idx);
            }
        }

        // Replace each original non-struct output IN PLACE with a standard
        // `Def::Merge` (zero PhantomDefs, zero downstream remapping needed);
        // struct outputs (e.g. `AttnPlan`) thread per-arm via `struct_arms`.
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
    use poem_ir::{BindingAbi, PackError, PrepareKind, RegimeArm, RegimeSplit};

    #[test]
    fn scalar_axis_produces_k_plus_1_mutually_exclusive_classes_and_validates_piepack() {
        // 1. Validate MAX_SCALAR_INTERVALS = 4 and mandatory whole_batch_fallback!
        let mut bad_pack = Piepack::new("cuda-sm89");
        let b0 = bad_pack.push_binding_with_abi(
            "gdn.decode",
            BindingAbi::capture_safe(),
            5.0,
            Vec::new(),
            vec!["elemwise.cast".into()],
            false,
        );
        bad_pack.regime_splits.push(RegimeSplit {
            op_name: "elemwise.cast".into(),
            arms: vec![RegimeArm {
                pred: RegimePred::TokensEq(1),
                binding: b0,
                prepare: None,
            }],
            whole_batch_fallback: poem_ir::BindingId(99), // missing!
        });
        assert!(
            matches!(
                bad_pack.validate_regime_splits(),
                Err(PackError::InvalidRegimeSplit(_))
            ),
            "missing whole_batch_fallback must be rejected at piepack load time"
        );

        // 2. Exceeding 4 intervals (cutpoints [1, 4, 16, 64] = 5 intervals) -> rejected!
        bad_pack.regime_splits[0].whole_batch_fallback = b0;
        bad_pack.regime_splits[0].arms = vec![
            RegimeArm { pred: RegimePred::TokensLe(1), binding: b0, prepare: None },
            RegimeArm { pred: RegimePred::TokensLe(4), binding: b0, prepare: None },
            RegimeArm { pred: RegimePred::TokensLe(16), binding: b0, prepare: None },
            RegimeArm { pred: RegimePred::TokensLe(64), binding: b0, prepare: None },
            RegimeArm { pred: RegimePred::TokensGt(64), binding: b0, prepare: None },
        ];
        assert!(
            matches!(
                bad_pack.validate_regime_splits(),
                Err(PackError::InvalidRegimeSplit(_))
            ),
            "5 token intervals must exceed MAX_SCALAR_INTERVALS = 4"
        );
    }

    #[test]
    fn regime_split_desugars_to_guard_merge_zero_copy_arena_and_zero_byte_decode_rung() {
        // Build a minimal trace with an unsplit op plus a chunked-only
        // intermediate to prove:
        // (a) desugaring emits Guard + Def::Merge and compiles cleanly through `compile(...)`,
        // (b) `arena.rs` coalesces decode/prefill arms into 1 shared Arena slot (`0 B` copy),
        // (c) `arena_decode_rung` skips chunked-only buffers (`0 B` decode Arena overhead).
        let mut b = Build::new();
        let x = b.input(64);
        let y = b.op(x, 64, Guard::Always);
        b.out(y);
        let mut trace = b.trace;

        let mut pack = Piepack::new("cuda-sm89");
        let b_dec = pack.push_binding_with_abi(
            "attn.paged_decode",
            BindingAbi::capture_safe(),
            8.0,
            Vec::new(),
            vec!["elemwise.cast".into()],
            false,
        );
        let b_pre = pack.push_binding_with_abi(
            "attn.paged_prefill",
            BindingAbi::capture_safe(),
            20.0,
            Vec::new(),
            vec!["elemwise.cast".into()],
            false,
        );
        let b_all = pack.push_binding_with_abi(
            "attn.paged_whole_batch",
            BindingAbi::capture_safe(),
            25.0,
            Vec::new(),
            vec!["elemwise.cast".into()],
            false,
        );
        pack.regime_splits.push(RegimeSplit {
            op_name: trace.nodes[0].op.name().to_string(),
            arms: vec![
                RegimeArm {
                    pred: RegimePred::TokensLe(1),
                    binding: b_dec,
                    prepare: Some(PrepareSpec {
                        symbol: "@cuda.attn_plan_decode".into(),
                        kind: PrepareKind::AttnPlanDecode,
                    }),
                },
                RegimeArm {
                    pred: RegimePred::TokensGt(1),
                    binding: b_pre,
                    prepare: Some(PrepareSpec {
                        symbol: "@cuda.attn_plan_prefill".into(),
                        kind: PrepareKind::AttnPlanPrefill,
                    }),
                },
            ],
            whole_batch_fallback: b_all,
        });

        let rep = desugar_regime_splits(&mut trace, &pack).expect("desugar succeeds");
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
            layer: None,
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
            layer: None,
        });
        trace.outputs.push(poem_ir::Output {
            name: "prefill_aux".into(),
            value: sink_vid,
            layer: None,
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
}
