//! Non-destructive Contiguous Laminar `Cover` Matcher, Topological Clusterer,
//! and `.piepack` AOT Builder (Poem 3.0 Axiom 1 & Axiom 4.3).
//!
//! Unlike legacy destructive `fuse::fuse` (which replaces primitive ops with
//! black-box `Operation::Fused` nodes), this module:
//! 1. Keeps every mathematical primitive intact in `Trace::nodes`.
//! 2. Topologically clusters each convex match into a strictly contiguous
//!    `Range<u32>` slice in `Trace::nodes` (updating `Def::Op` and existing
//!    `Cover::span`s without breaking data/cache/alias dependencies).
//! 3. Attaches a laminar tree of [`poem_ir::Cover`]s (`A ∩ B = ∅`, `A ⊆ B`,
//!    or `B ⊆ A`), supporting both same-span multi-candidate priority lists
//!    (e.g., `[MoeMega, MoeExperts]`) and nested partial-span fallbacks
//!    (e.g., `MoeSelectGlu` inside `MoeMega`).
//! 4. Compiles backend rules into a flat, digest-verified [`Piepack`] so shards
//!    load active kernel bindings with zero Starlark runtime.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use poem_ir::{
    Binding, Cover, CoverId, Def, ExecCapability, LayoutReq, Operands, Piepack, Realization,
    RealizeGuard, RegionRead, SynthSite, Trace, ValueId,
};

use super::anchor;
use super::chain::{self, Serves};
use super::search::{self, Uses};
use super::{Match, ORDER, Rule};

/// Compiles a target's registered [`Rule`] set into a flat, digest-verified
/// [`Piepack`] binding table (AOT, zero Starlark on shards).
#[must_use]
pub fn compile_pack<'r>(target: &str, rules: impl IntoIterator<Item = &'r Rule>) -> Piepack {
    let mut pack = Piepack::new(target);
    let mut seen = BTreeSet::new();
    for rule in rules {
        if !seen.insert(rule.kernel) {
            continue;
        }
        let op_sig: Vec<String> = rule
            .shapes
            .first()
            .map(|s| {
                s.template
                    .trace
                    .nodes
                    .iter()
                    .map(|n| n.op.name().to_string())
                    .collect()
            })
            .unwrap_or_default();
        let forbids_aliasing = matches!(
            rule.kernel,
            "fused.residual_add_rmsnorm_matmul"
                | "fused.lse_sink"
                | "fused.region"
                | "fused.anchored"
                | "fused.epilogue"
        );
        let layout_reqs = if rule.kernel.starts_with("fused.embed_") {
            vec![(1u8, LayoutReq::DeviceResident)]
        } else {
            Vec::new()
        };
        let cost_us = crate::FamilyCosts::default().custom;
        let _id = pack.push_binding(
            rule.kernel,
            ExecCapability::CaptureSafe,
            cost_us,
            layout_reqs,
            op_sig,
            forbids_aliasing,
        );
    }
    pack
}

/// Topologically clusters `matched` into a strictly contiguous `Range<u32>` in
/// `trace.nodes` and attaches `realization` into `trace.covers` while preserving
/// strict laminar nesting and keeping all primitive ops intact.
///
/// Returns `None` if clustering would violate data/cache/alias dependencies or
/// partially overlap an existing `Cover`.
pub fn cluster_and_attach(
    trace: Trace,
    matched: &BTreeSet<usize>,
    realization: Realization,
) -> Option<(Trace, CoverId)> {
    cluster_and_attach_mapped(trace, matched, realization).map(|(t, cid, _)| (t, cid))
}

fn cluster_and_attach_mapped(
    mut trace: Trace,
    matched: &BTreeSet<usize>,
    realization: Realization,
) -> Option<(Trace, CoverId, Vec<u32>)> {
    if matched.is_empty() {
        return None;
    }
    if !search::keeps_order_nodes(&trace, matched) {
        return None;
    }
    let first = *matched.first()?;
    let last = *matched.last()?;

    // Verify laminar compatibility with every existing Cover BEFORE permuting.
    for c in &trace.covers {
        let c_start = c.span.start as usize;
        let c_end = c.span.end as usize;
        let c_inside_matched = (c_start..c_end).all(|i| matched.contains(&i));
        let matched_inside_c = first >= c_start && last < c_end;
        let disjoint_from_window = c_end <= first || c_start > last;
        let disjoint_from_matched = (c_start..c_end).all(|i| !matched.contains(&i));
        // If an existing cover is strictly outside `matched` yet sits inside
        // `first..=last`, moving all non-matched nodes ahead of `matched` keeps
        // its nodes contiguous in identical relative order iff none of its nodes
        // are in `matched`!
        if !(c_inside_matched || matched_inside_c || disjoint_from_window || disjoint_from_matched)
        {
            return None;
        }
    }

    // Build permutation:
    //   [0..first]
    //   [non-matched in first..=last]
    //   [matched in first..=last]  <-- strictly contiguous cluster!
    //   [(last+1)..n]
    let n = trace.nodes.len();
    let mut order: Vec<usize> = Vec::with_capacity(n);
    order.extend(0..first);
    for i in first..=last {
        if !matched.contains(&i) {
            order.push(i);
        }
    }
    let span_start = order.len() as u32;
    for &i in matched {
        order.push(i);
    }
    let span_end = order.len() as u32;
    order.extend((last + 1)..n);

    // Check if any existing cover became non-contiguous under this permutation
    // (defensive guard: only happens if a cover straddled `first` or `last`).
    let mut new_pos = vec![0u32; n];
    for (new_idx, &old_idx) in order.iter().enumerate() {
        new_pos[old_idx] = new_idx as u32;
    }
    for c in &trace.covers {
        let mut mapped: Vec<u32> = (c.span.start..c.span.end)
            .map(|i| new_pos[i as usize])
            .collect();
        mapped.sort_unstable();
        if mapped.last().copied().unwrap_or(0) + 1 - mapped.first().copied().unwrap_or(0)
            != mapped.len() as u32
        {
            return None;
        }
    }

    // Apply permutation to trace.nodes, trace.values (Def::Op), and trace.covers.
    let old_nodes = std::mem::take(&mut trace.nodes);
    let mut slots: Vec<Option<poem_ir::Node>> = old_nodes.into_iter().map(Some).collect();
    trace.nodes = order
        .iter()
        .map(|&old| slots[old].take().expect("bijective permutation"))
        .collect();
    for decl in &mut trace.values {
        if let Def::Op(i) = &mut decl.def
            && (*i as usize) < n
        {
            *i = new_pos[*i as usize];
        }
    }
    for c in &mut trace.covers {
        let start = (c.span.start..c.span.end)
            .map(|i| new_pos[i as usize])
            .min()
            .unwrap_or(0);
        let len = c.span.end - c.span.start;
        c.span = start..(start + len);
    }

    let span = span_start..span_end;
    let cover_id = insert_cover(&mut trace, span, realization);
    debug_assert_eq!(
        poem_ir::cover::verify_laminar(&trace.covers, trace.nodes.len()),
        Ok(())
    );
    Some((trace, cover_id, new_pos))
}

/// Inserts a [`Realization`] at contiguous `span` into `trace.covers`,
/// preserving laminar parent/child pointers.
fn insert_cover(trace: &mut Trace, span: Range<u32>, realization: Realization) -> CoverId {
    // 1. Exact same span already exists -> append realization candidate.
    if let Some((idx, existing)) = trace
        .covers
        .iter_mut()
        .enumerate()
        .find(|(_, c)| c.span == span)
    {
        if !existing.candidates.contains(&realization) {
            existing.candidates.push(realization);
        }
        return CoverId(idx as u32);
    }

    let (ins, outs) = boundary_io(trace, &span);

    // 2. Find tightest enclosing parent (smallest span strictly containing `span`).
    let parent_idx = trace
        .covers
        .iter()
        .enumerate()
        .filter(|(_, c)| c.span.start <= span.start && c.span.end >= span.end && c.span != span)
        .min_by_key(|(_, c)| c.span.end - c.span.start)
        .map(|(i, _)| i);

    // 3. Find immediate children currently at the parent level (or root level)
    //    strictly contained inside `span`.
    let candidate_siblings: Vec<CoverId> = match parent_idx {
        Some(p) => trace.covers[p].children.clone(),
        None => poem_ir::cover::top_level_covers(&trace.covers),
    };
    let adopted: Vec<CoverId> = candidate_siblings
        .into_iter()
        .filter(|cid| {
            let cs = &trace.covers[cid.0 as usize].span;
            cs.start >= span.start && cs.end <= span.end && *cs != span
        })
        .collect();

    let new_id = CoverId(trace.covers.len() as u32);
    trace.covers.push(Cover {
        span,
        children: adopted.clone(),
        ins,
        outs,
        candidates: vec![realization],
    });

    if let Some(p) = parent_idx {
        let starts: Vec<u32> = trace.covers.iter().map(|c| c.span.start).collect();
        let p_children = &mut trace.covers[p].children;
        p_children.retain(|cid| !adopted.contains(cid));
        p_children.push(new_id);
        p_children.sort_by_key(|cid| starts[cid.0 as usize]);
    }
    new_id
}

/// Computes boundary SSA inputs (read inside `span`, defined outside `span`)
/// and boundary SSA outputs (defined inside `span`, read outside `span` or by
/// trace outputs / `Def::Merge`).
fn boundary_io(trace: &Trace, span: &Range<u32>) -> (Vec<ValueId>, Vec<ValueId>) {
    let mut defined_inside = BTreeSet::new();
    let mut outs_buf = Vec::new();
    for j in span.start..span.end {
        outs_buf.clear();
        trace.nodes[j as usize].op.outputs(&mut outs_buf);
        defined_inside.extend(outs_buf.iter().copied());
    }

    let mut ins = Vec::new();
    let mut ins_seen = BTreeSet::new();
    let mut ins_buf = Vec::new();
    for j in span.start..span.end {
        ins_buf.clear();
        trace.nodes[j as usize].op.inputs(&mut ins_buf);
        for &v in &ins_buf {
            if !defined_inside.contains(&v) && ins_seen.insert(v) {
                ins.push(v);
            }
        }
    }

    let mut external_readers = BTreeSet::new();
    for (j, node) in trace.nodes.iter().enumerate() {
        let j = j as u32;
        if j >= span.start && j < span.end {
            continue;
        }
        ins_buf.clear();
        node.op.inputs(&mut ins_buf);
        external_readers.extend(ins_buf.iter().copied());
    }
    for output in &trace.outputs {
        external_readers.extend(output.values());
    }
    for decl in &trace.values {
        if let Def::Merge(arms) = &decl.def {
            external_readers.extend(arms.iter().map(|(v, _)| *v));
        }
    }

    let mut outs = Vec::new();
    let mut outs_seen = BTreeSet::new();
    for j in span.start..span.end {
        outs_buf.clear();
        trace.nodes[j as usize].op.outputs(&mut outs_buf);
        for &v in &outs_buf {
            if external_readers.contains(&v) && outs_seen.insert(v) {
                outs.push(v);
            }
        }
    }

    (ins, outs)
}

/// Non-destructively annotates `trace` with laminar [`Cover`]s for all matches
/// of `rules`, binding each [`Realization`] into `pack` via [`Binding::Pack`].
///
/// Unlike [`super::fuse`], NO primitive nodes are deleted or replaced in
/// `trace.nodes`. Matches of larger rules (e.g. `moe_mega`) and smaller rules
/// (e.g. `moe_select_glu`) naturally form nested laminar trees!
#[must_use]
pub fn annotate_rules<'r>(
    mut trace: Trace,
    rules: impl IntoIterator<Item = &'r Rule>,
    pack: &Piepack,
) -> Trace {
    let rank = |rule: &&Rule| {
        ORDER
            .iter()
            .position(|at| *at == (rule.kernel, rule.form))
            .unwrap_or(usize::MAX)
    };
    let mut ordered: Vec<&Rule> = rules.into_iter().collect();
    ordered.sort_by_key(rank);

    for rule in ordered {
        let Some(pack_binding) = pack.by_symbol(rule.kernel) else {
            continue;
        };
        let mut uses = Uses::of(&trace);
        let mut at = 0usize;
        while at < trace.nodes.len() {
            let found = rule
                .shapes
                .iter()
                .find_map(|shape| search::matched(&trace, &uses, rule, shape, at).map(|b| (shape, b)));
            match found {
                Some((shape, binding)) => {
                    let matched: BTreeSet<usize> = binding.nodes.iter().flatten().copied().collect();
                    let fused = (rule.replace)(&Match {
                        trace: &trace,
                        shape,
                        binding: &binding,
                    });
                    let mut aliases = Vec::new();
                    if !pack_binding.forbids_aliasing {
                        poem_ir::Operation::Fused(fused).aliases(&mut aliases);
                    }
                    let already_attached = trace.covers.iter().any(|c| {
                        let c_len = (c.span.end - c.span.start) as usize;
                        c_len == matched.len()
                            && (c.span.start..c.span.end).all(|j| matched.contains(&(j as usize)))
                            && c.candidates
                                .iter()
                                .any(|cand| cand.binding == Binding::Pack(pack_binding.id))
                    });
                    if already_attached {
                        at += 1;
                        continue;
                    }
                    let realization = Realization {
                        guard: if pack_binding.unconditional {
                            RealizeGuard::Unconditional
                        } else {
                            RealizeGuard::Dynamic { batch_dep: true }
                        },
                        mode: pack_binding.mode,
                        binding: Binding::Pack(pack_binding.id),
                        aliases,
                        layout_reqs: pack_binding.layout_reqs.clone(),
                        synth: None,
                        cost_us: pack_binding.cost_us,
                    };
                    if let Some((next_trace, _)) =
                        cluster_and_attach(trace.clone(), &matched, realization)
                    {
                        trace = next_trace;
                        uses = Uses::of(&trace);
                    }
                    at += 1;
                }
                None => at += 1,
            }
        }
    }
    trace
}

/// Non-destructive `Cover` companion to [`anchor::fold`]: clusters each
/// contraction+epilogue (or landed epilogue) into a contiguous laminar
/// [`Cover`] with [`Binding::SynthAnchored`] or [`Binding::SynthEpilogue`] and
/// `aliases: vec![]`, leaving all primitive ops intact in `trace.nodes`.
#[must_use]
pub fn annotate_anchors(
    mut trace: Trace,
    serves: anchor::Serves<'_>,
) -> (Trace, BTreeMap<u64, kernels_ir::Anchored>) {
    let mut anchored = BTreeMap::new();
    let formed = anchor::anchors(&trace, serves);
    let mut cur_pos: Vec<u32> = (0..trace.nodes.len() as u32).collect();
    for a in formed {
        let mapped_all: Vec<u32> = a.nodes.iter().map(|&n| cur_pos[n as usize]).collect();
        let target_nodes: &[u32] = if a.landed {
            &mapped_all[1..]
        } else {
            &mapped_all
        };
        if target_nodes.is_empty() {
            continue;
        }
        // Skip anchors touching nodes already claimed by a higher-priority Cover.
        let touches_cover = trace.covers.iter().any(|c| {
            target_nodes
                .iter()
                .any(|&n| n >= c.span.start && n < c.span.end)
        });
        if touches_cover {
            continue;
        }
        let matched: BTreeSet<usize> = target_nodes.iter().map(|&n| n as usize).collect();
        let key = a.anchored.key();
        let (binding, ins) = if a.landed {
            let mut outs_buf = Vec::new();
            trace.nodes[mapped_all[0] as usize].op.outputs(&mut outs_buf);
            let Some(&y) = outs_buf.first() else {
                continue;
            };
            let mut ins = Vec::with_capacity(1 + a.ins.len());
            ins.push(y);
            ins.extend_from_slice(&a.ins);
            (Binding::SynthEpilogue(key), ins)
        } else {
            let mut ins = Vec::with_capacity(2 + a.ins.len());
            ins.push(a.act);
            ins.push(a.w);
            ins.extend_from_slice(&a.ins);
            (Binding::SynthAnchored(key), ins)
        };
        let realization = Realization {
            guard: RealizeGuard::Unconditional,
            mode: ExecCapability::CaptureSafe,
            binding,
            aliases: Vec::new(),
            layout_reqs: Vec::new(),
            synth: Some(SynthSite {
                reads: Vec::new(),
                width: 0,
                cache: a.cache,
            }),
            cost_us: crate::FamilyCosts::default().linear,
        };
        if let Some((mut next_trace, cid, new_pos)) =
            cluster_and_attach_mapped(trace.clone(), &matched, realization)
        {
            next_trace.covers[cid.0 as usize].ins = ins;
            next_trace.covers[cid.0 as usize].outs = a.outs;
            trace = next_trace;
            for p in &mut cur_pos {
                *p = new_pos[*p as usize];
            }
            anchored.entry(key).or_insert(a.anchored);
        }
    }
    (trace, anchored)
}

/// Non-destructive `Cover` companion to [`chain::fold`]: clusters each
/// elementwise chain into a contiguous laminar [`Cover`] with
/// [`Binding::SynthRegion`] and `aliases: vec![]`, leaving all primitive ops
/// intact in `trace.nodes`.
#[must_use]
pub fn annotate_chains(
    mut trace: Trace,
    serves: Serves<'_>,
) -> (Trace, BTreeMap<u64, kernels_ir::Region>) {
    let mut regions = BTreeMap::new();
    let formed = chain::chains(&trace, serves);
    let mut cur_pos: Vec<u32> = (0..trace.nodes.len() as u32).collect();
    for ch in formed {
        let mapped: Vec<u32> = ch.nodes.iter().map(|&n| cur_pos[n as usize]).collect();
        // Skip chains touching nodes already claimed by an earlier Cover.
        let touches_cover = trace
            .covers
            .iter()
            .any(|c| mapped.iter().any(|&n| n >= c.span.start && n < c.span.end));
        if touches_cover {
            continue;
        }
        let matched: BTreeSet<usize> = mapped.iter().map(|&n| n as usize).collect();
        let key = ch.region.key();
        let mut reads: Vec<RegionRead> = ch
            .ins
            .iter()
            .map(|input| RegionRead {
                by: input.by.and_then(|by| {
                    ch.ins
                        .iter()
                        .position(|held| held.value == by && held.each)
                        .and_then(|i| u32::try_from(i).ok())
                }),
                from: input.from,
            })
            .collect();
        if reads.iter().all(|r| r.by.is_none() && r.from == 0) {
            reads.clear();
        }
        let realization = Realization {
            guard: RealizeGuard::Unconditional,
            mode: ExecCapability::CaptureSafe,
            binding: Binding::SynthRegion(key),
            // Synthesized row kernels forbid in-place aliasing by default (Rev 2 Refinement 1).
            aliases: Vec::new(),
            layout_reqs: Vec::new(),
            synth: Some(SynthSite {
                reads,
                width: ch.region.width,
                cache: None,
            }),
            cost_us: crate::FamilyCosts::default().elemwise,
        };
        if let Some((mut next_trace, cid, new_pos)) =
            cluster_and_attach_mapped(trace.clone(), &matched, realization)
        {
            // Preserve the exact region parameter / result ordering on Cover.
            next_trace.covers[cid.0 as usize].ins = ch.ins.iter().map(|i| i.value).collect();
            next_trace.covers[cid.0 as usize].outs = ch.outs.iter().map(|o| o.value).collect();
            trace = next_trace;
            for p in &mut cur_pos {
                *p = new_pos[*p as usize];
            }
            regions.entry(key).or_insert(ch.region);
        }
    }
    (trace, regions)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuse::rules;
    use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Weight, ops, trace_hybrid};

    struct ResidualNormModel;

    impl ForwardHybrid for ResidualNormModel {
        fn states(&self) -> StateRows {
            StateRows::new()
        }

        fn forward(&self, inputs: Input) {
            let x = inputs.input("x", Dtype::Bf16, poem_ir::InputAxis::Row, 64, None);
            let y_in = inputs.input("y", Dtype::Bf16, poem_ir::InputAxis::Row, 64, None);
            let wp = Weight::sym("wp", [64, 64], Dtype::Bf16);
            let y = ops::linear::matmul(&y_in, &wp);
            let w = Weight::sym("w", [64], Dtype::Bf16);
            let h = ops::elemwise::residual_add(&x, &y);
            let n = ops::elemwise::rmsnorm(&h, &w, 1e-6);
            poem::output("out", &n, None);
        }
    }

    struct ThreeActModel;

    impl ForwardHybrid for ThreeActModel {
        fn states(&self) -> StateRows {
            StateRows::new()
        }

        fn forward(&self, inputs: Input) {
            let x = inputs.input("x", Dtype::Bf16, poem_ir::InputAxis::Row, 64, None);
            let a = ops::elemwise::silu(&x);
            let b = ops::elemwise::tanh(&a);
            let c = ops::elemwise::silu(&b);
            poem::output("out", &c, None);
        }
    }

    #[test]
    fn non_destructive_cover_matcher_clusters_preserves_primitives_and_elides_intermediates() {
        // Trace: x -> residual_add(x, y) -> rmsnorm(h, w) -> out
        let mut trace = trace_hybrid("cover_norm", &ResidualNormModel, Platform::Cuda);
        let orig_op_names: Vec<&str> = trace.nodes.iter().map(|n| n.op.name()).collect();
        assert_eq!(
            orig_op_names,
            ["linear.matmul", "elemwise.residual_add", "elemwise.rmsnorm"]
        );

        let rule_list = vec![rules::residual_add_rmsnorm()];
        let pack = compile_pack("cuda-sm89", &rule_list);
        assert_eq!(pack.bindings.len(), 1);
        assert_eq!(pack.bindings[0].symbol, "fused.residual_add_rmsnorm");

        trace = annotate_rules(trace, &rule_list, &pack);

        // 1. Primitive mathematical ops are 100% preserved (zero Operation::Fused!).
        assert!(
            trace
                .nodes
                .iter()
                .all(|n| !matches!(n.op, poem_ir::Operation::Fused(_))),
            "no destructive Fused op should be emitted"
        );
        assert_eq!(trace.nodes.len(), 3);
        assert_eq!(trace.covers.len(), 1);
        assert_eq!(trace.covers[0].span, 1..3);
        assert_eq!(
            trace.covers[0].candidates[0].binding,
            Binding::Pack(pack.bindings[0].id)
        );
        assert_eq!(
            poem_ir::cover::verify_laminar(&trace.covers, trace.nodes.len()),
            Ok(())
        );

        // 2. Compiled Arena keeps `h` allocated for runtime-dynamic pack rules
        //    (so fallback to primitive ops works safely), while an unconditional
        //    SynthRegion Cover elides intermediate `h` to 0 Arena bytes!
        let (chain_trace, regions) = annotate_chains(
            trace_hybrid("cover_norm_chain", &ResidualNormModel, Platform::Cuda),
            &|_region, _ins, _outs| true,
        );
        assert_eq!(regions.len(), 1);
        assert_eq!(chain_trace.covers.len(), 1);
        let compiled = crate::compile(
            &chain_trace,
            &crate::Budget::new(4, 16),
            &crate::DeviceProfile::default(),
        )
        .expect("compiles cleanly");
        let h_val = match chain_trace.nodes[1].op {
            poem_ir::Operation::Elemwise(poem_ir::Elemwise::ResidualAdd { y_out, .. }) => y_out,
            _ => unreachable!(),
        };
        assert_eq!(
            compiled.arena.placements[h_val.0 as usize],
            crate::Placement::Elided
        );
        assert_eq!(compiled.arena.placements[h_val.0 as usize].bytes(), 0);
    }

    #[test]
    fn nested_laminar_covers_preserve_parent_and_child_spans() {
        // 3 ops: 0 -> 1 -> 2, attach parent Cover(0..3) and child Cover(0..2).
        let trace = trace_hybrid("nested_cover", &ThreeActModel, Platform::Cuda);
        let parent_set: BTreeSet<usize> = [0, 1, 2].into_iter().collect();
        let child_set: BTreeSet<usize> = [0, 1].into_iter().collect();

        let (trace, parent_id) = cluster_and_attach(
            trace,
            &parent_set,
            Realization {
                guard: RealizeGuard::Dynamic { batch_dep: true },
                mode: ExecCapability::CaptureSafe,
                binding: Binding::Pack(poem_ir::BindingId(0)),
                aliases: vec![],
                layout_reqs: vec![],
                synth: None,
                cost_us: 1.0,
            },
        )
        .expect("parent attaches");
        let (trace, child_id) = cluster_and_attach(
            trace,
            &child_set,
            Realization {
                guard: RealizeGuard::Unconditional,
                mode: ExecCapability::CaptureSafe,
                binding: Binding::Pack(poem_ir::BindingId(1)),
                aliases: vec![],
                layout_reqs: vec![],
                synth: None,
                cost_us: 0.7,
            },
        )
        .expect("child attaches");

        assert_eq!(
            poem_ir::cover::verify_laminar(&trace.covers, trace.nodes.len()),
            Ok(())
        );
        assert_eq!(trace.covers[parent_id.0 as usize].children, vec![child_id]);
        assert_eq!(trace.covers[child_id.0 as usize].span, 0..2);
        assert_eq!(
            poem_ir::cover::top_level_covers(&trace.covers),
            vec![parent_id]
        );
    }
}
