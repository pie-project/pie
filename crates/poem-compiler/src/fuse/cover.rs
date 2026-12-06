//! Non-destructive Contiguous Laminar `Cover` Clustering and `poem-loop`
//! Anchor/Chain Annotation (`N6.0`).
//!
//! Keeps every mathematical primitive intact in `Trace::nodes`, topologically
//! clusters convex matches into strictly contiguous `Range<u32>` slices, and
//! maintains a laminar tree of [`poem_ir::Cover`]s (`A ∩ B = ∅`, `A ⊆ B`, or
//! `B ⊆ A`). Static `.star` patterns are matched via [`super::select::annotate_specs`];
//! `poem-loop` contraction epilogues and row chains attach via [`annotate_anchors`]
//! and [`annotate_chains`].

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use poem_ir::{
    Binding, Cover, CoverId, Def, ExecCapability, LayoutReq, Operands, Realization, RealizeGuard,
    RegionRead, SynthSite, Trace, ValueId,
};

use super::anchor;
use super::chain::{self, Serves};
use super::search::{self, Uses};

/// Built-in single-op / pure-math lowering covers that never dynamically
/// decline at runtime, allowing [`poem_ir::cover::elided_values`] to elide
/// their internal F32 math intermediates to 0 Arena bytes.
#[must_use]
pub fn is_unconditional_pack_rule(symbol: &str) -> bool {
    matches!(
        symbol,
        "fused.rmsnorm"
            | "fused.rmsnorm_gated"
            | "fused.layernorm"
            | "fused.norm_gate"
            | "fused.res_blend"
            | "fused.res_blend_rmsnorm"
            | "fused.residual_add"
            | "fused.residual_add_rmsnorm"
            | "fused.rmsnorm_residual_add"
            | "fused.glu"
            | "fused.add_bias"
            | "fused.gdn_gates"
            | "fused.modulate"
            | "fused.moe_bias_sum"
            | "fused.moe_sigmoid_gate_add"
            | "fused.relu2"
            | "fused.softcap"
            | "fused.mul_scalar"
            | "fused.silu_scaled"
            | "fused.clamp"
            | "fused.standardize"
            | "fused.snake"
            | "fused.ple_gate"
            | "fused.hadamard"
            | "fused.gate_sigmoid_mul"
            | "fused.hc_rmsnorm_f32"
            | "fused.hc_gates"
            | "fused.hc_collapse"
            | "fused.hc_fold"
            | "fused.hc_mix"
            | "fused.hc_inject"
            | "fused.hc_pre"
            | "fused.hc_fold_pre"
            | "fused.hc_gates_norm"
            | "fused.hc_prenorm_project"
    )
}

/// Topologically clusters `matched` into a strictly contiguous `Range<u32>` in
/// `trace.nodes` and attaches `realization` into `trace.covers` while preserving
/// strict laminar nesting and keeping all primitive ops intact.
///
/// Returns `None` if clustering would violate data/cache/alias dependencies or
/// partially overlap an existing `Cover`.
pub fn cluster_and_attach(
    mut trace: Trace,
    matched: &BTreeSet<usize>,
    realization: Realization,
) -> Option<(Trace, CoverId)> {
    let mut uses = Uses::of(&trace);
    let (cid, _) = cluster_and_attach_in_place(&mut trace, &mut uses, matched, realization, None)?;
    Some((trace, cid))
}

/// In-place, zero-clone clustering + laminar cover attachment.
///
/// - Validates dependencies and laminar compatibility *before* mutating `trace`.
/// - When `matched` is already contiguous (`last - first + 1 == matched.len()`),
///   skips permutation, `Def::Op` remapping, and `Uses::of` rebuild entirely.
/// - When `explicit_io` is `Some((ins, outs))`, uses it directly instead of
///   recomputing boundary I/O.
/// - Returns `(cover_id, Some(new_pos))` if nodes were permuted, or
///   `(cover_id, None)` on the contiguous fast path.
pub(super) fn cluster_and_attach_in_place(
    trace: &mut Trace,
    uses: &mut Uses,
    matched: &BTreeSet<usize>,
    realization: Realization,
    explicit_io: Option<(Vec<ValueId>, Vec<ValueId>)>,
) -> Option<(CoverId, Option<Vec<u32>>)> {
    if matched.is_empty() {
        return None;
    }
    let first = *matched.first()?;
    let last = *matched.last()?;
    let already_contiguous = last - first + 1 == matched.len();

    if !already_contiguous && !search::keeps_order_nodes(trace, matched) {
        return None;
    }

    // Verify laminar compatibility with every existing Cover BEFORE mutating.
    for c in &trace.covers {
        let c_start = c.span.start as usize;
        let c_end = c.span.end as usize;
        if already_contiguous {
            let disjoint = c_end <= first || c_start > last;
            let c_inside = c_start >= first && c_end <= last + 1;
            let m_inside = first >= c_start && last < c_end;
            if !(disjoint || c_inside || m_inside) {
                return None;
            }
        } else {
            let c_inside_matched = (c_start..c_end).all(|i| matched.contains(&i));
            let matched_inside_c = first >= c_start && last < c_end;
            let disjoint_from_window = c_end <= first || c_start > last;
            let disjoint_from_matched = (c_start..c_end).all(|i| !matched.contains(&i));
            if !(c_inside_matched
                || matched_inside_c
                || disjoint_from_window
                || disjoint_from_matched)
            {
                return None;
            }
        }
    }

    if already_contiguous {
        let span = (first as u32)..((last + 1) as u32);
        let cover_id = insert_cover(trace, uses, span, realization, explicit_io);
        debug_assert_eq!(
            poem_ir::cover::verify_laminar(&trace.covers, trace.nodes.len()),
            Ok(())
        );
        return Some((cover_id, None));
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

    // Check if any existing cover became non-contiguous under this permutation.
    let mut new_pos = vec![0u32; n];
    for (new_idx, &old_idx) in order.iter().enumerate() {
        new_pos[old_idx] = new_idx as u32;
    }
    for c in &trace.covers {
        let mut lo = u32::MAX;
        let mut hi = 0u32;
        for i in c.span.start..c.span.end {
            let p = new_pos[i as usize];
            lo = lo.min(p);
            hi = hi.max(p);
        }
        if hi + 1 - lo != c.span.end - c.span.start {
            return None;
        }
    }

    // Apply permutation in place to trace.nodes, trace.values (Def::Op), and trace.covers.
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
    // Remap `uses.readers` and `uses.trees` in place instead of rebuilding from scratch.
    uses.permute(&order, &new_pos);

    let span = span_start..span_end;
    let cover_id = insert_cover(trace, uses, span, realization, explicit_io);
    debug_assert_eq!(
        poem_ir::cover::verify_laminar(&trace.covers, trace.nodes.len()),
        Ok(())
    );
    Some((cover_id, Some(new_pos)))
}

/// Inserts a [`Realization`] at contiguous `span` into `trace.covers`,
/// preserving laminar parent/child pointers.
fn insert_cover(
    trace: &mut Trace,
    uses: &Uses,
    span: Range<u32>,
    realization: Realization,
    explicit_io: Option<(Vec<ValueId>, Vec<ValueId>)>,
) -> CoverId {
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

    let (ins, outs) = explicit_io.unwrap_or_else(|| boundary_io(trace, uses, &span));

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
/// trace outputs / `Def::Merge`) in O(|span|) using `uses`.
fn boundary_io(trace: &Trace, uses: &Uses, span: &Range<u32>) -> (Vec<ValueId>, Vec<ValueId>) {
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

    let mut outs = Vec::new();
    let mut outs_seen = BTreeSet::new();
    for j in span.start..span.end {
        outs_buf.clear();
        trace.nodes[j as usize].op.outputs(&mut outs_buf);
        for &v in &outs_buf {
            let escapes = uses.held[v.0 as usize]
                || uses.readers[v.0 as usize]
                    .iter()
                    .any(|&r| r < span.start || r >= span.end);
            if escapes && outs_seen.insert(v) {
                outs.push(v);
            }
        }
    }

    (ins, outs)
}

/// Non-destructive `Cover` companion to [`anchor::fold`]: clusters each
/// contraction+epilogue (or landed epilogue) into a contiguous laminar
/// [`Cover`] with [`Binding::SynthAnchored`] or [`Binding::SynthEpilogue`] and
/// `aliases: vec![]`, leaving all primitive ops intact in `trace.nodes`.
#[must_use]
pub fn annotate_anchors(
    mut trace: Trace,
    serves: anchor::Serves<'_>,
) -> (Trace, BTreeMap<u64, poem_loop::Anchored>) {
    let mut anchored = BTreeMap::new();
    let formed = anchor::anchors(&trace, serves);
    if formed.is_empty() {
        return (trace, anchored);
    }
    let mut uses = Uses::of(&trace);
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
            trace.nodes[mapped_all[0] as usize]
                .op
                .outputs(&mut outs_buf);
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
            may_decline: false,
            scratch: Default::default(),
            aliases: Vec::new(),
            layout_reqs: Vec::new(),
            synth: Some(SynthSite {
                reads: Vec::new(),
                width: 0,
                cache: a.cache,
            }),
            call: None,
            cost_us: crate::FamilyCosts::default().linear,
        };
        if let Some((_, maybe_pos)) = cluster_and_attach_in_place(
            &mut trace,
            &mut uses,
            &matched,
            realization,
            Some((ins, a.outs)),
        ) {
            if let Some(new_pos) = maybe_pos {
                for p in &mut cur_pos {
                    *p = new_pos[*p as usize];
                }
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
) -> (Trace, BTreeMap<u64, poem_loop::Region>) {
    let mut regions = BTreeMap::new();
    let formed = chain::chains(&trace, serves);
    if formed.is_empty() {
        return (trace, regions);
    }
    let mut uses = Uses::of(&trace);
    let mut cur_pos: Vec<u32> = (0..trace.nodes.len() as u32).collect();
    for ch in formed {
        let mapped: Vec<u32> = ch.nodes.iter().map(|&n| cur_pos[n as usize]).collect();
        // Skip chains that cross or touch an unconditional (non-declining) cover,
        // or partially overlap any existing cover. A chain strictly inside a
        // `may_decline`-only cover (e.g., the elementwise tail of `fused.lse_sink`)
        // is allowed as a laminar child so its intermediates stay elided on the
        // fallback path and the arena does not inflate for non-elided values.
        let blocked_by_cover = trace.covers.iter().any(|c| {
            let inside_count = mapped
                .iter()
                .filter(|&&n| n >= c.span.start && n < c.span.end)
                .count();
            if inside_count == 0 {
                return false;
            }
            let strictly_contained =
                inside_count == mapped.len() && mapped.len() < (c.span.end - c.span.start) as usize;
            let all_may_decline =
                !c.candidates.is_empty() && c.candidates.iter().all(|r| r.may_decline);
            !(strictly_contained && all_may_decline)
        });
        if blocked_by_cover {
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
        let ins: Vec<ValueId> = ch.ins.iter().map(|i| i.value).collect();
        let outs: Vec<ValueId> = ch.outs.iter().map(|o| o.value).collect();
        // Synthesized row kernels read gathered weight tables (e.g. folded
        // `Gather::Embed`) directly from device memory, never through the
        // host-streamed row weight cache (Poem 3.0 Axiom 2.2).
        let layout_reqs: Vec<(u8, LayoutReq)> = ch
            .ins
            .iter()
            .enumerate()
            .filter_map(|(k, input)| {
                let is_weight = matches!(
                    trace.values.get(input.value.0 as usize).map(|d| &d.def),
                    Some(Def::Weight(_))
                );
                if input.by.is_some() && is_weight {
                    u8::try_from(k)
                        .ok()
                        .map(|idx| (idx, LayoutReq::DeviceResident))
                } else {
                    None
                }
            })
            .collect();
        let realization = Realization {
            guard: RealizeGuard::Unconditional,
            mode: ExecCapability::CaptureSafe,
            binding: Binding::SynthRegion(key),
            may_decline: false,
            scratch: Default::default(),
            // Synthesized row kernels forbid in-place aliasing by default (Rev 2 Refinement 1).
            aliases: Vec::new(),
            layout_reqs,
            synth: Some(SynthSite {
                reads,
                width: ch.region.width,
                cache: None,
            }),
            call: None,
            cost_us: crate::FamilyCosts::default().elemwise,
        };
        if let Some((_, maybe_pos)) = cluster_and_attach_in_place(
            &mut trace,
            &mut uses,
            &matched,
            realization,
            Some((ins, outs)),
        ) {
            if let Some(new_pos) = maybe_pos {
                for p in &mut cur_pos {
                    *p = new_pos[*p as usize];
                }
            }
            regions.entry(key).or_insert(ch.region);
        }
    }
    (trace, regions)
}

#[cfg(test)]
mod tests {
    use super::*;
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
            [
                "linear.matmul",
                "elemwise.cast",
                "elemwise.cast",
                "elemwise.binary",
                "elemwise.cast",
                "elemwise.cast",
                "elemwise.binary",
                "elemwise.reduce",
                "elemwise.fill",
                "elemwise.binary",
                "elemwise.fill",
                "elemwise.binary",
                "elemwise.unary",
                "elemwise.binary",
                "elemwise.binary",
                "elemwise.cast",
            ]
        );

        let catalog = crate::kernels::catalog_for_symbols(&["fused.residual_add_rmsnorm"]);
        assert_eq!(catalog.specs.len(), 1);
        assert_eq!(catalog.specs[0].symbol, "fused.residual_add_rmsnorm");

        trace = crate::fuse::select::annotate_specs(trace, &catalog, &BTreeMap::new());

        // 1. Primitive mathematical ops are 100% preserved.
        assert_eq!(trace.nodes.len(), 16);
        assert_eq!(trace.covers.len(), 1);
        assert_eq!(trace.covers[0].span, 1..16);
        assert_eq!(
            trace.covers[0].candidates[0].binding,
            Binding::Pack(poem_ir::BindingId(0))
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
        let h_val = match chain_trace.nodes[4].op {
            poem_ir::Operation::Elemwise(poem_ir::Elemwise::Cast { y, .. }) => y,
            _ => unreachable!(),
        };
        assert_eq!(
            compiled.arena.placements[h_val.0 as usize],
            crate::Placement::Elided
        );
        assert_eq!(compiled.arena.placements[h_val.0 as usize].bytes(), 0);
    }

    struct LayerNormCastModel;

    impl ForwardHybrid for LayerNormCastModel {
        fn states(&self) -> StateRows {
            StateRows::new()
        }

        fn forward(&self, inputs: Input) {
            let x = inputs.input("x", Dtype::Bf16, poem_ir::InputAxis::Row, 64, None);
            let w = Weight::sym("ln.weight", [64], Dtype::Bf16);
            let b = Weight::sym("ln.bias", [64], Dtype::Bf16);
            // Mirrors `models/lib/norm.poem:_layernorm_inner`: 1D weight/bias cast
            // to f32 (`Def::Op` intermediates with shape `[Const(64)]`) read by
            // row-wise ops over `[Tokens, 64]`.
            let xf = ops::elemwise::cast(&x, Dtype::F32);
            let wf = ops::elemwise::cast(&ops::elemwise::weight_val(&x, &w), Dtype::F32);
            let bf = ops::elemwise::cast(&ops::elemwise::weight_val(&x, &b), Dtype::F32);
            let mean = ops::elemwise::mul_scalar(
                1.0 / 64.0,
                &ops::elemwise::reduce_sum(&xf, poem_ir::ReduceAxis::Row),
            );
            let centered = ops::elemwise::sub(&xf, &mean);
            let var = ops::elemwise::mul_scalar(
                1.0 / 64.0,
                &ops::elemwise::reduce_sum(
                    &ops::elemwise::mul(&centered, &centered),
                    poem_ir::ReduceAxis::Row,
                ),
            );
            let eps = ops::elemwise::fill(&var, 1e-5);
            let inv = ops::elemwise::rsqrt(&ops::elemwise::add(&var, &eps));
            let normed = ops::elemwise::mul(&centered, &inv);
            let scaled = ops::elemwise::mul(&normed, &wf);
            let shifted = ops::elemwise::add(&scaled, &bf);
            let out = ops::elemwise::cast(&shifted, Dtype::Bf16);
            poem::output("out", &out, None);
        }
    }

    #[test]
    fn layernorm_1d_cast_intermediates_fuse_into_single_synth_region() {
        let trace = trace_hybrid("ln_cast_chain", &LayerNormCastModel, Platform::Cuda);
        let (chain_trace, regions) = annotate_chains(trace, &|_region, _ins, _outs| true);
        assert_eq!(
            regions.len(),
            1,
            "entire layernorm body (including `* weight.cast(f32)` and `+ bias.cast(f32)`) \
             must fuse into one SynthRegion"
        );
        assert_eq!(chain_trace.covers.len(), 1);
        let cover = &chain_trace.covers[0];
        // The two 1D casts (`wf`, `bf`) must stay outside the SynthRegion (their outputs are
        // 1D `[Const(64)]`, not `[Tokens, 64]` rows) and enter as `Shared` inputs.
        let cover_ops: Vec<&str> = chain_trace.nodes
            [cover.span.start as usize..cover.span.end as usize]
            .iter()
            .map(|n| n.op.name())
            .collect();
        assert_eq!(
            cover_ops.last(),
            Some(&"elemwise.cast"),
            "cover must run all the way through the final bf16 cast after `* wf + bf`"
        );
        // Every node outside the cover must only be the two 1D weight/bias casts.
        let outside_count = chain_trace.nodes.len() - cover.span.len();
        assert_eq!(
            outside_count, 2,
            "only the two 1D `[64]` weight/bias casts should remain outside the SynthRegion"
        );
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
                may_decline: true,
                scratch: Default::default(),
                aliases: vec![],
                layout_reqs: vec![],
                synth: None,
                call: None,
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
                may_decline: false,
                scratch: Default::default(),
                aliases: vec![],
                layout_reqs: vec![],
                synth: None,
                call: None,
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
