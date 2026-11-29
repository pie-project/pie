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
    Binding, BindingAbi, Cover, CoverId, Def, ExecCapability, LayoutReq, Operands, Piepack,
    Realization, RealizeGuard, RegionRead, SynthSite, Trace, ValueId,
};

use super::anchor;
use super::bound;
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
                | "fused.residual_add_rmsnorm_matmul_swiglu_matmul"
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
        let unconditional = is_unconditional_pack_rule(rule.kernel);
        let cost_us = crate::FamilyCosts::default().custom;
        let _id = pack.push_binding_with_payload(
            rule.kernel,
            BindingAbi::capture_safe(),
            cost_us,
            layout_reqs,
            op_sig,
            forbids_aliasing,
            unconditional,
            None,
        );
    }
    pack
}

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

    let mut uses = Uses::of(&trace);
    for rule in ordered {
        let Some(pack_binding) = pack.by_symbol(rule.kernel) else {
            continue;
        };
        let mut at = 0usize;
        while at < trace.nodes.len() {
            let found = rule.shapes.iter().enumerate().find_map(|(alt, shape)| {
                search::matched(&trace, &uses, rule, shape, at).map(|b| (alt, shape, b))
            });
            match found {
                Some((alt, shape, binding)) => {
                    let matched: BTreeSet<usize> = binding.nodes.iter().flatten().copied().collect();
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
                    // If any node of `matched` is already claimed by an
                    // existing `Unconditional` cover (such as a `SynthAnchored`
                    // or `SynthRegion` cover), do not attach an overlapping or
                    // wrapping rule over it.
                    let covered_unconditionally = trace.covers.iter().any(|c| {
                        matched
                            .iter()
                            .any(|&j| (j as u32) >= c.span.start && (j as u32) < c.span.end)
                            && c.candidates
                                .iter()
                                .any(|cand| matches!(cand.guard, RealizeGuard::Unconditional))
                    });
                    if covered_unconditionally {
                        at += 1;
                        continue;
                    }
                    let mut aliases = Vec::new();
                    if !pack_binding.forbids_aliasing {
                        // Derive boundary-preserving in-place aliases directly from
                        // the intact primitive ops in `matched` (Axiom 1).
                        let mut internal_defs: BTreeSet<ValueId> = BTreeSet::new();
                        let mut outs_buf = Vec::new();
                        let mut alias_root: BTreeMap<ValueId, ValueId> = BTreeMap::new();
                        let mut node_aliases = Vec::new();
                        for &m in &matched {
                            outs_buf.clear();
                            trace.nodes[m].op.outputs(&mut outs_buf);
                            internal_defs.extend(outs_buf.iter().copied());
                            node_aliases.clear();
                            trace.nodes[m].op.aliases(&mut node_aliases);
                            for &(out, into) in &node_aliases {
                                let root = alias_root.get(&into).copied().unwrap_or(into);
                                alias_root.insert(out, root);
                            }
                        }
                        for (out, root) in alias_root {
                            if !internal_defs.contains(&root) {
                                aliases.push((out, root));
                            }
                        }
                        // Pure-math ungated `residual_add` (`Cast, Cast, Add, Cast`)
                        // has no primitive `op.aliases()`, so derive `(y_out, y)`
                        // when `y` is an arena tensor with no readers past the
                        // matched span (earlier pre-block reads like pre-attn
                        // rmsnorm have already finished before `matched`),
                        // keeping 0 B arena overhead and avoiding D2D/Metal
                        // copies on residual streams.
                        let ordered_m: Vec<usize> = matched.iter().copied().collect();
                        let first_m = ordered_m[0];
                        for w in ordered_m.windows(4) {
                            let slice = [
                                trace.nodes[w[0]].clone(),
                                trace.nodes[w[1]].clone(),
                                trace.nodes[w[2]].clone(),
                                trace.nodes[w[3]].clone(),
                            ];
                            if let Some((_, y, y_out)) = poem_ir::decode_residual_add(&slice)
                                && !internal_defs.contains(&y)
                                && matches!(
                                    trace.values[y.0 as usize].def,
                                    Def::Op(_) | Def::Merge(_)
                                )
                                && trace.values[y.0 as usize].ty == trace.values[y_out.0 as usize].ty
                                && !uses.held[y.0 as usize]
                                && uses.readers[y.0 as usize]
                                    .iter()
                                    .all(|&r| matched.contains(&(r as usize)) || (r as usize) < first_m)
                                && !aliases.iter().any(|&(o, _)| o == y_out)
                            {
                                aliases.push((y_out, y));
                            }
                        }
                    }
                    let call = bound::bind_call(
                        rule,
                        alt,
                        &Match {
                            trace: &trace,
                            shape,
                            binding: &binding,
                        },
                    );
                    let realization = Realization {
                        guard: if pack_binding.unconditional {
                            RealizeGuard::Unconditional
                        } else {
                            RealizeGuard::Dynamic { batch_dep: true }
                        },
                        mode: pack_binding.abi.infer_capability(),
                        binding: Binding::Pack(pack_binding.id),
                        aliases,
                        layout_reqs: pack_binding.layout_reqs.clone(),
                        synth: None,
                        call: Some(call),
                        cost_us: pack_binding.cost_us,
                    };
                    let first = *matched.first().unwrap_or(&at);
                    let permuted = matches!(
                        cluster_and_attach_in_place(
                            &mut trace,
                            &mut uses,
                            &matched,
                            realization,
                            None,
                        ),
                        Some((_, Some(_)))
                    );
                    if permuted && first < at {
                        at = first;
                    } else {
                        at += 1;
                    }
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
                    u8::try_from(k).ok().map(|idx| (idx, LayoutReq::DeviceResident))
                } else {
                    None
                }
            })
            .collect();
        let realization = Realization {
            guard: RealizeGuard::Unconditional,
            mode: ExecCapability::CaptureSafe,
            binding: Binding::SynthRegion(key),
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

/// Matches custom bindings from an external `.star`-compiled [`Piepack`]
/// (those carrying a [`poem_ir::PackPayload`]) against `trace.nodes`,
/// clustering and attaching non-destructive [`Cover`] realizations typed by
/// M5 [`BindingAbi`]. External bindings take priority over built-in rules on
/// identical spans.
#[must_use]
pub fn annotate_pack(mut trace: Trace, pack: &Piepack) -> Trace {
    let mut uses = Uses::of(&trace);
    for binding in &pack.bindings {
        if binding.payload.is_none() || binding.op_signature.is_empty() {
            continue;
        }
        let pat_len = binding.op_signature.len();
        let mode = binding.abi.infer_capability();
        let mut i = 0usize;
        while i + pat_len <= trace.nodes.len() {
            let matches_sig = (0..pat_len)
                .all(|j| trace.nodes[i + j].op.name() == binding.op_signature[j]);
            if !matches_sig {
                i += 1;
                continue;
            }
            let same_context = (1..pat_len).all(|j| {
                trace.nodes[i + j].guard == trace.nodes[i].guard
                    && trace.nodes[i + j].layer == trace.nodes[i].layer
            });
            if !same_context {
                i += 1;
                continue;
            }
            // Verify dataflow connectedness for multi-op patterns (supports
            // DAG diamonds/merges like `Cast(x), Cast(y) -> Add -> Cast -> Rmsnorm`).
            if pat_len > 1 {
                let mut def_at: BTreeMap<ValueId, usize> = BTreeMap::new();
                let mut buf = Vec::new();
                let mut adj: Vec<Vec<usize>> = vec![Vec::new(); pat_len];
                for j in 0..pat_len {
                    buf.clear();
                    trace.nodes[i + j].op.inputs(&mut buf);
                    for v in &buf {
                        if let Some(&src) = def_at.get(v) {
                            adj[src].push(j);
                            adj[j].push(src);
                        }
                    }
                    buf.clear();
                    trace.nodes[i + j].op.outputs(&mut buf);
                    for v in &buf {
                        def_at.insert(*v, j);
                    }
                }
                let mut seen = vec![false; pat_len];
                let mut stack = vec![0usize];
                seen[0] = true;
                while let Some(u) = stack.pop() {
                    for &w in &adj[u] {
                        if !seen[w] {
                            seen[w] = true;
                            stack.push(w);
                        }
                    }
                }
                if !seen.into_iter().all(|s| s) {
                    i += 1;
                    continue;
                }
            }
            let span = (i as u32)..((i + pat_len) as u32);
            let (ins, outs) = boundary_io(&trace, &uses, &span);
            if ins.is_empty() || outs.is_empty() {
                i += 1;
                continue;
            }
            if let Some(poem_ir::PackPayload::CudaRowBody {
                arity: Some((want_ins, want_outs)),
                ..
            }) = &binding.payload
                && (ins.len() as u32 != *want_ins || outs.len() as u32 != *want_outs)
            {
                i += 1;
                continue;
            }
            let width = outs
                .first()
                .and_then(|v| match &trace.values[v.0 as usize].ty {
                    poem_ir::Ty::Tensor { shape, .. } => shape.last().and_then(|d| match d {
                        poem_ir::Dim::Const(w) => u32::try_from(*w).ok(),
                        _ => None,
                    }),
                    poem_ir::Ty::Struct(_) => None,
                })
                .unwrap_or(0);
            let synth = matches!(binding.payload, Some(poem_ir::PackPayload::CudaRowBody { .. }))
                .then_some(SynthSite {
                    reads: Vec::new(),
                    width,
                    cache: None,
                });
            let realization = Realization {
                guard: if binding.unconditional {
                    RealizeGuard::Unconditional
                } else {
                    RealizeGuard::Dynamic { batch_dep: false }
                },
                mode,
                binding: Binding::Pack(binding.id),
                aliases: Vec::new(),
                layout_reqs: binding.layout_reqs.clone(),
                synth,
                call: None,
                cost_us: binding.cost_us,
            };
            let matched: BTreeSet<usize> = (i..i + pat_len).collect();
            if let Some((cid, _)) =
                cluster_and_attach_in_place(&mut trace, &mut uses, &matched, realization.clone(), Some((ins, outs)))
            {
                // Ensure external pack binding is tried FIRST if this span already had candidates.
                let cands = &mut trace.covers[cid.0 as usize].candidates;
                if cands.len() > 1
                    && let Some(pos) = cands.iter().position(|c| *c == realization)
                    && pos > 0
                {
                    let r = cands.remove(pos);
                    cands.insert(0, r);
                }
                i += pat_len;
            } else {
                i += 1;
            }
        }
    }
    trace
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

        let rule_list = vec![rules::residual_add_rmsnorm()];
        let pack = compile_pack("cuda-sm89", &rule_list);
        assert_eq!(pack.bindings.len(), 1);
        assert_eq!(pack.bindings[0].symbol, "fused.residual_add_rmsnorm");

        trace = annotate_rules(trace, &rule_list, &pack);

        // 1. Primitive mathematical ops are 100% preserved.
        assert_eq!(trace.nodes.len(), 16);
        assert_eq!(trace.covers.len(), 1);
        assert_eq!(trace.covers[0].span, 1..16);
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

    #[test]
    fn bound_call_populates_every_rule_cover_across_all_29_packages_deterministically() {
        let all_rules = rules::all();
        let pack = compile_pack("cuda", all_rules.iter());
        let mut total_covers = 0usize;
        let mut seen_symbols = BTreeSet::new();

        let mut smallest_by_pkg: BTreeMap<&str, &crate::catalog::Deployment> = BTreeMap::new();
        for row in crate::catalog::deployments() {
            let name = row.package.name();
            smallest_by_pkg
                .entry(name)
                .and_modify(|cur| {
                    if row.model.layers < cur.model.layers
                        || (row.model.layers == cur.model.layers && row.model.mini && !cur.model.mini)
                    {
                        *cur = row;
                    }
                })
                .or_insert(row);
        }
        for row in smallest_by_pkg.into_values() {
            let base = row.trace(Platform::Cuda);
            let fused_a = annotate_rules(base.clone(), all_rules.iter(), &pack);
            let fused_b = annotate_rules(base, all_rules.iter(), &pack);
            assert_eq!(
                poem_ir::cover::covers_digest(&fused_a),
                poem_ir::cover::covers_digest(&fused_b),
                "{}: BoundCall digest must be deterministic",
                row.name
            );
            for cover in &fused_a.covers {
                for cand in &cover.candidates {
                    if let Binding::Pack(bid) = cand.binding {
                        let expected_sym = &pack.get(bid).expect("pack binding").symbol;
                        let call = cand.call.as_ref().unwrap_or_else(|| {
                            panic!("{}: missing BoundCall for {expected_sym}", row.name)
                        });
                        assert_eq!(call.symbol.as_str(), expected_sym.as_str());
                        for &v in call.ins.iter().flatten().chain(call.outs.iter().flatten()) {
                            assert!(
                                (v.0 as usize) < fused_a.values.len(),
                                "{}: out-of-range ValueId {v:?} in {}",
                                row.name,
                                call.symbol
                            );
                        }
                        seen_symbols.insert(call.symbol.clone());
                        total_covers += 1;
                    }
                }
            }
        }
        assert!(
            total_covers > 500,
            "expected >500 bound covers across 29 packages, got {total_covers}"
        );
        assert!(
            seen_symbols.len() >= 30,
            "expected >=30 distinct symbols exercised, got {}",
            seen_symbols.len()
        );
    }
}
