//! Single-Pass Multi-Pattern Search, Declarative `TensorReq` Admission,
//! Maximal-Munch Laminar Selection, and Bottom-Up Topological Clustering (N6.0).
//!
//! Replaces sequential per-rule passes and `.when(...)` closures with:
//! 1. One `(anchor_op, anchor_tag)` index over all active [`PatternSpec`]s.
//! 2. Pre-`CoverSelect` [`ViewLayout`] contiguity + [`TensorReq`] checking.
//! 3. Maximal-Munch priority ranking (`(tuned_benefit, matched.len(), priority)`)
//!    with automatic laminar nesting (`A ⊂ B` fallback covers).
//! 4. Bottom-up (`Innermost -> Outermost`) topological clustering so nested
//!    child covers stay strictly contiguous when enclosing parents cluster.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use poem::pattern::Template;
use poem_ir::{
    Binding, BindingId, BoundAttr, BoundCall, CacheRow, Def, KernelSpec, KernelStage, LayoutReq,
    Operands, PatternAlt, PatternSpec, Realization, RealizeGuard, TensorReq, Trace, ValueId,
};

use super::Match;
use super::bound;
use super::cover::cluster_and_attach_in_place;
use super::search::{self, OpTag, Shape, Uses};
use crate::tree::Tree;
use crate::view_layout::ViewLayout;

/// One compiled pattern alternative paired with its backend [`KernelSpec`].
/// Its shape is shared with each sub-catalog that keeps the spec, which does
/// not plan it again.
#[derive(Clone)]
struct CompiledAlt {
    spec_idx: usize,
    pat_idx: usize,
    alt_idx: u8,
    shape: Arc<Shape>,
}

/// Active pattern + backend spec catalog indexed by `(anchor_op, anchor_tag)`.
#[derive(Clone)]
pub struct CompiledCatalog {
    pub patterns: Vec<PatternSpec>,
    pub specs: Vec<KernelSpec>,
    alts: Vec<CompiledAlt>,
    by_anchor: HashMap<(&'static str, OpTag), Vec<usize>>,
}

impl CompiledCatalog {
    /// Compiles `patterns` paired with backend `specs` into a single-pass
    /// anchor-indexed catalog.
    #[must_use]
    pub fn compile(patterns: Vec<PatternSpec>, specs: Vec<KernelSpec>) -> Self {
        let mut pat_by_key: BTreeMap<(&str, &str), usize> = BTreeMap::new();
        for (i, p) in patterns.iter().enumerate() {
            pat_by_key.insert((p.symbol.as_str(), p.form.as_str()), i);
        }
        let mut alts = Vec::new();
        let mut by_anchor: HashMap<(&'static str, OpTag), Vec<usize>> = HashMap::new();
        for (spec_idx, spec) in specs.iter().enumerate() {
            let Some(&pat_idx) = pat_by_key
                .get(&(spec.symbol.as_str(), spec.form.as_str()))
                .or_else(|| pat_by_key.get(&(spec.symbol.as_str(), "")))
            else {
                continue;
            };
            for (alt_idx, alt) in patterns[pat_idx].alts.iter().enumerate() {
                let shape = Shape::new(Template::from_pattern_alt(alt.clone()));
                let key = (shape.anchor_op, shape.anchor_tag);
                let id = alts.len();
                alts.push(CompiledAlt {
                    spec_idx,
                    pat_idx,
                    alt_idx: alt_idx as u8,
                    shape: Arc::new(shape),
                });
                by_anchor.entry(key).or_default().push(id);
            }
        }
        Self {
            patterns,
            specs,
            alts,
            by_anchor,
        }
    }

    /// Returns a sub-catalog keeping only specs matching `stage`.
    #[must_use]
    pub fn for_stage(&self, stage: KernelStage) -> Self {
        self.keeping(|s| s.stage == stage)
    }

    /// Returns a sub-catalog keeping only specs whose `symbol` passes `keep`.
    #[must_use]
    pub fn filtered(&self, keep: impl FnMut(&KernelSpec) -> bool) -> Self {
        self.keeping(keep)
    }

    /// This catalog without the alternatives `keep` fails.
    #[must_use]
    pub fn with_alts(mut self, mut keep: impl FnMut(&KernelSpec, &PatternAlt) -> bool) -> Self {
        let mut at = Vec::with_capacity(self.alts.len());
        let mut alts = Vec::with_capacity(self.alts.len());
        for alt in std::mem::take(&mut self.alts) {
            let pattern = &self.patterns[alt.pat_idx].alts[usize::from(alt.alt_idx)];
            let kept = keep(&self.specs[alt.spec_idx], pattern);
            at.push(kept.then_some(alts.len()));
            if kept {
                alts.push(alt);
            }
        }
        for ids in self.by_anchor.values_mut() {
            *ids = ids.iter().filter_map(|&id| at[id]).collect();
        }
        self.alts = alts;
        self
    }

    /// The catalog [`CompiledCatalog::compile`] makes of the specs `keep`
    /// passes, in their order, made from this one's planned shapes rather
    /// than planning each again.
    fn keeping(&self, mut keep: impl FnMut(&KernelSpec) -> bool) -> Self {
        let mut kept = vec![None; self.specs.len()];
        let mut specs = Vec::new();
        for (at, spec) in self.specs.iter().enumerate() {
            if keep(spec) {
                kept[at] = Some(specs.len());
                specs.push(spec.clone());
            }
        }
        let mut alts = Vec::new();
        let mut by_anchor: HashMap<(&'static str, OpTag), Vec<usize>> = HashMap::new();
        for alt in &self.alts {
            let Some(spec_idx) = kept[alt.spec_idx] else {
                continue;
            };
            by_anchor
                .entry((alt.shape.anchor_op, alt.shape.anchor_tag))
                .or_default()
                .push(alts.len());
            alts.push(CompiledAlt {
                spec_idx,
                pat_idx: alt.pat_idx,
                alt_idx: alt.alt_idx,
                shape: Arc::clone(&alt.shape),
            });
        }
        Self {
            patterns: self.patterns.clone(),
            specs,
            alts,
            by_anchor,
        }
    }
}

/// Whether each weight `m` binds that is stored in an order of its own
/// ([`poem_ir::ParamLayout::GateUpBlocks`]) is bound to a slot whose
/// requirement states that order: a pattern that states none reads its
/// weights as the checkpoint lays them, so it does not match a weight laid
/// otherwise.
fn reads_stored_orders(
    trace: &Trace,
    m: &Match,
    slots: &[String],
    reqs: &[&[(String, TensorReq)]],
) -> bool {
    slots.iter().all(|slot| {
        let Some(v) = m.get(slot) else {
            return true;
        };
        let Def::Weight(at) = trace.values[v.0 as usize].def else {
            return true;
        };
        let poem_ir::ParamLayout::GateUpBlocks { block } = trace.params[at as usize].layout else {
            return true;
        };
        reqs.iter()
            .flat_map(|reqs| reqs.iter())
            .any(|(named, req)| named == slot && req.gate_up_block == Some(block))
    })
}

/// Validates all declarative [`TensorReq`] constraints for a candidate match.
pub(super) fn check_tensor_reqs(
    trace: &Trace,
    views: &ViewLayout,
    m: &Match,
    reqs: &[(String, TensorReq)],
) -> bool {
    for (slot, req) in reqs {
        let Some(v) = m.get(slot) else {
            continue;
        };
        let decl = &trace.values[v.0 as usize];
        if req.contiguous && !views.is_contiguous(v) {
            return false;
        }
        if let Some(want_dt) = req.dtype
            && m.dtype(slot) != Some(want_dt)
        {
            return false;
        }
        if let Some(align) = req.align_cols {
            let Some(w) = m.width(slot) else {
                return false;
            };
            if w % u64::from(align) != 0 {
                return false;
            }
        }
        if let Some(max_c) = req.max_cols {
            let Some(w) = m.width(slot) else {
                return false;
            };
            if w > u64::from(max_c) {
                return false;
            }
        }
        if let Some(attr_name) = &req.cols_eq_attr {
            let Some(attr_val) = m.get_u32(attr_name) else {
                return false;
            };
            if m.width(slot) != Some(u64::from(attr_val)) {
                return false;
            }
        }
        if let Some(attr_name) = &req.cols_mod_attr {
            let Some(attr_val) = m.get_u32(attr_name) else {
                return false;
            };
            if attr_val == 0 || m.width(slot).is_none_or(|w| w % u64::from(attr_val) != 0) {
                return false;
            }
        }
        if let Some(want_cache_dt) = req.cache_dtype {
            let ok = match decl.def {
                Def::Cache(row) => matches!(
                    trace.caches.get(row as usize),
                    Some(CacheRow::Kv { dtype, .. }) if *dtype == want_cache_dt
                ),
                _ => false,
            };
            if !ok {
                return false;
            }
        }
        if let Some(want_param_dt) = req.param_dtype {
            let ok = match decl.def {
                Def::Weight(at) => trace
                    .params
                    .get(at as usize)
                    .is_some_and(|param| param.dtype == want_param_dt),
                _ => false,
            };
            if !ok {
                return false;
            }
        }
        if let Some(block) = req.gate_up_block {
            let ok = match decl.def {
                Def::Weight(at) => trace.params.get(at as usize).is_some_and(|param| {
                    param.layout == poem_ir::ParamLayout::GateUpBlocks { block }
                }),
                _ => false,
            };
            if !ok {
                return false;
            }
        }
    }
    true
}

/// Builds a [`BoundCall`] directly from a [`PatternSpec`] + matched [`Match`].
fn build_spec_bound_call(pat: &PatternSpec, alt: u8, m: &Match) -> BoundCall {
    let ins: Vec<Option<ValueId>> = pat.ins.iter().map(|slot| m.get(slot)).collect();
    let outs: Vec<Option<ValueId>> = pat.outs.iter().map(|slot| m.get(slot)).collect();
    let attrs: Vec<BoundAttr> = pat
        .attrs
        .iter()
        .map(|name| {
            // 1. Check compile-time consts stamped via `p.const_*` on this alt.
            if let Some((_, val)) = m
                .shape
                .template
                .consts
                .iter()
                .find(|(k, _)| k.as_ref() == name.as_str())
            {
                return val.clone();
            }
            // 2. Check bound wildcard attrs (`p.f32`, `p.u32`).
            if let Some(tree) = m.attr(name) {
                return match tree {
                    Tree::F32(bits) => BoundAttr::F32(f32::from_bits(*bits)),
                    Tree::Int(n) => u32::try_from(*n)
                        .map(BoundAttr::U32)
                        .unwrap_or(BoundAttr::I32(*n as i32)),
                    Tree::Bool(b) => BoundAttr::Bool(*b),
                    _ => BoundAttr::None,
                };
            }
            BoundAttr::None
        })
        .collect();
    BoundCall {
        symbol: pat.symbol.clone(),
        alt,
        ins: ins.into_boxed_slice(),
        outs: outs.into_boxed_slice(),
        attrs: attrs.into_boxed_slice(),
    }
}

struct Candidate {
    spec_idx: usize,
    matched: BTreeSet<usize>,
    call: BoundCall,
    aliases: Vec<(ValueId, ValueId)>,
    layout_reqs: Vec<(u8, LayoutReq)>,
    rank_key: (i64, usize, u32),
}

/// Derives safe, liveness-checked in-place aliases for a matched span:
/// 1. Propagates any primitive `op.aliases()` inside `matched` to external roots.
/// 2. Admits each declared `(out_slot, in_slot)` pair in `spec.inplace` when
///    `in_v` is an arena tensor (`Def::Op | Def::Merge`) of identical `Ty`,
///    not held by outputs/merges, and has no readers past `matched`.
fn derive_safe_aliases(
    trace: &Trace,
    uses: &Uses,
    matched: &BTreeSet<usize>,
    m: &Match,
    spec: &KernelSpec,
) -> Vec<(ValueId, ValueId)> {
    if spec.forbids_aliasing {
        return Vec::new();
    }
    let mut aliases = Vec::new();
    let mut internal_defs: BTreeSet<ValueId> = BTreeSet::new();
    let mut outs_buf = Vec::new();
    let mut alias_root: BTreeMap<ValueId, ValueId> = BTreeMap::new();
    let mut node_aliases = Vec::new();
    for &idx in matched {
        outs_buf.clear();
        trace.nodes[idx].op.outputs(&mut outs_buf);
        internal_defs.extend(outs_buf.iter().copied());
        node_aliases.clear();
        trace.nodes[idx].op.aliases(&mut node_aliases);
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
    let first_m = *matched.first().unwrap_or(&0);
    for (out_slot, in_slot) in &spec.inplace {
        let (Some(out_v), Some(in_v)) = (m.get(out_slot), m.get(in_slot)) else {
            continue;
        };
        if !internal_defs.contains(&in_v)
            && matches!(
                trace.values[in_v.0 as usize].def,
                Def::Op(_) | Def::Merge(_)
            )
            && trace.values[in_v.0 as usize].ty == trace.values[out_v.0 as usize].ty
            && !uses.held[in_v.0 as usize]
            && uses.readers[in_v.0 as usize]
                .iter()
                .all(|&r| matched.contains(&(r as usize)) || (r as usize) < first_m)
            && !aliases.iter().any(|&(o, _)| o == out_v)
        {
            aliases.push((out_v, in_v));
        }
    }
    aliases
}

/// Runs single-pass multi-pattern search, maximal-munch laminar selection,
/// and bottom-up (`Innermost -> Outermost`) topological clustering over `trace`.
#[must_use]
pub fn annotate_specs(
    trace: Trace,
    catalog: &CompiledCatalog,
    locked_benefits: &BTreeMap<String, i64>,
) -> Trace {
    annotate_specs_where(trace, catalog, |_| true, locked_benefits)
}

/// Like [`annotate_specs`], running only specs matching `include` while keeping
/// every `Binding::Pack(BindingId(spec_idx))` aligned to `catalog.specs`.
#[must_use]
pub fn annotate_specs_where(
    mut trace: Trace,
    catalog: &CompiledCatalog,
    include: impl Fn(&KernelSpec) -> bool,
    locked_benefits: &BTreeMap<String, i64>,
) -> Trace {
    if !catalog.specs.iter().any(&include) {
        return trace;
    }
    let views = ViewLayout::analyze(&trace);
    let mut uses = Uses::of(&trace);

    // Pre-mark nodes already claimed by an existing `Unconditional` cover
    // (e.g. `SynthAnchored`, `SynthRegion`, or an earlier `annotate_specs` stage).
    let mut unconditionally_covered = vec![false; trace.nodes.len()];
    for c in &trace.covers {
        if c.candidates
            .iter()
            .any(|cand| matches!(cand.guard, RealizeGuard::Unconditional) && !cand.may_decline)
        {
            for idx in c.span.start..c.span.end {
                if let Some(slot) = unconditionally_covered.get_mut(idx as usize) {
                    *slot = true;
                }
            }
        }
    }

    // 1. Single-pass multi-pattern enumeration over the immutable Trace.
    let mut raw: Vec<Candidate> = Vec::new();
    for at in 0..trace.nodes.len() {
        if unconditionally_covered[at] {
            continue;
        }
        let op = &trace.nodes[at].op;
        let key = (op.name(), search::op_tag(op));
        let Some(alt_ids) = catalog.by_anchor.get(&key) else {
            continue;
        };
        for &aid in alt_ids {
            let ca = &catalog.alts[aid];
            let spec = &catalog.specs[ca.spec_idx];
            if !include(spec) {
                continue;
            }
            let pat = &catalog.patterns[ca.pat_idx];
            let alt_spec = &pat.alts[ca.alt_idx as usize];
            let alt_reqs = &alt_spec.require;
            let alt_half = &alt_spec.half_attrs;
            let Some(binding) = search::matched_with(&trace, &uses, &ca.shape, at, |m| {
                check_tensor_reqs(&trace, &views, m, &pat.require)
                    && check_tensor_reqs(&trace, &views, m, alt_reqs)
                    && check_tensor_reqs(&trace, &views, m, &spec.require)
                    && reads_stored_orders(
                        &trace,
                        m,
                        &pat.ins,
                        &[&pat.require, alt_reqs, &spec.require],
                    )
                    && alt_half.iter().all(|(half, full)| {
                        matches!(
                            (m.get_u32(half), m.get_u32(full)),
                            (Some(h), Some(f)) if h * 2 == f
                        )
                    })
            }) else {
                continue;
            };
            let matched: BTreeSet<usize> = binding.nodes.iter().flatten().copied().collect();
            if matched.iter().any(|&idx| unconditionally_covered[idx]) {
                continue;
            }
            let m = Match {
                trace: &trace,
                shape: &ca.shape,
                binding: &binding,
            };
            let call =
                match bound::bind_call_builtin(&pat.symbol, &pat.form, ca.alt_idx as usize, &m) {
                    bound::BindOutcome::Bound(c) => c,
                    bound::BindOutcome::Declined => continue,
                    bound::BindOutcome::Unknown => build_spec_bound_call(pat, ca.alt_idx, &m),
                };
            // A pack none of whose configure variants takes the call's value
            // dtypes declines it at every fire: bound, an unconditional one
            // would cut the interior values the laminar walk then reads.
            if !takes_dtypes(&trace, &spec.impl_, pat, &call) {
                continue;
            }
            let aliases = derive_safe_aliases(&trace, &uses, &matched, &m, spec);
            let layout_reqs: Vec<(u8, LayoutReq)> = spec
                .layout_reqs
                .iter()
                .filter_map(|(in_slot, req)| {
                    let idx = pat.ins.iter().position(|s| s == in_slot)?;
                    Some((u8::try_from(idx).ok()?, *req))
                })
                .collect();
            let benefit = locked_benefits.get(&spec.symbol).copied().unwrap_or(0);
            let priority = spec.priority.max(pat.priority);
            raw.push(Candidate {
                spec_idx: ca.spec_idx,
                matched,
                call,
                aliases,
                layout_reqs,
                rank_key: (benefit, binding.nodes.len(), priority),
            });
        }
    }

    // 2. Maximal-Munch Priority selection preserving laminar nesting
    //    (A ∩ B = ∅, A ⊂ B, or B ⊂ A; highest rank_key wins boundary overlaps).
    raw.sort_by(|a, b| {
        b.rank_key
            .cmp(&a.rank_key)
            .then_with(|| a.matched.first().cmp(&b.matched.first()))
    });

    let mut chosen: Vec<Candidate> = Vec::new();
    for cand in raw {
        // Never attach two overlapping/nested covers of the same symbol.
        let same_sym_overlap = chosen
            .iter()
            .any(|c| !c.matched.is_disjoint(&cand.matched) && c.call.symbol == cand.call.symbol);
        if same_sym_overlap {
            continue;
        }
        let laminar_ok = chosen.iter().all(|c| {
            let disjoint = cand.matched.is_disjoint(&c.matched);
            let sub = cand.matched.is_subset(&c.matched);
            let sup = c.matched.is_subset(&cand.matched);
            disjoint || sub || sup
        });
        if !laminar_ok {
            continue;
        }
        // Do not nest over or inside an already-chosen `Unconditional` cover
        // (an unconditional cover never dynamically declines at runtime).
        let conflicts_unconditional = chosen.iter().any(|c| {
            !c.matched.is_disjoint(&cand.matched) && catalog.specs[c.spec_idx].unconditional
        });
        if conflicts_unconditional {
            continue;
        }
        chosen.push(cand);
    }

    // 3. Bottom-Up (`Innermost -> Outermost`) topological clustering:
    //    cluster smallest `matched.len()` covers FIRST so every nested child
    //    cover is a contiguous `Range<u32>` before its enclosing parent clusters.
    chosen.sort_by(|a, b| {
        a.matched
            .len()
            .cmp(&b.matched.len())
            .then_with(|| b.rank_key.cmp(&a.rank_key))
    });

    let mut cur_pos: Vec<usize> = (0..trace.nodes.len()).collect();
    for cand in chosen {
        let spec = &catalog.specs[cand.spec_idx];
        let remapped: BTreeSet<usize> = cand.matched.iter().map(|&old| cur_pos[old]).collect();
        let realizations = build_spec_realizations(spec, cand.spec_idx as u32, &cand);
        let mut iter = realizations.into_iter();
        let Some(first) = iter.next() else {
            continue;
        };
        if let Some((cid, maybe_pos)) =
            cluster_and_attach_in_place(&mut trace, &mut uses, &remapped, first, None)
        {
            for extra in iter {
                trace.covers[cid.0 as usize].candidates.push(extra);
            }
            unify_cover_guard(&mut trace, cid);
            if let Some(new_pos) = maybe_pos {
                for p in &mut cur_pos {
                    *p = new_pos[*p] as usize;
                }
            }
        }
    }
    debug_assert_eq!(
        poem_ir::cover::verify_laminar(&trace.covers, trace.nodes.len()),
        Ok(())
    );

    trace
}

/// The guard a cover runs under: the one guard but `Always` its nodes hold,
/// or `Always` (a match joins `Always` nodes with nodes of one guard alone).
#[must_use]
pub fn cover_guard(trace: &Trace, cover: &poem_ir::Cover) -> poem_ir::Guard {
    search::fused_guard(
        trace,
        (cover.span.start..cover.span.end).map(|n| n as usize),
    )
    .clone()
}

/// Puts every node of cover `cid` under [`cover_guard`]: a match that mixed
/// `Always` nodes with nodes of a guard `G` runs as one cover under `G`, its
/// `Always` nodes' outputs read inside it alone (the match refuses
/// otherwise), so everything downstream (regions, class masks, regime
/// splits, steps) reads the cover's guard off any of its nodes. A cover all
/// `Always` or all `G` is left as it is.
fn unify_cover_guard(trace: &mut Trace, cid: poem_ir::CoverId) {
    let cover = &trace.covers[cid.0 as usize];
    let span = cover.span.start as usize..cover.span.end as usize;
    let guard = cover_guard(trace, cover);
    if guard == poem_ir::Guard::Always {
        return;
    }
    for node in &mut trace.nodes[span] {
        if node.guard == poem_ir::Guard::Always {
            node.guard = guard.clone();
        }
    }
}

/// Whether `impl_` may run `call`: some configure variant's `when` names no
/// slot dtype other than the one its value has in `trace`. A slot of a weight
/// or a cache row (whose planes may land in another dtype), or one the call
/// leaves unbound, is
/// not judged here, nor is anything past dtypes (the device, an attribute):
/// those the variant's `configure` decides at load.
fn takes_dtypes(
    trace: &Trace,
    impl_: &poem_ir::KernelImpl,
    pat: &PatternSpec,
    call: &BoundCall,
) -> bool {
    let dtype_of = |slot: &str| -> Option<poem_ir::Dtype> {
        let value = pat
            .ins
            .iter()
            .position(|name| name == slot)
            .and_then(|at| call.ins.get(at))
            .or_else(|| {
                pat.outs
                    .iter()
                    .position(|name| name == slot)
                    .and_then(|at| call.outs.get(at))
            })
            .copied()
            .flatten()?;
        let decl = trace.values.get(value.0 as usize)?;
        match (&decl.def, &decl.ty) {
            (Def::Weight(_) | Def::Bank(_) | Def::Cache(_), _) | (_, poem_ir::Ty::Struct(_)) => {
                None
            }
            (_, poem_ir::Ty::Tensor { dtype, .. }) => Some(*dtype),
        }
    };
    match impl_ {
        poem_ir::KernelImpl::PoemConfigure(spec) => {
            spec.variants.is_empty()
                || spec.variants.iter().any(|variant| {
                    variant.when.iter().all(|(key, want)| {
                        match (key.strip_suffix(".dtype"), want) {
                            (Some(slot), poem_ir::WhenValue::Dtype(want)) => {
                                dtype_of(slot).is_none_or(|have| have == *want)
                            }
                            _ => true,
                        }
                    })
                })
        }
        poem_ir::KernelImpl::ByBucketRows(arms) => arms
            .iter()
            .any(|arm| takes_dtypes(trace, &arm.impl_, pat, call)),
        _ => true,
    }
}

/// Converts a backend [`KernelSpec`] into one or more [`Realization`]s (expanding
/// `KernelImpl::ByBucketRows` into per-arm `RealizeGuard::BucketRange` candidates
/// so Dual-Arena carving excludes inactive arms and `is_class_total` recognizes
/// exhaustive bucket tables).
fn build_spec_realizations(spec: &KernelSpec, spec_idx: u32, cand: &Candidate) -> Vec<Realization> {
    let mode = spec.abi.infer_capability();
    if let poem_ir::KernelImpl::ByBucketRows(arms) = &spec.impl_
        && !arms.is_empty()
    {
        let mut prev_hi: u32 = 0;
        let mut out = Vec::with_capacity(arms.len());
        for arm in arms {
            let min_rows = prev_hi.saturating_add(1);
            if let Some(hi) = arm.max_rows {
                prev_hi = prev_hi.max(hi);
            }
            let arm_scratch = arm.impl_.scratch();
            let scratch = if arm_scratch.is_empty() {
                spec.scratch.clone()
            } else {
                arm_scratch
            };
            out.push(Realization {
                guard: RealizeGuard::BucketRange {
                    min_rows,
                    max_rows: arm.max_rows,
                },
                mode,
                binding: Binding::Pack(BindingId(spec_idx)),
                may_decline: spec.may_decline,
                scratch,
                aliases: cand.aliases.clone(),
                layout_reqs: cand.layout_reqs.clone(),
                synth: None,
                call: Some(cand.call.clone()),
                cost_us: spec.cost_us,
            });
        }
        return out;
    }

    let impl_scratch = spec.impl_.scratch();
    let scratch = if impl_scratch.is_empty() {
        spec.scratch.clone()
    } else {
        impl_scratch
    };
    vec![Realization {
        guard: if spec.unconditional {
            RealizeGuard::Unconditional
        } else {
            RealizeGuard::Dynamic { batch_dep: true }
        },
        mode,
        binding: Binding::Pack(BindingId(spec_idx)),
        may_decline: spec.may_decline,
        scratch,
        aliases: cand.aliases.clone(),
        layout_reqs: cand.layout_reqs.clone(),
        synth: None,
        call: Some(cand.call.clone()),
        cost_us: spec.cost_us,
    }]
}

#[cfg(test)]
mod tests {
    use super::*;
    use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Weight, ops, trace_hybrid};

    #[test]
    fn catalogs_share_compiled_shapes_only_without_an_overlay() {
        use crate::kernels::load_catalog_with_overlay;

        let first = load_catalog_with_overlay("metal", None);
        let second = load_catalog_with_overlay("metal", None);
        let dir = tempfile::tempdir().expect("an overlay folder");
        let overlaid = load_catalog_with_overlay("metal", Some(dir.path()));
        let again = load_catalog_with_overlay("metal", Some(dir.path()));
        assert!(!first.alts.is_empty());
        assert_eq!(first.alts.len(), second.alts.len());
        assert_eq!(first.alts.len(), overlaid.alts.len());
        assert_eq!(first.alts.len(), again.alts.len());
        for (at, alt) in first.alts.iter().enumerate() {
            assert!(Arc::ptr_eq(&alt.shape, &second.alts[at].shape));
            assert!(!Arc::ptr_eq(&alt.shape, &overlaid.alts[at].shape));
            assert!(!Arc::ptr_eq(
                &overlaid.alts[at].shape,
                &again.alts[at].shape
            ));
        }
    }

    struct ResidualNormModel;

    impl ForwardHybrid for ResidualNormModel {
        fn states(&self) -> StateRows {
            StateRows::new()
        }

        fn forward(&self, inputs: Input) {
            let x = inputs.input("x", Dtype::Bf16, poem_ir::InputAxis::Row, 64, None);
            let y_in = inputs.input("y", Dtype::Bf16, poem_ir::InputAxis::Row, 64, None);
            let y = ops::elemwise::copy(&y_in);
            let w = Weight::sym("w", [64], Dtype::Bf16);
            let sum = ops::elemwise::residual_add(&x, &y);
            let out = ops::elemwise::rmsnorm(&sum, &w, 1e-6);
            poem::output("out", &out, None);
        }
    }

    /// [`ResidualNormModel`], its residual sum an output too.
    struct ResidualNormSumModel;

    impl ForwardHybrid for ResidualNormSumModel {
        fn states(&self) -> StateRows {
            StateRows::new()
        }

        fn forward(&self, inputs: Input) {
            let x = inputs.input("x", Dtype::Bf16, poem_ir::InputAxis::Row, 64, None);
            let y_in = inputs.input("y", Dtype::Bf16, poem_ir::InputAxis::Row, 64, None);
            let y = ops::elemwise::copy(&y_in);
            let w = Weight::sym("w", [64], Dtype::Bf16);
            let sum = ops::elemwise::residual_add(&x, &y);
            let out = ops::elemwise::rmsnorm(&sum, &w, 1e-6);
            poem::output("sum", &sum, None);
            poem::output("out", &out, None);
        }
    }

    fn residual_norm_catalog() -> CompiledCatalog {
        let elemwise_lib = include_str!("../../../../models/lib/elemwise.poem");
        let norm_lib = include_str!("../../../../models/lib/norm.poem");
        let pat_src = r#"
load("//lib/elemwise.poem", "residual_add")
load("//lib/norm.poem", "rmsnorm", "rmsnorm_plus_one")

def pat_res_rmsnorm(plus_one):
    def trace(p):
        p.free("value")
        x, y, w = p.rows("x"), p.rows("y"), p.weight("weight")
        s = p.export("y_out", residual_add(x, y))
        out = rmsnorm_plus_one(s, w, 1e-5) if plus_one else rmsnorm(s, w, 1e-5)
        p.export("out", out)
        p.const_bool("plus_one", plus_one)
    return trace

def pat_res_add():
    def trace(p):
        x, y = p.rows("x"), p.rows("y")
        p.export("y_out", residual_add(x, y))
    return trace

pattern_def(
    symbol = "fused.residual_add_rmsnorm",
    patterns = [pat_res_rmsnorm(False), pat_res_rmsnorm(True)],
    ins = ["x", "y", "weight"],
    outs = ["y_out", "out"],
    attrs = ["plus_one"],
    priority = 100,
)

pattern_def(
    symbol = "fused.residual_add",
    patterns = [pat_res_add()],
    ins = ["x", "y"],
    outs = ["y_out"],
    attrs = [],
    priority = 50,
)
"#;
        let optim_src = r#"
optim(
    symbol = "fused.residual_add_rmsnorm",
    target = "cuda",
    unconditional = False,
    inplace = {"y_out": "y"},
    require = {"x": req(dtype = dtype.bf16, contiguous = True, max_cols = 8192)},
)
optim(
    symbol = "fused.residual_add",
    target = "cuda",
    unconditional = False,
    inplace = {"y_out": "y"},
    require = {"x": req(dtype = dtype.bf16, contiguous = True)},
)
"#;
        let patterns = poem::star::pattern::eval_pattern_source(
            "norm.poem",
            pat_src,
            &[
                ("//lib/elemwise.poem", elemwise_lib),
                ("//lib/norm.poem", norm_lib),
            ],
        )
        .expect("eval patterns");
        let specs =
            poem::star::pattern::eval_optim_source("optim.poem", optim_src).expect("eval optim");
        CompiledCatalog::compile(patterns, specs)
    }

    /// The trace of [`ResidualNormModel`], each node reading input `x` (or
    /// what it made) under `x`, every other under `rest`: how the recorder
    /// guards a block whose `x` comes from a split arm and whose `y` does not
    /// (an `hc_fold`'s streams, say).
    fn residual_norm_guarded(x: &poem_ir::Guard, rest: &poem_ir::Guard) -> Trace {
        let mut trace = trace_hybrid("star_e2e", &ResidualNormModel, Platform::Cuda);
        // Value 0 is input `x`, the first the model declares.
        assert!(matches!(trace.values[0].def, poem_ir::Def::Input(_)));
        let mut tainted = vec![false; trace.values.len()];
        tainted[0] = true;
        let (mut ins, mut outs) = (Vec::new(), Vec::new());
        for node in &mut trace.nodes {
            ins.clear();
            outs.clear();
            node.op.inputs(&mut ins);
            node.op.outputs(&mut outs);
            let reads_x = ins.iter().any(|v| tainted[v.0 as usize]);
            node.guard = if reads_x { x.clone() } else { rest.clone() };
            for v in &outs {
                tainted[v.0 as usize] |= reads_x;
            }
        }
        trace
    }

    #[test]
    fn a_match_mixing_always_nodes_with_one_guard_fuses_under_that_guard() {
        let g = !poem_ir::Guard::Fact(0);
        let trace = residual_norm_guarded(&g, &poem_ir::Guard::Always);
        let always: Vec<usize> = (1..16)
            .filter(|&n| trace.nodes[n].guard == poem_ir::Guard::Always)
            .collect();
        assert!(
            !always.is_empty(),
            "the nodes reading `y` alone stay Always"
        );
        let fused = annotate_specs(trace, &residual_norm_catalog(), &BTreeMap::new());
        let parent = fused
            .covers
            .iter()
            .find(|c| c.span == (1..16))
            .expect("the mixed match forms one cover 1..16");
        assert_eq!(cover_guard(&fused, parent), g);
        // Every node of the cover runs under G, so where G does not hold
        // (Fact 0 set) the cover is skipped whole.
        for (n, node) in fused.nodes.iter().enumerate().take(16).skip(1) {
            assert_eq!(node.guard, g, "node {n}");
        }
        assert!(!g.holds(1) && g.holds(0));
    }

    /// `y + x` over bf16 rows, the sum written at `out`.
    /// `x + y` of x at `.0`, y at bf16, summed into `.1`.
    struct ResidualAddModel(Dtype, Dtype);

    impl ForwardHybrid for ResidualAddModel {
        fn states(&self) -> StateRows {
            StateRows::new()
        }

        fn forward(&self, inputs: Input) {
            let x = inputs.input("x", self.0, poem_ir::InputAxis::Row, 64, None);
            let y_in = inputs.input("y", Dtype::Bf16, poem_ir::InputAxis::Row, 64, None);
            let y = ops::elemwise::copy(&y_in);
            let (xf, yf) = (
                ops::elemwise::cast(&x, Dtype::F32),
                ops::elemwise::cast(&y, Dtype::F32),
            );
            let sum = ops::elemwise::cast(&ops::elemwise::add(&yf, &xf), self.1);
            poem::output("sum", &sum, None);
        }
    }

    #[test]
    fn a_pack_binds_the_dtypes_its_template_states() {
        let symbols = |x, out| {
            let trace = trace_hybrid("star_e2e", &ResidualAddModel(x, out), Platform::Cuda);
            let fused = annotate_specs(trace, &residual_norm_catalog(), &BTreeMap::new());
            fused
                .covers
                .iter()
                .flat_map(|c| &c.candidates)
                .filter_map(|c| c.call.as_ref().map(|call| call.symbol.clone()))
                .collect::<Vec<_>>()
        };
        assert_eq!(symbols(Dtype::Bf16, Dtype::Bf16), ["fused.residual_add"]);
        // bf16 + bf16 into an F32 sum: the kernel would write bf16 rows.
        assert!(symbols(Dtype::Bf16, Dtype::F32).is_empty());
        // an f32 x beside a bf16 y, both stated at one dtype: the kernel
        // reads them alike.
        assert!(symbols(Dtype::F32, Dtype::Bf16).is_empty());
    }

    #[test]
    fn a_match_over_two_guards_does_not_fuse() {
        let trace = residual_norm_guarded(&poem_ir::Guard::Fact(0), &poem_ir::Guard::Fact(1));
        let fused = annotate_specs(trace, &residual_norm_catalog(), &BTreeMap::new());
        assert!(
            !fused.covers.iter().any(|c| c.span == (1..16)),
            "two guards never join one cover"
        );
        assert!(fused.covers.iter().all(|c| {
            let g = &fused.nodes[c.span.start as usize].guard;
            (c.span.start..c.span.end).all(|n| fused.nodes[n as usize].guard == *g)
        }));
    }

    #[test]
    fn an_always_node_read_outside_refuses_the_mixed_match() {
        let g = poem_ir::Guard::Fact(0);
        // The residual sum (an output of the trace) is Always; only the
        // norm's tail is under G.
        let mut trace = trace_hybrid("star_e2e", &ResidualNormSumModel, Platform::Cuda);
        for node in &mut trace.nodes[5..16] {
            node.guard = g.clone();
        }
        let catalog = residual_norm_catalog();
        let ca = catalog
            .alts
            .iter()
            .find(|ca| catalog.specs[ca.spec_idx].symbol == "fused.residual_add_rmsnorm")
            .expect("the norm's alt");
        let all_always = {
            let mut t = trace.clone();
            t.nodes
                .iter_mut()
                .for_each(|n| n.guard = poem_ir::Guard::Always);
            t
        };
        let anchors = |t: &Trace| {
            let uses = Uses::of(t);
            (0..t.nodes.len())
                .filter(|&at| search::matched_with(t, &uses, &ca.shape, at, |_| true).is_some())
                .count()
        };
        assert_eq!(anchors(&all_always), 1, "unguarded, the norm matches");
        assert_eq!(anchors(&trace), 0, "the mixed match is refused");
        let uses = Uses::of(&all_always);
        let at = (0..all_always.nodes.len())
            .find(|&at| search::matched_with(&all_always, &uses, &ca.shape, at, |_| true).is_some())
            .expect("the norm's anchor");
        let binding = search::matched_with(&all_always, &uses, &ca.shape, at, |_| true)
            .expect("the norm's binding");
        let uses = Uses::of(&trace);
        assert!(matches!(
            search::mixed_guard_refusal(&trace, &uses, &binding),
            Some(search::MixedGuardRefusal::AlwaysOutputEscapes { .. })
        ));
        let fused = annotate_specs(trace, &catalog, &BTreeMap::new());
        assert!(!fused.covers.iter().any(|c| c.span == (1..16)));
        assert!(
            fused.covers.iter().any(|c| c.span == (1..5)),
            "the all-Always add still fuses"
        );
    }

    #[test]
    fn moe_glu_interleaved_casts_binds_without_panic() {
        struct InterleavedMoEGluModel;
        impl ForwardHybrid for InterleavedMoEGluModel {
            fn states(&self) -> StateRows {
                StateRows::new()
            }
            fn forward(&self, inputs: Input) {
                let gate = inputs.input("gate", Dtype::Bf16, poem_ir::InputAxis::Row, 128, None);
                let up = inputs.input("up", Dtype::Bf16, poem_ir::InputAxis::Row, 128, None);
                // Interleaved casts as emitted by MoE / EP staging:
                //   [Cast(gate), Silu, Cast(up), Mul, Cast]
                let gf = ops::elemwise::cast(&gate, Dtype::F32);
                let gated = ops::elemwise::unary(&gf, poem_ir::UnaryOp::Silu);
                let uf = ops::elemwise::cast(&up, Dtype::F32);
                let prod = ops::elemwise::mul(&gated, &uf);
                let y = ops::elemwise::cast(&prod, Dtype::Bf16);
                poem::output("y", &y, None);
            }
        }

        let trace = trace_hybrid(
            "moe_interleaved_glu",
            &InterleavedMoEGluModel,
            Platform::Cuda,
        );
        assert_eq!(trace.nodes.len(), 5);
        let catalog = CompiledCatalog::compile(
            crate::kernels::builtin_patterns("cuda").to_vec(),
            crate::kernels::builtin_specs("cuda").to_vec(),
        );
        let fused = annotate_specs(trace, &catalog, &BTreeMap::new());
        let cover = fused
            .covers
            .iter()
            .find(|c| {
                c.candidates
                    .iter()
                    .any(|r| r.call.as_ref().is_some_and(|b| b.symbol == "fused.glu"))
            })
            .expect("interleaved-cast MoE GLU must bind to fused.glu");
        assert_eq!(cover.span, 0..5);
        let call = cover.candidates[0].call.as_ref().expect("bound call");
        assert!(call.ins[0].is_none(), "unpacked GLU has no packed input");
        assert!(call.ins[1].is_some(), "gate input bound");
        assert!(call.ins[2].is_some(), "up input bound");
        assert!(call.ins[3].is_none(), "unweighted GLU has no weights");
        assert!(call.outs[0].is_some(), "output bound");
        assert_eq!(call.attr(0), &BoundAttr::Str("swiglu".into()));
        assert_eq!(call.attr(4), &BoundAttr::U32(128));
    }

    #[test]
    fn unbindable_builtin_match_declines_without_panic() {
        struct SingleSiluModel;
        impl ForwardHybrid for SingleSiluModel {
            fn states(&self) -> StateRows {
                StateRows::new()
            }
            fn forward(&self, inputs: Input) {
                let x = inputs.input("x", Dtype::F32, poem_ir::InputAxis::Row, 128, None);
                let y = ops::elemwise::silu(&x);
                poem::output("y", &y, None);
            }
        }

        let pat_src = r#"
def _bad_glu(p):
    x = p.rows("x", 128)
    y = ops.elemwise.silu(x)
    p.export("y", y)

pattern_def(
    symbol = "fused.glu",
    patterns = [_bad_glu],
    ins = ["x"],
    outs = ["y"],
    attrs = [],
    priority = 100,
)
"#;
        let optim_src = r#"
optim(
    symbol = "fused.glu",
    target = "cuda",
    unconditional = False,
)
"#;
        let patterns = poem::star::pattern::eval_pattern_source("bad.poem", pat_src, &[])
            .expect("eval pattern");
        let specs = poem::star::pattern::eval_optim_source("bad_optim.poem", optim_src)
            .expect("eval optim");
        let catalog = CompiledCatalog::compile(patterns, specs);

        let trace = trace_hybrid("unbindable_glu", &SingleSiluModel, Platform::Cuda);
        let fused = annotate_specs(trace, &catalog, &BTreeMap::new());
        assert!(
            fused.covers.is_empty(),
            "unbindable builtin match must decline cleanly rather than panicking"
        );
    }
}
