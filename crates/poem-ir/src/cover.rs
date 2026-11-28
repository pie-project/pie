//! Contiguous Laminar `Cover` Tree: backend kernel claims as non-destructive
//! annotations over `Trace::nodes` (Poem 3.0 Axiom 1).
//!
//! A backend kernel NEVER deletes or replaces mathematical ops in `Trace::nodes`.
//! Instead, matched convex subgraphs are clustered into contiguous `Range<u32>`
//! slices and annotated by a laminar tree of [`Cover`]s: for any two covers
//! `A`, `B` in `Trace::covers`, either `A ∩ B = ∅`, `A ⊆ B`, or `B ⊆ A`.

use std::collections::BTreeSet;
use std::fmt;
use std::ops::Range;

use serde::{Deserialize, Serialize};

use crate::check::classes::ClassTable;
use crate::guard::Guard;
use crate::operands::Operands;
use crate::trace::Trace;
use crate::value::{Def, ValueId};

/// How a synthesized row region (`Binding::SynthRegion`) reads one of its
/// inputs: row `r` reads row `ids[r]` of it where `by` names the ids (an index
/// into the cover's inputs, an i32 a row), else its own; and its columns from
/// `from` on (one half of a packed modulation, one layer's row of a stack).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RegionRead {
    pub by: Option<u32>,
    pub from: u32,
}

/// Index into `Trace::covers`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CoverId(pub u32);

/// Index into a loaded `.piepack` kernel binding table (zero strings/maps in `Trace`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct BindingId(pub u32);

/// What executes a [`Realization`] of a [`Cover`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Binding {
    /// Entry inside a loaded `.piepack` table.
    Pack(BindingId),
    /// Dynamically synthesized `kernels-ir` `Region` keyed by `Region::key()`.
    SynthRegion(u64),
    /// Dynamically synthesized `kernels-ir` `Anchored` contraction+epilogue keyed by `Anchored::key()`.
    SynthAnchored(u64),
    /// Dynamically synthesized `kernels-ir` `Anchored` epilogue over a landed product.
    SynthEpilogue(u64),
}

/// Optional per-site metadata for synthesized `kernels-ir` realizations.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub struct SynthSite {
    /// Non-default input read descriptors (`by`/`from`) for `Binding::SynthRegion`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reads: Vec<RegionRead>,
    /// Row width for `Binding::SynthRegion`.
    #[serde(default)]
    pub width: u32,
    /// Optional paged cache written by `Binding::SynthAnchored` / `Binding::SynthEpilogue`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache: Option<ValueId>,
}

/// Compile-time or runtime predicate gating a [`Realization`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RealizeGuard {
    /// Always applies regardless of class or batch size.
    Unconditional,
    /// Applies statically whenever the node's request class satisfies `Guard`.
    StaticFact(Guard),
    /// Runtime dispatch guard (e.g., batch-size or token-count heuristic).
    Dynamic { batch_dep: bool },
}

/// Static bucket row ceiling frozen into a captured graph (Axiom 4.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct BucketRows(pub u32);

/// Device pointer to a runtime-updated HBM window struct (`offset`, `live`)
/// read on graph replay without re-capturing (Axiom 4.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DeviceWindowPtr(pub u64);

/// Host-side live row count baked directly into kernel launch arguments:
/// unsafe to freeze inside a graph capture whose replay rows vary (Axiom 4.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct HostLiveRows(pub u32);

/// Row-extent source read by one launch parameter in a kernel's declared ABI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RowSource {
    /// Tensor buffer pointer, weight, or row-independent scalar.
    TensorOrScalar,
    /// Reads the captured bucket ceiling ([`BucketRows`]) — capture-safe.
    BucketRows,
    /// Reads dynamic live rows/offsets from HBM via [`DeviceWindowPtr`] — capture-safe.
    DeviceWindowPtr,
    /// Reads host-side [`HostLiveRows`] directly as a kernel arg — forces [`ExecCapability::EagerOnly`].
    HostLiveRows,
}

/// Typed kernel parameter ABI declaring the row source of each launch parameter.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub struct BindingAbi {
    /// Row source read by each launch parameter (in ABI order).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub params: Vec<RowSource>,
}

impl BindingAbi {
    /// Standard capture-safe ABI reading `(BucketRows, DeviceWindowPtr)`.
    #[must_use]
    pub fn capture_safe() -> Self {
        Self {
            params: vec![RowSource::BucketRows, RowSource::DeviceWindowPtr],
        }
    }

    /// Eager-only ABI baking host-side [`HostLiveRows`] into kernel arguments.
    #[must_use]
    pub fn eager_host_live() -> Self {
        Self {
            params: vec![RowSource::HostLiveRows],
        }
    }

    /// Constructs a typed ABI from explicit launch-parameter row sources.
    #[must_use]
    pub fn from_params(params: impl Into<Vec<RowSource>>) -> Self {
        Self {
            params: params.into(),
        }
    }

    /// Infers [`ExecCapability`] from the declared parameter row sources:
    /// any [`RowSource::HostLiveRows`] forces [`ExecCapability::EagerOnly`].
    #[must_use]
    pub fn infer_capability(&self) -> ExecCapability {
        ExecCapability::from_row_sources(&self.params)
    }
}

/// Execution capability inferred from kernel ABI (Axiom 4.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExecCapability {
    /// Reads [`DeviceWindowPtr`] + [`BucketRows`]: safe inside CUDA Graphs.
    CaptureSafe,
    /// Requires [`HostLiveRows`] or dynamic page-table staging: eager execution only.
    EagerOnly,
}

impl ExecCapability {
    /// Infers execution capability from launch parameter [`RowSource`] tokens.
    #[must_use]
    pub fn from_row_sources(params: &[RowSource]) -> Self {
        if params.contains(&RowSource::HostLiveRows) {
            ExecCapability::EagerOnly
        } else {
            ExecCapability::CaptureSafe
        }
    }
}

/// Physical weight/memory layout requirement declared orthogonally to logical
/// tensor types (Axiom 2.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LayoutReq {
    /// Natural contiguous row-major layout (`[N, K]`).
    Natural,
    /// Column-major / transposed layout (`[K, N]`, e.g. XLA TPU GEMM weights).
    ColMajor,
    /// Block-tiled U4g64 weight layout (`TILED_BAND x TILED_STEP`).
    U4g64Tiled,
    /// Requires device-resident memory (forbids host-streaming a table such as
    /// `Gather::Embed` when fused into a `Cover`).
    DeviceResident,
}

/// One candidate realization of a [`Cover`]'s exact contiguous `span`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Realization {
    pub guard: RealizeGuard,
    pub mode: ExecCapability,
    pub binding: Binding,
    /// Output -> input in-place alias pairs permitted by this realization
    /// (empty means this realization forbids in-place aliasing).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aliases: Vec<(ValueId, ValueId)>,
    /// `(input_index_in_cover_ins, LayoutReq)` requirements on boundary inputs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub layout_reqs: Vec<(u8, LayoutReq)>,
    /// Optional per-site metadata for synthesized `kernels-ir` realizations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub synth: Option<SynthSite>,
    pub cost_us: f32,
}

/// Contiguous laminar node in `Trace::covers`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Cover {
    /// Contiguous clustered slice in `Trace::nodes` (atomic to stream/region).
    pub span: Range<u32>,
    /// Nested sub-covers for partial-span fallbacks (e.g., `0..2` inside `0..4`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub children: Vec<CoverId>,
    /// Boundary SSA inputs read from outside `span`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ins: Vec<ValueId>,
    /// Boundary SSA outputs escaping `span`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub outs: Vec<ValueId>,
    /// Same-span realizations tried in order before descending to `children`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub candidates: Vec<Realization>,
}

/// Structural violation of the laminar `Cover` tree invariant.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoverError {
    EmptyOrOutOfBounds {
        cover: CoverId,
        span: Range<u32>,
        nodes: usize,
    },
    UnknownChild {
        parent: CoverId,
        child: CoverId,
    },
    ChildNotStrictlyInside {
        parent: CoverId,
        child: CoverId,
    },
    NonLaminarOverlap {
        a: CoverId,
        b: CoverId,
    },
    MultipleParents {
        child: CoverId,
    },
    DuplicateSpan {
        a: CoverId,
        b: CoverId,
    },
    UnlinkedNestedCover {
        outer: CoverId,
        inner: CoverId,
    },
}

impl fmt::Display for CoverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CoverError::EmptyOrOutOfBounds { cover, span, nodes } => write!(
                f,
                "cover {} has invalid span {}..{} for {nodes} nodes",
                cover.0, span.start, span.end
            ),
            CoverError::UnknownChild { parent, child } => write!(
                f,
                "cover {} references unknown child cover {}",
                parent.0, child.0
            ),
            CoverError::ChildNotStrictlyInside { parent, child } => write!(
                f,
                "child cover {} is not strictly contained inside parent cover {}",
                child.0, parent.0
            ),
            CoverError::NonLaminarOverlap { a, b } => write!(
                f,
                "covers {} and {} partially overlap (violating laminar nesting)",
                a.0, b.0
            ),
            CoverError::MultipleParents { child } => {
                write!(f, "cover {} has more than one parent", child.0)
            }
            CoverError::DuplicateSpan { a, b } => {
                write!(f, "covers {} and {} share an identical span", a.0, b.0)
            }
            CoverError::UnlinkedNestedCover { outer, inner } => write!(
                f,
                "cover {} lies strictly inside cover {} without a parent-child link",
                inner.0, outer.0
            ),
        }
    }
}

impl std::error::Error for CoverError {}

/// Verifies that `covers` forms a valid laminar forest over `0..node_count`.
pub fn verify_laminar(covers: &[Cover], node_count: usize) -> Result<(), CoverError> {
    let n = node_count as u32;
    for (i, c) in covers.iter().enumerate() {
        let id = CoverId(i as u32);
        if c.span.start >= c.span.end || c.span.end > n {
            return Err(CoverError::EmptyOrOutOfBounds {
                cover: id,
                span: c.span.clone(),
                nodes: node_count,
            });
        }
    }
    let mut parent_of: Vec<Option<usize>> = vec![None; covers.len()];
    for (i, parent) in covers.iter().enumerate() {
        let pid = CoverId(i as u32);
        for &cid in &parent.children {
            let Some(child) = covers.get(cid.0 as usize) else {
                return Err(CoverError::UnknownChild {
                    parent: pid,
                    child: cid,
                });
            };
            if parent_of[cid.0 as usize].is_some() {
                return Err(CoverError::MultipleParents { child: cid });
            }
            parent_of[cid.0 as usize] = Some(i);
            let strictly_inside = child.span.start >= parent.span.start
                && child.span.end <= parent.span.end
                && child.span != parent.span;
            if !strictly_inside {
                return Err(CoverError::ChildNotStrictlyInside {
                    parent: pid,
                    child: cid,
                });
            }
        }
    }
    let is_descendant = |inner: usize, outer: usize| -> bool {
        let mut cur = parent_of[inner];
        while let Some(p) = cur {
            if p == outer {
                return true;
            }
            cur = parent_of[p];
        }
        false
    };
    for i in 0..covers.len() {
        for j in (i + 1)..covers.len() {
            let a = &covers[i].span;
            let b = &covers[j].span;
            if a == b {
                return Err(CoverError::DuplicateSpan {
                    a: CoverId(i as u32),
                    b: CoverId(j as u32),
                });
            }
            let disjoint = a.end <= b.start || b.end <= a.start;
            let a_in_b = a.start >= b.start && a.end <= b.end;
            let b_in_a = b.start >= a.start && b.end <= a.end;
            if !disjoint && !a_in_b && !b_in_a {
                return Err(CoverError::NonLaminarOverlap {
                    a: CoverId(i as u32),
                    b: CoverId(j as u32),
                });
            }
            if a_in_b && !is_descendant(i, j) {
                return Err(CoverError::UnlinkedNestedCover {
                    outer: CoverId(j as u32),
                    inner: CoverId(i as u32),
                });
            }
            if b_in_a && !is_descendant(j, i) {
                return Err(CoverError::UnlinkedNestedCover {
                    outer: CoverId(i as u32),
                    inner: CoverId(j as u32),
                });
            }
        }
    }
    Ok(())
}

/// Root (top-level) covers not referenced as children of any other cover,
/// sorted by `span.start`.
#[must_use]
pub fn top_level_covers(covers: &[Cover]) -> Vec<CoverId> {
    if covers.is_empty() {
        return Vec::new();
    }
    let mut is_child = vec![false; covers.len()];
    for c in covers {
        for &child in &c.children {
            if let Some(slot) = is_child.get_mut(child.0 as usize) {
                *slot = true;
            }
        }
    }
    let mut roots: Vec<CoverId> = (0..covers.len())
        .filter(|&i| !is_child[i])
        .map(|i| CoverId(i as u32))
        .collect();
    roots.sort_by_key(|cid| covers[cid.0 as usize].span.start);
    roots
}

/// Maps each node index in `0..node_count` to its enclosing top-level [`CoverId`].
#[must_use]
pub fn cover_of_node(covers: &[Cover], node_count: usize) -> Vec<Option<CoverId>> {
    let mut map = vec![None; node_count];
    for cid in top_level_covers(covers) {
        let span = &covers[cid.0 as usize].span;
        for j in span.start..span.end {
            if let Some(slot) = map.get_mut(j as usize) {
                *slot = Some(cid);
            }
        }
    }
    map
}

/// Whether `cover`'s same-span `candidates` statically cover every request
/// class in which any node of `cover.span` can execute (either via an
/// [`RealizeGuard::Unconditional`] candidate, or via [`RealizeGuard::StaticFact`]
/// candidates whose union covers the cover's full `ClassSet`).
#[must_use]
pub fn is_class_total(cover: &Cover, classes: &ClassTable) -> bool {
    if cover
        .candidates
        .iter()
        .any(|c| matches!(c.guard, RealizeGuard::Unconditional))
    {
        return true;
    }
    let static_guards: Vec<&Guard> = cover
        .candidates
        .iter()
        .filter_map(|c| match &c.guard {
            RealizeGuard::StaticFact(g) => Some(g),
            _ => None,
        })
        .collect();
    if static_guards.is_empty() {
        return false;
    }
    let mut live_classes = BTreeSet::new();
    for j in cover.span.start..cover.span.end {
        if let Some(mask) = classes.node_mask.get(j as usize) {
            for class in mask.iter() {
                live_classes.insert(class);
            }
        }
    }
    if live_classes.is_empty() {
        return false;
    }
    live_classes.into_iter().all(|class| {
        classes.classes.get(class).is_some_and(|c| {
            static_guards
                .iter()
                .any(|g| c.words.iter().all(|&word| g.holds(word)))
        })
    })
}

/// Single Liveness Law (Poem 3.0 Axiom 1 + Rev 2 `ClassSet`-Total Liveness):
/// returns a boolean mask indexed by `ValueId` where `true` means the SSA value
/// takes **0 Arena bytes** because some class-total [`Cover`] strictly contains
/// its definition and all of its uses (and it does not escape via `cover.outs`,
/// `trace.outputs`, or `Def::Merge`).
#[must_use]
pub fn elided_values(trace: &Trace, classes: &ClassTable) -> Vec<bool> {
    let mut elided = vec![false; trace.values.len()];
    if trace.covers.is_empty() {
        return elided;
    }

    // Collect every value that escapes via trace outputs or Def::Merge arms.
    let mut escaped = vec![false; trace.values.len()];
    for out in &trace.outputs {
        for v in out.values() {
            if let Some(slot) = escaped.get_mut(v.0 as usize) {
                *slot = true;
            }
        }
    }
    for decl in &trace.values {
        if let Def::Merge(arms) = &decl.def {
            for &(arm, _) in arms {
                if let Some(slot) = escaped.get_mut(arm.0 as usize) {
                    *slot = true;
                }
            }
        }
    }

    // Collect all reader nodes for every ValueId.
    let mut readers: Vec<Vec<u32>> = vec![Vec::new(); trace.values.len()];
    let mut ins = Vec::new();
    for (j, node) in trace.nodes.iter().enumerate() {
        ins.clear();
        node.op.inputs(&mut ins);
        for &v in &ins {
            if let Some(list) = readers.get_mut(v.0 as usize) {
                list.push(j as u32);
            }
        }
    }

    for cover in &trace.covers {
        if !is_class_total(cover, classes) {
            continue;
        }
        let span = &cover.span;
        let mut outs_buf = Vec::new();
        for j in span.start..span.end {
            let Some(node) = trace.nodes.get(j as usize) else {
                continue;
            };
            outs_buf.clear();
            node.op.outputs(&mut outs_buf);
            for &v in &outs_buf {
                let idx = v.0 as usize;
                if idx >= trace.values.len() || escaped[idx] || cover.outs.contains(&v) {
                    continue;
                }
                let all_readers_inside = readers[idx]
                    .iter()
                    .all(|&u| u >= span.start && u < span.end);
                if all_readers_inside {
                    elided[idx] = true;
                }
            }
        }
    }
    elided
}

/// Computes the safe in-place alias pairs `(out, overwritten)` across `trace`
/// respecting the **Alias Policy Intersection Law** (Poem 3.0 Rev 2):
/// - Uncovered nodes emit their primitive `op.aliases()`.
/// - Covered spans emit ONLY alias pairs permitted by the **intersection** of
///   every reachable [`Realization`] and (when not class-total) its laminar
///   fallback (`children` / primitive leaf ops).
#[must_use]
pub fn effective_aliases(trace: &Trace, classes: &ClassTable) -> Vec<(ValueId, ValueId)> {
    let mut result = Vec::new();
    let owner = cover_of_node(&trace.covers, trace.nodes.len());
    let mut pairs = Vec::new();
    let mut visited_roots = BTreeSet::new();
    for (j, node) in trace.nodes.iter().enumerate() {
        match owner[j] {
            None => {
                pairs.clear();
                node.op.aliases(&mut pairs);
                result.extend_from_slice(&pairs);
            }
            Some(root) => {
                if visited_roots.insert(root) {
                    result.extend(cover_effective_aliases(trace, classes, root));
                }
            }
        }
    }
    result
}

fn cover_effective_aliases(
    trace: &Trace,
    classes: &ClassTable,
    cid: CoverId,
) -> BTreeSet<(ValueId, ValueId)> {
    let cover = &trace.covers[cid.0 as usize];
    let total = is_class_total(cover, classes);

    let mut sets: Vec<BTreeSet<(ValueId, ValueId)>> = cover
        .candidates
        .iter()
        .map(|cand| cand.aliases.iter().copied().collect())
        .collect();

    if !total || sets.is_empty() {
        sets.push(fallback_aliases(trace, classes, cover));
    }

    let mut iter = sets.into_iter();
    let Some(mut acc) = iter.next() else {
        return BTreeSet::new();
    };
    for next in iter {
        acc.retain(|pair| next.contains(pair));
    }
    acc
}

fn fallback_aliases(
    trace: &Trace,
    classes: &ClassTable,
    cover: &Cover,
) -> BTreeSet<(ValueId, ValueId)> {
    let mut out = BTreeSet::new();
    let mut child_of: Vec<Option<CoverId>> = vec![None; cover.span.len()];
    for &child in &cover.children {
        let cspan = &trace.covers[child.0 as usize].span;
        for j in cspan.start..cspan.end {
            child_of[(j - cover.span.start) as usize] = Some(child);
        }
    }
    let mut visited = BTreeSet::new();
    let mut pairs = Vec::new();
    for j in cover.span.start..cover.span.end {
        match child_of[(j - cover.span.start) as usize] {
            Some(child) => {
                if visited.insert(child) {
                    out.extend(cover_effective_aliases(trace, classes, child));
                }
            }
            None => {
                if let Some(node) = trace.nodes.get(j as usize) {
                    pairs.clear();
                    node.op.aliases(&mut pairs);
                    out.extend(pairs.iter().copied());
                }
            }
        }
    }
    out
}

/// Returns `true` if any [`Cover`] realization requires `param` to stay
/// device-resident ([`LayoutReq::DeviceResident`]), preventing host streaming
/// of tables like `Gather::Embed`.
#[must_use]
pub fn requires_device_resident(trace: &Trace, param: u32) -> bool {
    for cover in &trace.covers {
        for cand in &cover.candidates {
            for &(idx, req) in &cand.layout_reqs {
                if req != LayoutReq::DeviceResident {
                    continue;
                }
                if let Some(&v) = cover.ins.get(usize::from(idx))
                    && trace
                        .values
                        .get(v.0 as usize)
                        .is_some_and(|decl| decl.def == Def::Weight(param))
                {
                    return true;
                }
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::check::classes::resolve_classes;
    use crate::ops::{Elemwise, NormAxis, NormWeight};
    use crate::trace::{Node, Output, Platform};
    use crate::value::{Dim, Dtype, RuntimeInput, Ty, ValueDecl};

    fn dummy_trace_with_residual_and_norm() -> Trace {
        let ty = Ty::Tensor {
            shape: vec![Dim::Tokens, Dim::Const(64)],
            dtype: Dtype::Bf16,
        };
        Trace {
            name: "cover_test".into(),
            platform: Platform::Cuda,
            params: vec![],
            caches: vec![],
            values: vec![
                ValueDecl {
                    def: Def::Input(RuntimeInput::Tokens),
                    ty: ty.clone(),
                },
                ValueDecl {
                    def: Def::Input(RuntimeInput::Tokens),
                    ty: ty.clone(),
                },
                ValueDecl {
                    def: Def::Op(0),
                    ty: ty.clone(),
                },
                ValueDecl {
                    def: Def::Op(1),
                    ty: ty.clone(),
                },
            ],
            nodes: vec![
                // Node 0: Act aliases (v2, v1)
                Node {
                    op: Elemwise::Act {
                        s: None,
                        x: ValueId(1),
                        act: crate::ActFn::Silu,
                        scale: None,
                        x_out: ValueId(2),
                    }
                    .into(),
                    guard: Guard::Always,
                    layer: Some(0),
                },
                // Node 1: Rmsnorm consumes v2 -> v3
                Node {
                    op: Elemwise::Rmsnorm {
                        x: ValueId(2),
                        weight: NormWeight::None,
                        axis: NormAxis::Row,
                        eps: 1e-6,
                        y: ValueId(3),
                    }
                    .into(),
                    guard: Guard::Always,
                    layer: Some(0),
                },
            ],
            outputs: vec![Output {
                name: "out".into(),
                value: ValueId(3),
                layer: None,
                grid: None,
                planes: vec![],
            }],
            drafter: None,
            facts: Default::default(),
            inputs: vec![],
            covers: vec![],
        }
    }

    #[test]
    fn laminar_verification_accepts_nested_and_rejects_partial_overlap() {
        let nested = vec![
            Cover {
                span: 0..4,
                children: vec![CoverId(1)],
                ins: vec![],
                outs: vec![],
                candidates: vec![],
            },
            Cover {
                span: 0..2,
                children: vec![],
                ins: vec![],
                outs: vec![],
                candidates: vec![],
            },
        ];
        assert_eq!(verify_laminar(&nested, 4), Ok(()));
        assert_eq!(top_level_covers(&nested), vec![CoverId(0)]);

        let overlapping = vec![
            Cover {
                span: 0..3,
                children: vec![],
                ins: vec![],
                outs: vec![],
                candidates: vec![],
            },
            Cover {
                span: 2..4,
                children: vec![],
                ins: vec![],
                outs: vec![],
                candidates: vec![],
            },
        ];
        assert_eq!(
            verify_laminar(&overlapping, 4),
            Err(CoverError::NonLaminarOverlap {
                a: CoverId(0),
                b: CoverId(1)
            })
        );
    }

    #[test]
    fn alias_intersection_forbids_aliasing_when_realization_forbids_it() {
        let mut trace = dummy_trace_with_residual_and_norm();
        let classes = resolve_classes(&trace).expect("classes");
        // Without a cover, ResidualAdd aliases (v2, v1).
        assert_eq!(
            effective_aliases(&trace, &classes),
            vec![(ValueId(2), ValueId(1))]
        );

        // With an unconditional SynthRegion cover whose realization has
        // aliases: [] (forbids in-place aliasing), effective aliases must be empty!
        trace.covers.push(Cover {
            span: 0..2,
            children: vec![],
            ins: vec![ValueId(0), ValueId(1)],
            outs: vec![ValueId(3)],
            candidates: vec![Realization {
                guard: RealizeGuard::Unconditional,
                mode: ExecCapability::CaptureSafe,
                binding: Binding::SynthRegion(0x1234),
                aliases: vec![],
                layout_reqs: vec![],
                synth: None,
                cost_us: 1.0,
            }],
        });
        assert!(effective_aliases(&trace, &classes).is_empty());

        // Internal value v2 (defined at node 0, only read by node 1, not in
        // cover.outs) is elided under the unconditional cover -> 0 Arena bytes!
        let elided = elided_values(&trace, &classes);
        assert!(elided[2], "internal intermediate v2 should be elided");
        assert!(!elided[3], "escaping output v3 must not be elided");
    }

    #[test]
    fn static_fact_class_total_cover_elides_intermediates_while_dynamic_does_not() {
        let mut trace = dummy_trace_with_residual_and_norm();
        let classes = resolve_classes(&trace).expect("classes");

        // Dynamic guard alone is NOT class-total -> v2 must stay allocated in Arena.
        trace.covers = vec![Cover {
            span: 0..2,
            children: vec![],
            ins: vec![ValueId(0), ValueId(1)],
            outs: vec![ValueId(3)],
            candidates: vec![Realization {
                guard: RealizeGuard::Dynamic { batch_dep: true },
                mode: ExecCapability::CaptureSafe,
                binding: Binding::Pack(BindingId(0)),
                aliases: vec![(ValueId(2), ValueId(1))],
                layout_reqs: vec![],
                synth: None,
                cost_us: 1.0,
            }],
        }];
        assert!(!elided_values(&trace, &classes)[2]);

        // Two complementary StaticFact guards (fact(0) and !fact(0)) cover all classes -> elides v2!
        trace.covers[0].candidates = vec![
            Realization {
                guard: RealizeGuard::StaticFact(Guard::Fact(0)),
                mode: ExecCapability::CaptureSafe,
                binding: Binding::Pack(BindingId(1)),
                aliases: vec![],
                layout_reqs: vec![],
                synth: None,
                cost_us: 1.0,
            },
            Realization {
                guard: RealizeGuard::StaticFact(!Guard::Fact(0)),
                mode: ExecCapability::CaptureSafe,
                binding: Binding::Pack(BindingId(2)),
                aliases: vec![],
                layout_reqs: vec![],
                synth: None,
                cost_us: 1.2,
            },
        ];
        assert!(elided_values(&trace, &classes)[2]);
    }

    #[test]
    fn unlinked_nested_covers_are_rejected_by_verify_laminar() {
        let covers = vec![
            Cover {
                span: 0..4,
                children: vec![], // Missing CoverId(1) link!
                ins: vec![],
                outs: vec![],
                candidates: vec![],
            },
            Cover {
                span: 1..3,
                children: vec![],
                ins: vec![],
                outs: vec![],
                candidates: vec![],
            },
        ];
        assert!(
            verify_laminar(&covers, 4).is_err(),
            "verify_laminar must reject nested covers that are not linked in parent.children"
        );

        // Identical spans are also overlapping roots and must be rejected.
        let dup_covers = vec![
            Cover {
                span: 0..2,
                children: vec![],
                ins: vec![],
                outs: vec![],
                candidates: vec![],
            },
            Cover {
                span: 0..2,
                children: vec![],
                ins: vec![],
                outs: vec![],
                candidates: vec![],
            },
        ];
        assert!(
            verify_laminar(&dup_covers, 4).is_err(),
            "verify_laminar must reject duplicate overlapping cover spans"
        );
    }
}
