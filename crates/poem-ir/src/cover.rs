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
    /// Dynamically synthesized `poem-loop` `Region` keyed by `Region::key()`.
    SynthRegion(u64),
    /// Dynamically synthesized `poem-loop` `Anchored` contraction+epilogue keyed by `Anchored::key()`.
    SynthAnchored(u64),
    /// Dynamically synthesized `poem-loop` `Anchored` epilogue over a landed product.
    SynthEpilogue(u64),
}

/// Optional per-site metadata for synthesized `poem-loop` realizations.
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
    /// Applies for a contiguous range of bucket rows `min_rows..=max_rows`
    /// (`max_rows == None` denotes the `otherwise` upper arm).
    BucketRange {
        min_rows: u32,
        max_rows: Option<u32>,
    },
    /// Runtime dispatch guard (e.g., batch-size or token-count heuristic).
    Dynamic { batch_dep: bool },
}

impl RealizeGuard {
    /// Returns `true` if this guard can be active for any fire with at most
    /// `max_rows` rows (used by Dual-Arena carving to skip prefill-only scratch
    /// inside decode-only `arena_forked`).
    #[must_use]
    pub const fn active_within_rows(&self, max_rows: u32) -> bool {
        match *self {
            Self::BucketRange { min_rows, .. } => max_rows >= min_rows,
            Self::Unconditional | Self::StaticFact(_) | Self::Dynamic { .. } => true,
        }
    }

    /// Returns `true` if this guard matches a specific bucket ceiling `rows`.
    #[must_use]
    pub const fn matches_rows(&self, rows: u32) -> bool {
        match *self {
            Self::BucketRange { min_rows, max_rows } => {
                rows >= min_rows
                    && match max_rows {
                        Some(hi) => rows <= hi,
                        None => true,
                    }
            }
            Self::Unconditional | Self::StaticFact(_) | Self::Dynamic { .. } => true,
        }
    }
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

/// Typed scalar or symbolic attribute bound at match time on a [`BoundCall`].
///
/// Uses fixed positional slots per symbol (`BoundAttr::None` when an optional
/// attribute is absent in the matched `alt`) so backends and drop-in kernels
/// never re-parse `&trace.nodes[cover.span]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum BoundAttr {
    None,
    Bool(bool),
    U32(u32),
    I32(i32),
    F32(f32),
    Str(String),
}

impl BoundAttr {
    #[must_use]
    pub fn as_bool(&self) -> bool {
        match self {
            Self::Bool(v) => *v,
            other => panic!("BoundAttr::as_bool called on {other:?}"),
        }
    }

    #[must_use]
    pub fn as_u32(&self) -> u32 {
        match self {
            Self::U32(v) => *v,
            other => panic!("BoundAttr::as_u32 called on {other:?}"),
        }
    }

    #[must_use]
    pub fn as_opt_u32(&self) -> Option<u32> {
        match self {
            Self::None => None,
            Self::U32(v) => Some(*v),
            other => panic!("BoundAttr::as_opt_u32 called on {other:?}"),
        }
    }

    #[must_use]
    pub fn as_i32(&self) -> i32 {
        match self {
            Self::I32(v) => *v,
            other => panic!("BoundAttr::as_i32 called on {other:?}"),
        }
    }

    #[must_use]
    pub fn as_f32(&self) -> f32 {
        match self {
            Self::F32(v) => *v,
            other => panic!("BoundAttr::as_f32 called on {other:?}"),
        }
    }

    #[must_use]
    pub fn as_opt_f32(&self) -> Option<f32> {
        match self {
            Self::None => None,
            Self::F32(v) => Some(*v),
            other => panic!("BoundAttr::as_opt_f32 called on {other:?}"),
        }
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        match self {
            Self::Str(s) => s.as_str(),
            other => panic!("BoundAttr::as_str called on {other:?}"),
        }
    }

    #[must_use]
    pub fn as_opt_str(&self) -> Option<&str> {
        match self {
            Self::None => None,
            Self::Str(s) => Some(s.as_str()),
            other => panic!("BoundAttr::as_opt_str called on {other:?}"),
        }
    }

    fn hash_fnv(&self, h: &mut u64) {
        fn mix(h: &mut u64, bytes: &[u8]) {
            for &b in bytes {
                *h ^= u64::from(b);
                *h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        match self {
            Self::None => mix(h, &[0]),
            Self::Bool(b) => {
                mix(h, &[1, u8::from(*b)]);
            }
            Self::U32(v) => {
                mix(h, &[2]);
                mix(h, &v.to_le_bytes());
            }
            Self::I32(v) => {
                mix(h, &[3]);
                mix(h, &v.to_le_bytes());
            }
            Self::F32(v) => {
                mix(h, &[4]);
                mix(h, &v.to_bits().to_le_bytes());
            }
            Self::Str(s) => {
                mix(h, &[5]);
                mix(h, &(s.len() as u32).to_le_bytes());
                mix(h, s.as_bytes());
            }
        }
    }
}

/// Canonical call signature bound at match time on a [`Realization`].
///
/// Slot indices (`ins[i]`, `outs[j]`, `attrs[k]`) are fixed per `symbol` across
/// all pattern alternatives (`alt`) and weight formats (`Def::Bank` unifies
/// multi-plane quantized weights onto one `ValueId`):
/// - `ins[i] == None`: optional input absent in the matched `alt`.
/// - `outs[j] == None`: optional output absent in `alt`, OR proven dead
///   (`Placement::Elided`) by `arena.rs`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoundCall {
    pub symbol: String,
    pub alt: u8,
    pub ins: Box<[Option<ValueId>]>,
    pub outs: Box<[Option<ValueId>]>,
    pub attrs: Box<[BoundAttr]>,
}

impl BoundCall {
    #[must_use]
    pub fn req_in(&self, slot: usize) -> ValueId {
        self.ins
            .get(slot)
            .copied()
            .flatten()
            .unwrap_or_else(|| panic!("`{}` missing required input slot {slot}", self.symbol))
    }

    #[must_use]
    pub fn opt_in(&self, slot: usize) -> Option<ValueId> {
        self.ins.get(slot).copied().flatten()
    }

    #[must_use]
    pub fn req_out(&self, slot: usize) -> ValueId {
        self.outs
            .get(slot)
            .copied()
            .flatten()
            .unwrap_or_else(|| panic!("`{}` missing required output slot {slot}", self.symbol))
    }

    #[must_use]
    pub fn opt_out(&self, slot: usize) -> Option<ValueId> {
        self.outs.get(slot).copied().flatten()
    }

    #[must_use]
    pub fn attr(&self, slot: usize) -> &BoundAttr {
        self.attrs
            .get(slot)
            .unwrap_or_else(|| panic!("`{}` missing attr slot {slot}", self.symbol))
    }

    /// Reads 4 contiguous `Yarn` attribute slots `(factor, beta_fast, beta_slow, original_max_position)`.
    #[must_use]
    pub fn yarn_at(&self, base: usize) -> Option<crate::Yarn> {
        let factor = self.attr(base).as_opt_f32()?;
        Some(crate::Yarn {
            factor,
            beta_fast: self.attr(base + 1).as_f32(),
            beta_slow: self.attr(base + 2).as_f32(),
            original_max_position: self.attr(base + 3).as_u32(),
        })
    }

    /// Nulls out any output slot whose SSA value was proven dead (`Placement::Elided`).
    pub fn elide_outputs(&mut self, elided: &[bool]) {
        for slot in &mut self.outs {
            if let Some(v) = *slot
                && elided.get(v.0 as usize).copied().unwrap_or(false)
            {
                *slot = None;
            }
        }
    }

    /// Deterministic 64-bit FNV-1a digest of `(symbol, alt, ins, outs, attrs)`.
    #[must_use]
    pub fn digest(&self) -> u64 {
        fn mix(h: &mut u64, bytes: &[u8]) {
            for &b in bytes {
                *h ^= u64::from(b);
                *h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        mix(&mut h, &(self.symbol.len() as u32).to_le_bytes());
        mix(&mut h, self.symbol.as_bytes());
        mix(&mut h, &[self.alt]);
        mix(&mut h, &(self.ins.len() as u32).to_le_bytes());
        for slot in &self.ins {
            match slot {
                Some(v) => {
                    mix(&mut h, &[1]);
                    mix(&mut h, &v.0.to_le_bytes());
                }
                None => mix(&mut h, &[0]),
            }
        }
        mix(&mut h, &(self.outs.len() as u32).to_le_bytes());
        for slot in &self.outs {
            match slot {
                Some(v) => {
                    mix(&mut h, &[1]);
                    mix(&mut h, &v.0.to_le_bytes());
                }
                None => mix(&mut h, &[0]),
            }
        }
        mix(&mut h, &(self.attrs.len() as u32).to_le_bytes());
        for attr in &self.attrs {
            attr.hash_fnv(&mut h);
        }
        h
    }
}

/// One candidate realization of a [`Cover`]'s exact contiguous `span`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Realization {
    pub guard: RealizeGuard,
    pub mode: ExecCapability,
    pub binding: Binding,
    /// Whether this realization may decline at runtime and fall back to children.
    #[serde(default)]
    pub may_decline: bool,
    /// Static scratch / step-plan buffer requirements carved into the Arena at `load()`.
    #[serde(default, skip_serializing_if = "crate::kernel::ScratchSpec::is_empty")]
    pub scratch: crate::kernel::ScratchSpec,
    /// Output -> input in-place alias pairs permitted by this realization
    /// (empty means this realization forbids in-place aliasing).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aliases: Vec<(ValueId, ValueId)>,
    /// `(input_index_in_cover_ins, LayoutReq)` requirements on boundary inputs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub layout_reqs: Vec<(u8, LayoutReq)>,
    /// Optional per-site metadata for synthesized `poem-loop` realizations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub synth: Option<SynthSite>,
    /// Canonical match-time call binding (`symbol`, `alt`, `ins`, `outs`, `attrs`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub call: Option<BoundCall>,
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
    // A sweep decides a laminar, fully linked tree in O(n log n); only a
    // tree it refuses is walked pair by pair, to name the first fault as
    // ever.
    if linked_laminar(covers, &parent_of) {
        return Ok(());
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

/// Whether `covers` (spans in bounds, each child strictly inside its one
/// parent) is laminar with each cover's parent its innermost enclosing
/// cover: no two spans equal, none partly overlapping, and every nesting
/// linked. Swept in start order (an enclosing span first), the open covers
/// are a nested chain; the innermost one a span does not outlive must hold
/// it, and is the parent it must name.
fn linked_laminar(covers: &[Cover], parent_of: &[Option<usize>]) -> bool {
    let mut order: Vec<usize> = (0..covers.len()).collect();
    order.sort_unstable_by(|&a, &b| {
        let (a, b) = (&covers[a].span, &covers[b].span);
        a.start.cmp(&b.start).then(b.end.cmp(&a.end))
    });
    let mut open: Vec<usize> = Vec::new();
    for (k, &i) in order.iter().enumerate() {
        let span = &covers[i].span;
        if k > 0 && covers[order[k - 1]].span == *span {
            return false;
        }
        while open
            .last()
            .is_some_and(|&o| covers[o].span.end <= span.start)
        {
            open.pop();
        }
        let enclosing = open.last().copied();
        if enclosing.is_some_and(|o| covers[o].span.end < span.end) {
            return false;
        }
        if parent_of[i] != enclosing {
            return false;
        }
        open.push(i);
    }
    true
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
/// class and bucket size in which any node of `cover.span` can execute without
/// declining:
/// - a non-declining [`RealizeGuard::Unconditional`] candidate, OR
/// - an exhaustive set of non-declining [`RealizeGuard::BucketRange`] arms
///   covering `1..=∞` with no gaps (ending in `max_rows: None`), OR
/// - non-declining [`RealizeGuard::StaticFact`] candidates whose union covers
///   the cover's full `ClassSet`.
#[must_use]
pub fn is_class_total(cover: &Cover, classes: &ClassTable) -> bool {
    if cover
        .candidates
        .iter()
        .any(|c| !c.may_decline && matches!(c.guard, RealizeGuard::Unconditional))
    {
        return true;
    }

    // Exhaustive non-declining BucketRange table (`by_bucket_rows` with `otherwise`).
    let mut ranges: Vec<(u32, Option<u32>)> = cover
        .candidates
        .iter()
        .filter(|c| !c.may_decline)
        .filter_map(|c| match c.guard {
            RealizeGuard::BucketRange { min_rows, max_rows } => Some((min_rows, max_rows)),
            _ => None,
        })
        .collect();
    if !ranges.is_empty() {
        ranges.sort_by_key(|&(lo, _)| lo);
        let mut covered_until: u32 = 0;
        for (lo, hi) in ranges {
            if lo > covered_until.saturating_add(1) {
                break;
            }
            match hi {
                None => return true,
                Some(end) => covered_until = covered_until.max(end),
            }
        }
    }

    let static_guards: Vec<&Guard> = cover
        .candidates
        .iter()
        .filter(|c| !c.may_decline)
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

/// Implicit runtime input read by `op` beyond its explicit IR operands.
///
/// `Ssm::GatedDelta` reads the pre-`gdn_gates` projection `ba` for recurrent-state
/// rollback carry buffers (`rs.rs` / `gated_delta_carried`), so `ba` must remain
/// materialized in the Arena and never be elided inside a `SynthAnchored` /
/// `SynthRegion` cover spanning `matmul -> gdn_gates`.
#[must_use]
pub fn implicit_runtime_input(trace: &Trace, op: &crate::Operation) -> Option<ValueId> {
    if let crate::Operation::Ssm(crate::ops::Ssm::GatedDelta { gates, .. }) = op {
        crate::gdn_gates_of(trace, *gates).map(|(_, m)| m.ba)
    } else {
        None
    }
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

    // Collect all reader nodes for every ValueId.
    let mut readers: Vec<Vec<u32>> = vec![Vec::new(); trace.values.len()];
    let mut ins = Vec::new();
    for (j, node) in trace.nodes.iter().enumerate() {
        ins.clear();
        node.op.inputs(&mut ins);
        if let Some(extra) = implicit_runtime_input(trace, &node.op) {
            ins.push(extra);
        }
        for &v in &ins {
            if let Some(list) = readers.get_mut(v.0 as usize) {
                list.push(j as u32);
            }
        }
    }

    // Collect every value that escapes via trace outputs or live `Def::Merge`
    // arms (a merge is live only where a node, output, or live merge reads it).
    let mut escaped = vec![false; trace.values.len()];
    for out in &trace.outputs {
        for v in out.values() {
            if let Some(slot) = escaped.get_mut(v.0 as usize) {
                *slot = true;
            }
        }
    }
    let mut live: Vec<bool> = (0..trace.values.len())
        .map(|v| !readers[v].is_empty() || escaped[v])
        .collect();
    loop {
        let mut grew = false;
        for (v, decl) in trace.values.iter().enumerate() {
            if let Def::Merge(arms) = &decl.def
                && live[v]
            {
                for &(arm, _) in arms {
                    let a = arm.0 as usize;
                    if a < escaped.len() {
                        if !escaped[a] {
                            escaped[a] = true;
                            grew = true;
                        }
                        if !live[a] {
                            live[a] = true;
                            grew = true;
                        }
                    }
                }
            }
        }
        if !grew {
            break;
        }
    }

    for cover in &trace.covers {
        if !is_class_total(cover, classes) {
            continue;
        }
        // Any value explicitly bound as an output in a realization's `BoundCall`
        // may be written unconditionally by the fused kernel (e.g. `fused.hc_gates`
        // or in-place `fused.residual_add_rmsnorm` writing `y_out`), so it must
        // keep an Arena slot (in-place aliased outputs still share their input's
        // slot at 0 extra bytes rather than being left `Placement::Elided`).
        let mut call_outs: Vec<ValueId> = Vec::new();
        for cand in &cover.candidates {
            if let Some(call) = &cand.call {
                for v in call.outs.iter().flatten() {
                    if !call_outs.contains(v) {
                        call_outs.push(*v);
                    }
                }
            }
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
                if idx >= trace.values.len()
                    || escaped[idx]
                    || cover.outs.contains(&v)
                    || call_outs.contains(&v)
                {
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

/// Resolves elided SSA values (`elided_values(trace, classes)`) into `None` on
/// every `Realization::call` output slot so backends check `call.opt_out(slot)`
/// once without separate written/unwritten dispatch paths.
pub fn resolve_elided_outputs(trace: &mut Trace, classes: &ClassTable) {
    let elided = elided_values(trace, classes);
    for cover in &mut trace.covers {
        for cand in &mut cover.candidates {
            if let Some(call) = &mut cand.call {
                call.elide_outputs(&elided);
            }
        }
    }
}

/// Deterministic digest of all `(cover.span, cand.call)` bindings on `trace`.
#[must_use]
pub fn covers_digest(trace: &Trace) -> u64 {
    fn mix(h: &mut u64, bytes: &[u8]) {
        for &b in bytes {
            *h ^= u64::from(b);
            *h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    mix(&mut h, &(trace.covers.len() as u32).to_le_bytes());
    for cover in &trace.covers {
        mix(&mut h, &cover.span.start.to_le_bytes());
        mix(&mut h, &cover.span.end.to_le_bytes());
        mix(&mut h, &(cover.candidates.len() as u32).to_le_bytes());
        for cand in &cover.candidates {
            if let Some(call) = &cand.call {
                mix(&mut h, &[1]);
                mix(&mut h, &call.digest().to_le_bytes());
            } else {
                mix(&mut h, &[0]);
            }
        }
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::check::classes::resolve_classes;
    use crate::ops::Elemwise;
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
                // Node 0: Rope aliases (v2, v1)
                Node {
                    op: Elemwise::Rope {
                        q: ValueId(1),
                        k: None,
                        positions: ValueId(0),
                        head_dim: 64,
                        theta: 10000.0,
                        turn: crate::Turn::Full { interleaved: false },
                        freqs: None,
                        q_out: ValueId(2),
                        k_out: None,
                    }
                    .into(),
                    guard: Guard::Always,
                },
                // Node 1: Cast consumes v2 -> v3
                Node {
                    op: Elemwise::Cast {
                        x: ValueId(2),
                        y: ValueId(3),
                    }
                    .into(),
                    guard: Guard::Always,
                },
            ],
            outputs: vec![Output {
                name: "out".into(),
                value: ValueId(3),
                grid: None,
                planes: vec![],
            }],
            drafter: None,
            facts: Default::default(),
            inputs: vec![],
            covers: vec![],
            cover_hints: Vec::new(),
            banks: Vec::new(),
            drafting: Default::default(),
            ragged_axes: Vec::new(),
        }
    }

    /// The pairwise reading of a laminar tree, as `verify_laminar` had it.
    fn pairwise_ok(covers: &[Cover], n: u32) -> bool {
        if covers
            .iter()
            .any(|c| c.span.start >= c.span.end || c.span.end > n)
        {
            return false;
        }
        let mut parent_of = vec![None; covers.len()];
        for (i, p) in covers.iter().enumerate() {
            for &c in &p.children {
                let Some(child) = covers.get(c.0 as usize) else {
                    return false;
                };
                if parent_of[c.0 as usize].is_some()
                    || !(child.span.start >= p.span.start
                        && child.span.end <= p.span.end
                        && child.span != p.span)
                {
                    return false;
                }
                parent_of[c.0 as usize] = Some(i);
            }
        }
        let below = |inner: usize, outer: usize| {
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
                let (a, b) = (&covers[i].span, &covers[j].span);
                let disjoint = a.end <= b.start || b.end <= a.start;
                let a_in_b = a.start >= b.start && a.end <= b.end;
                let b_in_a = b.start >= a.start && b.end <= a.end;
                if a == b
                    || (!disjoint && !a_in_b && !b_in_a)
                    || (a_in_b && !below(i, j))
                    || (b_in_a && !below(j, i))
                {
                    return false;
                }
            }
        }
        true
    }

    #[test]
    fn the_sweep_reads_a_laminar_tree_as_the_pairs_do() {
        // Every family of up to four spans over six nodes, each cover naming
        // its innermost enclosing cover, none, or the wrong one as parent.
        let spans: Vec<Range<u32>> = (0..6u32)
            .flat_map(|s| (s + 1..=6).map(move |e| s..e))
            .collect();
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = |m: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % m as u64) as usize
        };
        let (mut ok, mut refused) = (0, 0);
        for _ in 0..20_000 {
            let count = 1 + next(4);
            let mut covers: Vec<Cover> = (0..count)
                .map(|_| Cover {
                    span: spans[next(spans.len())].clone(),
                    children: vec![],
                    ins: vec![],
                    outs: vec![],
                    candidates: vec![],
                })
                .collect();
            for i in 0..count {
                let inner = (0..count)
                    .filter(|&j| {
                        let (a, b) = (&covers[i].span, &covers[j].span);
                        j != i && b.start <= a.start && a.end <= b.end && a != b
                    })
                    .min_by_key(|&j| covers[j].span.end - covers[j].span.start);
                let parent = match next(5) {
                    0 => None,
                    1 => Some(next(count)),
                    _ => inner,
                };
                if let Some(p) = parent.filter(|&p| p != i) {
                    covers[p].children.push(CoverId(i as u32));
                }
            }
            let expected = pairwise_ok(&covers, 6);
            assert_eq!(verify_laminar(&covers, 6).is_ok(), expected, "{covers:?}");
            // (and the sweep alone, past the checks before it, says so too)
            let mut parent_of = vec![None; count];
            let mut linked = true;
            for (p, cover) in covers.iter().enumerate() {
                for c in &cover.children {
                    let c = c.0 as usize;
                    let (a, b) = (&covers[c].span, &cover.span);
                    linked &=
                        parent_of[c].is_none() && b.start <= a.start && a.end <= b.end && a != b;
                    parent_of[c] = Some(p);
                }
            }
            if linked {
                assert_eq!(linked_laminar(&covers, &parent_of), expected, "{covers:?}");
            }
            if expected {
                ok += 1;
            } else {
                refused += 1;
            }
        }
        assert!(
            ok > 1_000 && refused > 1_000,
            "{ok} laminar, {refused} refused"
        );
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
                may_decline: false,
                scratch: Default::default(),
                aliases: vec![],
                layout_reqs: vec![],
                synth: None,
                call: None,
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
                may_decline: true,
                scratch: Default::default(),
                aliases: vec![(ValueId(2), ValueId(1))],
                layout_reqs: vec![],
                synth: None,
                call: None,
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
                may_decline: false,
                scratch: Default::default(),
                aliases: vec![],
                layout_reqs: vec![],
                synth: None,
                call: None,
                cost_us: 1.0,
            },
            Realization {
                guard: RealizeGuard::StaticFact(!Guard::Fact(0)),
                mode: ExecCapability::CaptureSafe,
                binding: Binding::Pack(BindingId(2)),
                may_decline: false,
                scratch: Default::default(),
                aliases: vec![],
                layout_reqs: vec![],
                synth: None,
                call: None,
                cost_us: 1.2,
            },
        ];
        assert!(elided_values(&trace, &classes)[2]);
    }

    #[test]
    fn exhaustive_bucket_range_cover_elides_intermediates_unless_may_decline() {
        let mut trace = dummy_trace_with_residual_and_norm();
        let classes = resolve_classes(&trace).expect("classes");

        // Exhaustive `1..=64` + `65..` with `may_decline = false` elides internal v2.
        trace.covers = vec![Cover {
            span: 0..2,
            children: vec![],
            ins: vec![ValueId(0), ValueId(1)],
            outs: vec![ValueId(3)],
            candidates: vec![
                Realization {
                    guard: RealizeGuard::BucketRange {
                        min_rows: 1,
                        max_rows: Some(64),
                    },
                    mode: ExecCapability::CaptureSafe,
                    binding: Binding::Pack(BindingId(10)),
                    may_decline: false,
                    scratch: Default::default(),
                    aliases: vec![],
                    layout_reqs: vec![],
                    synth: None,
                    call: None,
                    cost_us: 2.0,
                },
                Realization {
                    guard: RealizeGuard::BucketRange {
                        min_rows: 65,
                        max_rows: None,
                    },
                    mode: ExecCapability::CaptureSafe,
                    binding: Binding::Pack(BindingId(11)),
                    may_decline: false,
                    scratch: Default::default(),
                    aliases: vec![],
                    layout_reqs: vec![],
                    synth: None,
                    call: None,
                    cost_us: 5.0,
                },
            ],
        }];
        assert!(elided_values(&trace, &classes)[2]);

        // If either arm may decline, v2 must remain allocated in Arena.
        trace.covers[0].candidates[1].may_decline = true;
        assert!(!elided_values(&trace, &classes)[2]);

        // If there is a gap (`1..=32`, `65..`), not bucket-total -> not elided.
        trace.covers[0].candidates[1].may_decline = false;
        trace.covers[0].candidates[0].guard = RealizeGuard::BucketRange {
            min_rows: 1,
            max_rows: Some(32),
        };
        assert!(!elided_values(&trace, &classes)[2]);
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

    #[test]
    fn dead_non_aliased_bound_call_outputs_are_not_elided() {
        let mut trace = dummy_trace_with_residual_and_norm();
        let classes = resolve_classes(&trace).expect("classes");
        // v2 is defined at node 0 and only read inside span 0..2 (not in cover.outs).
        // When a BoundCall lists v2 as a non-aliased output, the fused kernel writes
        // it unconditionally so it must keep an Arena slot (not be elided).
        trace.covers = vec![Cover {
            span: 0..2,
            children: vec![],
            ins: vec![ValueId(0), ValueId(1)],
            outs: vec![ValueId(3)],
            candidates: vec![Realization {
                guard: RealizeGuard::Unconditional,
                mode: ExecCapability::CaptureSafe,
                binding: Binding::Pack(BindingId(0)),
                may_decline: false,
                scratch: Default::default(),
                aliases: vec![],
                layout_reqs: vec![],
                synth: None,
                call: Some(BoundCall {
                    symbol: "fused.hc_gates".into(),
                    alt: 0,
                    ins: vec![Some(ValueId(0)), Some(ValueId(1))].into(),
                    outs: vec![Some(ValueId(2)), Some(ValueId(3))].into(),
                    attrs: vec![].into(),
                }),
                cost_us: 1.0,
            }],
        }];
        assert!(
            !elided_values(&trace, &classes)[2],
            "non-aliased dead BoundCall output must keep an arena slot"
        );

        // Even when v2 is in-place aliased onto v1 (e.g. residual_add_rmsnorm last layer),
        // it must keep an Arena slot (aliased onto v1 at 0 extra bytes) so `run.tensor(v2)`
        // resolves to v1's device pointer instead of panicking on `Placement::Elided`.
        trace.covers[0].candidates[0].aliases = vec![(ValueId(2), ValueId(1))];
        assert!(
            !elided_values(&trace, &classes)[2],
            "aliased BoundCall output must keep an arena slot so in-place alias resolves"
        );
    }
}
