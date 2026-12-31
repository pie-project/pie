use poem_ir::{
    ClassSet, ClassTable, Conv, CoverId, Def, Dim, Dtype, InputAxis, Operands, Operation, RowAxis,
    RuntimeInput, StructKind, Trace, Ty, ValueId,
};

use std::sync::{Arc, Mutex, OnceLock};

use crate::budget::Budgets;
use crate::compiled::Region;
use crate::error::{Error, Share, Unrectangled};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RowExpr {
    Const(u64),
    Tokens,
    TokensTimes(u32),
    Lanes,
    LanesPlus(u32),
    Readouts,
    Patches,
    Images,
    ImagesPlus(u32),
    /// The fire's widest voxel rows, scaled by `num/den`.
    Voxels(u32, u32),
    Clips,
    ClipsPlus(u32),
}

impl RowExpr {
    #[must_use]
    pub fn of(dim: Dim) -> RowExpr {
        match dim {
            Dim::Const(n) => RowExpr::Const(n),
            Dim::Tokens => RowExpr::Tokens,
            Dim::TokensTimes(k) => RowExpr::TokensTimes(k),
            Dim::Lanes => RowExpr::Lanes,
            Dim::LanesPlus(k) => RowExpr::LanesPlus(k),
            Dim::Readouts => RowExpr::Readouts,
            Dim::Patches => RowExpr::Patches,
            Dim::Images => RowExpr::Images,
            Dim::ImagesPlus(k) => RowExpr::ImagesPlus(k),
            Dim::Voxels => RowExpr::Voxels(1, 1),
            Dim::VoxelsScaled(n, d) => RowExpr::Voxels(n, d),
            Dim::Ragged { axis, num, den } => match axis.0 {
                1 => RowExpr::Patches,
                2 => RowExpr::Voxels(num, den),
                _ => RowExpr::Tokens,
            },
            Dim::Clips => RowExpr::Clips,
            Dim::ClipsPlus(k) => RowExpr::ClipsPlus(k),
            // Some of the fire's lanes: at most its lanes.
            Dim::Capturing => RowExpr::Lanes,
            // A width, never a row count; a row of it is refused where a
            // shape is read as rows.
            Dim::ContextTimes(_) | Dim::ContextPages => RowExpr::Const(1),
        }
    }

    #[must_use]
    pub fn axis(self) -> Option<RowAxis> {
        match self {
            RowExpr::Const(_) => None,
            RowExpr::Tokens
            | RowExpr::TokensTimes(_)
            | RowExpr::Lanes
            | RowExpr::LanesPlus(_)
            | RowExpr::Readouts => Some(RowAxis::Tokens),
            RowExpr::Patches | RowExpr::Images | RowExpr::ImagesPlus(_) => Some(RowAxis::Patches),
            RowExpr::Voxels(..) | RowExpr::Clips | RowExpr::ClipsPlus(_) => Some(RowAxis::Voxels),
        }
    }

    #[must_use]
    pub fn max(self, budgets: &Budgets) -> u64 {
        self.at(FireRows::ceilings(budgets))
    }

    #[must_use]
    pub fn cut_per_class(self) -> bool {
        match self {
            RowExpr::Tokens
            | RowExpr::TokensTimes(_)
            | RowExpr::Patches
            | RowExpr::Images
            | RowExpr::Voxels(..)
            | RowExpr::Clips => true,
            RowExpr::Lanes
            | RowExpr::Const(_)
            | RowExpr::LanesPlus(_)
            | RowExpr::ImagesPlus(_)
            | RowExpr::ClipsPlus(_)
            | RowExpr::Readouts => false,
        }
    }

    #[must_use]
    pub fn at(self, fire: FireRows) -> u64 {
        match self {
            RowExpr::Const(n) => n,
            RowExpr::Tokens => fire.tokens,
            RowExpr::TokensTimes(k) => fire.tokens.saturating_mul(u64::from(k)),
            RowExpr::Lanes => fire.lanes,
            RowExpr::LanesPlus(k) => fire.lanes.saturating_add(u64::from(k)),
            RowExpr::Readouts => fire.readouts,
            RowExpr::Patches => fire.patches,
            RowExpr::Images => fire.images,
            RowExpr::ImagesPlus(k) => fire.images.saturating_add(u64::from(k)),
            RowExpr::Voxels(n, d) => fire
                .voxels
                .saturating_mul(u64::from(n))
                .div_ceil(u64::from(d)),
            RowExpr::Clips => fire.clips,
            RowExpr::ClipsPlus(k) => fire.clips.saturating_add(u64::from(k)),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FireRows {
    pub tokens: u64,
    pub lanes: u64,
    pub patches: u64,
    pub images: u64,
    pub voxels: u64,
    pub clips: u64,
    pub readouts: u64,
}

/// A budget's logit rows a lane where nothing sizes them to a trace.
pub const READOUTS_PER_LANE: u32 = 16;

/// The fewest logit rows a lane reads out under [`readouts_per_lane`]: room
/// beside a batch for a lone request reading a few rows of its own.
pub const READOUTS_FLOOR: u32 = 4;

/// The logit rows a lane may read out in one fire under `trace`: a block
/// drafter's verified block (and its anchor where proposals start at row 0),
/// or the tokens an output of ids drafts past each readout row and the row
/// they follow, never under [`READOUTS_FLOOR`]. On a vocab-wide head each row
/// a lane is the vocab's width again in every readout plane (two 1.9 GiB
/// planes at 16 rows a lane on Qwen3.6-27B's 248k vocab, 256 lanes).
#[must_use]
pub fn readouts_per_lane(trace: &Trace) -> u32 {
    // A block drafter's verify reads its block, and the anchor before it
    // where its proposals start at row 0.
    let block = trace.drafter.as_ref().map_or(0, |drafter| {
        drafter.rows + u32::from(drafter.proposals_from == 0)
    });
    let drafted = trace
        .outputs
        .iter()
        .filter_map(
            |output| match &trace.values.get(output.value.0 as usize)?.ty {
                Ty::Tensor {
                    shape,
                    dtype: Dtype::I32,
                } if shape.first() == Some(&Dim::Readouts) => {
                    shape.iter().skip(1).try_fold(1u32, |width, dim| match dim {
                        Dim::Const(n) => width.checked_mul(u32::try_from(*n).ok()?),
                        _ => None,
                    })
                }
                _ => None,
            },
        )
        .max()
        .map_or(0, |drafts| drafts.saturating_add(1));
    READOUTS_FLOOR.max(block).max(drafted)
}

/// The most rows one lane reads out by itself under `trace`: the most rows
/// its program states a lane binding one of its inputs carries, which a
/// float lane reading out every row it carries reads out. That is a row
/// input's `exactly(n)` or `most(n)` rows, or a voxel input's stated
/// patches and the rows after them. A voxel input's `most(n)` bounds the
/// voxels a lane reads in, not the rows it reads out. An input whose rows
/// reach a kv cache is a kv lane's (a speech prompt's encoder rows in a
/// decoder): such a lane reads out its readout rows, not every row it
/// carries, so its rows are not counted. 0 where no input bounds its rows.
#[must_use]
pub fn lane_readouts(trace: &Trace) -> u32 {
    use poem_ir::{InputAxis, RowCount, RuntimeInput};
    trace
        .values
        .iter()
        .enumerate()
        .filter_map(|(at, decl)| match decl.def {
            Def::Input(RuntimeInput::Guest { id, axis, .. }) => {
                let rows = trace.inputs.get(id as usize)?.rows?;
                (!reaches_kv(trace, at)).then_some((axis, rows))
            }
            _ => None,
        })
        .filter_map(|(axis, rows)| match (axis, rows) {
            (InputAxis::Row, RowCount::Exact(n) | RowCount::Most(n)) => Some(n),
            (
                InputAxis::Voxel,
                RowCount::PatchesPlus {
                    rows,
                    patches: Some(patches),
                },
            ) => Some(patches.saturating_add(rows)),
            _ => None,
        })
        .max()
        .unwrap_or(0)
}

/// Whether the value at `at` flows (through ops and merges) into an op that
/// reads or writes a kv cache: the lanes binding it are a kv class's.
fn reaches_kv(trace: &Trace, at: usize) -> bool {
    let kv = |value: ValueId| {
        matches!(
            trace.values.get(value.0 as usize).map(|decl| &decl.def),
            Some(Def::Cache(row)) if matches!(
                trace.caches.get(*row as usize),
                Some(poem_ir::CacheRow::Kv { .. })
            )
        )
    };
    let mut reached = vec![false; trace.values.len()];
    reached[at] = true;
    let (mut inputs, mut outputs) = (Vec::new(), Vec::new());
    loop {
        let mut grew = false;
        for (v, decl) in trace.values.iter().enumerate() {
            if !reached[v]
                && let Def::Merge(arms) = &decl.def
                && arms.iter().any(|(arm, _)| reached[arm.0 as usize])
            {
                reached[v] = true;
                grew = true;
            }
        }
        for node in &trace.nodes {
            inputs.clear();
            node.op.inputs(&mut inputs);
            if !inputs.iter().any(|v| reached[v.0 as usize]) {
                continue;
            }
            outputs.clear();
            node.op.outputs(&mut outputs);
            if inputs.iter().chain(&outputs).any(|&v| kv(v)) {
                return true;
            }
            for v in &outputs {
                grew |= !std::mem::replace(&mut reached[v.0 as usize], true);
            }
        }
        if !grew {
            return false;
        }
    }
}

/// A readout plane whose row is at most this wide (a velocity or hidden
/// export) is carved for every token; a wider one (vocab-wide logits) for
/// the budget's `readouts_per_lane` rows a lane.
pub const NARROW_READOUT_ROW_BYTES: u64 = 64 << 10;

/// The rows one fire may read out: the lanes' readouts, and never fewer
/// than the most one lane reads out by itself (`lane_readouts`), at the
/// bucket over them where the budget states buckets. A fire whose every row
/// is read out (a drafter's verify, a float lane) launches at the bucket
/// over its rows, its readouts with it, and never past the fire's tokens.
#[must_use]
pub fn readouts_ceiling(budget: &crate::Budget) -> u64 {
    let readouts = (u64::from(budget.max_lanes) * u64::from(budget.readouts_per_lane.max(1)))
        .max(u64::from(budget.lane_readouts));
    let bucket = budget
        .buckets
        .iter()
        .map(|&bucket| u64::from(bucket))
        .filter(|&bucket| bucket >= readouts)
        .min()
        .unwrap_or(readouts);
    bucket.min(u64::from(budget.max_tokens))
}

/// The rows one fire reads out through the planes `trace` carves at the
/// readouts ceiling under `budget` ([`readouts_ceiling`]). Such a plane is
/// a value whose rows are the fire's readouts and whose row is too wide to
/// be carved for every token ([`readout_rows`]), such as a vocab-wide head
/// over the fire's readout rows. A fire computes that value over every row
/// it reads out, whichever lane's: a float lane reading out its every row
/// included. 0 where the program carves no such plane: every value over the
/// readouts is then carved for the fire's tokens, which bound them.
#[must_use]
pub fn plane_readouts(trace: &Trace, budget: &crate::Budget) -> u64 {
    let carved = trace.values.iter().any(|decl| match &decl.ty {
        Ty::Tensor { shape, dtype } if shape.first() == Some(&Dim::Readouts) => rect(shape)
            .ok()
            .zip(elem_bytes(*dtype))
            .is_some_and(|((_, width), elem)| {
                width.saturating_mul(elem) > NARROW_READOUT_ROW_BYTES
            }),
        _ => false,
    });
    if carved { readouts_ceiling(budget) } else { 0 }
}

#[must_use]
pub fn readout_rows(width: u64, elem: u64, budget: &crate::Budget) -> u64 {
    if width.saturating_mul(elem) <= NARROW_READOUT_ROW_BYTES {
        u64::from(budget.max_tokens)
    } else {
        readouts_ceiling(budget)
    }
}

impl FireRows {
    #[must_use]
    pub fn text_only(tokens: u64, lanes: u64) -> FireRows {
        FireRows {
            tokens,
            lanes,
            patches: 0,
            images: 0,
            voxels: 0,
            clips: 0,
            readouts: lanes,
        }
    }

    #[must_use]
    pub fn ceilings(budgets: &Budgets) -> FireRows {
        FireRows {
            tokens: u64::from(budgets.tokens.max_tokens),
            lanes: u64::from(budgets.tokens.max_lanes),
            patches: u64::from(budgets.max_patches()),
            images: u64::from(budgets.max_images()),
            voxels: u64::from(budgets.max_voxels()),
            clips: u64::from(budgets.max_clips()),
            readouts: readouts_ceiling(&budgets.tokens),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    pub first: u32,
    pub last: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Concurrency {
    region_of: Vec<u32>,
    pairs: Vec<(u32, u32)>,
    /// Disjoint `(nodes.start, nodes.end)` intervals of regions participating
    /// in at least one concurrent pair, sorted ascending by `start`.
    active_bounds: Vec<(u32, u32)>,
    /// Symmetric adjacency bitsets over `active_bounds` (`R` bits per active region).
    adj: Vec<Vec<u64>>,
    /// Inclusive node bounding box `(min_start, max_end - 1)` across all
    /// concurrent peers of each active region.
    peer_bounds: Vec<(u32, u32)>,
    /// Whether the class order parts each region's rows, on its own axis: a
    /// fire may then run it over several stretches, where any other runs once.
    parted: Vec<bool>,
    /// Whether one dispatch may read a value and write another over it
    /// ([`crate::DeviceProfile::overlap`]).
    overlap: bool,
}

impl Concurrency {
    #[must_use]
    pub fn sequential(regions: &[Region], nodes: usize) -> Concurrency {
        Concurrency {
            region_of: map_regions(regions, nodes),
            pairs: Vec::new(),
            active_bounds: Vec::new(),
            adj: Vec::new(),
            peer_bounds: Vec::new(),
            parted: Vec::new(),
            overlap: true,
        }
    }

    #[must_use]
    pub fn with_pairs(
        regions: &[Region],
        nodes: usize,
        pairs: impl IntoIterator<Item = (u32, u32)>,
    ) -> Concurrency {
        let mut pairs: Vec<(u32, u32)> = pairs
            .into_iter()
            .filter(|(a, b)| a != b)
            .map(|(a, b)| if a < b { (a, b) } else { (b, a) })
            .collect();
        pairs.sort_unstable();
        pairs.dedup();

        let bounds = |r: u32| -> (u32, u32) {
            let region = regions
                .get(r as usize)
                .expect("a fork pair names a region of this template");
            (region.nodes.start, region.nodes.end)
        };

        // Collect all non-empty regions appearing in at least one pair, ordered
        // by node start so `reach()` locates touched regions in O(log R).
        let mut active_regions: Vec<(u32, u32, u32)> = Vec::new();
        for &(a, b) in &pairs {
            let (as_, ae) = bounds(a);
            let (bs, be) = bounds(b);
            if as_ < ae && bs < be {
                active_regions.push((as_, ae, a));
                active_regions.push((bs, be, b));
            }
        }
        active_regions.sort_unstable();
        active_regions.dedup_by_key(|entry| entry.2);

        let r_count = active_regions.len();
        let active_bounds: Vec<(u32, u32)> =
            active_regions.iter().map(|&(s, e, _)| (s, e)).collect();
        let mut region_idx: std::collections::HashMap<u32, usize> =
            std::collections::HashMap::with_capacity(r_count);
        for (i, &(_, _, reg)) in active_regions.iter().enumerate() {
            region_idx.insert(reg, i);
        }

        let words = r_count.div_ceil(64);
        let mut adj: Vec<Vec<u64>> = vec![vec![0u64; words]; r_count];
        let mut peer_bounds: Vec<(u32, u32)> = vec![(u32::MAX, 0); r_count];
        for &(a, b) in &pairs {
            let (Some(&ia), Some(&ib)) = (region_idx.get(&a), region_idx.get(&b)) else {
                continue;
            };
            adj[ia][ib / 64] |= 1u64 << (ib % 64);
            adj[ib][ia / 64] |= 1u64 << (ia % 64);
            let (as_, ae) = active_bounds[ia];
            let (bs, be) = active_bounds[ib];
            peer_bounds[ia].0 = peer_bounds[ia].0.min(bs);
            peer_bounds[ia].1 = peer_bounds[ia].1.max(be - 1);
            peer_bounds[ib].0 = peer_bounds[ib].0.min(as_);
            peer_bounds[ib].1 = peer_bounds[ib].1.max(ae - 1);
        }

        Concurrency {
            region_of: map_regions(regions, nodes),
            pairs,
            active_bounds,
            adj,
            peer_bounds,
            parted: Vec::new(),
            overlap: true,
        }
    }

    /// These regions, each `parted` or not by the class order, on a device
    /// that lets a dispatch `overlap` what it binds or does not.
    #[must_use]
    pub(crate) fn over(mut self, parted: Vec<bool>, overlap: bool) -> Concurrency {
        self.parted = parted;
        self.overlap = overlap;
        self
    }

    /// The same regions one after another.
    #[must_use]
    pub fn in_order(&self) -> Concurrency {
        Concurrency {
            region_of: self.region_of.clone(),
            pairs: Vec::new(),
            active_bounds: Vec::new(),
            adj: Vec::new(),
            peer_bounds: Vec::new(),
            parted: self.parted.clone(),
            overlap: self.overlap,
        }
    }

    #[must_use]
    pub fn region_of(&self, node: u32) -> u32 {
        self.region_of
            .get(node as usize)
            .copied()
            .unwrap_or(u32::MAX)
    }

    #[must_use]
    pub fn pairs(&self) -> &[(u32, u32)] {
        &self.pairs
    }

    /// Which concurrent regions `span` meets (`touched`) and the union of all
    /// regions concurrent with them (`peers`), as compact region-indexed
    /// bitsets (`R` bits instead of `|pairs|` bits). Two spans overlap when
    /// they touch, or when `peers` of one intersects `touched` of the other.
    #[must_use]
    pub fn reach(&self, span: Span) -> Reach {
        if self.active_bounds.is_empty() {
            return Reach {
                span,
                touched: Vec::new(),
                peers: Vec::new(),
                peer_span: None,
            };
        }
        let lo = self
            .active_bounds
            .partition_point(|&(_, end)| end <= span.first);
        let hi = self
            .active_bounds
            .partition_point(|&(start, _)| start <= span.last);
        if lo >= hi {
            return Reach {
                span,
                touched: Vec::new(),
                peers: Vec::new(),
                peer_span: None,
            };
        }
        let words = self.active_bounds.len().div_ceil(64);
        let mut touched = vec![0u64; words];
        let mut peers = vec![0u64; words];
        let mut peer_lo = u32::MAX;
        let mut peer_hi = 0u32;
        for i in lo..hi {
            touched[i / 64] |= 1u64 << (i % 64);
            for (dst, &src) in peers.iter_mut().zip(&self.adj[i]) {
                *dst |= src;
            }
            let (p_lo, p_hi) = self.peer_bounds[i];
            peer_lo = peer_lo.min(p_lo);
            peer_hi = peer_hi.max(p_hi);
        }
        let peer_span = (peer_lo <= peer_hi).then_some(Span {
            first: peer_lo,
            last: peer_hi,
        });
        Reach {
            span,
            touched,
            peers,
            peer_span,
        }
    }
}

/// A span with the concurrent regions it meets and their peers ([`Concurrency::reach`]).
#[derive(Debug, Clone)]
pub struct Reach {
    span: Span,
    touched: Vec<u64>,
    peers: Vec<u64>,
    peer_span: Option<Span>,
}

impl Reach {
    #[must_use]
    pub fn overlaps(&self, other: &Reach) -> bool {
        if touching(self.span, other.span) {
            return true;
        }
        let Some(p) = self.peer_span else {
            return false;
        };
        if other.touched.is_empty() || !touching(p, other.span) {
            return false;
        }
        self.peers
            .iter()
            .zip(&other.touched)
            .any(|(x, y)| x & y != 0)
    }
}

fn map_regions(regions: &[Region], nodes: usize) -> Vec<u32> {
    let mut map = vec![regions.len() as u32; nodes + 1];
    for (r, region) in regions.iter().enumerate() {
        for node in region.nodes.clone() {
            if let Some(slot) = map.get_mut(node as usize) {
                *slot = r as u32;
            }
        }
    }
    map
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Placement {
    Runtime(RuntimeInput),
    Param(u32),
    Bank(u32),
    Cache(u32),
    Arena {
        offset: u64,
        bytes: u64,
        rows: RowExpr,
        width: u64,
        dtype: Dtype,
    },
    Alias(ValueId),
    Struct(StructKind),
    /// A value of one row a capturing lane ([`Dim::Capturing`]), `width`
    /// wide (a run of the load's context, [`Dim::ContextTimes`], or its
    /// pages, [`Dim::ContextPages`]) of `dtype`: no arena bytes. Each
    /// capturing lane's row lies in its reading program's guest region, a
    /// term of that program's members.
    Capture {
        width: Dim,
        dtype: Dtype,
    },
    /// An SSA intermediate strictly contained inside a class-total [`poem_ir::Cover`]
    /// that never escapes `cover.span` (0 Arena bytes; Poem 3.0 Axiom 1).
    Elided,
}

impl Placement {
    #[must_use]
    pub fn bytes(&self) -> u64 {
        match self {
            Placement::Arena { bytes, .. } => *bytes,
            Placement::Runtime(_)
            | Placement::Param(_)
            | Placement::Bank(_)
            | Placement::Cache(_)
            | Placement::Alias(_)
            | Placement::Struct(_)
            | Placement::Capture { .. }
            | Placement::Elided => 0,
        }
    }

    fn is_arena(&self) -> bool {
        matches!(self, Placement::Arena { .. })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Extent {
    pub offset: u64,
    pub bytes: u64,
}

/// Ephemeral scratch buffer statically carved in the Arena for one [`Cover`],
/// live strictly over `cover.span` (reusing dead Arena bytes across layers).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoverScratchSlot {
    pub cover: CoverId,
    pub offset: u64,
    pub bytes: u64,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ArenaMap {
    pub placements: Vec<Placement>,
    pub spans: Vec<Option<Span>>,
    pub live_in: Vec<ClassSet>,
    pub cover_scratch: Vec<CoverScratchSlot>,
    pub bytes: u64,
    /// The classes the carve kept (`carve_for_classes`: a value live only
    /// in others is elided), `None` for a carve over every class. A fire of
    /// a class outside it reads values it does not hold.
    pub classes: Option<ClassSet>,
}

/// An arena slot: the value it holds, the nodes it is live over, and where.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LiveSlot {
    pub value: ValueId,
    pub span: Span,
    pub offset: u64,
    pub bytes: u64,
}

/// The node where the most arena bytes are live at once, and the slots live
/// there, largest first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Peak {
    pub at: u32,
    pub slots: Vec<LiveSlot>,
}

impl ArenaMap {
    #[must_use]
    pub fn root(&self, value: ValueId) -> ValueId {
        root(&self.placements, value)
    }

    /// Whether a fire of `classes` reads only what this carve holds.
    #[must_use]
    pub fn holds(&self, classes: &ClassSet) -> bool {
        (self.classes.as_ref()).is_none_or(|kept| classes.iter().all(|class| kept.contains(class)))
    }

    /// Returns the statically carved ephemeral Arena scratch extent for `cover`,
    /// if any candidate active under this Arena's budget requested scratch bytes.
    #[must_use]
    pub fn cover_scratch(&self, cover: CoverId) -> Option<Extent> {
        self.cover_scratch
            .iter()
            .find(|s| s.cover == cover)
            .map(|s| Extent {
                offset: s.offset,
                bytes: s.bytes,
            })
    }

    #[must_use]
    pub fn window(&self, value: ValueId, fire: FireRows) -> Option<Extent> {
        let root = self.root(value);
        match self.placements.get(root.0 as usize)? {
            Placement::Arena {
                offset,
                rows,
                width,
                dtype,
                ..
            } => Some(Extent {
                offset: *offset,
                bytes: rows
                    .at(fire)
                    .saturating_mul(*width)
                    .saturating_mul(elem_bytes(*dtype).unwrap_or(0)),
            }),
            _ => None,
        }
    }

    #[must_use]
    pub fn co_tenants(&self, a: ValueId, b: ValueId) -> bool {
        let (Some(x), Some(y)) = (
            self.placements.get(a.0 as usize),
            self.placements.get(b.0 as usize),
        ) else {
            return false;
        };
        let (
            Placement::Arena {
                offset: a_at,
                bytes: a_bytes,
                rows: a_rows,
                width: a_width,
                dtype: a_dtype,
            },
            Placement::Arena {
                offset: b_at,
                bytes: b_bytes,
                rows: b_rows,
                width: b_width,
                dtype: b_dtype,
            },
        ) = (x, y)
        else {
            return false;
        };
        if !a_rows.cut_per_class()
            || (a_at, a_bytes, a_rows, a_width, a_dtype)
                != (b_at, b_bytes, b_rows, b_width, b_dtype)
        {
            return false;
        }
        let (Some(a_in), Some(b_in)) = (
            self.live_in.get(a.0 as usize),
            self.live_in.get(b.0 as usize),
        ) else {
            return false;
        };
        !a_in.is_empty() && !b_in.is_empty() && a_in.disjoint(b_in)
    }

    #[must_use]
    pub fn clashes(&self, conc: &Concurrency) -> Vec<(ValueId, ValueId)> {
        self.clashes_blind(conc)
            .into_iter()
            .filter(|(a, b)| !self.co_tenants(*a, *b))
            .collect()
    }

    #[must_use]
    pub fn clashes_blind(&self, conc: &Concurrency) -> Vec<(ValueId, ValueId)> {
        let live: Vec<_> = self
            .live()
            .into_iter()
            .map(|slot| (slot, conc.reach(slot.span)))
            .collect();
        let mut found = Vec::new();
        for (i, (a, a_reach)) in live.iter().enumerate() {
            for (b, b_reach) in &live[i + 1..] {
                if a.offset < b.offset + b.bytes
                    && b.offset < a.offset + a.bytes
                    && a_reach.overlaps(b_reach)
                {
                    found.push((a.value, b.value));
                }
            }
        }
        found
    }

    #[must_use]
    pub fn live_bound(&self) -> u64 {
        let mut live = self.live();
        live.sort_by_key(|slot| slot.offset);
        let end = live.iter().map(|slot| slot.span.last).max().unwrap_or(0);
        let mut most = 0u64;
        for at in 0..=end {
            let mut total = 0u64;
            let mut column: Option<(u64, u64)> = None;
            for LiveSlot {
                span,
                offset,
                bytes,
                ..
            } in &live
            {
                if span.first > at || at > span.last {
                    continue;
                }
                column = match column {
                    Some((held_at, held)) if held_at == *offset => {
                        Some((held_at, held.max(align(*bytes))))
                    }
                    Some((_, held)) => {
                        total += held;
                        Some((*offset, align(*bytes)))
                    }
                    None => Some((*offset, align(*bytes))),
                };
            }
            total += column.map_or(0, |(_, held)| held);
            most = most.max(total);
        }
        most
    }

    /// The rows one fire may read out through `value`'s plane.
    #[must_use]
    pub fn readout_ceiling_of(&self, value: ValueId) -> Option<u64> {
        match self.placements.get(self.root(value).0 as usize)? {
            Placement::Arena {
                bytes,
                rows: RowExpr::Readouts,
                width,
                dtype,
                ..
            } => Some(bytes / width.saturating_mul(elem_bytes(*dtype)?).max(1)),
            _ => None,
        }
    }

    #[must_use]
    pub fn prefix_for(&self, readouts: u64) -> u64 {
        self.placements
            .iter()
            .map(|slot| match slot {
                Placement::Arena {
                    offset,
                    bytes,
                    rows: RowExpr::Readouts,
                    width,
                    dtype,
                } => {
                    let used = readouts
                        .saturating_mul(*width)
                        .saturating_mul(elem_bytes(*dtype).unwrap_or(0));
                    offset + used.min(*bytes)
                }
                Placement::Arena { offset, bytes, .. } => offset + bytes,
                _ => 0,
            })
            .max()
            .unwrap_or(0)
    }

    #[must_use]
    pub fn peak(&self) -> Peak {
        let live = self.live();
        let end = live.iter().map(|slot| slot.span.last).max().unwrap_or(0);
        let mut best = Peak {
            at: 0,
            slots: Vec::new(),
        };
        let mut best_total = 0;
        for at in 0..=end {
            let here: Vec<LiveSlot> = live
                .iter()
                .filter(|slot| slot.span.first <= at && at <= slot.span.last)
                .copied()
                .collect();
            let total: u64 = here.iter().map(|slot| align(slot.bytes)).sum();
            if total > best_total {
                best_total = total;
                best = Peak { at, slots: here };
            }
        }
        best.slots
            .sort_by_key(|slot| core::cmp::Reverse(slot.bytes));
        best
    }

    fn live(&self) -> Vec<LiveSlot> {
        self.placements
            .iter()
            .enumerate()
            .filter_map(|(id, slot)| match slot {
                Placement::Arena { offset, bytes, .. } => Some(LiveSlot {
                    value: ValueId(id as u32),
                    span: self.spans[id].expect("the carve spans every arena slot"),
                    offset: *offset,
                    bytes: *bytes,
                }),
                _ => None,
            })
            .collect()
    }
}

pub(crate) fn carve(
    trace: &Trace,
    budgets: &Budgets,
    classes: &ClassTable,
    conc: &Concurrency,
) -> Result<ArenaMap, Error> {
    carve_filtered(trace, budgets, classes, conc, None)
}

/// The arenas a run of compiles of one trace on one profile carves under
/// side streams, each once at what it is carved of (its budgets and its
/// streams' concurrency): a load's fit compiles its trace at many tops and
/// rows, and the side streams' arena, carved at their narrow rows under
/// every stream's concurrency, is most of each compile and the same at
/// every top past those rows. A carve asked while another is carving it
/// waits for that one.
#[derive(Default)]
pub struct Carves {
    carved: Mutex<Vec<CarvedAt>>,
}

/// (an arena's budgets and concurrency, and the arena, once carved)
type CarvedAt = (
    (Budgets, Concurrency),
    Arc<OnceLock<Result<ArenaMap, Error>>>,
);

impl Carves {
    pub(crate) fn carve(
        &self,
        trace: &Trace,
        budgets: &Budgets,
        classes: &ClassTable,
        conc: &Concurrency,
    ) -> Result<ArenaMap, Error> {
        let once = {
            let mut carved = self.carved.lock().expect("the carves' lock is poisoned");
            let at = (carved.iter()).find(|((b, c), _)| b == budgets && c == conc);
            match at {
                Some((_, once)) => Arc::clone(once),
                None => {
                    let once = Arc::new(OnceLock::new());
                    carved.push(((budgets.clone(), conc.clone()), Arc::clone(&once)));
                    once
                }
            }
        };
        once.get_or_init(|| carve(trace, budgets, classes, conc))
            .clone()
    }
}

/// Carve an Arena map restricted strictly to `active` classes (e.g., decode-only
/// classes `active ⊆ decoding`): any intermediate buffer live exclusively in
/// inactive classes (such as chunked prefill arms) is skipped (`0 B` allocated).
pub(crate) fn carve_for_classes(
    trace: &Trace,
    budgets: &Budgets,
    classes: &ClassTable,
    conc: &Concurrency,
    active: &ClassSet,
) -> Result<ArenaMap, Error> {
    carve_filtered(trace, budgets, classes, conc, Some(active))
}

/// Each value's rectangle, no column placed yet: a value sharing another's
/// column (written in place over it, joined by its merge) an alias of it.
pub fn columns(
    trace: &Trace,
    budgets: &Budgets,
    classes: &ClassTable,
    conc: &Concurrency,
) -> Result<Vec<Placement>, Error> {
    let mut placements = rectangles(trace, budgets, classes)?;
    fold_in_place(trace, classes, &mut placements)?;
    fold_merges(trace, classes, &mut placements)?;
    flatten(&mut placements);
    fold_dead_pointwise_in_place(trace, classes, conc, &mut placements);
    flatten(&mut placements);
    Ok(placements)
}

/// Returns `(blind_1d_bytes, shared_2d_bytes)` for evaluating 2D Class Aliasing.
pub fn carve_blind_vs_shared(
    trace: &Trace,
    budgets: &Budgets,
    classes: &ClassTable,
    conc: &Concurrency,
) -> Result<(u64, u64), Error> {
    let mut placements = columns(trace, budgets, classes, conc)?;
    let (mut spans, live_in) = lives(trace, &placements, classes);
    outlive_the_region(trace, conc, &mut spans);
    let stacks = stacks(trace, &placements);
    let by_clip = by_clip_rooted(trace, &placements);
    let cover_scratch_init = collect_cover_scratch(trace, budgets, classes, None);
    let mut conservative = placements.clone();
    let mut scratch_blind = cover_scratch_init.clone();
    let blind = place(
        &mut conservative,
        &mut scratch_blind,
        &by_clip,
        &spans,
        &live_in,
        &stacks,
        conc,
        Columns::PerValue,
    );
    let mut scratch_shared = cover_scratch_init;
    let shared = place(
        &mut placements,
        &mut scratch_shared,
        &by_clip,
        &spans,
        &live_in,
        &stacks,
        conc,
        Columns::Shared,
    );
    Ok((blind, shared))
}

fn carve_filtered(
    trace: &Trace,
    budgets: &Budgets,
    classes: &ClassTable,
    conc: &Concurrency,
    active: Option<&ClassSet>,
) -> Result<ArenaMap, Error> {
    let mut placements = columns(trace, budgets, classes, conc)?;
    if let Some(read) = crate::overwrite::overwritten(trace, classes, &placements).first() {
        return Err(Error::overwritten(trace, read));
    }
    let (mut spans, live_in) = lives(trace, &placements, classes);
    outlive_the_region(trace, conc, &mut spans);
    if let Some(active) = active {
        for ((placement, span), live) in placements.iter_mut().zip(&mut spans).zip(&live_in) {
            if live.disjoint(active) && placement.is_arena() {
                *placement = Placement::Elided;
                *span = None;
            }
        }
    }

    let stacks = stacks(trace, &placements);
    let by_clip = by_clip_rooted(trace, &placements);
    let cover_scratch_init = collect_cover_scratch(trace, budgets, classes, active);
    let mut conservative = placements.clone();
    let mut scratch_blind = cover_scratch_init.clone();
    let blind = place(
        &mut conservative,
        &mut scratch_blind,
        &by_clip,
        &spans,
        &live_in,
        &stacks,
        conc,
        Columns::PerValue,
    );
    let mut scratch_shared = cover_scratch_init;
    let shared = place(
        &mut placements,
        &mut scratch_shared,
        &by_clip,
        &spans,
        &live_in,
        &stacks,
        conc,
        Columns::Shared,
    );
    let (placements, cover_scratch, bytes) = if shared < blind {
        (placements, scratch_shared, shared)
    } else {
        (conservative, scratch_blind, blind)
    };

    Ok(ArenaMap {
        placements,
        spans,
        live_in,
        cover_scratch,
        bytes,
        classes: active.cloned(),
    })
}

/// Collects ephemeral Arena scratch requirements for every [`poem_ir::Cover`]
/// active under `budgets.tokens.max_tokens` (and optional `active` class set).
///
/// For `arena_forked` (`narrow` budget), `RealizeGuard::BucketRange` arms whose
/// `min_rows > budgets.tokens.max_tokens` are automatically excluded, keeping
/// prefill-only scratch out of decode-only Arenas.
fn collect_cover_scratch(
    trace: &Trace,
    budgets: &Budgets,
    classes: &ClassTable,
    active: Option<&ClassSet>,
) -> Vec<CoverScratchSlot> {
    let max_rows = budgets.tokens.max_tokens;
    let mut out = Vec::new();
    for (ci, cover) in trace.covers.iter().enumerate() {
        if cover.span.is_empty() {
            continue;
        }
        if let Some(active_set) = active {
            let mut cover_classes = ClassSet::default();
            for j in cover.span.start..cover.span.end {
                if let Some(mask) = classes.node_mask.get(j as usize) {
                    widen(&mut cover_classes, mask);
                }
            }
            if !cover_classes.is_empty() && cover_classes.disjoint(active_set) {
                continue;
            }
        }
        let mut max_bytes = 0u64;
        for cand in &cover.candidates {
            if !cand.guard.active_within_rows(max_rows) {
                continue;
            }
            let arm_rows = match cand.guard {
                poem_ir::RealizeGuard::BucketRange {
                    max_rows: Some(hi), ..
                } => max_rows.min(hi),
                _ => max_rows,
            };
            max_bytes = max_bytes.max(cand.scratch.ephemeral_for_rows(arm_rows));
        }
        if max_bytes > 0 {
            out.push(CoverScratchSlot {
                cover: CoverId(ci as u32),
                offset: 0,
                bytes: max_bytes,
                span: Span {
                    first: cover.span.start,
                    last: cover.span.end.saturating_sub(1),
                },
            });
        }
    }
    out
}

fn rectangles(
    trace: &Trace,
    budgets: &Budgets,
    classes: &ClassTable,
) -> Result<Vec<Placement>, Error> {
    let growth = carve_growth(&voxel_growth(trace, classes), budgets.voxels.as_ref());
    let carved = voxel_carve(trace, classes, &growth);
    let elided = poem_ir::cover::elided_values(trace, classes);
    trace
        .values
        .iter()
        .enumerate()
        .map(|(id, decl)| {
            let value = ValueId(id as u32);
            if elided[id] {
                return Ok(Placement::Elided);
            }
            match &decl.def {
                Def::Input(which) => Ok(Placement::Runtime(*which)),
                Def::Weight(i) => Ok(Placement::Param(*i)),
                Def::Bank(i) => Ok(Placement::Bank(*i)),
                Def::Cache(i) => Ok(Placement::Cache(*i)),
                Def::Op(_) | Def::Merge(_) => match &decl.ty {
                    Ty::Struct(kind) => Ok(Placement::Struct(*kind)),
                    Ty::Tensor { shape, dtype } if shape.first() == Some(&Dim::Capturing) => {
                        match shape[1..] {
                            [width @ (Dim::ContextTimes(_) | Dim::ContextPages)] => {
                                Ok(Placement::Capture {
                                    width,
                                    dtype: *dtype,
                                })
                            }
                            _ => Err(Error::Unrectangled {
                                value,
                                why: Unrectangled::SymbolicWidth,
                            }),
                        }
                    }
                    Ty::Tensor { shape, dtype } => {
                        let (rows, width) =
                            rect(shape).map_err(|why| Error::Unrectangled { value, why })?;
                        let rows = match (rows, carved[id]) {
                            (RowExpr::Voxels(..), Some((n, d))) => RowExpr::Voxels(n, d),
                            _ => rows,
                        };
                        let elem = elem_bytes(*dtype).ok_or(Error::Unrectangled {
                            value,
                            why: Unrectangled::PackedElement,
                        })?;
                        let carved = match rows {
                            RowExpr::Readouts => readout_rows(width, elem, &budgets.tokens),
                            _ => rows.max(budgets),
                        };
                        Ok(Placement::Arena {
                            offset: 0,
                            bytes: carved
                                .checked_mul(width)
                                .and_then(|bytes| bytes.checked_mul(elem))
                                .ok_or(Error::Unrectangled {
                                    value,
                                    why: Unrectangled::Oversize,
                                })?,
                            rows,
                            width,
                            dtype: *dtype,
                        })
                    }
                },
            }
        })
        .collect()
}

fn rect(shape: &[Dim]) -> Result<(RowExpr, u64), Unrectangled> {
    // A vector of no runtime axis (a weight cast to f32, a per-head table)
    // is one row of its width, so it broadcasts over rows as a weight does.
    if let [Dim::Const(n)] = shape {
        return Ok((RowExpr::Const(1), *n));
    }
    let rows = shape
        .first()
        .copied()
        .map_or(RowExpr::Const(1), RowExpr::of);
    let mut width = 1u64;
    for dim in shape.iter().skip(1) {
        match dim {
            Dim::Const(n) => width = width.checked_mul(*n).ok_or(Unrectangled::Oversize)?,
            Dim::Tokens
            | Dim::TokensTimes(_)
            | Dim::Lanes
            | Dim::LanesPlus(_)
            | Dim::Patches
            | Dim::Images
            | Dim::ImagesPlus(_)
            | Dim::Voxels
            | Dim::VoxelsScaled(..)
            | Dim::Ragged { .. }
            | Dim::Clips
            | Dim::ClipsPlus(_)
            | Dim::Readouts
            | Dim::Capturing
            | Dim::ContextTimes(_)
            | Dim::ContextPages => {
                return Err(Unrectangled::SymbolicWidth);
            }
        }
    }
    Ok((rows, width))
}

/// The classes each value is made in: its node's, or its arms' for a merge.
fn made_in(trace: &Trace, classes: &ClassTable) -> Vec<ClassSet> {
    let mut sets: Vec<ClassSet> = Vec::with_capacity(trace.values.len());
    for decl in &trace.values {
        let set = match &decl.def {
            Def::Op(node) => classes
                .node_mask
                .get(*node as usize)
                .cloned()
                .unwrap_or_default(),
            Def::Merge(arms) => ClassSet::of(
                arms.iter()
                    .filter_map(|(arm, _)| sets.get(arm.0 as usize))
                    .flat_map(ClassSet::iter)
                    .collect::<Vec<_>>(),
            ),
            _ => ClassSet::default(),
        };
        sets.push(set);
    }
    sets
}

/// The classes each value is read in.
fn read_in(trace: &Trace, classes: &ClassTable) -> Vec<ClassSet> {
    let mut sets = vec![ClassSet::default(); trace.values.len()];
    let mut read = Vec::new();
    for (node, mask) in trace.nodes.iter().zip(&classes.node_mask) {
        read.clear();
        node.op.inputs(&mut read);
        for id in &read {
            for class in mask.iter() {
                sets[id.0 as usize].insert(class);
            }
        }
    }
    sets
}

/// The widest a value of `scale` is over the growths of the classes of
/// `set`; its scale where none has one.
fn widest(scale: (u32, u32), set: &ClassSet, growth: &[(u32, u32)]) -> (u32, u32) {
    (set.iter().filter_map(|class| growth.get(class)))
        .map(|&(n, d)| {
            reduced(
                u64::from(scale.0) * u64::from(d),
                u64::from(scale.1) * u64::from(n),
            )
        })
        .reduce(|a, b| if wider(b, a) { b } else { a })
        .unwrap_or(scale)
}

fn scale_of(decl: &poem_ir::ValueDecl) -> Option<(u32, u32)> {
    match &decl.ty {
        Ty::Tensor { shape, .. } => shape.first()?.voxel_scale(),
        Ty::Struct(_) => None,
    }
}

fn wider(a: (u32, u32), b: (u32, u32)) -> bool {
    u64::from(a.0) * u64::from(b.1) > u64::from(b.0) * u64::from(a.1)
}

/// `n / d` in lowest terms, held in u32 at no less than it is: where a
/// term passes u32 both are scaled down together, the numerator rounded up
/// and the denominator down, never each clamped apart (which turned a
/// growth of 256 * 33,554,431 / 16,800,001 into half of it). A carve's
/// growth and its values' scales are both taken so: a growth no less than
/// its own admits no more voxels than its rows hold, and a value carved at
/// no less than its scale holds what they make.
fn reduced(n: u64, d: u64) -> (u32, u32) {
    let g = {
        let (mut a, mut b) = (n, d);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a.max(1)
    };
    let (n, d) = (n / g, d / g);
    let k = n.max(d).div_ceil(u64::from(u32::MAX)).max(1);
    (
        u32::try_from(n.div_ceil(k)).unwrap_or(u32::MAX),
        u32::try_from((d / k).max(1)).unwrap_or(u32::MAX),
    )
}

/// Each value's rows as the arena carves them (a voxel value's at its
/// scale over its class's growth, a vector of no runtime axis one row) at
/// any fire's ceilings ([`RowExpr::max`]), each class at its carve's
/// `growth` (`CompiledModel::voxel_growth`); `None` for a value with no
/// rectangle (a struct, a symbolic width). An input, which no carve lays, is
/// held at the rows of the classes that read it, as what they make of it is.
#[must_use]
pub fn value_rows(
    trace: &Trace,
    classes: &ClassTable,
    growth: &[(u32, u32)],
) -> Vec<Option<RowExpr>> {
    let carved = voxel_carve(trace, classes, growth);
    let read = read_in(trace, classes);
    (trace.values.iter().zip(carved).zip(&read))
        .map(|((decl, carve), read)| {
            let carve = match decl.def {
                Def::Input(_) => scale_of(decl).map(|scale| widest(scale, read, growth)),
                _ => carve,
            };
            let Ty::Tensor { shape, .. } = &decl.ty else {
                return None;
            };
            let (rows, _) = rect(shape).ok()?;
            Some(match (rows, carve) {
                (RowExpr::Voxels(..), Some((n, d))) => RowExpr::Voxels(n, d),
                _ => rows,
            })
        })
        .collect()
}

/// Each class's growth: its widest voxel value over the voxel input it reads.
#[must_use]
pub fn voxel_growth(trace: &Trace, classes: &ClassTable) -> Vec<(u32, u32)> {
    let sets = made_in(trace, classes);
    let mut growth = vec![(1, 1); classes.classes.len()];
    for (decl, set) in trace.values.iter().zip(&sets) {
        let Some(scale) = scale_of(decl) else {
            continue;
        };
        for class in set.iter() {
            if let Some(g) = growth.get_mut(class)
                && wider(scale, *g)
            {
                *g = scale;
            }
        }
    }
    growth
}

/// The voxel rows a fire of each class carries at most at the voxel rung
/// `max_voxels` (the fire's widest voxel value rows), where it `reads`
/// voxels: the rung over the class's growth, so a class whose values grow
/// far past its input (a VAE's upsampling decode) carries few rows and one
/// whose values stay at its input's (a diffusion transformer) carries the
/// rung. Each class's ceiling comes of its own plan alone.
#[must_use]
pub fn voxel_ceilings(
    growth: &[(u32, u32)],
    reads: &ClassSet,
    max_voxels: u32,
) -> Vec<Option<u64>> {
    growth
        .iter()
        .enumerate()
        .map(|(class, &(n, d))| {
            reads
                .contains(class)
                .then(|| (u64::from(max_voxels) * u64::from(d.max(1)) / u64::from(n.max(1))).max(1))
        })
        .collect()
}

/// The widest voxel value rows a fire of `tokens` token rows of a class
/// needs, where its tokens are patches of `volume` voxels and it grows them
/// by `growth`: the voxels its patches cover, grown.
#[must_use]
pub fn voxels_for_patches(tokens: u32, volume: u32, (n, d): (u32, u32)) -> u64 {
    (u64::from(tokens) * u64::from(volume) * u64::from(n)).div_ceil(u64::from(d.max(1)))
}

/// Each class's growth as the arena carves it at `ladder`: a class the
/// ladder fits rows of its own (`VoxelLadder::class_rows`) grows its input
/// to those rows, not the fire's widest, so its values carve at its own
/// rows' scale and its input at its own rows over its growth.
#[must_use]
pub fn carve_growth(growth: &[(u32, u32)], ladder: Option<&crate::VoxelLadder>) -> Vec<(u32, u32)> {
    let Some(ladder) = ladder else {
        return growth.to_vec();
    };
    growth
        .iter()
        .enumerate()
        .map(
            |(class, &(n, d))| match ladder.class_rows.get(class).copied() {
                Some(rows) if rows > 0 && rows < ladder.max_voxels => reduced(
                    u64::from(n) * u64::from(ladder.max_voxels),
                    u64::from(d) * u64::from(rows),
                ),
                _ => (n, d),
            },
        )
        .collect()
}

/// The classes whose lanes carry voxel rows: those reading a voxel input, or
/// token patches of its clips.
fn voxel_classes(trace: &Trace, classes: &ClassTable) -> ClassSet {
    let mut reads = Vec::new();
    let mut carry = ClassSet::default();
    for (node, mask) in trace.nodes.iter().zip(&classes.node_mask) {
        reads.clear();
        node.op.inputs(&mut reads);
        let voxels = reads.iter().any(|v| {
            matches!(
                trace.values[v.0 as usize].def,
                Def::Input(
                    RuntimeInput::Guest {
                        axis: InputAxis::Voxel,
                        ..
                    } | RuntimeInput::TokenGrid { .. }
                )
            )
        });
        if voxels {
            for class in mask.iter() {
                carry.insert(class);
            }
        }
    }
    carry
}

/// Each voxel value's rows over the fire's widest voxel rows: its scale over
/// the growth of the class it is made in, the widest over its classes that
/// carry voxel rows, or over them all where none does. (A cross-attention is
/// its context's class's too, whose lanes hold none of its queries' rows.)
fn voxel_carve(
    trace: &Trace,
    classes: &ClassTable,
    growth: &[(u32, u32)],
) -> Vec<Option<(u32, u32)>> {
    let sets = made_in(trace, classes);
    let carry = voxel_classes(trace, classes);
    trace
        .values
        .iter()
        .zip(&sets)
        .map(|(decl, set)| {
            let (n, d) = scale_of(decl)?;
            let widest = |carries: bool| {
                set.iter()
                    .filter(|&class| !carries || carry.contains(class))
                    .filter_map(|class| growth.get(class))
                    .map(|&(gn, gd)| {
                        reduced(u64::from(n) * u64::from(gd), u64::from(d) * u64::from(gn))
                    })
                    .reduce(|a, b| if wider(b, a) { b } else { a })
            };
            widest(true).or_else(|| widest(false)).or(Some((n, d)))
        })
        .collect()
}

#[must_use]
pub fn elem_bytes(dtype: Dtype) -> Option<u64> {
    match dtype {
        Dtype::Bf16 | Dtype::F16 | Dtype::I16 | Dtype::U16 => Some(2),
        Dtype::F32 | Dtype::I32 | Dtype::U32 => Some(4),
        Dtype::I64 | Dtype::U64 => Some(8),
        Dtype::U8 | Dtype::I8 | Dtype::E4m3 | Dtype::E5m2 | Dtype::E8m0 | Dtype::Bool => Some(1),
        Dtype::E2m1
        | Dtype::Mxfp4
        | Dtype::U4g64
        | Dtype::U8g64
        | Dtype::U8g32
        | Dtype::U4g32
        | Dtype::I4g32
        | Dtype::I8g32
        | Dtype::U4g64tiled
        | Dtype::U2g32
        | Dtype::U2g64
        | Dtype::Nvfp4
        | Dtype::U2g16k
        | Dtype::I3g16k
        | Dtype::U4g32k
        | Dtype::U5g32k
        | Dtype::I6g16k
        | Dtype::E4m3row
        | Dtype::E4m3tile128
        | Dtype::E4m3g128
        | Dtype::E4m3tensor
        | Dtype::Fp8b128
        | Dtype::Fp8b32
        | Dtype::Mxfp8
        | Dtype::Ptq1_0
        // C2b packed KV codec: a block-quantized format with an inline scale
        // plane, so it has no per-element byte size — callers that must size a
        // packed row do so through `Dtype::row_bytes()`, not this function.
        | Dtype::KvU4
        | Dtype::U2g128 => None,
    }
}

fn fold_in_place(
    trace: &Trace,
    classes: &ClassTable,
    placements: &mut [Placement],
) -> Result<(), Error> {
    for (out, overwritten) in poem_ir::cover::effective_aliases(trace, classes) {
        if matches!(placements.get(out.0 as usize), Some(Placement::Elided)) {
            continue;
        }
        share(placements, Share::InPlace, overwritten, out)?;
    }
    Ok(())
}

fn fold_merges(
    trace: &Trace,
    classes: &ClassTable,
    placements: &mut [Placement],
) -> Result<(), Error> {
    // The nodes writing each column, by the column's root.
    let mut writers: std::collections::HashMap<ValueId, Vec<(u32, ValueId)>> =
        std::collections::HashMap::new();
    for (id, decl) in trace.values.iter().enumerate() {
        if let Def::Op(node) = decl.def {
            let value = ValueId(id as u32);
            (writers.entry(root(placements, value)).or_default()).push((node, value));
        }
    }
    for (id, decl) in trace.values.iter().enumerate() {
        let Def::Merge(arms) = &decl.def else {
            continue;
        };
        let merge = ValueId(id as u32);
        keep_arms_apart(classes, placements, &writers, merge, arms)?;
        for (arm, _) in arms {
            let (held, was) = (root(placements, merge), root(placements, *arm));
            share(placements, Share::MergeArm, merge, *arm)?;
            if held != was && root(placements, *arm) == held {
                let moved = writers.remove(&was).unwrap_or_default();
                writers.entry(held).or_default().extend(moved);
            }
        }
    }
    Ok(())
}

/// Refuses a merge one of whose arms, landing in place, would overwrite
/// another's rows. Every node writing an arm's column (the arm's, and those
/// of what it is written in place over) writes the merge's column once the
/// arm lands there: one run on rows of another arm's, after that arm has
/// written there, overwrites them. (Rows of neither, as a class's own that
/// joins further on, are free for it.) A guest input lands before every node.
fn keep_arms_apart(
    classes: &ClassTable,
    placements: &[Placement],
    writers: &std::collections::HashMap<ValueId, Vec<(u32, ValueId)>>,
    merge: ValueId,
    arms: &[(ValueId, poem_ir::Guard)],
) -> Result<(), Error> {
    let columns: Vec<ValueId> = arms.iter().map(|(arm, _)| root(placements, *arm)).collect();
    let none = Vec::new();
    let written = |i: usize| writers.get(&columns[i]).unwrap_or(&none);
    let first: Vec<i64> = (0..arms.len())
        .map(|i| {
            (written(i).iter())
                .map(|(node, _)| i64::from(*node))
                .min()
                .unwrap_or(-1)
        })
        .collect();
    // The arm each class's rows of the merge are.
    let Some(arm_of) = classes.arms_of(merge) else {
        return Ok(());
    };
    for (i, (arm, _)) in arms.iter().enumerate() {
        for &(node, value) in written(i) {
            let runs = &classes.node_mask[node as usize];
            let overwrites = runs.iter().any(|class| {
                (arm_of.get(class).copied().flatten().map(usize::from))
                    .is_some_and(|j| columns[j] != columns[i] && first[j] < i64::from(node))
            });
            if overwrites {
                return Err(Error::MergeArmOverwrites {
                    merge,
                    arm: *arm,
                    value,
                    node,
                });
            }
        }
    }
    Ok(())
}

/// Folds an uncovered op's output onto an input that dies at it, where the op
/// states it may be written over it ([`Operation::over`]) and the two are of
/// one type and one `Placement::Arena` rectangle (nothing broadcast onto it).
///
/// Not where the device refuses overlapping views in one dispatch, as a
/// browser's WebGPU does; nor over rows laid clip by clip ([`by_clip`]) that
/// classes made this op does not run for, whose clips its own rows count none
/// of: the two would lie at different rows.
fn fold_dead_pointwise_in_place(
    trace: &Trace,
    classes: &ClassTable,
    conc: &Concurrency,
    placements: &mut [Placement],
) {
    if !conc.overlap {
        return;
    }
    let by_clip = by_clip(trace);
    let n_vals = placements.len();
    let cover_of = poem_ir::cover::cover_of_node(&trace.covers, trace.nodes.len());

    // Track per-root readers, writers, and output membership across the trace.
    let mut is_output = vec![false; n_vals];
    for output in &trace.outputs {
        for v in core::iter::once(output.value).chain(output.grid) {
            let r = root(placements, v);
            if let Some(slot) = is_output.get_mut(r.0 as usize) {
                *slot = true;
            }
        }
    }
    // Also mark values touched by any Merge (already aliased to their merge root,
    // so checking `r_out == out` plus `writers[r_out].len() == 1` protects merges).
    let mut readers: Vec<Vec<u32>> = vec![Vec::new(); n_vals];
    let mut writers: Vec<Vec<u32>> = vec![Vec::new(); n_vals];
    let mut buf = Vec::new();
    for (at, node) in trace.nodes.iter().enumerate() {
        let at = at as u32;
        buf.clear();
        node.op.inputs(&mut buf);
        for &v in &buf {
            let r = root(placements, v);
            if let Some(list) = readers.get_mut(r.0 as usize) {
                list.push(at);
            }
        }
        buf.clear();
        node.op.outputs(&mut buf);
        for &v in &buf {
            let r = root(placements, v);
            if let Some(list) = writers.get_mut(r.0 as usize) {
                list.push(at);
            }
        }
    }

    let same_arena_rect = |placements: &[Placement], a: ValueId, b: ValueId| -> bool {
        match (placements.get(a.0 as usize), placements.get(b.0 as usize)) {
            (
                Some(Placement::Arena {
                    bytes: ab,
                    rows: ar,
                    width: aw,
                    dtype: ad,
                    ..
                }),
                Some(Placement::Arena {
                    bytes: bb,
                    rows: br,
                    width: bw,
                    dtype: bd,
                    ..
                }),
            ) => (ab, ar, aw, ad) == (bb, br, bw, bd),
            _ => false,
        }
    };

    for (at, node) in trace.nodes.iter().enumerate() {
        if cover_of[at].is_some() {
            continue;
        }
        let Some((out, over)) = node.op.over() else {
            continue;
        };
        let r_out = root(placements, out);
        if r_out != out || !placements[out.0 as usize].is_arena() {
            continue;
        }
        if writers[out.0 as usize].len() != 1 || writers[out.0 as usize][0] != at as u32 {
            continue;
        }
        let j = at as u32;
        let reg_j = conc.region_of(j);
        let ty = |v: ValueId| trace.values.get(v.0 as usize).map(|decl| &decl.ty);
        let dies = |src: ValueId| {
            let r_src = root(placements, src);
            let made_alike = || {
                let mut made = ClassSet::default();
                for &w in &writers[r_src.0 as usize] {
                    widen(&mut made, &classes.node_mask[w as usize]);
                }
                made == classes.node_mask[at]
            };
            let own = |v: &ValueId| root(placements, *v) != r_src || ty(*v) == ty(out);
            r_src != r_out
                && !is_output[r_src.0 as usize]
                && same_arena_rect(placements, r_src, r_out)
                && over.iter().all(own)
                && readers[r_src.0 as usize]
                    .iter()
                    .all(|&k| k <= j && conc.region_of(k) == reg_j)
                // (one no node writes is an input, landed once a fire)
                && !writers[r_src.0 as usize].is_empty()
                && writers[r_src.0 as usize]
                    .iter()
                    .all(|&w| w < j && conc.region_of(w) == reg_j)
                && (!by_clip[out.0 as usize] || made_alike())
        };
        let Some(&src) = over.iter().find(|&&src| dies(src)) else {
            continue;
        };
        let r_src = root(placements, src);
        placements[out.0 as usize] = Placement::Alias(r_src);
        let out_readers = core::mem::take(&mut readers[out.0 as usize]);
        let out_writers = core::mem::take(&mut writers[out.0 as usize]);
        readers[r_src.0 as usize].extend(out_readers);
        writers[r_src.0 as usize].extend(out_writers);
        is_output[r_src.0 as usize] |= is_output[out.0 as usize];
    }
}

/// Whether each value's rows lie clip by clip, by the rows its grid rules make
/// of each clip: a value counts those of the classes that make it alone, so two
/// classes' own rows may begin at one row, where rows of the fire's axes never
/// do. (A value of any other rows may be told so too; it is asked of voxels'.)
fn by_clip(trace: &Trace) -> Vec<bool> {
    fn held(trace: &Trace, by_clip: &[bool], id: ValueId) -> bool {
        match trace.values.get(id.0 as usize).map(|decl| &decl.def) {
            Some(Def::Merge(arms)) => arms.iter().any(|(arm, _)| held(trace, by_clip, *arm)),
            _ => by_clip.get(id.0 as usize) == Some(&true),
        }
    }
    let mut by_clip = vec![false; trace.values.len()];
    let (mut ins, mut outs) = (Vec::new(), Vec::new());
    for node in &trace.nodes {
        ins.clear();
        outs.clear();
        node.op.inputs(&mut ins);
        node.op.outputs(&mut outs);
        let of = |id: ValueId| held(trace, &by_clip, id);
        let laid = match &node.op {
            Operation::Conv(Conv::Grid { grid, rule, .. }) => !rule.keeps() || of(*grid),
            Operation::Conv(Conv::Windows { .. }) => true,
            Operation::Conv(op) => op.laid_on().is_some_and(of),
            _ => ins.iter().any(|&id| of(id)),
        };
        for &out in &outs {
            by_clip[out.0 as usize] = laid;
        }
    }
    (0..trace.values.len() as u32)
        .map(|id| held(trace, &by_clip, ValueId(id)))
        .collect()
}

/// [`by_clip`] of each column: of the values it holds, any.
fn by_clip_rooted(trace: &Trace, placements: &[Placement]) -> Vec<bool> {
    let mut rooted = by_clip(trace);
    for id in 0..rooted.len() as u32 {
        if rooted[id as usize] {
            rooted[root(placements, ValueId(id)).0 as usize] = true;
        }
    }
    rooted
}

fn share(
    placements: &mut [Placement],
    kind: Share,
    holds: ValueId,
    shares: ValueId,
) -> Result<(), Error> {
    let (h, s) = (root(placements, holds), root(placements, shares));
    if h == s {
        return Ok(());
    }
    let (Some(a), Some(b)) = (placements.get(h.0 as usize), placements.get(s.0 as usize)) else {
        return Err(Error::AliasOutside { holds, shares });
    };
    // A capturing lane's row written in place (a tensor-parallel group's
    // sum of the score row each rank holds a term of) stays that row: the
    // two are one row exactly when they are the same grain (`width`) of the
    // same dtype. Any other write in place through a value outside the
    // arena is refused below.
    if kind == Share::InPlace
        && let (
            Placement::Capture {
                width: aw,
                dtype: ad,
            },
            Placement::Capture {
                width: bw,
                dtype: bd,
            },
        ) = (a, b)
        && (aw, ad) == (bw, bd)
    {
        placements[s.0 as usize] = Placement::Alias(h);
        return Ok(());
    }
    if !a.is_arena() || !b.is_arena() {
        return match kind {
            Share::InPlace => Err(Error::AliasOutside { holds, shares }),
            Share::MergeArm => Ok(()),
        };
    }
    let same = match (a, b) {
        (
            Placement::Arena {
                bytes: ab,
                rows: ar,
                width: aw,
                dtype: ad,
                ..
            },
            Placement::Arena {
                bytes: bb,
                rows: br,
                width: bw,
                dtype: bd,
                ..
            },
        ) => (ab, ar, aw, ad) == (bb, br, bw, bd),
        _ => false,
    };
    if !same {
        return Err(Error::Mismatch {
            kind,
            holds: h,
            shares: s,
        });
    }
    placements[s.0 as usize] = Placement::Alias(h);
    Ok(())
}

pub(crate) fn root(placements: &[Placement], mut value: ValueId) -> ValueId {
    for _ in 0..=placements.len() {
        match placements.get(value.0 as usize) {
            Some(Placement::Alias(to)) => value = *to,
            _ => return value,
        }
    }
    panic!("a cycle of aliases through v{}", value.0)
}

fn flatten(placements: &mut [Placement]) {
    for id in 0..placements.len() {
        if let Placement::Alias(to) = placements[id] {
            placements[id] = Placement::Alias(root(placements, to));
        }
    }
}

/// Keeps a value a region reads and another wrote live to the end of the
/// region that reads it, where that region's ops may run more than once: over
/// each stretch of rows its classes lie in, where the class order puts another
/// class between two of them ([`Concurrency::over`]), or a routed segment over
/// its experts' passes. Every run reads the value, so an op after its reader
/// may not be seated on its bytes. Any other region runs once, an engine
/// refusing it more: what it reads dies at its reader.
///
/// Keeps, too, a value such a region leaves for a later one from the region's
/// start on: its next run writes every value of it again, one that died before
/// this was born among them, and their rows may differ in width.
fn outlive_the_region(trace: &Trace, conc: &Concurrency, spans: &mut [Option<Span>]) {
    let end = trace.nodes.len() as u32;
    let mut region_start: std::collections::BTreeMap<u32, u32> = std::collections::BTreeMap::new();
    for at in (0..end).rev() {
        region_start.insert(conc.region_of(at), at);
    }
    let mut region_end: std::collections::BTreeMap<u32, u32> = std::collections::BTreeMap::new();
    for at in 0..end {
        let slot = region_end.entry(conc.region_of(at)).or_insert(at);
        *slot = (*slot).max(at);
    }
    let mut passed: std::collections::BTreeSet<u32> = std::collections::BTreeSet::new();
    for (at, node) in trace.nodes.iter().enumerate() {
        if crate::region::is_router(node) {
            passed.insert(conc.region_of(at as u32) + 1);
        }
    }
    // (the region behind a router runs in its experts' passes too)
    let mut repeats = passed.clone();
    for (at, node) in trace.nodes.iter().enumerate() {
        let routed = matches!(
            node.op,
            Operation::Linear(
                poem_ir::Linear::MoeRoute { .. }
                    | poem_ir::Linear::IndexedMatmul { .. }
                    | poem_ir::Linear::WeightedSum { .. }
            )
        );
        let region = conc.region_of(at as u32);
        if routed || conc.parted.get(region as usize) == Some(&true) {
            repeats.insert(region);
        }
    }
    for span in spans.iter_mut().flatten() {
        if span.last >= end {
            continue;
        }
        let (born, read) = (conc.region_of(span.first), conc.region_of(span.last));
        if born != read
            && repeats.contains(&born)
            && let Some(&start) = region_start.get(&born)
        {
            span.first = span.first.min(start);
        }
        if born != read && repeats.contains(&read) {
            if let Some(&last) = region_end.get(&read) {
                span.last = span.last.max(last);
            }
        } else if passed.contains(&born)
            && let Some(&last) = region_end.get(&born)
        {
            span.last = span.last.max(last);
        }
    }
}

fn lives(
    trace: &Trace,
    placements: &[Placement],
    classes: &ClassTable,
) -> (Vec<Option<Span>>, Vec<ClassSet>) {
    let end = trace.nodes.len() as u32;
    let everywhere = ClassSet::of(0..classes.classes.len());
    let mut spans: Vec<Option<Span>> = vec![None; placements.len()];
    let mut live_in: Vec<ClassSet> = vec![ClassSet::default(); placements.len()];
    let mut touched: Vec<ValueId> = Vec::new();

    let cover_of = poem_ir::cover::cover_of_node(&trace.covers, trace.nodes.len());
    for (at, node) in trace.nodes.iter().enumerate() {
        let at = at as u32;
        let mask = &classes.node_mask[at as usize];
        touched.clear();
        node.op.inputs(&mut touched);
        node.op.outputs(&mut touched);
        if let Some(extra) = poem_ir::cover::implicit_runtime_input(trace, &node.op) {
            touched.push(extra);
        }
        if let Some(cid) = cover_of[at as usize] {
            let span = &trace.covers[cid.0 as usize].span;
            for value in &touched {
                touch(
                    placements,
                    &mut spans,
                    &mut live_in,
                    *value,
                    span.start,
                    mask,
                );
                touch(
                    placements,
                    &mut spans,
                    &mut live_in,
                    *value,
                    span.end - 1,
                    mask,
                );
            }
        } else {
            for value in &touched {
                touch(placements, &mut spans, &mut live_in, *value, at, mask);
            }
        }
    }

    // What a launch lands ahead of its node holds its slot from the launch.
    for (value, at) in crate::ahead::lands_ahead(trace) {
        let mask = &classes.node_mask[at as usize];
        touch(placements, &mut spans, &mut live_in, value, at, mask);
    }

    for output in &trace.outputs {
        for value in core::iter::once(output.value).chain(output.grid) {
            let root = root(placements, value);
            if !placements
                .get(root.0 as usize)
                .is_some_and(Placement::is_arena)
            {
                continue;
            }
            spans[root.0 as usize]
                .get_or_insert(Span {
                    first: 0,
                    last: end,
                })
                .last = end;
        }
    }

    for (id, decl) in trace.values.iter().enumerate() {
        let Def::Merge(arms) = &decl.def else {
            continue;
        };
        let fed = arms.iter().any(|(arm, _)| {
            matches!(
                trace.values.get(arm.0 as usize).map(|decl| &decl.def),
                Some(Def::Input(_))
            )
        });
        if !fed {
            continue;
        }
        let root = root(placements, ValueId(id as u32));
        if !placements
            .get(root.0 as usize)
            .is_some_and(Placement::is_arena)
        {
            continue;
        }
        spans[root.0 as usize]
            .get_or_insert(Span {
                first: 0,
                last: end,
            })
            .first = 0;
    }

    for (id, slot) in placements.iter().enumerate() {
        if slot.is_arena() {
            spans[id].get_or_insert(Span {
                first: 0,
                last: end,
            });
            if live_in[id].is_empty() {
                widen(&mut live_in[id], &everywhere);
            }
        }
    }
    (spans, live_in)
}

fn touch(
    placements: &[Placement],
    spans: &mut [Option<Span>],
    live_in: &mut [ClassSet],
    value: ValueId,
    at: u32,
    mask: &ClassSet,
) {
    let root = root(placements, value);
    if !placements
        .get(root.0 as usize)
        .is_some_and(Placement::is_arena)
    {
        return;
    }
    match &mut spans[root.0 as usize] {
        Some(span) => {
            span.first = span.first.min(at);
            span.last = span.last.max(at);
        }
        None => {
            spans[root.0 as usize] = Some(Span {
                first: at,
                last: at,
            })
        }
    }
    widen(&mut live_in[root.0 as usize], mask);
}

fn widen(set: &mut ClassSet, by: &ClassSet) {
    for class in by.iter() {
        set.insert(class);
    }
}

const BIND_ALIGN: u64 = 256;

fn align(bytes: u64) -> u64 {
    bytes.div_ceil(BIND_ALIGN) * BIND_ALIGN
}

/// The slots of each output written more than once under the same name, in the
/// order it was written: one plane, one emission after another. An output whose
/// emissions differ in shape, or share a slot, is left to its slots.
fn stacks(trace: &Trace, placements: &[Placement]) -> Vec<Vec<usize>> {
    let mut names: Vec<&str> = Vec::new();
    for output in &trace.outputs {
        if !names.contains(&output.name.as_str()) {
            names.push(&output.name);
        }
    }
    names
        .into_iter()
        .filter_map(|name| {
            let slots: Vec<usize> = trace
                .outputs
                .iter()
                .filter(|output| output.name == name)
                .map(|output| root(placements, output.value).0 as usize)
                .collect();
            let first = placements.get(*slots.first()?)?;
            let alike = slots.iter().enumerate().all(|(at, slot)| {
                placements.get(*slot).is_some_and(|placed| {
                    placed.is_arena() && pitch_and_bytes(placed) == pitch_and_bytes(first)
                }) && !slots[..at].contains(slot)
            });
            (slots.len() > 1 && alike).then_some(slots)
        })
        .collect()
}

fn pitch_and_bytes(slot: &Placement) -> Option<(RowExpr, u64, Dtype, u64)> {
    match slot {
        Placement::Arena {
            rows,
            width,
            dtype,
            bytes,
            ..
        } => Some((*rows, *width, *dtype, *bytes)),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn place(
    placements: &mut [Placement],
    cover_scratch: &mut [CoverScratchSlot],
    by_clip: &[bool],
    spans: &[Option<Span>],
    live_in: &[ClassSet],
    stacks: &[Vec<usize>],
    conc: &Concurrency,
    mode: Columns,
) -> u64 {
    let stacked = |id: usize| stacks.iter().any(|stack| stack.contains(&id));
    let mut order: Vec<(u64, Span, usize)> = placements
        .iter()
        .enumerate()
        .filter(|(id, slot)| slot.is_arena() && !stacked(*id))
        .map(|(id, slot)| {
            let span = spans[id].expect("`spans` answers every arena slot");
            (align(slot.bytes()), span, id)
        })
        .collect();
    let reads_out = |id: usize| {
        matches!(
            placements[id],
            Placement::Arena {
                rows: RowExpr::Readouts,
                ..
            }
        )
    };
    order.sort_by(|a, b| {
        reads_out(a.2)
            .cmp(&reads_out(b.2))
            .then(b.0.cmp(&a.0))
            .then(a.1.first.cmp(&b.1.first))
            .then(a.2.cmp(&b.2))
    });

    let mut columns: Vec<Column> = stacks
        .iter()
        .map(|stack| {
            let slot = align(placements[stack[0]].bytes());
            let mut column = Column {
                size: slot * stack.len() as u64,
                span: spans[stack[0]].expect("`spans` answers every arena slot"),
                classes: ClassSet::default(),
                members: Vec::with_capacity(stack.len()),
                scratch_slot: None,
            };
            for (layer, id) in stack.iter().enumerate() {
                let span = spans[*id].expect("`spans` answers every arena slot");
                column.span.first = column.span.first.min(span.first);
                column.span.last = column.span.last.max(span.last);
                widen(&mut column.classes, &live_in[*id]);
                column.members.push((*id, slot * layer as u64));
            }
            column
        })
        .collect();
    columns.extend(gather(placements, by_clip, live_in, &order, mode));
    // Add per-cover ephemeral scratch slots (sorted largest first so big
    // scratch allocations pack tightly and non-overlapping layers reuse offsets).
    let mut scratch_cols: Vec<Column> = cover_scratch
        .iter()
        .enumerate()
        .map(|(si, slot)| Column {
            size: align(slot.bytes),
            span: slot.span,
            classes: ClassSet::default(),
            members: Vec::new(),
            scratch_slot: Some(si),
        })
        .collect();
    scratch_cols.sort_by(|a, b| {
        b.size
            .cmp(&a.size)
            .then(a.span.first.cmp(&b.span.first))
            .then(a.scratch_slot.cmp(&b.scratch_slot))
    });
    columns.extend(scratch_cols);

    const BUCKET: u32 = 256;
    const MAX_BUCKETS_PER_SPAN: usize = 4;
    let mut placed: Vec<(u64, u64, Reach)> = Vec::with_capacity(columns.len());
    let mut seen_gen: Vec<u32> = Vec::with_capacity(columns.len());
    let mut stamp: u32 = 0;
    let mut buckets: Vec<Vec<usize>> = Vec::new();
    let mut wide: Vec<usize> = Vec::new();
    let mut blockers: Vec<(u64, u64)> = Vec::new();
    let mut bytes = 0u64;
    for column in &columns {
        let reach = conc.reach(column.span);
        let b0 = (column.span.first / BUCKET) as usize;
        let b1 = (column.span.last / BUCKET) as usize;
        blockers.clear();
        stamp = stamp.wrapping_add(1);
        if stamp == 0 {
            seen_gen.fill(0);
            stamp = 1;
        }
        if let Some(ps) = reach.peer_span {
            let pb0 = (ps.first / BUCKET) as usize;
            let pb1 = (ps.last / BUCKET) as usize;
            if b0 < buckets.len() {
                let end_b = b1.min(buckets.len() - 1);
                for bucket in &buckets[b0..=end_b] {
                    for &idx in bucket {
                        if seen_gen[idx] == stamp {
                            continue;
                        }
                        seen_gen[idx] = stamp;
                        let (at, size, ref live) = placed[idx];
                        if live.overlaps(&reach) {
                            blockers.push((at, at + size));
                        }
                    }
                }
            }
            if pb0 < buckets.len() {
                let end_pb = pb1.min(buckets.len() - 1);
                for bucket in &buckets[pb0..=end_pb] {
                    for &idx in bucket {
                        if seen_gen[idx] == stamp {
                            continue;
                        }
                        seen_gen[idx] = stamp;
                        let (at, size, ref live) = placed[idx];
                        if live.overlaps(&reach) {
                            blockers.push((at, at + size));
                        }
                    }
                }
            }
            for &idx in &wide {
                let (at, size, ref live) = placed[idx];
                if live.overlaps(&reach) {
                    blockers.push((at, at + size));
                }
            }
        } else {
            if b0 < buckets.len() {
                let end_b = b1.min(buckets.len() - 1);
                for bucket in &buckets[b0..=end_b] {
                    for &idx in bucket {
                        if seen_gen[idx] == stamp {
                            continue;
                        }
                        seen_gen[idx] = stamp;
                        let (at, size, ref live) = placed[idx];
                        if touching(live.span, reach.span) {
                            blockers.push((at, at + size));
                        }
                    }
                }
            }
            for &idx in &wide {
                let (at, size, ref live) = placed[idx];
                if touching(live.span, reach.span) {
                    blockers.push((at, at + size));
                }
            }
        }
        blockers.sort_unstable();
        let mut at = 0u64;
        for (from, to) in &blockers {
            if *from >= at + column.size {
                break;
            }
            at = at.max(*to);
        }
        if let Some(si) = column.scratch_slot {
            cover_scratch[si].offset = at;
        } else {
            for (id, within) in &column.members {
                let Placement::Arena { offset, .. } = &mut placements[*id] else {
                    unreachable!("only arena placements are gathered into columns")
                };
                *offset = at + within;
            }
        }
        let idx = placed.len();
        placed.push((at, column.size, reach));
        seen_gen.push(0);
        if b1.saturating_sub(b0) < MAX_BUCKETS_PER_SPAN {
            if b1 >= buckets.len() {
                buckets.resize_with(b1 + 1, Vec::new);
            }
            for bucket in &mut buckets[b0..=b1] {
                bucket.push(idx);
            }
        } else {
            wide.push(idx);
        }
        bytes = bytes.max(at + column.size);
    }
    bytes
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Columns {
    PerValue,
    Shared,
}

struct Column {
    size: u64,
    span: Span,
    classes: ClassSet,
    /// Each slot, and where it sits inside the column.
    members: Vec<(usize, u64)>,
    /// When `Some(si)`, this column places `cover_scratch[si]` rather than SSA values.
    scratch_slot: Option<usize>,
}

/// Joins the slots of classes apart in one column, each at its class's cut:
/// none whose rows lie clip by clip (`by_clip`), which are cut by no class.
fn gather(
    placements: &[Placement],
    by_clip: &[bool],
    live_in: &[ClassSet],
    order: &[(u64, Span, usize)],
    mode: Columns,
) -> Vec<Column> {
    let mut columns: Vec<Column> = Vec::with_capacity(order.len());
    let mut by_key: std::collections::HashMap<(RowExpr, u64, Dtype, u64), Vec<usize>> =
        std::collections::HashMap::new();
    for (size, span, id) in order {
        let pitch = pitch_of(&placements[*id], by_clip[*id]);
        let classes = &live_in[*id];
        let joined_idx = match (mode, pitch) {
            (Columns::Shared, Some(p)) if !classes.is_empty() => {
                by_key.get(&(p.0, p.1, p.2, *size)).and_then(|indices| {
                    indices.iter().copied().find(|&cidx| {
                        let column = &columns[cidx];
                        touching(column.span, *span) && column.classes.disjoint(classes)
                    })
                })
            }
            _ => None,
        };
        match joined_idx {
            Some(cidx) => {
                let column = &mut columns[cidx];
                column.span.first = column.span.first.min(span.first);
                column.span.last = column.span.last.max(span.last);
                widen(&mut column.classes, classes);
                column.members.push((*id, 0));
            }
            None => {
                let cidx = columns.len();
                columns.push(Column {
                    size: *size,
                    span: *span,
                    classes: classes.clone(),
                    members: vec![(*id, 0)],
                    scratch_slot: None,
                });
                if mode == Columns::Shared
                    && let Some(p) = pitch
                {
                    by_key.entry((p.0, p.1, p.2, *size)).or_default().push(cidx);
                }
            }
        }
    }
    columns
}

fn pitch_of(slot: &Placement, by_clip: bool) -> Option<(RowExpr, u64, Dtype)> {
    match slot {
        Placement::Arena {
            rows, width, dtype, ..
        } if rows.cut_per_class() && !(by_clip && matches!(rows, RowExpr::Voxels(..))) => {
            Some((*rows, *width, *dtype))
        }
        _ => None,
    }
}

fn touching(a: Span, b: Span) -> bool {
    a.first <= b.last && b.first <= a.last
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture::{Build, fact};
    use crate::region;
    use poem_ir::{Guard, resolve_classes};

    fn budget() -> Budgets {
        Budgets::of(crate::Budget::new(4, 16))
    }

    #[test]
    fn arena_every_case() {
        the_row_algebra_sizes_every_dim_at_its_ceiling();
        a_symbolic_width_is_refused_and_names_the_value();
        a_merge_of_two_sizes_is_refused_rather_than_carved();
        a_capture_row_is_written_in_place_only_through_itself();
        a_fire_read_out_whole_fits_the_readout_plane_at_its_bucket();
        a_value_outlives_its_reader_only_in_a_region_that_repeats();
    }

    /// A region whose classes the order keeps side by side runs once, and what
    /// it reads dies at its reader; one another class parts runs over each
    /// stretch, so what it reads lasts to its end.
    fn a_value_outlives_its_reader_only_in_a_region_that_repeats() {
        let mut b = Build::new();
        let x = b.input(8);
        let both = b.op(x, 8, Guard::Always);
        let one = b.op(both, 8, fact(0));
        let one = b.op(one, 8, fact(0));
        let other = b.op(x, 8, !fact(0));
        let joined = b.merge(&[(one, fact(0)), (other, !fact(0))], 8);
        let after = b.op(joined, 8, Guard::Always);
        let after = b.op(after, 8, Guard::Always);
        b.out(after);

        let classes = resolve_classes(&b.trace).expect("resolves");
        let regions = region::coalesce(&b.trace, &classes).expect("the fixture coalesces");
        // (each value a column of its own: laid over one another, a column
        // lasts as long as the last of its values)
        let conc = Concurrency::sequential(&regions, b.trace.nodes.len()).over(Vec::new(), false);
        let last = |conc: &Concurrency, v: ValueId| {
            let map = carve(&b.trace, &budget(), &classes, conc).expect("it carves");
            map.spans[map.root(v).0 as usize].expect("a slot").last
        };
        assert_eq!((last(&conc, both), last(&conc, joined)), (1, 4));
        let end = regions.len() - 1;
        let conc = conc.over((0..=end).map(|region| region == end).collect(), false);
        assert_eq!((last(&conc, both), last(&conc, joined)), (1, 5));
    }

    /// A fire whose every row is read out (a drafter's verify) launches at
    /// the bucket over its rows, its readouts with it: the plane holds that
    /// bucket. One lane drafting five rows a lane fires five rows, launched
    /// at six.
    fn a_fire_read_out_whole_fits_the_readout_plane_at_its_bucket() {
        let mut one = crate::Budget::new(1, 64);
        one.readouts_per_lane = 5;
        one.buckets = vec![1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64];
        assert_eq!(readouts_ceiling(&one), 6);
        // Readouts on a bucket, or past the fire's tokens, are as they were.
        one.readouts_per_lane = 4;
        assert_eq!(readouts_ceiling(&one), 4);
        one.max_lanes = 16;
        one.readouts_per_lane = 5;
        assert_eq!(readouts_ceiling(&one), 64);
        // No buckets stated: the lanes' readouts alone.
        let mut bare = crate::Budget::new(1, 64);
        bare.readouts_per_lane = 5;
        assert_eq!(readouts_ceiling(&bare), 5);
        // A rung under the bucket the load's readouts launch at.
        let mut sparse = crate::Budget::new(4, 64);
        sparse.buckets = vec![64];
        assert_eq!(readouts_ceiling(&sparse), 64);
        assert_eq!(readouts_ceiling(&sparse.rung(32, 32)), 32);
    }

    /// A write in place through a capturing lane's row is that row (an
    /// all-reduce of the score row the ranks each hold a term of), and only
    /// that: through the other grain's row, through an arena rectangle or
    /// from one, or through any other value outside the arena, it is
    /// refused as before.
    fn a_capture_row_is_written_in_place_only_through_itself() {
        let keys = Placement::Capture {
            width: Dim::ContextTimes(1),
            dtype: Dtype::F32,
        };
        let pages = Placement::Capture {
            width: Dim::ContextPages,
            dtype: Dtype::F32,
        };
        let rect = Placement::Arena {
            offset: 0,
            bytes: 64,
            rows: RowExpr::of(Dim::Lanes),
            width: 4,
            dtype: Dtype::F32,
        };
        let (v0, v1) = (ValueId(0), ValueId(1));

        let mut same = vec![keys.clone(), keys.clone()];
        assert_eq!(share(&mut same, Share::InPlace, v0, v1), Ok(()));
        assert_eq!(same[1], Placement::Alias(v0), "the reduced row is the row");

        let refused = |holds: Placement, shares: Placement| {
            let mut placements = vec![holds, shares];
            assert_eq!(
                share(&mut placements, Share::InPlace, v0, v1),
                Err(Error::AliasOutside {
                    holds: v0,
                    shares: v1
                }),
                "{placements:?}"
            );
        };
        refused(keys.clone(), pages.clone());
        refused(pages, keys.clone());
        refused(keys.clone(), rect.clone());
        refused(rect.clone(), keys);
        refused(rect, Placement::Runtime(poem_ir::RuntimeInput::Tokens));
        let mut other = vec![
            Placement::Capture {
                width: Dim::ContextTimes(1),
                dtype: Dtype::F32,
            },
            Placement::Capture {
                width: Dim::ContextTimes(1),
                dtype: Dtype::Bf16,
            },
        ];
        assert_eq!(
            share(&mut other, Share::InPlace, v0, v1),
            Err(Error::AliasOutside {
                holds: v0,
                shares: v1
            }),
            "a row of another dtype is another row"
        );
    }

    fn the_row_algebra_sizes_every_dim_at_its_ceiling() {
        let b = Budgets::of(crate::Budget::new(4, 16));
        assert_eq!(RowExpr::of(Dim::Tokens).max(&b), 16);
        assert_eq!(RowExpr::of(Dim::TokensTimes(3)).max(&b), 48);
        assert_eq!(RowExpr::of(Dim::Lanes).max(&b), 4);
        assert_eq!(RowExpr::of(Dim::LanesPlus(1)).max(&b), 5);
        assert_eq!(RowExpr::of(Dim::Const(7)).max(&b), 7);
        assert_eq!(RowExpr::of(Dim::Tokens).at(FireRows::text_only(3, 2)), 3);
        assert_eq!(
            RowExpr::of(Dim::LanesPlus(1)).at(FireRows::text_only(3, 2)),
            3
        );
    }

    fn a_symbolic_width_is_refused_and_names_the_value() {
        let mut b = Build::new();
        let x = b.input(8);
        let node = b.trace.nodes.len() as u32;
        let y = b.value(
            Def::Op(node),
            Ty::Tensor {
                shape: vec![Dim::Tokens, Dim::Lanes],
                dtype: Dtype::Bf16,
            },
        );
        b.trace.nodes.push(poem_ir::Node {
            op: poem_ir::ops::Elemwise::Cast { x, y }.into(),
            guard: Guard::Always,
        });
        b.out(y);

        let classes = resolve_classes(&b.trace).expect("resolves");
        let regions = region::coalesce(&b.trace, &classes).expect("the fixture coalesces");
        let conc = Concurrency::sequential(&regions, b.trace.nodes.len());
        assert_eq!(
            carve(&b.trace, &budget(), &classes, &conc),
            Err(Error::Unrectangled {
                value: y,
                why: Unrectangled::SymbolicWidth,
            }),
        );
    }

    fn a_merge_of_two_sizes_is_refused_rather_than_carved() {
        let mut b = Build::new();
        let x = b.input(8);
        let d = b.op(x, 8, fact(0));
        let p = b.op(x, 4, !fact(0));
        let o = b.merge(&[(d, fact(0)), (p, !fact(0))], 8);
        b.out(o);

        let classes = resolve_classes(&b.trace).expect("resolves");
        let regions = region::coalesce(&b.trace, &classes).expect("the fixture coalesces");
        let conc = Concurrency::sequential(&regions, b.trace.nodes.len());
        assert_eq!(
            carve(&b.trace, &budget(), &classes, &conc),
            Err(Error::Mismatch {
                kind: Share::MergeArm,
                holds: o,
                shares: p,
            }),
        );
    }

    #[test]
    fn cover_elides_internal_intermediates_enforces_alias_intersection_and_stays_atomic() {
        use poem_ir::{Binding, Cover, Elemwise, ExecCapability, Realization, RealizeGuard};

        let mut b = Build::new();
        let x = b.input(64);
        let y = b.op(x, 64, Guard::Always); // node 0: produces arena tensor y
        let z = b.value(Def::Op(1), crate::fixture::act(64));
        b.trace.nodes.push(poem_ir::Node {
            op: Elemwise::Rope {
                q: y,
                k: None,
                positions: x,
                head_dim: 64,
                theta: 10000.0,
                turn: poem_ir::Turn::Full { interleaved: false },
                freqs: None,
                q_out: z,
                k_out: None,
            }
            .into(),
            guard: Guard::Always,
        }); // node 1: aliases (z, y)
        let out = b.op(z, 64, Guard::Always); // node 2: consumes z -> out
        b.out(out);

        // Baseline without covers: z aliases y, y is in Arena, out is in Arena.
        let classes = resolve_classes(&b.trace).expect("resolves");
        let regions = region::coalesce(&b.trace, &classes).expect("coalesces");
        let conc = Concurrency::sequential(&regions, b.trace.nodes.len());
        let plain = carve(&b.trace, &budget(), &classes, &conc).expect("plain carves");
        assert!(matches!(
            plain.placements[z.0 as usize],
            Placement::Alias(_)
        ));

        // Add an unconditional Cover over 1..3 (ResidualAdd + Rmsnorm) whose
        // realization forbids aliasing (aliases: []) and does not export z.
        b.trace.covers.push(Cover {
            span: 1..3,
            children: vec![],
            ins: vec![x, y],
            outs: vec![out],
            candidates: vec![Realization {
                guard: RealizeGuard::Unconditional,
                mode: ExecCapability::CaptureSafe,
                binding: Binding::SynthRegion(0x9999),
                may_decline: false,
                scratch: Default::default(),
                aliases: vec![],
                layout_reqs: vec![],
                synth: None,
                call: None,
                cost_us: 1.5,
            }],
        });

        // 1. Region coalescing never breaks inside Cover::span even when a break
        // is requested at node 2.
        let forced_breaks: std::collections::BTreeSet<u32> = [2u32].into_iter().collect();
        let covered_regions =
            region::coalesce_breaking(&b.trace, &classes, &forced_breaks).expect("coalesces");
        assert!(
            covered_regions
                .iter()
                .any(|r| r.nodes.start <= 1 && r.nodes.end >= 3),
            "cover 1..3 must remain inside one region: {covered_regions:?}"
        );

        // 2. Arena elides internal intermediate z (0 bytes) and does NOT fold z into y.
        let covered_conc = Concurrency::sequential(&covered_regions, b.trace.nodes.len());
        let covered = carve(&b.trace, &budget(), &classes, &covered_conc).expect("covered carves");
        assert_eq!(covered.placements[z.0 as usize], Placement::Elided);
        assert_eq!(covered.placements[z.0 as usize].bytes(), 0);
        assert!(covered.placements[out.0 as usize].bytes() > 0);
    }

    #[test]
    fn dual_arena_carves_bucket_scoped_cover_scratch_and_reuses_across_layers() {
        use poem_ir::{Binding, BindingId, Cover, ExecCapability, Realization, RealizeGuard};
        let mut b = Build::new();
        let inp = b.input(64);
        let x = b.op(inp, 64, Guard::Always);
        let y = b.op(x, 64, Guard::Always);
        let z = b.op(y, 64, Guard::Always);
        b.out(z);

        // Two sequential non-overlapping covers (node 1 and node 2), each with
        // decode arm (1..=64 -> 4 KiB) and prefill arm (65.. -> 1 MiB).
        for (ci, (in_v, out_v)) in [(x, y), (y, z)].into_iter().enumerate() {
            let n = (ci + 1) as u32;
            b.trace.covers.push(Cover {
                span: n..(n + 1),
                children: vec![],
                ins: vec![in_v],
                outs: vec![out_v],
                candidates: vec![
                    Realization {
                        guard: RealizeGuard::BucketRange {
                            min_rows: 1,
                            max_rows: Some(64),
                        },
                        mode: ExecCapability::CaptureSafe,
                        binding: Binding::Pack(BindingId(0)),
                        may_decline: false,
                        scratch: poem_ir::ScratchSpec {
                            ephemeral_bytes: 4096,
                            ..Default::default()
                        },
                        aliases: vec![],
                        layout_reqs: vec![],
                        synth: None,
                        call: None,
                        cost_us: 1.0,
                    },
                    Realization {
                        guard: RealizeGuard::BucketRange {
                            min_rows: 65,
                            max_rows: None,
                        },
                        mode: ExecCapability::CaptureSafe,
                        binding: Binding::Pack(BindingId(1)),
                        may_decline: false,
                        scratch: poem_ir::ScratchSpec {
                            ephemeral_bytes: 1024 * 1024,
                            ..Default::default()
                        },
                        aliases: vec![],
                        layout_reqs: vec![],
                        synth: None,
                        call: None,
                        cost_us: 4.0,
                    },
                ],
            });
        }

        let classes = resolve_classes(&b.trace).expect("classes");
        let regions = region::coalesce(&b.trace, &classes).expect("regions");
        let conc = Concurrency::sequential(&regions, b.trace.nodes.len());

        // Full prefill arena (max_tokens = 256): allocates 1 MiB scratch, reused across both covers!
        let mut prefill_budget = budget();
        prefill_budget.tokens.max_tokens = 256;
        let full = carve(&b.trace, &prefill_budget, &classes, &conc).expect("full");
        let s0 = full.cover_scratch(CoverId(0)).expect("cover 0 scratch");
        let s1 = full.cover_scratch(CoverId(1)).expect("cover 1 scratch");
        assert_eq!(s0.bytes, 1024 * 1024);
        assert_eq!(s1.bytes, 1024 * 1024);
        assert_eq!(
            s0.offset, s1.offset,
            "non-overlapping covers must reuse Arena scratch"
        );

        // Decode-only arena (max_tokens = 64): skips the 1 MiB prefill arm completely!
        let mut decode_budget = budget();
        decode_budget.tokens.max_tokens = 64;
        decode_budget.tokens.max_lanes = 64;
        decode_budget.tokens.buckets.retain(|&b| b <= 64);
        let narrow = carve(&b.trace, &decode_budget, &classes, &conc).expect("narrow");
        let d0 = narrow
            .cover_scratch(CoverId(0))
            .expect("decode cover 0 scratch");
        let d1 = narrow
            .cover_scratch(CoverId(1))
            .expect("decode cover 1 scratch");
        assert_eq!(d0.bytes, 4096);
        assert_eq!(d1.bytes, 4096);
        assert_eq!(d0.offset, d1.offset);
        assert!(
            narrow.bytes < 1024 * 1024,
            "decode arena must not allocate prefill scratch"
        );
    }
}
