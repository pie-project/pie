//! A poem trace's forward on the host, one row at a time: what a rank of
//! a group computes, the collectives among ranks run through an in-memory
//! [`Exchange`]. It serves one lane a step and holds its keys and values by
//! position; it runs the ops a plain MoE trunk is written in (embedding,
//! norms, products, rotary, paged attention and its score capture over its
//! own lane, routed experts, an expert-parallel dispatch and combine, a
//! tensor-parallel sum and gather) and refuses the rest.
//!
//! A stream step ([`Forward::stream`]) runs several lanes at once, each its own
//! request word: a diffusion transformer's denoise, its lanes attending each other.
//!
//! Each value is f32 on the host, rounded to bf16 or f16 where the trace
//! types it so (an [`Forward::exact`] forward keeps it f32). A row's result depends only on that row (and, in attention, on its
//! lane's earlier rows), never on which other rows a step or a rank holds:
//! one rank holding every expert and `N` ranks holding a part each answer
//! the same bits, which is what [`Forward`] is for.
//!
//! A tensor-parallel rank holds its share of each weight the trace cuts, as
//! the import reads it (each segment's part along the cut axis, a group of
//! ranks in a row holding a part alike); a sum adds the ranks' terms in rank
//! order and a gather lays their shares of each row side by side.
//!
//! A dispatch follows `Collective::Dispatch`: every rank's tokens, `T` the
//! most any rank brings, land on the ranks holding their routes (by the
//! engine's uniform placement, a replica picked by source rank, token and
//! route), `ep * T` rows in source rank then token order, padded with NaN
//! rows whose routes are -1. A combine sends each landed route's row back
//! to its token; a route nothing returns stays NaN.

use std::sync::Arc;

use engine::placement::Placement;
use poem_ir::check::classes::{ClassTable, fact_width, resolve_classes};
use poem_ir::{
    Attn, Binding, Collective, Def, Dim, Dtype, Elemwise, Gather, GeomKind, Guard, Linear,
    Operands, Operation, RegionRead, RuntimeInput, Split, TapKind, Trace, Turn, Ty, ValueId,
};
use poem_loop::skeleton::round_f16;

pub use crate::exchange::{Exchange, MeshComm, P2pPayload, Post};
pub use stream::{Captured, Fire, StreamLane, StreamStep};

mod latent;
mod par;
mod pictures;
mod recurrent;
mod routes;
mod sampling;
mod stream;

/// A value as the forward holds it: rows of `width` elements.
#[derive(Clone, Debug)]
enum Held {
    Floats {
        rows: usize,
        width: usize,
        /// Shared: a run's values start as the weights' (a clone is a pointer, not a copy).
        v: std::sync::Arc<Vec<f32>>,
    },
    Ints {
        rows: usize,
        width: usize,
        v: Vec<i32>,
    },
    /// A plan or a cache handle: read by nothing here.
    Opaque,
}

/// A float value's view.
struct Rows<'a> {
    rows: usize,
    width: usize,
    v: &'a [f32],
}

/// What a row of paged attention reads beyond its causal keys: the last
/// `window` keys alone, and a relative bias table (`[rows, heads * extent]`)
/// with its extent and log scale.
struct Reach {
    window: Option<usize>,
    /// Whether a row reads the keys its lane's mask admits alone, where it
    /// states one.
    masked: bool,
    /// Every key of the lane, past the row's position too (an encoder's attention).
    both: bool,
    /// Of those past the row's position, how many it reads (None: every one).
    ahead: Option<usize>,
    rel: Option<(Vec<f32>, poem_ir::Relative)>,
    /// Each row's first key, where stated.
    floor: Option<Vec<i32>>,
    /// Each row's last key outright, behind its own or past it (below 0: its
    /// own), where stated.
    ceiling: Option<Vec<i32>>,
}

impl<'a> Rows<'a> {
    fn row(&self, r: usize) -> &'a [f32] {
        &self.v[r * self.width..(r + 1) * self.width]
    }
}

/// An int value's view.
struct Ints<'a> {
    rows: usize,
    width: usize,
    v: &'a [i32],
}

impl<'a> Ints<'a> {
    fn row(&self, r: usize) -> &'a [i32] {
        &self.v[r * self.width..(r + 1) * self.width]
    }
}

/// One lane's keys and values for one cache, by position.
#[derive(Default)]
struct Lane {
    k: Kept<Row>,
    v: Kept<Row>,
    /// A recurrent op's state: a causal conv's last rows, oldest first, or
    /// what a mixer carries, laid as its cache states it.
    hist: Vec<f32>,
    /// The rows a pool is gathered from: what each brings and its score.
    raw: Kept<(Row, Row)>,
    /// A pool's closed entries.
    pool: Kept<Row>,
}

/// A row a cache keeps, held once by the forward that made it and by every
/// page it lies in ([`Page`]).
type Row = Arc<[f32]>;

/// Rows by position, or by entry; none where nothing was kept.
type Kept<T> = Vec<Option<T>>;

/// What one page of a sequence holds of one cache.
#[derive(Clone, Debug, Default)]
struct PageRows {
    k: Kept<Row>,
    v: Kept<Row>,
    raw: Kept<(Row, Row)>,
    /// The entries that close at its positions.
    pool: Kept<Row>,
}

/// One page of a sequence: of each cache row the rows it keeps at the page's
/// positions, shared with the forward they came from ([`Forward::page`]).
#[derive(Clone, Debug, Default)]
pub struct Page(Vec<PageRows>);

/// The entries of a pool of one every `ratio` positions that close in the
/// `tokens` positions from `base`.
fn closing(base: usize, tokens: usize, ratio: usize) -> std::ops::Range<usize> {
    base / ratio..(base + tokens) / ratio
}

impl Page {
    /// Its keys and values as one page of `page_size` rows in the canonical
    /// [`state::ShardLayout`] byte format used by `Shard -> Pool -> Shard`
    /// resharding (`PageAxisOrder::Nhd`/`Hnd`, dense f32 or bf16).
    #[must_use]
    pub fn to_bytes(&self, page_size: u32, layout: &state::ShardLayout) -> Vec<u8> {
        let mut sorted = layout.layers.clone();
        sorted.sort_by_key(|l| l.layer);
        let page_tokens = page_size as usize;
        let mut out = Vec::new();
        for layer in &sorted {
            let Some(lane) = self.0.get(layer.layer as usize) else {
                continue;
            };
            let dtype_bits = match layer.encoding {
                state::ElementEncoding::Dense { dtype_bits } => dtype_bits,
                state::ElementEncoding::BlockScaled(_) => 16,
            };
            let push_val = |dst: &mut Vec<u8>, val: f32| match dtype_bits {
                32 => dst.extend_from_slice(&val.to_le_bytes()),
                _ => {
                    let b = (bf16(val).to_bits() >> 16) as u16;
                    dst.extend_from_slice(&b.to_le_bytes());
                }
            };
            match layer.kind {
                // (a record's, no page's: [`Forward::take_state`])
                state::LayerKind::Recurrent { .. } => {}
                state::LayerKind::FullKv
                | state::LayerKind::WindowedKv { .. }
                | state::LayerKind::Latent { .. } => {
                    let planes = layer.planes as usize;
                    let heads = layer.heads.local_heads() as usize;
                    let hd = layer.head_dim as usize;
                    for plane in 0..planes {
                        let src_plane = if plane == 0 { &lane.k } else { &lane.v };
                        match layer.axis_order {
                            state::PageAxisOrder::Nhd => {
                                for tok in 0..page_tokens {
                                    let row = src_plane.get(tok).and_then(Option::as_deref);
                                    for h in 0..heads {
                                        for d in 0..hd {
                                            let idx = h * hd + d;
                                            let v = row
                                                .and_then(|r| r.get(idx))
                                                .copied()
                                                .unwrap_or(0.0);
                                            push_val(&mut out, v);
                                        }
                                    }
                                }
                            }
                            state::PageAxisOrder::Hnd => {
                                for h in 0..heads {
                                    for tok in 0..page_tokens {
                                        let row = src_plane.get(tok).and_then(Option::as_deref);
                                        for d in 0..hd {
                                            let idx = h * hd + d;
                                            let v = row
                                                .and_then(|r| r.get(idx))
                                                .copied()
                                                .unwrap_or(0.0);
                                            push_val(&mut out, v);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        out
    }

    /// The page of `page_size` rows whose keys and values `bytes` holds, as
    /// [`Self::to_bytes`] encodes them.
    #[must_use]
    pub fn from_bytes(page_size: u32, layout: &state::ShardLayout, bytes: &[u8]) -> Page {
        let mut sorted = layout.layers.clone();
        sorted.sort_by_key(|l| l.layer);
        let page_tokens = page_size as usize;
        let caches = sorted.last().map_or(0, |l| l.layer as usize + 1);
        let mut page = Page(vec![PageRows::default(); caches]);
        let mut cursor = 0usize;
        for layer in &sorted {
            let dtype_bits = match layer.encoding {
                state::ElementEncoding::Dense { dtype_bits } => dtype_bits,
                state::ElementEncoding::BlockScaled(_) => 16,
            };
            let elem_bytes = (dtype_bits / 8).max(1) as usize;
            let mut read_val = || -> f32 {
                let slice = bytes.get(cursor..cursor + elem_bytes);
                cursor += elem_bytes;
                match slice {
                    Some(&[a, b, c, d]) => f32::from_le_bytes([a, b, c, d]),
                    Some(&[a, b]) => f32::from_bits(u32::from(u16::from_le_bytes([a, b])) << 16),
                    _ => 0.0,
                }
            };
            if matches!(layer.kind, state::LayerKind::Recurrent { .. }) {
                continue;
            }
            let (heads, hd) = (layer.heads.local_heads() as usize, layer.head_dim as usize);
            let mut planes = Vec::new();
            for _ in 0..layer.planes {
                let mut rows = vec![vec![0.0f32; heads * hd]; page_tokens];
                match layer.axis_order {
                    state::PageAxisOrder::Nhd => {
                        for v in rows.iter_mut().flatten() {
                            *v = read_val();
                        }
                    }
                    state::PageAxisOrder::Hnd => {
                        for h in 0..heads {
                            for row in &mut rows {
                                for v in &mut row[h * hd..(h + 1) * hd] {
                                    *v = read_val();
                                }
                            }
                        }
                    }
                }
                planes.push(
                    (rows.into_iter().map(|row| Some(Row::from(row)))).collect::<Kept<Row>>(),
                );
            }
            let held = &mut page.0[layer.layer as usize];
            let mut planes = planes.into_iter();
            held.k = planes.next().unwrap_or_default();
            // (one plane is read as both)
            held.v = planes.next().unwrap_or_else(|| held.k.clone());
        }
        page
    }
}

/// `rows` of `kept`, as far as it goes.
fn part<T: Clone>(kept: &Kept<T>, rows: std::ops::Range<usize>) -> Kept<T> {
    let end = rows.end.min(kept.len());
    kept.get(rows.start..end).unwrap_or_default().to_vec()
}

/// Lays `part` in `kept` from `at` on.
fn lay<T: Clone>(kept: &mut Kept<T>, at: usize, part: &Kept<T>) {
    if kept.len() < at + part.len() && !part.is_empty() {
        kept.resize_with(at + part.len(), || None);
    }
    for (held, row) in kept.iter_mut().skip(at).zip(part) {
        held.clone_from(row);
    }
}

/// The values each node is the last to read, through the merges they are an
/// arm of: what a run holds no longer once past it. An output's are read to
/// the end, and stand under none.
fn last_reads(trace: &Trace) -> Vec<Vec<ValueId>> {
    fn read(trace: &Trace, last: &mut [usize], id: ValueId, at: usize) {
        if last[id.0 as usize] < at {
            last[id.0 as usize] = at;
            if let Def::Merge(arms) = &trace.values[id.0 as usize].def {
                for &(arm, _) in arms {
                    read(trace, last, arm, at);
                }
            }
        }
    }
    // (one nothing reads ends where it is made)
    let mut last: Vec<usize> = (trace.values.iter())
        .map(|decl| match decl.def {
            Def::Op(node) => node as usize,
            _ => 0,
        })
        .collect();
    let mut ins = Vec::new();
    let mut aliases = Vec::new();
    for (at, node) in trace.nodes.iter().enumerate() {
        ins.clear();
        node.op.inputs(&mut ins);
        aliases.clear();
        node.op.aliases(&mut aliases);
        for id in ins.drain(..).chain(aliases.drain(..).map(|(_, into)| into)) {
            read(trace, &mut last, id, at);
        }
    }
    for output in &trace.outputs {
        read(trace, &mut last, output.value, usize::MAX);
    }
    let mut ends = vec![Vec::new(); trace.nodes.len()];
    for (id, (decl, last)) in trace.values.iter().zip(last).enumerate() {
        if matches!(decl.def, Def::Op(_) | Def::Merge(_))
            && let Some(ends) = ends.get_mut(last)
        {
            ends.push(ValueId(id as u32));
        }
    }
    ends
}

/// What the class of each word needs of a trace, as every engine fires it: a
/// node whose guard holds for a word, and that nothing the word writes is made
/// from, may read what no node of that word makes.
struct Needs(Option<ClassTable>);

/// A word a lane runs under, and its class where the trace resolves into any.
#[derive(Clone, Copy)]
struct Word {
    word: u64,
    class: Option<usize>,
}

impl Needs {
    /// (a trace no plan is made of runs by its guards alone)
    fn of(trace: &Trace) -> Needs {
        const PLANNED: usize = 20;
        let planned = fact_width(trace) <= PLANNED;
        Needs(planned.then(|| resolve_classes(trace).ok()).flatten())
    }

    fn word(&self, word: u64) -> Word {
        let class = (self.0.as_ref()).and_then(|table| table.class_of(word & table.mask));
        Word { word, class }
    }

    /// Whether `of` runs node `at`, under `guard`.
    fn runs(&self, at: usize, guard: &Guard, of: Word) -> bool {
        let needed = |(table, class): (&ClassTable, usize)| {
            (table.node_mask.get(at)).is_some_and(|classes| classes.contains(class))
        };
        guard.holds(of.word) && self.0.as_ref().zip(of.class).is_none_or(needed)
    }

    /// Whether `of` takes merge `merge` from its arm `arm`, under `guard`.
    fn takes(&self, merge: ValueId, arm: usize, guard: &Guard, of: Word) -> bool {
        let taken = |(table, class): (&ClassTable, usize)| {
            let arms = table.arms_of(merge).and_then(|arms| arms.get(class));
            arms.is_none_or(|&taken| taken.map(usize::from) == Some(arm))
        };
        guard.holds(of.word) && self.0.as_ref().zip(of.class).is_none_or(taken)
    }
}

/// The bytes one fire of `compiled` under `budgets` holds on the host as
/// this forward runs it, at its widest node: every value a node of any class
/// makes (and every merge), held to the last node that reads it, beside the
/// inputs and the whole numbers, held until the fire ends; each element four
/// bytes (an `f32`, or an `i32`), at the fire's ceilings. A stream step
/// holds the values of each word its lanes run at once, so every class's
/// values count. A width the context sizes counts at `context`
/// rows of `page_size`-row pages. Weights are shared, so they are not
/// counted.
#[must_use]
pub fn held_bytes(
    trace: &Trace,
    compiled: &poem_compiler::CompiledModel,
    budgets: &poem_compiler::Budgets,
    context: u32,
    page_size: u32,
) -> u64 {
    let table = &compiled.classes;
    let fire = poem_compiler::FireRows::ceilings(budgets);
    let rows = poem_compiler::arena::value_rows(trace, table, &compiled.voxel_growth);
    let made = |decl: &poem_ir::ValueDecl| match &decl.def {
        Def::Op(node) => {
            (table.node_mask.get(*node as usize)).is_none_or(|set| set.iter().next().is_some())
        }
        Def::Input(_) | Def::Merge(_) => true,
        _ => false,
    };
    let bytes: Vec<u64> = (trace.values.iter().zip(rows))
        .map(|(decl, rows)| {
            let (Some(rows), Ty::Tensor { shape, .. }) = (rows, &decl.ty) else {
                return 0;
            };
            if !made(decl) {
                return 0;
            }
            let width: u64 = (shape.iter().skip(1))
                .map(|dim| match *dim {
                    Dim::Const(n) => n,
                    Dim::ContextTimes(k) => u64::from(context).saturating_mul(u64::from(k)),
                    Dim::ContextPages => u64::from(context.div_ceil(page_size.max(1))),
                    other => poem_compiler::RowExpr::of(other).at(fire),
                })
                .fold(1u64, u64::saturating_mul);
            rows.at(fire).saturating_mul(width).saturating_mul(4)
        })
        .collect();
    let lets_go = |decl: &poem_ir::ValueDecl| {
        matches!(decl.def, Def::Op(_) | Def::Merge(_))
            && !matches!(&decl.ty, Ty::Tensor { dtype, .. } if *dtype == Dtype::I32)
    };
    let mut held = (trace.values.iter().zip(&bytes))
        .filter(|(decl, _)| !lets_go(decl))
        .fold(0u64, |sum, (_, &bytes)| sum.saturating_add(bytes));
    // What each node makes: its own values, and the merges whose last arm it is.
    let mut makes: Vec<Vec<usize>> = vec![Vec::new(); trace.nodes.len()];
    let mut born = vec![0usize; trace.values.len()];
    for (id, decl) in trace.values.iter().enumerate() {
        born[id] = match &decl.def {
            Def::Op(node) => *node as usize,
            Def::Merge(arms) => (arms.iter().map(|(arm, _)| born[arm.0 as usize]))
                .max()
                .unwrap_or(0),
            _ => 0,
        };
        if lets_go(decl)
            && let Some(makes) = makes.get_mut(born[id])
        {
            makes.push(id);
        }
    }
    let mut most = held;
    for (makes, ends) in makes.iter().zip(last_reads(trace)) {
        for &id in makes {
            held = held.saturating_add(bytes[id]);
        }
        most = most.max(held);
        for id in ends {
            if lets_go(&trace.values[id.0 as usize]) {
                held = held.saturating_sub(bytes[id.0 as usize]);
            }
        }
    }
    most
}

/// The bytes a kept row costs beyond its values: its place in the slot's
/// forward and in its page, and the allocation both share.
const ROW_OVERHEAD: u64 = 2 * std::mem::size_of::<Option<Row>>() as u64 + 32;

/// The recurrent state a sequence carries from fire to fire, by cache row;
/// empty before its first.
pub type Carried = Vec<Vec<f32>>;

/// The bytes of one record: what `trace`'s recurrent rows carry, held as
/// `f32`, a clip's frames one reading's ([`poem_compiler::frames`]). 0 where
/// it has none.
#[must_use]
pub fn record_bytes(trace: &Trace) -> u64 {
    poem_compiler::frames::record_bytes(trace, |row| match &trace.caches[row] {
        poem_ir::CacheRow::Kv { .. } => 0,
        poem_ir::CacheRow::State { slab, .. } => slab.iter().product::<u64>().saturating_mul(4),
    })
}

/// The records a sequence is fitted with: its own, and one kept for a later
/// prompt that opens alike (or its copy, while a fork writes).
pub const RECORDS_A_SEQUENCE: u32 = 2;

/// The bytes one sequence of `context` rows holds on the host: its pages of
/// `page_size` rows ([`page_bytes`]), which its slot's forward and the page
/// store share, and [`RECORDS_A_SEQUENCE`] records.
#[must_use]
pub fn sequence_bytes(trace: &Trace, context: u32, page_size: u32) -> u64 {
    let page_size = page_size.max(1);
    let pages = u64::from(context.div_ceil(page_size));
    (pages.saturating_mul(page_bytes(trace, page_size)))
        .saturating_add(record_bytes(trace).saturating_mul(u64::from(RECORDS_A_SEQUENCE)))
}

/// What a trace's nodes keep of a cache beside keys and values.
#[derive(Clone, Copy, Debug, Default)]
struct Pooled {
    /// The numbers a row brings a pool: what it keeps and its score.
    raw: u64,
    /// The positions an entry spans, and its numbers.
    entries: Option<(u32, u64)>,
    /// Keys are appended to it too.
    keyed: bool,
}

/// What `trace` keeps of each cache row beside keys and values.
fn pooled(trace: &Trace) -> Vec<Pooled> {
    use poem_ir::Attn;
    let mut out = vec![Pooled::default(); trace.caches.len()];
    let width = |id: &ValueId| match &trace.values[id.0 as usize].ty {
        Ty::Tensor { shape, .. } => (shape.iter().skip(1))
            .map(|dim| match dim {
                Dim::Const(n) => *n,
                _ => 1,
            })
            .product::<u64>(),
        Ty::Struct(_) => 0,
    };
    for node in &trace.nodes {
        let Operation::Attn(op) = &node.op else {
            continue;
        };
        let (Attn::PoolStateWrite { pages: cache, .. }
        | Attn::PoolKvAppend { pool: cache, .. }
        | Attn::KvAppend { cache, .. }
        | Attn::MlaKvAppend { cache, .. }) = op
        else {
            continue;
        };
        let Def::Cache(c) = trace.values[cache.0 as usize].def else {
            continue;
        };
        let held = &mut out[c as usize];
        match op {
            Attn::PoolStateWrite { kv, score, .. } => {
                held.raw = held.raw.max(width(kv) + width(score));
            }
            Attn::PoolKvAppend { entries, ratio, .. } => {
                held.entries = Some(((*ratio).max(1), width(entries)));
            }
            _ => held.keyed = true,
        }
    }
    out
}

/// The positions an entry of each cache's pool spans, where it keeps one.
fn pool_ratios(trace: &Trace) -> Arc<[Option<usize>]> {
    (pooled(trace).iter())
        .map(|held| held.entries.map(|(ratio, _)| ratio as usize))
        .collect()
}

/// Whether `trace` keeps a pool, which a page's keys and values do not hold.
#[must_use]
pub fn keeps_pools(trace: &Trace) -> bool {
    (pooled(trace).iter()).any(|held| held.raw > 0 || held.entries.is_some())
}

/// The bytes a [`Page`] of `page_size` rows holds of `trace`'s caches, each
/// number an `f32`: a row of every plane a position, what the row brings a
/// pool, and the entries that close in it.
#[must_use]
pub fn page_bytes(trace: &Trace, page_size: u32) -> u64 {
    let page = u64::from(page_size.max(1));
    let rows = |count: u64, width: u64| {
        count.saturating_mul(width.saturating_mul(4).saturating_add(ROW_OVERHEAD))
    };
    (trace.caches.iter().zip(pooled(trace)))
        .map(|(row, held)| {
            let poem_ir::CacheRow::Kv { planes, .. } = row else {
                return 0;
            };
            let alone = held.raw == 0 && held.entries.is_none();
            let keys = (planes.iter().filter(|_| alone || held.keyed))
                .map(|&width| rows(page, width))
                .fold(0u64, u64::saturating_add);
            let raw = if held.raw > 0 {
                rows(page, held.raw)
            } else {
                0
            };
            let entries = (held.entries).map_or(0, |(ratio, width)| {
                rows(page.div_ceil(u64::from(ratio)), width)
            });
            keys.saturating_add(raw).saturating_add(entries)
        })
        .fold(0u64, u64::saturating_add)
}

/// A layer's placement: the dispatch's table (`stride` i32 an expert) and
/// the experts each rank's slots hold.
#[derive(Clone)]
struct Placed {
    table: Vec<i32>,
    stride: usize,
    held: Vec<u32>,
}

/// A param a tensor-parallel group cuts: its share's `shape` on a rank,
/// the `axis` cut, the `segments` of the share along it, and the ways the
/// ranks cut each segment (a group of ranks in a row holding a part alike
/// where there are fewer parts than ranks).
struct Cut<'a> {
    shape: &'a [u64],
    axis: usize,
    segments: &'a [u64],
    parts: &'a [u64],
}

impl Cut<'_> {
    /// The elements of the whole param.
    fn whole(&self) -> usize {
        let extent: u64 = (self.segments.iter().zip(self.parts))
            .map(|(s, p)| s * p)
            .sum();
        let rest: u64 = (self.shape.iter().enumerate())
            .filter(|(i, _)| *i != self.axis)
            .map(|(_, d)| d)
            .product();
        (extent * rest) as usize
    }

    /// Rank `rank`'s share of the whole param `whole`, as the import reads
    /// it: each segment's part along the axis, in order.
    fn share(&self, whole: &[f32], rank: usize, world: usize) -> Vec<f32> {
        let outer: u64 = self.shape[..self.axis].iter().product();
        let inner = self.shape[self.axis + 1..].iter().product::<u64>() as usize;
        let extent: u64 = (self.segments.iter().zip(self.parts))
            .map(|(s, p)| s * p)
            .sum();
        let mut out = Vec::with_capacity(whole.len() / world.max(1));
        for o in 0..outer {
            let mut at = o * extent;
            for (s, p) in self.segments.iter().zip(self.parts) {
                let piece = rank as u64 * p / world as u64;
                let from = (at + piece * s) as usize * inner;
                out.extend_from_slice(&whole[from..from + *s as usize * inner]);
                at += s * p;
            }
        }
        out
    }
}

/// This rank's part of a group.
pub struct Group {
    pub rank: usize,
    pub exchange: Arc<Exchange>,
}

/// One rank's forward of `trace`, its weights read at construction.
pub struct Forward {
    trace: Trace,
    group: Option<Group>,
    mesh: Option<MeshComm>,
    weights: Vec<Option<Held>>,
    /// Each sequence's state, a [`Lane`] a cache: a step's one lane is the
    /// first's, a stream step's lanes each their own ([`Fire::seats`]).
    seats: Vec<Vec<Lane>>,
    placed: std::collections::BTreeMap<u32, Placed>,
    /// Synthesized `poem-loop` row regions referenced by `Fused::Region` ops.
    regions: std::collections::BTreeMap<u64, poem_loop::Region>,
    /// The keys a lane of the load may hold and its kv page size
    /// ([`Forward::at_context`]): what a score capture's row is a mass a
    /// key, or a page, of.
    context: Option<(u32, u32)>,
    /// Values consumed directly by `Collective::AllReduce`: keep full f32
    /// partial sums until after reduction so TP=N matches TP=1 bf16 rounding.
    pre_allreduce: Vec<bool>,
    /// Whether every value is held at f32, bf16- or f16-typed or not ([`Forward::exact`]).
    exact: bool,
    /// The values each node is the last to read ([`last_reads`]).
    ends: Arc<Vec<Vec<ValueId>>>,
    /// What each word's class needs of the trace.
    needs: Arc<Needs>,
    /// The positions an entry of each cache's pool spans, where it keeps one.
    ratios: Arc<[Option<usize>]>,
}

fn bf16(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    let bits = x.to_bits();
    let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
    f32::from_bits(rounded & 0xffff_0000)
}

/// `param` as the host holds it: a bank of MXFP4, which a trace declares by its
/// stored blocks (`[.., blocks, 16]`, 32 weights in the 16 bytes of each), by
/// its weights, which the host holds decoded.
pub(crate) fn by_weights(mut param: poem_ir::Param) -> poem_ir::Param {
    let (Dtype::Mxfp4, [lead @ .., blocks, 16]) = (param.dtype, &param.shape[..]) else {
        return param;
    };
    let along = lead.len();
    let shape = lead.iter().copied().chain([blocks * 32]).collect();
    if let Split::Cut { axis, segments, .. } = &mut param.shard
        && *axis as usize == along
    {
        for segment in segments {
            *segment *= 32;
        }
    }
    param.shape = shape;
    param
}

/// A plane as the ops read it: a convolution kernel's `[C_out, c_in, taps]` relabelled taps
/// major, as every engine lays it at load.
pub(crate) fn laid(layout: poem_ir::ParamLayout, v: Vec<f32>) -> Vec<f32> {
    let poem_ir::ParamLayout::ConvTapsMajor { c_in, taps } = layout else {
        return v;
    };
    let (c_in, taps) = (c_in as usize, taps as usize);
    let pitch = c_in * taps;
    if pitch == 0 || !v.len().is_multiple_of(pitch) {
        return v;
    }
    let mut out = vec![0.0; v.len()];
    for (row, o) in v.chunks(pitch).zip(out.chunks_mut(pitch)) {
        for c in 0..c_in {
            for t in 0..taps {
                o[t * c_in + c] = row[c * taps + t];
            }
        }
    }
    out
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn dot_f64(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| f64::from(x) * f64::from(y))
        .sum::<f64>()
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    dot_f64(a, b) as f32
}

/// A value's elements a row: its shape past the first axis.
fn width(ty: &Ty) -> usize {
    match ty {
        Ty::Tensor { shape, .. } => (shape.iter().skip(1))
            .map(|d| match d {
                Dim::Const(n) => *n as usize,
                _ => 1,
            })
            .product(),
        Ty::Struct(_) => 0,
    }
}

/// A sequence's state before its first row.
fn empty(trace: &Trace) -> Vec<Lane> {
    (0..trace.caches.len()).map(|_| Lane::default()).collect()
}

impl Forward {
    /// Resets per-sequence KV/recurrent state in place while retaining shared weights.
    pub fn reset_state(&mut self) {
        self.seats = vec![empty(&self.trace)];
    }

    /// Creates a new `Forward` slot sharing the exact same immutable `Arc` weights
    /// with fresh empty KV/recurrent state (zero weight re-allocation).
    #[must_use]
    pub fn fork_empty_state(&self) -> Self {
        Self {
            trace: self.trace.clone(),
            group: self.group.as_ref().map(|g| Group {
                rank: g.rank,
                exchange: Arc::clone(&g.exchange),
            }),
            mesh: self.mesh.clone(),
            weights: self.weights.clone(),
            seats: vec![empty(&self.trace)],
            placed: self.placed.clone(),
            context: self.context,
            pre_allreduce: self.pre_allreduce.clone(),
            exact: self.exact,
            regions: self.regions.clone(),
            ends: Arc::clone(&self.ends),
            needs: Arc::clone(&self.needs),
            ratios: Arc::clone(&self.ratios),
        }
    }

    /// Returns the number of contiguous cached token positions held in the first KV cache.
    #[must_use]
    pub fn kv_len(&self) -> usize {
        self.seats[0]
            .iter()
            .find(|l| !l.k.is_empty())
            .map_or(0, |l| l.k.len())
    }

    /// Takes the recurrent state its first sequence carries, leaving none.
    pub fn take_state(&mut self) -> Carried {
        (self.seats[0].iter_mut())
            .map(|lane| std::mem::take(&mut lane.hist))
            .collect()
    }

    /// Has its first sequence go on from `state`; from no state where that
    /// is empty.
    pub fn put_state(&mut self, state: Carried) {
        let mut state = state.into_iter();
        for lane in &mut self.seats[0] {
            lane.hist = state.next().unwrap_or_default();
        }
    }

    /// Its first sequence's page `at` of `page_size` rows, whatever of it is
    /// kept.
    #[must_use]
    pub fn page(&self, at: usize, page_size: u32) -> Page {
        let tokens = page_size as usize;
        let rows = at * tokens..(at + 1) * tokens;
        let of = |(lane, ratio): (&Lane, &Option<usize>)| PageRows {
            k: part(&lane.k, rows.clone()),
            v: part(&lane.v, rows.clone()),
            raw: part(&lane.raw, rows.clone()),
            pool: ratio.map_or_else(Vec::new, |ratio| {
                part(&lane.pool, closing(rows.start, tokens, ratio))
            }),
        };
        Page(self.seats[0].iter().zip(&*self.ratios).map(of).collect())
    }

    /// Lays `page` as its first sequence's page `at` of `page_size` rows.
    pub fn lay_page(&mut self, at: usize, page_size: u32, page: &Page) {
        let tokens = page_size as usize;
        let base = at * tokens;
        for ((lane, ratio), rows) in self.seats[0].iter_mut().zip(&*self.ratios).zip(&page.0) {
            lay(&mut lane.k, base, &rows.k);
            lay(&mut lane.v, base, &rows.v);
            lay(&mut lane.raw, base, &rows.raw);
            if let Some(ratio) = *ratio {
                lay(
                    &mut lane.pool,
                    closing(base, tokens, ratio).start,
                    &rows.pool,
                );
            }
        }
    }

    /// `trace` as rank `group.rank` runs it, or alone without a group.
    /// `plane(name, elements)` is a checkpoint plane's values, whole: a
    /// rank keeps the experts its slots hold of a bank the group spreads.
    /// Registered planes (adapters) are zero.
    pub fn new(
        trace: Trace,
        group: Option<Group>,
        plane: &dyn Fn(&str, usize) -> Vec<f32>,
    ) -> Result<Forward, String> {
        let world = group.as_ref().map_or(1, |g| g.exchange.world());
        let rank = group.as_ref().map_or(0, |g| g.rank);
        Self::build(trace, group, None, rank, world, rank, world, plane)
    }

    /// `trace` as one rank inside a `PP x TP x EP` [`MeshComm`] grid. Each
    /// collective carries an opaque [`poem_ir::CommId`] channel; routing among
    /// TP, EP, and PP P2P exchanges follows the [`Collective`] variant
    /// (`is_tp_reduce`, `is_expert_exchange`, `is_p2p`) and `mesh` bindings.
    pub fn with_mesh(
        trace: Trace,
        mesh: MeshComm,
        plane: &dyn Fn(&str, usize) -> Vec<f32>,
    ) -> Result<Forward, String> {
        let (tp_rank, tp_world, ep_rank, ep_world) =
            (mesh.tp_rank, mesh.tp_world, mesh.ep_rank, mesh.ep_world);
        Self::build(
            trace,
            None,
            Some(mesh),
            tp_rank,
            tp_world,
            ep_rank,
            ep_world,
            plane,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        mut trace: Trace,
        group: Option<Group>,
        mesh: Option<MeshComm>,
        tp_rank: usize,
        tp_world: usize,
        ep_rank: usize,
        ep_world: usize,
        plane: &dyn Fn(&str, usize) -> Vec<f32>,
    ) -> Result<Forward, String> {
        trace.params = trace.params.into_iter().map(by_weights).collect();
        let mut placed = std::collections::BTreeMap::new();
        for node in &trace.nodes {
            if let Operation::Collective(Collective::Dispatch {
                ep,
                experts,
                slots,
                layer,
                ..
            }) = node.op
            {
                if ep as usize != ep_world {
                    return Err(format!(
                        "a dispatch over {ep} ranks in a group of {ep_world}"
                    ));
                }
                placed
                    .entry(layer)
                    .or_insert(Self::place(experts, ep, slots)?);
            }
        }
        let mut weights = vec![None; trace.values.len()];
        for (id, decl) in trace.values.iter().enumerate() {
            if let Def::Bank(b) = decl.def {
                let bank = &trace.banks[b as usize];
                let each: usize = bank.shape.iter().product::<u64>() as usize;
                weights[id] = Some(Held::Floats {
                    rows: 1,
                    width: each,
                    v: std::sync::Arc::new(vec![0.0; each]),
                });
                continue;
            }
            let Def::Weight(p) = decl.def else {
                continue;
            };
            let param = &trace.params[p as usize];
            let rows = *param.shape.first().unwrap_or(&1) as usize;
            let each: usize = param.shape.iter().skip(1).product::<u64>() as usize;
            let v = match param.experts {
                None => match &param.shard {
                    Split::Cut {
                        axis,
                        segments,
                        heads,
                    } if tp_world > 1 => {
                        let parts = (0..segments.len())
                            .map(|i| Split::parts(heads.get(i).copied(), tp_world as u64))
                            .collect::<Result<Vec<_>, _>>()
                            .map_err(|why| format!("`{}`: {why}", param.name))?;
                        let cut = Cut {
                            shape: &param.shape,
                            axis: *axis as usize,
                            segments,
                            parts: &parts,
                        };
                        cut.share(&plane(&param.name, cut.whole()), tp_rank, tp_world)
                    }
                    _ => plane(&param.name, rows * each),
                },
                Some(cut) => {
                    // Support BOTH EP-only and simultaneous EP + TP on expert banks!
                    let expert_slice_vals: Vec<f32> = match &param.shard {
                        Split::Cut {
                            axis,
                            segments,
                            heads,
                        } if tp_world > 1 => {
                            let parts = (0..segments.len())
                                .map(|i| Split::parts(heads.get(i).copied(), tp_world as u64))
                                .collect::<Result<Vec<_>, _>>()
                                .map_err(|why| format!("`{}`: {why}", param.name))?;
                            // Whole bank has `cut.experts` on axis 0 and full TP width on `*axis`.
                            let mut whole_bank_shape = param.shape.clone();
                            whole_bank_shape[0] = u64::from(cut.experts);
                            let tp_cut = Cut {
                                shape: &whole_bank_shape,
                                axis: *axis as usize,
                                segments,
                                parts: &parts,
                            };
                            let whole = plane(&param.name, tp_cut.whole());
                            tp_cut.share(&whole, tp_rank, tp_world)
                        }
                        _ => plane(&param.name, cut.experts as usize * each),
                    };
                    let held = &placed
                        .get(&cut.layer)
                        .ok_or_else(|| format!("`{}`: no dispatch places its layer", param.name))?
                        .held;
                    (0..cut.slots as usize)
                        .flat_map(|s| {
                            let e = held[ep_rank * cut.slots as usize + s] as usize;
                            expert_slice_vals[e * each..(e + 1) * each].iter().copied()
                        })
                        .collect()
                }
            };
            if v.len() != rows * each {
                return Err(format!(
                    "`{}`: {} values for {rows} x {each}",
                    param.name,
                    v.len()
                ));
            }
            // A plane declared f32 is read at f32, one declared f16 at f16, a
            // table of whole numbers as they are; any other at bf16.
            let v = match param.dtype {
                Dtype::F32 | Dtype::I64 | Dtype::I32 => v,
                Dtype::F16 => v.into_iter().map(round_f16).collect(),
                _ => v.into_iter().map(bf16).collect(),
            };
            // A weight of one axis is a row, which every row reads.
            let (rows, width) = match param.shape.len() {
                1 => (1, rows),
                _ => (rows, each),
            };
            weights[id] = Some(Held::Floats {
                rows,
                width,
                v: std::sync::Arc::new(laid(param.layout, v)),
            });
        }
        let mut pre_allreduce = vec![false; trace.values.len()];
        for node in &trace.nodes {
            if let Operation::Collective(Collective::AllReduce { buf, .. }) = node.op
                && let Some(slot) = pre_allreduce.get_mut(buf.0 as usize)
            {
                *slot = true;
            }
        }
        // Propagate backwards across passthrough nodes (`Merge`) so the matmul
        // feeding an AllReduce keeps full f32 partial sums until after the reduction.
        let mut changed = true;
        while changed {
            changed = false;
            for (id, decl) in trace.values.iter().enumerate() {
                if pre_allreduce[id]
                    && let Def::Merge(arms) = &decl.def
                {
                    for &(arm, _) in arms {
                        if let Some(slot) = pre_allreduce.get_mut(arm.0 as usize)
                            && !*slot
                        {
                            *slot = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        let seats = vec![empty(&trace)];
        Ok(Forward {
            ends: Arc::new(last_reads(&trace)),
            needs: Arc::new(Needs::of(&trace)),
            ratios: pool_ratios(&trace),
            trace,
            group,
            mesh,
            weights,
            seats,
            placed,
            regions: std::collections::BTreeMap::new(),
            context: None,
            pre_allreduce,
            exact: false,
        })
    }

    /// Attach synthesized `poem-loop` row regions so `Fused::Region` ops run
    /// through [`poem_loop::interp::eval`].
    #[must_use]
    pub fn with_regions(
        mut self,
        regions: std::collections::BTreeMap<u64, poem_loop::Region>,
    ) -> Forward {
        self.regions = regions;
        self
    }

    /// This forward as a load of `context` keys a lane, in pages of
    /// `page_size`, runs it: what a score capture's row is a mass a key, or
    /// a page, of.
    #[must_use]
    pub fn at_context(mut self, context: u32, page_size: u32) -> Forward {
        self.context = Some((context, page_size));
        self
    }

    /// This forward holding every value at f32, the ones the trace types
    /// bf16 too: the forward a bf16 one approximates, its weights as read.
    #[must_use]
    pub fn exact(mut self) -> Forward {
        self.exact = true;
        self
    }

    /// A forward of `trace` holding no weights, for the host's part of a step a device runs
    /// ([`Forward::stream_values`]). A node that reads a weight errs.
    #[must_use]
    pub fn host(mut trace: Trace) -> Forward {
        trace.params = trace.params.into_iter().map(by_weights).collect();
        let pre_allreduce = vec![false; trace.values.len()];
        let weights = vec![None; trace.values.len()];
        let seats = vec![empty(&trace)];
        Forward {
            ends: Arc::new(last_reads(&trace)),
            needs: Arc::new(Needs::of(&trace)),
            ratios: pool_ratios(&trace),
            trace,
            group: None,
            mesh: None,
            weights,
            seats,
            placed: std::collections::BTreeMap::new(),
            regions: std::collections::BTreeMap::new(),
            context: None,
            pre_allreduce,
            exact: false,
        }
    }

    /// The engine's uniform placement of `experts` over `ranks` ranks of
    /// `slots` (expert-parallel `EpRank::new`'s).
    fn place(experts: u32, ranks: u32, slots: u32) -> Result<Placed, String> {
        let placement =
            Placement::uniform(experts, ranks, slots).map_err(|why| format!("{why:?}"))?;
        let stride = Placement::stride_for(ranks * slots - experts + 1);
        Ok(Placed {
            table: placement.table(stride),
            stride: stride as usize,
            held: placement.held,
        })
    }

    /// Bind adapter planes (by logical bank name, full unsharded `f32` values)
    /// into adapter slot `slot`, automatically applying this rank's TP slice.
    pub fn bind_adapter(
        &mut self,
        slot: usize,
        planes: &std::collections::BTreeMap<String, Vec<f32>>,
    ) -> Result<(), String> {
        let (tp_rank, tp_world) = match (&self.mesh, &self.group) {
            (Some(mesh), _) => (mesh.tp_rank, mesh.tp_world),
            (None, Some(group)) => (group.rank, group.exchange.world()),
            (None, None) => (0, 1),
        };
        for (id, decl) in self.trace.values.iter().enumerate() {
            let Def::Bank(b) = decl.def else {
                continue;
            };
            let bank = &self.trace.banks[b as usize];
            let Some(raw) = planes.get(&bank.name) else {
                continue;
            };
            let local: Vec<f32> = match &bank.shard {
                Split::Cut {
                    axis,
                    segments,
                    heads,
                } if tp_world > 1 => {
                    let parts = (0..segments.len())
                        .map(|i| Split::parts(heads.get(i).copied(), tp_world as u64))
                        .collect::<Result<Vec<_>, _>>()
                        .map_err(|why| format!("`{}`: {why}", bank.name))?;
                    let cut = Cut {
                        shape: &bank.shape,
                        axis: *axis as usize,
                        segments,
                        parts: &parts,
                    };
                    if raw.len() != cut.whole() {
                        return Err(format!(
                            "adapter bank `{}` expects {} values, got {}",
                            bank.name,
                            cut.whole(),
                            raw.len()
                        ));
                    }
                    cut.share(raw, tp_rank, tp_world)
                }
                _ => {
                    let want: usize = bank.shape.iter().product::<u64>() as usize;
                    if raw.len() != want {
                        return Err(format!(
                            "adapter bank `{}` expects {want} values, got {}",
                            bank.name,
                            raw.len()
                        ));
                    }
                    raw.clone()
                }
            };
            let whole: usize = bank.shape.iter().product::<u64>() as usize;
            // An expert bank's plane is a page an expert, each a row that its
            // routes count.
            let pages = match bank.shape[..] {
                [experts, _, _] => experts as usize,
                _ => 1,
            };
            let width = whole / pages;
            let quantized: Vec<f32> = match bank.dtype {
                Dtype::Bf16 => local.into_iter().map(bf16).collect(),
                Dtype::F16 => local.into_iter().map(round_f16).collect(),
                _ => local,
            };
            let (cur_rows, mut buf) = match self.weights[id].take() {
                Some(Held::Floats { rows, v, .. }) => (rows, (*v).clone()),
                _ => (0, Vec::new()),
            };
            let new_rows = cur_rows.max((slot + 1) * pages);
            if buf.len() < new_rows * width {
                buf.resize(new_rows * width, 0.0);
            }
            buf[slot * whole..(slot + 1) * whole].copy_from_slice(&quantized);
            self.weights[id] = Some(Held::Floats {
                rows: new_rows,
                width,
                v: std::sync::Arc::new(buf),
            });
        }
        Ok(())
    }

    /// One step of this rank's lane: `tokens` at positions from `start`,
    /// the trace's arms chosen by `word`. Returns every output the word's
    /// arms write, in the order the trace first names them.
    pub fn step(&mut self, tokens: &[u32], start: u32, word: u64) -> Result<Vec<Output>, String> {
        let last = tokens.len().checked_sub(1).map(|row| row as u32);
        self.step_reading(tokens, start, word, last.as_slice())
    }

    /// Like [`Forward::step`], reading out the rows `read` names rather than
    /// the last.
    pub fn step_reading(
        &mut self,
        tokens: &[u32],
        start: u32,
        word: u64,
        read: &[u32],
    ) -> Result<Vec<Output>, String> {
        let routes = vec![-1i32; tokens.len()];
        self.step_routed(tokens, start, word, &routes, read)
    }

    /// Like [`Forward::step`], with explicit per-token adapter slot routes
    /// (`-1` for unadapted rows).
    pub fn step_adapted(
        &mut self,
        tokens: &[u32],
        start: u32,
        word: u64,
        adapter_routes: &[i32],
    ) -> Result<Vec<Output>, String> {
        let last = tokens.len().checked_sub(1).map(|row| row as u32);
        self.step_routed(tokens, start, word, adapter_routes, last.as_slice())
    }

    fn step_routed(
        &mut self,
        tokens: &[u32],
        start: u32,
        word: u64,
        adapter_routes: &[i32],
        read: &[u32],
    ) -> Result<Vec<Output>, String> {
        let n = tokens.len();
        if adapter_routes.len() != n {
            return Err(format!(
                "adapter_routes length {} != token count {n}",
                adapter_routes.len()
            ));
        }
        let positions: Vec<i32> = (0..n).map(|t| (start as usize + t) as i32).collect();
        // (a tower's op has nothing to do in a step, which carries no picture)
        let needs = Arc::clone(&self.needs);
        let of = needs.word(word);
        let runs = |at: usize| {
            let node = &self.trace.nodes[at];
            let mut outs = Vec::new();
            node.op.outputs(&mut outs);
            let tower = (outs.iter()).any(|out| {
                stream::media_axis(&self.trace.values[out.0 as usize].ty)
                    == Some(poem_ir::RowAxis::Patches)
            });
            needs.runs(at, &node.guard, of) && !tower
        };
        let mut vals: Vec<Option<Held>> = self.weights.clone();
        for (id, decl) in self.trace.values.iter().enumerate() {
            let held = match &decl.def {
                Def::Input(RuntimeInput::Tokens) => Held::Ints {
                    rows: n,
                    width: 1,
                    v: tokens.iter().map(|&t| t as i32).collect(),
                },
                // (a text row's last key is its own; a picture's rows, which
                // read further, run as a stream step)
                Def::Input(RuntimeInput::Positions | RuntimeInput::PictureEnds) => Held::Ints {
                    rows: n,
                    width: 1,
                    v: positions.clone(),
                },
                // (a text row turns by its place alone, on each of its axes)
                Def::Input(RuntimeInput::MropePositions) => Held::Ints {
                    rows: n,
                    width: 3,
                    v: positions.iter().flat_map(|&at| [at; 3]).collect(),
                },
                Def::Input(RuntimeInput::AdapterRoutes) => Held::Ints {
                    rows: n,
                    width: 1,
                    v: adapter_routes.to_vec(),
                },
                Def::Input(RuntimeInput::ReadoutRows) => Held::Ints {
                    rows: read.len(),
                    width: 1,
                    v: read.iter().map(|&row| row as i32).collect(),
                },
                // one lane: its rows in order, packed whole where it is selected
                Def::Input(RuntimeInput::RowPermutation { .. }) => Held::Ints {
                    rows: n,
                    width: 1,
                    v: (0..n as i32).collect(),
                },
                // one lane: every row is its request's
                Def::Input(RuntimeInput::Geometry {
                    kind: GeomKind::RequestOfToken,
                }) => Held::Ints {
                    rows: n,
                    width: 1,
                    v: vec![0; n],
                },
                Def::Input(RuntimeInput::Geometry {
                    kind: GeomKind::LaneIndptr { select },
                }) => Held::Ints {
                    rows: 2,
                    width: 1,
                    v: vec![0, if select.holds(word) { n as i32 } else { 0 }],
                },
                Def::Input(RuntimeInput::Mask | RuntimeInput::Geometry { .. }) | Def::Cache(_) => {
                    Held::Opaque
                }
                // another reading's input (a tower's pixels beside a text
                // reading) is left unbound: no node the word needs reads it
                Def::Input(other) => {
                    let me = poem_ir::ValueId(id as u32);
                    let mut ins = Vec::new();
                    let read = self.trace.nodes.iter().enumerate().any(|(at, node)| {
                        ins.clear();
                        poem_ir::Operands::inputs(&node.op, &mut ins);
                        ins.contains(&me) && runs(at)
                    }) || (self.trace.values.iter().enumerate()).any(|(id, decl)| {
                        // (a merge's arm the word takes reads it too)
                        let Def::Merge(arms) = &decl.def else {
                            return false;
                        };
                        (arms.iter().enumerate()).any(|(at, (arm, guard))| {
                            *arm == me && needs.takes(ValueId(id as u32), at, guard, of)
                        })
                    });
                    if read {
                        return Err(format!("no input {other:?} here"));
                    }
                    continue;
                }
                _ => continue,
            };
            vals[id] = Some(held);
        }
        let mut run = Run {
            trace: &self.trace,
            vals,
            word,
            positions: &positions,
            seats: &mut self.seats,
            group: self.group.as_ref(),
            mesh: self.mesh.as_ref(),
            placed: &self.placed,
            regions: &self.regions,
            context: self.context,
            pre_allreduce: &self.pre_allreduce,
            exact: self.exact,
            f64_partials: std::collections::HashMap::new(),
            rows: None,
            live: Vec::new(),
            packed: vec![None; self.trace.values.len()],
            spans: vec![None; self.trace.values.len()],
        };
        let mut aliases = Vec::new();
        let mut at = 0usize;
        let mut gone = 0usize;
        while at < self.trace.nodes.len() {
            run.let_go(&self.ends[gone..at]);
            gone = at;
            // Check for a top-level SynthRegion Cover starting at `at`.
            if let Some(cover) = self.trace.covers.iter().find(|c| {
                c.span.start as usize == at
                    && !self.trace.covers.iter().any(|outer| {
                        outer.span != c.span
                            && outer.span.start <= c.span.start
                            && c.span.end <= outer.span.end
                    })
            }) && let Some(cand) = cover
                .candidates
                .iter()
                .find(|c| matches!(c.binding, Binding::SynthRegion(_)))
                && let Binding::SynthRegion(key) = cand.binding
                && runs(at)
            {
                let (reads, width) = cand
                    .synth
                    .as_ref()
                    .map_or((&[][..], 0u32), |s| (s.reads.as_slice(), s.width));
                run.fused_region(&cover.ins, reads, width, key, &cover.outs)
                    .map_err(|why| {
                        format!("cover {}..{}: {why}", cover.span.start, cover.span.end)
                    })?;
                at = cover.span.end as usize;
                continue;
            }
            let node = &self.trace.nodes[at];
            if !runs(at) {
                // An op the word skips leaves what it writes in place as
                // it found it.
                aliases.clear();
                node.op.aliases(&mut aliases);
                for &(out, into) in &aliases {
                    let kept = run.held(into).ok().cloned();
                    run.vals[out.0 as usize] = kept;
                    if let Ok(resolved) = run.resolve(into)
                        && let Some(p) = run.f64_partials.get(&resolved).cloned()
                    {
                        run.f64_partials.insert(out, p);
                    }
                }
                at += 1;
                continue;
            }
            run.op(&node.op)
                .map_err(|why| format!("node {at}: {why}"))?;
            at += 1;
        }
        let mut outs: Vec<Output> = Vec::new();
        for output in &self.trace.outputs {
            let written = match &self.trace.values[output.value.0 as usize].def {
                Def::Op(node) => runs(*node as usize),
                Def::Merge(arms) => arms.iter().any(|(_, guard)| guard.holds(word)),
                _ => false,
            };
            if !written {
                continue;
            }
            let (rows, width, values) = match run.held(output.value)? {
                Held::Floats { rows, width, v } => (*rows, *width, Values::F32(v.as_ref().clone())),
                Held::Ints { rows, width, v } => (*rows, *width, Values::I32(v.clone())),
                Held::Opaque => return Err(format!("output `{}` holds no rows", output.name)),
            };
            match outs.iter_mut().find(|out| out.name == output.name) {
                Some(out) => {
                    if (out.rows, out.width) != (rows, width) {
                        return Err(format!(
                            "output `{}` is written at its layers in different shapes",
                            output.name
                        ));
                    }
                    out.layers = out.layers.max(1) + 1;
                    match (&mut out.values, values) {
                        (Values::F32(all), Values::F32(v)) => all.extend(v),
                        (Values::I32(all), Values::I32(v)) => all.extend(v),
                        _ => {
                            return Err(format!(
                                "output `{}` is written at its layers in different dtypes",
                                output.name
                            ));
                        }
                    }
                }
                None => outs.push(Output {
                    name: output.name.clone(),
                    layers: 0,
                    rows,
                    width,
                    values,
                }),
            }
        }
        Ok(outs)
    }
}

/// What a step reads out under `name`: `rows` of `width` a layer, stacked
/// `layers` deep when it is written per layer (0 when it is not).
#[derive(Clone, Debug, PartialEq)]
pub struct Output {
    pub name: String,
    pub layers: u32,
    pub rows: usize,
    pub width: usize,
    pub values: Values,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Values {
    F32(Vec<f32>),
    I32(Vec<i32>),
}

struct Run<'a> {
    trace: &'a Trace,
    vals: Vec<Option<Held>>,
    word: u64,
    /// Each row's place in its sequence's caches.
    positions: &'a [i32],
    seats: &'a mut Vec<Vec<Lane>>,
    group: Option<&'a Group>,
    mesh: Option<&'a MeshComm>,
    placed: &'a std::collections::BTreeMap<u32, Placed>,
    regions: &'a std::collections::BTreeMap<u64, poem_loop::Region>,
    context: Option<(u32, u32)>,
    pre_allreduce: &'a [bool],
    exact: bool,
    f64_partials: std::collections::HashMap<ValueId, Vec<f64>>,
    /// A stream step's lanes ([`Forward::stream`]): each row's lane, the merges made ahead.
    rows: Option<&'a stream::RowLanes>,
    /// Of those lanes, the ones whose words hold the guard of the op running.
    live: Vec<bool>,
    /// The permutation each value's token rows lie in, where they are packed.
    packed: Vec<Option<ValueId>>,
    /// Each lane's rows in each value of voxel rows.
    spans: Vec<Option<Vec<usize>>>,
}

impl Run<'_> {
    /// The sequence token row `t` is of, or none where the op running keeps
    /// from its lane.
    fn seat(&self, t: usize) -> Option<usize> {
        let Some(rows) = self.rows else {
            return Some(0);
        };
        let lane = *rows.token.get(t)?;
        self.live[lane].then(|| rows.seats[lane])
    }

    /// The value `id` reads as: a merge's arm the word takes.
    fn resolve(&self, mut id: ValueId) -> Result<ValueId, String> {
        if self.rows.is_some() {
            // a stream step's merges are made row by row ahead of their readers
            return Ok(id);
        }
        while let Def::Merge(arms) = &self.trace.values[id.0 as usize].def {
            id = (arms.iter())
                .find(|(_, g): &&(ValueId, Guard)| g.holds(self.word))
                .map(|(v, _)| *v)
                .ok_or_else(|| format!("no arm of value {} holds", id.0))?;
        }
        Ok(id)
    }

    /// Lets go of the rows of the values the nodes behind were the last to
    /// read (`ends`, [`last_reads`]). Whole numbers stay: a later row's lane
    /// is told by the permutation its rows were packed in.
    fn let_go(&mut self, ends: &[Vec<ValueId>]) {
        for id in ends.iter().flatten() {
            self.vals[id.0 as usize].take_if(|held| matches!(held, Held::Floats { .. }));
        }
    }

    fn held(&self, id: ValueId) -> Result<&Held, String> {
        let at = self.resolve(id)?;
        self.vals[at.0 as usize]
            .as_ref()
            .ok_or_else(|| format!("value {} is read before it is made", at.0))
    }

    /// The rows of value `id`, of floats or ints.
    fn rows_of(&self, id: ValueId) -> Result<usize, String> {
        match self.held(id)? {
            Held::Floats { rows, .. } | Held::Ints { rows, .. } => Ok(*rows),
            Held::Opaque => Err(format!("value {} holds no rows", id.0)),
        }
    }

    fn floats(&self, id: ValueId) -> Result<Rows<'_>, String> {
        match self.held(id)? {
            Held::Floats { rows, width, v } => Ok(Rows {
                rows: *rows,
                width: *width,
                v: v.as_slice(),
            }),
            _ => Err(format!("value {} is not floats", id.0)),
        }
    }

    fn ints(&self, id: ValueId) -> Result<Ints<'_>, String> {
        match self.held(id)? {
            Held::Ints { rows, width, v } => Ok(Ints {
                rows: *rows,
                width: *width,
                v,
            }),
            _ => Err(format!("value {} is not ints", id.0)),
        }
    }

    fn opt_floats(&self, id: Option<ValueId>) -> Result<Option<Rows<'_>>, String> {
        id.map(|v| self.floats(v)).transpose()
    }

    /// Lands `v` (`rows` of the value's width) as value `id`, rounded to
    /// bf16 or f16 where the trace types it so: an f16 value is computed in
    /// f32 and rounded once as it lands, as torch's half ops compute in their
    /// f32 opmath and round their result.
    fn put(&mut self, id: ValueId, rows: usize, v: Vec<f32>) -> Result<(), String> {
        let ty = &self.trace.values[id.0 as usize].ty;
        let width = v.len().checked_div(rows).unwrap_or_else(|| width(ty));
        if v.len() != rows * width {
            return Err(format!(
                "value {}: {} values for {rows} rows",
                id.0,
                v.len()
            ));
        }
        let keep_f32 = self
            .pre_allreduce
            .get(id.0 as usize)
            .copied()
            .unwrap_or(false);
        let v = match ty {
            Ty::Tensor {
                dtype: Dtype::Bf16, ..
            } if !keep_f32 && !self.exact => v.into_iter().map(bf16).collect(),
            Ty::Tensor {
                dtype: Dtype::F16, ..
            } if !keep_f32 && !self.exact => v.into_iter().map(round_f16).collect(),
            _ => v,
        };
        self.vals[id.0 as usize] = Some(Held::Floats {
            rows,
            width,
            v: std::sync::Arc::new(v),
        });
        Ok(())
    }

    fn put_ints(&mut self, id: ValueId, rows: usize, width: usize, v: Vec<i32>) {
        self.vals[id.0 as usize] = Some(Held::Ints { rows, width, v });
    }

    fn op(&mut self, op: &Operation) -> Result<(), String> {
        match op {
            Operation::Attn(op) => self.attn(op),
            Operation::Elemwise(op) => self.elemwise(op),
            Operation::Gather(op) => self.gather(op),
            Operation::Linear(op) => self.linear(op),
            Operation::Collective(op) => self.collective(op),
            Operation::Conv(op) => self.conv(op),
            Operation::Ssm(op) => self.ssm(op),
            Operation::Sampling(op) => self.sampling(op),
        }
    }

    fn fused_region(
        &mut self,
        ins: &[ValueId],
        reads: &[RegionRead],
        region_width: u32,
        key: u64,
        outs: &[ValueId],
    ) -> Result<(), String> {
        let region = self.regions.get(&key).ok_or_else(|| {
            format!("`fused.region` {key:016x} has no registered poem-loop Region")
        })?;
        let w = region_width as usize;
        if w == 0 || region.width != region_width {
            return Err(format!(
                "`fused.region` {key:016x} width mismatch: op={region_width}, region={}",
                region.width
            ));
        }
        if ins.len() != region.params.len() {
            return Err(format!(
                "`fused.region` {key:016x}: {} inputs for {} region params",
                ins.len(),
                region.params.len()
            ));
        }
        if outs.len() != region.results.len() {
            return Err(format!(
                "`fused.region` {key:016x}: {} outputs for {} region results",
                outs.len(),
                region.results.len()
            ));
        }
        let row_width = outs
            .first()
            .map(|out| width(&self.trace.values[out.0 as usize].ty))
            .unwrap_or(w);
        if row_width == 0 || !row_width.is_multiple_of(w) {
            return Err(format!(
                "`fused.region` {key:016x}: output width {row_width} is not a multiple of {w}"
            ));
        }
        let parts = row_width / w;
        let rows = ins
            .iter()
            .enumerate()
            .find_map(|(k, &v)| {
                let read = reads.get(k).copied().unwrap_or_default();
                if read.by.is_some() {
                    return None;
                }
                let resolved = self.resolve(v).ok()?;
                if matches!(
                    self.trace.values[resolved.0 as usize].def,
                    Def::Weight(_) | Def::Bank(_)
                ) {
                    return None;
                }
                match self.held(v).ok()? {
                    Held::Floats { rows, .. } | Held::Ints { rows, .. } => Some(*rows),
                    Held::Opaque => None,
                }
            })
            .unwrap_or(self.positions.len());

        let mut out_bufs: Vec<Vec<f32>> = (0..outs.len())
            .map(|_| vec![0.0f32; rows * row_width])
            .collect();
        let mut args = Vec::with_capacity(ins.len());

        for r in 0..rows {
            for p in 0..parts {
                args.clear();
                for (k, (&v, &shape)) in ins.iter().zip(&region.params).enumerate() {
                    let read = reads.get(k).copied().unwrap_or_default();
                    let from = read.from as usize;
                    match shape {
                        poem_loop::Shape::Scalar => {
                            let val = match self.held(v)? {
                                Held::Floats {
                                    rows: hr,
                                    width: hw,
                                    v: fv,
                                } => {
                                    if *hr == 1 && *hw == 1 {
                                        fv[0]
                                    } else if *hr >= rows && *hw == 1 {
                                        fv[r]
                                    } else {
                                        return Err(format!(
                                            "`fused.region` scalar input {} has shape {hr}x{hw}",
                                            v.0
                                        ));
                                    }
                                }
                                Held::Ints {
                                    rows: hr,
                                    width: hw,
                                    v: iv,
                                } =>
                                {
                                    #[allow(clippy::cast_precision_loss)]
                                    if *hr == 1 && *hw == 1 {
                                        iv[0] as f32
                                    } else if *hr >= rows && *hw == 1 {
                                        iv[r] as f32
                                    } else {
                                        return Err(format!(
                                            "`fused.region` scalar int input {} has shape {hr}x{hw}",
                                            v.0
                                        ));
                                    }
                                }
                                Held::Opaque => {
                                    return Err(format!("`fused.region` input {} is opaque", v.0));
                                }
                            };
                            args.push(poem_loop::interp::Arg::Scalar(val));
                        }
                        poem_loop::Shape::Row => {
                            let src_row = if let Some(by_idx) = read.by {
                                let by_val = ins.get(by_idx as usize).copied().ok_or_else(|| {
                                    format!(
                                        "`fused.region` param {k} references invalid by index {by_idx}"
                                    )
                                })?;
                                let idx = self.ints(by_val)?;
                                let picked = idx.v.get(r).copied().ok_or_else(|| {
                                    format!("`fused.region` gather index out of bounds at row {r}")
                                })?;
                                usize::try_from(picked).map_err(|_| {
                                    format!(
                                        "`fused.region` negative gather index {picked} at row {r}"
                                    )
                                })?
                            } else {
                                r
                            };
                            let t = self.floats(v)?;
                            let row_idx = if read.by.is_none() && t.rows == 1 {
                                0
                            } else {
                                src_row
                            };
                            if row_idx >= t.rows {
                                return Err(format!(
                                    "`fused.region` input {} row {row_idx} out of bounds ({})",
                                    v.0, t.rows
                                ));
                            }
                            let col = if from + (p + 1) * w <= t.width {
                                from + p * w
                            } else {
                                from
                            };
                            if col + w > t.width {
                                return Err(format!(
                                    "`fused.region` input {} width {} too narrow for {col}..{}",
                                    v.0,
                                    t.width,
                                    col + w
                                ));
                            }
                            let base = row_idx * t.width + col;
                            args.push(poem_loop::interp::Arg::Row(t.v[base..base + w].to_vec()));
                        }
                        other => {
                            return Err(format!(
                                "`fused.region` unsupported parameter shape {other:?}"
                            ));
                        }
                    }
                }
                let results = poem_loop::interp::eval(region, &args)
                    .map_err(|why| format!("`fused.region` {key:016x}: {why}"))?;
                for (o, res) in results.into_iter().enumerate() {
                    let dst = r * row_width + p * w;
                    out_bufs[o][dst..dst + w].copy_from_slice(&res);
                }
            }
        }
        for (&out, buf) in outs.iter().zip(out_bufs) {
            self.put(out, rows, buf)?;
        }
        Ok(())
    }

    fn attn(&mut self, op: &Attn) -> Result<(), String> {
        match *op {
            Attn::Plan { plan, .. } => {
                self.vals[plan.0 as usize] = Some(Held::Opaque);
                Ok(())
            }
            Attn::KvAppend {
                k,
                v: Some(v),
                cache,
                ..
            } => {
                let Def::Cache(c) = self.trace.values[cache.0 as usize].def else {
                    return Err("a kv append into no cache".into());
                };
                let (keys, values) = (self.floats(k)?, self.floats(v)?);
                // (one plane read as both is held once)
                let one = k == v;
                let rows: Vec<_> = (0..keys.rows)
                    .map(|t| {
                        let k = Row::from(keys.row(t));
                        let v = if one {
                            Arc::clone(&k)
                        } else {
                            Row::from(values.row(t))
                        };
                        (k, v)
                    })
                    .collect();
                for (t, (k, v)) in rows.into_iter().enumerate() {
                    let Some(seat) = self.seat(t) else {
                        continue;
                    };
                    let lane = &mut self.seats[seat][c as usize];
                    let p = self.positions[t] as usize;
                    if lane.k.len() <= p {
                        lane.k.resize(p + 1, None);
                        lane.v.resize(p + 1, None);
                    }
                    lane.k[p] = Some(k);
                    lane.v[p] = Some(v);
                }
                Ok(())
            }
            // One plane, read as both.
            Attn::KvAppend {
                k,
                v: None,
                cache,
                write_page,
                write_offset,
            } => self.attn(&Attn::KvAppend {
                k,
                v: Some(k),
                cache,
                write_page,
                write_offset,
            }),
            Attn::Paged {
                q,
                cache,
                mask,
                selection: None,
                bias,
                floor,
                ceiling,
                window,
                head_dim,
                causal,
                ahead,
                sm_scale,
                selected: None,
                rel,
                o,
                lse,
                ..
            } => {
                if !causal && rel.is_some() {
                    return Err("a bidirectional attention under a relative bias".into());
                }
                let reach = Reach {
                    window: window.map(|w| w as usize),
                    masked: mask.is_some(),
                    both: !causal,
                    ahead: ahead.map(|keys| keys as usize),
                    rel: match (bias, rel) {
                        (Some(b), Some(rel)) => Some((self.floats(b)?.v.to_vec(), rel)),
                        (None, None) => None,
                        _ => return Err("a relative bias without its extent".into()),
                    },
                    floor: floor
                        .map(|f| self.ints(f).map(|v| v.v.to_vec()))
                        .transpose()?,
                    ceiling: ceiling
                        .map(|c| self.ints(c).map(|v| v.v.to_vec()))
                        .transpose()?,
                };
                self.attend(q, cache, head_dim as usize, sm_scale, &reach, o, lse)
            }
            Attn::ScoreCapture {
                q,
                cache,
                head_dim,
                q_heads,
                sm_scale,
                observe,
                into,
                scores,
                ..
            } => self.capture(
                q,
                cache,
                head_dim as usize,
                q_heads,
                sm_scale,
                observe,
                into,
                scores,
            ),
            Attn::ScorePages { keys, pages } => self.score_pages(keys, pages),
            Attn::Paged {
                selection: Some(_), ..
            } => self.latent(op),
            Attn::Paged { mask: Some(_), .. } => {
                Err("a custom mask, which this forward does not read".into())
            }
            _ => self.attn_more(op),
        }
    }

    /// Each row's query against its lane's keys up to its position (the last
    /// `window` of them, itself included, where stated), each score plus its
    /// row's relative bias at the key's distance below `extent` and the sum
    /// times the log scale `1 + alpha · ln(n / floor)` past `floor` keys.
    #[allow(clippy::too_many_arguments)]
    fn attend(
        &mut self,
        q: ValueId,
        cache: ValueId,
        hd: usize,
        scale: f32,
        reach: &Reach,
        o: ValueId,
        lse: Option<ValueId>,
    ) -> Result<(), String> {
        let Def::Cache(c) = self.trace.values[cache.0 as usize].def else {
            return Err("attention over no cache".into());
        };
        let q = self.floats(q)?;
        let heads = q.width / hd;
        let mut out = vec![0.0; q.rows * q.width];
        let mut lses = vec![0.0; q.rows * heads];
        let positions = &self.positions;
        let seats: Vec<Option<usize>> = (0..q.rows).map(|t| self.seat(t)).collect();
        // each query row on its own, over the host's cores
        let row = |t: usize, out: &mut [f32], lses: &mut [f32]| -> Result<(), String> {
            let Some(seat) = seats[t] else {
                out.fill(f32::NAN);
                lses.fill(f32::NAN);
                return Ok(());
            };
            let lane = &self.seats[seat][c as usize];
            let kv_heads = (lane.k.iter().flatten().next()).map_or(1, |k| k.len() / hd);
            let group = heads / kv_heads.max(1);
            let p = positions[t] as usize;
            for h in 0..heads {
                let qh = &q.row(t)[h * hd..(h + 1) * hd];
                let kh = h / group;
                let first = reach.window.map_or(0, |w| (p + 1).saturating_sub(w));
                let first = match &reach.floor {
                    Some(floor) => first.max(usize::try_from(floor[t]).unwrap_or(0)),
                    None => first,
                };
                let tau = match &reach.rel {
                    Some((_, rel)) if rel.log_alpha != 0.0 && rel.log_floor != 0 => {
                        let ratio = (p + 1) as f32 / rel.log_floor as f32;
                        if ratio > 1.0 {
                            1.0 + rel.log_alpha * ratio.ln()
                        } else {
                            1.0
                        }
                    }
                    _ => 1.0,
                };
                // (both ways: every key the lane holds, `ahead` of them past the row's own)
                let last = if reach.both {
                    let held = lane.k.len().saturating_sub(1).max(p);
                    reach.ahead.map_or(held, |keys| held.min(p + keys))
                } else {
                    match &reach.ceiling {
                        Some(ceiling) if ceiling[t] >= 0 => ceiling[t] as usize,
                        _ => p,
                    }
                };
                if last < first {
                    out[h * hd..][..hd].fill(0.0);
                    lses[h] = f32::NEG_INFINITY;
                    continue;
                }
                let admits = (self.rows.filter(|_| reach.masked))
                    .and_then(|rows| rows.admits.get(t)?.as_ref());
                let mut scores = Vec::with_capacity(last + 1 - first);
                for at in first..=last {
                    if admits.is_some_and(|spans| !spans.iter().any(|s| s.contains(&(at as u64)))) {
                        scores.push(f32::NEG_INFINITY);
                        continue;
                    }
                    let k = lane.k.get(at).and_then(Option::as_ref);
                    if reach.both && k.is_none() {
                        scores.push(f32::NEG_INFINITY);
                        continue;
                    }
                    let k = k.ok_or_else(|| format!("no key at position {at}"))?;
                    let mut sc = dot(qh, &k[kh * hd..(kh + 1) * hd]) * scale;
                    if let Some((table, rel)) = &reach.rel {
                        let (d, extent) = (p - at, rel.extent as usize);
                        if d < extent {
                            sc += table[(t * heads + h) * extent + d];
                        }
                    }
                    scores.push(sc * tau);
                }
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                if max == f32::NEG_INFINITY {
                    out[h * hd..][..hd].fill(0.0);
                    lses[h] = f32::NEG_INFINITY;
                    continue;
                }
                let sum: f32 = scores.iter().map(|s| (s - max).exp()).sum();
                let row = &mut out[h * hd..][..hd];
                for (i, s) in scores.iter().enumerate() {
                    let at = first + i;
                    if *s == f32::NEG_INFINITY {
                        continue;
                    }
                    let w = (s - max).exp() / sum;
                    let v = lane.v[at].as_ref().ok_or("a key without its value")?;
                    for (o, v) in row.iter_mut().zip(&v[kh * hd..(kh + 1) * hd]) {
                        *o += w * v;
                    }
                }
                lses[h] = (max + sum.ln()) * std::f32::consts::LOG2_E;
            }
            Ok(())
        };
        par::try_rows2(
            &mut out,
            q.width,
            &mut lses,
            heads,
            2 * q.width * self.positions.iter().max().map_or(1, |&p| p as usize + 1),
            row,
        )?;
        let rows = q.rows;
        self.put(o, rows, out)?;
        if let Some(lse) = lse {
            self.put(lse, rows, lses)?;
        }
        Ok(())
    }

    /// Each lane's attention mass a key of its load's context, averaged over
    /// its last `observe` rows and over the model's `q_heads` query heads
    /// (this rank's heads attended, each a `1 / q_heads` share), added to
    /// `into`'s row, or to a zeroed one: a row a lane the op runs for.
    #[allow(clippy::too_many_arguments)]
    fn capture(
        &mut self,
        q: ValueId,
        cache: ValueId,
        hd: usize,
        q_heads: u32,
        scale: f32,
        observe: u32,
        into: Option<ValueId>,
        scores: ValueId,
    ) -> Result<(), String> {
        let (context, _) = self.context.ok_or(
            "a score capture is a mass a key of the load's context, and this forward was \
             given no context (`Forward::at_context`)",
        )?;
        let Def::Cache(c) = self.trace.values[cache.0 as usize].def else {
            return Err("a score capture over no cache".into());
        };
        let context = context as usize;
        let q = self.floats(q)?;
        // each capturing lane's token rows, in lane order
        let mut lanes: Vec<(usize, Vec<usize>)> = Vec::new();
        for t in 0..q.rows {
            let Some(seat) = self.seat(t) else {
                continue;
            };
            match lanes.iter_mut().find(|(s, _)| *s == seat) {
                Some((_, rows)) => rows.push(t),
                None => lanes.push((seat, vec![t])),
            }
        }
        let mut out = match into {
            Some(into) => {
                let prior = self.floats(into)?;
                if prior.v.len() != lanes.len() * context {
                    return Err(format!(
                        "the rows a score capture adds into hold {} keys, and {} lanes of the \
                         context {}",
                        prior.v.len(),
                        lanes.len(),
                        lanes.len() * context
                    ));
                }
                prior.v.to_vec()
            }
            None => vec![0.0; lanes.len() * context],
        };
        let heads = q.width / hd;
        for ((seat, rows), out) in lanes.iter().zip(out.chunks_mut(context.max(1))) {
            let lane = &self.seats[*seat][c as usize];
            let kv_heads = (lane.k.iter().flatten().next()).map_or(1, |k| k.len() / hd);
            let group = heads / kv_heads.max(1);
            let observed = &rows[rows.len().saturating_sub(observe as usize)..];
            let share = 1.0 / (observed.len() as f32 * q_heads as f32);
            for &t in observed {
                let p = self.positions[t] as usize;
                for h in 0..heads {
                    let qh = &q.row(t)[h * hd..(h + 1) * hd];
                    let kh = h / group;
                    let mut s = Vec::with_capacity(p + 1);
                    for at in 0..=p {
                        let k = lane.k.get(at).and_then(Option::as_ref);
                        let k = k.ok_or_else(|| format!("no key at position {at}"))?;
                        s.push(dot(qh, &k[kh * hd..(kh + 1) * hd]) * scale);
                    }
                    let max = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let sum: f32 = s.iter().map(|s| (s - max).exp()).sum();
                    for (o, s) in out.iter_mut().zip(&s) {
                        *o += (s - max).exp() / sum * share;
                    }
                }
            }
        }
        self.put(scores, lanes.len(), out)
    }

    /// Each lane's key row `keys` summed a kv page of its load's.
    fn score_pages(&mut self, keys: ValueId, pages: ValueId) -> Result<(), String> {
        let (_, page_size) = self.context.ok_or(
            "a page's score sums the load's pages, and this forward was given no page size \
             (`Forward::at_context`)",
        )?;
        let keys = self.floats(keys)?;
        let rows = keys.rows;
        let summed: Vec<f32> = (0..rows)
            .flat_map(|row| keys.row(row).chunks(page_size.max(1) as usize))
            .map(|page| page.iter().sum())
            .collect();
        self.put(pages, rows, summed)
    }

    fn elemwise(&mut self, op: &Elemwise) -> Result<(), String> {
        match *op {
            Elemwise::Rope {
                q,
                k,
                positions,
                head_dim,
                theta,
                turn,
                ref freqs,
                q_out,
                k_out,
            } => {
                // (a stated table: pair i turns at position * inv_freq[i], its cos and sin
                // scaled by mscale, as the CUDA rope does)
                let hd = head_dim as usize;
                let stated = freqs.as_ref().map(|f| &f.inv_freq[..]);
                let pairs = pictures::pairs(turn, hd, theta, stated);
                let m = match (freqs, turn) {
                    (Some(freqs), _) => freqs.mscale,
                    (
                        None,
                        Turn::Yarn {
                            attention_factor, ..
                        },
                    ) => attention_factor,
                    _ => 1.0,
                };
                let at = self.ints(positions)?;
                let axes = if matches!(turn, Turn::Mrope { .. }) {
                    3
                } else {
                    1
                };
                if at.width != axes {
                    return Err(format!(
                        "positions of {} numbers, turned by {axes}",
                        at.width
                    ));
                }
                let pos = at.v.to_vec();
                let turned = |rows: &Rows<'_>| {
                    let mut v = rows.v.to_vec();
                    for (row, p) in v.chunks_mut(rows.width.max(1)).zip(pos.chunks(axes)) {
                        for head in row.chunks_exact_mut(hd) {
                            for pair in &pairs {
                                let (sin, cos) = (p[pair.axis] as f32 * pair.inv).sin_cos();
                                let (sin, cos) = (sin * m, cos * m);
                                let (a, b) = (head[pair.a], head[pair.b]);
                                head[pair.a] = a * cos - b * sin;
                                head[pair.b] = b * cos + a * sin;
                            }
                        }
                    }
                    (rows.rows, v)
                };
                let (rows, qv) = turned(&self.floats(q)?);
                let kv = k.map(|k| self.floats(k).map(|k| turned(&k))).transpose()?;
                self.put(q_out, rows, qv)?;
                if let (Some((rows, kv)), Some(k_out)) = (kv, k_out) {
                    self.put(k_out, rows, kv)?;
                }
                Ok(())
            }
            _ => self.elemwise_more(op),
        }
    }

    fn gather(&mut self, op: &Gather) -> Result<(), String> {
        match op {
            Gather::Slice {
                x,
                offset,
                width,
                y,
            } => {
                let a = self.floats(*x)?;
                let (off, w) = (*offset as usize, *width as usize);
                if off + w > a.width {
                    return Err(format!(
                        "gather.slice {off}..{} exceeds width {}",
                        off + w,
                        a.width
                    ));
                }
                let mut out = Vec::with_capacity(a.rows * w);
                for t in 0..a.rows {
                    out.extend_from_slice(&a.row(t)[off..off + w]);
                }
                let rows = a.rows;
                return self.put(*y, rows, out);
            }
            Gather::Transpose { x, dims, perm, y } => {
                let a = self.floats(*x)?;
                let rank = dims.len();
                let mut in_strides = vec![1usize; rank];
                for i in (0..rank.saturating_sub(1)).rev() {
                    in_strides[i] = in_strides[i + 1] * dims[i + 1] as usize;
                }
                let out_dims: Vec<usize> = perm
                    .iter()
                    .map(|&p| dims[usize::from(p)] as usize)
                    .collect();
                let out_strides: Vec<usize> =
                    perm.iter().map(|&p| in_strides[usize::from(p)]).collect();
                let width = a.width;
                let mut out = Vec::with_capacity(a.rows * width);
                for t in 0..a.rows {
                    let row = a.row(t);
                    for i in 0..width {
                        let mut rem = i;
                        let mut src_i = 0usize;
                        for ax in (0..rank).rev() {
                            let coord = rem % out_dims[ax];
                            rem /= out_dims[ax];
                            src_i += coord * out_strides[ax];
                        }
                        out.push(row[src_i]);
                    }
                }
                let rows = a.rows;
                return self.put(*y, rows, out);
            }
            Gather::SplitCols { x, widths, outs } => {
                fn split<T: Copy>(rows: usize, v: &[T], widths: &[u32], i: usize) -> Vec<T> {
                    let before = |i: usize| widths[..i].iter().map(|&w| w as usize).sum::<usize>();
                    let wide = before(widths.len()).max(1);
                    (0..rows)
                        .flat_map(|t| &v[t * wide..][before(i)..before(i + 1)])
                        .copied()
                        .collect()
                }
                let (rows, width) = match self.held(*x)? {
                    Held::Floats { rows, width, .. } | Held::Ints { rows, width, .. } => {
                        (*rows, *width)
                    }
                    Held::Opaque => return Err("a split of no rows".into()),
                };
                if width != widths.iter().map(|&w| w as usize).sum::<usize>()
                    || widths.len() != outs.len()
                {
                    return Err(format!("a {width} wide row cannot split into {widths:?}"));
                }
                for (i, &out) in outs.iter().enumerate() {
                    if let Ok(p) = self.ints(*x) {
                        let part = split(rows, p.v, widths, i);
                        self.put_ints(out, rows, widths[i] as usize, part);
                    } else {
                        let part = split(rows, self.floats(*x)?.v, widths, i);
                        self.put(out, rows, part)?;
                    }
                }
                return Ok(());
            }
            Gather::SplitHeads {
                x,
                heads,
                left_dim,
                right_dim,
                left,
                right,
            } => {
                let p = self.floats(*x)?;
                let (h, ld, rd) = (*heads as usize, *left_dim as usize, *right_dim as usize);
                let stride = ld + rd;
                if p.width != h * stride {
                    return Err(format!(
                        "a {} wide row cannot split into {h} heads of ({ld}, {rd})",
                        p.width
                    ));
                }
                let (mut ls, mut rs) = (
                    Vec::with_capacity(p.rows * h * ld),
                    Vec::with_capacity(p.rows * h * rd),
                );
                for unit in p.v.chunks(stride) {
                    ls.extend_from_slice(&unit[..ld]);
                    rs.extend_from_slice(&unit[ld..]);
                }
                let rows = p.rows;
                self.put(*left, rows, ls)?;
                return self.put(*right, rows, rs);
            }
            Gather::SplitQkvPadded {
                packed,
                heads,
                widths,
                head_dim,
                q,
                k,
                v,
            } => {
                let p = self.floats(*packed)?;
                let [q_heads, kv_heads] = heads.map(|n| n as usize);
                let [qk, vw] = widths.map(|n| n as usize);
                let (rows, hd) = (p.rows, *head_dim as usize);
                let parts = [(*q, q_heads, qk), (*k, kv_heads, qk), (*v, kv_heads, vw)];
                let wide: usize = parts.iter().map(|(_, heads, w)| heads * w).sum();
                if p.width != wide || qk.max(vw) > hd {
                    return Err(format!(
                        "a {} wide row cannot split into {heads:?} heads of {widths:?} in {hd}",
                        p.width
                    ));
                }
                let mut first = 0;
                let parts = parts.map(|(to, heads, w)| {
                    let mut out = vec![0.0; rows * heads * hd];
                    for (at, head) in out.chunks_mut(hd).enumerate() {
                        let from = first + at % heads * w;
                        head[..w].copy_from_slice(&p.row(at / heads)[from..][..w]);
                    }
                    first += heads * w;
                    (to, out)
                });
                for (to, out) in parts {
                    self.put(to, rows, out)?;
                }
                return Ok(());
            }
            _ => {}
        }
        match *op {
            Gather::Embed {
                ids,
                weights: None,
                table,
                scales: None,
                vocab,
                concat: false,
                y,
            } => {
                // A table of fewer rows than the vocabulary is this rank's
                // band of it, the bands in rank order: a token another band
                // holds looks up zeros, the ranks' rows summed after.
                let rank = self
                    .mesh
                    .map(|m| m.tp_rank)
                    .or_else(|| self.group.map(|g| g.rank))
                    .unwrap_or(0);
                let (ids, table) = (self.ints(ids)?, self.floats(table)?);
                let first = if table.rows < vocab as usize {
                    rank * table.rows
                } else {
                    0
                };
                // A row an id, the ids of a row (its routes) one after another.
                let rows = ids.v.len();
                let mut out = Vec::with_capacity(rows * table.width);
                for (r, &id) in ids.v.iter().enumerate() {
                    if self.dead(y, r) {
                        out.extend(std::iter::repeat_n(f32::NAN, table.width));
                        continue;
                    }
                    let id = usize::try_from(id).map_err(|_| "a negative token id")?;
                    if id >= vocab as usize {
                        return Err(format!("token {id} past the vocabulary"));
                    }
                    match id.checked_sub(first).filter(|at| *at < table.rows) {
                        Some(at) => out.extend_from_slice(table.row(at)),
                        None => out.extend(std::iter::repeat_n(0.0, table.width)),
                    }
                }
                self.put(y, rows, out)
            }
            // Each patch by its own image's grid; the bounds count the rows
            // of the fire, the first of them the first patch's here.
            Gather::GridTaps {
                positions,
                grids,
                segments,
                kind,
                side,
                ids,
                weights,
            } => {
                let (at, grids) = (self.ints(positions)?, self.ints(grids)?);
                let bounds = self.ints(segments)?.v;
                let (rows, taps) = (at.rows, kind.taps() as usize);
                let (mut out, mut weighed) = (vec![-1; rows * taps], vec![0.0; rows * taps]);
                for image in 0..grids.rows.min(bounds.len().saturating_sub(1)) {
                    let grid = &grids.v[image * 3..][..3];
                    let first = |bound: i32| ((bound - bounds[0]).max(0) as usize).min(rows);
                    for r in first(bounds[image])..first(bounds[image + 1]) {
                        let place = [at.v[r * 3 + 1], at.v[r * 3 + 2]];
                        for (t, (id, w)) in taps_of(kind, side as i32, place, [grid[1], grid[2]])
                            .into_iter()
                            .enumerate()
                        {
                            (out[r * taps + t], weighed[r * taps + t]) = (id, w);
                        }
                    }
                }
                self.put_ints(ids, rows, taps, out);
                self.put(weights, rows, weighed)
            }
            // Each row its ids' table rows, end to end.
            Gather::Embed {
                ids,
                weights: None,
                table,
                scales: None,
                vocab,
                concat: true,
                y,
            } => {
                let (ids, table) = (self.ints(ids)?, self.floats(table)?);
                if table.rows != vocab as usize {
                    return Err("a concatenating gather over a band of its table".into());
                }
                let mut out = Vec::with_capacity(ids.v.len() * table.width);
                for r in 0..ids.rows {
                    if self.dead(y, r) {
                        out.extend(std::iter::repeat_n(f32::NAN, ids.width * table.width));
                        continue;
                    }
                    for &id in ids.row(r) {
                        let id = usize::try_from(id)
                            .ok()
                            .filter(|&id| id < table.rows)
                            .ok_or_else(|| format!("id {id} past the table's {vocab} rows"))?;
                        out.extend_from_slice(table.row(id));
                    }
                }
                let rows = ids.rows;
                self.put(y, rows, out)
            }
            // Each row the sum of its taps' table rows, each times its
            // weight; a tap past the table is refused.
            Gather::Embed {
                ids,
                weights: Some(weights),
                table,
                scales: None,
                vocab,
                concat: false,
                y,
            } => {
                let ids_id = ids;
                let (ids, weights) = (self.ints(ids)?, self.floats(weights)?);
                let table = self.floats(table)?;
                if (ids.rows, ids.width) != (weights.rows, weights.width) {
                    return Err(format!(
                        "{} x {} taps and {} x {} weights; every tap is weighted",
                        ids.rows, ids.width, weights.rows, weights.width
                    ));
                }
                if table.rows < vocab as usize {
                    return Err(format!(
                        "a weighted gather reads a whole table of {vocab} rows, and this one \
                         holds {}",
                        table.rows
                    ));
                }
                let mut out = vec![0.0f32; ids.rows * table.width];
                for (r, row) in out.chunks_mut(table.width.max(1)).enumerate() {
                    if self.dead(y, r) {
                        continue;
                    }
                    for t in 0..ids.width {
                        let raw = ids.v[r * ids.width + t];
                        let at = usize::try_from(raw)
                            .ok()
                            .filter(|&at| at < vocab as usize)
                            .ok_or_else(|| {
                                format!(
                                    "a weighted gather's taps (value {}) read id {raw} at row \
                                     {r}, past the table's {vocab} rows",
                                    ids_id.0
                                )
                            })?;
                        let w = weights.v[r * weights.width + t];
                        for (o, v) in row.iter_mut().zip(table.row(at)) {
                            *o += w * v;
                        }
                    }
                }
                let rows = ids.rows;
                self.put(y, rows, out)
            }
            Gather::Rows { x, rows, y } => {
                // A negative row reads zeros.
                fn picked<T: Copy + Default>(v: &[T], width: usize, picks: &[i32]) -> Vec<T> {
                    (picks.iter())
                        .flat_map(|&r| {
                            let from = usize::try_from(r).ok().map(|r| &v[r * width..][..width]);
                            (0..width).map(move |i| from.map_or(T::default(), |row| row[i]))
                        })
                        .collect()
                }
                let picks = self.ints(rows)?;
                // (a routed token's picks lie together, a row each)
                let rows = picks.v.len();
                if let Ok(xs) = self.ints(x) {
                    let (width, out) = (xs.width, picked(xs.v, xs.width, picks.v));
                    self.put_ints(y, rows, width, out);
                    return Ok(());
                }
                let xs = self.floats(x)?;
                let out = picked(xs.v, xs.width, picks.v);
                self.put(y, rows, out)
            }
            _ => self.gather_more(op),
        }
    }

    fn linear(&mut self, op: &Linear) -> Result<(), String> {
        match *op {
            Linear::Matmul {
                act,
                w,
                input_scales: None,
                scales: None,
                quant: None,
                y,
                ..
            } => {
                let (a, w) = (self.floats(act)?, self.floats(w)?);
                if a.width != w.width {
                    return Err(format!("a product of {} by {}", a.width, w.width));
                }
                let keep_f64 = self
                    .pre_allreduce
                    .get(y.0 as usize)
                    .copied()
                    .unwrap_or(false);
                let (rows, n) = (a.rows, w.rows);
                // each product of a row by a weight row on its own, over the host's cores
                let product = |at: usize| dot_f64(a.row(at / n), w.row(at % n));
                if keep_f64 {
                    let mut out64 = vec![0.0f64; rows * n];
                    par::each(&mut out64, a.width, |at, o| *o = product(at));
                    let out32 = out64.iter().map(|&s| s as f32).collect();
                    self.f64_partials.insert(y, out64);
                    self.put(y, rows, out32)
                } else {
                    let mut out = vec![0.0f32; rows * n];
                    par::each(&mut out, a.width, |at, o| *o = product(at) as f32);
                    self.put(y, rows, out)
                }
            }
            // bias[row, h, d] = Σ_j r[row, h, j] · proj[j, d], f32.
            Linear::RelBias {
                x,
                w,
                heads,
                d_rel,
                extent,
                y,
            } => {
                let (r, w) = (self.floats(x)?, self.floats(w)?);
                let (heads, d_rel, extent) = (heads as usize, d_rel as usize, extent as usize);
                if r.width != heads * d_rel || w.v.len() != d_rel * extent {
                    return Err(format!(
                        "a relative bias of {} features a row over {} profile values",
                        r.width,
                        w.v.len()
                    ));
                }
                let mut out = vec![0.0f32; r.rows * heads * extent];
                for t in 0..r.rows {
                    for h in 0..heads {
                        let rr = &r.row(t)[h * d_rel..(h + 1) * d_rel];
                        let dst = &mut out[(t * heads + h) * extent..][..extent];
                        for (j, &rj) in rr.iter().enumerate() {
                            for (o, &pj) in dst.iter_mut().zip(&w.v[j * extent..(j + 1) * extent]) {
                                *o += rj * pj;
                            }
                        }
                    }
                }
                let rows = r.rows;
                self.put(y, rows, out)
            }
            Linear::BatchedMatmul {
                act,
                w,
                heads,
                k,
                n,
                w_transposed,
                y,
            } => {
                let (a, wb) = (self.floats(act)?, self.floats(w)?);
                let (h_cnt, k_len, n_len) = (heads as usize, k as usize, n as usize);
                if a.width != h_cnt * k_len {
                    return Err(format!(
                        "batched_matmul act width {} != heads {h_cnt} * k {k_len}",
                        a.width
                    ));
                }
                let mut out = Vec::with_capacity(a.rows * h_cnt * n_len);
                for t in 0..a.rows {
                    let a_row = a.row(t);
                    for h in 0..h_cnt {
                        let a_h = &a_row[h * k_len..(h + 1) * k_len];
                        let w_head_base = h * n_len * k_len;
                        for o in 0..n_len {
                            let mut acc = 0.0f32;
                            for ki in 0..k_len {
                                let w_val = if w_transposed {
                                    wb.v[w_head_base + o * k_len + ki]
                                } else {
                                    wb.v[w_head_base + ki * n_len + o]
                                };
                                acc += a_h[ki] * w_val;
                            }
                            out.push(acc);
                        }
                    }
                }
                let rows = a.rows;
                self.put(y, rows, out)
            }
            Linear::MixHeads {
                act,
                w,
                heads,
                n,
                d,
                w_transposed,
                y,
            } => {
                let (a, wb) = (self.floats(act)?, self.floats(w)?);
                let (h_cnt, n_len, d_len) = (heads as usize, n as usize, d as usize);
                if a.width != h_cnt * d_len || wb.v.len() != h_cnt * n_len {
                    return Err(format!(
                        "mix_heads: act {} wide and weight {} long, not {h_cnt} heads x {d_len} \
                         and {n_len} x {h_cnt}",
                        a.width,
                        wb.v.len()
                    ));
                }
                let mut out = vec![0.0f32; a.rows * n_len * d_len];
                for t in 0..a.rows {
                    let a_row = a.row(t);
                    let y_row = &mut out[t * n_len * d_len..(t + 1) * n_len * d_len];
                    for o in 0..n_len {
                        let y_o = &mut y_row[o * d_len..(o + 1) * d_len];
                        for h in 0..h_cnt {
                            let w_val = if w_transposed {
                                wb.v[o * h_cnt + h]
                            } else {
                                wb.v[h * n_len + o]
                            };
                            for (yi, ai) in y_o.iter_mut().zip(&a_row[h * d_len..(h + 1) * d_len]) {
                                *yi += w_val * ai;
                            }
                        }
                    }
                }
                let rows = a.rows;
                self.put(y, rows, out)
            }
            Linear::MoeRoute { .. } => self.moe_route(op),
            Linear::IndexedMatmul {
                x,
                bank,
                bias: None,
                routes,
                input_scales: None,
                quantized: false,
                quant: None,
                y,
            } => {
                // A bank the tensor ranks cut by its experts is this rank's
                // block of them, the blocks in rank order: a route another
                // block holds makes a row of zeros, the ranks' rows summed
                // after.
                let by_experts = match self.trace.values[bank.0 as usize].def {
                    Def::Weight(p) => matches!(
                        self.trace.params[p as usize].shard,
                        Split::Cut { axis: 0, .. }
                    ),
                    _ => false,
                };
                let rank = self
                    .mesh
                    .map(|m| m.tp_rank)
                    .or_else(|| self.group.map(|g| g.rank))
                    .unwrap_or(0);
                let (xs, bank, r) = (self.floats(x)?, self.floats(bank)?, self.ints(routes)?);
                let first = if by_experts { rank * bank.rows } else { 0 };
                let count = r.rows * r.width;
                let by_token = if xs.rows == count {
                    false
                } else if xs.rows == r.rows {
                    true
                } else {
                    return Err(format!(
                        "a select of {} rows over {} routes of {} tokens",
                        xs.rows, count, r.rows
                    ));
                };
                let n = bank.width / xs.width.max(1);
                let mut out = vec![0.0; count * n];
                for (route, &e) in r.v.iter().enumerate() {
                    let Ok(e) = usize::try_from(e) else {
                        continue;
                    };
                    let e = match e.checked_sub(first) {
                        Some(e) if e < bank.rows => e,
                        _ if by_experts => continue,
                        _ => return Err(format!("route to expert {e} of {}", bank.rows)),
                    };
                    let row = xs.row(if by_token { route / r.width } else { route });
                    let plane = bank.row(e);
                    for (o, w) in out[route * n..(route + 1) * n]
                        .iter_mut()
                        .zip(plane.chunks(xs.width))
                    {
                        *o = dot(row, w);
                    }
                }
                self.put(y, count, out)
            }
            Linear::WeightedSum {
                routed,
                weights,
                shared,
                y,
            } => {
                let r = self.floats(routed)?;
                let (w, shared) = (self.opt_floats(weights)?, self.opt_floats(shared)?);
                let rows = match (&w, &shared) {
                    (Some(w), _) => w.rows,
                    (None, Some(shared)) => shared.rows,
                    (None, None) => return Err("a sum of an unstated number of routes".into()),
                };
                let k = r.rows / rows.max(1);
                let mut out = vec![0.0; rows * r.width];
                for (t, out) in out.chunks_mut(r.width).enumerate() {
                    if let Some(shared) = &shared {
                        out.copy_from_slice(shared.row(t));
                    }
                    for j in 0..k {
                        let wt = w.as_ref().map_or(1.0, |w| w.v[t * k + j]);
                        for (o, v) in out.iter_mut().zip(r.row(t * k + j)) {
                            *o += wt * v;
                        }
                    }
                }
                self.put(y, rows, out)
            }
            // A row to each of its routes in turn, or, where the rows are
            // routed already, each to its own. A coded bank is held decoded.
            Linear::IndexedMatmul {
                x,
                bank,
                bias,
                routes,
                input_scales: None,
                quantized: _,
                quant: None,
                y,
            } => {
                let Def::Weight(p) = self.trace.values[bank.0 as usize].def else {
                    return Err("a bank that is no weight".into());
                };
                let experts = self.trace.params[p as usize].shape[0] as usize;
                let (x, routes) = (self.floats(x)?, self.ints(routes)?);
                let (bank, bias) = (self.floats(bank)?, self.opt_floats(bias)?);
                let (rows, plane) = (routes.v.len(), bank.v.len() / (experts * x.width));
                let each = rows / x.rows.max(1);
                let mut out = vec![f32::NAN; rows * plane];
                par::each(&mut out, x.width, |at, o| {
                    let (r, n) = (at / plane, at % plane);
                    if let Ok(e) = usize::try_from(routes.v[r]) {
                        let w = &bank.v[(e * plane + n) * x.width..][..x.width];
                        let sum = dot_f64(x.row(r / each), w) as f32;
                        *o = sum + bias.as_ref().map_or(0.0, |b| b.row(e)[n]);
                    }
                });
                self.put(y, rows, out)
            }
            // A group's route is its own number, whatever the row: what reads them counts them.
            Linear::GroupRoutes { routes, .. } => {
                self.vals[routes.0 as usize] = Some(Held::Opaque);
                Ok(())
            }
            // Each group's slice of the row by its own plane of `w`.
            Linear::MatmulGrouped {
                x, w, groups, y, ..
            } => {
                let (x, w) = (self.floats(x)?, self.floats(w)?);
                let groups = groups as usize;
                let (of, plane) = (x.width / groups, w.rows / groups);
                let mut out = Vec::with_capacity(x.rows * w.rows);
                for r in 0..x.rows {
                    for g in 0..groups {
                        let slice = &x.row(r)[g * of..][..of];
                        out.extend((g * plane..(g + 1) * plane).map(|o| dot(slice, w.row(o))));
                    }
                }
                let rows = x.rows;
                self.put(y, rows, out)
            }
            _ => Err(format!("`{}` has no host forward", Operands::name(op))),
        }
    }

    fn collective_endpoint(
        &self,
        comm: poem_ir::CommId,
    ) -> Result<(usize, &Arc<Exchange>), String> {
        if let Some(mesh) = self.mesh
            && let Some(ep) = mesh.collective(comm)
        {
            return Ok(ep);
        }
        if let Some(group) = self.group {
            return Ok((group.rank, &group.exchange));
        }
        Err(format!(
            "a collective on {comm:?} with no bound group or mesh communicator"
        ))
    }

    fn collective(&mut self, op: &Collective) -> Result<(), String> {
        match *op {
            // Point-to-point pipeline send across stages.
            Collective::Send { x, comm, tag, .. } => {
                let mesh = self
                    .mesh
                    .ok_or_else(|| format!("Collective::Send on {comm:?} has no bound mesh"))?;
                let payload = match self.held(x)? {
                    Held::Floats { rows, width, v } => P2pPayload::Floats {
                        rows: *rows,
                        width: *width,
                        v: v.as_ref().clone(),
                    },
                    Held::Ints { rows, width, v } => P2pPayload::Ints {
                        rows: *rows,
                        width: *width,
                        v: v.clone(),
                    },
                    Held::Opaque => {
                        return Err(format!("Collective::Send cannot send opaque value {}", x.0));
                    }
                };
                mesh.send_p2p(comm, tag, payload)
            }
            // Point-to-point pipeline receive from upstream stage.
            Collective::Recv { comm, tag, y, .. } => {
                let mesh = self
                    .mesh
                    .ok_or_else(|| format!("Collective::Recv on {comm:?} has no bound mesh"))?;
                match mesh.recv_p2p(comm, tag)? {
                    P2pPayload::Floats { rows, width: _, v } => self.put(y, rows, v),
                    P2pPayload::Ints { rows, width, v } => {
                        self.put_ints(y, rows, width, v);
                        Ok(())
                    }
                }
            }
            // A sum's terms added in rank order, so every rank lands the
            // same bits.
            Collective::AllReduce { buf, buf_out, comm } => {
                #[cfg(not(target_arch = "wasm32"))]
                if let Some((_, client)) = self.mesh.and_then(|m| m.remote_collective(comm)) {
                    use comm::{CollectiveBackend, ReduceOp};
                    let held = self.floats(buf)?;
                    let rows = held.rows;
                    let mut data = held.v.to_vec();
                    client
                        .lock()
                        .map_err(|_| "remote collective mutex poisoned".to_string())?
                        .all_reduce_f32(comm, ReduceOp::Sum, &mut data)
                        .map_err(|e| format!("remote AllReduce on {comm:?}: {e}"))?;
                    return self.put(buf_out, rows, data);
                }
                let (rank, exchange) = self.collective_endpoint(comm)?;
                let resolved = self.resolve(buf)?;
                let held = self.floats(buf)?;
                let rows = held.rows;
                let mine64 = self
                    .f64_partials
                    .get(&resolved)
                    .cloned()
                    .unwrap_or_else(|| held.v.iter().map(|&x| f64::from(x)).collect());
                let all = exchange.all(rank, Post::Floats64 { rows, v: mine64 });
                let len = match &*all[0] {
                    Post::Floats64 { v, .. } => v.len(),
                    _ => return Err("a peer posted no f64 rows to AllReduce".into()),
                };
                let mut sum = vec![0.0f64; len];
                for post in &all {
                    let Post::Floats64 { v, .. } = &**post else {
                        return Err("a peer posted no rows to a sum".into());
                    };
                    if v.len() != sum.len() {
                        return Err("the ranks' terms differ in size".into());
                    }
                    for (s, &v) in sum.iter_mut().zip(v) {
                        *s += v;
                    }
                }
                let reduced: Vec<f32> = sum.into_iter().map(|s| s as f32).collect();
                self.put(buf_out, rows, reduced)
            }
            // Each row the ranks' shares of it side by side, in rank order.
            Collective::AllGather { x, y, comm } => {
                let (rank, exchange) = self.collective_endpoint(comm)?;
                let held = self.floats(x)?;
                let (rows, width, mine) = (held.rows, held.width, held.v.to_vec());
                let all = exchange.all(rank, Post::Floats { rows, v: mine });
                let mut out = Vec::with_capacity(rows * width * all.len());
                for t in 0..rows {
                    for post in &all {
                        let Post::Floats { v, .. } = &**post else {
                            return Err("a peer posted no rows to a gather".into());
                        };
                        out.extend_from_slice(&v[t * width..(t + 1) * width]);
                    }
                }
                self.put(y, rows, out)
            }
            Collective::Dispatch {
                x,
                routes,
                weights,
                top_k,
                layer,
                slots,
                comm,
                rows,
                local,
                row_weights,
                origin,
                counts,
                ..
            } => {
                let (rank, exchange) = self.collective_endpoint(comm)?;
                let xs = self.floats(x)?;
                let r = self.ints(routes)?;
                let w = self.opt_floats(weights)?;
                let k = top_k as usize;
                if r.width != k || r.rows != xs.rows {
                    return Err("routes are not [rows, top_k]".into());
                }
                let post = Post::Tokens {
                    rows: xs.rows,
                    x: xs.v.to_vec(),
                    routes: r.v.to_vec(),
                    weights: w.map_or(Vec::new(), |w| w.v.to_vec()),
                };
                let all = exchange.all(rank, post);
                let place = self
                    .placed
                    .get(&layer)
                    .ok_or("a dispatch of no placement")?;
                let slots = slots as usize;
                let tokens = (all.iter())
                    .map(|p| match &**p {
                        Post::Tokens { rows, .. } => *rows,
                        Post::Outputs { .. } | Post::Floats { .. } | Post::Floats64 { .. } => 0,
                    })
                    .max()
                    .unwrap_or(0);
                let cap = all.len() * tokens;
                let width = xs.width;
                let mut land = Vec::with_capacity(cap * width);
                let mut slot_of = Vec::with_capacity(cap * k);
                let mut landed_w = Vec::with_capacity(cap * k);
                let mut from = Vec::with_capacity(cap);
                let mut tally = vec![0i32; slots];
                for (s, post) in all.iter().enumerate() {
                    let Post::Tokens {
                        rows: n,
                        x,
                        routes,
                        weights,
                    } = &**post
                    else {
                        return Err(format!("rank {s} fired another collective"));
                    };
                    for t in 0..*n {
                        let here: Vec<i32> = (0..k)
                            .map(|j| {
                                let e = routes[t * k + j];
                                if e < 0 {
                                    return -1;
                                }
                                let row = &place.table[e as usize * place.stride..];
                                let replica = (s + t * k + j) % row[0] as usize;
                                let p = row[1 + replica] as usize;
                                if p / slots == rank {
                                    (p % slots) as i32
                                } else {
                                    -1
                                }
                            })
                            .collect();
                        if here.iter().all(|&l| l < 0) {
                            continue;
                        }
                        land.extend_from_slice(&x[t * width..(t + 1) * width]);
                        for (j, &l) in here.iter().enumerate() {
                            if l >= 0 {
                                tally[l as usize] += 1;
                            }
                            let wt = weights.get(t * k + j).copied().unwrap_or(0.0);
                            landed_w.push(if l >= 0 { wt } else { 0.0 });
                        }
                        slot_of.extend(here);
                        from.push((s * tokens + t) as i32);
                    }
                }
                land.resize(cap * width, f32::NAN);
                slot_of.resize(cap * k, -1);
                landed_w.resize(cap * k, 0.0);
                from.resize(cap, -1);
                self.put(rows, cap, land)?;
                self.put_ints(local, cap, k, slot_of);
                if let Some(rw) = row_weights {
                    self.put(rw, cap, landed_w)?;
                }
                self.put_ints(origin, cap, 1, from);
                self.put_ints(counts, slots, 1, tally);
                Ok(())
            }
            Collective::Combine {
                y,
                origin,
                local,
                top_k,
                comm,
                routed,
                ..
            } => {
                let (rank, exchange) = self.collective_endpoint(comm)?;
                let ys = self.floats(y)?;
                let k = top_k as usize;
                let post = Post::Outputs {
                    y: ys.v.to_vec(),
                    origin: self.ints(origin)?.v.to_vec(),
                    local: self.ints(local)?.v.to_vec(),
                };
                let width = ys.width;
                let all = exchange.all(rank, post);
                let cap = match &*all[rank] {
                    Post::Outputs { origin, .. } => origin.len(),
                    Post::Tokens { .. } | Post::Floats { .. } | Post::Floats64 { .. } => 0,
                };
                let tokens = cap / all.len();
                // This rank's tokens, `tokens` the most any rank brought:
                // its rows are read off the origins every rank returns.
                let mine = self.positions.len();
                if mine > tokens {
                    return Err(format!(
                        "{mine} tokens past the {tokens} a dispatch carried"
                    ));
                }
                let mut out = vec![f32::NAN; mine * k * width];
                for (d, post) in all.iter().enumerate() {
                    let Post::Outputs { y, origin, local } = &**post else {
                        return Err(format!("rank {d} fired another collective"));
                    };
                    for (i, &o) in origin.iter().enumerate() {
                        if o < 0 || o as usize / tokens != rank {
                            continue;
                        }
                        let t = o as usize % tokens;
                        for j in 0..k {
                            if local[i * k + j] < 0 {
                                continue;
                            }
                            let src = &y[(i * k + j) * width..(i * k + j + 1) * width];
                            out[(t * k + j) * width..(t * k + j + 1) * width].copy_from_slice(src);
                        }
                    }
                }
                self.put(routed, mine * k, out)
            }
            _ => Err(format!("`{}` has no host forward", Operands::name(op))),
        }
    }
}

/// The taps of the patch at `place`, `[row, column]`, of a grid of `of` into a table of `side`:
/// each entry and its weight, as [`TapKind`] says.
fn taps_of(kind: TapKind, side: i32, place: [i32; 2], of: [i32; 2]) -> Vec<(i32, f32)> {
    let last = side - 1;
    if kind == TapKind::Axes {
        return vec![(place[1].min(last), 1.0), (side + place[0].min(last), 1.0)];
    }
    let axis = |i: i32, n: i32| {
        let p = match kind {
            TapKind::Corners => i as f32 * last as f32 / (n - 1).max(1) as f32,
            _ => (i as f32 + 0.5) * side as f32 / n as f32 - 0.5,
        };
        let f = p - p.floor();
        [(p.floor() as i32, 1.0 - f), (p.floor() as i32 + 1, f)].map(|(entry, w)| {
            let off = kind == TapKind::CentresZeros && !(0..side).contains(&entry);
            (entry.clamp(0, last), if off { 0.0 } else { w })
        })
    };
    let (rows, cols) = (axis(place[0], of[0]), axis(place[1], of[1]));
    rows.iter()
        .flat_map(|&(r, wr)| cols.map(|(c, wc)| (r * side + c, wr * wc)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use poem_ir::{Output as IrOutput, Param, ParamLayout, ParamPlacement, UnaryOp};

    /// A table of 0, 1, 2 a side read down four patches: torch's `interpolate` for the two it has.
    #[test]
    fn a_stretched_table_reads_as_its_kind_says() {
        for (kind, want) in [
            (TapKind::Corners, [0.0, 2.0 / 3.0, 4.0 / 3.0, 2.0]),
            (TapKind::CentresEdge, [0.0, 0.625, 1.375, 2.0]),
            (TapKind::CentresZeros, [0.0, 0.625, 1.375, 1.75]),
        ] {
            for (i, want) in want.into_iter().enumerate() {
                let taps = taps_of(kind, 3, [i as i32, 1], [4, 3]);
                let got: f32 = taps.iter().map(|&(id, w)| (id / 3) as f32 * w).sum();
                assert!((got - want).abs() < 1e-6, "{kind:?} {i}: {got}, not {want}");
            }
        }
    }

    #[test]
    fn fused_region_runs_through_poem_loop_interpreter() {
        // Build a minimal trace: Embed -> Act(Silu) -> Softcap so chain::fold produces a Fused::Region.
        let mut trace = Trace {
            name: "cpu_region_test".into(),
            platform: poem_ir::Platform::Cuda,
            params: Vec::new(),
            caches: Vec::new(),
            values: Vec::new(),
            nodes: Vec::new(),
            outputs: Vec::new(),
            drafter: None,
            facts: poem_ir::Facts::default(),
            inputs: Vec::new(),
            covers: Vec::new(),
            banks: Vec::new(),
            drafting: Default::default(),
            token_rows: Vec::new(),
            patches: None,
            ragged_axes: Vec::new(),
        };
        let w = 8u64;
        trace.params.push(Param {
            name: "embed".into(),
            shape: vec![4, w],
            dtype: Dtype::Bf16,
            shard: Split::Replicated,
            layout: ParamLayout::Natural,
            placement: ParamPlacement::Device,
            experts: None,
            format: None,
        });
        let push_val =
            |trace: &mut Trace, def: Def, rows: Dim, cols: u64, dtype: Dtype| -> ValueId {
                let id = ValueId(trace.values.len() as u32);
                trace.values.push(poem_ir::ValueDecl {
                    def,
                    ty: Ty::Tensor {
                        shape: vec![rows, Dim::Const(cols)],
                        dtype,
                    },
                });
                id
            };
        let ids = push_val(
            &mut trace,
            Def::Input(RuntimeInput::Tokens),
            Dim::Tokens,
            1,
            Dtype::I32,
        );
        let table = push_val(&mut trace, Def::Weight(0), Dim::Const(4), w, Dtype::Bf16);
        let e = push_val(&mut trace, Def::Op(0), Dim::Tokens, w, Dtype::Bf16);
        trace.nodes.push(poem_ir::Node {
            op: Operation::Gather(Gather::Embed {
                ids,
                weights: None,
                table,
                scales: None,
                vocab: 4,
                concat: false,
                y: e,
            }),
            guard: Guard::Always,
        });
        let a = push_val(&mut trace, Def::Op(1), Dim::Tokens, w, Dtype::Bf16);
        trace.nodes.push(poem_ir::Node {
            op: Operation::Elemwise(Elemwise::Unary {
                x: e,
                op: UnaryOp::Silu,
                y: a,
            }),
            guard: Guard::Always,
        });
        let y = push_val(&mut trace, Def::Op(2), Dim::Tokens, w, Dtype::Bf16);
        trace.nodes.push(poem_ir::Node {
            op: Operation::Elemwise(Elemwise::Binary {
                x: a,
                y: e,
                op: poem_ir::BinaryOp::Add,
                z: y,
            }),
            guard: Guard::Always,
        });
        trace.outputs.push(IrOutput {
            name: "out".into(),
            value: y,
            grid: None,
            planes: Vec::new(),
        });

        let weights = |_name: &str, n: usize| -> Vec<f32> {
            (0..n).map(|i| ((i as f32) - 12.0) * 0.125).collect()
        };

        let mut unfused = Forward::new(trace.clone(), None, &weights).expect("unfused forward");
        let want = unfused.step(&[0, 2, 3], 0, 0).expect("unfused step");

        let (folded_trace, regions) =
            poem_compiler::fuse::cover::annotate_chains(trace, &|_region, _ins, _outs| true);
        assert!(
            folded_trace.covers.iter().any(|c| c
                .candidates
                .iter()
                .any(|cand| matches!(cand.binding, Binding::SynthRegion(_)))),
            "expected annotate_chains to produce a Binding::SynthRegion cover"
        );
        let mut folded = Forward::new(folded_trace, None, &weights)
            .expect("folded forward")
            .with_regions(regions);
        let got = folded.step(&[0, 2, 3], 0, 0).expect("folded step");

        assert_eq!(got.len(), want.len());
        match (&got[0].values, &want[0].values) {
            (Values::F32(g), Values::F32(w)) => {
                assert_eq!(g.len(), w.len());
                for (i, (gv, wv)) in g.iter().zip(w).enumerate() {
                    assert!(
                        (gv - wv).abs() <= 1e-2,
                        "mismatch at {i}: got {gv}, want {wv}"
                    );
                }
            }
            other => panic!("unexpected output values: {other:?}"),
        }
    }
}
