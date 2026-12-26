use crate::kernels_slang::Tensor;
use crate::kernels_slang::linear::moe::select::RoutedScratch;
use poem_compiler::{ArenaMap, Budget, Budgets, CompiledModel, Fallback, FireRows};
use poem_exec::fire::fallback;
use poem_exec::store::arena::rect;
use poem_ir::{Attn, Def, Dim, Dtype, Linear, Operation, Trace, Ty, ValueId};

use crate::store::kv::Paging;

use crate::backend::{GpuApi, Tactics};
use crate::error::Result;
use crate::handles::Handles;

const ALIGN: u64 = 256;

#[derive(Clone, Copy, Debug)]
struct Room {
    at: u64,
    rows: u32,
    width: u32,
    dtype: Dtype,
}

impl Room {
    fn lay(at: &mut u64, rows: u64, width: u64, dtype: Dtype) -> Room {
        let start = at.next_multiple_of(ALIGN);
        let room = Room {
            at: start,
            rows: u32::try_from(rows).unwrap_or(u32::MAX),
            width: u32::try_from(width).unwrap_or(u32::MAX),
            dtype,
        };
        *at = start + room.bytes();
        room
    }

    fn bytes(&self) -> u64 {
        u64::from(self.rows) * u64::from(self.width) * self.dtype.bytes_ceil()
    }

    fn bind<B: GpuApi>(
        &self,
        handles: &Handles<B>,
        plane: &B::Buffer,
        base: u64,
    ) -> Result<Tensor> {
        Ok(Tensor::new(
            handles.bind(plane, base + self.at, self.bytes())?,
            self.rows,
            self.width,
            self.dtype,
        ))
    }
}

#[derive(Clone, Copy, Debug)]
struct SplitRooms {
    part_out: Room,
    part_lse: Room,
}

/// Partial rows a decode of `heads` heads at up to `rows` rows writes when
/// split across `groups` workgroups (`crate::kernels_slang::attn::sdpa::decode`).
fn split_rows(groups: u32, heads: u32, rows: u32) -> u64 {
    (1..=rows)
        .take_while(|r| u64::from(*r) * u64::from(heads) < u64::from(groups))
        .map(|r| u64::from(r) * u64::from(groups.div_ceil(r * heads)))
        .max()
        .unwrap_or(0)
}

#[derive(Clone, Copy, Debug)]
struct CopyRoom {
    at: u64,
    bytes: u64,
}

#[derive(Clone, Copy, Debug)]
struct Routed {
    perm: Room,
    row_expert: Room,
    tile_expert: Room,
    inv: Room,
    x: Room,
    y: Room,
}

/// Where a fire's kernel scratch lies, as offsets from the start of its
/// rooms: laid statically from the compiled model at one rung's width (the
/// ceiling of the fires that rung holds), and bound in the pool's
/// activation span at the place the rung's carve takes ([`crate::arena`]).
#[derive(Clone, Debug, Default)]
pub struct Rooms {
    routed: Option<Routed>,

    index: Option<Room>,

    split: Option<SplitRooms>,

    spatial: Option<Room>,

    /// The softmaxes a channel attention lands: a row a (clip, channel), an
    /// f32 a channel of its group.
    channels: Option<Room>,
    /// The distances a relative-position attention projects, a row each.
    distances: Option<Room>,

    /// A residual blend's running sum over candidates that are not stacked.
    blend: Option<Room>,

    /// A score capture's normalisers: a maximum and an inverse sum for each
    /// (capturing lane, query head, observed row), a lane of the rung's
    /// fires a row.
    score: Option<Room>,

    /// The logits a projection whose bank outgrows one binding lands a run
    /// of its rows at a time, side by side, before they take their columns.
    logits: Option<Room>,

    copy: Option<CopyRoom>,

    bytes: u64,
}

impl Rooms {
    /// The rooms fires of at most `tokens` tokens (and as many lanes) take,
    /// `map` the arena carved for them and `budgets` the load's: every room
    /// sized by the same walk of the trace at that width.
    #[allow(clippy::too_many_arguments)]
    pub fn lay<T: Tactics + ?Sized>(
        trace: &Trace,
        compiled: &CompiledModel,
        map: &ArenaMap,
        budgets: &Budgets,
        tokens: u32,
        paging: Paging,
        tuning: &T,
        routers: &[u32],
        planes: &[u64],
        max_buffer: u64,
    ) -> Rooms {
        let budget = &budgets.tokens;
        let narrow = narrowed(budget, tokens);
        let ceiling = FireRows {
            tokens: u64::from(narrow.max_tokens),
            lanes: u64::from(narrow.max_lanes),
            patches: u64::from(budgets.max_patches()),
            images: u64::from(budgets.max_images()),
            voxels: u64::from(budgets.max_voxels()),
            clips: u64::from(budgets.max_clips()),
            readouts: poem_compiler::arena::readouts_ceiling(&narrow),
        };
        let of = |id: ValueId| rect(map, id, ceiling);

        let (mut sorted, mut pairs, mut routed_k, mut routed_n) = (0u64, 0u64, 0u64, 0u64);
        for node in &trace.nodes {
            let Operation::Linear(op) = &node.op else {
                continue;
            };
            match op {
                Linear::IndexedMatmul {
                    x,
                    routes,
                    y,
                    bias: Some(_),
                    quantized: false,
                    quant: None,
                    ..
                }
                | Linear::IndexedMatmul {
                    x,
                    routes,
                    y,
                    bias: None,
                    quantized: true,
                    quant: None,
                    ..
                } => {
                    let (Some(x), Some(y)) = (of(*x), of(*y)) else {
                        continue;
                    };
                    let experts = routers.get(routes.0 as usize).copied().unwrap_or(0);
                    if experts == 0 {
                        continue;
                    }

                    if tuning.moe_tile_rows(y.rows, experts) <= 1 {
                        continue;
                    }
                    let rows = tuning.moe_sorted_rows(y.rows, experts);
                    sorted = sorted.max(u64::from(rows));
                    pairs = pairs.max(u64::from(y.rows));
                    routed_k = routed_k.max(u64::from(x.width));
                    routed_n = routed_n.max(u64::from(y.width));
                }
                _ => {}
            }
        }

        let routed = (sorted > 0).then(|| {
            let mut at = 0u64;
            Routed {
                perm: Room::lay(&mut at, 1, sorted, Dtype::I32),
                row_expert: Room::lay(&mut at, 1, sorted, Dtype::I32),

                tile_expert: Room::lay(&mut at, 1, sorted, Dtype::I32),
                inv: Room::lay(&mut at, 1, pairs, Dtype::I32),
                x: Room::lay(&mut at, sorted, routed_k, Dtype::Bf16),
                y: Room::lay(&mut at, sorted, routed_n, Dtype::Bf16),
            }
        });

        let index = trace
            .nodes
            .iter()
            .filter_map(|node| match &node.op {
                Operation::Attn(Attn::IndexTopk {
                    selection,
                    score,
                    heads,
                    ratio,
                    ..
                }) => {
                    let keys = u64::from(paging.pages_per_slot) * u64::from(paging.page_size);
                    // Each head's blocks, or a score a key.
                    let scored = match score {
                        poem_ir::IndexScore::BlockMax => {
                            u64::from(*heads) * keys.div_ceil(u64::from(*ratio).max(1))
                        }
                        poem_ir::IndexScore::Pooled | poem_ir::IndexScore::PooledTokens => keys,
                    };
                    of(*selection).map(|rect| (u64::from(rect.rows), scored))
                }
                _ => None,
            })
            .reduce(|a, b| (a.0.max(b.0), a.1.max(b.1)))
            .filter(|&(rows, scored)| rows > 0 && scored > 0)
            .map(|(rows, scored)| {
                let mut at = 0u64;
                Room::lay(&mut at, rows, scored, Dtype::F32)
            });

        let split = trace
            .nodes
            .iter()
            .filter_map(|node| match &node.op {
                Operation::Attn(Attn::Paged {
                    o,
                    head_dim,
                    causal: true,
                    floor: None,
                    selection: None,
                    bias: None,
                    selected: None,
                    rel: None,
                    ..
                }) => of(*o).map(|rect| (rect.width, rect.rows, *head_dim)),
                _ => None,
            })
            .filter(|(width, _, head_dim)| *width > 0 && *head_dim > 0 && width % head_dim == 0)
            .map(|(width, rows, head_dim)| {
                let heads = width / head_dim;
                let slices = split_rows(tuning.sdpa_split_groups(), heads, rows);
                (slices * u64::from(width), slices * u64::from(heads))
            })
            .reduce(|a, b| (a.0.max(b.0), a.1.max(b.1)))
            .filter(|(out, _)| *out > 0)
            .map(|(out, lse)| {
                let mut at = 0u64;
                SplitRooms {
                    part_out: Room::lay(&mut at, 1, out, Dtype::F32),
                    part_lse: Room::lay(&mut at, 1, lse, Dtype::F32),
                }
            });

        let spatial = trace
            .nodes
            .iter()
            .filter_map(|node| match &node.op {
                Operation::Conv(poem_ir::Conv::GroupNorm { groups, .. }) => Some(*groups),
                _ => None,
            })
            .max()
            .filter(|groups| *groups > 0)
            .map(|groups| {
                let clips = budgets.max_clips().max(1);
                let floats = crate::kernels_slang::conv::group_norm::scratch_floats(clips, groups);
                let mut at = 0u64;
                Room::lay(&mut at, floats.div_ceil(4).max(1), 4, Dtype::F32)
            });

        let channels = (trace.nodes.iter())
            .filter_map(|node| match &node.op {
                Operation::Attn(Attn::Channel { q, head_dim, .. }) => {
                    Some(u64::from(of(*q)?.width) * u64::from(*head_dim))
                }
                _ => None,
            })
            .max()
            .map(|floats| {
                let clips = u64::from(budgets.max_clips().max(1));
                Room::lay(&mut 0, clips, floats, Dtype::F32)
            });

        let blend = (trace.covers.iter())
            .flat_map(|cover| &cover.candidates)
            .filter_map(|cand| cand.call.as_ref())
            // (a prefix, a norm, a projection, then two blocks or more)
            .filter(|call| call.symbol == "fused.res_blend" && call.ins.len() > 4)
            .filter_map(|call| of(call.outs.first().copied().flatten()?))
            .map(|rect| (u64::from(rect.rows), u64::from(rect.width)))
            .reduce(|a, b| (a.0.max(b.0), a.1.max(b.1)))
            .map(|(rows, width)| {
                let head = u64::from(crate::kernels_slang::elemwise::blend::HEAD);
                Room::lay(&mut 0, rows, width + head, Dtype::F32)
            });

        let distances = (trace.nodes.iter())
            .filter_map(|node| match &node.op {
                Operation::Attn(Attn::RelPos { q, chunks, .. }) => {
                    let rect = of(*q)?;
                    let rows = crate::kernels_slang::attn::rel_pos::table_rows(rect.rows, *chunks);
                    Some((u64::from(rows), u64::from(rect.width)))
                }
                _ => None,
            })
            .max_by_key(|(rows, width)| rows * width)
            .map(|(rows, width)| Room::lay(&mut 0, rows, width, Dtype::F32));

        let score = trace
            .nodes
            .iter()
            .filter_map(|node| match &node.op {
                Operation::Attn(Attn::ScoreCapture {
                    q,
                    head_dim,
                    observe,
                    ..
                }) => of(*q).map(|rect| (rect.width / (*head_dim).max(1), *observe)),
                _ => None,
            })
            .map(|(heads, observe)| {
                crate::kernels_slang::attn::score::stats_floats(1, heads, observe)
            })
            .max()
            .filter(|floats| *floats > 0)
            .map(|floats| {
                let mut at = 0u64;
                Room::lay(&mut at, u64::from(narrow.max_lanes), floats, Dtype::F32)
            });

        let logits = trace
            .nodes
            .iter()
            .filter_map(|node| match &node.op {
                Operation::Linear(Linear::Matmul {
                    w, y, logits: true, ..
                }) => match trace.values.get(w.0 as usize).map(|decl| &decl.def) {
                    Some(Def::Weight(at))
                        if planes
                            .get(*at as usize)
                            .is_some_and(|bytes| *bytes > max_buffer) =>
                    {
                        of(*y)
                    }
                    _ => None,
                },
                _ => None,
            })
            .max_by_key(|rect| rect.bytes)
            .map(|rect| {
                let mut at = 0u64;
                Room::lay(
                    &mut at,
                    u64::from(rect.rows),
                    u64::from(rect.width),
                    rect.dtype,
                )
            });

        let union = routed
            .map_or(0, |r| r.y.at + r.y.bytes())
            .max(index.map_or(0, |r| r.at + r.bytes()))
            .max(split.map_or(0, |r| r.part_lse.at + r.part_lse.bytes()))
            .max(spatial.map_or(0, |r| r.at + r.bytes()))
            .max(channels.map_or(0, |r| r.at + r.bytes()))
            .max(blend.map_or(0, |r| r.at + r.bytes()))
            .max(distances.map_or(0, |r| r.at + r.bytes()))
            .max(score.map_or(0, |r| r.at + r.bytes()))
            .max(logits.map_or(0, |r| r.at + r.bytes()));

        let copy =
            copy_ceiling(trace, compiled, map, budget, narrow.max_tokens).map(|bytes| CopyRoom {
                at: union.next_multiple_of(ALIGN),
                bytes,
            });

        let bytes = copy.map_or(union, |room| room.at + room.bytes);

        Rooms {
            routed,
            index,
            split,
            spatial,
            channels,
            blend,
            distances,
            score,
            logits,
            copy,
            bytes,
        }
    }

    /// The bytes every room spans together.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
}

/// `budget` for fires of at most `tokens` tokens and as many lanes, as
/// `poem_compiler::arena_rung` narrows it for that rung's carve; the budget
/// itself where `tokens` is its own ceiling or more.
#[must_use]
pub fn narrowed(budget: &Budget, tokens: u32) -> Budget {
    if tokens >= budget.max_tokens {
        return budget.clone();
    }
    let mut narrow = budget.clone();
    narrow.max_tokens = narrow.max_tokens.min(tokens);
    narrow.max_lanes = narrow.max_lanes.min(tokens);
    narrow.buckets.retain(|&rows| rows <= tokens);
    narrow
}

/// One fire's rooms where they lie: a rung's [`Rooms`] at `base` of the
/// span's buffer.
pub struct FireScratch<'a, B: GpuApi> {
    rooms: &'a Rooms,
    plane: &'a B::Buffer,
    base: u64,
    capacity: &'a [u32],
    routers: &'a [u32],
}

impl<B: GpuApi> Clone for FireScratch<'_, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<B: GpuApi> Copy for FireScratch<'_, B> {}

impl<'a, B: GpuApi> FireScratch<'a, B> {
    /// `rooms` at `base` of `plane`; `capacity` the rows each value's
    /// placement holds in the carve the fire takes, `routers` each route
    /// value's expert count.
    #[must_use]
    pub fn new(
        rooms: &'a Rooms,
        plane: &'a B::Buffer,
        base: u64,
        capacity: &'a [u32],
        routers: &'a [u32],
    ) -> FireScratch<'a, B> {
        FireScratch {
            rooms,
            plane,
            base,
            capacity,
            routers,
        }
    }

    fn bind(&self, handles: &Handles<B>, room: Room) -> Result<Tensor> {
        room.bind(handles, self.plane, self.base)
    }

    pub fn spatial_moments(
        &self,
        handles: &Handles<B>,
        clips: u32,
        groups: u32,
    ) -> Option<Result<(Tensor, Tensor)>> {
        let room = self.rooms.spatial?;
        let splits = crate::kernels_slang::conv::group_norm::SPLITS;
        let partial_floats = u64::from(clips) * u64::from(splits) * u64::from(groups) * 4;
        let stat_floats = u64::from(clips) * u64::from(groups) * 2;
        if partial_floats + stat_floats > u64::from(room.rows) * u64::from(room.width) {
            return None;
        }
        let partials = Room {
            at: room.at,
            rows: u32::try_from(u64::from(clips) * u64::from(splits)).unwrap_or(u32::MAX),
            width: groups * 4,
            dtype: Dtype::F32,
        };
        let stats = Room {
            at: room.at + partials.bytes(),
            rows: clips,
            width: groups * 2,
            dtype: Dtype::F32,
        };
        Some((|| {
            Ok((self.bind(handles, partials)?, self.bind(handles, stats)?))
        })())
    }

    /// The softmaxes of `rows` (clip, channel) rows over groups of `dim`;
    /// `None` where the load reserved no room for them.
    pub fn channel_weights(
        &self,
        handles: &Handles<B>,
        rows: u32,
        dim: u32,
    ) -> Option<Result<Tensor>> {
        self.cut_room(handles, self.rooms.channels?, rows, dim)
    }

    /// The running sum of a blend of `rows` rows, `width` f32 each; `None`
    /// where the load reserved no room for it.
    pub fn blend_run(&self, handles: &Handles<B>, rows: u32, width: u32) -> Option<Result<Tensor>> {
        self.cut_room(handles, self.rooms.blend?, rows, width)
    }

    /// `rows` rows of `width` at the start of `room`; `None` past its end.
    fn cut_room(
        &self,
        handles: &Handles<B>,
        room: Room,
        rows: u32,
        width: u32,
    ) -> Option<Result<Tensor>> {
        let cut = Room {
            rows,
            width,
            ..room
        };
        (cut.bytes() <= room.bytes()).then(|| self.bind(handles, cut))
    }

    /// The table of `rows` distances of a `width`-wide relative-position
    /// attention; `None` where the load reserved no room for them.
    pub fn distances(&self, handles: &Handles<B>, rows: u32, width: u32) -> Option<Result<Tensor>> {
        self.cut_room(handles, self.rooms.distances?, rows, width)
    }

    #[must_use]
    pub fn capacity(&self, id: ValueId) -> u32 {
        self.capacity.get(id.0 as usize).copied().unwrap_or(0)
    }

    #[must_use]
    pub fn experts(&self, routes: ValueId) -> u32 {
        self.routers.get(routes.0 as usize).copied().unwrap_or(0)
    }

    pub fn copy(&self, handles: &Handles<B>, offset: u64, bytes: u64) -> Option<Result<u32>> {
        let room = self.rooms.copy?;
        if offset.saturating_add(bytes) > room.bytes {
            return None;
        }
        Some(handles.bind(self.plane, self.base + room.at + offset, bytes))
    }

    pub fn routed(&self, handles: &Handles<B>) -> Option<Result<RoutedScratch>> {
        let r = self.rooms.routed?;
        let mint = || {
            Ok(RoutedScratch {
                perm: self.bind(handles, r.perm)?,
                row_expert: self.bind(handles, r.row_expert)?,
                tile_expert: self.bind(handles, r.tile_expert)?,
                inv: self.bind(handles, r.inv)?,
                x: self.bind(handles, r.x)?,
                y: self.bind(handles, r.y)?,
            })
        };
        Some(mint())
    }

    /// A score capture's normalisers' room.
    pub fn score_stats(&self, handles: &Handles<B>) -> Option<Result<Tensor>> {
        Some(self.bind(handles, self.rooms.score?))
    }

    /// The room a projection whose bank outgrows one binding lands its
    /// logits in a run of rows at a time.
    pub fn logits(&self, handles: &Handles<B>) -> Option<Result<Tensor>> {
        Some(self.bind(handles, self.rooms.logits?))
    }

    pub fn index_scores(&self, handles: &Handles<B>) -> Option<Result<Tensor>> {
        Some(self.bind(handles, self.rooms.index?))
    }

    pub fn split(
        &self,
        handles: &Handles<B>,
    ) -> Option<Result<crate::kernels_slang::attn::sdpa::Split>> {
        let rooms = self.rooms.split?;
        Some((|| {
            Ok(crate::kernels_slang::attn::sdpa::Split {
                part_out: self.bind(handles, rooms.part_out)?,
                part_lse: self.bind(handles, rooms.part_lse)?,
            })
        })())
    }
}

/// The copy room's bytes: every region a fallback copies, its operands'
/// rows at the most rows such a region runs at, capped at `tokens` (a
/// rung's fires run no more), rectangles from `map`.
fn copy_ceiling(
    trace: &Trace,
    compiled: &CompiledModel,
    map: &ArenaMap,
    budget: &Budget,
    tokens: u32,
) -> Option<u64> {
    let lanes = u64::from(budget.max_lanes.min(tokens));
    let mut most = 0u64;
    for region in compiled.template() {
        let rows = compiled
            .fallback
            .rows
            .iter()
            .filter(|row| region.nodes.contains(&row.node) && row.fallback == Fallback::Copy)
            .flat_map(|row| row.buckets.clone())
            .filter_map(|bucket| budget.buckets.get(bucket as usize).copied())
            .max()
            .or_else(|| {
                compiled
                    .fallback
                    .rows
                    .iter()
                    .any(|row| region.nodes.contains(&row.node) && row.fallback == Fallback::Copy)
                    .then_some(budget.max_tokens)
            });
        let Some(rows) = rows.map(|rows| rows.min(tokens)) else {
            continue;
        };
        if !fallback::copyable_mask(trace, compiled, &region.mask, crate::window::CARRIES) {
            continue;
        }
        let Some((ins, outs)) = fallback::operands(&trace.nodes, region) else {
            continue;
        };
        let mut seen: Vec<u64> = Vec::new();
        let mut at = 0u64;
        for id in ins.iter().chain(outs.iter()) {
            let Some(decl) = trace.values.get(id.0 as usize) else {
                continue;
            };
            if !matches!(
                &decl.ty,
                Ty::Tensor { shape, .. } if matches!(shape.first(), Some(Dim::Tokens))
            ) {
                continue;
            }
            let Some(rect) = rect(map, *id, FireRows::text_only(u64::from(rows), lanes)) else {
                continue;
            };
            if seen.contains(&rect.offset) {
                continue;
            }
            seen.push(rect.offset);
            let row = u64::from(rect.width) * rect.dtype.bytes_ceil();
            at = at.next_multiple_of(COPY_ALIGN) + u64::from(rows) * row;
        }
        most = most.max(at);
    }
    (most > 0).then_some(most)
}

const COPY_ALIGN: u64 = 16;

/// The decodes `trace` walks over a row's keys, whole or split: each one's
/// head width and whether it lands its LSE, once.
#[must_use]
pub fn decodes(trace: &Trace) -> Vec<(u32, bool)> {
    decodes_where(trace, |_| true)
}

/// The decodes of [`decodes`] over a sliding window: those whose keys may
/// lie in a ring (CONTRACT-BC 19), which take the kernels' ring form.
#[must_use]
pub fn windowed_decodes(trace: &Trace) -> Vec<(u32, bool)> {
    decodes_where(trace, |window| window.is_some())
}

fn decodes_where(trace: &Trace, keep: impl Fn(Option<u32>) -> bool) -> Vec<(u32, bool)> {
    let mut out: Vec<(u32, bool)> = Vec::new();
    for node in &trace.nodes {
        let Operation::Attn(Attn::Paged {
            head_dim,
            lse,
            window,
            causal: true,
            floor: None,
            selection: None,
            bias: None,
            selected: None,
            rel: None,
            ..
        }) = &node.op
        else {
            continue;
        };
        if !keep(*window) {
            continue;
        }
        let decode = (*head_dim, lse.is_some());
        if !out.contains(&decode) {
            out.push(decode);
        }
    }
    out
}

/// Each route value's expert count, 0 for every other value.
#[must_use]
pub fn routers(trace: &Trace) -> Vec<u32> {
    let mut out = vec![0u32; trace.values.len()];
    for node in &trace.nodes {
        let Operation::Linear(op) = &node.op else {
            continue;
        };
        let (routes, experts) = match op {
            Linear::MoeRoute {
                routes,
                experts,
                scale: None,
                score: poem_ir::RouteScore::Softmax,
                ..
            }
            | Linear::MoeRoute {
                routes,
                experts,
                scale: Some(_),
                score: poem_ir::RouteScore::Softmax,
                ..
            }
            | Linear::MoeRoute {
                routes,
                experts,
                score: poem_ir::RouteScore::Sigmoid { .. },
                ..
            }
            | Linear::MoeRoute {
                routes,
                experts,
                score: poem_ir::RouteScore::SqrtSoftplus { .. },
                ..
            }
            | Linear::MoeRoute {
                routes,
                experts,
                score: poem_ir::RouteScore::Hash { .. },
                ..
            } => (*routes, *experts),
            _ => continue,
        };
        if let Some(seat) = out.get_mut(routes.0 as usize) {
            *seat = (*seat).max(experts);
        }
    }
    out
}
