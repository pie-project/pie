use crate::kernels_metal::Tensor;
use crate::kernels_metal::gather::ngram;
use crate::kernels_metal::linear::moe::{self, RegisterRooms, RoutedScratch};
use crate::kernels_metal::linear::qmm;
use poem_compiler::{Budget, Budgets, CompiledModel, Fallback, FireRows};
use poem_exec::fire::fallback;
use poem_exec::store::arena::rect;
use poem_ir::{Attn, Def, Dim, Dtype, Gather, IndexScore, Linear, Operation, Trace, Ty, ValueId};

use crate::store::kv::Paging;

use crate::device::{Buffer, Context, Handles};
use crate::error::{Fault, Result};
use crate::run::{WeightRow, WeightTable};

const ALIGN: u64 = 256;

/// The rows a split-K matmul tiles at.
const SPLITK_ROWS: u64 = 8;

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

    fn bind(&self, handles: &Handles, plane: &Plane) -> Result<Tensor> {
        Ok(Tensor::new(
            plane.bind(handles, self.at, self.bytes())?,
            self.rows,
            self.width,
            self.dtype,
        ))
    }
}

#[derive(Clone, Copy, Debug)]
struct CopyRoom {
    at: u64,
    bytes: u64,
}

#[derive(Clone, Debug)]
struct PleHash {
    key: Box<[u64]>,
    room: Room,
}

#[derive(Clone, Copy, Debug)]
struct Routed {
    perm: Room,
    row_expert: Room,
    tile_expert: Room,
    inv: Room,
    x: Room,
    y: Room,
    sums: Room,
}

/// The rooms of a routed MLP on the register tile ([`RegisterRooms`]).
#[derive(Clone, Copy, Debug)]
struct Register {
    tiles: Room,
    rows: Room,
    inv: Room,
    table: Room,
    hidden: Room,
    y: Room,
    mix: Room,
    grids: Room,
}

/// Where the plane lies: the pool's buffer, from `base` (the top of the
/// activation span), once [`Scratch::seat`] places it.
#[derive(Debug)]
struct Plane {
    /// `None` for a plane of no rooms ([`Scratch::none`]).
    buffer: Option<Buffer>,
    base: u64,
}

impl Plane {
    fn bind(&self, handles: &Handles, at: u64, bytes: u64) -> Result<u32> {
        let buffer = self.buffer.as_ref().ok_or(Fault::Deviceless)?;
        handles.bind(buffer, self.base + at, bytes)
    }
}

#[derive(Debug)]
pub struct Scratch {
    plane: Plane,
    /// What the fire staged now maps of the ephemeral union and the copy
    /// room, in bytes from each's start ([`Scratch::limit_to`]): a slice
    /// past them is refused as one past the plane is.
    limit: std::cell::Cell<(u64, u64)>,
    /// The plane's bytes.
    plane_bytes: u64,
    /// Bytes available for ephemeral scratch (before `copy`, if any).
    ephemeral_bytes: u64,
    /// The n-gram hash constants (`ple`'s rooms), model bytes.
    /// The model's constants (the n-gram hash tables), laid in the pool's
    /// tables run once the pool is ([`Scratch::lay_constants`]), and what
    /// is written there.
    constants: Option<crate::inputs::Region>,
    constant_image: Vec<u8>,

    precast: Option<Room>,
    partials: Option<Room>,
    routed: Option<Routed>,
    register: Option<Register>,
    index: Option<Room>,
    index_keys: u64,
    copy: Option<CopyRoom>,

    spatial: Option<Room>,

    /// A relative-position attention's distance tables.
    distances: Option<Room>,

    /// A channel attention's softmaxes: a row a clip's channel.
    channels: Option<Room>,

    /// The frames a causal convolution carries, gathered for a fire's clips.
    frames: Option<Room>,

    ple: Vec<PleHash>,

    capacity: Vec<u32>,

    routers: Vec<u32>,
}

/// The partials of a split matmul: up to `slices` split-K slices of
/// [`SPLITK_ROWS`] rows, or for MPP four partitions of up to `mpp_rows`
/// padded rows. Past the precast room where MPP or the register tile
/// stages its input there while the partials are written.
fn split_partial_room(
    precast: Option<Room>,
    width: u64,
    mpp: bool,
    register: bool,
    slices: u64,
    mpp_rows: u64,
) -> Room {
    let mut at = if mpp || register {
        precast.map_or(0, |room| room.at + room.bytes())
    } else {
        0
    };
    Room::lay(
        &mut at,
        if mpp {
            (4 * mpp_rows).max(SPLITK_ROWS * slices)
        } else {
            SPLITK_ROWS * slices
        },
        width,
        Dtype::F32,
    )
}

fn index_score_width(keys: u64, score: IndexScore, ratio: u32) -> u32 {
    let width = match score {
        IndexScore::Pooled | IndexScore::PooledTokens => keys.div_ceil(u64::from(ratio.max(1))),
        // BlockMax derives its per-head block count from the full key stride.
        IndexScore::BlockMax => keys,
    };
    u32::try_from(width).unwrap_or(u32::MAX)
}

fn index_room(keys: u64, ops: impl Iterator<Item = (u64, IndexScore, u32)>) -> Option<Room> {
    let (rows, width) = ops.fold((0, 0), |(rows, width), (op_rows, score, ratio)| {
        let op_width = u64::from(index_score_width(keys, score, ratio));
        (rows.max(op_rows), width.max(op_width))
    });
    (rows > 0 && width > 0).then(|| Room::lay(&mut 0, rows, width, Dtype::F32))
}

impl Scratch {
    /// A plane of no rooms, for a walk that launches nothing.
    pub(crate) fn none() -> Scratch {
        Scratch {
            plane: Plane {
                buffer: None,
                base: 0,
            },
            limit: std::cell::Cell::new((0, 0)),
            plane_bytes: 0,
            ephemeral_bytes: 0,
            constants: None,
            constant_image: Vec::new(),
            precast: None,
            partials: None,
            routed: None,
            register: None,
            index: None,
            index_keys: 0,
            copy: None,
            spatial: None,
            distances: None,
            channels: None,
            frames: None,
            ple: Vec::new(),
            capacity: Vec::new(),
            routers: Vec::new(),
        }
    }

    pub fn reserve(
        device: &Context,
        trace: &Trace,
        weights: &WeightTable,
        compiled: &CompiledModel,
        budgets: &Budgets,
        paging: Paging,
        tuning: &crate::kernels_metal::Tuning,
    ) -> Result<Scratch> {
        let budget = &budgets.tokens;
        let map = &compiled.arena;
        let ceiling = FireRows::ceilings(budgets);
        let of = |id: ValueId| rect(map, id, ceiling);
        let banked = |id: ValueId| match trace.values.get(id.0 as usize).map(|v| &v.def) {
            Some(Def::Weight(w)) => matches!(
                weights.0.get(*w as usize).copied().flatten(),
                Some(WeightRow::Planes(_))
            ),
            _ => false,
        };

        let routers = routers(trace);

        let mut dense: Vec<(u32, u32)> = Vec::new();
        let (mut act_rows, mut act_k) = (0u64, 0u64);
        let (mut sorted, mut pairs, mut routed_k, mut routed_n) = (0u64, 0u64, 0u64, 0u64);
        // The register expert tiles: the most tiles and routes a fire of its
        // tokens fills, and the widest input and output a pass of them takes.
        let (mut register_tiles, mut register_routes, mut register_k, mut register_n) =
            (0u64, 0u64, 0u64, 0u64);
        for node in &trace.nodes {
            for (act, w, y) in crate::legs::matmuls(&node.op) {
                if !banked(w) {
                    continue;
                }
                let (Some(act), Some(y)) = (of(act), of(y)) else {
                    continue;
                };
                act_rows = act_rows.max(u64::from(act.rows));
                act_k = act_k.max(u64::from(act.width));
                let pair = (y.width, act.width);
                if !dense.contains(&pair) {
                    dense.push(pair);
                }
            }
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
                }
                | Linear::IndexedMatmul {
                    x,
                    routes,
                    y,
                    bias: None,
                    quantized: false,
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
                    if tuning.moe_register()
                        && matches!(
                            op,
                            Linear::IndexedMatmul {
                                quantized: true,
                                ..
                            }
                        )
                        && let Some(fan) = of(*routes).map(|r| r.width).filter(|w| *w > 0)
                    {
                        let tokens = moe::REGISTER_TOKENS;
                        register_tiles = register_tiles
                            .max(u64::from(moe::register_tiles(tokens, fan, experts, true)));
                        register_routes = register_routes.max(u64::from(tokens * fan));
                        register_k = register_k.max(u64::from(x.width));
                        register_n = register_n.max(u64::from(y.width));
                    }
                    if moe::tile_rows(y.rows, experts, tuning) <= 1 {
                        continue;
                    }
                    let rows = moe::sorted_rows(y.rows, experts, tuning);
                    sorted = sorted.max(u64::from(rows));
                    pairs = pairs.max(u64::from(y.rows));
                    routed_k = routed_k.max(u64::from(x.width));
                    routed_n = routed_n.max(u64::from(y.width));
                }
                _ => {}
            }
        }

        let precast = (act_rows > 0 && act_k > 0).then(|| {
            let mut at = 0u64;
            Room::lay(&mut at, act_rows, act_k, Dtype::F16)
        });
        let partials = dense
            .iter()
            .filter(|&&(n, k)| {
                let (Ok(n), Ok(k)) = (i32::try_from(n), i32::try_from(k)) else {
                    return false;
                };
                let limit = tuning.qmm_splitk();
                qmm::tiled::splitk(n, 8, 8, k, 32, 4, limit) > 1 || (tuning.qmm_mpp() && n <= 65536)
            })
            .map(|&(n, _)| u64::from(n))
            .max()
            .map(|n| {
                // MPP splits up to twice `split_rows` rows, padded to 32.
                let crate::kernels_metal::tuning::QmmMpp { split_rows, .. } =
                    tuning.qmm_mpp_tiles();
                let mpp_rows = u64::from(2 * split_rows).div_ceil(32) * 32;
                let slices = u64::from(tuning.qmm_splitk_max());
                split_partial_room(
                    precast,
                    n,
                    tuning.qmm_mpp(),
                    tuning.qmm_register(),
                    slices,
                    mpp_rows,
                )
            });

        let routed = (sorted > 0).then(|| {
            let mut at = 0u64;
            Routed {
                perm: Room::lay(&mut at, 1, sorted, Dtype::I32),
                row_expert: Room::lay(&mut at, 1, sorted, Dtype::I32),
                tile_expert: Room::lay(&mut at, 1, sorted, Dtype::I32),
                inv: Room::lay(&mut at, 1, pairs, Dtype::I32),
                x: Room::lay(&mut at, sorted, routed_k, Dtype::Bf16),
                y: Room::lay(&mut at, sorted, routed_n, Dtype::Bf16),
                sums: Room::lay(&mut at, sorted, routed_k.div_ceil(64), Dtype::F32),
            }
        });

        let register = (register_tiles > 0).then(|| {
            let mut at = 0u64;
            let table = register_tiles
                * moe::register_table_width(u32::try_from(register_k).unwrap_or(u32::MAX));
            Register {
                tiles: Room::lay(&mut at, 1, register_tiles + 1, Dtype::I32),
                rows: Room::lay(&mut at, 1, register_tiles * 8, Dtype::I32),
                inv: Room::lay(&mut at, 1, register_routes, Dtype::I32),
                table: Room::lay(&mut at, 1, table, Dtype::Bf16),
                hidden: Room::lay(&mut at, 1, table, Dtype::Bf16),
                y: Room::lay(&mut at, register_tiles * 8, register_n, Dtype::Bf16),
                mix: Room::lay(&mut at, 1, u64::from(moe::REGISTER_MIX), Dtype::F32),
                grids: Room::lay(&mut at, 1, u64::from(moe::REGISTER_GRIDS), Dtype::I32),
            }
        });

        let keys = u64::from(paging.pages_per_slot) * u64::from(paging.page_size);
        let index = index_room(
            keys,
            trace.nodes.iter().filter_map(|node| match &node.op {
                Operation::Attn(Attn::IndexTopk {
                    selection,
                    score,
                    ratio,
                    ..
                }) => of(*selection).map(|rect| (u64::from(rect.rows), *score, *ratio)),
                _ => None,
            }),
        );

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
                let floats = crate::kernels_metal::conv::group_norm::scratch_floats(clips, groups);
                let mut at = 0u64;
                Room::lay(&mut at, floats.div_ceil(4).max(1), 4, Dtype::F32)
            });

        let distances = (trace.nodes.iter())
            .filter_map(|node| match &node.op {
                Operation::Attn(Attn::RelPos { q, chunks, .. }) => {
                    let q = of(*q)?;
                    let rows = crate::kernels_metal::attn::rel_pos::table_rows(q.rows, *chunks);
                    Some((u64::from(rows), u64::from(q.width)))
                }
                _ => None,
            })
            .reduce(|a, b| (a.0.max(b.0), a.1.max(b.1)))
            .map(|(rows, width)| Room::lay(&mut 0, rows, width, Dtype::F32));

        let channels = (trace.nodes.iter())
            .filter_map(|node| match &node.op {
                Operation::Attn(Attn::Channel { q, head_dim, .. }) => {
                    Some((u64::from(of(*q)?.width), u64::from(*head_dim)))
                }
                _ => None,
            })
            .reduce(|a, b| (a.0.max(b.0), a.1.max(b.1)))
            .map(|(width, dim)| {
                let clips = u64::from(budgets.max_clips().max(1));
                Room::lay(&mut 0, clips * width, dim, Dtype::F32)
            });

        // A frame of cache a row of the input at most: a clip is a frame long
        // or longer.
        let frames = (trace.nodes.iter())
            .filter_map(|node| match &node.op {
                Operation::Conv(poem_ir::Conv::Conv3d {
                    x,
                    pad,
                    cache: Some(_),
                    ..
                }) => {
                    let x = of(*x)?;
                    Some(u64::from(x.rows) * u64::from(pad[0]) * u64::from(x.width))
                }
                _ => None,
            })
            .max()
            .map(|elems| Room::lay(&mut 0, elems, 1, Dtype::Bf16));

        let union = precast
            .map_or(0, |r| r.at + r.bytes())
            .max(partials.map_or(0, |r| r.at + r.bytes()))
            .max(routed.map_or(0, |r| r.sums.at + r.sums.bytes()))
            .max(register.map_or(0, |r| r.grids.at + r.grids.bytes()))
            .max(index.map_or(0, |r| r.at + r.bytes()))
            .max(spatial.map_or(0, |r| r.at + r.bytes()))
            .max(distances.map_or(0, |r| r.at + r.bytes()))
            .max(channels.map_or(0, |r| r.at + r.bytes()))
            .max(frames.map_or(0, |r| r.at + r.bytes()));
        // A copy carries each gathered row's mask word and mask row where a
        // fire can stage masks (`dispatch::copy`): a row of every key, a
        // whole number of words (`mask::stage`).
        let mask_row = stages_masks(trace).then(|| keys.next_multiple_of(4));
        let copy = copy_ceiling(trace, compiled, budget, mask_row).map(|bytes| CopyRoom {
            at: union.next_multiple_of(ALIGN),
            bytes,
        });

        let at = copy.map_or(union, |room| room.at + room.bytes);

        // The n-gram hash constants are the model's, not a fire's: they lie
        // in a buffer of their own, which no carve of the plane overwrites.
        let mut constant_at = 0u64;
        let mut ple: Vec<PleHash> = Vec::new();
        for node in &trace.nodes {
            let Operation::Gather(Gather::NgramIds {
                mults,
                primes,
                offsets,
                ..
            }) = &node.op
            else {
                continue;
            };
            let key: Box<[u64]> = ngram::hash_constants(mults, primes, offsets).into();
            if key.is_empty() || ple.iter().any(|held| held.key == key) {
                continue;
            }
            let room = Room::lay(&mut constant_at, 1, key.len() as u64, Dtype::U64);
            ple.push(PleHash { key, room });
        }

        let plane = Plane {
            buffer: Some(Buffer::zeroed(device, 0)?),
            base: 0,
        };
        let mut constant_image = vec![0u8; usize::try_from(constant_at).unwrap_or(usize::MAX)];
        for hashing in &ple {
            let bytes: Vec<u8> = hashing.key.iter().flat_map(|v| v.to_ne_bytes()).collect();
            let at = usize::try_from(hashing.room.at).unwrap_or(usize::MAX);
            constant_image[at..at + bytes.len()].copy_from_slice(&bytes);
        }
        let constants = crate::inputs::Region::unplaced(constant_at, Buffer::zeroed(device, 0)?);

        Ok(Scratch {
            plane,
            limit: std::cell::Cell::new((u64::MAX, u64::MAX)),
            plane_bytes: at,
            ephemeral_bytes: union,
            constants: Some(constants),
            constant_image,
            precast,
            partials,
            routed,
            register,
            index,
            index_keys: keys,
            copy,
            spatial,
            distances,
            channels,
            frames,
            ple,
            capacity: crate::arena::capacities(map),
            routers,
        })
    }

    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.plane_bytes
    }

    /// Every room as this plane lays it, in a fixed order: `None` where it
    /// lays none.
    fn rooms(&self) -> Vec<Option<Room>> {
        let routed = self.routed.map_or([None; 7], |r| {
            [r.perm, r.row_expert, r.tile_expert, r.inv, r.x, r.y, r.sums].map(Some)
        });
        let register = self.register.map_or([None; 8], |r| {
            [
                r.tiles, r.rows, r.inv, r.table, r.hidden, r.y, r.mix, r.grids,
            ]
            .map(Some)
        });
        [
            self.precast,
            self.partials,
            self.index,
            self.spatial,
            self.distances,
            self.channels,
            self.frames,
        ]
        .into_iter()
        .chain(routed)
        .chain(register)
        .collect()
    }

    /// What a fire takes of this plane, in its buffer's bytes: of each room
    /// where this plane lays it, the bytes `shadow` (the plane laid for the
    /// fire's own rows, [`Scratch::reserve`] at them) gives it, and of the
    /// ephemeral union and the copy room the same. A room's rows run from
    /// its start, so a fire of fewer rows takes its first bytes.
    #[must_use]
    pub fn touched(&self, shadow: &Scratch) -> Vec<(u64, u64)> {
        let base = self.plane.base;
        let mut out: Vec<(u64, u64)> = self
            .rooms()
            .into_iter()
            .zip(shadow.rooms())
            .filter_map(|(mine, theirs)| {
                let (mine, theirs) = (mine?, theirs?);
                Some((base + mine.at, theirs.bytes().min(mine.bytes())))
            })
            .collect();
        out.push((base, shadow.ephemeral_bytes.min(self.ephemeral_bytes)));
        if let (Some(mine), Some(theirs)) = (self.copy, shadow.copy) {
            out.push((base + mine.at, theirs.bytes.min(mine.bytes)));
        }
        out
    }

    /// Holds the fire staged now to what [`Scratch::touched`] maps for
    /// `shadow`: an ephemeral or copy slice past it is refused, as one past
    /// the plane is (a plugin declines, a copy falls back).
    pub fn limit_to(&self, shadow: &Scratch) {
        self.limit.set((
            shadow.ephemeral_bytes,
            shadow.copy.map_or(0, |room| room.bytes),
        ));
    }

    /// Lays the plane at `base` of `buffer`, the pool's: the top of the
    /// activation span, zeroed from the load and taken by no carve.
    pub fn seat(&mut self, buffer: Buffer, base: u64) {
        self.plane = Plane {
            buffer: Some(buffer),
            base,
        };
    }

    /// The model's constants' bytes: what the tables run lays for them.
    #[must_use]
    pub fn constant_bytes(&self) -> u64 {
        (self.constants.as_ref()).map_or(0, crate::inputs::Region::bytes)
    }

    /// Lays the constants in `region` of the pool's tables run and writes
    /// them there.
    pub fn lay_constants(&mut self, mut region: crate::inputs::Region) -> Result<()> {
        region.write(0, &self.constant_image)?;
        self.constants = Some(region);
        Ok(())
    }

    #[must_use]
    pub fn capacity(&self, id: ValueId) -> u32 {
        self.capacity.get(id.0 as usize).copied().unwrap_or(0)
    }

    #[must_use]
    pub fn experts(&self, routes: ValueId) -> u32 {
        self.routers.get(routes.0 as usize).copied().unwrap_or(0)
    }

    pub fn precast(
        &self,
        handles: &Handles,
        rows: u32,
        contraction: u32,
    ) -> Option<Result<Tensor>> {
        let room = self.precast?;
        if u64::from(rows) * u64::from(contraction) > room.bytes() / 2 {
            return None;
        }
        Some(
            Room {
                rows,
                width: contraction,
                ..room
            }
            .bind(handles, &self.plane),
        )
    }

    pub fn frames(&self, handles: &Handles, rows: u32, width: u32) -> Option<Result<Tensor>> {
        let room = Room {
            rows,
            width,
            ..self.frames?
        };
        (room.bytes() <= self.frames?.bytes()).then(|| room.bind(handles, &self.plane))
    }

    pub fn channels(&self, handles: &Handles, rows: u32, width: u32) -> Option<Result<Tensor>> {
        let room = Room {
            rows,
            width,
            ..self.channels?
        };
        (room.bytes() <= self.channels?.bytes()).then(|| room.bind(handles, &self.plane))
    }

    /// The two halves of `rows` rows of the distance tables' room.
    pub fn distances(
        &self,
        handles: &Handles,
        rows: u32,
        width: u32,
    ) -> Option<Result<[Tensor; 2]>> {
        let room = self.distances?;
        if u64::from(rows) * u64::from(width) * 4 > room.bytes() {
            return None;
        }
        let first = Room {
            rows: rows / 2,
            width,
            ..room
        };
        let second = Room {
            at: room.at + first.bytes(),
            ..first
        };
        Some((|| {
            Ok([
                first.bind(handles, &self.plane)?,
                second.bind(handles, &self.plane)?,
            ])
        })())
    }

    pub fn spatial_moments(
        &self,
        handles: &Handles,
        clips: u32,
        groups: u32,
    ) -> Option<Result<(Tensor, Tensor)>> {
        let room = self.spatial?;
        let splits = crate::kernels_metal::conv::group_norm::SPLITS;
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
            Ok((
                partials.bind(handles, &self.plane)?,
                stats.bind(handles, &self.plane)?,
            ))
        })())
    }

    /// Whether the partials room lies past the precast room, so a split
    /// matmul writing its partials leaves a table laid in the precast room
    /// standing.
    #[must_use]
    pub fn partials_clear_of_precast(&self) -> bool {
        match (self.precast, self.partials) {
            (Some(precast), Some(partials)) => partials.at >= precast.at + precast.bytes(),
            _ => true,
        }
    }

    pub fn partials(&self, handles: &Handles, rows: u32, width: u32) -> Option<Result<Tensor>> {
        let room = self.partials?;
        if u64::from(rows) * u64::from(width) > room.bytes() / 4 {
            return None;
        }
        Some(
            Room {
                rows,
                width,
                ..room
            }
            .bind(handles, &self.plane),
        )
    }

    pub fn copy(&self, handles: &Handles, offset: u64, bytes: u64) -> Option<Result<u32>> {
        let room = self.copy?;
        if offset.saturating_add(bytes) > room.bytes.min(self.limit.get().1) {
            return None;
        }
        Some(self.plane.bind(handles, room.at + offset, bytes))
    }

    /// Binds an ephemeral scratch slice `[offset, offset + bytes)` from the
    /// shared scratch union (strictly before the `copy` room).
    pub fn ephemeral(&self, handles: &Handles, offset: u64, bytes: u64) -> Option<Result<u32>> {
        if bytes == 0 || offset.saturating_add(bytes) > self.ephemeral_bytes.min(self.limit.get().0)
        {
            return None;
        }
        Some(self.plane.bind(handles, offset, bytes))
    }

    pub fn routed(&self, handles: &Handles) -> Option<Result<RoutedScratch>> {
        let r = self.routed?;
        let mint = || {
            Ok(RoutedScratch {
                perm: r.perm.bind(handles, &self.plane)?,
                row_expert: r.row_expert.bind(handles, &self.plane)?,
                tile_expert: r.tile_expert.bind(handles, &self.plane)?,
                inv: r.inv.bind(handles, &self.plane)?,
                x: r.x.bind(handles, &self.plane)?,
                y: r.y.bind(handles, &self.plane)?,
                sums: r.sums.bind(handles, &self.plane)?,
            })
        };
        Some(mint())
    }

    /// The register expert tiles' rooms, where the load runs them; they
    /// overlap the precast and routed rooms.
    pub fn register(&self, handles: &Handles) -> Option<Result<RegisterRooms>> {
        let r = self.register?;
        let mint = || {
            Ok(RegisterRooms {
                tiles: r.tiles.bind(handles, &self.plane)?,
                rows: r.rows.bind(handles, &self.plane)?,
                inv: r.inv.bind(handles, &self.plane)?,
                table: r.table.bind(handles, &self.plane)?,
                hidden: r.hidden.bind(handles, &self.plane)?,
                y: r.y.bind(handles, &self.plane)?,
                mix: r.mix.bind(handles, &self.plane)?,
                grids: r.grids.bind(handles, &self.plane)?,
            })
        };
        Some(mint())
    }

    pub fn index_scores(
        &self,
        handles: &Handles,
        score: IndexScore,
        ratio: u32,
    ) -> Option<Result<Tensor>> {
        let mut room = self.index?;
        room.width = index_score_width(self.index_keys, score, ratio);
        Some(room.bind(handles, &self.plane))
    }

    pub fn ple_hash(
        &self,
        handles: &Handles,
        mults: &[u64],
        primes: &[u64],
        offsets: &[u64],
    ) -> Option<Result<Tensor>> {
        let want = ngram::hash_constants(mults, primes, offsets);
        let held = self.ple.iter().find(|h| *h.key == *want)?;
        let room = held.room;
        let constants = self.constants.as_ref()?;
        Some(
            handles
                .bind(constants.view(), constants.at(room.at), room.bytes())
                .map(|buf| Tensor::new(buf, room.rows, room.width, room.dtype)),
        )
    }
}

/// Whether a fire on `trace` can stage masks (`mask::stage`): an attention
/// reads the fire's masks, or attends both ways.
fn stages_masks(trace: &Trace) -> bool {
    trace.nodes.iter().any(|node| {
        matches!(
            &node.op,
            Operation::Attn(
                poem_ir::Attn::Paged { mask: Some(_), .. }
                    | poem_ir::Attn::Paged { causal: false, .. }
            )
        )
    })
}

/// The copy role's bytes: the largest copied region's token rows, and, where
/// `mask_row` is stated, each row's mask row of that many bytes and its word.
fn copy_ceiling(
    trace: &Trace,
    compiled: &CompiledModel,
    budget: &Budget,
    mask_row: Option<u64>,
) -> Option<u64> {
    let lanes = u64::from(budget.max_lanes);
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
        let Some(rows) = rows else { continue };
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
            let Some(rect) = rect(
                &compiled.arena,
                *id,
                FireRows::text_only(u64::from(rows), lanes),
            ) else {
                continue;
            };
            if seen.contains(&rect.offset) {
                continue;
            }
            seen.push(rect.offset);
            let row = u64::from(rect.width) * rect.dtype.bytes_ceil();
            at = at.next_multiple_of(COPY_ALIGN) + u64::from(rows) * row;
        }
        if let Some(mask_row) = mask_row {
            at = at.next_multiple_of(COPY_ALIGN) + u64::from(rows) * mask_row;
            at = at.next_multiple_of(COPY_ALIGN) + u64::from(rows) * 4;
        }
        most = most.max(at);
    }
    (most > 0).then_some(most)
}

const COPY_ALIGN: u64 = 16;

fn routers(trace: &Trace) -> Vec<u32> {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_room_fits_all_score_kinds() {
        use IndexScore::*;
        let ops = [(16, Pooled, 4), (8, PooledTokens, 2), (4, BlockMax, 32)];
        for (i, width) in [257, 513, 1025].into_iter().enumerate() {
            let room = index_room(1025, ops[..=i].iter().copied()).unwrap();
            assert_eq!((room.rows, room.width), (16, width));
            assert_eq!(room.bytes(), 16 * u64::from(width) * 4);
        }
    }

    #[test]
    fn mpp_partials_do_not_overwrite_live_input_sums() {
        for rows in [8, 32, 64, 2048] {
            for width in [512, 5120, 17408] {
                let precast = Room::lay(&mut 0, rows, width, Dtype::F16);
                let partial = split_partial_room(Some(precast), 34816, true, false, 8, 64);
                assert!(partial.at >= precast.at + precast.bytes());
                assert_eq!(partial.at % ALIGN, 0);
                assert!(partial.rows >= 64 * 4);
            }
        }
    }
}
