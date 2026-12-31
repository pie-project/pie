//! The weight cache's row tables (SPEC "Weight cache"): bf16 tables a plain
//! token-id gather alone reads (per-layer embeddings) streamed by their rows
//! through read-only weight slots of the chunk pool.
//!
//! The recipe groups the tables gathered alike into one weight shape: an
//! atom is a token id's row of each table, side by side in the bank's param
//! order, a slot `block_rows` atoms. The tables themselves stay on the host
//! (the artifact, mapped): the runtime names which blocks are resident and
//! in which slot ([`RowCaches::residency`]); the engine fills a newly named
//! slot from the host and points the block's entry at it. A fire reads a
//! row through its block's entry ([`crate::kernels_slang::gather::embed::RowTable`]);
//! a row of a block not resident is staged for that fire from the host,
//! never cached: where the gather reads the fire's own token ids (the host
//! wrote them) the host lays the rows of every token of the fire in the
//! stage of the fire's arm before it is submitted ([`RowCaches::prestage`]),
//! a ring of stages an arm each, so the fire binds only buffers that stand
//! across fires and records like any other; or (a backend with no ring)
//! the rows go into the stage in the frame's order and nothing waits; else
//! the ids are read back after the frame so far lands. Each read counts a use of its block, which
//! [`RowCaches::uses`] reports.

use std::collections::BTreeMap;

use crate::kernels_slang::Tensor;
use engine::chunk::{ShapeId, WeightAtom, WeightHeld, WeightKind, WeightResidency, WeightShape};
use poem_compiler::chunk::{ChunkRecipe, WeightKind as RecipeKind};
use poem_ir::{Def, Dtype, Gather, Operands, Operation, Trace};

use crate::backend::{Buffer as _, Context as _, Frame as _, GpuApi, Pending as _};
use crate::error::{Fault, Result};
use crate::experts::{HostPlane, HostTier};
use crate::handles::Handles;
use crate::store::Pools;

/// The uses a weight shape's atoms took, and where each shape's lie.
pub type Uses = (Vec<(WeightAtom, u32)>, Vec<WeightHeld>);

/// A block no slot holds.
pub const NOT_HELD: u32 = u32::MAX;

/// The first weight shape's id; the shapes after it follow.
pub const WEIGHTS: u32 = 9;

/// Bytes one fill moves through its host-visible upload at most.
const UPLOAD: u64 = 64 << 20;

/// The bytes one fill of slots at most `widest` wide moves through an upload
/// at most: [`UPLOAD`], and no more than half of what `device` has left where
/// the upload is of its memory too, whose pool took the rest
/// ([`upload_room`]): a fill holds two at once at most.
pub(crate) fn upload<B: GpuApi>(device: &B::Context, widest: u64) -> u64 {
    let most = match books_uploads::<B>(device) {
        true => UPLOAD.min(device.left() / 2),
        false => UPLOAD,
    };
    most.max(widest).max(4)
}

/// What a pool of slots at most `widest` wide leaves of the device for their
/// uploads: two of a slot, where they are of its memory.
pub(crate) fn upload_room<B: GpuApi>(device: &B::Context, widest: u64) -> u64 {
    if books_uploads::<B>(device) {
        2 * widest
    } else {
        0
    }
}

/// Whether an upload takes of the device's own room.
fn books_uploads<B: GpuApi>(device: &B::Context) -> bool {
    B::BOOKS_HOST || device.memory().unified()
}

/// The threads that lay a fill's rows: the cores this process may run on.
fn fill_threads() -> usize {
    std::thread::available_parallelism().map_or(1, std::num::NonZero::get)
}

/// The tables a plain token-id gather alone reads: bf16, two axes, from
/// the checkpoint, every reader a `Gather::Embed` with no weights, scales or
/// concat over the table's own rows. A table of one row is none: every gather
/// reads it whole.
#[must_use]
pub fn streamed(trace: &Trace) -> Vec<usize> {
    use poem_ir::residency::{Residency, residency};
    let classes = residency(trace);
    let mut out = Vec::new();
    let mut inputs = Vec::new();
    'params: for (at, param) in trace.params.iter().enumerate() {
        if !matches!(classes[at], Residency::Rows(_))
            || param.dtype != Dtype::Bf16
            || param.shape.len() != 2
            || param.shape[0] < 2
        {
            continue;
        }
        let mut read = false;
        for node in &trace.nodes {
            inputs.clear();
            node.op.inputs(&mut inputs);
            let reads = inputs.iter().any(|v| {
                matches!(trace.values.get(v.0 as usize).map(|d| &d.def),
                    Some(Def::Weight(w)) if *w as usize == at)
            });
            if !reads {
                continue;
            }
            match &node.op {
                Operation::Gather(Gather::Embed {
                    weights: None,
                    scales: None,
                    concat: false,
                    vocab,
                    ..
                }) if u64::from(*vocab) == param.shape[0] => read = true,
                _ => continue 'params,
            }
        }
        if read {
            out.push(at);
        }
    }
    out
}

/// One table of a row shape: its param, where its row lies in an atom and
/// the bytes a row takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Table {
    pub param: usize,
    pub origin: u64,
    pub row_bytes: u64,
}

impl Table {
    /// The bytes of a stage of `rows` rows.
    fn stage(&self, rows: u32) -> u64 {
        u64::from(rows.max(1)) * self.row_bytes
    }

    /// The bytes that say where in its stage each of `rows` rows lies.
    fn staged(rows: u32) -> u64 {
        u64::from(rows.max(1)) * 4
    }
}

/// The rows of a table a fire of `rows` token rows stages: a gather of routed
/// ids (`[Tokens, k]`) stages `k` a token.
fn staged_rows(trace: &Trace, shapes: &[RowsShape], rows: u32) -> u32 {
    let classes = poem_ir::residency::residency(trace);
    let routes = (shapes.iter().flat_map(|shape| &shape.tables))
        .filter_map(|table| match classes.get(table.param) {
            Some(poem_ir::residency::Residency::Rows(atom)) => Some(atom.ids_per_token),
            _ => None,
        })
        .max();
    rows.saturating_mul(routes.unwrap_or(1).max(1))
}

/// The bytes [`RowCaches::new`] stages the tables of `shapes` in, for fires of
/// `rows` token rows: for ids read back, and an arm each of `arms`.
#[must_use]
pub fn stage_bytes(trace: &Trace, shapes: &[RowsShape], rows: u32, arms: usize) -> u64 {
    let rows = staged_rows(trace, shapes, rows);
    (shapes.iter().flat_map(|shape| &shape.tables))
        .map(|table| table.stage(rows).saturating_add(Table::staged(rows)))
        .fold(0, u64::saturating_add)
        .saturating_mul(1 + arms as u64)
}

/// The tables gathered alike, streamed by blocks of `block_rows` ids.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RowsShape {
    pub id: ShapeId,
    pub tables: Vec<Table>,
    pub slot_bytes: u64,
    pub per_chunk: u32,
    pub block_rows: u32,
    pub atom_bytes: u64,
    /// The ids (rows of each table).
    pub rows: u64,
    pub blocks: u32,
    pub name: String,
}

impl RowsShape {
    /// The recipe's row slots whose tables are all `streamed`, a shape each.
    pub fn of(trace: &Trace, recipe: &ChunkRecipe, streamed: &[usize]) -> Result<Vec<RowsShape>> {
        let mut shapes = Vec::new();
        for slot in &recipe.weights {
            if slot.kind != RecipeKind::Rows || slot.pieces != 1 {
                continue;
            }
            let [bank] = slot.banks.as_slice() else {
                continue;
            };
            if bank.params.is_empty()
                || !bank
                    .params
                    .iter()
                    .all(|&p| streamed.contains(&(p as usize)))
            {
                continue;
            }
            let mut origin = 0u64;
            let mut tables = Vec::with_capacity(bank.params.len());
            for &p in &bank.params {
                let param = &trace.params[p as usize];
                let row_bytes = param.shape[1] * 2;
                if !origin.is_multiple_of(4) || !row_bytes.is_multiple_of(4) {
                    return Err(Fault::Unbound {
                        what: format!(
                            "row table `{}`, whose {row_bytes}-byte rows at byte {origin} of an \
                             atom are no whole words",
                            param.name
                        ),
                    });
                }
                tables.push(Table {
                    param: p as usize,
                    origin,
                    row_bytes,
                });
                origin += row_bytes;
            }
            if origin != slot.atom_bytes {
                return Err(Fault::Unbound {
                    what: format!(
                        "the recipe's row atom of {} bytes, where its tables' rows take {origin}",
                        slot.atom_bytes
                    ),
                });
            }
            let block_rows = u32::try_from(slot.atoms_per_slot).unwrap_or(u32::MAX);
            let id = ShapeId(WEIGHTS + u32::try_from(shapes.len()).unwrap_or(u32::MAX));
            shapes.push(RowsShape {
                id,
                name: trace.params[tables[0].param].name.clone(),
                tables,
                slot_bytes: slot.bytes,
                per_chunk: u32::try_from(slot.per_chunk(recipe.chunk_bytes)).unwrap_or(u32::MAX),
                block_rows,
                atom_bytes: slot.atom_bytes,
                rows: bank.atoms,
                blocks: u32::try_from(slot.slots).unwrap_or(u32::MAX),
            });
        }
        Ok(shapes)
    }

    #[must_use]
    pub fn facts(&self) -> WeightShape {
        WeightShape {
            id: self.id,
            kind: WeightKind::Rows,
            slot_bytes: self.slot_bytes,
            slots_per_chunk: self.per_chunk,
            count: self.blocks,
            // (a row no slot holds is read from its fire's stage, never through a
            // slot: a fire runs without any)
            floor_slots: 0,
            name: self.name.clone(),
            seated: None,
            lendable: 0,
            reclaimable: false,
            staged: 0,
        }
    }
}

/// An arm's stage and staged buffers, a table each.
type Arm<B> = (Vec<<B as GpuApi>::Buffer>, Vec<<B as GpuApi>::Buffer>);

/// One row shape's cache: which slot each block lies in, the device's view
/// of that, the uses counted and the rows staged a fire.
#[derive(Debug)]
struct Cache<B: GpuApi> {
    shape: RowsShape,
    /// Each block's slot ref, [`NOT_HELD`] where none.
    slots: Vec<u32>,
    /// Each block's pool unit as kernels read it (`blocks`' contents).
    blocks: B::Buffer,
    /// A use a row read, a block each (the first table's reads).
    hits: B::Buffer,
    /// Each table's rows staged for a fire whose ids are read back, and
    /// each row's stage row.
    stage: Vec<B::Buffer>,
    staged: Vec<B::Buffer>,
    /// The same an arm each, laid by the host before the arm's fire by the
    /// fire's own token ids ([`RowCaches::prestage`]): `[arm][table]`.
    ring: Vec<Arm<B>>,
    /// The set is the load's for life.
    held: bool,
    /// The bytes a pool unit of this shape counts: `gcd(chunk, slot)`.
    unit: u64,
}

impl<B: GpuApi> Cache<B> {
    fn resident(&self) -> u32 {
        u32::try_from(self.slots.iter().filter(|&&s| s != NOT_HELD).count()).unwrap_or(u32::MAX)
    }
}

/// The load's row tables.
#[derive(Debug)]
pub struct RowCaches<B: GpuApi> {
    caches: Vec<Cache<B>>,
    /// Each streamed table's cache and its place among the cache's tables.
    by_param: BTreeMap<usize, (usize, usize)>,
    /// Where a table that counts no use lands its counts.
    spare_hits: B::Buffer,
    rows: u32,
    /// Every gather of a streamed table reads the fire's token ids.
    by_tokens: bool,
}

impl<B: GpuApi> RowCaches<B> {
    /// The caches of `shapes` of `trace`, nothing resident; a fire stages up
    /// to `rows` rows a table, in a stage of each of `arms` fire arms.
    pub fn new(
        device: &B::Context,
        trace: &Trace,
        shapes: Vec<RowsShape>,
        rows: u32,
        chunk_bytes: u64,
        arms: usize,
    ) -> Result<RowCaches<B>> {
        let rows = staged_rows(trace, &shapes, rows);
        let host = |bytes| B::Buffer::host(device, bytes, crate::books::owners::WEIGHT_CACHE);
        let lay = |shape: &RowsShape| -> Result<Arm<B>> {
            let stage = shape.tables.iter().map(|table| host(table.stage(rows)));
            let staged = shape.tables.iter().map(|_| host(Table::staged(rows)));
            Ok((
                stage.collect::<Result<_>>()?,
                staged.collect::<Result<_>>()?,
            ))
        };
        let mut caches = Vec::with_capacity(shapes.len());
        let mut by_param = BTreeMap::new();
        let mut widest = 0u32;
        for shape in shapes {
            let blocks = shape.blocks.max(1);
            widest = widest.max(blocks);
            let mut units = B::Buffer::host(
                device,
                u64::from(blocks) * 4,
                crate::books::owners::WEIGHT_CACHE,
            )?;
            units.write(0, &vec![0xffu8; blocks as usize * 4])?;
            for (k, table) in shape.tables.iter().enumerate() {
                by_param.insert(table.param, (caches.len(), k));
            }
            let (stage, staged) = lay(&shape)?;
            caches.push(Cache {
                slots: vec![NOT_HELD; shape.blocks as usize],
                blocks: units,
                hits: B::Buffer::host(
                    device,
                    u64::from(blocks) * 4,
                    crate::books::owners::WEIGHT_CACHE,
                )?,
                stage,
                staged,
                ring: (0..arms).map(|_| lay(&shape)).collect::<Result<_>>()?,
                held: false,
                unit: crate::store::layout::gcd(chunk_bytes, shape.slot_bytes),
                shape,
            });
        }
        let by_tokens = trace.nodes.iter().all(|node| match &node.op {
            Operation::Gather(Gather::Embed { table, ids, .. }) => {
                let streamed = matches!(trace.values.get(table.0 as usize).map(|d| &d.def),
                    Some(Def::Weight(w)) if by_param.contains_key(&(*w as usize)));
                !streamed
                    || matches!(
                        trace.values.get(ids.0 as usize).map(|d| &d.def),
                        Some(Def::Input(poem_ir::RuntimeInput::Tokens))
                    )
            }
            _ => true,
        });
        Ok(RowCaches {
            caches,
            by_param,
            spare_hits: B::Buffer::host(
                device,
                u64::from(widest.max(1)) * 4,
                crate::books::owners::WEIGHT_CACHE,
            )?,
            rows,
            by_tokens,
        })
    }

    /// Whether every gather of a streamed table reads the fire's own token
    /// ids, which the host stages a fire's misses by ([`RowCaches::prestage`]).
    #[must_use]
    pub fn by_tokens(&self) -> bool {
        self.by_tokens
    }

    /// Lays in arm `arm`'s stage the rows of every token of a fire (`tokens`,
    /// its rows in order) whose block no slot holds, each at its row, and
    /// each row's stage row (`NOT_HELD` where resident): what that fire's
    /// gathers of its token ids read for a block not resident. The arm's
    /// last fire has landed (its inputs are written now too).
    pub fn prestage(
        &self,
        arm: usize,
        host: &HostTier<B>,
        planes: &BTreeMap<usize, &HostPlane>,
        tokens: &[i32],
    ) -> Result<()> {
        if tokens.len() > self.rows as usize {
            return Err(Fault::Ceiling {
                what: "rows a fire stages of a row table",
                need: tokens.len() as u64,
                have: u64::from(self.rows),
            });
        }
        for cache in &self.caches {
            if !cache.slots.contains(&NOT_HELD) {
                continue;
            }
            let (stage, staged) = cache.ring.get(arm).ok_or(Fault::Ceiling {
                what: "fire arms a row table stages for",
                need: arm as u64 + 1,
                have: cache.ring.len() as u64,
            })?;
            let mut rows = vec![NOT_HELD; tokens.len()];
            let mut last = 0usize;
            let ids: Vec<u64> = tokens
                .iter()
                .map(|&raw| {
                    if raw >= 0 && u64::from(raw.unsigned_abs()) < cache.shape.rows {
                        u64::from(raw.unsigned_abs())
                    } else {
                        0
                    }
                })
                .collect();
            for (n, &id) in ids.iter().enumerate() {
                let block = id / u64::from(cache.shape.block_rows.max(1));
                if cache.slots[block as usize] == NOT_HELD {
                    rows[n] = u32::try_from(n).unwrap_or(NOT_HELD);
                    last = n + 1;
                }
            }
            for (k, table) in cache.shape.tables.iter().enumerate() {
                let plane = planes.get(&table.param).ok_or_else(|| Fault::Unbound {
                    what: format!(
                        "row table param {}, which the host tier does not hold",
                        table.param
                    ),
                })?;
                let mut pieces = Vec::new();
                for (_, &id) in rows.iter().zip(&ids).filter(|(row, _)| **row != NOT_HELD) {
                    plane.locate(id..id + 1, &mut pieces)?;
                }
                host.map().missed(&pieces)?;
                let row_bytes = usize::try_from(table.row_bytes).unwrap_or(0);
                let mut image = vec![0u8; last * row_bytes];
                for (n, &id) in ids[..last].iter().enumerate() {
                    if rows[n] != NOT_HELD {
                        plane.row_into(
                            host.map(),
                            id,
                            &mut image[n * row_bytes..(n + 1) * row_bytes],
                        )?;
                    }
                }
                stage[k].write_shared(0, &image)?;
                let bytes: Vec<u8> = rows.iter().flat_map(|r| r.to_le_bytes()).collect();
                staged[k].write_shared(0, &bytes)?;
            }
        }
        Ok(())
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.caches.is_empty()
    }

    /// The row shapes the caches stream.
    pub fn shapes(&self) -> impl Iterator<Item = &RowsShape> {
        self.caches.iter().map(|c| &c.shape)
    }

    /// The weight shapes the runtime counts.
    #[must_use]
    pub fn facts(&self) -> Vec<WeightShape> {
        self.caches.iter().map(|c| c.shape.facts()).collect()
    }

    /// Whether every block of every table is resident: no fire stages.
    #[must_use]
    pub fn whole(&self) -> bool {
        self.caches.iter().all(|c| !c.slots.contains(&NOT_HELD))
    }

    #[must_use]
    pub fn streams(&self, param: usize) -> bool {
        self.by_param.contains_key(&param)
    }

    /// Whether any slot of these caches lies in logical chunks
    /// `chunks` (a seat run an engine's own fire writes).
    #[must_use]
    pub fn holds_in(&self, chunks: std::ops::Range<u32>) -> bool {
        self.caches.iter().any(|c| {
            c.slots
                .iter()
                .any(|&s| s != NOT_HELD && chunks.contains(&(s / c.shape.per_chunk.max(1))))
        })
    }

    /// Takes `residency` as the whole set (its atoms of these shapes): fills
    /// each slot newly named from
    /// the host (`host`, the tables' planes by param in `planes`) through
    /// `frame`s of its own, and rewrites the blocks' entries. The caller has
    /// drained every fire. The slots it filled.
    pub fn residency(
        &mut self,
        device: &B::Context,
        pools: &Pools<B>,
        host: &HostTier<B>,
        planes: &BTreeMap<usize, &HostPlane>,
        residency: &WeightResidency,
    ) -> Result<usize> {
        let mut named: Vec<Vec<u32>> = self
            .caches
            .iter()
            .map(|c| vec![NOT_HELD; c.shape.blocks as usize])
            .collect();
        for resident in &residency.resident {
            let Some(at) = self
                .caches
                .iter()
                .position(|c| c.shape.id == resident.atom.shape)
            else {
                continue;
            };
            let cache = &self.caches[at];
            let block = resident.atom.atom as usize;
            if block >= named[at].len() {
                return Err(Fault::Ceiling {
                    what: "blocks of a row table",
                    need: u64::from(resident.atom.atom) + 1,
                    have: u64::from(cache.shape.blocks),
                });
            }
            pools.weight_slot(cache.shape.per_chunk, cache.shape.slot_bytes, resident.slot)?;
            named[at][block] = resident.slot;
        }
        for (cache, named) in self.caches.iter().zip(&named) {
            if cache.held
                && (!residency.held || named.iter().zip(&cache.slots).any(|(n, s)| n != s))
            {
                return Err(Fault::Unbound {
                    what: format!(
                        "a weight residency that moves row table `{}`, held for the load's life",
                        cache.shape.name
                    ),
                });
            }
        }
        let mut fills: Vec<(u64, usize, u32)> = Vec::new();
        for (at, (cache, named)) in self.caches.iter().zip(&named).enumerate() {
            for (block, (&want, &have)) in named.iter().zip(&cache.slots).enumerate() {
                if want != NOT_HELD && want != have {
                    let to =
                        pools.weight_slot(cache.shape.per_chunk, cache.shape.slot_bytes, want)?;
                    fills.push((to, at, u32::try_from(block).unwrap_or(u32::MAX)));
                }
            }
        }
        let mut pieces = Vec::new();
        for &(_, cache, block) in &fills {
            let shape = &self.caches[cache].shape;
            let first = u64::from(block) * u64::from(shape.block_rows);
            let rows = first..(first + u64::from(shape.block_rows)).min(shape.rows);
            for plane in shape.tables.iter().filter_map(|t| planes.get(&t.param)) {
                plane.locate(rows.clone(), &mut pieces)?;
            }
        }
        host.map().first_read(&pieces, || {
            self.fill(device, pools, host, planes, &mut fills)
        })?;
        let filled = fills.len();
        for (cache, named) in self.caches.iter_mut().zip(named) {
            cache.slots = named;
            cache.held = residency.held;
        }
        self.restage(pools)?;
        Ok(filled)
    }

    /// Fills the slots `fills` names (virtual byte, cache, block) with their
    /// blocks' rows from the host, in uploads of [`upload`]'s bytes at most,
    /// the rows laid by [`fill_threads`] threads. Where the API maps host
    /// memory, two uploads made once, the rows laid in one while the other's
    /// copy runs; else an upload a batch, written through the queue.
    #[allow(unsafe_code)]
    fn fill(
        &self,
        device: &B::Context,
        pools: &Pools<B>,
        host: &HostTier<B>,
        planes: &BTreeMap<usize, &HostPlane>,
        fills: &mut [(u64, usize, u32)],
    ) -> Result<()> {
        if fills.is_empty() {
            return Ok(());
        }
        fills.sort_unstable();
        let widest = fills
            .iter()
            .map(|&(_, cache, _)| self.caches[cache].shape.slot_bytes)
            .max()
            .unwrap_or(0);
        let capacity = upload::<B>(device, widest);
        let mapped = if B::MAPS_HOST {
            Some([
                B::Buffer::host(device, capacity, crate::books::owners::WEIGHT_CACHE)?,
                B::Buffer::host(device, capacity, crate::books::owners::WEIGHT_CACHE)?,
            ])
        } else {
            None
        };
        let mut pending: [Option<B::Pending>; 2] = [None, None];
        let mut turn = 0usize;
        let mut image = Vec::new();
        let mut start = 0usize;
        while start < fills.len() {
            let mut bytes = 0u64;
            let mut end = start;
            while end < fills.len() {
                let slot = self.caches[fills[end].1].shape.slot_bytes;
                if bytes > 0 && bytes + slot > capacity {
                    break;
                }
                bytes += slot;
                end += 1;
            }
            let batch = &fills[start..end];
            let owned;
            let upload = match &mapped {
                Some(uploads) => {
                    if let Some(copy) = pending[turn].take() {
                        copy.wait()?;
                    }
                    let upload = &uploads[turn];
                    let base = upload.mapped_ptr().ok_or_else(|| Fault::Unbound {
                        what: "a mapped upload for the weight cache's fills".to_string(),
                    })?;
                    upload.span(0, bytes)?;
                    // SAFETY: `upload` is mapped and spans `bytes` (checked
                    // above), and no pending copy reads it (its last one was
                    // waited on).
                    let laid = unsafe {
                        std::slice::from_raw_parts_mut(
                            base as *mut u8,
                            usize::try_from(bytes).unwrap_or(usize::MAX),
                        )
                    };
                    self.lay(laid, host, planes, batch)?;
                    upload
                }
                None => {
                    let mut upload =
                        B::Buffer::host(device, bytes.max(4), crate::books::owners::WEIGHT_CACHE)?;
                    image.resize(usize::try_from(bytes).unwrap_or(0), 0);
                    self.lay(&mut image, host, planes, batch)?;
                    upload.write(0, &image)?;
                    owned = upload;
                    &owned
                }
            };
            // One copy of many regions a segment, slots side by side merged.
            let mut frame = device.frame()?;
            let mut at = 0u64;
            let mut regions: Vec<(u64, u64, u64)> = Vec::new();
            let mut into: Option<(&B::Buffer, u64)> = None;
            for &(to, cache, _) in batch {
                let slot = self.caches[cache].shape.slot_bytes;
                let (buffer, local) = pools.locate(to)?;
                let segment = to - local;
                if into.is_some_and(|(_, held)| held != segment) {
                    let (buffer, _) = into.take().expect("checked");
                    frame.copy_regions(upload, buffer, &regions)?;
                    regions.clear();
                }
                into = Some((buffer, segment));
                match regions.last_mut() {
                    Some(last) if last.0 + last.2 == at && last.1 + last.2 == local => {
                        last.2 += slot;
                    }
                    _ => regions.push((at, local, slot)),
                }
                at += slot;
            }
            if let Some((buffer, _)) = into {
                frame.copy_regions(upload, buffer, &regions)?;
            }
            if mapped.is_some() {
                pending[turn] = Some(frame.commit_async(None)?);
                turn ^= 1;
            } else {
                frame.commit()?;
            }
            start = end;
        }
        for copy in pending.into_iter().flatten() {
            copy.wait()?;
        }
        Ok(())
    }

    /// Lays the rows of `fills`' blocks side by side in `image` (each slot
    /// whole: rows past the table's last and any gap between tables zero),
    /// split over [`fill_threads`] threads.
    fn lay(
        &self,
        image: &mut [u8],
        host: &HostTier<B>,
        planes: &BTreeMap<usize, &HostPlane>,
        fills: &[(u64, usize, u32)],
    ) -> Result<()> {
        let mut seats: Vec<(&mut [u8], usize, u32)> = Vec::with_capacity(fills.len());
        let mut rest = image;
        for &(_, cache, block) in fills {
            let len = usize::try_from(self.caches[cache].shape.slot_bytes).unwrap_or(0);
            let (seat, after) = rest.split_at_mut(len);
            seats.push((seat, cache, block));
            rest = after;
        }
        let threads = fill_threads().min(seats.len()).max(1);
        let chunk = seats.len().div_ceil(threads);
        let map = host.map();
        // One chunk's seats laid; the tab, which spawns no thread, lays
        // its one chunk ([`fill_threads`] is 1 there) in place.
        let lay_chunk = |seats: &mut [(&mut [u8], usize, u32)]| -> Result<()> {
            for (image, cache, block) in seats.iter_mut() {
                let shape = &self.caches[*cache].shape;
                let block = *block;
                let whole = u64::from(block + 1) * u64::from(shape.block_rows) <= shape.rows
                    && shape.tables.iter().map(|t| t.row_bytes).sum::<u64>() == shape.atom_bytes
                    && u64::from(shape.block_rows) * shape.atom_bytes == shape.slot_bytes;
                if !whole {
                    image.fill(0);
                }
                for k in 0..u64::from(shape.block_rows) {
                    let id = u64::from(block) * u64::from(shape.block_rows) + k;
                    if id >= shape.rows {
                        break;
                    }
                    for table in &shape.tables {
                        let plane = planes.get(&table.param).ok_or_else(|| Fault::Unbound {
                            what: format!(
                                "row table param {}, which the host tier does \
                                     not hold",
                                table.param
                            ),
                        })?;
                        let from = usize::try_from(k * shape.atom_bytes + table.origin)
                            .unwrap_or(usize::MAX);
                        let len = usize::try_from(table.row_bytes).unwrap_or(0);
                        plane.row_into(map, id, &mut image[from..from + len])?;
                    }
                }
            }
            Ok(())
        };
        #[cfg(target_arch = "wasm32")]
        let laid: Vec<Result<()>> = seats.chunks_mut(chunk).map(lay_chunk).collect();
        #[cfg(not(target_arch = "wasm32"))]
        let laid: Vec<Result<()>> = std::thread::scope(|scope| {
            let lay_chunk = &lay_chunk;
            seats
                .chunks_mut(chunk)
                .map(|seats| scope.spawn(move || lay_chunk(seats)))
                .collect::<Vec<_>>()
                .into_iter()
                .map(|worker| worker.join().expect("a fill worker does not panic"))
                .collect()
        });
        laid.into_iter().collect()
    }

    /// Rewrites every block's entry from its slot ref through the pool's
    /// chunk table: after a residency, and after an evacuation moves a
    /// chunk. The caller has drained every fire that reads the entries.
    pub fn restage(&mut self, pools: &Pools<B>) -> Result<()> {
        let entries = self.entries(pools)?;
        self.write_entries(&entries)
    }

    /// Every cache's entries as `pools`' chunk table places them, each
    /// cache's in one run of bytes, nothing written: what an evacuation
    /// resolves against its moved table before it commits a copy.
    pub fn entries(&self, pools: &Pools<B>) -> Result<Vec<Vec<u8>>> {
        let mut entries = Vec::with_capacity(self.caches.len());
        for cache in &self.caches {
            let mut units = Vec::with_capacity(cache.slots.len() * 4);
            for &slot in &cache.slots {
                let unit = if slot == NOT_HELD {
                    NOT_HELD
                } else {
                    let at =
                        pools.weight_slot(cache.shape.per_chunk, cache.shape.slot_bytes, slot)?;
                    u32::try_from(at / cache.unit).map_err(|_| Fault::Ceiling {
                        what: "pool units a row table's entry names",
                        need: at / cache.unit,
                        have: u64::from(u32::MAX),
                    })?
                };
                units.extend_from_slice(&unit.to_le_bytes());
            }
            entries.push(units);
        }
        Ok(entries)
    }

    /// Writes `entries` ([`Self::entries`]) into the caches' tables. The
    /// caller has drained every fire that reads them.
    pub fn write_entries(&mut self, entries: &[Vec<u8>]) -> Result<()> {
        for (cache, units) in self.caches.iter_mut().zip(entries) {
            cache.blocks.write(0, units)?;
        }
        Ok(())
    }

    /// The uses counted since the last call, and where each shape's blocks
    /// lie; the counts start over. The caller has drained every fire.
    pub fn uses(&mut self) -> Result<Uses> {
        let mut uses = Vec::new();
        let mut held = Vec::with_capacity(self.caches.len());
        for cache in &mut self.caches {
            let blocks = cache.shape.blocks as usize;
            let mut raw = vec![0u8; blocks * 4];
            cache.hits.read(0, &mut raw)?;
            for (block, word) in raw.as_chunks::<4>().0.iter().enumerate() {
                let n = u32::from_le_bytes(*word);
                if n > 0 {
                    uses.push((
                        WeightAtom {
                            shape: cache.shape.id,
                            atom: u32::try_from(block).unwrap_or(u32::MAX),
                        },
                        n,
                    ));
                }
            }
            cache.hits.zero_span(0, raw.len() as u64)?;
            let resident = cache.resident();
            held.push(WeightHeld {
                shape: cache.shape.id,
                resident,
                host: cache.shape.blocks - resident,
            });
        }
        Ok((uses, held))
    }

    /// Table `param`'s row table for a fire gathering `ids`, the pool as
    /// `pool` binds it: rows of blocks not resident staged from the host
    /// (`host`, the table's plane `plane`) for this fire. `ids` are the
    /// fire's rows from row `first` on (a class region's window of them):
    /// the stage is laid by the fire's rows, so the windows of one fire
    /// stage apart and a later region's rows never land over an earlier
    /// one's before either reads them. Where the ids are the fire's tokens
    /// staged in arm `ring`'s stage before the fire
    /// ([`RowCaches::prestage`]), that stage is read; where the host holds
    /// the ids (`known`: the window's tokens) the rows land in the stage in
    /// the frame's order ([`crate::backend::Frame::update`]), behind every
    /// fire before it; else after the frame recorded so far lands (`ids`
    /// may be written by it), the ids are read back and staged. `None`
    /// where `param` is not streamed.
    #[allow(clippy::too_many_arguments)]
    pub fn table(
        &self,
        handles: &Handles<B>,
        host: &HostTier<B>,
        plane: &HostPlane,
        param: usize,
        ids: Tensor,
        ring: Option<usize>,
        first: u32,
        known: Option<&[i32]>,
        read: &std::cell::RefCell<Option<(u32, Vec<i32>)>>,
        pool: crate::kernels_slang::Segments,
    ) -> Result<Option<crate::kernels_slang::gather::embed::RowTable>> {
        let Some(&(at, k)) = self.by_param.get(&param) else {
            return Ok(None);
        };
        let cache = &self.caches[at];
        let table = cache.shape.tables[k];
        // Routed ids (`[Tokens, k]`) hold `k` routes a token, each a row.
        let rows = ids.rows * ids.width.max(1);
        if u64::from(first) + u64::from(rows) > u64::from(self.rows) {
            return Err(Fault::Ceiling {
                what: "rows a fire stages of a row table",
                need: u64::from(first) + u64::from(rows),
                have: u64::from(self.rows),
            });
        }
        let missing = cache.slots.contains(&NOT_HELD);
        let known = known.filter(|known| known.len() == rows as usize);
        if missing && ring.is_none() {
            let mut held = read.borrow_mut();
            let ids_host: &[i32] = match known {
                Some(known) => known,
                None => {
                    if held.as_ref().is_none_or(|(buf, _)| *buf != ids.buf) {
                        B::with_frame(B::Frame::flush_settled).ok_or_else(|| {
                            Fault::Residency("no frame is recording on this thread".into())
                        })??;
                        let raw = handles.read(ids.buf, u64::from(rows) * 4)?;
                        let got = raw
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|w| i32::from_le_bytes(*w))
                            .collect();
                        *held = Some((ids.buf, got));
                    }
                    &held.as_ref().expect("read above").1
                }
            };
            let row_bytes = usize::try_from(table.row_bytes).unwrap_or(0);
            let mut stage_rows = vec![NOT_HELD; rows as usize];
            let mut image = vec![0u8; ids_host.len() * row_bytes];
            let mut last = 0usize;
            let (mut absent, mut pieces) = (Vec::new(), Vec::new());
            // The window's row `n` is the fire's row `first + n`, staged there.
            for (n, &raw) in ids_host.iter().enumerate() {
                let id = if raw >= 0 && u64::from(raw.unsigned_abs()) < cache.shape.rows {
                    u64::from(raw.unsigned_abs())
                } else {
                    0
                };
                let block = id / u64::from(cache.shape.block_rows.max(1));
                if cache.slots[block as usize] != NOT_HELD {
                    continue;
                }
                plane.locate(id..id + 1, &mut pieces)?;
                absent.push((n, id));
                stage_rows[n] = first.saturating_add(u32::try_from(n).unwrap_or(NOT_HELD));
                last = n + 1;
            }
            host.map().missed(&pieces)?;
            for (n, id) in absent {
                let row = &mut image[n * row_bytes..(n + 1) * row_bytes];
                plane.row_into(host.map(), id, row)?;
            }
            let bytes: Vec<u8> = stage_rows.iter().flat_map(|r| r.to_le_bytes()).collect();
            let (stage, staged) = (&cache.stage[k], &cache.staged[k]);
            let image = &image[..last * row_bytes];
            let (stage_at, staged_at) = (u64::from(first) * table.row_bytes, u64::from(first) * 4);
            if known.is_some() {
                // In the frame's order: no fire in flight reads it changed.
                B::with_frame(|frame| {
                    frame.update(stage, stage_at, image)?;
                    frame.update(staged, staged_at, &bytes)
                })
                .ok_or_else(|| Fault::Residency("no frame is recording on this thread".into()))??;
            } else {
                stage.write_shared(stage_at, image)?;
                staged.write_shared(staged_at, &bytes)?;
            }
        }
        let (stage, staged) = match ring {
            Some(arm) => {
                let (stage, staged) = cache.ring.get(arm).ok_or(Fault::Ceiling {
                    what: "fire arms a row table stages for",
                    need: arm as u64 + 1,
                    have: cache.ring.len() as u64,
                })?;
                (&stage[k], &staged[k])
            }
            None => (&cache.stage[k], &cache.staged[k]),
        };
        let bind = |buffer: &B::Buffer, len: u64, width: u32, dtype: Dtype| -> Result<Tensor> {
            let handle = handles.bind(buffer, 0, len.max(4))?;
            Ok(Tensor::new(
                handle,
                u32::try_from(len / (u64::from(width) * 4).max(1)).unwrap_or(u32::MAX),
                width,
                dtype,
            ))
        };
        let words = u32::try_from(table.row_bytes / 4).unwrap_or(u32::MAX);
        Ok(Some(crate::kernels_slang::gather::embed::RowTable {
            blocks: bind(
                &cache.blocks,
                u64::from(cache.shape.blocks) * 4,
                1,
                Dtype::U32,
            )?,
            staged: bind(staged, u64::from(self.rows) * 4, 1, Dtype::U32)?,
            stage: bind(
                stage,
                u64::from(self.rows) * table.row_bytes,
                words,
                Dtype::U32,
            )?,
            hits: bind(
                if k == 0 {
                    &cache.hits
                } else {
                    &self.spare_hits
                },
                u64::from(cache.shape.blocks) * 4,
                1,
                Dtype::U32,
            )?,
            pool,
            block_rows: cache.shape.block_rows,
            unit_words: u32::try_from(cache.unit / 4).unwrap_or(u32::MAX),
            origin: u32::try_from(table.origin / 4).unwrap_or(u32::MAX),
            atom_words: u32::try_from(cache.shape.atom_bytes / 4).unwrap_or(u32::MAX),
            first,
        }))
    }
}
