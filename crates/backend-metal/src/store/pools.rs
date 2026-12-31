//! The load's held state in one chunk pool ([`super::pool::Pool`]): every
//! cache row placed in the slot shapes of [`super::layout`], the slot refs the
//! runtime hands out translated to the physical slots kernels address, and
//! the copies, spills and evacuations that move slots.

use crate::kernels_metal::{KvPool, RecurrentPool, StateMap, Tensor};
use checkpoint::file::serve::{FirstReads, Piece};
use engine::chunk::{ChunkFacts, Evacuation, ShapeId, SlotCopy, WeightShape};
use engine::transfer::{DeviceReach, KvRun, MemoryDomain};
use poem_compiler::chunk::{ChunkRecipe, RowId, RsLayout, SlotLayout};
use poem_ir::{CacheRow, Dtype, Trace};

use super::layout::{FIXED, LIST, Layout, MAX_WINDOWS, RING, RS, Slots, WINDOWS};
use super::pool::Pool;
use super::{
    Seats, Spill, TableSeat, compressed_rows, elem_bytes, elem_size, narrow, row_stride, split,
};
use crate::device::ctx::Frame;
use crate::device::{Buffer, Context, Handles};
use crate::error::{Fault, Result};
use crate::run::{CachePool, CacheTable, PoolSlabs};
use crate::store::kv::{Facts, Paging};

/// One cache row's place in the pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Row {
    /// A kv row: its key run and value run in a list slot (one run when the
    /// trace shares one plane), `page_size` tokens of `*_cell` bytes each.
    Kv {
        /// The list its slots lie in, so the page table it reads.
        paging: TablePaging,
        head_dim: u32,
        kv_heads: u32,
        dtype: Dtype,
        keys: u64,
        values: u64,
        values_width: u64,
        keys_cell: u64,
        values_cell: u64,
    },
    /// A state row: `stride` elements, `pieces` pieces of `piece_atoms`
    /// atoms each at `offset` in the record's slots of `band`, found through
    /// segment table `map`.
    State {
        stride: u64,
        dtype: Dtype,
        offset: u64,
        band: usize,
        pieces: u32,
        piece_atoms: u32,
        map: usize,
    },
    /// The compressor state a pool gather keeps beside kv row `row`, in
    /// that row's slots (the recipe's `RowId::Pool` run): a projection plane
    /// at `kv` and a score plane at `score`, `width` elements a token.
    Compressed {
        row: u32,
        width: u64,
        paging: TablePaging,
        kv: u64,
        score: u64,
    },
}

/// One kv row's geometry as this shell stores it.
struct KvCells {
    head_dim: u32,
    kv_heads: u32,
    dtype: Dtype,
    keys_cell: u64,
    values_cell: u64,
    values_width: u64,
    own_values: bool,
}

/// Row `index` of `trace`, a kv row, as this shell stores it; `facts`
/// restates its heads.
#[allow(clippy::too_many_arguments)]
fn kv_cells(
    index: usize,
    name: &str,
    planes: &[u64],
    dtype: Dtype,
    trace_head_dim: u32,
    facts: &Facts,
) -> Result<KvCells> {
    let planes = split(name, planes)?;
    let width = planes.keys;
    let restated = facts
        .rows
        .get(index)
        .copied()
        .flatten()
        .filter(|seat| seat.kv_heads != 0);
    if let Some(seat) = restated {
        let heads = u64::from(seat.kv_heads) * u64::from(seat.head_dim);
        if heads != width {
            return Err(Fault::Unbound {
                what: format!(
                    "cache `{name}`, whose row is {width} wide while its consumers state {} \
                     heads of {}",
                    seat.kv_heads, seat.head_dim
                ),
            });
        }
    }
    // A restated seat, else the row's own head width, else the whole row a
    // head.
    let row_head_dim = (trace_head_dim != 0).then_some(trace_head_dim);
    let head_dim = restated
        .map(|seat| u64::from(seat.head_dim))
        .or(row_head_dim.map(u64::from))
        .unwrap_or(width);
    let kv_heads = restated
        .map(|seat| u64::from(seat.kv_heads))
        .or(row_head_dim.map(|d| width / u64::from(d)))
        .unwrap_or(1);
    let (head_dim, kv_heads) = if kv_heads == 0 {
        (width, 1)
    } else {
        (head_dim, kv_heads)
    };
    let block = restated.map(|seat| seat.head_dim).or(row_head_dim);
    Ok(KvCells {
        head_dim: u32::try_from(head_dim).unwrap_or(u32::MAX),
        kv_heads: u32::try_from(kv_heads).unwrap_or(u32::MAX),
        dtype,
        keys_cell: row_stride(name, dtype, width, block)?,
        values_cell: if planes.values == 0 {
            0
        } else {
            row_stride(name, dtype, planes.values, block)?
        },
        values_width: planes.values,
        own_values: !planes.shared && planes.values != 0,
    })
}

/// The rs list's slot as this shell reads it: `tokens` rows of each rs
/// plane, each of the shell's planes at `plane_at` in the slot (its
/// `tokens` rows one after another).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RsRows {
    pub tokens: u32,
    pub bytes: u64,
    pub plane_at: Vec<u64>,
}

/// The list a kv row's slots lie in, so the page table it reads: the kv
/// list or window list `k`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TablePaging {
    List,
    Window(u8),
}

/// One window list as the recipe lays it: its slot bytes, the rows its
/// window retains and the tokens (`T_w`) a slot holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowRows {
    pub bytes: u64,
    pub rows: u32,
    pub tokens: u32,
}

/// How a load's rows lay into the recipe's slots, before any pool is
/// reserved.
#[derive(Debug, Clone)]
pub struct Rows {
    rows: Vec<Row>,
    /// The recipe's chunk, its list slot and its tokens, its fixed slot and
    /// the slots a record takes.
    pub chunk_bytes: u64,
    pub list_bytes: u64,
    pub tokens: u32,
    pub fixed_bytes: u64,
    pub pieces: u32,
    /// Its states are a clip's alone ([`poem_compiler::frames::alone`]):
    /// written in place by the one lane that holds them, so a sequence takes
    /// one record.
    pub clip_states: bool,
    /// What the state rows of a record hold ([`poem_compiler::frames`]).
    state_bytes: u64,
    /// The window lists, in the recipe's order; none
    /// where nothing is windowed.
    pub windows: Vec<WindowRows>,
    /// The page tables a fire stages, by the list each pages: the kv
    /// list's first (the All axis's), then the window lists'.
    pub tables: Vec<TablePaging>,
    /// Each distinct set of record slots a state row's pieces lie in.
    pub bands: Vec<Vec<u32>>,
    pub rs: Option<RsRows>,
    /// The trace's cache rows each shape lays out, in order.
    pub kv_rows: Vec<u32>,
    pub state_rows: Vec<u32>,
    /// A windowed recipe's rings: the whole chunks a
    /// record's ring takes (`layout::RING`, one slot a chunk) and the
    /// windowed layers it holds, each with its bytes (`ChunkFacts::windowed`).
    pub ring: Option<RingRows>,
    /// Every kv row is windowed ([`poem_compiler::chunk::windowed_throughout`]):
    /// the load pages its lanes by a kv list of no bytes beside the rings
    /// ([`Layout::paged_beside_rings`]).
    pub beside_rings: bool,
}

/// A windowed recipe's rings, as [`Rows::plan`] reads them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RingRows {
    pub pieces: u32,
    pub layers: Vec<engine::chunk::WindowedLayer>,
}

/// Why the recipe and this shell disagree, as a load refusal.
fn disagree(what: String) -> Fault {
    Fault::Unbound {
        what: format!("the on-device Metal chunk recipe, which {what}"),
    }
}

impl Rows {
    /// The state rows: one segment map each in the tables run.
    #[must_use]
    pub fn state_rows(&self) -> usize {
        self.rows
            .iter()
            .filter(|row| matches!(row, Row::State { .. }))
            .count()
    }
}

impl Rows {
    pub(crate) fn page_size(&self, fallback: u32) -> u32 {
        if self.tokens > 0 {
            self.tokens
        } else {
            fallback
        }
    }

    /// The chunks a sequence holds by ref. Folded window rows live in the
    /// fixed rings, with one window buffer chunk for unfolded rows.
    pub(crate) fn sequence_chunks(&self, paging: Paging) -> u32 {
        let window = self.ring.as_ref().map_or(0, |ring| {
            Layout::least_record_slots(ring.pieces).saturating_add(1)
        });
        self.least_chunks(paging.pages_per_slot, &[])
            .saturating_add(window)
    }

    /// [`Layout::least_chunks`] for this load's rows, its window lists'
    /// seats `window_pages` slots each.
    pub(crate) fn least_chunks(&self, pages: u32, window_pages: &[u32]) -> u32 {
        Layout::least_chunks(
            self.chunk_bytes,
            [
                self.list_bytes,
                self.fixed_bytes,
                self.rs.as_ref().map_or(0, |rs| rs.bytes),
            ],
            if self.clip_states {
                self.pieces
            } else {
                Layout::least_record_slots(self.pieces)
            },
            pages,
            self.windows
                .iter()
                .zip(window_pages)
                .map(|(w, &pages)| (w.bytes, pages)),
        )
    }

    /// Test-only estimate of one token across every KV row and unaligned state.
    pub fn estimate(trace: &Trace, page_size: u32) -> Result<(u64, u64, u64)> {
        let facts = Facts::default();
        let mut token = 0u64;
        let mut state = 0u64;
        let stored = poem_compiler::budget::f32_states(trace);
        for (index, row) in trace.caches.iter().enumerate() {
            match row {
                CacheRow::Kv {
                    name,
                    planes,
                    dtype,
                    head_dim,
                    ..
                } => {
                    let kv = kv_cells(index, name, planes, *dtype, *head_dim, &facts)?;
                    token += kv.keys_cell + if kv.own_values { kv.values_cell } else { 0 };
                }
                CacheRow::State { name, slab, .. } => {
                    let dtype = stored[index];
                    state += slab.iter().product::<u64>() * elem_bytes(name, dtype)?;
                }
            }
        }
        let side = compressed_rows(trace)
            .iter()
            .map(|(_, width)| 2 * u64::from(page_size) * width * u64::from(elem_size(Dtype::Bf16)))
            .sum();
        Ok((token, state, side))
    }

    /// Lays `trace`'s rows where `recipe` (the compiler's on-device Metal
    /// chunk recipe, the one layout source) puts them; `facts` restates kv
    /// rows' heads, `rs` is the shell's rs buffer. Refuses where the recipe
    /// lays a row otherwise than this shell stores it.
    pub fn plan(
        trace: &Trace,
        recipe: &ChunkRecipe,
        facts: &Facts,
        rs: Option<&crate::rs::Layout>,
    ) -> Result<Rows> {
        let mut windows: Vec<WindowRows> = Vec::new();
        let mut window_runs: Vec<&[poem_compiler::chunk::TokenRun]> = Vec::new();
        // A windowed recipe (`chunks::MetalRing`): the window
        // buffer is the one window table's slot, its rows the window the
        // kernels bound (the widest layer's), its pages composed each fire
        // over the ring, the buffer and the fire's own rows.
        if let Some(windowed) = recipe.windowed.as_ref()
            && let Some(SlotLayout::List {
                tokens,
                bytes,
                rows,
                ..
            }) = windowed.buffer(recipe)
        {
            windows.push(WindowRows {
                bytes: *bytes,
                rows: windowed
                    .layers
                    .iter()
                    .map(|layer| layer.window)
                    .max()
                    .unwrap_or(0),
                tokens: *tokens,
            });
            window_runs.push(rows.as_slice());
        }
        for layout in recipe.windows() {
            if let SlotLayout::List {
                tokens,
                bytes,
                rows,
                window: Some(window),
            } = layout
            {
                windows.push(WindowRows {
                    bytes: *bytes,
                    rows: *window,
                    tokens: *tokens,
                });
                window_runs.push(rows.as_slice());
            }
        }
        if windows.len() > MAX_WINDOWS {
            return Err(disagree(format!(
                "keeps {} window lists ({}), where a load pages at most {MAX_WINDOWS}",
                windows.len(),
                recipe.shapes()
            )));
        }
        // The window list a row's run lies in, and its run.
        let windowed = |id: RowId| {
            window_runs
                .iter()
                .enumerate()
                .find_map(|(k, runs)| runs.iter().find(|run| run.row == id).map(|run| (k, run)))
        };
        let (tokens, list_bytes, runs) = match recipe.list() {
            Some(SlotLayout::List {
                tokens,
                bytes,
                rows,
                ..
            }) => (*tokens, *bytes, rows.as_slice()),
            _ => (0, 0, &[][..]),
        };
        let (fixed_bytes, pieces, fixed_runs) = match recipe.fixed() {
            Some(SlotLayout::Fixed {
                bytes,
                pieces_per_ws,
                rows,
                ..
            }) => (*bytes, *pieces_per_ws, rows.as_slice()),
            _ => (0, 0, &[][..]),
        };
        // Without a list the widest window slot is the kv page.
        let tokens = if list_bytes == 0 {
            windows.iter().map(|w| w.tokens).max().unwrap_or(0)
        } else {
            tokens
        };
        if let Some(window) = windows.iter().find(|w| w.tokens == 0 || w.tokens > tokens) {
            return Err(disagree(format!(
                "pages windowed rows {} tokens a window slot beside {tokens}-token kv pages, \
                 where a window list's slot holds no more than a kv page",
                window.tokens
            )));
        }
        let mut tables: Vec<TablePaging> = Vec::new();
        let mut rows = Vec::with_capacity(trace.caches.len());
        let mut bands: Vec<Vec<u32>> = Vec::new();
        let mut maps = 0usize;
        let mut kv_rows = Vec::new();
        let mut state_rows = Vec::new();
        let stored = poem_compiler::budget::f32_states(trace);
        for (index, row) in trace.caches.iter().enumerate() {
            let id = RowId::Cache(u32::try_from(index).unwrap_or(u32::MAX));
            match row {
                CacheRow::Kv {
                    name,
                    planes,
                    dtype,
                    head_dim,
                    ..
                } => {
                    let kv = kv_cells(index, name, planes, *dtype, *head_dim, facts)?;
                    let per_token = kv.keys_cell + if kv.own_values { kv.values_cell } else { 0 };
                    // Where the row lies: a kv list slot or a window list
                    // slot, and the tokens a run holds.
                    let (paging, offset, stated, run_tokens) =
                        if let Some(run) = runs.iter().find(|run| run.row == id) {
                            (TablePaging::List, run.offset, run.per_token, tokens)
                        } else if let Some((k, run)) = windowed(id) {
                            (
                                TablePaging::Window(u8::try_from(k).unwrap_or(u8::MAX)),
                                run.offset,
                                run.per_token,
                                windows[k].tokens,
                            )
                        } else {
                            return Err(disagree(format!("lays kv row `{name}` in no slot")));
                        };
                    if per_token != stated {
                        return Err(disagree(format!(
                            "lays kv row `{name}` at {stated} bytes a token, where this shell \
                             stores {per_token}"
                        )));
                    }
                    if !tables.contains(&paging) {
                        tables.push(paging);
                    }
                    let keys = offset;
                    let values = if kv.own_values {
                        keys + u64::from(run_tokens) * kv.keys_cell
                    } else {
                        keys
                    };
                    kv_rows.push(u32::try_from(index).unwrap_or(u32::MAX));
                    rows.push(Row::Kv {
                        paging,
                        head_dim: kv.head_dim,
                        kv_heads: kv.kv_heads,
                        dtype: kv.dtype,
                        keys,
                        values,
                        values_width: kv.values_width,
                        keys_cell: kv.keys_cell,
                        values_cell: kv.values_cell,
                    });
                }
                CacheRow::State { name, slab, .. } => {
                    let stride: u64 = slab.iter().product();
                    let dtype = stored[index];
                    let bytes = stride * elem_bytes(name, dtype)?;
                    let run = fixed_runs.iter().find(|run| run.row == id).ok_or_else(|| {
                        disagree(format!("lays state row `{name}` in no fixed slot"))
                    })?;
                    let atom = recipe.atoms.get(&id).ok_or_else(|| {
                        disagree(format!("states no atoms of state row `{name}`"))
                    })?;
                    if atom.bytes * atom.extent != bytes {
                        return Err(disagree(format!(
                            "sizes state row `{name}` at {} bytes, where this shell stores {bytes} \
                             ({dtype:?})",
                            atom.bytes * atom.extent
                        )));
                    }
                    if run.offset % u64::from(elem_size(dtype)) != 0 {
                        return Err(disagree(format!(
                            "lays state row `{name}` at byte {}, inside an element",
                            run.offset
                        )));
                    }
                    let band = match bands.iter().position(|band| *band == run.slots) {
                        Some(band) => band,
                        None => {
                            bands.push(run.slots.clone());
                            bands.len() - 1
                        }
                    };
                    state_rows.push(u32::try_from(index).unwrap_or(u32::MAX));
                    rows.push(Row::State {
                        stride,
                        dtype,
                        offset: run.offset,
                        band,
                        pieces: run.pieces,
                        piece_atoms: if run.pieces <= 1 {
                            u32::MAX
                        } else {
                            u32::try_from(run.atoms_per_piece).unwrap_or(u32::MAX)
                        },
                        map: maps,
                    });
                    maps += 1;
                }
            }
        }
        let rs = match rs {
            None => None,
            Some(layout) => Some(rs_rows(&recipe.rs, layout)?),
        };
        for (row, width) in compressed_rows(trace) {
            let id = RowId::Pool(row);
            let (paging, run, run_tokens) = if let Some(run) = runs.iter().find(|run| run.row == id)
            {
                (TablePaging::List, run, tokens)
            } else if let Some((k, run)) = windowed(id) {
                (
                    TablePaging::Window(u8::try_from(k).unwrap_or(u8::MAX)),
                    run,
                    windows[k].tokens,
                )
            } else {
                return Err(disagree(format!(
                    "keeps no compressor state beside kv row {row}, which a pool gather keys by"
                )));
            };
            let plane = width * u64::from(elem_size(Dtype::Bf16));
            if run.per_token != 2 * plane {
                return Err(disagree(format!(
                    "keeps kv row {row}'s compressor state at {} bytes a token, where this \
                     shell keeps two {plane}-byte planes",
                    run.per_token
                )));
            }
            rows.push(Row::Compressed {
                row,
                width,
                paging,
                kv: run.offset,
                score: run.offset + u64::from(run_tokens) * plane,
            });
        }
        let state_bytes = poem_compiler::frames::record_bytes(trace, |row| {
            let at = state_rows.iter().position(|&held| held as usize == row);
            let mut states = rows.iter().filter_map(|row| match row {
                Row::State { stride, dtype, .. } => Some(stride * u64::from(elem_size(*dtype))),
                Row::Kv { .. } | Row::Compressed { .. } => None,
            });
            at.and_then(|at| states.nth(at)).unwrap_or(0)
        });
        Ok(Rows {
            rows,
            chunk_bytes: recipe.chunk_bytes,
            list_bytes,
            tokens,
            fixed_bytes,
            pieces,
            clip_states: poem_compiler::frames::alone(trace),
            state_bytes,
            windows,
            // The kv list's table first (the All axis reads it), then the
            // window lists' in order.
            tables: {
                tables.sort_by_key(|paging| match paging {
                    TablePaging::List => 0,
                    TablePaging::Window(k) => 1 + u32::from(*k),
                });
                tables
            },
            bands,
            rs,
            kv_rows,
            state_rows,
            beside_rings: poem_compiler::chunk::windowed_throughout(trace),
            ring: recipe.windowed.as_ref().and_then(|windowed| {
                let SlotLayout::Fixed { pieces_per_ws, .. } = windowed.ring_shape(recipe)? else {
                    return None;
                };
                Some(RingRows {
                    pieces: *pieces_per_ws,
                    layers: windowed
                        .layers
                        .iter()
                        .zip(&windowed.region.layer_bytes)
                        .filter_map(|(layer, &bytes)| {
                            Some(engine::chunk::WindowedLayer {
                                layer: layer.layer?,
                                window: layer.window,
                                bytes,
                            })
                        })
                        .collect(),
                })
            }),
        })
    }
}

/// The rs planes' places in an rs-list slot, read off the recipe's
/// `RsLayout`: each rs row's run, its planes one after another, each plane
/// `tokens` rows; the shell's planes matched by the values they buffer.
fn rs_rows(rs: &RsLayout, layout: &crate::rs::Layout) -> Result<RsRows> {
    if rs.is_empty() {
        return Err(disagree(
            "states no rs list, where this shell buffers rs rows".to_string(),
        ));
    }
    let tokens = u64::from(rs.tokens);
    let mut plane_at: Vec<Option<u64>> = vec![None; layout.planes.len()];
    for (id, row) in &rs.rows {
        let run = rs
            .run(*id)
            .ok_or_else(|| disagree(format!("lays no run for rs row {id:?}")))?;
        for (at, plane) in row.planes.iter().enumerate() {
            let Some(mine) = layout.plane_of(plane.value.0, row.state) else {
                return Err(disagree(format!(
                    "buffers value {} in rs row {id:?}, which this shell does not buffer",
                    plane.value.0
                )));
            };
            if layout.planes[mine].row_bytes != plane.bytes {
                return Err(disagree(format!(
                    "buffers value {} at {} bytes a token, where this shell stores {}",
                    plane.value.0, plane.bytes, layout.planes[mine].row_bytes
                )));
            }
            let offset = run.offset + row.plane_at(at, tokens);
            match plane_at[mine] {
                Some(held) if held != offset => {
                    return Err(disagree(format!(
                        "lays this shell's rs plane of value {} at two places",
                        plane.value.0
                    )));
                }
                _ => plane_at[mine] = Some(offset),
            }
        }
    }
    let plane_at = plane_at
        .into_iter()
        .enumerate()
        .map(|(at, offset)| {
            offset.ok_or_else(|| {
                let plane = &layout.planes[at];
                disagree(format!(
                    "keeps no rs row for the {:?} plane of cache row {} this shell buffers",
                    plane.role, plane.cache
                ))
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(RsRows {
        tokens: rs.tokens,
        bytes: rs.bytes,
        plane_at,
    })
}

/// File fills with no host address: `(to, bytes)` for the pool to write.
type Unhosted = (u64, Vec<u8>);

/// `len` bytes from `from` of `slab`, a host-visible buffer, as the host
/// reads them.
fn host_bytes(slab: &crate::device::alloc::Slab, from: u64, len: u64) -> Result<&[u8]> {
    #[cfg(target_vendor = "apple")]
    {
        use objc2_metal::MTLBuffer as _;
        let have = slab.length() as u64;
        if from.checked_add(len).is_none_or(|end| end > have) {
            return Err(Fault::Ceiling {
                what: "bytes read of a weight's own memory",
                need: from.saturating_add(len),
                have,
            });
        }
        // SAFETY: in bounds (checked above) of a host-visible buffer the
        // weight cache holds alive; no frame in flight writes it.
        #[allow(unsafe_code)]
        Ok(unsafe {
            std::slice::from_raw_parts(
                slab.contents()
                    .as_ptr()
                    .cast::<u8>()
                    .add(usize::try_from(from).unwrap_or(usize::MAX)),
                usize::try_from(len).unwrap_or(usize::MAX),
            )
        })
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        let _ = (slab, from, len);
        Err(Fault::Deviceless)
    }
}

#[derive(Debug)]
pub struct Pools {
    paging: Paging,
    /// The stand-in page holds NaN ([`Pools::stand_in`]).
    junked: bool,
    rows: Vec<Row>,
    pool: Pool,
    layout: Layout,
    state_bytes: u64,
    /// Every state row's segment table, one after another, in the tables
    /// run.
    maps: Option<crate::inputs::Region>,
    /// Each buffer's GPU address, one ulong a buffer, where the range spans
    /// more than one: what kernels reach a page in a buffer past the second
    /// through (`kv_page.h`'s `pie_fc_part_table`). A buffer of its own,
    /// outside the pool: fixed for the load, so nothing written into the
    /// pool can move a page.
    parts_table: Option<Buffer>,
    /// Where the next of the engine's own tables lies in the tables run
    /// (`Reserved::Tables`), and where the run ends: range byte offsets.
    table_run: (u64, u64),
    shape_rows: [Vec<u32>; 2],
    /// Each distinct set of record slots a state row's pieces lie in.
    bands: Vec<Vec<u32>>,
    rs: Option<RsRows>,
    /// A windowed load's rings ([`Rows::ring`]).
    ring: Option<RingRows>,
    /// The page tables a fire stages, by the list each pages.
    tables: Vec<TablePaging>,
    /// The disk tier: one slot file of disk chunks, each a
    /// pool chunk on the direct I/O boundary, any shape's slots in any
    /// chunk, laid out as on the device.
    disk: Option<Spill>,
    /// The weight cache's row-streamed tables, a shape each (`super::rows`).
    weight_caches: Vec<super::streamed::Cache>,
    /// An evacuation moved the pool's table and restaging the weight
    /// caches' tables after it failed: the evacuation stands (the runtime
    /// counts it done), and every later fire is refused by this fault
    /// rather than read weights through tables that name moved chunks.
    weights_stale: Option<String>,
    /// The runtime holds the weight set for the load's life.
    weights_held: bool,
    /// The last weight residency taken whole ([`Pools::weight_residency`])
    /// or as a change of the rings' loan alone ([`Pools::ring_relend`]).
    last_residency: Option<engine::chunk::WeightResidency>,
    /// What checks the blocks of the serving file slots are filled from,
    /// each when first read ([`Pools::check_fills`]).
    first_reads: Option<std::sync::Mutex<FirstReads>>,
    /// The last commit the engine numbered ([`Pools::next_commit_seq`]):
    /// a ring-filled cache's fence counts in it.
    commit_seq: std::sync::atomic::AtomicU64,
}

/// A routed bank a weight cache streams ([`Pools::routed_bank`]): its
/// layer's atoms are `first_atom + expert * pieces + piece`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoutedBank {
    pub experts: u32,
    pub first_atom: u32,
    pub pieces: u32,
    /// The engine seats its atoms itself ([`Pools::ring_seat`]) before a
    /// commit reads them.
    pub ring: bool,
}

/// A table streamed by its rows, as a gather reads it: blocks of
/// `block_rows` rows, the atom of row `r` being `r / block_rows`.
#[derive(Debug, Clone, Copy)]
pub struct RowBank {
    pub cache: ShapeId,
    /// The atom of the table's first row block in its shape.
    pub first_atom: u32,
    pub rows: u64,
    pub block_rows: u32,
    /// The engine seats its atoms itself ([`Pools::ring_seat`]).
    pub ring: bool,
}

/// The first byte of physical slot `slot` of `shape`.
fn slot_at(layout: &Layout, shape: &Slots, slot: u32) -> u64 {
    u64::from(slot / shape.per_chunk) * layout.chunk_bytes
        + u64::from(slot % shape.per_chunk) * shape.slot_bytes
}

impl Pools {
    /// A windowed load's rings: the chunks a record's ring takes and the
    /// windowed layers it holds (`ChunkFacts::windowed`).
    #[must_use]
    pub fn ring(&self) -> Option<&RingRows> {
        self.ring.as_ref()
    }

    /// A pool of `chunks` chunks of `chunk_bytes` holding no state rows:
    /// only the guest shapes (`INSTANCE`, `CHANNEL`), every segment
    /// committed. For tests of what guests place in slots.
    #[cfg(all(test, target_vendor = "apple"))]
    pub(crate) fn guests_only(device: &Context, chunk_bytes: u64, chunks: u32) -> Result<Pools> {
        Self::guests_over(device, chunk_bytes, chunks, chunks)
    }

    /// [`Pools::guests_only`] in segments of `segment` chunks, every
    /// segment committed: under [`super::pool::cap_parts`], a buffer a
    /// segment.
    #[cfg(all(test, target_vendor = "apple"))]
    pub(crate) fn guests_over(
        device: &Context,
        chunk_bytes: u64,
        chunks: u32,
        segment: u32,
    ) -> Result<Pools> {
        let layout = Layout::new(chunk_bytes, chunks, segment, 16, [0, 0], 1, 0, 0)?;
        let rows = Rows {
            rows: Vec::new(),
            chunk_bytes,
            list_bytes: 0,
            tokens: 16,
            fixed_bytes: 0,
            pieces: 1,
            clip_states: false,
            state_bytes: 0,
            windows: Vec::new(),
            tables: Vec::new(),
            bands: Vec::new(),
            rs: None,
            kv_rows: Vec::new(),
            state_rows: Vec::new(),
            ring: None,
            beside_rings: false,
        };
        let paging = super::kv::Paging::of(16, 256, 1, 1)?;
        let mut pools = Pools::reserve(device, rows, layout, paging)?;
        pools.commit_segments(chunks.div_ceil(segment))?;
        Ok(pools)
    }

    /// A pool of `chunks` chunks of `chunk_bytes`, in segments of `segment`
    /// chunks, holding a kv list of `list_bytes` slots and nothing else,
    /// every segment committed: under [`super::pool::cap_parts`], a buffer a
    /// segment. For tests of how kernels reach pages past the first buffer.
    #[cfg(all(test, target_vendor = "apple"))]
    pub(crate) fn listed_over(
        device: &Context,
        chunk_bytes: u64,
        chunks: u32,
        segment: u32,
        list_bytes: u64,
        tables: u32,
    ) -> Result<Pools> {
        let mut layout = Layout::new(chunk_bytes, chunks, segment, 16, [list_bytes, 0], 1, 0, 0)?;
        layout.tables = tables;
        let rows = Rows {
            rows: Vec::new(),
            chunk_bytes,
            list_bytes,
            tokens: 16,
            fixed_bytes: 0,
            pieces: 1,
            clip_states: false,
            state_bytes: 0,
            windows: Vec::new(),
            tables: Vec::new(),
            bands: Vec::new(),
            rs: None,
            kv_rows: Vec::new(),
            state_rows: Vec::new(),
            ring: None,
            beside_rings: false,
        };
        let paging = super::kv::Paging::of(16, 256, 1, 1)?;
        let mut pools = Pools::reserve(device, rows, layout, paging)?;
        pools.commit_segments(chunks.div_ceil(segment))?;
        Ok(pools)
    }

    /// The pool `layout` sizes over `rows`, kv pages of `paging`'s size.
    pub fn reserve(device: &Context, rows: Rows, layout: Layout, paging: Paging) -> Result<Pools> {
        let mut pool = Pool::reserve(
            device,
            layout.chunk_bytes,
            layout.total_chunks,
            layout.segment_chunks,
            layout.act_span(),
            super::pool::part_cap(device),
        )?;
        // A page id names its slot under its buffer index, by its slot in
        // the buffer or by its chunk and index (`PageIds`): the paged shapes
        // (kv list, window lists, rs list) decide which, refused by name
        // where the bits do not hold them.
        // A kv list of no bytes names no page a kernel reads.
        let paged: Vec<(u32, u64)> = layout
            .list
            .iter()
            .filter(|list| list.slot_bytes > 0)
            .chain(
                (0..MAX_WINDOWS)
                    .filter_map(|k| layout.window(k))
                    .map(|w| &w.slots),
            )
            .chain(layout.rs.iter())
            .map(|slots| (slots.per_chunk, slots.slot_bytes))
            .collect();
        pool.split_slots(&paged)?;
        let list_slots = layout.list.map_or(0, |list| {
            u64::from(list.per_chunk) * u64::from(layout.total_chunks)
        });
        let mut pools = Pools {
            junked: false,
            paging: Paging {
                pages: list_slots.max(1),
                ..paging
            },
            maps: None,
            parts_table: None,
            shape_rows: [rows.kv_rows.clone(), rows.state_rows.clone()],
            state_bytes: rows.state_bytes,
            // A load without state rows still numbers each lane's seat: one
            // band of one id.
            bands: if rows.bands.is_empty() {
                vec![vec![0]]
            } else {
                rows.bands
            },
            rs: rows.rs,
            ring: rows.ring,
            tables: rows.tables,
            rows: rows.rows,
            pool,
            layout,
            disk: None,
            weight_caches: Vec::new(),
            weights_stale: None,
            weights_held: false,
            last_residency: None,
            first_reads: None,
            commit_seq: std::sync::atomic::AtomicU64::new(0),
            table_run: (
                layout.chunk_bytes,
                layout.chunk_bytes * u64::from(1 + layout.tables),
            ),
        };
        // The tables run is backed from the load on: the engine writes its
        // tables there before any fire.
        if layout.tables > 0 {
            let segments = (1 + layout.tables).div_ceil(layout.segment_chunks.max(1));
            pools.pool.commit_segments(segments)?;
        }
        pools.write_maps(device)?;
        pools.write_parts_table(device)?;
        Ok(pools)
    }

    /// Writes the buffers' address table where the range spans more than
    /// [`PoolParts::NAMED`](crate::device::library::PoolParts::NAMED)
    /// buffers: kernels reach a page or a state segment in the first four
    /// through load constants and the rest through it. The table is fixed
    /// for the load, so it lies in a buffer of its own, outside the pool: no
    /// write into the pool's chunks, stray or not, can move a page.
    fn write_parts_table(&mut self, device: &Context) -> Result<()> {
        if self.pool.parts() <= crate::device::library::PoolParts::NAMED {
            return Ok(());
        }
        let words: Vec<u8> = self
            .pool
            .addresses()
            .iter()
            .flat_map(|address| address.to_le_bytes())
            .collect();
        let mut table = Buffer::zeroed(device, words.len() as u64)?;
        table.write(0, &words)?;
        self.parts_table = Some(table);
        Ok(())
    }

    /// How kernels reach the pool's buffers past the first, where the range
    /// spans more than one buffer
    /// ([`crate::device::library::PoolParts`]).
    #[must_use]
    pub fn part_reach(&self) -> Option<crate::device::library::PoolParts> {
        if self.pool.parts() < 2 {
            return None;
        }
        let addresses = self.pool.addresses();
        let mut next = [0u64; 3];
        for (slot, address) in next.iter_mut().zip(addresses.iter().skip(1)) {
            *slot = *address;
        }
        Some(crate::device::library::PoolParts {
            table: self
                .parts_table
                .as_ref()
                .and_then(|table| table.address_at(0))
                .unwrap_or(0),
            shift: self.pool.part_shift(),
            first: addresses[0],
            next,
        })
    }

    /// Writes each state row's segment table: the bank is the whole pool,
    /// a chunk `chunk_bytes` apart, a slot the fixed slot apart, the row at
    /// its offset in each of its pieces' slots; a segment a buffer.
    fn write_maps(&mut self, device: &Context) -> Result<()> {
        let Some(fixed) = self.layout.fixed else {
            return Ok(());
        };
        let mut tables = Vec::new();
        for row in &self.rows {
            let Row::State {
                dtype,
                offset,
                pieces,
                piece_atoms,
                ..
            } = *row
            else {
                continue;
            };
            let element = u64::from(elem_size(dtype));
            // A segment a buffer: each base is the row's first element in
            // its own buffer, from the bank's place there (the bank binds
            // the first buffer from its start); a kernel reaches a segment
            // past the first through that buffer's own address
            // (`state_map.h`'s `pie_state_bank`).
            let parts = self.pool.parts();
            let map = StateMap {
                slot_stride: fixed.slot_bytes / element,
                chunk_slots: fixed.per_chunk,
                chunk_stride: self.layout.chunk_bytes / element,
                seg_chunks: if parts == 1 {
                    u32::MAX
                } else {
                    self.pool.part_chunks()
                },
                piece_atoms,
                pieces: pieces.max(1),
                bases: vec![offset / element; parts],
            };
            tables.extend(map.bytes());
        }
        if tables.is_empty() {
            return Ok(());
        }
        let mut region = self.run_table(device, tables.len() as u64)?;
        region.write(0, &tables)?;
        self.maps = Some(region);
        Ok(())
    }

    /// The tables run's bytes the state maps of `state_rows` state rows take
    /// where the range spans at most `parts` buffers: what a load counts into
    /// the run before it lays it. (The buffers' address table lies in a
    /// buffer of its own, [`Pools::part_reach`].)
    #[must_use]
    pub fn map_bytes(state_rows: usize, parts: usize) -> u64 {
        match state_rows {
            0 => 0,
            rows => crate::arena::room(rows as u64 * super::state_map_bytes(parts)),
        }
    }

    /// `bytes` of the tables run (`Reserved::Tables`), zeroed and written
    /// through its host runs: one of the engine's own load-time tables. The
    /// run was sized for every one at the load; one past it is refused.
    pub fn run_table(&mut self, device: &Context, bytes: u64) -> Result<crate::inputs::Region> {
        let (at, end) = self.table_run;
        let room = crate::arena::room(bytes.max(1));
        if at + room > end {
            return Err(Fault::Ceiling {
                what: "bytes of the engine's tables run",
                need: at + room - self.layout.chunk_bytes,
                have: end - self.layout.chunk_bytes,
            });
        }
        let (part, local) = self.pool.locate(at);
        if self.pool.locate(at + room - 1).0 != part {
            return Err(Fault::Residency(format!(
                "a {bytes}-byte table of the engine's tables run would straddle two of the \
                 pool's buffers"
            )));
        }
        let mut region = crate::inputs::Region::unplaced(bytes, Buffer::zeroed(device, 0)?);
        region.place(self.pool.part_view(part).clone(), local);
        region.rehost(self.pool.host_runs(at, room)?)?;
        self.table_run.0 = at + room;
        Ok(region)
    }

    /// The tables run's bytes, laid or not: model bytes in the pool.
    #[must_use]
    pub fn tables_run_bytes(&self) -> u64 {
        u64::from(self.layout.tables) * self.layout.chunk_bytes
    }

    /// Each band's width: the ids a lane's or a row's table holds for the
    /// state rows whose pieces lie in that band's record slots.
    #[must_use]
    pub fn bands(&self) -> Vec<u32> {
        self.bands
            .iter()
            .map(|band| u32::try_from(band.len()).unwrap_or(u32::MAX))
            .collect()
    }

    /// `record`'s physical piece ids as each band reads them, band after
    /// band.
    #[must_use]
    pub fn band_ids(&self, record: &[u32]) -> Vec<i32> {
        self.bands
            .iter()
            .flatten()
            .map(|&slot| record.get(slot as usize).map_or(-1, |&id| id as i32))
            .collect()
    }

    /// The rs buffer's place in a record, where the load buffers one.
    #[must_use]
    pub fn rs_rows(&self) -> Option<&RsRows> {
        self.rs.as_ref()
    }

    /// A lane's rs-list pages as kernels address them, in token order from
    /// the verb's base: `refs` (rs-list slot refs) as page ids
    /// ([`super::pool::PageIds`]), or, seat-addressed, seat `seat`'s run.
    /// Named, not checked backed: a fire that reads them checks each
    /// ([`Pools::admit_rs_page`]), as it does its kv pages; the load's walk
    /// names pages past what the load backs and reads none.
    pub fn rs_pages(&self, refs: &[u32], seat: Option<u32>) -> Result<Vec<u32>> {
        let rs = *self.shape(RS)?;
        refs.iter()
            .enumerate()
            .map(|(at, &r)| {
                let slot = match seat {
                    Some(seat) => {
                        let per = self.paging.pages_per_slot;
                        rs.seat_ref(seat * per + u32::try_from(at).unwrap_or(u32::MAX))?
                    }
                    None => r,
                };
                Ok(self.pool.slot_page(self.physical(RS, slot)?, rs.per_chunk))
            })
            .collect()
    }

    #[must_use]
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// The pool's buffer, for the rs buffer pages that live in it.
    #[must_use]
    pub fn view(&self) -> &Buffer {
        self.pool.view()
    }

    /// The pool as the runtime counts it.
    #[must_use]
    pub fn chunk_facts(&self) -> ChunkFacts {
        let mut facts = self.layout.facts(
            self.pool.growth(),
            self.pool.committed_segments(),
            &self.shape_rows,
        );
        facts.run_chunks = self.pool.part_chunks();
        // A windowed load's rings: the layers they hold, and their bytes in
        // the record; the record's state bytes are the
        // shell's to add (`Shell::chunk_facts`).
        if let Some(ring) = &self.ring {
            facts.windowed.clone_from(&ring.layers);
            facts.record_bytes = ring.layers.iter().map(|layer| layer.bytes).sum();
        }
        // A ring-filled shape is the engine's own: the runtime names none of
        // its atoms, claims none of its floor (the ring's, in the tables
        // run, stated as what one fire reads of it) and may lend it slots of
        // chunks no state needs (`WeightShape::lendable`).
        facts.weights = self
            .weight_caches
            .iter()
            .filter_map(|cache| {
                if !cache.ringed() {
                    return Some(cache.facts());
                }
                // A ring its floor holds whole takes no loan.
                (cache.lendable() > 0).then(|| WeightShape {
                    floor_slots: cache.ring_size().map_or(0, |(floor, _)| floor),
                    lendable: cache.lendable(),
                    reclaimable: false,
                    staged: 0,
                    ..cache.facts()
                })
            })
            .collect();
        facts.disk_chunks = self.disk_chunks();
        facts
    }

    fn shape(&self, id: ShapeId) -> Result<&Slots> {
        self.layout.shape(id).ok_or_else(|| Fault::Unbound {
            what: format!("slot shape {id}, which this pool does not hold"),
        })
    }

    /// The physical chunk and index slot ref `slot` of `shape` sits at.
    fn place(&self, shape: &Slots, slot: u32) -> Result<(u32, u32)> {
        let (chunk, index) = shape.split(slot);
        if chunk == 0 || chunk >= self.layout.total_chunks {
            return Err(Fault::Ceiling {
                what: "chunks a slot ref may name (past the null chunk)",
                need: u64::from(chunk) + 1,
                have: u64::from(self.layout.total_chunks),
            });
        }
        let physical = self.pool.physical(chunk)?;
        // Chunks 1..1+tables are the engine's own (`Reserved::Tables`): a
        // kv page, a copy's end or a held table that named one would land
        // on the delta table, the state maps or the bank tables.
        let tables = 1..1 + self.layout.tables;
        if tables.contains(&chunk) || tables.contains(&physical) {
            return Err(Fault::Residency(format!(
                "slot ref {slot} of shape {} lies in chunk {chunk} (physical {physical}), \
                 inside the engine's tables run (chunks {}..{}), which no slot names",
                shape.id, tables.start, tables.end
            )));
        }
        self.pool.clear_of_carve(chunk, physical)?;
        Ok((physical, index))
    }

    /// The physical slot kernels address for slot ref `slot` of `shape`.
    fn physical(&self, id: ShapeId, slot: u32) -> Result<u32> {
        let shape = *self.shape(id)?;
        let (chunk, index) = self.place(&shape, slot)?;
        Ok(chunk * shape.per_chunk + index)
    }

    /// Slot ref `slot` of shape `id` as a guest's table or ring holds it
    /// (`program::held`): the buffer it lies in, its byte offset there, the host address of
    /// its first byte (through the heap under it), and its bytes.
    pub fn slot_place(
        &self,
        id: ShapeId,
        slot: u32,
    ) -> Result<(Buffer, u64, std::ptr::NonNull<u8>, u64)> {
        let (view, at, runs, slot_bytes) = self.slot_runs(id, slot)?;
        // One host address: the slot lies in one heap (a chunk may cross a
        // heap's end; a slot a table or ring holds does not).
        let [(_, _, host)] = runs[..] else {
            return Err(Fault::Device {
                call: "slot host address",
                why: format!(
                    "slot {slot} of shape {id} crosses a placement heap's end, so no one \
                     host address spans it; write it through its host runs"
                ),
            });
        };
        Ok((view, at, host, slot_bytes))
    }

    /// Bytes `[at, at + bytes)` from the start of slot ref `slot` of shape
    /// `id` (inside its chunk): the buffer they lie in, their byte offset
    /// there, and their host runs `(from, len, address)`, one a placement
    /// heap they cross (a chunk, and a slot in it, may cross a heap's end;
    /// the view holds them in one span either way).
    #[allow(clippy::type_complexity)]
    pub fn span_runs(
        &self,
        id: ShapeId,
        slot: u32,
        at: u64,
        bytes: u64,
    ) -> Result<(Buffer, u64, Vec<(u64, u64, std::ptr::NonNull<u8>)>)> {
        let shape = *self.shape(id)?;
        let (chunk, index) = self.place(&shape, slot)?;
        let global =
            u64::from(chunk) * self.layout.chunk_bytes + u64::from(index) * shape.slot_bytes + at;
        self.pool.admit(chunk)?;
        let runs = self.pool.host_runs(global, bytes)?;
        let (view, offset) = self.pool.view_at(global);
        Ok((view.clone(), offset, runs))
    }

    /// Slot ref `slot` of shape `id`: the buffer it lies in, its byte offset
    /// there, its bytes' host runs `(from, len, address)` (one a heap they
    /// cross) and its bytes.
    #[allow(clippy::type_complexity)]
    pub fn slot_runs(
        &self,
        id: ShapeId,
        slot: u32,
    ) -> Result<(Buffer, u64, Vec<(u64, u64, std::ptr::NonNull<u8>)>, u64)> {
        let shape = *self.shape(id)?;
        let (chunk, index) = self.place(&shape, slot)?;
        let global =
            u64::from(chunk) * self.layout.chunk_bytes + u64::from(index) * shape.slot_bytes;
        self.pool.admit(chunk)?;
        let runs = self.pool.host_runs(global, shape.slot_bytes)?;
        let (view, at) = self.pool.view_at(global);
        Ok((view.clone(), at, runs, shape.slot_bytes))
    }

    /// The contiguous pieces a guest's state lies in (`engine::ScratchPlace`):
    /// a run of `Instance` slots in one chunk, or runs of whole chunks, each
    /// from its first logical chunk. Each piece as the buffer it lies in,
    /// its offset there, its offset in the pool (what host runs are asked
    /// by) and its bytes; none for `None`.
    pub fn guest_pieces(&self, place: &engine::ScratchPlace) -> Result<Vec<GuestPiece>> {
        match place {
            engine::ScratchPlace::None => Ok(Vec::new()),
            engine::ScratchPlace::Run { first, slots } => {
                let shape = *self.shape(super::layout::INSTANCE)?;
                let (chunk, index) = self.place(&shape, *first)?;
                let last = index + slots.saturating_sub(1);
                if *slots == 0 || last >= shape.per_chunk {
                    return Err(Fault::Residency(format!(
                        "a guest's run of {slots} `Instance` slot(s) from ref {first} passes \
                         its chunk of {} slots",
                        shape.per_chunk
                    )));
                }
                self.pool.admit(chunk)?;
                let global = u64::from(chunk) * self.layout.chunk_bytes
                    + u64::from(index) * shape.slot_bytes;
                let (view, local) = self.pool.view_at(global);
                Ok(vec![GuestPiece {
                    view: view.clone(),
                    local,
                    global,
                    bytes: u64::from(*slots) * shape.slot_bytes,
                }])
            }
            engine::ScratchPlace::Chunks { run, pieces } => pieces
                .iter()
                .map(|&logical| {
                    let physical = self.pool.physical(logical)?;
                    for at in 0..*run {
                        self.pool.admit(physical + at)?;
                    }
                    let global = u64::from(physical) * self.layout.chunk_bytes;
                    let (view, local) = self.pool.view_at(global);
                    Ok(GuestPiece {
                        view: view.clone(),
                        local,
                        global,
                        bytes: u64::from(*run) * self.layout.chunk_bytes,
                    })
                })
                .collect(),
        }
    }

    /// The bytes of one `Instance` slot and the slots a chunk holds: what
    /// the runtime places a guest's state by.
    pub fn instance_slots(&self) -> Result<(u64, u32)> {
        let shape = *self.shape(super::layout::INSTANCE)?;
        Ok((shape.slot_bytes, shape.per_chunk))
    }

    /// A chunk's bytes.
    #[must_use]
    pub fn chunk_bytes(&self) -> u64 {
        self.layout.chunk_bytes
    }

    /// The slots of shape `id` one chunk holds.
    pub fn slots_per_chunk(&self, id: ShapeId) -> Result<u32> {
        Ok(self.shape(id)?.per_chunk)
    }

    /// The bytes of one slot of shape `id`.
    pub fn slot_bytes(&self, id: ShapeId) -> Result<u64> {
        Ok(self.shape(id)?.slot_bytes)
    }

    /// The byte offset of slot ref `slot` of shape `id`: where its chunk
    /// lies now in the pool's global byte space.
    pub(crate) fn slot_offset(&self, id: ShapeId, slot: u32) -> Result<u64> {
        let shape = *self.shape(id)?;
        let (chunk, index) = self.place(&shape, slot)?;
        Ok(u64::from(chunk) * self.layout.chunk_bytes + u64::from(index) * shape.slot_bytes)
    }

    /// A lane's kv pages as kernels address them: `refs` (slot refs of the
    /// list shape) as physical pages, or, seat-addressed, seat `seat`'s
    /// `pages` pages.
    pub fn kv_pages(&self, refs: &[u32], seat: Option<(u32, u32)>) -> Result<Vec<u32>> {
        // A load whose every kv row is windowed pages nothing in a list
        // (its kv list, beside the rings, holds no bytes).
        if self.layout.list.is_none_or(|list| list.slot_bytes == 0) {
            return Ok(Vec::new());
        }
        if let Some((slot, pages)) = seat
            && refs.is_empty()
        {
            let list = *self.shape(LIST)?;
            let first = u64::from(slot) * u64::from(self.paging.pages_per_slot);
            return (0..pages)
                .map(|page| {
                    let id = u32::try_from(first + u64::from(page)).unwrap_or(u32::MAX);
                    Ok(self
                        .pool
                        .slot_page(self.physical(LIST, list.seat_ref(id)?)?, list.per_chunk))
                })
                .collect();
        }
        let list = *self.shape(LIST)?;
        refs.iter()
            .map(|&r| Ok(self.pool.slot_page(self.physical(LIST, r)?, list.per_chunk)))
            .collect()
    }

    /// The page a beam's rows name until the device says theirs
    /// ([`poem_exec::store::kv::stand_in`]): no lane's, and in a debug build
    /// NaN, so that one left standing shows.
    pub fn stand_in(&mut self) -> Result<Option<u32>> {
        let Some(list) = self.layout.list else {
            return Ok(None);
        };
        let others = (self.layout.shapes())
            .filter(|shape| shape.id != list.id)
            .map(|shape| shape.slot_bytes);
        let Some(slot) = poem_exec::store::kv::stand_in(list.per_chunk, list.slot_bytes, others)
        else {
            return Ok(None);
        };
        let slot = self.pool.physical(0)? * list.per_chunk + slot;
        if cfg!(debug_assertions) && !self.junked {
            // (no kernel reads or writes it but where a page was left unsaid)
            let bytes = usize::try_from(list.slot_bytes).unwrap_or(0);
            let at = slot_at(&self.layout, &list, slot);
            self.pool.write(at, &vec![0xFF; bytes])?;
            self.junked = true;
        }
        Ok(Some(self.pool.slot_page(slot, list.per_chunk)))
    }

    /// The page tables a fire stages, by the list each pages: the kv
    /// list's first, the All axis's.
    #[must_use]
    pub fn tables(&self) -> &[TablePaging] {
        &self.tables
    }

    /// The page table the rows paged in `paging`'s list read.
    #[must_use]
    pub fn table_of(&self, paging: TablePaging) -> usize {
        self.tables
            .iter()
            .position(|&held| held == paging)
            .unwrap_or(0)
    }

    /// Window list `k`'s paging: `T_w` tokens a page, as
    /// many pages a seat as its context fills.
    #[must_use]
    pub fn window_paging(&self, k: usize) -> Paging {
        let tokens = self.layout.window(k).map_or(1, |w| w.tokens.max(1));
        Paging {
            page_size: tokens,
            pages_per_slot: self.paging.context().div_ceil(tokens).max(1),
            ..self.paging
        }
    }

    /// The most pages a seat takes in any window list.
    #[must_use]
    pub fn window_pages_per_slot(&self) -> u32 {
        (0..MAX_WINDOWS)
            .filter(|&k| self.layout.window(k).is_some())
            .map(|k| self.window_paging(k).pages_per_slot)
            .max()
            .unwrap_or(0)
    }

    /// A window list `k` page's bytes: what its page id steps by in a
    /// chunk ([`super::pool::PageIds`]).
    fn window_stride(&self, k: usize) -> u64 {
        self.layout
            .window(k)
            .map_or(0, |window| window.slots.slot_bytes)
    }

    /// Window table `k`'s slot refs `refs` as kernels address them, page
    /// ids ([`super::pool::PageIds`]); 0 (a slot trimmed behind the window)
    /// the null chunk.
    pub fn window_pages(&self, k: usize, refs: &[u32]) -> Result<Vec<u32>> {
        let id = WINDOWS[k.min(MAX_WINDOWS - 1)];
        let window = *self.shape(id)?;
        refs.iter()
            .map(|&slot| -> Result<u32> {
                if slot == 0 {
                    return Ok(0);
                }
                let physical = self.physical(id, slot)?;
                self.pool.admit(physical / window.per_chunk.max(1))?;
                Ok(self.pool.slot_page(physical, window.per_chunk))
            })
            .collect()
    }

    /// Seat `seat`'s ring on a ring load, `pages` window slots of table `k`
    /// by slot ref: the first of its seat run (a seat-addressed lane folds
    /// every fire through it, and holds no buffer).
    pub fn window_seat_ring(&self, k: usize, seat: u32, pages: u32) -> Result<Vec<u32>> {
        let window = *self.shape(WINDOWS[k.min(MAX_WINDOWS - 1)])?;
        let per_seat = window.seat_slots / self.layout.seats.max(1);
        if per_seat < pages {
            return Err(Fault::Ceiling {
                what: "window slots of a seat's run, for its ring",
                need: u64::from(pages),
                have: u64::from(per_seat),
            });
        }
        (0..pages)
            .map(|j| window.seat_ref(seat * per_seat + j))
            .collect()
    }

    /// Where window table `k`'s slot ref `slot` lies, in bytes of the range.
    pub fn window_slot_offset(&self, k: usize, slot: u32) -> Result<u64> {
        self.slot_offset(WINDOWS[k.min(MAX_WINDOWS - 1)], slot)
    }

    /// Checks the backing chunks of a snapshot's ring.
    pub(crate) fn admit_ring_pieces(&self, pieces: &[u32]) -> Result<()> {
        let ring = self.shape(RING)?;
        pieces
            .iter()
            .try_for_each(|&piece| self.pool.admit(self.place(ring, piece)?.0))
    }

    /// Where window slot `index` of physical chunk `chunk` lies (a page the
    /// range's own-row chunks hold, no slot ref of its own), and its page id.
    pub fn window_slot_at(&self, k: usize, chunk: u32, index: u32) -> Result<(u64, u32)> {
        let window = *self.shape(WINDOWS[k.min(MAX_WINDOWS - 1)])?;
        let per = window.per_chunk.max(1);
        Ok((
            u64::from(chunk) * self.layout.chunk_bytes + u64::from(index) * window.slot_bytes,
            self.pool.slot_page(chunk * per + index, per),
        ))
    }

    /// Window table `k`'s slot bytes.
    pub fn window_slot_bytes(&self, k: usize) -> Result<u64> {
        Ok(self.shape(WINDOWS[k.min(MAX_WINDOWS - 1)])?.slot_bytes)
    }

    /// Window table `k`'s slots a chunk.
    pub fn window_slots_a_chunk(&self, k: usize) -> Result<u32> {
        Ok(self
            .shape(WINDOWS[k.min(MAX_WINDOWS - 1)])?
            .per_chunk
            .max(1))
    }

    /// Copies whole window slots of table `k`, `(from, to)` byte offsets, in
    /// `frame`: a boundary own-row page filled from its ring page.
    pub fn copy_window_slots(
        &self,
        frame: &mut Frame,
        k: usize,
        copies: &[(u64, u64)],
    ) -> Result<()> {
        let bytes = self.shape(WINDOWS[k.min(MAX_WINDOWS - 1)])?.slot_bytes;
        for &(from, to) in copies {
            self.pool.copy(frame, from, to, bytes)?;
        }
        Ok(())
    }

    /// A windowed fold's copies in `frame`:
    /// each `(source slot's byte, ring slot's byte, first row, rows)` of window
    /// table `k`'s slot shape copies those rows of every windowed layer's keys
    /// and values from the source slot to the ring slot, at the same rows.
    pub fn fold_window_rows(
        &self,
        frame: &mut Frame,
        k: usize,
        copies: &[(u64, u64, u32, u32)],
    ) -> Result<()> {
        if copies.is_empty() {
            return Ok(());
        }
        let paging = TablePaging::Window(u8::try_from(k).unwrap_or(u8::MAX));
        let runs: Vec<(u64, u64, u64, u64)> = self
            .rows
            .iter()
            .filter_map(|row| match row {
                Row::Kv {
                    paging: at,
                    keys,
                    values,
                    keys_cell,
                    values_cell,
                    ..
                } if *at == paging => Some((*keys, *keys_cell, *values, *values_cell)),
                // A pool gather's compressor state beside a windowed row:
                // its projection and score planes, a cell a row each, move
                // with the rows they were computed from.
                Row::Compressed {
                    paging: at,
                    width,
                    kv,
                    score,
                    ..
                } if *at == paging => {
                    let cell = width * u64::from(elem_size(Dtype::Bf16));
                    Some((*kv, cell, *score, cell))
                }
                _ => None,
            })
            .collect();
        for &(from, to, first, rows) in copies {
            for &(keys, keys_cell, values, values_cell) in &runs {
                let at = u64::from(first);
                let len = u64::from(rows);
                self.pool.copy(
                    frame,
                    from + keys + at * keys_cell,
                    to + keys + at * keys_cell,
                    len * keys_cell,
                )?;
                if values != keys {
                    self.pool.copy(
                        frame,
                        from + values + at * values_cell,
                        to + values + at * values_cell,
                        len * values_cell,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// The page explicit write descriptor page `page` names, as kernels
    /// address it (its buffer in the high bits, as `kv_pages` states it).
    pub fn kv_page(&self, page: u32) -> Result<u32> {
        let list = *self.shape(LIST)?;
        Ok(self
            .pool
            .slot_page(self.physical(LIST, page)?, list.per_chunk))
    }

    /// A lane's record as kernels address it, one physical id a piece:
    /// `refs` (slot refs of the fixed shape, a piece each), or seat
    /// `seat`'s record. The null record has none.
    pub fn record(&self, refs: Option<&[u32]>, seat: u32) -> Result<Vec<u32>> {
        if !self.has_state() {
            return Ok(vec![seat]);
        }
        let pieces = self.layout.pieces;
        match refs {
            Some(refs) => stated(refs, pieces)?
                .iter()
                .map(|&r| self.physical(FIXED, r))
                .collect(),
            None => {
                let fixed = *self.shape(FIXED)?;
                (0..pieces)
                    .map(|p| self.physical(FIXED, fixed.seat_ref(seat * pieces + p)?))
                    .collect()
            }
        }
    }

    /// The shape of the slots a record's own position is kept by: its fixed
    /// one, or its rings' where the load holds no other state.
    #[must_use]
    pub fn record_shape(&self) -> ShapeId {
        if self.has_state() { FIXED } else { RING }
    }

    /// The first slot ref of the record's [`Self::record_shape`], which stays
    /// with the record if its chunk moves.
    pub(crate) fn record_key(
        &self,
        refs: Option<&[u32]>,
        ring: Option<&[[u32; 2]]>,
        seat: u32,
    ) -> Result<Option<u32>> {
        if !self.has_state() {
            let first = ring.and_then(<[_]>::first);
            return Ok(first.map(|&[_, cow]| cow).filter(|&r| r != 0));
        }
        match refs {
            Some(refs) => Ok(refs.first().copied().filter(|&r| r != 0)),
            None => Ok(Some(
                self.shape(FIXED)?.seat_ref(seat * self.layout.pieces)?,
            )),
        }
    }

    #[must_use]
    pub fn state_slot_bytes(&self) -> u64 {
        self.state_bytes
    }

    /// Slot ref `slot` of shape `id`, read whole on the host. The caller
    /// has drained every frame that writes it.
    pub fn read_slot_bytes(&self, id: ShapeId, slot: u32) -> Result<Vec<u8>> {
        let bytes = self.shape(id)?.slot_bytes;
        let at = self.slot_offset(id, slot)?;
        self.pool
            .admit(u32::try_from(at / self.layout.chunk_bytes).unwrap_or(u32::MAX))?;
        let mut out = vec![0u8; usize::try_from(bytes).unwrap_or(0)];
        self.pool.read(at, &mut out)?;
        Ok(out)
    }

    /// Writes `bytes` (one slot's) into slot ref `slot` of shape `id` on
    /// the host. The caller has drained every frame that reads it.
    pub fn write_slot_bytes(&mut self, id: ShapeId, slot: u32, bytes: &[u8]) -> Result<()> {
        let want = self.shape(id)?.slot_bytes;
        if bytes.len() as u64 != want {
            return Err(Fault::Ceiling {
                what: "bytes of one slot",
                need: bytes.len() as u64,
                have: want,
            });
        }
        let at = self.slot_offset(id, slot)?;
        self.pool
            .admit(u32::try_from(at / self.layout.chunk_bytes).unwrap_or(u32::MAX))?;
        self.pool.write(at, bytes)
    }

    /// The state rows of the record whose physical pieces are `record`,
    /// one after another, each row's pieces in order.
    /// The planes [`Pools::read_record`] lays end to end: each state row's
    /// trace cache index, bytes and dtype, in that order.
    #[must_use]
    pub fn state_planes(&self) -> Vec<(u32, u64, Dtype)> {
        self.rows
            .iter()
            .filter_map(|row| match *row {
                Row::State { stride, dtype, .. } => {
                    Some((stride * u64::from(elem_size(dtype)), dtype))
                }
                _ => None,
            })
            .zip(&self.shape_rows[1])
            .map(|((bytes, dtype), &cache)| (cache, bytes, dtype))
            .collect()
    }

    pub fn read_record(&self, record: &[u32]) -> Result<Vec<u8>> {
        let fixed = *self.shape(FIXED)?;
        let mut out = Vec::new();
        for row in &self.rows {
            let Row::State {
                stride,
                dtype,
                offset,
                band,
                pieces,
                piece_atoms,
                ..
            } = *row
            else {
                continue;
            };
            let bytes = stride * u64::from(elem_size(dtype));
            let piece = if pieces <= 1 {
                bytes
            } else {
                bytes.div_ceil(u64::from(pieces))
            };
            let _ = piece_atoms;
            let mut left = bytes;
            for &slot in &self.bands[band] {
                let id = *record.get(slot as usize).ok_or(Fault::Ceiling {
                    what: "pieces of a record",
                    need: u64::from(slot) + 1,
                    have: record.len() as u64,
                })?;
                let take = piece.min(left);
                let mut span = vec![0u8; usize::try_from(take).unwrap_or(0)];
                self.pool
                    .read(self.physical_slot_at(&fixed, id)? + offset, &mut span)?;
                out.extend_from_slice(&span);
                left -= take;
            }
        }
        Ok(out)
    }

    /// The first byte of physical slot `slot` of `shape`, checked committed.
    fn physical_slot_at(&self, shape: &Slots, slot: u32) -> Result<u64> {
        self.pool.admit(slot / shape.per_chunk)?;
        Ok(slot_at(&self.layout, shape, slot))
    }

    #[must_use]
    pub fn has_state(&self) -> bool {
        self.rows.iter().any(|row| matches!(row, Row::State { .. }))
    }

    #[must_use]
    pub fn paging(&self) -> Paging {
        self.paging
    }

    /// The pool's whole range: what it takes with every segment committed.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.pool.bytes()
    }

    /// The tables run's bytes its tables were laid in.
    #[must_use]
    pub fn table_bytes(&self) -> u64 {
        self.table_run.0 - self.layout.chunk_bytes
    }

    #[must_use]
    pub fn committed_bytes(&self) -> u64 {
        self.pool.committed_bytes()
    }

    /// The device bytes behind the pool's committed segments.
    #[must_use]
    pub fn held_bytes(&self) -> u64 {
        self.pool.held_bytes()
    }

    #[must_use]
    pub fn high_water_bytes(&self) -> u64 {
        self.pool.high_water_bytes()
    }

    /// Where the activation span starts in the pool's buffer, and its bytes.
    #[must_use]
    pub fn span(&self) -> (u64, u64) {
        let offset = self.pool.span_offset();
        (offset, self.pool.bytes() - offset)
    }

    /// The buffers the range spans.
    #[must_use]
    pub fn parts(&self) -> usize {
        self.pool.parts()
    }

    /// The physical kv list slot a kernel's page id names (ids carry their
    /// buffer, [`Pool::slot_page`]).
    #[must_use]
    pub fn list_slot(&self, id: u32) -> u32 {
        let per = self.layout.list.map_or(1, |list| list.per_chunk);
        self.pool.page_slot(id, per)
    }

    /// Every buffer of the range past the first, which kernels reach
    /// through its own address rather than a binding.
    #[must_use]
    pub fn part_slabs(&self) -> Vec<crate::device::alloc::Slab> {
        (1..self.pool.parts())
            .map(|at| self.pool.part_view(at).slab().clone())
            .chain(self.parts_table.as_ref().map(|table| table.slab().clone()))
            .collect()
    }

    /// Each buffer's GPU address, the first first ([`Pool::addresses`]).
    #[must_use]
    pub fn addresses(&self) -> Vec<u64> {
        self.pool.addresses()
    }

    /// How a page id names its slot ([`super::pool::PageIds`]).
    #[must_use]
    pub fn page_ids(&self) -> super::pool::PageIds {
        self.pool.page_ids()
    }

    /// Each of the range's buffers, the first first.
    #[must_use]
    pub fn part_views(&self) -> Vec<Buffer> {
        (0..self.pool.parts())
            .map(|at| self.pool.part_view(at).clone())
            .collect()
    }

    /// The buffer the activation span lies in (the last), where in it the
    /// span starts, and its bytes.
    #[must_use]
    pub fn span_view(&self) -> (&Buffer, u64, u64) {
        let (offset, bytes) = self.span();
        let (view, at) = self.pool.view_at(offset);
        (view, at, bytes)
    }

    /// The device bytes the span's backed segments hold.
    #[must_use]
    pub fn span_held_bytes(&self) -> u64 {
        self.pool.top_held_bytes()
    }

    /// The bytes of the heaps kept spare for the span: made at the load
    /// (the whole top backed), so the device holds them beside its mapped
    /// heaps.
    #[must_use]
    pub fn span_spare_bytes(&self) -> u64 {
        self.pool.top_spare_bytes()
    }

    /// The span's bytes, backed or not, which the ledger holds reserved.
    #[must_use]
    pub fn span_reserved_bytes(&self) -> u64 {
        self.pool.top_bytes()
    }

    /// `len` bytes at `offset` of the pool's buffer as host runs
    /// ([`Pool::host_runs`]).
    pub fn host_runs(
        &self,
        offset: u64,
        len: u64,
    ) -> Result<Vec<(u64, u64, std::ptr::NonNull<u8>)>> {
        self.pool.host_runs(offset, len)
    }

    /// Test builds (`test-slot-fill`): each `(offset, len)` the runtime
    /// gave back, poisoned on the host ([`Pool::poison`]); a range in a
    /// segment released since is no memory any more and is passed over.
    /// The ranges poisoned. Test builds alone, and only for ranges the
    /// runtime gave back: slots no holder keeps, every fire and copy that
    /// touched them retired or landed (`SlotPool`'s give-back), which is
    /// [`Pool::poison`]'s contract.
    #[cfg(feature = "test-slot-fill")]
    pub fn poison_ranges(&self, ranges: &[(u64, u64)]) -> usize {
        let committed = u64::from(self.pool.committed_chunks()) * self.layout.chunk_bytes;
        ranges
            .iter()
            .filter(|&&(offset, len)| offset + len <= committed)
            // SAFETY: the ranges are given back, as above.
            .filter(|&&(offset, len)| unsafe { self.pool.poison(offset, len) }.is_ok())
            .count()
    }

    /// `into.len()` bytes at `offset` of the pool's buffer, read on the host.
    pub fn read_span(&self, offset: u64, into: &mut [u8]) -> Result<()> {
        self.pool.read(offset, into)
    }

    /// `from` written at `offset` of the pool's buffer, on the host; for a
    /// test that lays bytes it then reads back.
    #[cfg(test)]
    pub fn write_span(&mut self, offset: u64, from: &[u8]) -> Result<()> {
        self.pool.write(offset, from)
    }

    /// Backs the range's top `bytes` for a fire's carve ([`Pool::cover`]).
    pub fn cover(&mut self, bytes: u64) -> Result<()> {
        self.pool.cover(bytes)
    }

    /// The span's segments, from the one it starts in to the range's end.
    #[must_use]
    pub fn span_segments(&self) -> u32 {
        self.pool.span_segments()
    }

    /// The bytes from the range's end the rung's carve backs.
    #[must_use]
    pub fn covered(&self) -> u64 {
        self.pool.covered()
    }

    /// Whether the range's top `bytes` are backed for a fire's carve.
    #[must_use]
    pub fn covers(&self, bytes: u64) -> bool {
        self.pool.covers(bytes)
    }

    /// Gives back the carve past the range's top `bytes`.
    ///
    /// # Safety
    ///
    /// As [`Pool::narrow`].
    pub unsafe fn narrow(&mut self, bytes: u64) -> Result<()> {
        // SAFETY: the caller's contract.
        unsafe { self.pool.narrow(bytes) }
    }

    /// Where byte `offset` of the pool's buffer lies in the span's view.
    #[must_use]
    pub fn span_local(&self, offset: u64) -> u64 {
        let (_, at, _) = self.span_view();
        at + offset - self.span().0
    }

    /// Maps what a fire touches of the carve ([`Pool::touch`]): `ranges` in
    /// the span view's bytes. Answers whether a heap was mapped.
    pub fn touch(&mut self, ranges: &[(u64, u64)]) -> Result<bool> {
        self.pool.touch(ranges)
    }

    /// Whether `ranges` are mapped ([`Pool::touched`]).
    #[must_use]
    pub fn touched(&self, ranges: &[(u64, u64)]) -> bool {
        self.pool.touched(ranges)
    }

    /// Gives back what the fires mapped of the carve ([`Pool::untouch`]).
    ///
    /// # Safety
    ///
    /// As [`Pool::untouch`].
    pub unsafe fn untouch(&mut self) -> Result<()> {
        // SAFETY: the caller's contract.
        unsafe { self.pool.untouch() }
    }

    /// `len` bytes at `offset` of the pool's buffer as host runs, those a
    /// heap is mapped under alone ([`Pool::mapped_runs`]).
    pub fn mapped_runs(
        &self,
        offset: u64,
        len: u64,
    ) -> Result<Vec<(u64, u64, std::ptr::NonNull<u8>)>> {
        self.pool.mapped_runs(offset, len)
    }

    /// Backs the span's top `segments` for state ([`Pool::commit_span`]).
    pub fn commit_span(&mut self, segments: u32) -> Result<()> {
        self.pool.commit_span(segments)
    }

    /// Gives back the span's segments past the top `segments`.
    ///
    /// # Safety
    ///
    /// As [`Pool::release_span`].
    pub unsafe fn release_span(&mut self, segments: u32) -> Result<()> {
        // SAFETY: the caller's contract.
        unsafe { self.pool.release_span(segments) }
    }

    /// Zeroes `len` bytes at `offset` of the pool's buffer on the host,
    /// where no frame reads them.
    pub fn zero_span(&mut self, offset: u64, len: u64) -> Result<()> {
        self.pool.zero(offset, len)
    }

    /// The cache table one fire binds; `q8` reads every kv pool through the
    /// 8-bit attention kernels.
    pub fn table(&self, handles: &Handles, seats: &Seats, q8: bool) -> Result<CacheTable> {
        let view = self.pool.view();
        let cells = u32::try_from(self.paging.pages() * u64::from(self.paging.page_size))
            .unwrap_or(u32::MAX);
        let list_bytes = self.layout.list.map_or(0, |list| list.slot_bytes);
        let mut pools = Vec::with_capacity(self.rows.len());
        let mut compressed = Vec::new();
        let mut state_row = 0u64;
        let mut lane_slots = Vec::with_capacity(self.rows.len());
        let mut band_of = Vec::with_capacity(self.rows.len());
        let mut tables = Vec::with_capacity(self.rows.len());
        for row in &self.rows {
            pools.push(match *row {
                Row::Compressed {
                    row,
                    width,
                    paging,
                    kv,
                    score,
                } => {
                    // In the slots of the row it keys by: that row's page
                    // ids and page stride. Each plane is bound at its offset
                    // into a page (`plane_at`), so kernels read it from 0.
                    let plane = |offset: u64| -> Result<Tensor> {
                        Ok(Tensor::new(
                            handles.bind(view, offset, view.bytes() - offset)?,
                            cells,
                            u32::try_from(width).unwrap_or(u32::MAX),
                            Dtype::Bf16,
                        ))
                    };
                    let stride = match paging {
                        TablePaging::List => list_bytes,
                        TablePaging::Window(k) => self.window_stride(usize::from(k)),
                    };
                    compressed.push((
                        row,
                        PoolSlabs {
                            kv: plane(kv)?,
                            score: plane(score)?,
                            page_stride: [stride, stride],
                        },
                    ));
                    continue;
                }
                Row::Kv {
                    paging,
                    head_dim,
                    kv_heads,
                    dtype,
                    keys,
                    values,
                    values_width,
                    ..
                } => {
                    let table = self.table_of(paging);
                    let seat: &TableSeat =
                        seats.page_tables.get(table).ok_or_else(|| Fault::Unbound {
                            what: format!("page table {table}, which this fire staged none of"),
                        })?;
                    // Each plane bound at its offset into a page, so the
                    // paged kernels read it from 0 (`kernels/prim/kv_page.h`).
                    let plane = |offset: u64, width: u64| -> Result<Tensor> {
                        Ok(Tensor::new(
                            handles.bind(view, offset, view.bytes() - offset)?,
                            cells,
                            u32::try_from(width).unwrap_or(u32::MAX),
                            dtype,
                        ))
                    };
                    lane_slots.push(None);
                    band_of.push(None);
                    tables.push(Some(table));
                    let (stride, page_size) = match paging {
                        TablePaging::List => (list_bytes, self.paging.page_size),
                        TablePaging::Window(k) => (
                            self.window_stride(usize::from(k)),
                            self.window_paging(usize::from(k)).page_size,
                        ),
                    };
                    CachePool::Kv(KvPool {
                        keys: plane(keys, u64::from(kv_heads) * u64::from(head_dim))?,
                        values: plane(values, values_width)?,
                        page_indices: seat.page_indices,
                        page_indptr: seat.page_indptr,
                        page_size: narrow(u64::from(page_size)),
                        seq_stride: u64::from(kv_heads) * u64::from(head_dim),
                        head_stride: u64::from(head_dim),
                        q8,
                        page_stride: [stride, stride],
                    })
                }
                Row::State {
                    stride,
                    dtype,
                    band,
                    ..
                } => {
                    let fixed = self.shape(FIXED)?;
                    let slots = u32::try_from(
                        u64::from(fixed.per_chunk) * u64::from(self.layout.total_chunks),
                    )
                    .unwrap_or(u32::MAX);
                    let bank = Tensor::new(
                        handles.bind(view, 0, view.bytes())?,
                        slots,
                        u32::try_from(stride).unwrap_or(u32::MAX),
                        dtype,
                    );
                    let maps = self.maps.as_ref().ok_or_else(|| Fault::Unbound {
                        what: "the state rows' segment tables".to_string(),
                    })?;
                    let segments = Tensor::new(
                        handles.bind(
                            maps.view(),
                            maps.at(state_row * super::state_map_bytes(self.pool.parts())),
                            super::state_map_bytes(self.pool.parts()),
                        )?,
                        1,
                        (StateMap::HEAD + self.pool.parts()) as u32,
                        Dtype::U64,
                    );
                    state_row += 1;
                    band_of.push(Some(band));
                    tables.push(None);
                    lane_slots.push(Some(
                        seats
                            .lane_bands
                            .get(band)
                            .copied()
                            .unwrap_or(seats.slot_ids),
                    ));
                    CachePool::Recurrent(RecurrentPool {
                        state: bank,
                        slots: seats
                            .row_bands
                            .get(band)
                            .copied()
                            .unwrap_or(seats.slot_of_row),
                        conv_state: bank,
                        new_conv_state: bank,
                        segments,
                    })
                }
            });
        }
        Ok(CacheTable {
            pools,
            compressed,
            lane_slots,
            band_of,
            tables,
        })
    }

    /// Zeroes the record whose physical pieces are `record`: a fresh lane's
    /// state.
    /// A fresh record zeroed on the device in `frame` ([`Self::clear`]'s, in
    /// queue order): the fire that first reads it zeroes it first, and no
    /// frame in flight is drained for it.
    pub fn clear_into(&self, frame: &mut crate::device::ctx::Frame, record: &[u32]) -> Result<()> {
        if !self.has_state() {
            return Ok(());
        }
        let fixed = *self.shape(FIXED)?;
        for &piece in record {
            let at = self.physical_slot_at(&fixed, piece)?;
            self.pool.zero_in(frame, at, fixed.slot_bytes)?;
        }
        Ok(())
    }

    pub fn clear(&mut self, record: &[u32]) -> Result<()> {
        if !self.has_state() {
            return Ok(());
        }
        let fixed = *self.shape(FIXED)?;
        for &piece in record {
            let at = self.physical_slot_at(&fixed, piece)?;
            self.pool.zero(at, fixed.slot_bytes)?;
        }
        Ok(())
    }

    /// Every token run's place in a list slot: its offset and the bytes a
    /// token takes there (a kv row's planes, a compressor's state planes).
    fn kv_runs(&self) -> Vec<(u64, u64)> {
        let mut runs = Vec::new();
        for row in &self.rows {
            match *row {
                Row::Kv {
                    paging: TablePaging::List,
                    keys,
                    values,
                    keys_cell,
                    values_cell,
                    ..
                } => {
                    runs.push((keys, keys_cell));
                    if values != keys {
                        runs.push((values, values_cell));
                    }
                }
                Row::Compressed {
                    paging: TablePaging::List,
                    width,
                    kv,
                    score,
                    ..
                } => {
                    let cell = width * u64::from(elem_size(Dtype::Bf16));
                    runs.push((kv, cell));
                    runs.push((score, cell));
                }
                _ => {}
            }
        }
        runs
    }

    /// Copies token runs between kv pages (slot refs of the list shape).
    /// The GPU addresses kv list pages `refs` (slot refs) start at: what a
    /// beam group's page copies address.
    pub fn kv_page_addresses(&self, refs: &[u32]) -> Result<Vec<u64>> {
        let list = *self.shape(LIST)?;
        refs.iter()
            .map(|&page| {
                let physical = self.physical(LIST, page)?;
                Ok(self.pool.address(self.physical_slot_at(&list, physical)?))
            })
            .collect()
    }

    /// The planes a kv list page holds, as [`Self::copy_kv`] copies them:
    /// where each lies in the page and the bytes a token holds in it.
    #[must_use]
    pub fn kv_page_planes(&self) -> Vec<crate::kernels_metal::runtime::beam::PagePlane> {
        self.kv_runs()
            .into_iter()
            .map(|(offset, cell)| crate::kernels_metal::runtime::beam::PagePlane { offset, cell })
            .collect()
    }

    pub fn copy_kv(&mut self, frame: &mut Frame, moves: &[KvRun]) -> Result<()> {
        let page_size = u64::from(self.paging.page_size);
        let mut placed = Vec::with_capacity(moves.len());
        for span in moves {
            for (_, token) in [
                (span.src_page, span.src_token),
                (span.dst_page, span.dst_token),
            ] {
                let end = u64::from(token) + u64::from(span.tokens);
                if end > page_size {
                    return Err(Fault::Ceiling {
                        what: "token slots in one kv page",
                        need: end,
                        have: page_size,
                    });
                }
            }
            let src = self.physical(LIST, span.src_page)?;
            let dst = self.physical(LIST, span.dst_page)?;
            placed.push((src, dst, *span));
        }
        let list = *self.shape(LIST)?;
        let runs = self.kv_runs();
        for (src, dst, span) in placed {
            if span.tokens == 0 {
                continue;
            }
            let src_at = self.physical_slot_at(&list, src)?;
            let dst_at = self.physical_slot_at(&list, dst)?;
            for &(offset, cell) in &runs {
                let bytes = u64::from(span.tokens) * cell;
                let from = src_at + offset + u64::from(span.src_token) * cell;
                let to = dst_at + offset + u64::from(span.dst_token) * cell;
                if from != to {
                    self.pool.copy(frame, from, to, bytes)?;
                }
            }
        }
        Ok(())
    }

    /// A kv page's bytes, as the slot file holds one: a list slot.
    pub fn page_bytes(&self) -> Result<u64> {
        Ok(self.layout.list.map_or(0, |list| list.slot_bytes))
    }

    /// Copies whole slots of shape `id` (slot refs) `(src, dst)` on the
    /// device: a fire's stated tail copies.
    pub fn copy_shape(&self, frame: &mut Frame, id: ShapeId, moves: &[(u32, u32)]) -> Result<()> {
        self.copy_whole(frame, id, moves)
    }

    /// Copies whole slots of `id` (slot refs) `(src, dst)` on the device.
    fn copy_whole(&self, frame: &mut Frame, id: ShapeId, moves: &[(u32, u32)]) -> Result<()> {
        let shape = *self.shape(id)?;
        // A slot of no bytes (a kv list beside the rings) moves nothing.
        if shape.slot_bytes == 0 {
            return Ok(());
        }
        for &(src, dst) in moves {
            let from = self.slot_offset(id, src)?;
            let to = self.slot_offset(id, dst)?;
            self.pool
                .admit(u32::try_from(from / self.layout.chunk_bytes).unwrap_or(u32::MAX))?;
            self.pool
                .admit(u32::try_from(to / self.layout.chunk_bytes).unwrap_or(u32::MAX))?;
            if from != to {
                self.pool.copy(frame, from, to, shape.slot_bytes)?;
            }
        }
        Ok(())
    }

    /// Slots of one shape copied as [`engine::Tiers::copy`] states
    /// them: on the device (whole slots, and token runs of the list), or
    /// between the device and the slot files.
    pub fn copy_slots(&mut self, frame: &mut Frame, copy: &SlotCopy) -> Result<()> {
        let device = MemoryDomain::Device {
            ordinal: 0,
            reach: DeviceReach::HostShared,
        };
        match (copy.src, copy.dst) {
            (src, dst) if src == device && dst == device => {
                self.copy_whole(frame, copy.shape, &copy.slots)?;
                if !copy.runs.is_empty() {
                    if copy.shape != LIST {
                        return Err(Fault::Unbound {
                            what: format!(
                                "token runs of slot shape {}, which holds no tokens",
                                copy.shape
                            ),
                        });
                    }
                    let runs: Vec<KvRun> = copy
                        .runs
                        .iter()
                        .map(|run| KvRun {
                            src_page: run.src,
                            src_token: run.src_token,
                            dst_page: run.dst,
                            dst_token: run.dst_token,
                            tokens: run.tokens,
                        })
                        .collect();
                    self.copy_kv(frame, &runs)?;
                }
                Ok(())
            }
            (src, dst) if !copy.runs.is_empty() => Err(Fault::Unbound {
                what: format!(
                    "token runs from {src:?} to {dst:?}: between tiers a slot moves whole"
                ),
            }),
            (src, MemoryDomain::LocalDisk) if src == device => {
                let (ids, slots): (Vec<u32>, Vec<u32>) = copy.slots.iter().copied().unzip();
                self.spill(copy.shape, true, &ids, &slots)
            }
            (MemoryDomain::LocalDisk, dst) if dst == device => {
                let (slots, ids): (Vec<u32>, Vec<u32>) = copy.slots.iter().copied().unzip();
                self.spill(copy.shape, false, &ids, &slots)
            }
            (src, dst) => Err(Fault::Unbound {
                what: format!(
                    "a slot copy from {src:?} to {dst:?}: this pool moves within itself and \
                     to its slot files (unified memory has no host tier)"
                ),
            }),
        }
    }

    /// The bytes one disk chunk takes: a pool chunk, on the slot file's
    /// direct I/O boundary.
    #[must_use]
    pub fn disk_chunk_bytes(&self) -> u64 {
        self.layout
            .chunk_bytes
            .next_multiple_of(engine::disk::ALIGN as u64)
    }

    /// The disk tier's chunks.
    #[must_use]
    pub fn disk_chunks(&self) -> u32 {
        Spill::slots(self.disk.as_ref())
    }

    /// The byte of the slot file disk ref `slot` of shape `id` starts at:
    /// slot `index` of disk chunk `chunk`, as on the device.
    fn disk_place(&self, id: ShapeId, slot: u32) -> Result<u64> {
        let shape = *self.shape(id)?;
        let per_chunk = shape.per_chunk.max(1);
        let (chunk, index) = (slot / per_chunk, slot % per_chunk);
        let have = self.disk_chunks();
        if chunk >= have {
            return Err(Fault::Ceiling {
                what: "chunks of the disk tier",
                need: u64::from(chunk) + 1,
                have: u64::from(have),
            });
        }
        Ok(u64::from(chunk) * self.disk_chunk_bytes() + u64::from(index) * shape.slot_bytes)
    }

    /// Copies whole slots of `id` (slot refs `ids`) and disk refs `slots`
    /// the way `to_disk` says. The caller has drained every frame.
    fn spill(&mut self, id: ShapeId, to_disk: bool, ids: &[u32], slots: &[u32]) -> Result<()> {
        let bytes = self.shape(id)?.slot_bytes;
        let places = slots
            .iter()
            .map(|&slot| self.disk_place(id, slot))
            .collect::<Result<Vec<_>>>()?;
        let offsets = ids
            .iter()
            .map(|&slot| self.slot_offset(id, slot))
            .collect::<Result<Vec<_>>>()?;
        for &at in &offsets {
            self.pool
                .admit(u32::try_from(at / self.layout.chunk_bytes).unwrap_or(u32::MAX))?;
        }
        let Some(spill) = self.disk.as_mut() else {
            return Ok(());
        };
        let pool = &mut self.pool;
        for (&at, &disk_at) in offsets.iter().zip(&places) {
            spill.copy(disk_at, bytes, to_disk, |slot, out| {
                if out {
                    pool.read(at, slot)
                } else {
                    pool.write(at, slot)
                }
            })?;
        }
        Ok(())
    }

    /// Opens the slot file under `dir` within `budget` bytes: disk chunks of
    /// [`Self::disk_chunk_bytes`], any shape's slots in any chunk, laid out
    /// as on the device. The disk chunks it holds.
    pub fn seat_disk(&mut self, dir: &std::path::Path, budget: u64) -> Result<u32> {
        let chunk = self.disk_chunk_bytes();
        let widest = self
            .layout
            .shapes()
            .map(|shape| shape.slot_bytes)
            .max()
            .unwrap_or(0);
        if chunk > 0 && widest > 0 {
            self.disk = Spill::open(dir, "r0.state", chunk, super::cover_room(widest), budget)?;
        }
        Ok(self.disk_chunks())
    }

    /// Checks the chunk kv list page id `id` names backed.
    pub fn admit_list_page(&self, id: u32) -> Result<()> {
        let list = *self.shape(LIST)?;
        self.pool
            .admit(self.pool.page_slot(id, list.per_chunk) / list.per_chunk.max(1))
    }

    /// Checks the chunk rs-list page id `id` ([`Pools::rs_pages`]) names
    /// backed.
    pub fn admit_rs_page(&self, id: u32) -> Result<()> {
        let rs = *self.shape(RS)?;
        self.pool
            .admit(self.pool.page_slot(id, rs.per_chunk) / rs.per_chunk.max(1))
    }

    /// Checks the chunk physical fixed slot `slot` lies in backed, where
    /// the pool holds state.
    pub fn admit_state_slot(&self, slot: u32) -> Result<()> {
        match self.layout.fixed {
            Some(fixed) if self.has_state() => self.pool.admit(slot / fixed.per_chunk.max(1)),
            _ => Ok(()),
        }
    }

    /// Backs the pool's first `segments` segments.
    pub fn commit_segments(&mut self, segments: u32) -> Result<()> {
        self.pool.commit_segments(segments)
    }

    /// Backs the segments the seat runs lie in, and those a fire's `kv`
    /// list slots and `state` fixed slots reach past them: what a caller
    /// firing directly asks, with no runtime committing ahead of it.
    pub fn commit_seats(&mut self, kv: u32, state: u32) -> Result<()> {
        let reach = |slots: u32, shape: Option<crate::store::layout::Slots>| {
            shape.map_or(0, |shape| slots.div_ceil(shape.per_chunk.max(1)))
        };
        let chunks = self
            .layout
            .free_chunk()
            .max(reach(kv, self.layout.list))
            .max(reach(state, self.layout.fixed));
        let segments = chunks.div_ceil(self.layout.segment_chunks.max(1));
        // The bottom grows to the segment the span starts in; state past it
        // lies in that segment, which the span's commit lends to state.
        let bottom = self.pool.segments() - self.pool.span_segments();
        self.pool.commit_segments(segments.min(bottom))?;
        if segments > bottom {
            self.pool.commit_span(self.pool.span_segments())?;
        }
        Ok(())
    }

    /// The bottom run of segments backed for state.
    #[must_use]
    pub fn committed_segments(&self) -> u32 {
        self.pool.committed_segments()
    }

    /// Gives back every segment at and past `segments`.
    ///
    /// # Safety
    ///
    /// No frame reads them: the caller drained every frame, and the
    /// runtime evacuated what they held.
    pub unsafe fn release_segments(&mut self, segments: u32) -> Result<()> {
        // SAFETY: the caller's contract above.
        unsafe { self.pool.release_segments(segments) }
    }

    /// The chunk table as it stands (`Engine::chunk_table`).
    #[must_use]
    pub fn chunk_table(&self) -> &engine::chunk::ChunkTable {
        self.pool.table()
    }

    /// Moves each evacuated chunk onto its new physical chunk in `frame`
    /// and takes the moves into the chunk table; the weight cache's address
    /// tables follow (no frame is in flight: the caller drained them).
    /// A refusal from the pool's own evacuate moved nothing (its table is
    /// swapped only once every copy is encoded): the runtime takes the
    /// evacuation back. Past it the table has moved, so the evacuation is
    /// done whatever follows: a weight cache that fails to restage is a
    /// fault of its own ([`Self::weights_ready`]), never a refusal, which
    /// would have the runtime roll back a move this engine made.
    pub fn evacuate(&mut self, frame: &mut Frame, evacuation: &Evacuation) -> Result<()> {
        self.pool.evacuate(frame, evacuation)?;
        if let Err(fault) = self.restage_weights() {
            tracing::error!(
                %fault,
                "metal: an evacuation moved the pool's chunks and the weight caches' tables could \
                 not follow; every later fire is refused"
            );
            self.weights_stale = Some(fault.to_string());
        }
        Ok(())
    }

    /// Puts the chunk table back to `before`, an evacuation refused
    /// ([`Self::evacuate`]).
    pub fn evacuated_nothing(&mut self, before: engine::chunk::ChunkTable) {
        self.pool.evacuated_nothing(before);
        self.weights_stale = self.restage_weights().err().map(|fault| fault.to_string());
    }

    /// Refused once an evacuation left the weight caches' tables naming
    /// chunks it moved ([`Self::evacuate`]): read before every fire.
    pub fn weights_ready(&self) -> Result<()> {
        match &self.weights_stale {
            None => Ok(()),
            Some(why) => Err(Fault::Residency(format!(
                "an evacuation moved the pool's chunks and restaging the weight caches' tables \
                 after it failed ({why}): their tables name moved chunks, so no fire reads them"
            ))),
        }
    }

    /// Takes the weight cache's row-streamed tables (`super::rows`).
    /// Seats the weight caches, each one's tables laid in the tables run
    /// and its handles pointed there.
    pub fn seat_weights(
        &mut self,
        device: &Context,
        handles: &Handles,
        mut caches: Vec<super::streamed::Cache>,
        ring: &[bool],
    ) -> Result<()> {
        for (at, cache) in caches.iter_mut().enumerate() {
            cache.lay(handles, |bytes| self.run_table(device, bytes))?;
            if ring.get(at).copied().unwrap_or(false) {
                // The ring's slots and its zero slot, in the tables run.
                let from = self.table_run.0;
                let bytes = super::streamed::Cache::ring_bytes_for(&cache.shape);
                let region = self.run_table(device, bytes)?;
                cache.ring_lay(&region, from)?;
            }
        }
        self.weight_caches = caches;
        Ok(())
    }

    /// Checks the blocks of the serving file each slot fill from here on is
    /// the first to read.
    pub fn check_fills(&mut self, first_reads: Option<FirstReads>) {
        self.first_reads = first_reads.map(std::sync::Mutex::new);
    }

    /// Lets go of the file's pages the fills' checks read: a fill reads the
    /// file itself, not through a mapping.
    fn let_go_of_checked(&self) {
        if let Some(first) = &self.first_reads {
            first.lock().expect("lock poisoned").let_go();
        }
    }

    /// The last commit the engine numbered.
    #[must_use]
    pub fn commit_seq(&self) -> u64 {
        self.commit_seq.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Numbers the next commit: each fire (or part of one) a ring-filled
    /// cache seats for takes the next.
    pub fn next_commit_seq(&self) -> u64 {
        self.commit_seq
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel)
            + 1
    }

    /// Whether any weight shape is ring-filled.
    #[must_use]
    pub fn rings(&self) -> bool {
        self.weight_caches
            .iter()
            .any(super::streamed::Cache::ringed)
    }

    fn cache_of(&self, param: usize) -> Option<&super::streamed::Cache> {
        self.weight_caches
            .iter()
            .find(|cache| cache.shape.planes.iter().any(|plane| plane.param == param))
    }

    /// The routed bank `param` (any of its planes) is, where a cache streams
    /// it.
    #[must_use]
    pub fn routed_bank(&self, param: usize) -> Option<RoutedBank> {
        let cache = self.cache_of(param)?;
        if cache.shape.kind != engine::chunk::WeightKind::Expert {
            return None;
        }
        let plane = cache
            .shape
            .planes
            .iter()
            .find(|plane| plane.param == param)?;
        let pieces = plane.pieces.max(1);
        Some(RoutedBank {
            experts: plane.entries / pieces,
            first_atom: plane.atom,
            pieces,
            ring: cache.ringed(),
        })
    }

    /// Seats atoms in every ring-filled cache's empty slots, from the
    /// serving file: a slot the budget gave a ring holds nothing until a
    /// commit names an atom, and every first read of an atom would wait on
    /// the file. An expert ring evicts no atom for this; a table's ring
    /// takes its free slots in turn, so it evicts none only where the empty
    /// slots come first, as in a ring that is all empty. A commit that names
    /// an atom seated here reads it, and the rings' eviction weighs it as
    /// one read once. Answers the atoms seated.
    pub fn ring_warm(&self) -> Result<usize> {
        // Atoms a seat: enough for the fill's reads to run side by side,
        // and at least a fill's read window of bytes, so a table's small
        // row blocks are not seated a few hundred at a time.
        const BATCH: usize = 256;
        const WINDOW: u64 = 64 << 20;
        let mut seated = 0;
        for cache in &self.weight_caches {
            let Some(param) = cache.shape.planes.first().map(|plane| plane.param) else {
                continue;
            };
            let per = usize::try_from(WINDOW / cache.shape.slot_bytes.max(1))
                .unwrap_or(usize::MAX)
                .max(BATCH);
            for atoms in cache.ring_vacant().chunks(per) {
                let landed = self.commit_seq();
                let seq = self.next_commit_seq();
                self.ring_seat(param, atoms, seq, landed)?;
                seated += atoms.len();
            }
        }
        if seated > 0 {
            self.let_go_of_checked();
        }
        Ok(seated)
    }

    /// The table `param` (any of its planes) is, where a cache streams it by
    /// its rows.
    #[must_use]
    pub fn row_bank(&self, param: usize) -> Option<RowBank> {
        let cache = self.cache_of(param)?;
        if cache.shape.kind != engine::chunk::WeightKind::Rows {
            return None;
        }
        let plane = cache
            .shape
            .planes
            .iter()
            .find(|plane| plane.param == param)?;
        let block_rows = plane.piece_rows.max(1);
        Some(RowBank {
            cache: cache.shape.id,
            first_atom: plane.atom,
            rows: u64::from(plane.entries) * u64::from(block_rows),
            block_rows,
            ring: cache.ringed(),
        })
    }

    /// Seats `atoms` of the shape `param` is streamed in for commit `seq`
    /// (commits through `landed` have landed), filled from the serving file
    /// on the host, their address entries rewritten: before the commit is
    /// encoded. A shape the runtime names takes nothing here. Answers the
    /// bytes read from the file.
    pub fn ring_seat(&self, param: usize, atoms: &[u32], seq: u64, landed: u64) -> Result<u64> {
        let Some(cache) = self.cache_of(param) else {
            return Err(Fault::Unbound {
                what: format!("param {param}, which no weight cache streams, seated by a commit"),
            });
        };
        let (per_chunk, slot_bytes) = (cache.shape.per_chunk, cache.shape.slot_bytes);
        let lent_at = |slot: u32| {
            let at = self.weight_slot(per_chunk, slot_bytes, slot)?;
            Ok((at, self.pool.address(at)))
        };
        let mut read = 0;
        let fill = |fills: &[super::streamed::FileFills]| {
            read = fills
                .iter()
                .flat_map(|f| &f.runs)
                .map(|run| run.bytes())
                .sum();
            // A ring slot lies in the tables run, laid back to back, so
            // one may cross a chunk's end: its bytes are written through
            // the run's host spans, piece by piece, as the run's tables
            // are (`Pools::run_table`).
            for (to, bytes) in self.fill_hosted(fills)? {
                let runs = self.pool.host_runs(to, bytes.len() as u64).map_err(|e| {
                    Fault::Residency(format!(
                        "{}: a ring slot's fill at pool byte {to} has no host span: {e}",
                        cache.shape.name
                    ))
                })?;
                for (done, len, host) in runs {
                    let (done, len) = (done as usize, len as usize);
                    // SAFETY: `len` bytes the pool maps on the host at
                    // `host`, inside the ring slot, which no frame in
                    // flight reads (the ring's fence).
                    #[allow(unsafe_code)]
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            bytes[done..done + len].as_ptr(),
                            host.as_ptr(),
                            len,
                        );
                    }
                }
            }
            Ok(())
        };
        cache
            .ring_seat(param, atoms, seq, landed, &lent_at, fill)?
            .map_err(|short| Fault::RingShort {
                shape: cache.shape.name.clone(),
                short,
            })?;
        Ok(read)
    }

    /// The address an atom of `param` no ring slot holds reads through its
    /// table, where a ring fills the shape it is streamed in.
    #[must_use]
    pub fn ring_vacant_at(&self, param: usize) -> Option<u64> {
        self.cache_of(param)?.vacant_at(param)
    }

    /// The first of `atoms` the ring-filled shape `param` is streamed in
    /// holds in no slot.
    #[must_use]
    pub fn first_unseated(&self, param: usize, atoms: &[u32]) -> Option<u32> {
        self.cache_of(param)?.first_unseated(atoms)
    }

    #[must_use]
    pub fn weight_caches(&self) -> &[super::streamed::Cache] {
        &self.weight_caches
    }

    /// The ring floors and the chunks the last accepted plan assigns to
    /// weights. Slot refs are logical: no device memory is inspected.
    pub(crate) fn private_weight_bytes(&self) -> u64 {
        let mut chunks = std::collections::BTreeSet::new();
        let mut ring_bytes = 0;
        for cache in &self.weight_caches {
            let shape = &cache.shape;
            if cache.ringed() {
                ring_bytes += super::streamed::Cache::ring_bytes_for(shape);
            }
            if let Some(residency) = &self.last_residency {
                let staging = residency
                    .staging
                    .iter()
                    .filter(|(id, _)| *id == shape.id)
                    .flat_map(|(_, slots)| slots.iter().copied());
                let resident = residency
                    .resident
                    .iter()
                    .filter(|r| r.atom.shape == shape.id)
                    .map(|r| r.slot);
                let per_chunk = shape.per_chunk.max(1);
                // Neighbouring slots mostly share a chunk: only a change is filed.
                let mut last = None;
                chunks.extend(
                    staging
                        .chain(resident)
                        .map(|slot| slot / per_chunk)
                        .filter(|&chunk| last.replace(chunk) != Some(chunk)),
                );
            }
        }
        ring_bytes + chunks.len() as u64 * self.chunk_bytes()
    }

    /// The byte offset in the pool of weight slot ref `slot` of a shape of
    /// `per_chunk` slots of `slot_bytes`: refused on the null chunk, past
    /// the pool, or on a chunk with no memory behind it.
    fn weight_slot(&self, per_chunk: u32, slot_bytes: u64, slot: u32) -> Result<u64> {
        let (chunk, index) = (slot / per_chunk.max(1), slot % per_chunk.max(1));
        if chunk <= self.layout.tables || chunk >= self.layout.total_chunks {
            return Err(Fault::Ceiling {
                what: "chunks a weight slot ref may name (past the null chunk and the tables run)",
                need: u64::from(chunk) + 1,
                have: u64::from(self.layout.total_chunks),
            });
        }
        let physical = self.pool.physical(chunk)?;
        self.pool.admit(physical)?;
        Ok(u64::from(physical) * self.layout.chunk_bytes + u64::from(index) * slot_bytes)
    }

    /// See `WeightCache::set_residency`: blocks newly named a slot are copied
    /// into it in `frame`. The caller has drained every frame, commits
    /// `frame`, then calls [`Pools::restage_weights`].
    pub fn weight_residency(
        &mut self,
        frame: &mut Frame,
        residency: &engine::chunk::WeightResidency,
    ) -> Result<()> {
        if self.weights_held && !residency.held {
            return Err(Fault::Unbound {
                what: "a weight residency that is not held after one that was: a held set is \
                       the load's for life"
                    .to_string(),
            });
        }
        if let Some(stray) = residency.resident.iter().find(|resident| {
            !self
                .weight_caches
                .iter()
                .any(|cache| cache.shape.id == resident.atom.shape)
        }) {
            return Err(Fault::Unbound {
                what: format!(
                    "weight shape {}, which this load does not state",
                    stray.atom.shape
                ),
            });
        }
        // An atom the load seated that the runtime names another slot for
        // is filled there again: said, since a runtime that adopted the
        // load's seating moves none.
        if self
            .weight_caches
            .iter()
            .any(super::streamed::Cache::preseated)
        {
            let moved = residency
                .resident
                .iter()
                .filter(|resident| {
                    self.weight_caches
                        .iter()
                        .find(|cache| cache.shape.id == resident.atom.shape)
                        .and_then(|cache| cache.slots().get(resident.atom.atom as usize))
                        .is_some_and(|held| *held != Some(resident.slot))
                })
                .count();
            if moved > 0 {
                tracing::warn!(
                    moved,
                    named = residency.resident.len(),
                    "the first weight residency names atoms a slot other than the one the load \
                     seated them in (`WeightShape::seated`); each is filled again"
                );
            }
            for cache in &mut self.weight_caches {
                cache.set_preseated(false);
            }
        }
        self.weights_held = residency.held;
        let mut caches = std::mem::take(&mut self.weight_caches);
        let mut fills = Vec::new();
        let mut host_fills = Vec::new();
        let taken = (|| -> Result<()> {
            for cache in &mut caches {
                let shape = cache.shape.clone();
                if cache.ringed() {
                    // A cache the engine fills itself: the runtime names
                    // none of its atoms, and lends it slots of pool chunks
                    // as its staging, the ring's past its floor.
                    if residency
                        .resident
                        .iter()
                        .any(|resident| resident.atom.shape == shape.id)
                    {
                        return Err(Fault::Unbound {
                            what: format!(
                                "a residency naming atoms of {}, which the engine fills \
                                 itself: the runtime only lends it slots",
                                shape.name
                            ),
                        });
                    }
                    let lent: Vec<u32> = residency
                        .staging
                        .iter()
                        .filter(|(id, _)| *id == shape.id)
                        .flat_map(|(_, slots)| slots.iter().copied())
                        .collect();
                    for &slot in &lent {
                        self.weight_slot(shape.per_chunk, shape.slot_bytes, slot)?;
                    }
                    cache.ring_lend(&lent);
                    if let Some((floor, lent)) = cache.ring_size() {
                        tracing::info!(
                            "{}: a ring of {} slots of {} bytes, its floor's {floor} and {lent} \
                             lent of the pool's chunks: a miss takes a free slot, filled from \
                             the serving file",
                            shape.name,
                            floor + lent,
                            shape.slot_bytes,
                        );
                    }
                    continue;
                }
                let mut named: Vec<Option<u32>> = vec![None; shape.count as usize];
                for resident in residency
                    .resident
                    .iter()
                    .filter(|resident| resident.atom.shape == shape.id)
                {
                    let Some(seat) = named.get_mut(resident.atom.atom as usize) else {
                        return Err(Fault::Ceiling {
                            what: "atoms of a weight shape",
                            need: u64::from(resident.atom.atom) + 1,
                            have: u64::from(shape.count),
                        });
                    };
                    *seat = Some(resident.slot);
                }
                let offset = |slot: u32| self.weight_slot(shape.per_chunk, shape.slot_bytes, slot);
                let into = |at: u64| self.pool.view_at(at);
                fills.extend(cache.take(frame, named, &into, &offset, &mut host_fills)?);
            }
            Ok(())
        })();
        self.weight_caches = caches;
        taken?;
        self.last_residency = Some(residency.clone());
        // Slots filled from the serving file, or from a weight's own memory,
        // on the host: no frame reads them (the caller drained every frame).
        self.fill_from_host(&host_fills)?;
        self.fill_from_files(&fills)
    }

    /// Writes each of `fills` (a weight's own host-visible bytes) into its
    /// pool slot on the host: through its chunk's host address where the
    /// chunk has one, else through the pool. No frame in flight reads the
    /// pool.
    fn fill_from_host(&mut self, fills: &[super::streamed::HostFill]) -> Result<()> {
        let chunk_bytes = self.layout.chunk_bytes.max(1);
        // Each chunk's host address once looked up: none where the chunk
        // spans two of the sparse pool's heaps.
        let mut bases: std::collections::HashMap<u64, Option<std::ptr::NonNull<u8>>> =
            std::collections::HashMap::new();
        for fill in fills {
            let source = host_bytes(&fill.source, fill.from, fill.len)?;
            let (mut at, mut done) = (fill.to, 0usize);
            while done < source.len() {
                let physical = at / chunk_bytes;
                let within = at % chunk_bytes;
                let take = (source.len() - done)
                    .min(usize::try_from(chunk_bytes - within).unwrap_or(usize::MAX));
                let base = *bases.entry(physical).or_insert_with(|| {
                    u32::try_from(physical)
                        .ok()
                        .and_then(|physical| self.pool.chunk_host(physical).ok())
                });
                match base {
                    // SAFETY: `take` bytes inside a committed chunk the
                    // address names (`chunk_host` admitted it), which no
                    // frame in flight reads; the source is the weight's
                    // own memory, apart from the pool.
                    #[allow(unsafe_code)]
                    Some(base) => unsafe {
                        std::ptr::copy_nonoverlapping(
                            source[done..].as_ptr(),
                            base.as_ptr()
                                .add(usize::try_from(within).unwrap_or(usize::MAX)),
                            take,
                        );
                    },
                    None => self.pool.write(at, &source[done..done + take])?,
                }
                done += take;
                at += take as u64;
            }
        }
        Ok(())
    }

    /// Whether `residency` changes, of the last one taken, only the slots
    /// lent to ring-filled caches: [`Pools::ring_relend`] takes it then,
    /// at the cost of the slots it changes.
    #[must_use]
    pub fn lends_only(&self, residency: &engine::chunk::WeightResidency) -> bool {
        let Some(last) = &self.last_residency else {
            return false;
        };
        let ringed = |id: &engine::chunk::ShapeId| {
            self.weight_caches
                .iter()
                .any(|cache| cache.ringed() && cache.shape.id == *id)
        };
        let named = |r: &engine::chunk::WeightResidency| {
            r.staging
                .iter()
                .filter(|(id, _)| !ringed(id))
                .cloned()
                .collect::<Vec<_>>()
        };
        last.held == residency.held
            && last.resident == residency.resident
            && named(last) == named(residency)
    }

    /// The slots each ring-filled cache is lent in `residency`, by cache.
    fn ring_loans(&self, residency: &engine::chunk::WeightResidency) -> Vec<Vec<u32>> {
        self.weight_caches
            .iter()
            .map(|cache| {
                residency
                    .staging
                    .iter()
                    .filter(|(id, _)| *id == cache.shape.id)
                    .flat_map(|(_, slots)| slots.iter().copied())
                    .collect()
            })
            .collect()
    }

    /// Whether a slot `residency` takes back from a ring-filled cache
    /// holds an atom a commit in flight may read: the caller drains first.
    #[must_use]
    pub fn ring_returns_held(&self, residency: &engine::chunk::WeightResidency) -> bool {
        self.weight_caches
            .iter()
            .zip(self.ring_loans(residency))
            .any(|(cache, lent)| cache.ringed() && cache.ring_returns_held(&lent))
    }

    /// Takes a residency that changes only the rings' loan
    /// ([`Pools::lends_only`]): each ring keeps the slots still lent and
    /// their atoms, gives back the others (their atoms' table entries
    /// rewritten to the zero slot) and takes the new ones empty. No table
    /// is rewritten whole and nothing is filled: the next commit that
    /// names an unseated atom fills it. No commit that read a slot given
    /// back is in flight ([`Pools::ring_returns_held`]).
    pub fn ring_relend(&mut self, residency: &engine::chunk::WeightResidency) -> Result<()> {
        let loans = self.ring_loans(residency);
        for (cache, lent) in self.weight_caches.iter().zip(&loans) {
            if !cache.ringed() {
                continue;
            }
            for slot in cache.ring_newly_lent(lent) {
                self.weight_slot(cache.shape.per_chunk, cache.shape.slot_bytes, slot)?;
            }
        }
        for (cache, lent) in self.weight_caches.iter_mut().zip(&loans) {
            if !cache.ringed() {
                continue;
            }
            let unseated = cache.ring_relend(lent)?;
            if let Some((floor, lent)) = cache.ring_size() {
                tracing::info!(
                    "{}: a ring of {} slots, its floor's {floor} and {lent} lent; {} atoms \
                     unseated with the slots given back",
                    cache.shape.name,
                    floor + lent,
                    unseated.len(),
                );
            }
        }
        self.last_residency = Some(residency.clone());
        Ok(())
    }

    /// Writes `fills` into the pool on the host. The file is read a window
    /// of up to 64 MiB at a time (a run's entries follow one another in the
    /// file, and so do a plane's runs); each entry is written through its
    /// chunk's host address where the chunk has one, else afterwards
    /// through the pool. The planes are spread over threads: their entries
    /// are small (a row block of one table) and land in disjoint bytes.
    /// No frame in flight reads the pool.
    fn fill_from_files(&mut self, fills: &[super::streamed::FileFills]) -> Result<()> {
        for (to, piece) in self.fill_hosted(fills)? {
            self.pool.write(to, &piece)?;
        }
        if !fills.is_empty() {
            self.let_go_of_checked();
        }
        Ok(())
    }

    /// As [`Pools::fill_from_files`], through each chunk's host address
    /// alone: answers the entries no chunk host address takes. Beside the
    /// read, checks the file's blocks no fill read before; a damaged one is
    /// refused by its weight's name, and no slot filled here is published.
    fn fill_hosted(&self, fills: &[super::streamed::FileFills]) -> Result<Vec<Unhosted>> {
        let Some(first) = &self.first_reads else {
            return self.read_hosted(fills);
        };
        let pieces = fills.iter().flat_map(|group| {
            group.runs.iter().map(|run| Piece {
                at: run.from,
                bytes: run.bytes(),
                cut: group.gap > 0,
            })
        });
        first.lock().expect("lock poisoned").beside(
            pieces,
            || self.read_hosted(fills),
            Fault::Residency,
        )
    }

    /// [`Pools::fill_hosted`]'s reads.
    fn read_hosted(&self, fills: &[super::streamed::FileFills]) -> Result<Vec<Unhosted>> {
        const RUN: u64 = 64 << 20;
        // A piece at least this long is read alone, straight to its place.
        const DIRECT: u64 = 256 << 10;
        if fills.is_empty() {
            return Ok(Vec::new());
        }
        let chunk_bytes = self.layout.chunk_bytes;
        let chunk_len = usize::try_from(chunk_bytes).unwrap_or(0);
        // Every touched chunk's host address (as an integer, to cross
        // threads), or none where the chunk spans two of the sparse pool's
        // heaps.
        let mut bases: Vec<Option<Option<usize>>> = vec![None; self.layout.total_chunks as usize];
        // Each entry's first and last byte's chunks: an entry may cross a
        // chunk's end (ring slots lie back to back).
        for group in fills {
            for run in &group.runs {
                for entry in 0..run.count {
                    let to = run.to + entry * run.stride;
                    for at in [to, to + run.len.max(1) - 1] {
                        let physical = usize::try_from(at / chunk_bytes).unwrap_or(usize::MAX);
                        if let Some(seen) = bases.get_mut(physical)
                            && seen.is_none()
                        {
                            *seen = Some(
                                self.pool
                                    .chunk_host(u32::try_from(physical).unwrap_or(u32::MAX))
                                    .ok()
                                    .map(|base| base.as_ptr() as usize),
                            );
                        }
                    }
                }
            }
        }
        let bases = &bases;
        // The host spans `len` bytes at pool byte `to` lie in, a chunk's
        // piece each; none where a chunk they cross has no host address.
        let spans = |to: u64, len: usize| -> Option<Vec<(usize, usize)>> {
            let (mut at, mut left) = (to, len);
            let mut spans = Vec::with_capacity(2);
            while left > 0 {
                let within = usize::try_from(at % chunk_bytes).ok()?;
                let physical = usize::try_from(at / chunk_bytes).ok()?;
                let base = bases.get(physical).copied().flatten().flatten()?;
                let take = left.min(chunk_len.checked_sub(within)?);
                if take == 0 {
                    return None;
                }
                spans.push((base + within, take));
                at += take as u64;
                left -= take;
            }
            Some(spans)
        };
        // One group's entries; those with no host address come back as
        // `(to, bytes)` for the pool to write.
        let fill = |(group, runs): (&super::streamed::FileFills, &[super::streamed::FileRun]),
                    bytes: &mut Vec<u8>|
         -> Result<Vec<Unhosted>> {
            let mut left = Vec::new();
            let (mut window, mut held) = (0u64, 0u64);
            for (at, run) in runs.iter().enumerate() {
                let len = usize::try_from(run.len).unwrap_or(usize::MAX);
                for entry in 0..run.count {
                    let from = run.from + entry * run.len;
                    let to = run.to + entry * run.stride;
                    // A piece large enough to read alone (an expert's) is
                    // read from the file straight into its slot: one copy,
                    // not one into the window and another out of it.
                    if group.gap == 0
                        && run.len >= DIRECT
                        && !(from >= window && from + run.len <= window + held)
                        && let Some(spans) = spans(to, len)
                    {
                        let mut read = from;
                        for (host, n) in spans {
                            // SAFETY: `n` bytes inside a chunk the address
                            // names, committed (`chunk_host` admitted it),
                            // which no frame in flight reads; each entry's
                            // bytes are its own (no other entry of any group
                            // writes them).
                            #[allow(unsafe_code)]
                            let into =
                                unsafe { std::slice::from_raw_parts_mut(host as *mut u8, n) };
                            group.read_into(read, into)?;
                            read += n as u64;
                        }
                        continue;
                    }
                    if from < window || from + run.len > window + held {
                        // The window: from here through the runs that
                        // follow on in the file (past at most the
                        // group's `gap` of bytes between two), at most
                        // `RUN` (or this run's rest, if longer).
                        let mut end = run.from + run.bytes();
                        for next in &runs[at + 1..] {
                            if next.from < end
                                || next.from - end > group.gap
                                || next.from + next.bytes() - from > RUN
                            {
                                break;
                            }
                            end = next.from + next.bytes();
                        }
                        group.read(from, end - from, bytes)?;
                        (window, held) = (from, end - from);
                    }
                    let start = usize::try_from(from - window).unwrap_or(usize::MAX);
                    let piece = &bytes[start..start + len];
                    match spans(to, len) {
                        Some(spans) => {
                            let mut done = 0;
                            for (host, n) in spans {
                                // SAFETY: as the direct read's.
                                #[allow(unsafe_code)]
                                unsafe {
                                    std::ptr::copy_nonoverlapping(
                                        piece[done..].as_ptr(),
                                        host as *mut u8,
                                        n,
                                    );
                                }
                                done += n;
                            }
                        }
                        None => left.push((to, piece.to_vec())),
                    }
                }
            }
            Ok(left)
        };
        // The reads go out together, not a group at a time: a fill is bound
        // by the SSD's latency (a row block's few hundred bytes, an expert's
        // pieces scattered in the file), which only reads in flight at once
        // hide. Each group's runs are cut into consecutive parts, one a
        // worker; runs that follow on in the file stay in one part, read
        // through as one window. Past `THREADS` parts, a worker takes
        // several in turn.
        const THREADS: usize = 48;
        let runs: usize = fills.iter().map(|group| group.runs.len()).sum();
        let per_part = runs.div_ceil(THREADS).max(1);
        let parts: Vec<(&super::streamed::FileFills, &[super::streamed::FileRun])> = fills
            .iter()
            .flat_map(|group| group.runs.chunks(per_part).map(move |runs| (group, runs)))
            .collect();
        let per = parts.len().div_ceil(THREADS).max(1);
        let left: Vec<Result<Vec<Unhosted>>> = std::thread::scope(|scope| {
            let workers: Vec<_> = parts
                .chunks(per)
                .map(|part| {
                    scope.spawn(move || -> Result<Vec<Unhosted>> {
                        let mut left = Vec::new();
                        let mut bytes = Vec::new();
                        for &piece in part {
                            left.extend(fill(piece, &mut bytes)?);
                        }
                        Ok(left)
                    })
                })
                .collect();
            workers
                .into_iter()
                .map(|worker| worker.join().expect("a fill thread does not panic"))
                .collect()
        });
        let mut unhosted = Vec::new();
        for part in left {
            unhosted.extend(part?);
        }
        Ok(unhosted)
    }

    /// The residency the load seats its weights by before the runtime names
    /// any slot: every atom of every shape, each shape in chunks of its
    /// own, from the first segment above the seats' runs (which a
    /// seat-addressed fire writes) where they fit there, else from chunk 1
    /// (a seat-addressed fire over them is then refused, `weights_in_seats`;
    /// the runtime names slot refs). `None` where the pool cannot hold them
    /// all.
    #[must_use]
    pub fn preseat_plan(&self) -> Option<engine::chunk::WeightResidency> {
        let segment = self.layout.segment_chunks.max(1);
        let above = self.layout.free_chunk().div_ceil(segment) * segment;
        [above, 1 + self.layout.tables]
            .into_iter()
            .find_map(|first| self.preseat_from(first))
    }

    /// Whether a pool laid as `layout` seats every atom of shapes of
    /// `(atoms, slots a chunk)` beside the seats, as [`Pools::preseat_plan`]
    /// lays them: else the load fills them from the serving file itself
    /// ([`Pools::ring_seat`]).
    #[must_use]
    pub fn seats_every_atom(layout: &Layout, shapes: &[(u32, u32)]) -> bool {
        let segment = layout.segment_chunks.max(1);
        let above = layout.free_chunk().div_ceil(segment) * segment;
        [above, 1 + layout.tables].into_iter().any(|start| {
            let mut first = start;
            for &(atoms, per_chunk) in shapes {
                let Some(next) = first.checked_add(atoms.div_ceil(per_chunk.max(1))) else {
                    return false;
                };
                first = next;
            }
            layout.fits_held_weights(start, first)
        })
    }

    /// Every atom of every shape from chunk `first` on, each shape in chunks
    /// of its own; `None` past the pool's bottom (the span's segment is the
    /// activation's).
    fn preseat_from(&self, mut first: u32) -> Option<engine::chunk::WeightResidency> {
        let start = first;
        let mut resident = Vec::new();
        // A ring-filled shape is the engine's own: none of its atoms is seated.
        for cache in self.weight_caches.iter().filter(|cache| !cache.ringed()) {
            let per_chunk = cache.shape.per_chunk.max(1);
            resident.extend(
                (0..cache.shape.count).map(|atom| engine::chunk::ResidentWeight {
                    atom: engine::chunk::WeightAtom {
                        shape: cache.shape.id,
                        atom,
                    },
                    slot: first * per_chunk + atom,
                }),
            );
            first = first.checked_add(cache.shape.count.div_ceil(per_chunk))?;
        }
        (!resident.is_empty() && self.layout.fits_held_weights(start, first)).then_some(
            engine::chunk::WeightResidency {
                staging: Vec::new(),
                resident,
                held: false,
            },
        )
    }

    /// Seats the load's weights by `plan` ([`Pools::preseat_plan`]) in
    /// `frame`: the segments backed, each slot filled, every cache marked
    /// as seated by the load. The caller commits `frame`, then restages.
    pub fn preseat_weights(
        &mut self,
        frame: &mut Frame,
        plan: &engine::chunk::WeightResidency,
    ) -> Result<()> {
        let last = plan
            .resident
            .iter()
            .map(|resident| {
                let per_chunk = self
                    .weight_caches
                    .iter()
                    .find(|cache| cache.shape.id == resident.atom.shape)
                    .map_or(1, |cache| cache.shape.per_chunk.max(1));
                resident.slot / per_chunk
            })
            .max()
            .unwrap_or(0);
        // Backed through the chunks the load seats the weights in (the
        // runtime backs what else it seats beside them, `commit_segments`).
        let segment = self.layout.segment_chunks.max(1);
        let segments = (last + 1).div_ceil(segment).min(self.pool.segments());
        self.pool.commit_segments(segments)?;
        self.weight_residency(frame, plan)?;
        for cache in &mut self.weight_caches {
            cache.set_preseated(true);
        }
        Ok(())
    }

    /// The weight caches, to mark their own copies' residency.
    pub fn weight_caches_mut(&mut self) -> &mut [super::streamed::Cache] {
        &mut self.weight_caches
    }

    /// Rewrites every weight address table for where its blocks lie now.
    /// No frame is in flight.
    pub fn restage_weights(&mut self) -> Result<()> {
        let mut caches = std::mem::take(&mut self.weight_caches);
        let staged = caches.iter_mut().try_for_each(|cache| {
            let (per_chunk, slot_bytes) = (cache.shape.per_chunk, cache.shape.slot_bytes);
            cache.restage(&|slot| {
                Ok(self
                    .pool
                    .address(self.weight_slot(per_chunk, slot_bytes, slot)?))
            })
        });
        self.weight_caches = caches;
        staged
    }

    /// Whether the runtime holds the weight set for the load's life and
    /// names every atom of every shape: the tables' own copies may go.
    #[must_use]
    pub fn weights_whole(&self) -> bool {
        self.weights_held
            && !self.weight_caches.is_empty()
            && self.weight_caches.iter().all(super::streamed::Cache::whole)
    }

    /// Whether the runtime's weight residency is a held set: the load's for
    /// life, so a cache whole under it stays whole.
    #[must_use]
    pub fn weights_held(&self) -> bool {
        self.weights_held
    }

    /// Gives back the own copy of every cache a held set seats whole (see
    /// [`super::streamed::Cache::release`]), each on its own: a ring-filled
    /// cache beside it, never whole, keeps no other cache's copy alive.
    pub fn release_weight_hosts(&mut self) -> Vec<(usize, u32, crate::device::alloc::Slab)> {
        if !self.weights_held {
            return Vec::new();
        }
        self.weight_caches
            .iter_mut()
            .flat_map(super::streamed::Cache::release)
            .collect()
    }

    /// See `WeightCache::uses`. No frame is in flight.
    pub fn weight_uses(&mut self) -> Result<engine::chunk::WeightUses> {
        let mut uses = Vec::new();
        for cache in self
            .weight_caches
            .iter_mut()
            .filter(|cache| !cache.ringed())
        {
            cache.uses(&mut uses)?;
        }
        Ok(engine::chunk::WeightUses {
            uses,
            held: self
                .weight_caches
                .iter()
                .filter(|cache| !cache.ringed())
                .map(super::streamed::Cache::held)
                .collect(),
        })
    }

    /// Whether a weight slot is named in a chunk the seat runs take, where a
    /// seat-addressed lane (a caller firing directly) writes kv and state
    /// the runtime does not see.
    #[must_use]
    pub fn weights_in_seats(&self) -> bool {
        let seats = 1 + self.layout.tables..self.layout.free_chunk();
        self.weight_caches.iter().any(|cache| {
            cache
                .slots()
                .iter()
                .flatten()
                .any(|slot| seats.contains(&(slot / cache.shape.per_chunk.max(1))))
        })
    }
}

/// The slot refs a lane states its record by, one for each of `pieces`; none
/// of the null record's (ref 0 a piece), a lane's that carries no state.
fn stated(refs: &[u32], pieces: u32) -> Result<&[u32]> {
    if refs.len() != pieces as usize {
        return Err(Fault::Unbound {
            what: format!(
                "a record named by {} slot refs, where this pool's records are {pieces} pieces",
                refs.len()
            ),
        });
    }
    Ok(if refs.iter().all(|&r| r == 0) {
        &[]
    } else {
        refs
    })
}

#[cfg(all(test, target_vendor = "apple"))]
mod tables_run_tests {
    use super::Pools;
    use crate::device::Context;
    use crate::error::Fault;

    const CHUNK: u64 = 16 << 20;

    /// Chunks 1..1+tables are the engine's: a kv page, a copy's end or a
    /// held table naming one is refused where its slot is placed, by name,
    /// and the first slot past the run is placed as any other.
    #[test]
    fn a_slot_in_the_tables_run_is_refused_where_it_is_placed() {
        let device = Context::bind().expect("a Metal 4 device");
        let pools = Pools::listed_over(&device, CHUNK, 8, 8, CHUNK, 2).expect("a pool");
        for chunk in 1..3u32 {
            let refused = pools.kv_pages(&[chunk], None).err();
            assert!(
                matches!(&refused, Some(Fault::Residency(why)) if why.contains("tables run")),
                "chunk {chunk}: {refused:?}"
            );
        }
        let past = pools
            .kv_pages(&[3], None)
            .expect("the first slot past the tables run");
        assert_eq!(past.len(), 1);
    }
}

/// One contiguous piece of a guest's state in the pool ([`Pools::guest_pieces`]).
#[derive(Debug, Clone)]
pub struct GuestPiece {
    /// The buffer it lies in, and its offset there.
    pub view: Buffer,
    pub local: u64,
    /// Its offset in the pool: what its host runs are asked by.
    pub global: u64,
    pub bytes: u64,
}

#[cfg(all(test, target_vendor = "apple"))]
mod ring_tests;

#[cfg(test)]
mod record_tests {
    /// The null record names no slot; a record of no refs is no null record.
    #[test]
    fn a_record_is_stated_whole_or_null() {
        assert_eq!(super::stated(&[3, 0], 2).unwrap(), [3, 0]);
        assert!(super::stated(&[0, 0], 2).unwrap().is_empty());
        assert!(super::stated(&[], 2).is_err());
        assert!(super::stated(&[0], 2).is_err());
    }
}
