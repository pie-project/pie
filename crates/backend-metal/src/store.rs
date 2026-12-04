#![allow(unsafe_code)]
pub mod accounting;
pub mod kv;
pub mod layout;
pub mod pool;
mod pools;
pub mod streamed;
pub mod windowed;

pub use pools::{GuestPiece, Pools, RingRows, Rows, RsRows, TablePaging, WindowRows};
pub(crate) use pools::Prefetch;

use crate::kernels_metal::{StateMap, Tensor};
use poem_ir::{Attn, Def, Dtype, Operation, Trace};

use crate::error::{Fault, Result};
use crate::store::kv::Paging;

impl From<poem_exec::store::Fault> for Fault {
    fn from(fault: poem_exec::store::Fault) -> Fault {
        match fault {
            poem_exec::store::Fault::Ceiling { what, need, have } => {
                Fault::Ceiling { what, need, have }
            }
            poem_exec::store::Fault::Unbound { what } => Fault::Unbound { what },
            poem_exec::store::Fault::Straddled {
                value,
                node,
                planned,
                consumed,
            } => Fault::Straddled {
                value,
                node,
                planned,
                consumed,
            },
        }
    }
}

const STATE_DTYPE: Dtype = Dtype::F32;

fn state_dtype(declared: Dtype) -> Dtype {
    match declared {
        Dtype::I32 => Dtype::I32,
        _ => STATE_DTYPE,
    }
}

#[derive(Debug, Clone, Copy)]
pub struct TableSeat {
    pub page_indptr: Tensor,
    pub page_indices: Tensor,
    pub last_page_lens: Tensor,
    pub row_valid: Tensor,
}

#[derive(Debug, Clone)]
pub struct Seats {
    pub lanes: u32,
    pub rows: u32,
    pub pages: u32,
    pub page_tables: Vec<TableSeat>,
    pub slot_ids: Tensor,
    pub slot_of_row: Tensor,
    /// Each band's lane and row tables (`Pools::bands`).
    pub lane_bands: Vec<Tensor>,
    pub row_bands: Vec<Tensor>,
}

/// Bytes of one state row's segment table where the range spans `parts`
/// buffers: the head and a base a buffer.
const fn state_map_bytes(parts: usize) -> u64 {
    ((StateMap::HEAD + parts) * 8) as u64
}

#[derive(Debug)]
struct Spill {
    file: engine::disk::SlotFile,
    /// A slot's cover: its bytes widened to the direct I/O boundary.
    stage: engine::disk::Aligned,
    /// One aligned block, for the bytes of a cover outside its slot.
    edge: engine::disk::Aligned,
}

/// The aligned span of the slot file the bytes `[at, at + len)` lie in:
/// its first byte, its length, and the byte `at` falls on within it.
fn cover(at: u64, len: u64) -> (u64, usize, usize) {
    let align = engine::disk::ALIGN as u64;
    let start = at / align * align;
    let end = (at + len).next_multiple_of(align);
    (
        start,
        usize::try_from(end - start).unwrap_or(usize::MAX),
        usize::try_from(at - start).unwrap_or(usize::MAX),
    )
}

/// The bytes a cover of a slot of `slot_bytes` takes at most.
fn cover_room(slot_bytes: u64) -> usize {
    let align = engine::disk::ALIGN as u64;
    usize::try_from(slot_bytes.next_multiple_of(align) + align).unwrap_or(usize::MAX)
}

impl Spill {
    /// The slot file of `budget` bytes in chunks of `chunk_bytes`, a slot's
    /// cover `room` bytes at most.
    fn open(
        dir: &std::path::Path,
        name: &str,
        chunk_bytes: u64,
        room: usize,
        budget: u64,
    ) -> Result<Option<Spill>> {
        let file =
            engine::disk::SlotFile::open(dir, name, chunk_bytes, budget).map_err(slot_file)?;
        Ok(file.map(|file| Spill {
            stage: engine::disk::Aligned::zeroed(room),
            edge: engine::disk::Aligned::zeroed(engine::disk::ALIGN),
            file,
        }))
    }

    /// The disk chunks the file holds.
    fn slots(spill: Option<&Spill>) -> u32 {
        spill.map_or(0, |spill| spill.file.slots())
    }

    /// Copies the slot of `bytes` at byte `at` of the file through
    /// `place(slot, out)`, which reads the slot's bytes from its place into
    /// `slot` (`out`, the copy going to disk) or writes `slot` to its place.
    /// A slot off the direct I/O boundary goes through its cover, its
    /// neighbours' bytes read back first so a write leaves them as they are.
    fn copy(
        &mut self,
        at: u64,
        bytes: u64,
        to_disk: bool,
        mut place: impl FnMut(&mut [u8], bool) -> Result<()>,
    ) -> Result<()> {
        let (start, span, lead) = cover(at, bytes);
        let len = usize::try_from(bytes).unwrap_or(usize::MAX);
        if span > self.stage.as_slice().len() {
            return Err(Fault::Ceiling {
                what: "bytes of the slot file's stage",
                need: span as u64,
                have: self.stage.as_slice().len() as u64,
            });
        }
        let staged = &mut self.stage.as_mut_slice()[..span];
        if to_disk {
            place(&mut staged[lead..lead + len], true)?;
            let align = engine::disk::ALIGN;
            let block = self.edge.as_mut_slice();
            if lead > 0 {
                self.file.read_span(start, block).map_err(slot_file)?;
                staged[..lead].copy_from_slice(&block[..lead]);
            }
            let end = lead + len;
            if end < span {
                let last = span - align;
                self.file
                    .read_span(start + last as u64, block)
                    .map_err(slot_file)?;
                staged[end..].copy_from_slice(&block[end - last..]);
            }
            self.file.write_span(start, staged).map_err(slot_file)
        } else {
            self.file.read_span(start, staged).map_err(slot_file)?;
            place(&mut staged[lead..lead + len], false)
        }
    }
}

/// What a load's held state takes, unpacked: a part per kv page (every kv
/// row's tokens and the compressor's), and a part per state slot the page
/// count leaves alone. An estimate before the pool is laid: the pool rounds
/// each run inside a slot, and whole chunks, up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolDemand {
    pub per_page: u64,
    pub fixed: u64,
}

impl PoolDemand {
    /// `trace`'s held state at `paging`'s page size and slots, beside
    /// `rs`'s recurrent-state buffers; `paging`'s page count is not read.
    pub fn of(trace: &Trace, paging: Paging, rs: Option<&crate::rs::Layout>) -> Result<PoolDemand> {
        let (token, state, side) = Rows::estimate(trace, paging.page_size)?;
        let buffers = rs.map_or(0, |layout| crate::rs::Buffers::demand(layout, paging));
        Ok(PoolDemand {
            per_page: token * u64::from(paging.page_size) + side,
            fixed: buffers + state * u64::from(paging.slots),
        })
    }

    #[must_use]
    pub fn bytes(self, pages: u64) -> u64 {
        self.fixed
            .saturating_add(self.per_page.saturating_mul(pages))
    }
}

/// Each kv row a pool gather compresses, with the widest state row its
/// gathers keep per cell (`ratio` 4 overlaps two windows, so twice the head).
fn compressed_rows(trace: &Trace) -> Vec<(u32, u64)> {
    let mut rows: Vec<(u32, u64)> = Vec::new();
    for node in &trace.nodes {
        let Operation::Attn(Attn::PoolGather {
            pages,
            head_dim,
            ratio,
            ..
        }) = &node.op
        else {
            continue;
        };
        let Some(Def::Cache(row)) = trace.values.get(pages.0 as usize).map(|v| &v.def) else {
            continue;
        };
        let width = if *ratio == 4 { 2 } else { 1 } * u64::from(*head_dim);
        if width == 0 {
            continue;
        }
        match rows.iter_mut().find(|(held, _)| *held == *row) {
            Some((_, held)) => *held = (*held).max(width),
            None => rows.push((*row, width)),
        }
    }
    rows
}

/// The bytes `trace`'s kv and state rows wire at `paging`.
pub fn pool_demand(trace: &Trace, paging: Paging) -> Result<u64> {
    Ok(PoolDemand::of(trace, paging, None)?.bytes(paging.pages()))
}

/// The bytes a load's pool takes at `paging`: the kv and state rows and the
/// recurrent-state buffers beside them, what a test's
/// `Residency::device_kv_budget` states for it.
pub fn pool_bytes(trace: &Trace, paging: Paging) -> Result<u64> {
    let rs = crate::rs::Layout::read(trace)?;
    Ok(PoolDemand::of(trace, paging, rs.as_ref())?.bytes(paging.pages()))
}

struct Widths {
    keys: u64,
    values: u64,
    shared: bool,
}

fn split(name: &str, planes: &[u64]) -> Result<Widths> {
    match planes {
        [shared] => Ok(Widths {
            keys: *shared,
            values: *shared,
            shared: true,
        }),
        [keys, values] => Ok(Widths {
            keys: *keys,
            values: *values,
            shared: false,
        }),
        other => Err(Fault::Unbound {
            what: format!(
                "cache `{name}`, which declares {} plane(s) — this shell cuts kv \
                 pages into one shared plane or into a key half and a value half, \
                 and knows no other form",
                other.len()
            ),
        }),
    }
}

/// A slot-file write failing for want of room on its file system is the
/// tier below full ([`Fault::TierFull`]): nothing on the device changed.
fn slot_file(error: std::io::Error) -> Fault {
    if error.kind() == std::io::ErrorKind::StorageFull {
        return Fault::TierFull(error.to_string());
    }
    Fault::Device {
        call: "slot file",
        why: error.to_string(),
    }
}

fn elem_bytes(name: &str, dtype: Dtype) -> Result<u64> {
    poem_compiler::arena::elem_bytes(dtype).ok_or_else(|| Fault::Unbound {
        what: format!("cache `{name}`, stored as {dtype:?}, which has no element size"),
    })
}

/// Bytes one cache row occupies for `width` elements of `dtype`.
///
/// A scalar dtype is `width * elem_bytes`. A PACKED dtype has no per-element byte
/// size — its row is sized from the block layout.
///
/// The `KvU4` codec's block IS the model's `head_dim` (rotation-alignment) — pie
/// serves many head_dims, not just 256 — so its packed size is head_dim-driven,
/// NOT a baked 256-group: a row of `heads` whole heads packs to
/// `heads * (head_dim/2 + 2)` bytes (130 per head at head_dim 256, 66 at 128).
/// When `head_dim` is known (the allocation and migration paths have it), the
/// KvU4 row is sized from it. When it is not (the pre-facts demand estimate has
/// only the trace), the format's own `row_bytes` gives the head_dim-256 anchor
/// (`repr().row_bytes(256) == 130`), which is exact for the head_dim-256 flagship
/// — the only KvU4 geometry that ships today.
///
/// Any other packed dtype (block-quantized weight caches) has no head_dim and is
/// sized from its format's `row_bytes` as before. This is the ONE place packed
/// vs. scalar sizing forks — reserve, migration copy and demand accounting all
/// route through it so a packed plane is contiguous, whole-slot cells that a
/// byte-blit can move.
fn row_stride(name: &str, dtype: Dtype, width: u64, head_dim: Option<u32>) -> Result<u64> {
    if let Some(element) = poem_compiler::arena::elem_bytes(dtype) {
        return Ok(width * element);
    }
    // KvU4 sizes per head_dim-block when the head geometry is known.
    let kv_block = (dtype == Dtype::KvU4)
        .then(|| head_dim.filter(|&d| d > 0))
        .flatten();
    if let Some(block) = kv_block {
        let block = u64::from(block);
        if !width.is_multiple_of(block) {
            return Err(Fault::Unbound {
                what: format!(
                    "cache `{name}`, whose {width}-wide packed KV row is not a whole number of \
                     {block}-wide heads"
                ),
            });
        }
        let heads = width / block;
        return Ok(heads * (block / 2 + 2));
    }
    let k = u32::try_from(width).map_err(|_| Fault::Unbound {
        what: format!("cache `{name}`, whose {width}-wide row overflows a packed-plane width"),
    })?;
    dtype.row_bytes(k).ok_or_else(|| Fault::Unbound {
        what: format!(
            "cache `{name}`, stored as {dtype:?}, whose {width}-wide row is not a whole number of \
             the format's {}-element blocks",
            dtype.quantum().elems(k)
        ),
    })
}

fn elem_size(dtype: Dtype) -> u32 {
    poem_compiler::arena::elem_bytes(dtype).unwrap_or(1) as u32
}

fn narrow(n: u64) -> i32 {
    i32::try_from(n).unwrap_or(i32::MAX)
}
