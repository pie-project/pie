#![allow(unsafe_code)]
use crate::kernels_metal::Tensor;
use poem_compiler::Budget;
use poem_ir::Dtype;

use crate::device::{Buffer, Context};
use crate::error::{Fault, Result};
use crate::store::TableSeat;
use crate::store::kv::{Geometry, Paging};

const ALIGN: u64 = 256;

const AXES: u64 = 3;
/// A patch row's place: `(row, col, rows, cols)`.
const PLACE: u64 = 4;

#[derive(Debug, Clone, Copy)]
pub struct PatchSeat {
    pub rows: u64,
    pub row_bytes: u64,
    pub images: u64,
    pub dtype: Dtype,
}

pub use poem_exec::feeds::Seat;

#[derive(Debug, Clone, Copy)]
struct SeatAt {
    seat: Seat,
    at: u64,
    bytes: u64,
}

#[derive(Debug, Clone, Copy)]
struct PackingAt {
    group_indptr: u64,
    lane_indptr: u64,
    lane_bounds: u64,
    permutation: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct VoxelSeat {
    pub rows: u64,
    pub clips: u64,
    pub token_patch: Option<[u32; 3]>,
}

/// One voxel input's rectangle: the rows a fire of the classes reading it
/// carries at most, each at its own width and element.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClipRows {
    pub rows: u64,
    pub row_bytes: u64,
}

impl ClipRows {
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.rows * self.row_bytes
    }
}

#[derive(Debug, Clone, Copy)]
struct VoxelAt {
    grid: u64,
    adapters: u64,
    token_grid: u64,
    slots: u64,
    seat: VoxelSeat,
}

#[derive(Debug, Clone, Copy)]
struct PatchAt {
    payload: u64,
    segments: u64,
    routes: u64,
    positions: u64,
    grids: u64,
    places: u64,
    runs: u64,
    seat: PatchSeat,
}

/// Where a fire's beam head step stages its records, and how many fit.
#[derive(Debug, Clone, Copy, Default)]
struct BeamAt {
    groups: u64,
    lists: u64,
    copies: u64,
    planes: u64,
    trans: u64,
    bases: u64,
    faults: u64,
    lanes: u64,
    lists_cap: u64,
    planes_cap: u64,
    pages_cap: u64,
    /// A hybrid's: its beams' rs page tables, the
    /// sets' rs entries and its beams' rs copies.
    rs_runs: u64,
    rs_bases: u64,
    rs_copies: u64,
    rs_entries_cap: u64,
}

/// What a fire's beam groups stage ([`Inputs::stage_beam`]): every record
/// laid by the caller with the addresses [`Inputs::beam_addresses`] gives.
#[derive(Debug, Clone, Default)]
pub struct BeamRecords {
    pub groups: Vec<crate::kernels_metal::runtime::beam::BeamStepRun>,
    pub lists: Vec<crate::kernels_metal::runtime::beam::BeamListRun>,
    pub copies: Vec<crate::kernels_metal::runtime::beam::PageCopyRun>,
    pub planes: Vec<crate::kernels_metal::runtime::beam::PagePlane>,
    pub trans: Vec<i32>,
    pub bases: Vec<u64>,
    pub lanes: u32,
    /// A hybrid's beams' rs page tables, its sets' rs entries (slab
    /// slots) and its beams' rs copies.
    pub rs: Vec<crate::kernels_metal::runtime::beam::BeamRsRun>,
    pub rs_bases: Vec<i32>,
    pub rs_copies: Vec<crate::kernels_metal::runtime::beam::RsCopyRun>,
}

/// The GPU addresses a fire's beam records point into.
#[derive(Debug, Clone, Copy)]
pub struct BeamAddresses {
    pub lists: u64,
    pub trans: u64,
    pub bases: u64,
    pub faults: u64,
    pub rs: u64,
    pub rs_bases: u64,
}

/// The staged records, as the head step's kernels bind them.
#[derive(Debug, Clone, Copy)]
pub struct BeamStaged {
    pub groups: Tensor,
    pub group_count: u32,
    /// The widest group's beams: what the head step's threadgroup block is
    /// sized for.
    pub widest: u32,
    pub copies: Tensor,
    pub planes: Tensor,
    pub copy_count: u32,
    pub plane_count: u32,
    /// A hybrid's rs copies (`copy_rs_rows`), over the same planes.
    pub rs_copies: Tensor,
    pub rs_copy_count: u32,
}

/// Words of a fire's inputs the device writes, its beam fault words or the
/// token ids it was fed, read once its command buffer completes (on the
/// completion handler's thread): their host address in this arm's inputs,
/// which no later fire writes before the flight is harvested.
#[derive(Debug, Clone, Copy)]
pub struct WordReader {
    at: usize,
    words: usize,
}

// SAFETY: a shared heap's host alias, read only after the GPU completed the
// fire that wrote it, and written again only by a fire staged on this arm
// after the flight is harvested.
unsafe impl Send for WordReader {}
// SAFETY: as for `Send`: no two fires touch the alias at once.
unsafe impl Sync for WordReader {}

impl WordReader {
    /// The words, as the GPU left them.
    #[must_use]
    pub fn read(&self) -> Vec<u32> {
        (0..self.words)
            .map(|word| {
                // SAFETY: `words` u32s lie at `at`, 4-aligned, mapped for the
                // flight's life (see the `Send` impl).
                unsafe { std::ptr::read_volatile((self.at as *const u32).add(word)) }
            })
            .collect()
    }
}

#[derive(Debug, Clone, Copy)]
struct TableAt {
    indptr: u64,
    indices: u64,
    last_page_len: u64,
    kv_len: u64,
    write_page: u64,
    write_offset: u64,
}

#[derive(Debug, Clone)]
pub struct Handles {
    pub tokens: Tensor,
    /// Each row's cache row: what its attention is bounded by.
    pub positions: Tensor,
    /// Each row's stated position: what rotates it.
    pub rotations: Tensor,
    pub windows: u32,
    pub page_tables: Vec<TableHandles>,
    pub slot_ids: Tensor,
    pub slot_of_row: Tensor,
    /// Each band's lane and row tables of record piece ids
    /// (`crate::store::Pools::bands`), `[lanes, width]` and `[rows, width]`.
    pub lane_bands: Vec<Tensor>,
    pub row_bands: Vec<Tensor>,
    pub row_valid: Tensor,
    pub adapter_routes: Option<Tensor>,
    pub request_of_token: Tensor,
    pub readout_rows: Tensor,
    /// Each readout row's position, lane and mask flag: the tables a decode
    /// attention over readout rows reads in place of the tokens'.
    pub readout_positions: Tensor,
    pub readout_request_of_token: Tensor,
    pub readout_mask_enabled: Tensor,
    pub mask: Tensor,
    pub mask_enabled: Tensor,
    pub mask_stride: u32,
    pub patches: Option<PatchHandles>,
    pub mrope_positions: Option<Tensor>,
    pub picture_ends: Option<Tensor>,
    pub image_marks: Option<Tensor>,
    pub rs_replay: Option<Tensor>,
    /// Each lane's carried rows among the extended rows
    /// (`crate::kernels_metal::ssm::Committed::ext_replay`).
    pub rs_ext_replay: Option<Tensor>,
    pub rs_commit: Option<Tensor>,
    pub rs_snaps: Option<Tensor>,
    /// Each band's snapshot table, `[lanes, RS_SNAPSHOTS * (1 + width)]`.
    pub rs_snap_bands: Vec<Tensor>,
    pub rs_pages: Option<Tensor>,
    /// The fire's beam groups' folds, `[seat, rows]` a group,
    /// and how many.
    pub rs_folds: Option<(Tensor, u32)>,
    pub group_of_lane: Option<Tensor>,
    pub packings: Vec<PackingHandles>,
    pub inputs: Vec<(u32, Tensor)>,
    pub voxels: Option<VoxelHandles>,
}

#[derive(Debug, Clone)]
pub struct VoxelHandles {
    /// Each voxel input's rows, by id: its bytes, read at its own width and
    /// element.
    pub payloads: Vec<(u32, Tensor)>,
    pub grid: Tensor,
    /// Each clip's lane's adapter, where a lane of the fire carries one.
    pub adapters: Option<Tensor>,
    pub token_grid: Option<Tensor>,
    /// Each band's piece ids, a row a clip (`Pools::bands`).
    pub slots: Vec<Tensor>,
}

#[derive(Debug, Clone, Copy)]
pub struct PackingHandles {
    pub group_indptr: Tensor,
    pub lane_indptr: Tensor,
    pub lane_bounds: Tensor,
    pub permutation: Tensor,
}

#[derive(Debug, Clone, Copy)]
pub struct PatchHandles {
    pub patches: Tensor,
    pub segments: Tensor,
    pub routes: Tensor,
    pub positions: Tensor,
    pub grids: Tensor,
    pub places: Tensor,
    pub runs: Tensor,
}

#[derive(Debug, Clone, Copy)]
pub struct TableHandles {
    pub indptr: Tensor,
    pub indices: Tensor,
    pub last_page_len: Tensor,
    pub kv_len: Tensor,
    pub write_page: Tensor,
    pub write_offset: Tensor,
}

#[derive(Debug, Clone)]
pub struct Fire<'a> {
    pub tokens: &'a [i32],
    pub positions: &'a [i32],
    pub rotations: &'a [i32],
    pub windows: &'a [i32],
    pub slot_ids: &'a [i32],
    pub slot_of_row: &'a [i32],
    pub adapter_routes: Option<&'a [i32]>,
    pub request_of_token: &'a [i32],
    pub readout_rows: &'a [i32],
    pub page_tables: &'a [Geometry],
    pub mask: Option<&'a crate::mask::Staged>,
    pub patches: Option<PatchFire<'a>>,
    pub voxels: Option<VoxelFire<'a>>,
    pub mrope_positions: Option<&'a [i32]>,
    /// Each token row's last key (`inputs.picture_ends()`).
    pub picture_ends: Option<&'a [i32]>,
    /// Each token row's image mark (`inputs.image_marks()`).
    pub image_marks: Option<&'a [i32]>,
    pub rs_replay: Option<&'a [i32]>,
    pub rs_ext_replay: Option<&'a [i32]>,
    pub rs_commit: Option<&'a [i32]>,
    pub rs_snaps: Option<&'a [i32]>,
    pub rs_pages: Option<&'a [i32]>,
    /// The beam groups' folds, `[seat, rows]` a group (at most one a lane).
    pub rs_folds: &'a [i32],
    pub group_of_lane: &'a [i32],
    pub packings: &'a [PackingFire<'a>],
}

#[derive(Debug, Clone, Copy)]
pub struct PackingFire<'a> {
    pub group_indptr: &'a [i32],
    pub lane_indptr: &'a [i32],
    pub lane_bounds: &'a [[i32; 2]],
    pub permutation: &'a [i32],
}

#[derive(Debug, Clone, Copy)]
pub struct VoxelFire<'a> {
    pub grid: &'a [i32],
    /// An adapter's id a clip, `-1` for none; empty where no lane has one.
    pub adapters: &'a [i32],
    pub token_grid: &'a [i32],
    pub slots: &'a [i32],
    /// Each voxel input's id, in the seat's order, and the rows the host
    /// lays in it (none where a channel feeds it or no lane does).
    pub inputs: &'a [u32],
    pub payloads: &'a [Vec<u8>],
}

#[derive(Debug, Clone, Copy)]
pub struct PatchFire<'a> {
    pub payload: &'a [u8],
    pub segments: &'a [i32],
    pub routes: &'a [i32],
    pub positions: &'a [i32],
    pub grids: &'a [i32],
    pub places: &'a [i32],
    pub runs: &'a [i32],
}

/// The most a fire's group masks take, one each of `ragged` packings: each
/// a word a group of at most `lanes` and its bit a query row and key row of
/// one group, `tokens` rows of each at most ([`Inputs::stage_group_masks`]).
#[must_use]
pub fn group_mask_bytes(ragged: usize, tokens: u32, lanes: u32) -> u64 {
    let indptr = (u64::from(lanes) + 1) * 4;
    let bits = (u64::from(tokens) * u64::from(tokens)).div_ceil(8).max(1);
    ragged as u64 * (indptr.next_multiple_of(ALIGN) + bits.next_multiple_of(ALIGN))
}

/// What a fire stages of a field: so many bytes a token row, so many a
/// lane, and a part neither scales; the whole field for one neither lays
/// (a patch seat, a fixed table, two tables laid a ceiling apart).
#[derive(Clone, Copy, Debug)]
struct Scales {
    row: u64,
    lane: u64,
    fixed: u64,
}

impl Scales {
    const WHOLE: Scales = Scales {
        row: 0,
        lane: 0,
        fixed: u64::MAX,
    };

    const fn rows(row: u64) -> Scales {
        Scales {
            row,
            lane: 0,
            fixed: 0,
        }
    }

    const fn lanes(lane: u64) -> Scales {
        Scales {
            row: 0,
            lane,
            fixed: 0,
        }
    }

    const fn lanes_and(lane: u64, fixed: u64) -> Scales {
        Scales {
            row: 0,
            lane,
            fixed,
        }
    }

    fn of(self, rows: u64, lanes: u64) -> u64 {
        rows.saturating_mul(self.row)
            .saturating_add(lanes.saturating_mul(self.lane))
            .saturating_add(self.fixed)
    }
}

/// Places `laid`'s fields one after another in ascending order of their
/// bytes, ties in the order taken; the bytes they span.
fn ascending(laid: &mut [(u64, u64, Scales)]) -> u64 {
    let mut order: Vec<usize> = (0..laid.len()).collect();
    order.sort_by_key(|&field| laid[field].1);
    let mut at = 0u64;
    for field in order {
        laid[field].0 = at;
        at += laid[field].1.next_multiple_of(ALIGN);
    }
    at
}

/// Where a fire's staged inputs or readout lie in the activation span:
/// `bytes` from `local` of `view` as kernels bind them, written and read
/// on the host through `host` (the bytes' host address, contiguous runs
/// of it), which only the current rung's regions hold.
#[derive(Debug, Clone)]
pub struct Region {
    view: Buffer,
    local: u64,
    bytes: u64,
    /// `(from, len, address)`: the region's bytes from `from` lie at
    /// `address` on the host. Empty off the current rung: nothing writes
    /// or reads it there.
    host: Vec<(u64, u64, std::ptr::NonNull<u8>)>,
}

// SAFETY: the host addresses are the heaps' shared aliases, written only
// on the thread that stages a fire, where no frame reads them.
unsafe impl Send for Region {}

impl Region {
    /// `bytes` the span has yet to place ([`Region::place`]): nothing
    /// binds or writes it before.
    #[must_use]
    pub fn unplaced(bytes: u64, empty: Buffer) -> Region {
        Region {
            view: empty,
            local: 0,
            bytes,
            host: Vec::new(),
        }
    }

    /// Lays the region at `local` of `view` (the span's buffer), unhosted
    /// until [`Region::rehost`].
    pub fn place(&mut self, view: Buffer, local: u64) {
        self.view = view;
        self.local = local;
        self.host = Vec::new();
    }

    /// Its host runs once its heaps are mapped (its rung raised to), the
    /// bytes zeroed as a buffer of its own starts; empty when its rung
    /// is left, so nothing writes the heaps another rung lays there.
    pub fn rehost(&mut self, host: Vec<(u64, u64, std::ptr::NonNull<u8>)>) -> Result<()> {
        self.host_at(host);
        for &(_, run, address) in &self.host {
            // SAFETY: a host run is its heap's mapped bytes, written on the
            // staging thread where no frame reads them.
            unsafe {
                std::ptr::write_bytes(
                    address.as_ptr(),
                    0,
                    usize::try_from(run).unwrap_or(usize::MAX),
                );
            }
        }
        Ok(())
    }

    /// As [`Region::rehost`], its bytes left as they are.
    pub fn host_at(&mut self, host: Vec<(u64, u64, std::ptr::NonNull<u8>)>) {
        self.host = host;
    }

    /// Where the region lies in its view, and its bytes.
    #[must_use]
    pub fn extent(&self) -> (u64, u64) {
        (self.local, self.bytes)
    }

    /// The buffer kernels bind.
    #[must_use]
    pub fn view(&self) -> &Buffer {
        &self.view
    }

    /// Where byte `at` of the region lies in the view.
    #[must_use]
    pub fn at(&self, at: u64) -> u64 {
        self.local + at
    }

    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    fn walk(
        &self,
        at: u64,
        len: u64,
        mut piece: impl FnMut(std::ptr::NonNull<u8>, u64, u64),
    ) -> Result<()> {
        if at.saturating_add(len) > self.bytes {
            return Err(Fault::Ceiling {
                what: "bytes of a fire's staged region",
                need: at.saturating_add(len),
                have: self.bytes,
            });
        }
        let mut done = 0;
        while done < len {
            let here = at + done;
            let (from, run, address) = *self
                .host
                .iter()
                .find(|(from, run, _)| here >= *from && here < from + run)
                .ok_or(Fault::Ceiling {
                    what: "host-mapped bytes of a fire's staged region (its rung current)",
                    need: here + 1,
                    have: self.bytes,
                })?;
            let take = (len - done).min(from + run - here);
            // SAFETY: `here - from < run`, inside the run's mapped bytes.
            let at = unsafe { address.add(usize::try_from(here - from).unwrap_or(usize::MAX)) };
            piece(at, done, take);
            done += take;
        }
        Ok(())
    }

    pub fn write(&mut self, at: u64, from: &[u8]) -> Result<()> {
        self.walk(at, from.len() as u64, |to, done, take| {
            // SAFETY: `walk` hands `take` mapped bytes at `to`, distinct
            // from `from`'s host allocation.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    from.as_ptr()
                        .add(usize::try_from(done).unwrap_or(usize::MAX)),
                    to.as_ptr(),
                    usize::try_from(take).unwrap_or(usize::MAX),
                );
            }
        })
    }

    /// As [`Region::write`], through a shared reference: for bytes no frame
    /// in flight reads (a ring-filled cache's address table entries).
    pub fn write_through(&self, at: u64, from: &[u8]) -> Result<()> {
        self.walk(at, from.len() as u64, |to, done, take| {
            // SAFETY: as `write`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    from.as_ptr()
                        .add(usize::try_from(done).unwrap_or(usize::MAX)),
                    to.as_ptr(),
                    usize::try_from(take).unwrap_or(usize::MAX),
                );
            }
        })
    }

    /// An address entry shared with the GPU, wholly in one aligned host span.
    pub(crate) fn atomic_word(&self, at: u64) -> Result<&std::sync::atomic::AtomicU64> {
        let mut word = None;
        self.walk(at, 8, |ptr, _, bytes| {
            let ptr = ptr.cast::<std::sync::atomic::AtomicU64>();
            if bytes == 8 && ptr.as_ptr().is_aligned() {
                word = Some(ptr);
            }
        })?;
        let word = word.ok_or_else(|| Fault::Unbound {
            what: format!("unaligned or split GPU address entry at byte {at}"),
        })?;
        // SAFETY: the checked host span is mapped for this region's lifetime.
        Ok(unsafe { word.as_ref() })
    }

    pub fn read(&self, at: u64, into: &mut [u8]) -> Result<()> {
        let len = into.len() as u64;
        self.walk(at, len, |from, done, take| {
            // SAFETY: as `write`, the other way.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    from.as_ptr(),
                    into.as_mut_ptr()
                        .add(usize::try_from(done).unwrap_or(usize::MAX)),
                    usize::try_from(take).unwrap_or(usize::MAX),
                );
            }
        })
    }

    pub fn zero_span(&mut self, at: u64, len: u64) -> Result<()> {
        self.walk(at, len, |to, _, take| {
            // SAFETY: as `write`.
            unsafe {
                std::ptr::write_bytes(to.as_ptr(), 0, usize::try_from(take).unwrap_or(usize::MAX));
            }
        })
    }
}

#[derive(Debug)]
pub struct Inputs {
    store: Region,
    /// Each field's place in the region, its bytes, and what of them a
    /// fire's rows and lanes take ([`Inputs::touched`]).
    laid: Vec<(u64, u64, Scales)>,
    /// The token rows and lanes the regions below are laid for: the
    /// rung's. A fire past either is refused before anything is staged, as
    /// its rows would run on into the next region (a kv write table run on
    /// into its offsets, read as page ids).
    rows: u32,
    lanes: u32,
    tokens: u64,
    positions: u64,
    rotations: u64,
    windows: u64,
    window_ints: u64,
    row_valid: u64,
    slot_ids: u64,
    slot_of_row: u64,
    /// Each band's width: the piece ids a lane and a row hold for it.
    bands: Vec<u32>,
    adapter_routes: u64,
    request_of_token: u64,
    readout_rows: u64,
    readout_positions: u64,
    readout_request_of_token: u64,
    readout_mask_enabled: u64,
    mask_planes: u64,
    mask_plane_bytes: u64,
    mask_enabled: u64,
    group_of_lane: u64,
    packings: Vec<PackingAt>,
    seats: Vec<SeatAt>,
    voxels: Option<VoxelAt>,
    /// Each voxel input's rectangle and where it lies, in the order of their
    /// ids.
    clips: Vec<(u64, ClipRows)>,
    mask_stride: u32,
    page_tables: Vec<TableAt>,
    patch: Option<PatchAt>,
    mrope: Option<u64>,
    ends: Option<u64>,
    marks: Option<u64>,
    rs_replay: u64,
    rs_ext_replay: u64,
    rs_commit: u64,
    rs_snaps: u64,
    rs_pages: u64,
    rs_folds: u64,
    /// The ints of a lane's rs page table row at this rung (`rs::page_ints`).
    rs_page_ints: u32,
    /// The group masks' room in the store, sized for the widest fire where
    /// the model packs attention groups ([`group_mask_bytes`]).
    group_masks: (u64, u64),
    /// A fire's beam groups' head step: its records and
    /// arrays, and its fault words read at settle.
    beam: BeamAt,
    /// A capturing fire's two tables of its lanes' score row starts (key
    /// rows, then page rows), one u64 a lane each.
    captures: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct GroupMaskHandles {
    pub q: poem_ir::Selection,
    pub kv: poem_ir::Selection,
    pub bits: Tensor,
    pub indptr: Tensor,
}

/// The ints one fire's packed window boundaries can fill, at the ceiling.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn window_ints(
    budget: &Budget,
    paging: Paging,
    page_tables: usize,
    classes: usize,
    gathered: usize,
) -> u64 {
    let rows = u64::from(budget.max_tokens);
    let lanes = u64::from(budget.max_lanes);
    let pages = u64::from(budget.max_lanes) * u64::from(paging.pages_per_slot);
    let intervals = (classes * (classes + 1) / 2) as u64;
    let per_gathered = 4 * rows + page_tables as u64 * (2 * lanes + (lanes + 1) + pages);
    (intervals + 1 + gathered as u64) * (lanes + 1) + gathered as u64 * per_gathered
}

impl Inputs {
    /// The ints of a lane's rs page table row at this rung.
    #[must_use]
    pub fn rs_page_ints(&self) -> u32 {
        self.rs_page_ints
    }

    /// The GPU addresses of table `table`'s staged indices, write pages
    /// and write offsets: what a beam group's head step overwrites.
    #[must_use]
    pub fn table_addresses(&self, table: usize) -> Option<(u64, u64, u64)> {
        let at = self.page_tables.get(table)?;
        let view = self.store.view();
        Some((
            view.address_at(self.store.at(at.indices))?,
            view.address_at(self.store.at(at.write_page))?,
            view.address_at(self.store.at(at.write_offset))?,
        ))
    }

    /// Where a fire's beam records point: its list runs, pool page ids,
    /// page base addresses and fault words.
    #[must_use]
    pub fn beam_addresses(&self) -> Option<BeamAddresses> {
        let view = self.store.view();
        let at = |offset: u64| view.address_at(self.store.at(offset));
        Some(BeamAddresses {
            lists: at(self.beam.lists)?,
            trans: at(self.beam.trans)?,
            bases: at(self.beam.bases)?,
            faults: at(self.beam.faults)?,
            rs: at(self.beam.rs_runs)?,
            rs_bases: at(self.beam.rs_bases)?,
        })
    }

    /// The GPU address of the fire's rs page table (a lane's row of
    /// [`Self::rs_page_ints`] ints a seat), as a beam's rs runs point
    /// into it.
    #[must_use]
    pub fn rs_pages_address(&self) -> Option<u64> {
        self.store.view().address_at(self.store.at(self.rs_pages))
    }

    /// Stages a fire's beam records, its fault words zeroed; `None` where
    /// it has no group. A fire past the area is refused by name.
    pub fn stage_beam(
        &mut self,
        handles: &crate::device::Handles,
        records: &BeamRecords,
    ) -> Result<Option<BeamStaged>> {
        use crate::kernels_metal::runtime::beam::bytes;
        if records.groups.is_empty() {
            return Ok(None);
        }
        let b = self.beam;
        let fits = |what: &'static str, need: usize, have: u64| -> Result<()> {
            if need as u64 > have {
                return Err(Fault::Ceiling {
                    what,
                    need: need as u64,
                    have,
                });
            }
            Ok(())
        };
        fits("beam groups in one fire", records.groups.len(), b.lanes)?;
        fits("beam lanes in one fire", records.lanes as usize, b.lanes)?;
        fits("beam copies in one fire", records.copies.len(), b.lanes)?;
        fits(
            "beam list runs in one fire",
            records.lists.len(),
            b.lists_cap,
        )?;
        fits(
            "kv planes a beam page copy spans",
            records.planes.len(),
            b.planes_cap,
        )?;
        fits(
            "beam pool pages in one fire",
            records.trans.len(),
            b.pages_cap,
        )?;
        fits(
            "beam pool pages copied in one fire",
            records.bases.len(),
            b.pages_cap,
        )?;
        fits("beam rs page tables in one fire", records.rs.len(), b.lanes)?;
        fits(
            "beam rs copies in one fire",
            records.rs_copies.len(),
            b.lanes,
        )?;
        fits(
            "beam sets' rs entries in one fire",
            records.rs_bases.len(),
            b.rs_entries_cap,
        )?;
        self.store.write(b.groups, &bytes(&records.groups))?;
        self.store.write(b.lists, &bytes(&records.lists))?;
        self.store.write(b.copies, &bytes(&records.copies))?;
        self.store.write(b.planes, &bytes(&records.planes))?;
        self.store.write(b.trans, &bytes(&records.trans))?;
        self.store.write(b.bases, &bytes(&records.bases))?;
        self.store
            .write(b.faults, &vec![0u8; records.lanes as usize * 4])?;
        self.store.write(b.rs_runs, &bytes(&records.rs))?;
        self.store.write(b.rs_bases, &bytes(&records.rs_bases))?;
        self.store.write(b.rs_copies, &bytes(&records.rs_copies))?;
        let view = self.store.view();
        let bind = |offset: u64, count: usize, size: usize| -> Result<Tensor> {
            let len = (count.max(1) * size) as u64;
            let handle = handles.bind(view, self.store.at(offset), len)?;
            Ok(Tensor::new(
                handle,
                count.max(1) as u32,
                size as u32,
                Dtype::U8,
            ))
        };
        use crate::kernels_metal::runtime::beam::{BeamStepRun, PageCopyRun, PagePlane, RsCopyRun};
        Ok(Some(BeamStaged {
            groups: bind(
                b.groups,
                records.groups.len(),
                std::mem::size_of::<BeamStepRun>(),
            )?,
            group_count: records.groups.len() as u32,
            widest: records
                .groups
                .iter()
                .map(|group| group.lanes)
                .max()
                .unwrap_or(1),
            copies: bind(
                b.copies,
                records.copies.len(),
                std::mem::size_of::<PageCopyRun>(),
            )?,
            planes: bind(
                b.planes,
                records.planes.len(),
                std::mem::size_of::<PagePlane>(),
            )?,
            copy_count: records.copies.len() as u32,
            plane_count: records.planes.len() as u32,
            rs_copies: bind(
                b.rs_copies,
                records.rs_copies.len(),
                std::mem::size_of::<RsCopyRun>(),
            )?,
            rs_copy_count: records.rs_copies.len() as u32,
        }))
    }

    /// A capturing fire's score row starts, `keys` and `pages` (one GPU
    /// address a lane each), written and bound: the two tables its score
    /// kernels read.
    pub fn stage_captures(
        &mut self,
        handles: &crate::device::Handles,
        keys: &[u64],
        pages: &[u64],
    ) -> Result<(Tensor, Tensor)> {
        let lanes = keys.len().max(pages.len());
        if lanes as u64 > u64::from(self.lanes.max(1)) {
            return Err(Fault::Ceiling {
                what: "lanes of a fire's capture tables",
                need: lanes as u64,
                have: u64::from(self.lanes.max(1)),
            });
        }
        let at = [
            self.captures,
            self.captures + u64::from(self.lanes.max(1)) * 8,
        ];
        let words = |words: &[u64]| -> Vec<u8> {
            words.iter().flat_map(|word| word.to_le_bytes()).collect()
        };
        self.store.write(at[0], &words(keys))?;
        self.store.write(at[1], &words(pages))?;
        let view = self.store.view();
        let bind = |offset: u64, count: usize| -> Result<Tensor> {
            let handle = handles.bind(view, self.store.at(offset), count.max(1) as u64 * 8)?;
            Ok(Tensor::new(handle, count.max(1) as u32, 1, Dtype::U64))
        };
        Ok((bind(at[0], keys.len())?, bind(at[1], pages.len())?))
    }

    /// A reader of the fire's `lanes` beam fault words, for its completion
    /// handler. The words lie in one host run (they are taken together).
    pub fn beam_fault_reader(&self, lanes: u32) -> Result<WordReader> {
        self.word_reader(self.beam.faults, lanes)
    }

    /// A reader of the id at the fire's token row `row`, for its completion
    /// handler: the one its forward embeds.
    pub fn token_reader(&self, row: u32) -> Result<WordReader> {
        self.word_reader(self.tokens + 4 * u64::from(row), 1)
    }

    fn word_reader(&self, first: u64, words: u32) -> Result<WordReader> {
        let mut at = None;
        let len = u64::from(words) * 4;
        self.store.walk(first, len, |address, done, take| {
            if done == 0 && take == len {
                at = Some(address.as_ptr() as usize);
            }
        })?;
        let at = at.ok_or(Fault::Ceiling {
            what: "one host run holding the words a fire's completion reads",
            need: len,
            have: 0,
        })?;
        Ok(WordReader {
            at,
            words: words as usize,
        })
    }

    /// Reserves the fire's staged regions, smallest first: a fire stages
    /// a prefix of each field (its rows' and lanes' share), and only the
    /// span's heaps under what it touches are mapped
    /// ([`crate::store::Pools::touch`]), so the small fields share the
    /// span's first heaps and each large field's prefix adds one.
    #[allow(clippy::too_many_arguments)]
    pub fn reserve(
        device: &Context,
        budget: &Budget,
        paging: Paging,
        page_tables: usize,
        classes: usize,
        gathered: usize,
        patch: Option<PatchSeat>,
        voxel: Option<VoxelSeat>,
        clips: &[ClipRows],
        mrope: bool,
        ends: bool,
        marks: bool,
        seats: &[Seat],
        selections: usize,
        bands: &[u32],
        pages_per_lane: u32,
        ragged: usize,
        rs_page_ints: u32,
    ) -> Result<Inputs> {
        let width = u64::from(bands.iter().sum::<u32>().max(1));
        let rows = u64::from(budget.max_tokens);
        let lanes = u64::from(budget.max_lanes);
        // A table's page table holds the most pages a lane's table does in
        // any table: a window list of `T_w`-token slots takes more pages
        // than the kv list where `T_w` is the smaller.
        let paged = Paging {
            pages_per_slot: paging.pages_per_slot.max(pages_per_lane),
            ..paging
        };
        let pages = u64::from(budget.max_lanes) * u64::from(paged.pages_per_slot);
        let window_ints = window_ints(budget, paged, page_tables, classes, gathered);

        let pps = u64::from(paged.pages_per_slot);
        // Each field is taken as its index in `laid`, and placed once all
        // are taken ([`Inputs::place`]).
        let mut laid: Vec<(u64, u64, Scales)> = Vec::new();
        let mut take = |bytes: u64, scales: Scales| {
            laid.push((0, bytes, scales));
            laid.len() as u64 - 1
        };
        let tokens = take(rows * 4, Scales::rows(4));
        let positions = take(rows * 4, Scales::rows(4));
        let rotations = take(rows * 4, Scales::rows(4));
        let windows = take(window_ints * 4, Scales::WHOLE);
        let row_valid = take(rows, Scales::rows(1));
        let slot_ids = take(lanes * width * 4, Scales::lanes(width * 4));
        let slot_of_row = take(rows * width * 4, Scales::rows(width * 4));
        let adapter_routes = take(rows * 4, Scales::rows(4));
        let request_of_token = take(rows * 4, Scales::rows(4));
        let readout_rows = take(rows * 4, Scales::rows(4));
        let readout_positions = take(rows * 4, Scales::rows(4));
        let readout_request_of_token = take(rows * 4, Scales::rows(4));
        let readout_mask_enabled = take(rows * 4, Scales::rows(4));
        // A mask row: a bit a key of the context, whole words of them
        // (`mask::stage`).
        let context = (u64::from(paging.pages_per_slot) * u64::from(paging.page_size))
            .next_multiple_of(crate::mask::COLUMNS_A_WORD);
        let mask_stride = u32::try_from(context).unwrap_or(u32::MAX);
        let mask_plane_bytes = rows * crate::mask::row_bytes(mask_stride);
        let mask_planes = take(
            mask_plane_bytes,
            Scales::rows(crate::mask::row_bytes(mask_stride)),
        );
        let mask_enabled = take(rows * 4, Scales::rows(4));
        let page_tables: Vec<TableAt> = (0..page_tables)
            .map(|_| TableAt {
                indptr: take((lanes + 1) * 4, Scales::lanes_and(4, 4)),
                indices: take(pages * 4, Scales::lanes(pps * 4)),
                last_page_len: take(lanes * 4, Scales::lanes(4)),
                kv_len: take(lanes * 4, Scales::lanes(4)),
                write_page: take(rows * 4, Scales::rows(4)),
                write_offset: take(rows * 4, Scales::rows(4)),
            })
            .collect();
        let patch = patch.map(|seat| PatchAt {
            payload: take(seat.rows * seat.row_bytes, Scales::WHOLE),
            segments: take((seat.images + 1) * 4, Scales::WHOLE),
            routes: take(seat.rows * 4, Scales::WHOLE),
            positions: take(seat.rows * AXES * 4, Scales::WHOLE),
            grids: take(seat.images * AXES * 4, Scales::WHOLE),
            places: take(seat.rows * PLACE * 4, Scales::WHOLE),
            runs: take((seat.images + 1) * 4, Scales::WHOLE),
            seat,
        });
        let group_of_lane = if selections == 0 {
            0
        } else {
            take(lanes * 4, Scales::lanes(4))
        };
        let packings: Vec<PackingAt> = (0..selections)
            .map(|_| PackingAt {
                group_indptr: take((lanes + 1) * 4, Scales::lanes_and(4, 4)),
                lane_indptr: take((lanes + 1) * 4, Scales::lanes_and(4, 4)),
                lane_bounds: take(lanes * 8, Scales::lanes(8)),
                permutation: take(rows * 4, Scales::rows(4)),
            })
            .collect();
        let seats: Vec<SeatAt> = seats
            .iter()
            .map(|seat| {
                let bytes = if seat.per_lane() { lanes } else { rows } * seat.row_bytes();
                SeatAt {
                    seat: *seat,
                    at: take(
                        bytes,
                        if seat.per_lane() {
                            Scales::lanes(seat.row_bytes())
                        } else {
                            Scales::rows(seat.row_bytes())
                        },
                    ),
                    bytes,
                }
            })
            .collect();
        let voxels = voxel.map(|seat| VoxelAt {
            grid: take(seat.clips * 4 * 4, Scales::WHOLE),
            adapters: take(seat.clips * 4, Scales::WHOLE),
            token_grid: if seat.token_patch.is_some() {
                take(seat.clips * 4 * 4, Scales::WHOLE)
            } else {
                0
            },
            slots: take(seat.clips * width * 4, Scales::WHOLE),
            seat,
        });
        let clips: Vec<(u64, ClipRows)> = (clips.iter())
            .map(|clip| (take(clip.bytes(), Scales::WHOLE), *clip))
            .collect();
        let mrope = mrope.then(|| take(rows * AXES * 4, Scales::rows(AXES * 4)));
        let ends = ends.then(|| take(rows * 4, Scales::rows(4)));
        let marks = marks.then(|| take(rows * 4, Scales::rows(4)));
        let rs_replay = take(lanes * 4, Scales::lanes(4));
        let rs_ext_replay = take(lanes * 4, Scales::lanes(4));
        let rs_commit = take(lanes * 4, Scales::lanes(4));
        let snap_ints = u64::from(crate::kernels_metal::ssm::RS_SNAPSHOTS)
            * (bands.len().max(1) as u64 + width);
        let rs_snaps = take(
            lanes * snap_ints.max(u64::from(SNAP_INTS)) * 4,
            Scales::lanes(snap_ints.max(u64::from(SNAP_INTS)) * 4),
        );
        let rs_pages = take(
            lanes * u64::from(rs_page_ints) * 4,
            Scales::lanes(u64::from(rs_page_ints) * 4),
        );
        let rs_folds = take((lanes + 1) * 2 * 4, Scales::lanes_and(8, 8));
        let mask_bytes = if ragged == 0 {
            0
        } else {
            group_mask_bytes(ragged, budget.max_tokens, budget.max_lanes)
        };
        let group_masks = (take(mask_bytes, Scales::WHOLE), mask_bytes);
        // The beam head step: a group, a copy and a fault word at most a
        // lane; a list a lane a table; a page a lane's table holds plus
        // the pages a fire hands out and holds pending.
        let beam = {
            use crate::kernels_metal::runtime::beam::{
                BeamListRun, BeamRsRun, BeamStepRun, PageCopyRun, PagePlane, RsCopyRun,
            };
            let lists_cap = lanes * page_tables.len().max(1) as u64;
            let planes_cap = 1024u64;
            let pages_cap = pages + lanes * 16 + 64;
            // A set's rs entries: at most 16 rs pages a kv page (T >= S / 16);
            // none where the load buffers no rs row (`rs::page_ints` 0), as
            // its fires stage no rs page table (`rs::page_table`).
            let rs_entries_cap = if rs_page_ints == 0 { 0 } else { pages_cap * 16 };
            BeamAt {
                groups: take(
                    lanes * std::mem::size_of::<BeamStepRun>() as u64,
                    Scales::lanes(std::mem::size_of::<BeamStepRun>() as u64),
                ),
                lists: take(
                    lists_cap * std::mem::size_of::<BeamListRun>() as u64,
                    Scales::lanes(
                        page_tables.len().max(1) as u64 * std::mem::size_of::<BeamListRun>() as u64,
                    ),
                ),
                copies: take(
                    lanes * std::mem::size_of::<PageCopyRun>() as u64,
                    Scales::lanes(std::mem::size_of::<PageCopyRun>() as u64),
                ),
                planes: take(
                    planes_cap * std::mem::size_of::<PagePlane>() as u64,
                    Scales::WHOLE,
                ),
                trans: take(pages_cap * 4, Scales::lanes_and((pps + 16) * 4, 64 * 4)),
                bases: take(pages_cap * 8, Scales::lanes_and((pps + 16) * 8, 64 * 8)),
                faults: take(lanes * 4, Scales::lanes(4)),
                lanes,
                lists_cap,
                planes_cap,
                pages_cap,
                rs_runs: take(
                    lanes * std::mem::size_of::<BeamRsRun>() as u64,
                    Scales::lanes(std::mem::size_of::<BeamRsRun>() as u64),
                ),
                rs_bases: take(
                    rs_entries_cap * 4,
                    Scales::lanes_and((pps + 16) * 64, 64 * 64),
                ),
                rs_copies: take(
                    lanes * std::mem::size_of::<RsCopyRun>() as u64,
                    Scales::lanes(std::mem::size_of::<RsCopyRun>() as u64),
                ),
                rs_entries_cap,
            }
        };
        let captures = take(lanes * 16, Scales::WHOLE);
        let total = ascending(&mut laid);

        // Laid in the activation span with the fire's other staged regions
        // ([`Region::place`]); nothing of its own.
        let mut inputs = Inputs {
            store: Region::unplaced(total, Buffer::zeroed(device, 0)?),
            laid,
            rows: budget.max_tokens,
            lanes: budget.max_lanes,
            tokens,
            positions,
            rotations,
            windows,
            window_ints,
            row_valid,
            slot_ids,
            slot_of_row,
            bands: if bands.is_empty() {
                vec![1]
            } else {
                bands.to_vec()
            },
            adapter_routes,
            request_of_token,
            readout_rows,
            readout_positions,
            readout_request_of_token,
            readout_mask_enabled,
            mask_planes,
            mask_plane_bytes,
            mask_enabled,
            group_of_lane,
            packings,
            seats,
            voxels,
            clips,
            mask_stride,
            page_tables,
            patch,
            mrope,
            ends,
            marks,
            rs_replay,
            rs_ext_replay,
            rs_commit,
            rs_snaps,
            rs_pages,
            rs_folds,
            rs_page_ints,
            group_masks,
            beam,
            captures,
        };
        inputs.place();
        Ok(inputs)
    }

    /// Turns each field's index in `laid` into its place there. Every
    /// field is named, so one added is placed or the build fails.
    fn place(&mut self) {
        let Inputs {
            store: _,
            laid,
            rows: _,
            lanes: _,
            tokens,
            positions,
            rotations,
            windows,
            window_ints: _,
            row_valid,
            slot_ids,
            slot_of_row,
            bands: _,
            adapter_routes,
            request_of_token,
            readout_rows,
            readout_positions,
            readout_request_of_token,
            readout_mask_enabled,
            mask_planes,
            mask_plane_bytes: _,
            mask_enabled,
            group_of_lane,
            packings,
            seats,
            voxels,
            clips,
            mask_stride: _,
            page_tables,
            patch,
            mrope,
            ends,
            marks,
            rs_replay,
            rs_ext_replay,
            rs_commit,
            rs_snaps,
            rs_pages,
            rs_folds,
            rs_page_ints: _,
            group_masks,
            beam,
            captures,
        } = self;
        let at = |field: &mut u64| *field = laid[*field as usize].0;
        for field in [
            tokens,
            positions,
            rotations,
            windows,
            row_valid,
            slot_ids,
            slot_of_row,
            adapter_routes,
            request_of_token,
            readout_rows,
            readout_positions,
            readout_request_of_token,
            readout_mask_enabled,
            mask_planes,
            mask_enabled,
            group_of_lane,
            rs_replay,
            rs_ext_replay,
            rs_commit,
            rs_snaps,
            rs_pages,
            rs_folds,
            &mut group_masks.0,
            captures,
        ] {
            at(field);
        }
        for PackingAt {
            group_indptr,
            lane_indptr,
            lane_bounds,
            permutation,
        } in packings
        {
            for field in [group_indptr, lane_indptr, lane_bounds, permutation] {
                at(field);
            }
        }
        for SeatAt {
            seat: _,
            at: field,
            bytes: _,
        } in seats
        {
            at(field);
        }
        if let Some(VoxelAt {
            grid,
            adapters,
            token_grid,
            slots,
            seat: _,
        }) = voxels
        {
            for field in [grid, adapters, token_grid, slots] {
                at(field);
            }
        }
        for (field, _) in clips {
            at(field);
        }
        for TableAt {
            indptr,
            indices,
            last_page_len,
            kv_len,
            write_page,
            write_offset,
        } in page_tables
        {
            for field in [
                indptr,
                indices,
                last_page_len,
                kv_len,
                write_page,
                write_offset,
            ] {
                at(field);
            }
        }
        if let Some(PatchAt {
            payload,
            segments,
            routes,
            positions,
            grids,
            places,
            runs,
            seat: _,
        }) = patch
        {
            for field in [payload, segments, routes, positions, grids, places, runs] {
                at(field);
            }
        }
        for field in [mrope, ends, marks].into_iter().flatten() {
            at(field);
        }
        let BeamAt {
            groups,
            lists,
            copies,
            planes,
            trans,
            bases,
            faults,
            lanes: _,
            lists_cap: _,
            planes_cap: _,
            pages_cap: _,
            rs_runs,
            rs_bases,
            rs_copies,
            rs_entries_cap: _,
        } = beam;
        for field in [
            groups, lists, copies, planes, trans, bases, faults, rs_runs, rs_bases, rs_copies,
        ] {
            at(field);
        }
    }

    /// A fire's group masks, each group's bits at an offset of its own: a
    /// table of `lanes` groups at most, as the group bounds beside it, one
    /// past the fire's last group empty as theirs is.
    pub fn stage_group_masks(
        &mut self,
        lanes: u32,
        handles: &crate::device::Handles,
        masks: &[(
            poem_ir::Selection,
            poem_ir::Selection,
            poem_exec::fire::GroupMask,
        )],
    ) -> Result<Vec<GroupMaskHandles>> {
        if masks.is_empty() {
            return Ok(Vec::new());
        }
        let mut image: Vec<u8> = Vec::new();
        let mut placed = Vec::with_capacity(masks.len());
        let mut scratch: Vec<i32> = Vec::new();
        for (_, _, mask) in masks {
            let indptr = image.len() as u64;
            csr(&mut scratch, &mask.indptr, lanes + 1);
            image.extend_from_slice(bytes_of(&scratch));
            image.resize((image.len() as u64).next_multiple_of(ALIGN) as usize, 0);
            let bits = image.len() as u64;
            image.extend_from_slice(&mask.bits);
            image.resize((image.len() as u64).next_multiple_of(ALIGN) as usize, 0);
            placed.push((indptr, bits));
        }
        let (base, have) = self.group_masks;
        if image.len() as u64 > have {
            return Err(Fault::Ceiling {
                what: "bytes of the group masks sized at the load",
                need: image.len() as u64,
                have,
            });
        }
        self.store.write(base, &image)?;
        let buffer = self.store.view();
        masks
            .iter()
            .zip(placed)
            .map(|((q, kv, mask), (indptr, bits))| {
                let bytes = mask.bits.len().max(1) as u64;
                Ok(GroupMaskHandles {
                    q: *q,
                    kv: *kv,
                    bits: Tensor::new(
                        handles.bind(buffer, self.store.at(base + bits), bytes)?,
                        u32::try_from(bytes).unwrap_or(u32::MAX),
                        1,
                        Dtype::U8,
                    ),
                    indptr: i32s(handles, buffer, self.store.at(base + indptr), lanes + 1)?,
                })
            })
            .collect()
    }

    #[must_use]
    pub fn input_seat(&self, id: u32) -> Option<(&Buffer, u64)> {
        self.seats
            .iter()
            .find(|at| at.seat.id == id)
            .map(|at| (self.store.view(), self.store.at(at.at)))
    }

    #[must_use]
    /// Where the voxel input at `index` of their order lies.
    pub fn voxel_payload(&self, index: usize) -> Option<(&Buffer, u64)> {
        (self.clips.get(index)).map(|(at, _)| (self.store.view(), self.store.at(*at)))
    }

    #[must_use]
    pub fn patch_element(&self) -> Option<Dtype> {
        self.patch.map(|at| at.seat.dtype)
    }

    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.store.bytes()
    }

    /// The store, laid in the span ([`Region::place`]).
    /// The token rows' seat: the buffer and its byte offset.
    #[must_use]
    pub fn tokens_seat(&self) -> (&Buffer, u64) {
        (self.store.view(), self.store.at(self.tokens))
    }

    /// Where the staged rotations (each row's RoPE position) lie.
    pub fn rotations_seat(&self) -> (&Buffer, u64) {
        (self.store.view(), self.store.at(self.rotations))
    }

    pub fn store_mut(&mut self) -> &mut Region {
        &mut self.store
    }

    /// What a fire of `rows` token rows over `lanes` lanes stages and its
    /// kernels read of these regions: each field's bytes those rows and
    /// lanes take, from its start, in the span's buffer, of the mask
    /// plane the `mask` bytes it stages (its rows at its own keys' stride,
    /// [`crate::mask::stage`]) and of each voxel input its rows in `voxels`,
    /// by their order. Only these are mapped for it
    /// ([`crate::store::Pools::touch`]): a write past them finds no host run
    /// and is refused by name.
    #[must_use]
    pub fn touched(&self, rows: u32, lanes: u32, mask: u64, voxels: &[u32]) -> Vec<(u64, u64)> {
        let (rows, lanes) = (u64::from(rows), u64::from(lanes));
        self.laid
            .iter()
            .map(|&(at, bytes, scales)| {
                let taken = if at == self.mask_planes {
                    mask
                } else if let Some(k) = self.clips.iter().position(|&(clip, _)| clip == at) {
                    let rows = voxels.get(k).copied().unwrap_or(0);
                    u64::from(rows) * self.clips[k].1.row_bytes
                } else {
                    scales.of(rows, lanes)
                };
                (self.store.at(at), bytes.min(taken))
            })
            .filter(|&(_, bytes)| bytes > 0)
            .collect()
    }

    pub fn write(&mut self, handles: &crate::device::Handles, fire: &Fire<'_>) -> Result<Handles> {
        let rows = fire.tokens.len() as u32;
        let width = self.bands.iter().sum::<u32>().max(1);
        let lanes = fire.slot_ids.len() as u32 / width;
        for (what, need, have) in [
            (
                "token rows a fire stages in its rung's regions",
                rows,
                self.rows,
            ),
            (
                "lanes a fire stages in its rung's regions",
                lanes,
                self.lanes,
            ),
        ] {
            if need > have {
                return Err(Fault::Ceiling {
                    what,
                    need: u64::from(need),
                    have: u64::from(have),
                });
            }
        }

        let valid = vec![1u8; rows as usize];

        self.store.write(self.tokens, bytes_of(fire.tokens))?;
        self.store.write(self.positions, bytes_of(fire.positions))?;
        self.store.write(self.rotations, bytes_of(fire.rotations))?;
        if fire.windows.len() as u64 > self.window_ints {
            return Err(Fault::Ceiling {
                what: "packed window boundaries",
                need: fire.windows.len() as u64,
                have: self.window_ints,
            });
        }
        self.store.write(self.windows, bytes_of(fire.windows))?;
        self.store.write(self.row_valid, &valid)?;
        self.store.write(self.slot_ids, bytes_of(fire.slot_ids))?;
        self.store
            .write(self.request_of_token, bytes_of(fire.request_of_token))?;
        if fire.readout_rows.len() > rows as usize {
            return Err(Fault::Ceiling {
                what: "readout rows in one fire",
                need: fire.readout_rows.len() as u64,
                have: u64::from(rows),
            });
        }
        self.store
            .write(self.readout_rows, bytes_of(fire.readout_rows))?;
        let enabled = fire.mask.map(|staged| staged.words.as_slice());
        let mut readout_positions = Vec::with_capacity(fire.readout_rows.len());
        let mut readout_request_of_token = Vec::with_capacity(fire.readout_rows.len());
        let mut readout_mask_enabled = Vec::with_capacity(fire.readout_rows.len());
        for &row in fire.readout_rows {
            let at = usize::try_from(row)
                .ok()
                .filter(|&at| at < rows as usize)
                .ok_or(Fault::Ceiling {
                    what: "a readout row inside the fire's tokens",
                    need: u64::try_from(row).unwrap_or(u64::MAX).saturating_add(1),
                    have: u64::from(rows),
                })?;
            readout_positions.push(fire.positions[at]);
            readout_request_of_token.push(fire.request_of_token[at]);
            readout_mask_enabled.push(
                enabled
                    .and_then(|flags| flags.get(at))
                    .copied()
                    .unwrap_or(0),
            );
        }
        self.store
            .write(self.readout_positions, bytes_of(&readout_positions))?;
        self.store.write(
            self.readout_request_of_token,
            bytes_of(&readout_request_of_token),
        )?;
        self.store
            .write(self.readout_mask_enabled, words_of(&readout_mask_enabled))?;
        self.store
            .write(self.slot_of_row, bytes_of(fire.slot_of_row))?;
        let rs_tables = match (fire.rs_replay, fire.rs_commit) {
            (Some(replay), Some(commit)) => {
                if replay.len() != lanes as usize
                    || commit.len() != lanes as usize
                    || fire
                        .rs_ext_replay
                        .is_some_and(|ext| ext.len() != lanes as usize)
                {
                    return Err(Fault::Ceiling {
                        what: "recurrent seat tables, one entry per lane",
                        need: replay.len().max(commit.len()) as u64,
                        have: u64::from(lanes),
                    });
                }
                self.store.write(self.rs_replay, bytes_of(replay))?;
                self.store.write(
                    self.rs_ext_replay,
                    bytes_of(fire.rs_ext_replay.unwrap_or(replay)),
                )?;
                self.store.write(self.rs_commit, bytes_of(commit))?;
                true
            }
            _ => false,
        };
        if let Some(snaps) = fire.rs_snaps {
            let per_lane: u32 = self
                .bands
                .iter()
                .map(|&w| crate::kernels_metal::ssm::RS_SNAPSHOTS * (1 + w))
                .sum();
            if snaps.len() != lanes as usize * per_lane as usize {
                return Err(Fault::Ceiling {
                    what: "recurrent snapshot tables, one row per lane",
                    need: snaps.len() as u64,
                    have: u64::from(lanes) * u64::from(per_lane),
                });
            }
            self.store.write(self.rs_snaps, bytes_of(snaps))?;
        }
        if let Some(pages) = fire.rs_pages {
            if pages.len() != lanes as usize * self.rs_page_ints as usize {
                return Err(Fault::Ceiling {
                    what: "recurrent buffer page tables, one row per lane",
                    need: pages.len() as u64,
                    have: u64::from(lanes) * u64::from(self.rs_page_ints),
                });
            }
            self.store.write(self.rs_pages, bytes_of(pages))?;
        }
        if fire.rs_folds.len() > lanes as usize * 2 || !fire.rs_folds.len().is_multiple_of(2) {
            return Err(Fault::Ceiling {
                what: "beam group folds, a pair a group and at most a group a lane",
                need: fire.rs_folds.len() as u64,
                have: u64::from(lanes) * 2,
            });
        }
        if !fire.rs_folds.is_empty() {
            // The folding groups, then the entry of no rows that ends them.
            let mut table = fire.rs_folds.to_vec();
            table.extend([0, 0]);
            self.store.write(self.rs_folds, bytes_of(&table))?;
        }

        let adapter_routes = match fire.adapter_routes {
            None => None,
            Some(routes) => {
                self.store.write(self.adapter_routes, bytes_of(routes))?;
                Some(routes.len() as u32)
            }
        };

        let stride = fire.mask.map_or(0, |staged| staged.stride);
        // A fire of no mask binds a byte a row nothing reads, so a window cuts
        // it as it does one of a mask.
        let mask_row = crate::mask::row_bytes(stride).max(1);
        if u64::from(stride) > u64::from(self.mask_stride) {
            return Err(Fault::Ceiling {
                what: "key positions in one mask row",
                need: u64::from(stride),
                have: u64::from(self.mask_stride),
            });
        }
        match fire.mask {
            None => {
                self.store
                    .zero_span(self.mask_enabled, u64::from(rows) * 4)?;
            }
            Some(staged) => {
                if staged.bytes.len() as u64 > self.mask_plane_bytes {
                    return Err(Fault::Ceiling {
                        what: "mask plane bytes",
                        need: staged.bytes.len() as u64,
                        have: self.mask_plane_bytes,
                    });
                }
                self.store.write(self.mask_planes, &staged.bytes)?;
                self.store
                    .write(self.mask_enabled, words_of(&staged.words))?;
            }
        }

        let patches = match (fire.patches, self.patch) {
            (None, _) => None,
            (Some(_), None) => {
                return Err(Fault::Ceiling {
                    what: "patch rows against a load that reserved none",
                    need: 1,
                    have: 0,
                });
            }
            (Some(staged), Some(at)) => {
                let seat = at.seat;
                let rows = (staged.payload.len() as u64)
                    .checked_div(seat.row_bytes)
                    .unwrap_or(0);
                for (what, have, ceiling) in [
                    (
                        "patch payload bytes",
                        staged.payload.len() as u64,
                        seat.rows * seat.row_bytes,
                    ),
                    (
                        "patch segments",
                        staged.segments.len() as u64,
                        seat.images + 1,
                    ),
                    ("patch routes", staged.routes.len() as u64, seat.rows),
                    (
                        "patch positions",
                        staged.positions.len() as u64,
                        seat.rows * AXES,
                    ),
                    ("image grids", staged.grids.len() as u64, seat.images * AXES),
                    (
                        "patch places",
                        staged.places.len() as u64,
                        seat.rows * PLACE,
                    ),
                    ("run segments", staged.runs.len() as u64, seat.images + 1),
                ] {
                    if have > ceiling {
                        return Err(Fault::Ceiling {
                            what,
                            need: have,
                            have: ceiling,
                        });
                    }
                }
                self.store.write(at.payload, staged.payload)?;
                self.store.write(at.segments, bytes_of(staged.segments))?;
                self.store.write(at.routes, bytes_of(staged.routes))?;
                self.store.write(at.positions, bytes_of(staged.positions))?;
                self.store.write(at.grids, bytes_of(staged.grids))?;
                self.store.write(at.places, bytes_of(staged.places))?;
                self.store.write(at.runs, bytes_of(staged.runs))?;
                let rows32 = u32::try_from(rows).unwrap_or(u32::MAX);
                let element = poem_compiler::arena::elem_bytes(seat.dtype).unwrap_or(1);
                let width = u32::try_from(seat.row_bytes.checked_div(element).unwrap_or(0))
                    .unwrap_or(u32::MAX);
                Some(PatchHandles {
                    patches: Tensor::new(
                        handles.bind(
                            self.store.view(),
                            self.store.at(at.payload),
                            staged.payload.len() as u64,
                        )?,
                        rows32,
                        width,
                        seat.dtype,
                    ),
                    segments: i32s(
                        handles,
                        self.store.view(),
                        self.store.at(at.segments),
                        staged.segments.len() as u32,
                    )?,
                    routes: i32s(
                        handles,
                        self.store.view(),
                        self.store.at(at.routes),
                        staged.routes.len() as u32,
                    )?,
                    positions: Tensor::new(
                        handles.bind(
                            self.store.view(),
                            self.store.at(at.positions),
                            staged.positions.len() as u64 * 4,
                        )?,
                        rows32,
                        AXES as u32,
                        Dtype::I32,
                    ),
                    grids: Tensor::new(
                        handles.bind(
                            self.store.view(),
                            self.store.at(at.grids),
                            staged.grids.len() as u64 * 4,
                        )?,
                        staged.grids.len() as u32 / AXES as u32,
                        AXES as u32,
                        Dtype::I32,
                    ),
                    places: Tensor::new(
                        handles.bind(
                            self.store.view(),
                            self.store.at(at.places),
                            staged.places.len() as u64 * 4,
                        )?,
                        staged.places.len() as u32 / PLACE as u32,
                        PLACE as u32,
                        Dtype::I32,
                    ),
                    runs: i32s(
                        handles,
                        self.store.view(),
                        self.store.at(at.runs),
                        staged.runs.len() as u32,
                    )?,
                })
            }
        };

        // A column of one i32 a token row, where the fire states it.
        let mut row_column = |what, stated: Option<&[i32]>, at: Option<u64>| {
            let (Some(stated), Some(at)) = (stated, at) else {
                return Ok(None);
            };
            if stated.len() as u64 > u64::from(rows) {
                return Err(Fault::Ceiling {
                    what,
                    need: stated.len() as u64,
                    have: u64::from(rows),
                });
            }
            self.store.write(at, bytes_of(stated))?;
            let (view, at) = (self.store.view(), self.store.at(at));
            i32s(handles, view, at, stated.len() as u32).map(Some)
        };
        let picture_ends = row_column("picture ends", fire.picture_ends, self.ends)?;
        let image_marks = row_column("image marks", fire.image_marks, self.marks)?;

        let mrope_positions = match (fire.mrope_positions, self.mrope) {
            (None, _) | (_, None) => None,
            (Some(triples), Some(at)) => {
                if triples.len() as u64 > u64::from(rows) * AXES {
                    return Err(Fault::Ceiling {
                        what: "trunk rotation triples",
                        need: triples.len() as u64,
                        have: u64::from(rows) * AXES,
                    });
                }
                self.store.write(at, bytes_of(triples))?;
                Some(Tensor::new(
                    handles.bind(
                        self.store.view(),
                        self.store.at(at),
                        triples.len() as u64 * 4,
                    )?,
                    triples.len() as u32 / AXES as u32,
                    AXES as u32,
                    Dtype::I32,
                ))
            }
        };

        let group_of_lane = if self.packings.is_empty() {
            None
        } else {
            if fire.group_of_lane.len() as u32 > lanes {
                return Err(Fault::Ceiling {
                    what: "group-of-lane entries",
                    need: fire.group_of_lane.len() as u64,
                    have: u64::from(lanes),
                });
            }
            self.store
                .write(self.group_of_lane, bytes_of(fire.group_of_lane))?;
            Some(i32s(
                handles,
                self.store.view(),
                self.store.at(self.group_of_lane),
                lanes,
            )?)
        };
        if fire.packings.len() != self.packings.len() {
            return Err(Fault::Ceiling {
                what: "packing tables against the selections this load carved",
                need: fire.packings.len() as u64,
                have: self.packings.len() as u64,
            });
        }
        let mut packings = Vec::with_capacity(self.packings.len());
        let mut scratch: Vec<i32> = Vec::new();
        for (at, staged) in self.packings.iter().zip(fire.packings) {
            for (what, have, ceiling) in [
                (
                    "group indptr entries",
                    staged.group_indptr.len() as u64,
                    u64::from(lanes) + 1,
                ),
                (
                    "lane indptr entries",
                    staged.lane_indptr.len() as u64,
                    u64::from(lanes) + 1,
                ),
                (
                    "lane bounds by seat",
                    staged.lane_bounds.len() as u64,
                    u64::from(lanes),
                ),
                (
                    "packed row permutation",
                    staged.permutation.len() as u64,
                    u64::from(rows),
                ),
            ] {
                if have > ceiling {
                    return Err(Fault::Ceiling {
                        what,
                        need: have,
                        have: ceiling,
                    });
                }
            }
            csr(&mut scratch, staged.group_indptr, lanes + 1);
            self.store.write(at.group_indptr, bytes_of(&scratch))?;
            csr(&mut scratch, staged.lane_indptr, lanes + 1);
            self.store.write(at.lane_indptr, bytes_of(&scratch))?;
            scratch.clear();
            scratch.extend_from_slice(staged.lane_bounds.as_flattened());
            scratch.resize(lanes as usize * 2, 0);
            self.store.write(at.lane_bounds, bytes_of(&scratch))?;
            rows_table(&mut scratch, staged.permutation, rows);
            self.store.write(at.permutation, bytes_of(&scratch))?;
            packings.push(PackingHandles {
                group_indptr: i32s(
                    handles,
                    self.store.view(),
                    self.store.at(at.group_indptr),
                    lanes + 1,
                )?,
                lane_indptr: i32s(
                    handles,
                    self.store.view(),
                    self.store.at(at.lane_indptr),
                    lanes + 1,
                )?,
                lane_bounds: Tensor::new(
                    handles.bind(
                        self.store.view(),
                        self.store.at(at.lane_bounds),
                        u64::from(lanes) * 8,
                    )?,
                    lanes,
                    2,
                    Dtype::I32,
                ),
                permutation: i32s(
                    handles,
                    self.store.view(),
                    self.store.at(at.permutation),
                    rows,
                )?,
            });
        }

        let mut inputs = Vec::with_capacity(self.seats.len());
        for at in &self.seats {
            let seat = at.seat;
            let carved = if seat.per_lane() { lanes } else { rows };
            inputs.push((
                seat.id,
                Tensor::new(
                    handles.bind(self.store.view(), self.store.at(at.at), at.bytes)?,
                    carved,
                    seat.width,
                    seat.dtype,
                ),
            ));
        }

        let voxels = match (fire.voxels, self.voxels) {
            (None, _) => None,
            (Some(_), None) => {
                return Err(Fault::Ceiling {
                    what: "voxel rows against a load that reserved none",
                    need: 1,
                    have: 0,
                });
            }
            (Some(staged), Some(at)) => {
                let seat = at.seat;
                let clips = (staged.grid.len() / 4) as u64;
                for (what, have, ceiling) in [
                    ("voxel clips", clips, seat.clips),
                    (
                        "voxel inputs",
                        staged.inputs.len().max(staged.payloads.len()) as u64,
                        self.clips.len() as u64,
                    ),
                    ("voxel clip adapters", staged.adapters.len() as u64, clips),
                    (
                        "voxel token grid",
                        (staged.token_grid.len() / 4) as u64,
                        if seat.token_patch.is_some() {
                            seat.clips
                        } else {
                            0
                        },
                    ),
                    (
                        "voxel clip slots",
                        staged.slots.len() as u64,
                        clips * u64::from(self.bands.iter().sum::<u32>()),
                    ),
                ] {
                    if have > ceiling {
                        return Err(Fault::Ceiling {
                            what,
                            need: have,
                            have: ceiling,
                        });
                    }
                }
                self.store.write(at.grid, bytes_of(staged.grid))?;
                self.store.write(at.slots, bytes_of(staged.slots))?;
                self.store.write(at.adapters, bytes_of(staged.adapters))?;
                if !staged.token_grid.is_empty() {
                    self.store
                        .write(at.token_grid, bytes_of(staged.token_grid))?;
                }
                let clips32 = u32::try_from(clips).unwrap_or(u32::MAX);
                let mut payloads = Vec::with_capacity(staged.inputs.len());
                for (k, (&id, &(first, clip))) in staged.inputs.iter().zip(&self.clips).enumerate()
                {
                    if let Some(payload) = staged.payloads.get(k).filter(|p| !p.is_empty()) {
                        if payload.len() as u64 > clip.bytes() {
                            return Err(Fault::Ceiling {
                                what: "voxel payload bytes",
                                need: payload.len() as u64,
                                have: clip.bytes(),
                            });
                        }
                        self.store.write(first, payload)?;
                    }
                    payloads.push((
                        id,
                        Tensor::new(
                            handles.bind(self.store.view(), self.store.at(first), clip.bytes())?,
                            u32::try_from(clip.rows).unwrap_or(u32::MAX),
                            // Its bytes: read at its own width and element.
                            u32::try_from(clip.row_bytes).unwrap_or(u32::MAX),
                            Dtype::U8,
                        ),
                    ));
                }
                Some(VoxelHandles {
                    payloads,
                    grid: Tensor::new(
                        handles.bind(self.store.view(), self.store.at(at.grid), clips * 4 * 4)?,
                        clips32,
                        4,
                        Dtype::I32,
                    ),
                    adapters: if staged.adapters.is_empty() {
                        None
                    } else {
                        Some(i32s(
                            handles,
                            self.store.view(),
                            self.store.at(at.adapters),
                            clips32,
                        )?)
                    },
                    token_grid: seat.token_patch.is_some().then(|| {
                        Tensor::new(
                            handles
                                .bind(
                                    self.store.view(),
                                    self.store.at(at.token_grid),
                                    clips * 4 * 4,
                                )
                                .expect("a handle"),
                            clips32,
                            4,
                            Dtype::I32,
                        )
                    }),
                    slots: bands(
                        handles,
                        self.store.view(),
                        self.store.at(at.slots),
                        &self.bands,
                        clips32,
                    )?,
                })
            }
        };

        let mut page_tables = Vec::with_capacity(self.page_tables.len());
        for (at, geometry) in self.page_tables.iter().zip(fire.page_tables) {
            self.store.write(at.indptr, bytes_of(&geometry.indptr))?;
            let staged = self.laid.iter().filter(|field| field.0 == at.indices);
            geometry.fits(staged.map(|field| field.1 / 4).max().unwrap_or(0))?;
            self.store.write(at.indices, bytes_of(&geometry.indices))?;
            self.store
                .write(at.last_page_len, bytes_of(&geometry.last_page_len))?;
            self.store.write(at.kv_len, bytes_of(&geometry.kv_len))?;
            self.store
                .write(at.write_page, bytes_of(&geometry.write_page))?;
            self.store
                .write(at.write_offset, bytes_of(&geometry.write_offset))?;
            page_tables.push(TableHandles {
                indptr: i32s(
                    handles,
                    self.store.view(),
                    self.store.at(at.indptr),
                    lanes + 1,
                )?,
                indices: i32s(
                    handles,
                    self.store.view(),
                    self.store.at(at.indices),
                    geometry.indices.len() as u32,
                )?,
                last_page_len: i32s(
                    handles,
                    self.store.view(),
                    self.store.at(at.last_page_len),
                    lanes,
                )?,
                kv_len: i32s(handles, self.store.view(), self.store.at(at.kv_len), lanes)?,
                write_page: u32s(
                    handles,
                    self.store.view(),
                    self.store.at(at.write_page),
                    rows,
                )?,
                write_offset: u32s(
                    handles,
                    self.store.view(),
                    self.store.at(at.write_offset),
                    rows,
                )?,
            });
        }

        Ok(Handles {
            tokens: i32s(handles, self.store.view(), self.store.at(self.tokens), rows)?,
            positions: i32s(
                handles,
                self.store.view(),
                self.store.at(self.positions),
                rows,
            )?,
            rotations: i32s(
                handles,
                self.store.view(),
                self.store.at(self.rotations),
                rows,
            )?,
            windows: handles.bind(
                self.store.view(),
                self.store.at(self.windows),
                fire.windows.len() as u64 * 4,
            )?,
            page_tables,
            slot_ids: i32s(
                handles,
                self.store.view(),
                self.store.at(self.slot_ids),
                lanes,
            )?,
            slot_of_row: i32s(
                handles,
                self.store.view(),
                self.store.at(self.slot_of_row),
                rows,
            )?,
            lane_bands: bands(
                handles,
                self.store.view(),
                self.store.at(self.slot_ids),
                &self.bands,
                lanes,
            )?,
            row_bands: bands(
                handles,
                self.store.view(),
                self.store.at(self.slot_of_row),
                &self.bands,
                rows,
            )?,
            adapter_routes: match adapter_routes {
                None => None,
                Some(rows) => Some(i32s(
                    handles,
                    self.store.view(),
                    self.store.at(self.adapter_routes),
                    rows,
                )?),
            },
            row_valid: Tensor::new(
                handles.bind(
                    self.store.view(),
                    self.store.at(self.row_valid),
                    u64::from(rows),
                )?,
                rows,
                1,
                Dtype::U8,
            ),
            request_of_token: i32s(
                handles,
                self.store.view(),
                self.store.at(self.request_of_token),
                rows,
            )?,
            readout_rows: i32s(
                handles,
                self.store.view(),
                self.store.at(self.readout_rows),
                fire.readout_rows.len() as u32,
            )?,
            readout_positions: i32s(
                handles,
                self.store.view(),
                self.store.at(self.readout_positions),
                fire.readout_rows.len() as u32,
            )?,
            readout_request_of_token: i32s(
                handles,
                self.store.view(),
                self.store.at(self.readout_request_of_token),
                fire.readout_rows.len() as u32,
            )?,
            readout_mask_enabled: Tensor::new(
                handles.bind(
                    self.store.view(),
                    self.store.at(self.readout_mask_enabled),
                    fire.readout_rows.len() as u64 * 4,
                )?,
                fire.readout_rows.len() as u32,
                1,
                Dtype::U32,
            ),
            group_of_lane,
            packings,
            inputs,
            voxels,
            mask: Tensor::new(
                handles.bind(
                    self.store.view(),
                    self.store.at(self.mask_planes),
                    u64::from(rows) * mask_row,
                )?,
                rows,
                u32::try_from(mask_row).unwrap_or(u32::MAX),
                Dtype::U8,
            ),
            mask_enabled: Tensor::new(
                handles.bind(
                    self.store.view(),
                    self.store.at(self.mask_enabled),
                    u64::from(rows) * 4,
                )?,
                rows,
                1,
                Dtype::U32,
            ),
            mask_stride: stride,
            patches,
            mrope_positions,
            picture_ends,
            image_marks,
            rs_replay: if rs_tables {
                Some(i32s(
                    handles,
                    self.store.view(),
                    self.store.at(self.rs_replay),
                    lanes,
                )?)
            } else {
                None
            },
            rs_ext_replay: if rs_tables {
                Some(i32s(
                    handles,
                    self.store.view(),
                    self.store.at(self.rs_ext_replay),
                    lanes,
                )?)
            } else {
                None
            },
            rs_commit: if rs_tables {
                Some(i32s(
                    handles,
                    self.store.view(),
                    self.store.at(self.rs_commit),
                    lanes,
                )?)
            } else {
                None
            },
            rs_snap_bands: match fire.rs_snaps {
                Some(snaps) => {
                    let max = crate::kernels_metal::ssm::RS_SNAPSHOTS;
                    let per_lane: u32 = self.bands.iter().map(|&w| max * (1 + w)).sum();
                    let lanes = snaps.len() as u32 / per_lane.max(1);
                    let mut at = self.rs_snaps;
                    self.bands
                        .iter()
                        .map(|&w| {
                            let ints = lanes * max * (1 + w);
                            let buf = handles.bind(
                                self.store.view(),
                                self.store.at(at),
                                u64::from(ints.max(1)) * 4,
                            )?;
                            at += u64::from(ints) * 4;
                            Ok(Tensor::new(buf, ints.max(1), 1, Dtype::I32))
                        })
                        .collect::<Result<Vec<_>>>()?
                }
                None => Vec::new(),
            },
            rs_snaps: match fire.rs_snaps {
                Some(snaps) => Some(i32s(
                    handles,
                    self.store.view(),
                    self.store.at(self.rs_snaps),
                    snaps.len() as u32,
                )?),
                None => None,
            },
            rs_pages: match fire.rs_pages {
                Some(pages) => Some(i32s(
                    handles,
                    self.store.view(),
                    self.store.at(self.rs_pages),
                    pages.len() as u32,
                )?),
                None => None,
            },
            rs_folds: if fire.rs_folds.is_empty() {
                None
            } else {
                Some((
                    i32s(
                        handles,
                        self.store.view(),
                        self.store.at(self.rs_folds),
                        fire.rs_folds.len() as u32 + 2,
                    )?,
                    fire.rs_folds.len() as u32 / 2,
                ))
            },
        })
    }

    #[must_use]
    pub fn seats(
        &self,
        _handles: &crate::device::Handles,
        views: &Handles,
        pages: u32,
        rows: u32,
        lanes: u32,
    ) -> crate::store::Seats {
        crate::store::Seats {
            lanes,
            rows,
            pages,
            page_tables: views
                .page_tables
                .iter()
                .map(|table| TableSeat {
                    page_indptr: table.indptr,
                    page_indices: table.indices,
                    last_page_lens: table.last_page_len,
                    row_valid: views.row_valid,
                })
                .collect(),
            slot_ids: views.slot_ids,
            slot_of_row: views.slot_of_row,
            lane_bands: views.lane_bands.clone(),
            row_bands: views.row_bands.clone(),
        }
    }
}

/// The ints of one lane's row in the snapshot table: its rows, then its slots.
const SNAP_INTS: u32 = 2 * crate::kernels_metal::ssm::RS_SNAPSHOTS;

fn csr(into: &mut Vec<i32>, staged: &[i32], ceiling: u32) {
    into.clear();
    into.extend_from_slice(staged);
    let last = into.last().copied().unwrap_or(0);
    into.resize(ceiling as usize, last);
}

fn rows_table(into: &mut Vec<i32>, staged: &[i32], rows: u32) {
    into.clear();
    into.extend_from_slice(staged);
    into.resize(rows as usize, -1);
}

fn i32s(handles: &crate::device::Handles, store: &Buffer, at: u64, rows: u32) -> Result<Tensor> {
    let buf = handles.bind(store, at, u64::from(rows) * 4)?;
    Ok(Tensor::new(buf, rows, 1, Dtype::I32))
}

/// Each band's table, `[count, width]` ints one after another from `at`.
fn bands(
    handles: &crate::device::Handles,
    store: &Buffer,
    mut at: u64,
    widths: &[u32],
    count: u32,
) -> Result<Vec<Tensor>> {
    widths
        .iter()
        .map(|&width| {
            let bytes = u64::from(count) * u64::from(width) * 4;
            let buf = handles.bind(store, at, bytes.max(4))?;
            at += bytes;
            Ok(Tensor::new(buf, count, width, Dtype::I32))
        })
        .collect()
}

fn u32s(handles: &crate::device::Handles, store: &Buffer, at: u64, rows: u32) -> Result<Tensor> {
    let buf = handles.bind(store, at, u64::from(rows) * 4)?;
    Ok(Tensor::new(buf, rows, 1, Dtype::U32))
}

fn words_of(values: &[u32]) -> &[u8] {
    // SAFETY: `u32` is `Copy` with no padding/niche; all bytes are init and
    // readable as `u8`.
    unsafe {
        core::slice::from_raw_parts(values.as_ptr().cast::<u8>(), core::mem::size_of_val(values))
    }
}

fn bytes_of(values: &[i32]) -> &[u8] {
    // SAFETY: `i32` is `Copy` with no padding/niche; all bytes are init and
    // readable as `u8`.
    unsafe {
        core::slice::from_raw_parts(values.as_ptr().cast::<u8>(), core::mem::size_of_val(values))
    }
}

#[cfg(all(test, target_vendor = "apple"))]
mod rung_tests {
    use super::{Fire, Inputs};
    use crate::device::{Context, Handles};
    use crate::error::Fault;
    use crate::store::kv::Paging;
    use poem_compiler::Budget;

    /// A one-row fire on the widest rung of a long-context MoE load stages
    /// a few bytes of each field, and only the span's heaps under them are
    /// mapped: the fields a heap or smaller share the first heaps, and each
    /// larger field past the first adds the one its prefix starts in. Laid
    /// in name order, small fields sat past large ones, a heap past each.
    #[test]
    fn a_one_row_fire_stages_into_the_fewest_heaps() {
        use crate::device::elastic::CHUNK;
        let device = Context::bind().expect("a Metal 4 device");
        // Qwen3.6-35B-A3B's widest rung at its 262,144-token context.
        let budget = Budget {
            max_lanes: 512,
            max_tokens: 8192,
            buckets: vec![8192],
            readouts_per_lane: 1,
            lane_readouts: 0,
        };
        let paging = Paging::of(16, 262_144, 512, 1 << 20).expect("paging");
        let inputs = Inputs::reserve(
            &device,
            &budget,
            paging,
            1,
            1,
            0,
            None,
            None,
            &[],
            true,
            false,
            false,
            &[],
            0,
            &[1],
            paging.pages_per_slot,
            0,
            262_145,
        )
        .expect("a rung's regions");
        let heaps = |ranges: &[(u64, u64)]| {
            let mut heaps: Vec<u64> = ranges
                .iter()
                .filter(|&&(_, bytes)| bytes > 0)
                .flat_map(|&(at, bytes)| at / CHUNK..=(at + bytes - 1) / CHUNK)
                .collect();
            heaps.sort_unstable();
            heaps.dedup();
            heaps.len() as u64
        };
        let mask = crate::mask::row_bytes(inputs.mask_stride);
        let touched = heaps(&inputs.touched(1, 1, mask, &[]));
        let small: u64 = inputs
            .laid
            .iter()
            .filter(|field| field.1 < CHUNK)
            .map(|field| field.1.next_multiple_of(super::ALIGN))
            .sum();
        let large = inputs.laid.iter().filter(|field| field.1 >= CHUNK).count() as u64;
        assert!(large > 1, "the rung lays fields past a heap");
        // The smallest large field starts where the small ones end, in
        // their last heap; each larger one's prefix adds its own.
        assert!(
            touched < small.div_ceil(CHUNK) + large,
            "a one-row fire touches {touched} heaps; its small fields take {} and the {large} \
             large fields' prefixes one each past the first",
            small.div_ceil(CHUNK)
        );
    }

    /// A fire wider than the rung its regions were laid for is refused
    /// before a byte is staged. Staged, its rows ran on into the next
    /// region: the kv write table into its offsets, read as page ids 0..15,
    /// and the append wrote kv rows over the engine's tables run and the
    /// instances' status words.
    #[test]
    fn a_fire_wider_than_its_rung_is_refused_before_it_is_staged() {
        let device = Context::bind().expect("a Metal 4 device");
        let budget = Budget {
            max_lanes: 4,
            max_tokens: 4,
            buckets: vec![4],
            readouts_per_lane: 1,
            lane_readouts: 0,
        };
        let paging = Paging::of(16, 64, 4, 1).expect("paging");
        let mut inputs = Inputs::reserve(
            &device,
            &budget,
            paging,
            1,
            1,
            0,
            None,
            None,
            &[],
            false,
            true,
            true,
            &[],
            0,
            &[1],
            4,
            0,
            0,
        )
        .expect("a rung's regions");
        let wide = [0i32; 5];
        let lane = [0i32; 1];
        let fire = Fire {
            tokens: &wide,
            positions: &wide,
            rotations: &wide,
            windows: &[],
            slot_ids: &lane,
            slot_of_row: &wide,
            adapter_routes: None,
            request_of_token: &wide,
            readout_rows: &lane,
            page_tables: &[],
            mask: None,
            patches: None,
            voxels: None,
            mrope_positions: None,
            picture_ends: None,
            image_marks: None,
            rs_replay: None,
            rs_ext_replay: None,
            rs_commit: None,
            rs_snaps: None,
            rs_pages: None,
            rs_folds: &[],
            group_of_lane: &lane,
            packings: &[],
        };
        let refused = inputs.write(&Handles::new(), &fire).err();
        assert!(
            matches!(
                refused,
                Some(Fault::Ceiling {
                    what: "token rows a fire stages in its rung's regions",
                    need: 5,
                    have: 4
                })
            ),
            "{refused:?}"
        );

        // One as wide as its rung stages each stated column in its place.
        let bytes = inputs.store.bytes;
        let mut host = vec![0u8; usize::try_from(bytes).unwrap()];
        let held = std::ptr::NonNull::new(host.as_mut_ptr()).unwrap();
        let view = crate::device::Buffer::zeroed(&device, bytes).unwrap();
        inputs.store.place(view, 0);
        inputs.store.host_at(vec![(0, bytes, held)]);
        let (row, ends, marks) = (&wide[..4], [1, 1, 2, 3], [0, 1, 2, 0]);
        let staged = inputs
            .write(
                &Handles::new(),
                &Fire {
                    tokens: row,
                    positions: row,
                    rotations: row,
                    slot_of_row: row,
                    request_of_token: row,
                    picture_ends: Some(&ends),
                    image_marks: Some(&marks),
                    ..fire
                },
            )
            .expect("the fire is staged");
        assert!(staged.picture_ends.is_some() && staged.image_marks.is_some());
        let read = |at: Option<u64>| &host[usize::try_from(at.unwrap()).unwrap()..][..16];
        assert_eq!(read(inputs.ends), super::bytes_of(&ends));
        assert_eq!(read(inputs.marks), super::bytes_of(&marks));
    }
}
