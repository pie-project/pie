#![allow(unsafe_code)]
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;

use checkpoint::file::serve::Piece;
#[cfg(not(target_arch = "wasm32"))]
use checkpoint::file::serve::{Artifact, FirstReads, is_artifact};
use checkpoint::plan::{LoadPlan, StorageInstr};
use engine::load::Tiers;
use poem_ir::{Def, Operation, Trace, ValueId};

use crate::backend::{Buffer as _, Frame as _, GpuApi};
use crate::error::{Fault, Result};
use crate::handles::Handles;
use crate::kernels_slang::Tensor;

/// Staging slots a gather cycles through: one filled on the host while the
/// other's copy is in flight; a third would wait on the same flush.
const RING: usize = 2;

/// Route entries one gather writes at most: an i32 table of 1 MiB, a
/// 16384-token fire at top-16 routing.
const MAX_ROUTES: u64 = 1 << 18;

/// The host threads a gather's rows are copied by: the cores this process
/// may run on.
#[cfg(not(target_arch = "wasm32"))]
fn copy_threads() -> usize {
    std::thread::available_parallelism().map_or(1, std::num::NonZero::get)
}

/// A checkpoint file's bytes, read in place.
#[cfg(not(target_arch = "wasm32"))]
enum Held {
    /// Of a file on disk.
    Mapped(memmap2::Mmap),
    /// Of one mounted in memory (a constant the program states).
    Mounted(std::sync::Arc<[u8]>),
}

#[cfg(not(target_arch = "wasm32"))]
impl std::ops::Deref for Held {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Held::Mapped(map) => map,
            Held::Mounted(bytes) => bytes,
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub struct Mapping {
    /// Each checkpoint file read, by its id in the streaming plan.
    maps: BTreeMap<u32, Held>,
    /// What checks the bytes the weight cache's slots are filled with, of
    /// the file that states its blocks' digests (a `.zt` artifact).
    reads: Option<(u32, std::sync::Mutex<FirstReads>)>,
}

#[cfg(target_arch = "wasm32")]
pub struct Mapping {
    never: std::convert::Infallible,
}

impl std::fmt::Debug for Mapping {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Mapping").finish_non_exhaustive()
    }
}

#[cfg(target_arch = "wasm32")]
impl Mapping {
    pub fn open(
        _snapshot: &std::path::Path,
        _files: &[checkpoint::plan::CheckpointFileDecl],
        _used: &std::collections::BTreeSet<u32>,
    ) -> Result<Mapping> {
        Err(Fault::Device {
            call: "mmap",
            why: "a browser host maps no file".into(),
        })
    }

    #[must_use]
    pub fn bytes(&self, _file: u32, _offset: u64, _len: u64) -> Option<&[u8]> {
        match self.never {}
    }

    #[must_use]
    pub fn len(&self, _file: u32) -> u64 {
        match self.never {}
    }

    pub fn release(&self) {
        match self.never {}
    }

    pub fn first_read<T>(
        &self,
        _pieces: &[(u32, Piece)],
        _read: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        match self.never {}
    }

    pub fn missed(&self, _pieces: &[(u32, Piece)]) -> Result<()> {
        match self.never {}
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Mapping {
    /// The checkpoint files `used` of `files` (the streaming plan's, each
    /// path under `snapshot` where relative), each mapped read-only: a
    /// `.zt` artifact's one file, or a snapshot directory's shards. One
    /// mounted in memory is read there.
    pub fn open(
        snapshot: &std::path::Path,
        files: &[checkpoint::plan::CheckpointFileDecl],
        used: &std::collections::BTreeSet<u32>,
    ) -> Result<Mapping> {
        let mut maps = BTreeMap::new();
        let mut reads = None;
        for decl in files.iter().filter(|decl| used.contains(&decl.id.0)) {
            let path = std::path::Path::new(&decl.path);
            let path = if path.is_absolute() {
                path.to_path_buf()
            } else {
                snapshot.join(path)
            };
            if let Some(mounted) = ztensor::memfs::chunks(&path) {
                let bytes = mounted.single().ok_or_else(|| Fault::Device {
                    call: "mmap",
                    why: format!("{} is mounted in memory in pieces", path.display()),
                })?;
                maps.insert(decl.id.0, Held::Mounted(bytes));
                continue;
            }
            maps.insert(decl.id.0, Held::Mapped(Mapping::map(&path)?));
            if is_artifact(&path) {
                let artifact = std::sync::Arc::new(Artifact::open(&path)?);
                // Its reads are named by their places in the file.
                let first = FirstReads::of(artifact, 0);
                reads = Some((decl.id.0, std::sync::Mutex::new(first)));
            }
        }
        Ok(Mapping { maps, reads })
    }

    /// Runs `read`, which copies `pieces` (each in its file) out of the
    /// mapping, and beside it checks the artifact's blocks they lie in that
    /// were not yet.
    pub fn first_read<T>(
        &self,
        pieces: &[(u32, Piece)],
        read: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        let Some((file, first)) = &self.reads else {
            return read();
        };
        let mine = pieces.iter().filter(|(of, ..)| of == file);
        first.lock().expect("lock poisoned").beside(
            mine.map(|&(_, piece)| piece),
            read,
            Fault::Residency,
        )
    }

    /// Checks the artifact's blocks `pieces` lie in that were not yet, before
    /// a fire stages them: those it may wait on ([`FirstReads::missed`]).
    pub fn missed(&self, pieces: &[(u32, Piece)]) -> Result<()> {
        let Some((file, first)) = &self.reads else {
            return Ok(());
        };
        let mine = pieces.iter().filter(|(of, _)| of == file);
        first
            .lock()
            .expect("lock poisoned")
            .missed(mine.map(|&(_, piece)| piece))
            .map_err(Fault::Residency)
    }

    fn map(path: &std::path::Path) -> Result<memmap2::Mmap> {
        let file = std::fs::File::open(path).map_err(|e| Fault::Device {
            call: "open",
            why: format!("{}: {e}", path.display()),
        })?;
        let len = file
            .metadata()
            .map_err(|e| Fault::Device {
                call: "fstat",
                why: e.to_string(),
            })?
            .len();
        if len == 0 {
            return Err(Fault::Device {
                call: "mmap",
                why: format!("{} is empty", path.display()),
            });
        }
        // SAFETY: the checkpoint file is opened read-only and must not be
        // written by another process for as long as this mapping lives.
        unsafe { memmap2::Mmap::map(&file) }.map_err(|e| Fault::Device {
            call: "mmap",
            why: format!("{}: {e}", path.display()),
        })
    }

    #[must_use]
    pub fn bytes(&self, file: u32, offset: u64, len: u64) -> Option<&[u8]> {
        let map = self.maps.get(&file)?;
        let offset = usize::try_from(offset).ok()?;
        let len = usize::try_from(len).ok()?;
        let end = offset.checked_add(len)?;
        (end <= map.len()).then(|| &map[offset..end])
    }

    /// The bytes file `file` maps (0 where it is not mapped).
    #[must_use]
    pub fn len(&self, file: u32) -> u64 {
        self.maps.get(&file).map_or(0, |map| map.len() as u64)
    }

    /// Lets go of the mappings' resident pages: what was copied out of the
    /// checkpoint (into pool slots) is read again only to fill a slot or
    /// stage a miss, from the page cache, so a load whose weights lie in
    /// the pool keeps no host copy of them resident. A file mounted in
    /// memory has no other copy, and stays.
    pub fn release(&self) {
        // The advice is unix's; elsewhere the OS trims the mapping's pages.
        #[cfg(unix)]
        for held in self.maps.values() {
            let Held::Mapped(map) = held else { continue };
            // SAFETY: a read-only private file mapping; dropping its pages
            // makes the next read fault them back in from the file, unchanged.
            let _ = unsafe { map.unchecked_advise(memmap2::UncheckedAdvice::DontNeed) };
        }
        if let Some((_, first)) = &self.reads {
            first.lock().expect("lock poisoned").let_go();
        }
    }
}

/// A stretch of a host plane: its `len` bytes at `virt` of the plane lie
/// in checkpoint file `file` as blocks of `block` bytes, block `j` of the
/// extent at `offset + j * pitch` (one block, `pitch == block`, where the
/// file holds the stretch whole); the stretch starts `skip` bytes into its
/// extent. A snapshot's column slice of a wider table (a layer's share of
/// a per-layer embedding) reads so: a block a row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Run {
    pub virt: u64,
    pub file: u32,
    pub offset: u64,
    pub len: u64,
    pub skip: u64,
    pub block: u64,
    pub pitch: u64,
}

impl Run {
    /// A stretch the file holds whole.
    #[must_use]
    pub fn whole(virt: u64, file: u32, offset: u64, len: u64) -> Run {
        Run {
            virt,
            file,
            offset,
            len,
            skip: 0,
            block: len.max(1),
            pitch: len.max(1),
        }
    }

    /// Where plane byte `at` (within this run) lies in the file, and how
    /// many bytes from it on lie contiguous there, within the run.
    fn at(&self, at: u64) -> (u64, u64) {
        let r = at - self.virt + self.skip;
        let within = r % self.block;
        let src = self.offset + (r / self.block) * self.pitch + within;
        (src, (self.block - within).min(self.virt + self.len - at))
    }
}

#[derive(Debug, Clone)]
pub struct HostPlane {
    runs: Vec<Run>,

    pub bytes: u64,

    pub per: u64,

    pub rows: u32,
}

impl HostPlane {
    #[must_use]
    pub fn new(runs: Vec<Run>, bytes: u64, per: u64, rows: u32) -> HostPlane {
        HostPlane {
            runs,
            bytes,
            per,
            rows,
        }
    }

    /// Row `row` of this plane, `per` bytes, into `out`.
    pub fn row_into(&self, map: &Mapping, row: u64, out: &mut [u8]) -> Result<()> {
        if (out.len() as u64) < self.per {
            return Err(Fault::Ceiling {
                what: "bytes a host-tier row lands in",
                need: self.per,
                have: out.len() as u64,
            });
        }
        self.copy_row(map, row, out.as_mut_ptr())
    }

    /// Row `row` of this plane as it lies mapped, each contiguous piece
    /// handed to `put` with its place in the row.
    pub fn row(
        &self,
        map: &Mapping,
        row: u64,
        put: impl FnMut(u64, &[u8]) -> Result<()>,
    ) -> Result<()> {
        self.read(map, row * self.per, (row + 1) * self.per, put)
    }

    /// The plane's bytes `[start, end)`, each contiguous piece handed to
    /// `put` with its place past `start`.
    fn read(
        &self,
        map: &Mapping,
        start: u64,
        end: u64,
        mut put: impl FnMut(u64, &[u8]) -> Result<()>,
    ) -> Result<()> {
        self.pieces(start, end, |rel, (file, Piece { at, bytes, .. })| {
            let bytes = map.bytes(file, at, bytes).ok_or(Fault::Ceiling {
                what: "bytes of the mapped checkpoint",
                need: at + bytes,
                have: map.len(file),
            })?;
            put(rel, bytes)
        })
    }

    /// Adds where rows `rows` lie, each piece in its file.
    pub fn locate(&self, rows: std::ops::Range<u64>, into: &mut Vec<(u32, Piece)>) -> Result<()> {
        self.pieces(rows.start * self.per, rows.end * self.per, |_, piece| {
            into.push(piece);
            Ok(())
        })
    }

    /// Where the plane's bytes `[start, end)` lie, each contiguous piece
    /// in its file, handed to `put` with its place past `start`.
    fn pieces(
        &self,
        start: u64,
        end: u64,
        mut put: impl FnMut(u64, (u32, Piece)) -> Result<()>,
    ) -> Result<()> {
        let mut at = start;
        let first = self.runs.partition_point(|run| run.virt + run.len <= at);
        for run in &self.runs[first..] {
            while at < end && at < run.virt + run.len {
                if run.virt > at {
                    break;
                }
                let (src, avail) = run.at(at);
                let take = avail.min(end - at);
                let piece = Piece {
                    at: src,
                    bytes: take,
                    cut: run.block < run.pitch,
                };
                put(at - start, (run.file, piece))?;
                at += take;
            }
            if at >= end || run.virt > at {
                break;
            }
        }
        if at < end {
            return Err(Fault::Ceiling {
                what: "bytes of a host-tier plane's runs",
                need: end,
                have: at,
            });
        }
        Ok(())
    }

    fn copy_row(&self, map: &Mapping, row: u64, into: *mut u8) -> Result<()> {
        let start = row * self.per;
        self.read(map, start, start + self.per, |rel, src| {
            // SAFETY: `into` is this row's `per` bytes of a live staging view
            // (`copy_row_at` seats row `seat` at `seat * per` of a stage sized
            // `per * unique.len()`), and `read` hands pieces within
            // `[0, per)`. `src` is bytes of the mapping, which no view aliases.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), into.add(rel as usize), src.len());
            }
            Ok(())
        })
    }

    #[must_use]
    pub fn runs(&self) -> &[Run] {
        &self.runs
    }
}

pub fn identity_runs(
    plan: &LoadPlan,
    name: &str,
    bytes: u64,
) -> std::result::Result<Vec<Run>, String> {
    let mut finalized = None;
    let mut views = std::collections::HashMap::new();
    for instr in &plan.instrs {
        match instr {
            StorageInstr::Finalize {
                tensor, name: n, ..
            } if n == name => {
                finalized = Some(*tensor);
            }
            StorageInstr::CreateView {
                input,
                output,
                view,
                ..
            } => {
                views.insert(*output, (*input, view.offset + view.stride.base_offset));
            }
            _ => {}
        }
    }
    let mut root = finalized.ok_or_else(|| format!("the plan never finalizes `{name}`"))?;
    let mut base = 0u64;
    while let Some(&(input, offset)) = views.get(&root) {
        base += offset;
        root = input;
    }
    let arena = plan
        .buffers
        .iter()
        .find(|b| b.id == root)
        .and_then(|b| b.arena_offset());
    let mut runs: Vec<Run> = Vec::new();
    for instr in &plan.instrs {
        let (source, virt) = match instr {
            StorageInstr::ExtentWrite { source, dest, .. } if dest.buffer == root => {
                if !dest.stride.is_dense() {
                    return Err(format!("`{name}` is written through a strided extent"));
                }
                (source, dest.offset + dest.stride.base_offset)
            }
            StorageInstr::BulkExtentWrite {
                source,
                dest_offset,
                ..
            } => match arena {
                Some(at) if *dest_offset >= at && *dest_offset < at + bytes + base => {
                    (source, *dest_offset - at)
                }
                _ => continue,
            },
            StorageInstr::GatherWrite { dest, .. } if dest.buffer == root => {
                return Err(format!("`{name}` is gathered, not copied through"));
            }
            StorageInstr::TileMap { outputs, .. } if outputs.contains(&root) => {
                return Err(format!("`{name}` is transformed, not copied through"));
            }
            _ => continue,
        };
        let (len, block, pitch) = blocks(&source.stride)
            .ok_or_else(|| format!("`{name}` is read through an extent of more than one stride"))?;
        let offset = source.file_offset + source.stride.base_offset;

        if virt + len <= base || virt >= base + bytes {
            continue;
        }
        let skip = base.saturating_sub(virt);
        let start = virt + skip - base;
        let take = (virt + len).min(base + bytes) - (virt + skip);
        runs.push(Run {
            virt: start,
            file: source.file_id.0,
            offset,
            len: take,
            skip,
            block,
            pitch,
        });
    }
    runs.sort_unstable();
    let mut end = 0u64;
    for &Run { virt, len, .. } in &runs {
        if virt != end {
            return Err(format!(
                "`{name}` is not covered without gaps: a run starts at {virt}, the last ended at {end}"
            ));
        }
        end = virt + len;
    }
    if end != bytes {
        return Err(format!("`{name}` covers {end} bytes of {bytes}"));
    }
    Ok(runs)
}

/// A source extent as `(bytes, block, pitch)`: blocks of `block` contiguous
/// bytes, each `pitch` past the last in the file; `None` where its strides
/// fold to no single pitch.
fn blocks(extent: &checkpoint::extent::Extent) -> Option<(u64, u64, u64)> {
    let mut block = u64::from(extent.element_bytes);
    let mut dims = extent.dims.iter().rev().peekable();
    // The dims the file holds dense extend the block.
    while let Some(dim) = dims.next_if(|dim| u64::try_from(dim.src_stride).ok() == Some(block)) {
        block = block.checked_mul(u64::try_from(dim.count).ok()?)?;
    }
    // The rest fold into one pitch, or none.
    let mut pitch = block;
    let mut count = 1u64;
    for dim in dims {
        let stride = u64::try_from(dim.src_stride).ok()?;
        let n = u64::try_from(dim.count).ok()?;
        if count == 1 {
            pitch = stride;
        } else if stride != pitch.checked_mul(count)? {
            return None;
        }
        count = count.checked_mul(n)?;
    }
    if count == 1 {
        pitch = block;
    } else if pitch < block {
        return None;
    }
    Some((block.checked_mul(count)?, block, pitch))
}

#[derive(Debug)]
pub struct HostTier<B: GpuApi> {
    map: Mapping,
    planes: BTreeMap<u32, HostPlane>,

    _phantom: B::Buffer,
    bytes: u64,
}

impl<B: GpuApi> HostTier<B> {
    pub fn new(
        device: &B::Context,
        handles: &Handles<B>,
        map: Mapping,
        planes: Vec<HostPlane>,
    ) -> Result<(HostTier<B>, Vec<u32>)> {
        // Each plane's handle a view of its own on the phantom buffer, at the
        // binding alignment every device accepts.
        const STRIDE: u64 = crate::arena::ALIGN;
        let phantom = B::Buffer::host(
            device,
            STRIDE * planes.len().max(1) as u64,
            crate::books::owners::EXPERT_TIER,
        )?;
        let mut minted = Vec::with_capacity(planes.len());
        let mut table = BTreeMap::new();
        let mut bytes = 0u64;
        for (at, plane) in planes.into_iter().enumerate() {
            let handle = handles.bind(&phantom, at as u64 * STRIDE, STRIDE)?;
            bytes += plane.bytes;
            table.insert(handle, plane);
            minted.push(handle);
        }
        Ok((
            HostTier {
                map,
                planes: table,
                _phantom: phantom,
                bytes,
            },
            minted,
        ))
    }

    #[must_use]
    pub fn plane(&self, handle: u32) -> Option<&HostPlane> {
        self.planes.get(&handle)
    }

    #[must_use]
    pub fn map(&self) -> &Mapping {
        &self.map
    }

    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Codes,
    Scales,
    Biases,
}

impl Kind {
    const ALL: [Kind; 3] = [Kind::Codes, Kind::Scales, Kind::Biases];

    const fn at(self) -> usize {
        match self {
            Kind::Codes => 0,
            Kind::Scales => 1,
            Kind::Biases => 2,
        }
    }
}

#[derive(Debug)]
pub struct Seats<B: GpuApi> {
    slabs: Vec<(Kind, B::Buffer)>,

    seat: [Option<(u32, u64)>; 3],
    capacity: u32,
    routes: B::Buffer,
    routes_handle: u32,

    staging: Vec<B::Buffer>,
    kind_off: [u64; 3],
    ring: Cell<usize>,
    pending: Cell<usize>,
}

impl<B: GpuApi> Seats<B> {
    pub fn reserve(
        device: &B::Context,
        handles: &Handles<B>,
        widest: [u64; 3],
        capacity: u32,
    ) -> Result<Option<Seats<B>>> {
        if widest.iter().all(|&b| b == 0) || capacity == 0 {
            return Ok(None);
        }
        let mut slabs = Vec::new();
        let mut seat = [None; 3];
        let mut kind_off = [0u64; 3];
        let mut slot_bytes = 0u64;
        for kind in Kind::ALL {
            let per = widest[kind.at()];
            if per == 0 {
                continue;
            }
            let cap = per * u64::from(capacity);
            let buffer = B::Buffer::zeroed(device, cap, crate::books::owners::EXPERT_SEATS)?;
            let handle = handles.bind(&buffer, 0, cap)?;
            slabs.push((kind, buffer));
            seat[kind.at()] = Some((handle, per));
            kind_off[kind.at()] = slot_bytes;
            slot_bytes += cap;
        }
        let mut staging = Vec::with_capacity(RING);
        for _ in 0..RING {
            staging.push(B::Buffer::with(
                device,
                slot_bytes,
                crate::backend::Memory::Staging,
                crate::books::owners::EXPERT_SEATS,
            )?);
        }
        let routes = B::Buffer::zeroed(device, MAX_ROUTES * 4, crate::books::owners::EXPERT_SEATS)?;
        let routes_handle = handles.bind(&routes, 0, MAX_ROUTES * 4)?;
        Ok(Some(Seats {
            slabs,
            seat,
            capacity,
            routes,
            routes_handle,
            staging,
            kind_off,
            ring: Cell::new(0),
            pending: Cell::new(0),
        }))
    }

    #[must_use]
    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    #[must_use]
    pub fn device_bytes(&self) -> u64 {
        self.slabs.iter().map(|(_, b)| b.bytes()).sum::<u64>() + self.routes.bytes()
    }

    #[must_use]
    pub fn routes(&self, routes: Tensor) -> Tensor {
        Tensor::new(
            self.routes_handle,
            routes.rows,
            routes.width,
            poem_ir::Dtype::I32,
        )
    }

    pub fn write_routes(&self, seat_of: &[i32]) -> Result<()> {
        if seat_of.len() as u64 > MAX_ROUTES {
            return Err(Fault::Ceiling {
                what: "route entries in one gather",
                need: seat_of.len() as u64,
                have: MAX_ROUTES,
            });
        }
        let mut bytes = Vec::with_capacity(seat_of.len() * 4);
        for s in seat_of {
            bytes.extend_from_slice(&s.to_le_bytes());
        }
        self.routes.write_shared(0, &bytes)
    }

    pub fn gather(
        &self,
        frame: &B::Frame,
        map: &Mapping,
        planes: &[(Kind, Tensor, &HostPlane)],
        unique: &[i32],
    ) -> Result<Vec<Tensor>> {
        if unique.len() as u32 > self.capacity {
            return Err(Fault::Ceiling {
                what: "distinct experts one gather seats",
                need: unique.len() as u64,
                have: u64::from(self.capacity),
            });
        }
        if self.pending.get() >= RING {
            frame.flush()?;
            self.pending.set(0);
        }
        let slot = self.ring.get();
        self.ring.set((slot + 1) % RING);
        self.pending.set(self.pending.get() + 1);
        let staging = &self.staging[slot];
        let mut out = Vec::with_capacity(planes.len());
        for &(kind, like, plane) in planes {
            let (handle, per) = self.seat[kind.at()].ok_or(Fault::Device {
                call: "gather",
                why: format!("no seat slab was reserved for {kind:?} planes"),
            })?;
            if plane.per > per {
                return Err(Fault::Ceiling {
                    what: "bytes of one expert row against the seat slab",
                    need: plane.per,
                    have: per,
                });
            }
            let len = plane.per * unique.len() as u64;
            let at = self.kind_off[kind.at()];

            B::stage_rows(staging, at, len.next_multiple_of(B::COPY_GRAIN), |base| {
                copy_rows(map, plane, unique, base)
            })?;
            let (_, slab) = self
                .slabs
                .iter()
                .find(|(k, _)| *k == kind)
                .expect("a seated kind has a slab");
            B::copy_unretained(
                frame,
                staging,
                at,
                slab,
                0,
                len.next_multiple_of(B::COPY_GRAIN),
            )?;
            out.push(Tensor::new(handle, self.capacity, like.width, like.dtype));
        }
        Ok(out)
    }
}

fn copy_row_at(map: &Mapping, plane: &HostPlane, seat: usize, row: i32, into: usize) -> Result<()> {
    if row < 0 || row as u32 >= plane.rows {
        return Err(Fault::Ceiling {
            what: "expert ids a route names",
            need: u64::try_from(row).unwrap_or(u64::MAX),
            have: u64::from(plane.rows),
        });
    }
    plane.copy_row(
        map,
        row as u64,
        (into + seat * plane.per as usize) as *mut u8,
    )
}

#[cfg(target_arch = "wasm32")]
fn copy_rows(map: &Mapping, plane: &HostPlane, unique: &[i32], into: usize) -> Result<()> {
    for (seat, &row) in unique.iter().enumerate() {
        copy_row_at(map, plane, seat, row, into)?;
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn copy_rows(map: &Mapping, plane: &HostPlane, unique: &[i32], into: usize) -> Result<()> {
    if unique.is_empty() {
        return Ok(());
    }
    let threads = copy_threads().min(unique.len());
    let chunk = unique.len().div_ceil(threads);
    let faults: Vec<Result<()>> = std::thread::scope(|scope| {
        unique
            .chunks(chunk)
            .enumerate()
            .map(|(at, rows)| {
                scope.spawn(move || {
                    for (i, &row) in rows.iter().enumerate() {
                        copy_row_at(map, plane, at * chunk + i, row, into)?;
                    }
                    Ok(())
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|worker| worker.join().expect("a copy worker does not panic"))
            .collect()
    });
    faults.into_iter().collect()
}

#[must_use]
pub fn row_bytes(dtype: poem_ir::Dtype, width: u32) -> u64 {
    let width = u64::from(width);
    match dtype {
        poem_ir::Dtype::Mxfp4 | poem_ir::Dtype::U8g64 => width,
        poem_ir::Dtype::U4g64 | poem_ir::Dtype::U4g32 | poem_ir::Dtype::U4g64tiled => {
            width.div_ceil(2)
        }
        poem_ir::Dtype::U2g32 | poem_ir::Dtype::U2g64 | poem_ir::Dtype::U2g128 => width.div_ceil(4),
        other => width.saturating_mul(poem_compiler::arena::elem_bytes(other).unwrap_or(0)),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tier {
    Device,

    Host,
}

/// The gathered tables a load seats a fire's rows of (hashed n-gram
/// tables the host keeps), and the rows a token reads of them.
#[derive(Debug, Default, Clone)]
pub struct Plan {
    gathered: BTreeMap<usize, u32>,

    rows_per_token: u32,
}

impl Plan {
    pub fn of(trace: &Trace) -> Result<Plan> {
        let mut gathered = BTreeMap::new();
        let mut rows_per_token = 0u32;
        for node in &trace.nodes {
            if let Operation::Gather(poem_ir::Gather::Embed {
                ids,
                table,
                weights: None,
                concat: true,
                ..
            }) = &node.op
                && let Ok(at) = weight_of(trace, *table)
            {
                gathered.insert(at, ids.0);
            }

            if let Operation::Gather(poem_ir::Gather::NgramIds {
                heads_per_ngram, ..
            }) = &node.op
            {
                rows_per_token = rows_per_token.max(*heads_per_ngram);
            }
        }
        Ok(Plan {
            gathered,
            rows_per_token,
        })
    }

    #[must_use]
    pub fn gathered(&self) -> Vec<usize> {
        self.gathered.keys().copied().collect()
    }

    #[must_use]
    pub fn gathered_demand(&self, max_tokens: u32) -> u32 {
        if self.gathered.is_empty() {
            return 0;
        }
        max_tokens.saturating_mul(self.rows_per_token.max(1))
    }

    /// Where each plane lies; `streamed` (the tables and routed banks the
    /// weight cache takes, [`crate::store::rows`],
    /// [`crate::store::experts`]) off the dense device planes: their host
    /// copy is the checkpoint's mapped files, and the budget decides which
    /// of their rows and experts the pool seats (`Shell::preseat_weights`:
    /// every one, where the pool holds them, for a held load).
    pub fn tiers(
        &self,
        bytes: &[u64],
        planes: &BTreeMap<usize, Vec<usize>>,
        streamed: &[usize],
        device_cap: u64,
    ) -> Result<Layout> {
        let mut tier = vec![Tier::Device; bytes.len()];
        for &at in streamed {
            tier[at] = Tier::Host;
        }

        let mut by_router: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        let mut grouped = vec![false; bytes.len()];
        for (&at, &router) in &self.gathered {
            let members = by_router.entry(router).or_default();
            members.push(at);
            members.extend(planes.get(&at).into_iter().flatten().copied());
        }
        let groups: Vec<Vec<usize>> = by_router.into_values().collect();
        for members in &groups {
            for &m in members {
                grouped[m] = true;
            }
        }
        for &at in streamed {
            grouped[at] = true;
        }
        let dense: u64 = bytes
            .iter()
            .enumerate()
            .filter(|(at, _)| !grouped[*at])
            .map(|(_, b)| *b)
            .sum();
        // Dense weights always live on the device: past it, nothing makes
        // room for them.
        let cap = device_cap;
        if dense > cap {
            return Err(Fault::Residency(format!(
                "this deployment's dense weights take {dense} bytes, and the device holds {cap} \
                 for them under the load's allowance once the working set and one sequence's \
                 kv pages and state slots are down. Dense weights always live in device \
                 memory (only routed experts and token-id tables leave it, through the weight \
                 cache), so serve a quantized deployment of this model, split it across \
                 devices with tensor parallelism, raise `[engine.memory] budget_device`, or \
                 shorten `[engine] max_context`."
            )));
        }
        let mut device = dense;
        let mut host: u64 = streamed.iter().map(|&at| bytes[at]).sum();
        for members in &groups {
            let group: u64 = members.iter().map(|&m| bytes[m]).sum();
            if device + group <= cap {
                device += group;
            } else {
                for &m in members {
                    tier[m] = Tier::Host;
                }
                host += group;
            }
        }
        let tiers = Tiers { device, host };
        admit_streaming(tiers)?;
        Ok(Layout { tier, tiers })
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn admit_streaming(_tiers: Tiers) -> Result<()> {
    Ok(())
}

#[cfg(target_arch = "wasm32")]
fn admit_streaming(tiers: Tiers) -> Result<()> {
    if tiers.host == 0 {
        return Ok(());
    }
    Err(Fault::Residency(format!(
        "this load keeps {} bytes of token-id tables or routed experts off the device, \
         read from the checkpoint between steps, and a browser host maps no file: serve a \
         smaller checkpoint",
        tiers.host
    )))
}

pub struct Gathered<B: GpuApi> {
    seats: Seats<B>,

    key: Cell<Option<(u32, u32, u32)>>,

    unique: RefCell<Vec<i32>>,
}

impl<B: GpuApi> std::fmt::Debug for Gathered<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Gathered")
            .field("capacity", &self.seats.capacity())
            .finish()
    }
}

impl<B: GpuApi> Gathered<B> {
    pub fn reserve(
        device: &B::Context,
        handles: &Handles<B>,
        widest: [u64; 3],
        capacity: u32,
    ) -> Result<Option<Gathered<B>>> {
        Ok(
            Seats::reserve(device, handles, widest, capacity)?.map(|seats| Gathered {
                seats,
                key: Cell::new(None),
                unique: RefCell::new(Vec::new()),
            }),
        )
    }

    #[must_use]
    pub fn device_bytes(&self) -> u64 {
        self.seats.device_bytes()
    }

    #[must_use]
    pub fn capacity(&self) -> u32 {
        self.seats.capacity()
    }

    pub fn stage(
        &self,
        handles: &Handles<B>,
        host: &HostTier<B>,
        bank: crate::kernels_slang::Bank,
        ids: Tensor,
    ) -> Result<Option<(crate::kernels_slang::Bank, Tensor)>> {
        if host.plane(bank.codes.buf).is_none() {
            return Ok(None);
        }
        let key = (ids.buf, ids.rows, ids.width);
        if self.key.get() != Some(key) {
            let n = u64::from(ids.rows) * u64::from(ids.width);
            B::with_frame(B::Frame::flush)
                .ok_or_else(|| Fault::Residency("no frame is recording on this thread".into()))??;
            let raw = handles.read(ids.buf, n * 4)?;
            let mut unique: Vec<i32> = Vec::new();
            let mut seat_of: std::collections::HashMap<i32, i32> = std::collections::HashMap::new();
            let mut seated = Vec::with_capacity(raw.len() / 4);
            for word in raw.as_chunks::<4>().0 {
                let row = i32::from_le_bytes([word[0], word[1], word[2], word[3]]);

                if row < 0 {
                    seated.push(-1);
                    continue;
                }
                let seat = *seat_of.entry(row).or_insert_with(|| {
                    unique.push(row);
                    unique.len() as i32 - 1
                });
                seated.push(seat);
            }
            self.seats.write_routes(&seated)?;
            self.key.set(Some(key));
            *self.unique.borrow_mut() = unique;
        }
        let unique = self.unique.borrow();
        let codes = host.plane(bank.codes.buf).expect("checked above");
        let scales = host.plane(bank.scales.buf).ok_or_else(|| {
            Fault::Residency("a gathered bank's scales are not on the host tier".into())
        })?;
        let mut wanted: Vec<(Kind, Tensor, &HostPlane)> = vec![
            (Kind::Codes, bank.codes, codes),
            (Kind::Scales, bank.scales, scales),
        ];
        if let Some(b) = bank.biases {
            let biases = host.plane(b.buf).ok_or_else(|| {
                Fault::Residency("a gathered bank's zero points are not on the host tier".into())
            })?;
            wanted.push((Kind::Biases, b, biases));
        }
        let seated = B::with_frame(|frame| self.seats.gather(frame, host.map(), &wanted, &unique))
            .ok_or_else(|| Fault::Residency("no frame is recording on this thread".into()))??;
        let mut out = bank;
        let mut seated = seated.into_iter();
        out.codes = seated.next().expect("the codes seat");
        out.scales = seated.next().expect("the scales seat");
        if bank.biases.is_some() {
            out.biases = seated.next();
        }
        Ok(Some((out, self.seats.routes(ids))))
    }
}

#[derive(Debug, Clone)]
pub struct Layout {
    pub tier: Vec<Tier>,
    pub tiers: Tiers,
}

impl Layout {
    #[must_use]
    pub fn resident(bytes: &[u64]) -> Layout {
        Layout {
            tier: vec![Tier::Device; bytes.len()],
            tiers: Tiers {
                device: bytes.iter().sum(),
                host: 0,
            },
        }
    }

    #[must_use]
    pub fn streams(&self) -> bool {
        self.tiers.host > 0
    }
}

fn weight_of(trace: &Trace, id: ValueId) -> Result<usize> {
    match trace.values.get(id.0 as usize).map(|decl| &decl.def) {
        Some(Def::Weight(w)) => Ok(*w as usize),
        _ => Err(Fault::Param {
            name: format!("value {}", id.0),
            why: "is read as a gathered table and is not a weight",
        }),
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod host_copy {
    use super::{HostPlane, Mapping, Run};
    use checkpoint::extent::{Dim, Extent};
    use checkpoint::plan::CheckpointFileDecl;
    use checkpoint::types::{CheckpointFormat, FileId};

    /// A constant a contract states is a file of its plan mounted in
    /// memory: a host plane reads its rows there, beside those of a file on
    /// disk, before and after the resident pages are let go.
    #[test]
    fn a_host_plane_reads_a_constants_rows_where_it_is_mounted() {
        use checkpoint::contract::{Expr, ModelContract, TensorContract, TensorType};
        use checkpoint::file::{File, Metadata, RawTensor};
        use checkpoint::plan::{StorageTarget, compile_streaming};
        use checkpoint::types::{DType, Encoding, TensorId};

        let dir = std::env::temp_dir().join(format!("pie-host-constant-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let stored: Vec<u8> = (0u8..64).collect();
        let stated: Vec<u8> = (100u8..164).collect();
        std::fs::write(dir.join("a.safetensors"), &stored).expect("a");
        let raw = Encoding::Raw(DType::F32);
        let metadata = Metadata {
            files: vec![File {
                id: FileId(0),
                path: "a.safetensors".into(),
                size_bytes: 64,
                format: CheckpointFormat::Safetensors,
            }],
            tensors: vec![RawTensor {
                id: TensorId(0),
                name: "stored".into(),
                file_id: FileId(0),
                file_offset: 0,
                span_bytes: 64,
                shape: vec![8, 2],
                encoding: raw.clone(),
                profile: None,
                factors: None,
            }],
        };
        let constant = Expr::constant(TensorType::raw(vec![8, 2], DType::F32), stated.clone());
        let contract = ModelContract {
            alignment: 256,
            tensors: vec![
                TensorContract::new("table", Expr::src("stored"), vec![8, 2], raw.clone()),
                TensorContract::new("route", constant, vec![8, 2], raw),
            ],
            groups: Vec::new(),
            factors: Default::default(),
        };
        let plan = compile_streaming(&metadata, &contract, StorageTarget::default())
            .expect("a contract carrying a constant compiles");
        let planes = ["table", "route"].map(|name| {
            let runs = super::identity_runs(&plan, name, 64).expect("it lies as it is read");
            HostPlane::new(runs, 64, 8, 8)
        });
        let used = (planes.iter())
            .flat_map(|plane| plane.runs().iter().map(|run| run.file))
            .collect();
        let map = Mapping::open(&dir, &plan.files, &used).expect("opened");
        for _ in 0..2 {
            for (plane, bytes) in planes.iter().zip([&stored, &stated]) {
                let mut row = [0u8; 8];
                for (at, want) in bytes.chunks(8).enumerate() {
                    plane.row_into(&map, at as u64, &mut row).expect("a row");
                    assert_eq!(row, want, "row {at}");
                }
            }
            map.release();
        }
        std::fs::remove_dir_all(&dir).expect("cleared");
    }

    /// A host plane's rows read in place across a snapshot directory's
    /// shards (a relative path under the directory, an absolute one as
    /// it is), as from a `.zt` artifact's one file.
    #[test]
    fn a_host_plane_reads_its_rows_across_a_snapshots_files() {
        let dir = std::env::temp_dir().join(format!("pie-host-copy-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let a: Vec<u8> = (0u8..64).collect();
        let b: Vec<u8> = (64u8..128).collect();
        std::fs::write(dir.join("a.safetensors"), &a).expect("a");
        std::fs::write(dir.join("b.safetensors"), &b).expect("b");
        let decl = |id: u32, path: String| CheckpointFileDecl {
            id: FileId(id),
            path,
            size_bytes: 64,
            format: CheckpointFormat::Safetensors,
        };
        let files = [
            decl(0, "a.safetensors".into()),
            decl(1, dir.join("b.safetensors").display().to_string()),
            decl(2, "unread.safetensors".into()),
        ];
        let map = Mapping::open(&dir, &files, &[0, 1].into()).expect("mapped");
        // Rows of 8 bytes: the plane's first 12 bytes at 4 of `a`, the
        // next 20 at 32 of `b`.
        let runs = vec![Run::whole(0, 0, 4, 12), Run::whole(12, 1, 32, 20)];
        let plane = HostPlane::new(runs, 32, 8, 4);
        let mut row = [0u8; 8];
        plane.row_into(&map, 1, &mut row).expect("row 1");
        assert_eq!(row, [12, 13, 14, 15, 96, 97, 98, 99]);
        plane.row_into(&map, 3, &mut row).expect("row 3");
        assert_eq!(row, [108, 109, 110, 111, 112, 113, 114, 115]);
        // Past the runs: refused by name, not read.
        assert!(plane.row_into(&map, 4, &mut row).is_err());
        // A column slice of a wider table: rows of 4 bytes, the second
        // quarter of `b`'s 16-byte rows, the extent's first row skipped.
        let extent = Extent {
            base_offset: 0,
            element_bytes: 4,
            dims: vec![Dim {
                count: 4,
                src_stride: 16,
                dst_stride: 4,
            }],
        };
        let (len, block, pitch) = super::blocks(&extent).expect("one pitch");
        assert_eq!((len, block, pitch), (16, 4, 16));
        let sliced = HostPlane::new(
            vec![Run {
                virt: 0,
                file: 1,
                offset: 4,
                len: 12,
                skip: 4,
                block,
                pitch,
            }],
            12,
            4,
            3,
        );
        let mut row = [0u8; 4];
        sliced.row_into(&map, 0, &mut row).expect("row 0");
        assert_eq!(row, [84, 85, 86, 87]);
        sliced.row_into(&map, 2, &mut row).expect("row 2");
        assert_eq!(row, [116, 117, 118, 119]);
        // Dense dims fold into the block; two pitches fold into none.
        let dense = Extent {
            base_offset: 0,
            element_bytes: 2,
            dims: vec![
                Dim {
                    count: 3,
                    src_stride: 8,
                    dst_stride: 8,
                },
                Dim {
                    count: 4,
                    src_stride: 2,
                    dst_stride: 2,
                },
            ],
        };
        assert_eq!(super::blocks(&dense), Some((24, 24, 24)));
        let two = Extent {
            base_offset: 0,
            element_bytes: 2,
            dims: vec![
                Dim {
                    count: 2,
                    src_stride: 100,
                    dst_stride: 8,
                },
                Dim {
                    count: 4,
                    src_stride: 6,
                    dst_stride: 2,
                },
            ],
        };
        assert_eq!(super::blocks(&two), None);
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }
}
